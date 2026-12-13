#pragma once

#include "cuda_moea/core/cuda/cuda_globals.cuh"
#include <cooperative_groups.h>
#include <algorithm>

namespace front_iteration {

// Cooperative barriers require every CTA to be resident. Query the
// actual compiled kernel and device, including the register limit.
template<typename Kernel>
inline int resident_blocks(Kernel kernel, int threads) {
    int device;
    CUDA_CHECK(cudaGetDevice(&device));
    static thread_local int cached = -1, size = 0, capacity = 0;
    static thread_local Kernel previous = nullptr;
    if (device != cached || kernel != previous || threads != size) {
        int enabled, sms, active;
        CUDA_CHECK(cudaDeviceGetAttribute(&enabled, cudaDevAttrCooperativeLaunch, device));
        CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device));
        CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active, kernel, threads, 0));
        capacity = enabled ? active * sms : 0;
        cached = device;
        previous = kernel;
        size = threads;
    }
    return capacity;
}

inline int read_count(const int* data, cudaStream_t stream) {
    int value;
    CUDA_CHECK(cudaMemcpyAsync(&value, data, sizeof(int), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    return value;
}

// Several immutable layers can run in one stream before reading the
// counters. The first step also reports the number of feasible rows when
// the index computed that number asynchronously.
constexpr int max_batch = 16;
struct Window {
    int feasible;
    int width[max_batch];
};

// Speculative layers past the requested population must remain unranked.
// A complete boundary layer is never trimmed to exactly "needed" rows.
static __global__ void publish(int* fronts, int* assigned, int count, int cutoff, int total) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count && fronts[i] > cutoff) fronts[i] = -1;
    if (!i) *assigned = total;
}

// Each query reads the previous snapshot, adds to one private width
// counter, and publishes the next snapshot in stream order. A rejected
// index returns -1 so the caller can rebuild from the original values.
// When RetainWidth is enabled, the last width stays readable by the
// next query even across batches. The two banks share one Window.
template<int Batch = 8, bool RetainWidth = false, typename Query, typename Accept>
int extract_fronts(int* fronts, int* assigned, Window* window, int n, int needed,
                   cudaStream_t stream, Query query, Accept accept, int* feasible = nullptr) {
    static_assert(Batch > 0 && Batch * (RetainWidth ? 2 : 1) <= max_batch);
    int* widths = window->width;
    int done = 0, steps = 1;
    for (int start = 0;;) {
        // An asynchronous feasible count comes with a zeroed first width.
        if (start || !feasible) CUDA_CHECK(cudaMemsetAsync(widths, 0, steps * sizeof(int), stream));
        for (int j = 0; j < steps; ++j) query(start + j, widths + j);
        CUDA_CHECK(cudaGetLastError());
        Window host;
        const size_t bytes = steps * sizeof(int);
        if (feasible && !start)
            CUDA_CHECK(cudaMemcpyAsync(&host, window, sizeof(int) + bytes, cudaMemcpyDeviceToHost, stream));
        else
            CUDA_CHECK(cudaMemcpyAsync(host.width, widths, bytes, cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        if (feasible && !start) {
            *feasible = host.feasible;
            needed = std::min(needed, *feasible);
        }
        for (int j = 0; j < steps; ++j) {
            const int rank = start + j;
            if (!host.width[j] && needed) return -1;
            done += host.width[j];
            if (done >= needed) {
                const int trim = j + 1 < steps && done < n ? n : 0;
                publish<<<std::max(1, (trim + 255) / 256), 256, 0, stream>>>(fronts, assigned, trim, rank, done);
                CUDA_CHECK(cudaGetLastError());
                return done ? rank : -1;
            }
            if (!accept(rank, done)) return -1;
        }
        // Use the last width as a conservative estimate near the boundary.
        // Avoid long speculative batches when one or two fronts suffice.
        start += steps;
        if constexpr (RetainWidth) widths = widths == window->width ? window->width + Batch : window->width;
        steps = std::clamp((needed - done) / host.width[steps - 1], 1, Batch);
    }
}

} // namespace front_iteration
