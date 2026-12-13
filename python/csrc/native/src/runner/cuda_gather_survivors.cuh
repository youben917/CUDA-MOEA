#pragma once

#include <algorithm>
#include "cuda_moea/core/cuda/cuda_globals.cuh"

namespace survivor_gather {
// The previous and next parent buffers agree beyond the old active prefix.
// Copy newly retired rows once, preserving RVEA's observable inactive tail.
template<typename T>
static __global__ void gather(const T* parents, const T* offspring, const int* selected, T* next,
                              int capacity, int active, int rows, int width,
                              const int* previous, const int* current) {
    if (current) {
        active = *current;
        rows = max(active, *previous);
    }
    const int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (row >= rows) return;
    const int source = row < active ? selected[row] : row;
    const T* from = source < capacity ? parents + size_t(source) * width
                                      : offspring + size_t(source - capacity) * width;
    for (int j = threadIdx.x % 32; j < width; j += 32) next[size_t(row) * width + j] = from[j];
}

inline void launch(const float* parents, const float* offspring, const int* selected, float* next,
                   int capacity, int active, int previous_active, int width, cudaStream_t stream,
                   const int* previous = nullptr, const int* current = nullptr) {
    const int rows = std::max(active, previous_active);
    if (rows == 0) return;
    const int blocks = (rows + 7) / 8;
    if (width % 4 == 0) {
        gather<<<blocks, 256, 0, stream>>>(reinterpret_cast<const float4*>(parents),
            reinterpret_cast<const float4*>(offspring), selected, reinterpret_cast<float4*>(next),
            capacity, active, rows, width / 4, previous, current);
    } else {
        gather<<<blocks, 256, 0, stream>>>(parents, offspring, selected, next, capacity, active, rows, width, previous, current);
    }
    CUDA_CHECK(cudaGetLastError());
}

// Map logical rows to physical parent slots. Only decision rows move
// indirectly. Fitness, CV, fronts, and the active suffix stay in logical order.
struct RowMap {
    int* storage = nullptr;
    int* current = nullptr;
    int* next = nullptr;
    bool paired = false;  // 2N slots, active rows followed by all unused rows
};

static __global__ void initialize_rows(int* rows, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) rows[i] = i;
}

inline void initialize(RowMap& map, int n, cudaMemPool_t pool, cudaStream_t stream) {
    CUDA_CHECK(cudaMallocFromPoolAsync(&map.storage, size_t(2) * n * sizeof(int), pool, stream));
    map.current = map.storage;
    map.next = map.storage + n;
    initialize_rows<<<(n + 255) / 256, 256, 0, stream>>>(map.current, n);
    CUDA_CHECK(cudaGetLastError());
}

static __global__ void resolve_rows(const int* map, int* selected, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) selected[i] = map[selected[i]];
}

inline void resolve(const RowMap* map, int* selected, int n, cudaStream_t stream) {
    if (!map) return;
    resolve_rows<<<(n + 255) / 256, 256, 0, stream>>>(map->current, selected, n);
    CUDA_CHECK(cudaGetLastError());
}

// Retained inputs from [0, active) stay in their old slots. Each remaining
// survivor takes a distinct hole in that prefix. selected[] is strictly
// increasing, so selected[j] - j counts holes before retained parent j.
// An old parent beyond the new active prefix is copied like a child: the
// original slot must retain its value in the externally visible dead tail.
static __global__ void assign_slots(
    const int* previous, int* next, const int* selected, int n, const int* count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int active = count ? *count : n;
    if (i >= active) {
        next[i] = previous[i];
        return;
    }
    const int source = selected[i];
    if (source < active) {
        next[i] = previous[source];
        return;
    }
    int lo = 0, hi = active;
    while (lo < hi) {
        const int mid = (lo + hi) / 2;
        if (selected[mid] < active) lo = mid + 1;
        else hi = mid;
    }
    const int hole = i - lo;
    hi = lo;
    lo = 0;
    while (lo < hi) {
        const int mid = (lo + hi) / 2;
        if (selected[mid] - mid <= hole) lo = mid + 1;
        else hi = mid;
    }
    next[i] = previous[hole + lo];
}

template<typename T>
static __global__ void fill_slots(
    T* parents, const T* children, const int* previous, const int* next,
    const int* selected, int n, int width, const int* count) {
    const int i = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    const int active = count ? *count : n;
    if (i >= active) return;
    const int src = selected[i];
    if (src < active) return;
    const T* row = src < n ? parents + size_t(previous[src]) * width
                           : children + size_t(src - n) * width;
    T* target = parents + size_t(next[i]) * width;
    for (int j = threadIdx.x % 32; j < width; j += 32) target[j] = row[j];
}

inline void replace(RowMap& map, float* parents, const float* children,
                    const int* selected, int n, int width, const int* count, cudaStream_t stream) {
    assign_slots<<<(n + 255) / 256, 256, 0, stream>>>(map.current, map.next, selected, n, count);
    const int blocks = (n + 7) / 8;
    if (width % 4 == 0) {
        fill_slots<<<blocks, 256, 0, stream>>>(reinterpret_cast<float4*>(parents),
            reinterpret_cast<const float4*>(children), map.current, map.next, selected, n, width / 4, count);
    } else {
        fill_slots<<<blocks, 256, 0, stream>>>(parents, children, map.current, map.next, selected, n, width, count);
    }
    CUDA_CHECK(cudaGetLastError());
    std::swap(map.current, map.next);
}

// The child buffer becomes available immediately after the last update.
inline void materialize(const RowMap& map, float*& parents, float*& children,
                        int n, int width, cudaStream_t stream) {
    launch(parents, nullptr, map.current, children, n, n, n, width, stream);
    std::swap(parents, children);
}

} // namespace survivor_gather
