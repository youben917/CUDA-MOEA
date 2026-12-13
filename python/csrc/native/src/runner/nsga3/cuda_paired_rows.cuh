#pragma once

#include "runner/cuda_gather_survivors.cuh"

namespace survivor_gather {
namespace paired_rows {

constexpr int vectors = 500 / 4;
constexpr unsigned full = 0xffffffffu;

// Append selected row IDs to a device list in any order. Its sole purpose
// is to pair disjoint temporary slots with the small set of residual moves.
__device__ inline void append(bool take, int value, int* list, int* count) {
    const int lane = threadIdx.x % WS;
    const unsigned mask = __ballot_sync(full, take);
    int first = 0;
    if (lane == 0 && mask) first = atomicAdd(count, __popc(mask));
    first = __shfl_sync(full, first, 0);
    if (take) list[first + __popc(mask & ((1u << lane) - 1u))] = value;
}

__device__ inline void copy_row(float4* dst, const float4* src) {
    #pragma unroll
    for (int k = threadIdx.x % WS; k < vectors; k += WS) dst[k] = src[k];
}

// Destination i needs physical row slots[i]. All sources are unique, so
// following dependencies from an unused row in A cannot meet another
// walk or a cycle. Each lane owns the same columns throughout its walk.
static __global__ void follow_holes(const int* slots, float4* a, const float4* b,
                                    int n, int* done, const int* active) {
    const int live = active ? *active : n;
    const int i = live + blockIdx.x * (blockDim.x / WS) + threadIdx.x / WS;
    if (i >= 2 * n) return;
    int dest = slots[i];
    for (int hops = 0; hops < 32 && dest < live; ++hops) {
        const int src = slots[dest];
        const float4* from = src < n ? a + size_t(src) * vectors : b + size_t(src - n) * vectors;
        copy_row(a + size_t(dest) * vectors, from);
        if (threadIdx.x % WS == 0) done[dest] = 1;
        dest = src;
    }
}

// A cycle or a chain longer than 32 still points to untouched rows.
// There are enough spare B slots: at least every unused A slot was just
// filled, and the number of unused B slots equals the number of live A rows.
static __global__ void residual_lists(const int* slots, int n, const int* done,
                                      int* spare, int* pending, int* counts, const int* active) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int unused = i < n ? slots[n + i] - n : -1;
    append(unused >= 0, unused, spare, counts);
    append(i < (active ? *active : n) && !done[i] && slots[i] != i, i, pending, counts + 1);
}

template<bool Restore>
static __global__ void finish_cycles(const int* slots, int n, float4* a, float4* b,
                                     const int* spare, const int* pending, const int* count) {
    const int step = gridDim.x * (blockDim.x / WS);
    for (int i = blockIdx.x * (blockDim.x / WS) + threadIdx.x / WS; i < *count; i += step) {
        const int dest = pending[i];
        float4* temp = b + size_t(spare[i]) * vectors;
        if constexpr (Restore) {
            copy_row(a + size_t(dest) * vectors, temp);
        } else {
            const int src = slots[dest];
            copy_row(temp, src < n ? a + size_t(src) * vectors : b + size_t(src - n) * vectors);
        }
    }
}

} // namespace paired_rows

// Materialize only once, when returning the final population. The alternate
// 2N map and the expired 2N sort scratch own every temporary used here.
inline void materialize_paired(RowMap& map, float* parents, float* children,
                                int n, int* scratch, cudaStream_t stream, const int* active = nullptr) {
    using namespace paired_rows;
    auto* a = reinterpret_cast<float4*>(parents);
    auto* b = reinterpret_cast<float4*>(children);
    int* done = map.next;
    int* spare = done + n;
    int* counts = scratch + n;
    CUDA_CHECK(cudaMemsetAsync(done, 0, size_t(n) * sizeof(int), stream));
    CUDA_CHECK(cudaMemsetAsync(counts, 0, 2 * sizeof(int), stream));
    // RVEA's inactive suffix also supplies holes. Never copy a decision
    // to an inactive output. The first n slots still bound the spare list.
    const int holes = active ? 2 * n : n;
    follow_holes<<<(holes + 7) / 8, 256, 0, stream>>>(map.current, a, b, n, done, active);
    residual_lists<<<(n + 255) / 256, 256, 0, stream>>>(map.current, n, done, spare, scratch, counts, active);
    const int blocks = std::min(4096, (n + 7) / 8);
    finish_cycles<false><<<blocks, 256, 0, stream>>>(map.current, n, a, b, spare, scratch, counts + 1);
    finish_cycles<true><<<blocks, 256, 0, stream>>>(map.current, n, a, b, spare, scratch, counts + 1);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace survivor_gather
