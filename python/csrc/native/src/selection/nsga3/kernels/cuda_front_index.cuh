#pragma once

#include "cuda_front_zero_3d.cuh"

namespace front_index {

// Bracket each objective by sorted samples. Odd codes denote a value exactly
// equal to a pivot, even codes denote an open interval. Sampling affects
// selectivity only. No floating-point tolerance enters the dominance test.
constexpr int pivots = 127;
constexpr int bins = 256;

__device__ __forceinline__ int dimension(int k, int m) {
    return k % 2 == 0 ? k / 2 : m - 1 - k / 2;
}

// Sort more observations without enlarging the 128-slot cut table. CUB
// returns consecutive keys to each thread. Emit every S/128-th order
// statistic, including the sample maximum in the unused final slot.
template<int Threads = 128, int Items = 1>
static __global__ void sample_values(const float* fv, unsigned* cuts, int n, int m) {
    constexpr int slots = pivots + 1;
    constexpr int samples = Threads * Items;
    static_assert(Threads % slots == 0 && Items > 0);
    using Sort = cub::BlockRadixSort<unsigned, Threads, Items>;
    __shared__ typename Sort::TempStorage storage;
    const float* row = fv + size_t(dimension(blockIdx.x, m)) * n;
    unsigned key[Items];
    #pragma unroll
    for (int j = 0; j < Items; ++j) {
        const int i = threadIdx.x * Items + j;
        key[j] = front_zero_3d::ordered_key(row[size_t(i) * n / samples]);
    }
    Sort(storage).Sort(key);
    constexpr int group = Threads / slots;
    if ((threadIdx.x + 1) % group == 0)
        cuts[blockIdx.x * slots + threadIdx.x / group] = key[Items - 1];
}

__device__ __forceinline__ unsigned char quantile_code(unsigned key, const unsigned* split) {
    int lo = 0;
    #pragma unroll
    for (int d = 64; d; d >>= 1) {
        if (split[lo + d - 1] < key) lo += d;
    }
    return 2 * lo + int(lo < pivots && split[lo] == key);
}

static __global__ void encode(const float* cv, const float* fv, const unsigned* cuts,
                              unsigned char* codes, int* invalid, int n, int m) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int k = blockIdx.y;
    const float v = fv[dimension(k, m) * n + i];
    if (!isfinite(v) || (!k && cv[i] != FEASIBLE_CV)) atomicExch(invalid, 1);
    const unsigned key = front_zero_3d::ordered_key(v);
    const unsigned* split = cuts + k * 128;
    codes[k * n + i] = quantile_code(key, split);
}

// Each CTA builds the inclusive prefix masks of 16 consecutive source words.
// The extra column prevents bank conflicts between adjacent groups of bins.
// The graph baseline needs both strict and weak bounds. A coarser
// inclusive table needs only the upper bound and rechecks every hit.
// Its last row is all ones and can be implicit to make room for a directory.
template<int Levels = bins, bool Inclusive = false, int Stored = Levels>
static __global__ void build_masks(const unsigned char* codes, unsigned* table, int n) {
    static_assert(bins % Levels == 0 && Levels % 16 == 0);
    static_assert(Stored == Levels || (Inclusive && Stored == Levels - 1));
    constexpr int steps = Levels / 16;
    __shared__ unsigned histogram[Levels][17];
    __shared__ unsigned summary[16][16];
    const int tid = threadIdx.x, group = tid / 16, col = tid % 16;
    const int word = blockIdx.x * 16 + col;
    const int k = blockIdx.y, words = n / 32;
    #pragma unroll
    for (int j = 0; j < steps; ++j) histogram[steps * group + j][col] = 0;
    __syncthreads();
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int i = blockIdx.x * 512 + tid + 256 * j;
        atomicOr(&histogram[codes[size_t(k) * n + i] / (bins / Levels)][(tid / 32) + j * 8], 1u << (tid % 32));
    }
    __syncthreads();
    unsigned prefix[steps], mask = 0;
    #pragma unroll
    for (int j = 0; j < steps; ++j) {
        mask |= histogram[group * steps + j][col];
        prefix[j] = mask;
    }
    summary[group][col] = mask;
    __syncthreads();
    unsigned prior = 0;
    #pragma unroll
    for (int j = 0; j < 15; ++j) {
        if (j < group) prior |= summary[j][col];
    }
    if (!Inclusive && !group) table[size_t(k) * Levels * words + word] = 0;
    #pragma unroll
    for (int j = 0; j < steps; ++j) {
        const int row = group * steps + j + int(!Inclusive);
        if (row < Stored) table[size_t(k * Stored + row) * words + word] = prior | prefix[j];
    }
}

// A cached prefix can already establish strict improvement. The caller
// must have checked every earlier axis for weak dominance before resuming.
template<int Begin = 0>
__device__ __forceinline__ bool dominates(const float* fv, int a, int b, int n, int m, bool strict = false) {
    for (int k = Begin; k < m; ++k) {
        const size_t base = size_t(dimension(k, m)) * n;
        const float x = fv[base + a], y = fv[base + b];
        if (!(x <= y)) return false;
        strict |= x < y;
    }
    return strict;
}

// For a target in bin b, prefix[b] is strictly smaller and prefix[b+1]
// contains all possible non-worse sources. At a pivot, the latter set is
// exact. Recompare uncertain sources, including ties, in the original FP32.
template<int K, bool Partial, bool Streamed>
static __global__ void query(const float* fv, const unsigned char* codes, const unsigned* table,
                             unsigned* graph, int* fronts, unsigned* live, ll* edges,
                             int* assigned, const int* invalid, int n, int m,
                             const unsigned* previous, int level) {
    const int lane = threadIdx.x % 32;
    const int target = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    const int words = n / 32;
    if (*invalid) return;
    if constexpr (Streamed) {
        if (previous && !(previous[target / 32] & (1u << (target % 32)))) return;
    }
    unsigned code[K];
    #pragma unroll
    for (int k = 0; k < K; ++k) code[k] = codes[k * n + target];
    unsigned count = 0;
    for (int w = lane; w < words; w += 32) {
        unsigned possible = Streamed && previous ? previous[w] : ~0u;
        unsigned certain = possible, strict = 0, maybe_strict = 0;
        #pragma unroll
        for (int k = 0; k < K; ++k) {
            const unsigned* row = table + (k * bins + code[k]) * words + w;
            const unsigned le = row[words];
            possible &= le;
            if constexpr (!Partial) {
                const unsigned lt = *row;
                certain &= (code[k] & 1) ? le : lt;
                strict |= lt;
                maybe_strict |= (code[k] & 1) ? lt : le;
            }
        }
        if constexpr (Partial) {
            for (int j = K; j < m && possible; ++j) {
                const int row = j * bins + codes[j * n + target] + 1;
                possible &= table[row * words + w];
            }
        } else possible &= maybe_strict;
        if (w == target / 32) possible &= ~(1u << (target % 32));
        unsigned mask = Partial ? 0u : (certain & strict);
        unsigned todo = possible & ~mask;
        while (todo) {
            const int bit = __ffs(todo) - 1;
            if (dominates(fv, w * 32 + bit, target, n, m)) mask |= 1u << bit;
            todo &= todo - 1;
        }
        if constexpr (Streamed) {
            // Establish existence before considering a quadratic adjacency
            // allocation. The bound on edges remains valid on early exit.
            // A 512-row tile supplies 16 words. An odd number of tiles
            // leaves only the low lanes inside the last loop iteration.
            const unsigned voters = w / WS == words / WS ? (1u << (words % WS)) - 1u : ~0u;
            if (__any_sync(voters, mask)) {
                count = lane == 0 ? n - 1 : 0;
                break;
            }
        } else {
            graph[target * words + w] = mask;
            count += __popc(mask);
        }
    }
    for (int d = 16; d; d /= 2) count += __shfl_down_sync(~0u, count, d);
    if (!lane) {
        fronts[target] = count ? -1 : level;
        if (count) {
            atomicOr(live + target / 32, 1u << (target % 32));
            if (!level) atomicAdd(reinterpret_cast<ull*>(edges), static_cast<ull>(count));
        } else atomicAdd(assigned, 1);
    }
}

// Successive levels read an immutable source mask and write its successor.
static __global__ void peel(const unsigned* graph, int* fronts, const unsigned* live,
                            unsigned* next, int* assigned, int n, int level) {
    const int lane = threadIdx.x % 32;
    const int target = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    const unsigned bit = 1u << (target % 32);
    if (!(live[target / 32] & bit)) return;
    const int words = n / 32;
    unsigned active = 0;
    for (int w = lane; w < words; w += 32) active |= graph[target * words + w] & live[w];
    const bool blocked = __any_sync(~0u, active);
    if (!lane) {
        if (blocked) atomicOr(next + target / 32, bit);
        else {
            fronts[target] = level;
            atomicAdd(assigned, 1);
        }
    }
}

template<bool Streamed = false>
inline int rank(const float* cv, const float* fv, int* fronts, unsigned* graph,
                int* scratch, ll* edges, int* assigned, int m, int n, int needed,
                cudaMemPool_t pool, cudaStream_t stream) {
    const int k = m;
    const int words = n / 32;
    const size_t entries = size_t(k) * bins * words;
    unsigned* table;
    CUDA_CHECK(cudaMallocFromPoolAsync(&table, entries * sizeof(unsigned) + size_t(k) * n, pool, stream));
    auto* codes = reinterpret_cast<unsigned char*>(table + entries);
    auto* live = reinterpret_cast<unsigned*>(scratch);
    auto* next = live + words;
    int* invalid = scratch + words * 2;
    CUDA_CHECK(cudaMemsetAsync(scratch, 0, (words * 2 + 1) * sizeof(int), stream));
    CUDA_CHECK(cudaMemsetAsync(edges, 0, sizeof(ll), stream));
    CUDA_CHECK(cudaMemsetAsync(assigned, 0, sizeof(int), stream));
    sample_values<128, 1><<<k, 128, 0, stream>>>(fv, table, n, m);
    encode<<<dim3(n / 256, k), 256, 0, stream>>>(cv, fv, table, codes, invalid, n, m);
    build_masks<<<dim3(n / 512, k), 256, 0, stream>>>(codes, table, n);
    const int blocks = n / 4;
    auto query_layer = [&](unsigned* current, const unsigned* previous, int level) {
#define QUERY(K, PART) query<K, PART, Streamed><<<blocks, 128, 0, stream>>>(fv, codes, table, graph, fronts, current, edges, assigned, invalid, n, m, previous, level)
        switch (m) {
            case 4: QUERY(4, false); break;
            case 5: QUERY(5, false); break;
            case 6: QUERY(6, false); break;
            case 7: QUERY(7, false); break;
            case 8: QUERY(8, false); break;
            case 9: QUERY(9, false); break;
            case 17: QUERY(17, false); break;
            case 37: QUERY(37, false); break;
            default: QUERY(9, true); break;
        }
#undef QUERY
        CUDA_CHECK(cudaGetLastError());
    };
    query_layer(live, nullptr, 0);
    int count = 0;
    CUDA_CHECK(cudaMemcpyAsync(&count, assigned, sizeof(int), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    // An invalid input skips the entire query. Finite nonempty sets always
    // have at least one minimal element, so zero uniquely signals fallback.
    int rank = 0;
    if constexpr (Streamed) {
        // A short sequence of thin fronts can be resolved by querying the
        // same prefix table against successive immutable live sets. Bound
        // retries for long chains, then use the full graph.
        while (count && count < needed && rank < 8) {
            CUDA_CHECK(cudaMemsetAsync(next, 0, words * sizeof(unsigned), stream));
            query_layer(next, live, ++rank);
            CUDA_CHECK(cudaMemcpyAsync(&count, assigned, sizeof(int), cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            std::swap(live, next);
        }
    }
    CUDA_CHECK(cudaFreeAsync(table, stream));
    if (!count || (Streamed && count < needed)) return -1;
    while (count < needed) {
        ++rank;
        CUDA_CHECK(cudaMemsetAsync(next, 0, words * sizeof(unsigned), stream));
        peel<<<blocks, 128, 0, stream>>>(graph, fronts, live, next, assigned, n, rank);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaMemcpyAsync(&count, assigned, sizeof(int), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        std::swap(live, next);
    }
    return rank;
}

} // namespace front_index
