#pragma once

// Included inside large_fronts. A higher-dimensional node uses one prefix
// mask per axis and split, shared by every query. A bit denotes a source
// row in that node. No row-by-row adjacency matrix is materialized.
namespace intervals {

constexpr int axes = 16;
constexpr int levels = 128;

// The root partitions the population by a monotone coarse coordinate.
// A dominator must belong to an earlier bucket or the SAME bucket. Query
// the entire tie, irrespective of the order of atomic insertions within it.
struct Directory {
    int cursor[256], end[256];
    front_iteration::Window window;
    int degenerate;
};

// In a shallow index the leaves can be emitted directly. Feasible and
// infeasible rows grow from opposite ends of the same permutation.
template<bool Direct>
__global__ void classify(const float* cv, const float* fv, const unsigned* cuts, unsigned char* codes,
                         Directory* root, int* buckets, int* ids, int* pred, int n, int m, int k, int stride) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) {
        if constexpr (Direct) {
            for (int j = 0; j < k; ++j) codes[size_t(j) * stride + i] = 254;
        }
        return;
    }
    if (!i) {
        int repeated = 0;
        // Concentrated axes make the masks almost unselective. Give
        // the compact index a chance to certify a chain or a set of rays.
        for (int j = 0; j < k; ++j)
            repeated += cuts[j * 128 + 4] == cuts[j * 128 + (m <= 3 ? 20 : 124)];
        if (repeated >= k - 1) root->degenerate = 1;
    }
    const bool feasible = cv[i] == FEASIBLE_CV;
    int pos = i;
    if constexpr (Direct) {
        pos = feasible ? atomicAdd(&root->window.feasible, 1) : n - 1 - atomicAdd(root->cursor, 1);
        ids[pos] = i;
        pred[pos] = n;
        buckets[i] = -1;
    }
    int sum = 0;
    for (int j = 0; j < k; ++j) {
        const int axis = front_index::dimension(j, m);
        const unsigned key = front_zero_3d::ordered_key(fv[size_t(axis) * n + i]);
        const unsigned* split = cuts + j * 128;
        const int code = front_index::quantile_code(key, split);
        sum += code;
        codes[size_t(j) * stride + pos] = code;
    }
    if constexpr (!Direct) {
        const int bucket = feasible ? sum / k : 255;
        buckets[i] = bucket;
        atomicAdd(root->end + bucket, 1);
    }
}

__global__ void offsets(Directory* root) {
    using Scan = cub::BlockScan<int, 256>;
    __shared__ Scan::TempStorage storage;
    const int count = root->end[threadIdx.x];
    int start;
    Scan(storage).ExclusiveSum(count, start);
    root->cursor[threadIdx.x] = start;
    root->end[threadIdx.x] = start + count;
    if (threadIdx.x == 255) root->window.feasible = start;
}

__global__ void scatter(Directory* root, int* buckets, const unsigned char* raw, unsigned char* codes,
                        int* ids, int* pred, int n, int k, int stride) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) {
        for (int j = 0; j < k; ++j) codes[size_t(j) * stride + i] = 254;
        return;
    }
    const int bucket = buckets[i];
    buckets[i] = -1;  // The bucket scratch is now the unassigned front array.
    const int pos = atomicAdd(root->cursor + bucket, 1);
    ids[pos] = i;
    pred[pos] = root->end[bucket];
    for (int j = 0; j < k; ++j) codes[size_t(j) * stride + pos] = raw[size_t(j) * n + i];
}

// A warp visits one 1024-row subtree at a time. Each lane intersects
// the axis bounds for 32 leaves, then checks ambiguous hits in FP32.
// Return the rightmost live witness: all positions after it have been
// ruled out forever, because future live masks are subsets of this one.
template<int K>
__device__ int search(const float* fv, const int* ids, const unsigned* table, const unsigned char* codes,
                      const unsigned* live, int target, int stop, int words, int n, int m) {
    const int lane = threadIdx.x % WS;
    const int stride = words * WS;
    int rows[K];
    #pragma unroll
    for (int k = 0; k < K; ++k)
        rows[k] = k * levels + codes[size_t(k) * stride + target] / (front_index::bins / levels);

    // At the index cap K may be smaller than m. Keep the runtime check
    // there so even objectives outside the index can reject a candidate.
    constexpr bool cache_target = K >= 3 && K < axes;
    float q[K];
    if constexpr (cache_target) {
        static_assert(K <= WS);
        // Search is warp-uniform. Broadcast once before lanes diverge
        // on their masks, then reuse the same FP32 values across pages.
        const float value = lane < K ? fv[size_t(front_index::dimension(lane, K)) * n + ids[target]] : 0.f;
        #pragma unroll
        for (int k = 0; k < K; ++k) q[k] = __shfl_sync(full, value, k);
    }
    for (int page = (stop - 1) / (WS * WS); stop && page >= 0; --page) {
        const int word = page * WS + lane;
        unsigned mask = word < words ? (live ? live[word] : full) : 0;
        #pragma unroll
        for (int k = 0; k < K; ++k)
            if (word < words) mask &= table[size_t(rows[k]) * words + word];
        if (word == target / WS) mask &= ~(1u << (target % WS));
        const int valid = stop - word * WS;
        if (valid < WS) mask &= valid > 0 ? (1u << valid) - 1 : 0;
        while (mask) {
            const int bit = 31 - __clz(mask);
            const int src = ids[word * WS + bit];
            if constexpr (cache_target) {
                // Independent loads let the warp overlap candidate reads.
                // Keep ordered FP32 comparisons so NaNs cannot dominate.
                bool weak = true, strict = false;
                #pragma unroll
                for (int k = 0; k < K; ++k) {
                    const float x = fv[size_t(front_index::dimension(k, K)) * n + src];
                    weak &= x <= q[k];
                    strict |= x < q[k];
                }
                if (weak && strict) break;
            } else if (front_index::dominates(fv, src, ids[target], n, m)) {
                break;
            }
            mask ^= 1u << bit;
        }
        const unsigned found = __ballot_sync(full, mask != 0);
        if (found) {
            const int lane_id = 31 - __clz(found);
            const unsigned hits = __shfl_sync(full, mask, lane_id);
            return (page * WS + lane_id) * WS + 31 - __clz(hits);
        }
    }
    return -1;
}

template<int K>
__global__ void query(const float* fv, const int* ids, const unsigned* table, const unsigned char* codes,
                      const unsigned* live, unsigned* next, int* pred, int* fronts, int* assigned,
                      int n, int m, int words, int rank, const Directory* root) {
    const int i = blockIdx.x * (blockDim.x / WS) + threadIdx.x / WS;
    if (i >= root->window.feasible || root->degenerate || (live && !(live[i / WS] & (1u << (i % WS))))) return;
    const bool leader = threadIdx.x % WS == 0;
    const int stop = min(root->window.feasible, __shfl_sync(full, leader ? pred[i] : 0, 0));
    const bool retry = !live || !(live[stop / WS] & (1u << (stop % WS)));
    const int w = retry ? search<K>(fv, ids, table, codes, live, i, stop, words, n, m) : stop;
    if (leader) {
        if (w < 0) {
            fronts[ids[i]] = rank;
            atomicAdd(assigned, 1);
        } else {
            if (retry) pred[i] = w;
            atomicOr(next + i / WS, 1u << (i % WS));
        }
    }
}

// Compile a fixed number of bounds per warp. The dominance predicate
// always covers all m objectives, even when the index is capped.
template<int K = axes, typename Launch>
inline void specialize(int k, Launch launch) {
    if constexpr (K > 2) {
        if (k < K) return specialize<K - 1>(k, launch);
    }
    launch(std::integral_constant<int, K>{});
}

inline int rank(const float* cv, const float* fv, int* ids, int* fronts, int* assigned,
                int m, int n, int needed, cudaMemPool_t pool, cudaStream_t stream) {
    const int k = std::min(m, axes);
    const int stride = ((n + 511) / 512) * 512, words = stride / WS;
    const size_t entries = size_t(k) * levels * words;
    unsigned* table;
    const size_t bytes = (entries + 2 * words + n) * sizeof(unsigned) + size_t(k) * stride;
    // The compact point tree needs no per-axis table. It remains an
    // exact fallback if the pool cannot fit this optional acceleration.
    const cudaError_t allocation = cudaMallocFromPoolAsync(&table, bytes + sizeof(Directory), pool, stream);
    if (allocation == cudaErrorMemoryAllocation) {
        const cudaError_t last = cudaGetLastError();
        if (last != cudaErrorMemoryAllocation) CUDA_CHECK(last);
        return -1;
    }
    CUDA_CHECK(allocation);
    unsigned* live = table + entries;
    unsigned* next = live + words;
    auto* root = reinterpret_cast<Directory*>(next + words);
    auto* pred = reinterpret_cast<int*>(root + 1);
    auto* codes = reinterpret_cast<unsigned char*>(pred + n);
    // Disjoint lifetimes. The sampled cuts and the raw codes expire
    // before the prefix masks occupy the same allocation.
    auto* raw = reinterpret_cast<unsigned char*>(table + 128 * k);
    // Clear the initial successor mask and all counters in one operation.
    CUDA_CHECK(cudaMemsetAsync(next, 0, size_t(words) * sizeof(unsigned) + sizeof(Directory), stream));
    front_index::sample_values<<<k, 128, 0, stream>>>(fv, table, n, m);
    // For at most eight pages the saved reads do not amortize a
    // directory scan and a separate scatter.
    if (n <= 8 * WS * WS) {
        classify<true><<<stride / 256, 256, 0, stream>>>(cv, fv, table, codes, root, fronts, ids, pred, n, m, k, stride);
    } else {
        classify<false><<<stride / 256, 256, 0, stream>>>(cv, fv, table, raw, root, fronts, ids, pred, n, m, k, n);
        offsets<<<1, 256, 0, stream>>>(root);
        scatter<<<stride / 256, 256, 0, stream>>>(root, fronts, raw, codes, ids, pred, n, k, stride);
    }
    front_index::build_masks<levels, true><<<dim3(stride / 512, k), 256, 0, stream>>>(codes, table, stride);
    int count = 0;
    int level = extract_fronts(fronts, assigned, &root->window, n, needed, stream, [&](int rank, int* width) {
        if (rank) CUDA_CHECK(cudaMemsetAsync(next, 0, size_t(words) * sizeof(unsigned), stream));
        specialize(k, [&](auto dims) {
            query<decltype(dims)::value><<<(n + 3) / 4, 128, 0, stream>>>(
                fv, ids, table, codes, rank ? live : nullptr, next, pred, fronts, width, n, m, words, rank, root);
        });
        std::swap(live, next);
    }, [](int layer, int total) { return layer || total >= 8; }, &count);
    CUDA_CHECK(cudaFreeAsync(table, stream));
    if (level < 0 && count) return -1;
    if (needed > count)
        level = rank_cv(cv, ids + count, fronts, assigned, n - count, needed - count, level + 1, false, pool, stream);
    return level;
}

} // namespace intervals
