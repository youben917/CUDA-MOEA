#pragma once

// Included inside large_fronts. A higher-dimensional node uses one prefix
// mask per axis and split, shared by every query. A bit denotes a source
// row in that node. No row-by-row adjacency matrix is materialized.
namespace intervals {

constexpr int axes = 16;
constexpr int levels = 128;
constexpr int word_levels = 32;
constexpr int page_rows = WS * WS;
static_assert(levels == 128 && front_index::bins == 2 * levels);
static_assert(levels % word_levels == 0 && word_levels == WS);

// Each page has 32 source words. Its directory has one bit per word.
// Round to the same 512-row tiles as the leaf mask builder.
__host__ __device__ inline int directory_stride(int words) {
    return ((words + 511) / 512) * 512;
}

// Interleave the seven bin bits of up to four axes. A dominator cannot
// have a larger key, even when some objectives do not enter the key.
// Equal keys must still see the entire tie, including later rows.
__device__ __forceinline__ unsigned morton_field(unsigned v, int dims) {
    if (dims == 2) {
        v = (v | (v << 4)) & 0x0f0fu;
        v = (v | (v << 2)) & 0x3333u;
        return (v | (v << 1)) & 0x5555u;
    }
    if (dims == 3) {
        v = (v | (v << 8)) & 0xf00fu;
        v = (v | (v << 4)) & 0xc30c3u;
        return (v | (v << 2)) & 0x249249u;
    }
    v = (v | (v << 12)) & 0x000f000fu;
    v = (v | (v << 6)) & 0x03030303u;
    return (v | (v << 3)) & 0x11111111u;
}

// The root partitions the population by a monotone coarse coordinate.
// A dominator must belong to an earlier bucket or the SAME bucket. Query
// the entire tie, irrespective of the order of atomic insertions within it.
struct Directory {
    int cursor[256], end[256];
    front_iteration::Window window;
    int degenerate;
};

enum class Order { Direct, Buckets, Morton };

// In a shallow index the leaves can be emitted directly. Feasible and
// infeasible rows grow from opposite ends of the same permutation.
template<Order Layout>
__global__ void classify(const float* cv, const float* fv, const unsigned* cuts, unsigned char* codes,
                         Directory* root, int* buckets, int* ids, int* pred, int n, int m, int k, int stride) {
    constexpr bool Direct = Layout == Order::Direct;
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
    const int dims = min(k, 4);
    int key = 0;
    for (int j = 0; j < k; ++j) {
        const int axis = front_index::dimension(j, m);
        const unsigned value = front_zero_3d::ordered_key(fv[size_t(axis) * n + i]);
        const unsigned* split = cuts + j * 128;
        const int code = front_index::quantile_code(value, split);
        if constexpr (Layout == Order::Morton) {
            if (j < dims) key |= morton_field(code / 2, dims) << (dims - 1 - j);
        } else if constexpr (!Direct) key += code;
        codes[size_t(j) * stride + pos] = code;
    }
    if constexpr (Layout == Order::Morton) {
        buckets[i] = feasible ? key : (1 << (7 * dims));
        ids[i] = i;
    } else if constexpr (!Direct) {
        const int bucket = feasible ? key / k : 255;
        buckets[i] = bucket;
        atomicAdd(root->end + bucket, 1);
    }
}

// The last potential witness may lie anywhere in the same Morton cell.
// Most cells are short, so test the next row and one warp ahead first.
__device__ int cell_end(const int* keys, int i, int n) {
    const int key = keys[i];
    if (i + 1 == n || keys[i + 1] != key) return i + 1;
    int lo = i + 2, hi = min(i + WS, n);
    if (hi < n && keys[hi] == key) {
        lo = hi + 1;
        hi = n;
    }
    while (lo < hi) {
        const int mid = lo + (hi - lo) / 2;
        if (keys[mid] == key) lo = mid + 1;
        else hi = mid;
    }
    return lo;
}

// Record one componentwise minimum per 32 source rows. Different rows
// may supply different minima. This can admit extra pages but never reject
// a true witness. Padding is absent from the feasible prefix.
__global__ void gather_words(const int* keys, const int* ids, const unsigned char* raw,
                             unsigned char* codes, unsigned char* minima, Directory* root,
                             int* fronts, int* pred, int n, int k, int stride, int groups) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int id = i < n ? ids[i] : 0;
    if (i < n) {
        const int invalid = 1 << (7 * min(k, 4));
        if (keys[i] < invalid && (i + 1 == n || keys[i + 1] == invalid))
            root->window.feasible = i + 1;
        pred[i] = cell_end(keys, i, n);
        fronts[i] = -1;
    }
    for (int j = 0; j < k; ++j) {
        unsigned v = i < n ? raw[size_t(j) * n + id] : 254;
        codes[size_t(j) * stride + i] = v;
#if __CUDA_ARCH__ >= 800
        v = __reduce_min_sync(full, v);
#else
        for (int d = WS / 2; d; d >>= 1) v = min(v, __shfl_down_sync(full, v, d));
#endif
        if (i % WS == 0) minima[size_t(j) * groups + i / WS] = v;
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

// One lane screens a page of 32 words. Visit the surviving pages from
// right to left so that a witness still bounds subsequent searches.
template<int K>
__device__ __forceinline__ int previous_page(const unsigned* table, const int (&rows)[K],
                                            int words, int end, int& group, unsigned& pending) {
    const int width = directory_stride(words) / WS;
    const unsigned* directory = table + size_t(K) * (levels - 1) * words;
    while (!pending && group) {
        const int page = --group * WS + threadIdx.x % WS;
        unsigned possible = page < end ? full : 0;
        #pragma unroll
        for (int j = 0; j < K; ++j) {
            if (page < width)
                possible &= directory[size_t(rows[j] / (levels / word_levels)) * width + page];
        }
        pending = __ballot_sync(full, possible != 0);
    }
    if (!pending) return -1;
    const int bit = 31 - __clz(pending);
    pending ^= 1u << bit;
    return group * WS + bit;
}

// A warp visits one 1024-row subtree at a time. Each lane intersects
// the axis bounds for 32 leaves, then checks ambiguous hits in FP32.
// Return the rightmost live witness: all positions after it have been
// ruled out forever, because future live masks are subsets of this one.
template<int K, bool Paged>
__device__ int search(const float* fv, const int* ids, const unsigned* table, const unsigned char* codes,
                      const unsigned* live, int target, int stop, int words, int n, int m) {
    const int lane = threadIdx.x % WS;
    const int stride = words * WS;
    int rows[K];
    #pragma unroll
    for (int k = 0; k < K; ++k)
        rows[k] = k * levels + codes[size_t(k) * stride + target] / (front_index::bins / levels);

    // Cache the indexed coordinates even for a partial projection.
    // Alternating from both ends must use the true dimension count.
    static_assert(K <= WS);
    const int dimensions = K == axes ? m : K;
    const int target_id = ids[target];
    const float value = lane < K ? fv[size_t(front_index::dimension(lane, dimensions)) * n + target_id] : 0.f;
    float q[K];
    #pragma unroll
    for (int k = 0; k < K; ++k) q[k] = __shfl_sync(full, value, k);
    const int end = (stop + page_rows - 1) / page_rows;
    int group = (end + WS - 1) / WS;
    unsigned pending = 0;
    int page = end;
    for (;;) {
        if constexpr (Paged) page = previous_page(table, rows, words, end, group, pending);
        else --page;
        if (page < 0) return -1;
        const int word = page * WS + lane;
        unsigned mask = word < words ? (live ? live[word] : full) : 0;
        #pragma unroll
        for (int k = 0; k < K; ++k) {
            // The paged layout uses the all-ones row of each axis for
            // its word directory. The terminal bin needs no mask read.
            if constexpr (Paged) {
                if (rows[k] % levels == levels - 1) continue;
            }
            const int row = Paged ? rows[k] - k : rows[k];
            if (word < words) mask &= table[size_t(row) * words + word];
        }
        if (word == target / WS) mask &= ~(1u << (target % WS));
        const int valid = stop - word * WS;
        if (valid < WS) mask &= valid > 0 ? (1u << valid) - 1 : 0;
        while (mask) {
            const int bit = 31 - __clz(mask);
            const int src = ids[word * WS + bit];
            // Independent reads of the cached axes precede the dynamic
            // tail. Keep ordered FP32 comparisons so NaNs cannot dominate.
            bool weak = true, strict = false;
            #pragma unroll
            for (int k = 0; k < K; ++k) {
                const float x = fv[size_t(front_index::dimension(k, dimensions)) * n + src];
                weak &= x <= q[k];
                strict |= x < q[k];
            }
            if constexpr (K == axes) {
                if (weak && front_index::dominates<K>(fv, src, target_id, n, m, strict)) break;
            } else if (weak && strict) {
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
}

template<int K, bool Paged>
__global__ void query(const float* fv, const int* ids, const unsigned* table, const unsigned char* codes,
                      const unsigned* live, unsigned* next, int* pred, int* fronts, int* assigned,
                      int n, int m, int words, int rank, const Directory* root) {
    const int i = blockIdx.x * (blockDim.x / WS) + threadIdx.x / WS;
    if (i >= root->window.feasible || root->degenerate || (live && !(live[i / WS] & (1u << (i % WS))))) return;
    const bool leader = threadIdx.x % WS == 0;
    const int stop = min(root->window.feasible, __shfl_sync(full, leader ? pred[i] : 0, 0));
    const bool retry = !live || !(live[stop / WS] & (1u << (stop % WS)));
    const int w = retry ? search<K, Paged>(fv, ids, table, codes, live, i, stop, words, n, m) : stop;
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

// At 64 pages the extra sort and directory begin to amortize. Reuse
// the future mask storage for the two key arrays, raw codes and CUB
// workspace. A toolkit needing more scratch can use the flat index.
inline bool build_pages(const float* cv, const float* fv, int* ids, int* fronts, int* pred,
                        unsigned char* codes, unsigned* table, Directory* root,
                        int n, int m, int k, int stride, cudaStream_t stream) {
    const int groups = directory_stride(stride / WS);
    const size_t leaves = size_t(k) * (levels - 1) * (stride / WS);
    auto* keys = reinterpret_cast<int*>(table + 128 * k);
    auto* sorted = keys + n;
    auto* raw = reinterpret_cast<unsigned char*>(sorted + n);
    auto* base = reinterpret_cast<unsigned char*>(table);
    const size_t offset = (size_t(raw - base) + size_t(k) * n + 255) / 256 * 256;
    const int bits = 7 * std::min(k, 4) + 1;
    size_t bytes = 0;
    CUDA_CHECK(cub::DeviceRadixSort::SortPairs(nullptr, bytes, keys, sorted, fronts, ids, n, 0, bits, stream));
    if (offset + bytes > leaves * sizeof(unsigned) || size_t(k) * groups > size_t(n) * sizeof(int))
        return false;

    classify<Order::Morton><<<stride / 256, 256, 0, stream>>>(cv, fv, table, raw, root, keys, fronts, pred, n, m, k, n);
    CUDA_CHECK(cub::DeviceRadixSort::SortPairs(base + offset, bytes, keys, sorted, fronts, ids, n, 0, bits, stream));
    // The unsorted keys have expired. Keep minima here only until the
    // directory is built, then the leaf masks can overwrite this region.
    auto* minima = reinterpret_cast<unsigned char*>(keys);
    if (groups != stride / WS) CUDA_CHECK(cudaMemsetAsync(minima, 254, size_t(k) * groups, stream));
    gather_words<<<stride / 256, 256, 0, stream>>>(sorted, ids, raw, codes, minima, root,
                                                  fronts, pred, n, k, stride, groups);
    front_index::build_masks<word_levels, true><<<dim3(groups / 512, k), 256, 0, stream>>>(
        minima, table + leaves, groups);
    front_index::build_masks<levels, true, levels - 1><<<dim3(stride / 512, k), 256, 0, stream>>>(
        codes, table, stride);
    return true;
}

inline int rank(const float* cv, const float* fv, int* ids, int* fronts, int* assigned,
                int m, int n, int needed, cudaMemPool_t pool, cudaStream_t stream) {
    const int k = std::min(m, axes);
    const int stride = ((n + 511) / 512) * 512, words = stride / WS;
    const bool use_pages = n >= 64 * page_rows;
    // With a whole number of directory tiles the word masks fit exactly
    // in the omitted last leaf row. Only the final partial tile pads out.
    const int padding = use_pages ? directory_stride(words) - words : 0;
    const size_t entries = size_t(k) * (size_t(levels) * words + padding);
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
    if (n <= 8 * page_rows)
        front_index::sample_values<128, 1><<<k, 128, 0, stream>>>(fv, table, n, m);
    else
        front_index::sample_values<256, 4><<<k, 256, 0, stream>>>(fv, table, n, m);
    const bool paged = use_pages && build_pages(cv, fv, ids, fronts, pred, codes, table, root,
                                                n, m, k, stride, stream);
    // For at most eight pages the saved reads do not amortize a
    // directory scan and a separate scatter.
    if (!paged) {
        if (n <= 8 * page_rows) {
            classify<Order::Direct><<<stride / 256, 256, 0, stream>>>(
                cv, fv, table, codes, root, fronts, ids, pred, n, m, k, stride);
        } else {
            classify<Order::Buckets><<<stride / 256, 256, 0, stream>>>(
                cv, fv, table, raw, root, fronts, ids, pred, n, m, k, n);
            offsets<<<1, 256, 0, stream>>>(root);
            scatter<<<stride / 256, 256, 0, stream>>>(root, fronts, raw, codes, ids, pred, n, k, stride);
        }
        front_index::build_masks<levels, true><<<dim3(stride / 512, k), 256, 0, stream>>>(codes, table, stride);
    }
    int count = 0;
    int level = extract_fronts(fronts, assigned, &root->window, n, needed, stream, [&](int rank, int* width) {
        if (rank) CUDA_CHECK(cudaMemsetAsync(next, 0, size_t(words) * sizeof(unsigned), stream));
        specialize(k, [&](auto dims) {
            constexpr int K = decltype(dims)::value;
            const auto kernel = paged ? query<K, true> : query<K, false>;
            kernel<<<(n + 3) / 4, 128, 0, stream>>>(fv, ids, table, codes, rank ? live : nullptr,
                next, pred, fronts, width, n, m, words, rank, root);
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
