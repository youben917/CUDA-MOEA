#pragma once

// Included by cuda_ndsort.cu. None of the spatial keys participate in the
// dominance predicate. They only place nearby points in the same warp.
#include <cub/cub.cuh>
#include <math_constants.h>
#include <type_traits>
#include "cuda_front_zero_3d.cuh"
#include "cuda_fronts_2d.cuh"
#include "cuda_front_index.cuh"
#include "cuda_front_iteration.cuh"

namespace large_fronts {
constexpr unsigned full = 0xffffffffu;
constexpr int block = 256;
constexpr int samples = 1024;

struct alignas(16) Point {
    float x, y, z;
    int id;
};
struct alignas(16) Node {
    float x, y, z;
    unsigned live;
};

// A leaf contains a warp of points. Each higher node covers a warp of
// children. Even INT_MAX points need only six levels of stored nodes.
struct Layout {
    int base[6]{}, width[6]{}, levels = 0, size = 0;
    explicit Layout(int count) {
        do {
            count = (count - 1) / WS + 1;
            base[levels] = size;
            width[levels++] = count;
            size += count;
        } while (count > WS);
    }
};

__device__ int axis(int k, int m) {
    return k == 0 ? 0 : k == 1 ? min(1, m - 1) : m - 1;
}

__global__ void sample_axes(const float* fv, unsigned* pivots, int n, int m) {
    using Sort = cub::BlockRadixSort<unsigned, block, samples / block>;
    __shared__ typename Sort::TempStorage temp;
    const float* row = fv + size_t(axis(blockIdx.x, m)) * n;
    unsigned keys[samples / block];
    #pragma unroll
    for (int i = 0; i < samples / block; ++i) {
        int pos = threadIdx.x + i * block;
        keys[i] = front_zero_3d::ordered_key(row[size_t(pos) * n / samples]);
    }
    Sort(temp).SortBlockedToStriped(keys);
    #pragma unroll
    for (int i = 0; i < samples / block; ++i)
        pivots[blockIdx.x * samples + threadIdx.x + i * block] = keys[i];
}

// Interleave the quantile and high bits of the original sortable value.
// Quantiles keep the index useful for objectives on very different scales.
__device__ ull spread(const unsigned* pivots, float value) {
    unsigned key = front_zero_3d::ordered_key(value);
    unsigned pos = 0;
    #pragma unroll
    for (int step = samples / 2; step; step /= 2)
        if (pivots[pos + step] <= key) pos += step;
    ull v = (pos << 11) | (key >> 21);
    v = (v | v << 32) & 0x1f00000000ffffULL;
    v = (v | v << 16) & 0x1f0000ff0000ffULL;
    v = (v | v << 8)  & 0x100f00f00f00f00fULL;
    v = (v | v << 4)  & 0x10c30c30c30c30c3ULL;
    return (v | v << 2) & 0x1249249249249249ULL;
}

// Degenerate data may have a long chain with the same y,z. A sample
// chooses the sorting key only. The full population validates the hint.
struct Distribution {
    int feasible, ordered;
    unsigned minimum[3];
};

__global__ void choose_order(const unsigned* pivots, const float* fv, int n, int m, Distribution* dist) {
    const unsigned* y = pivots + samples;
    const unsigned* z = y + samples;
    const int repeated = int(pivots[32] == pivots[160]) + int(y[32] == y[160]) + int(z[32] == z[160]);
    const bool dense = m == 3 ? repeated >= 2 : m == 2 && repeated >= 1;
    int a = int(size_t(threadIdx.x) * n / (2 * block));
    int b = int(size_t(threadIdx.x + block) * n / (2 * block));
    bool forward = true, reverse = true;
    for (int k = 0; k < min(m, 3); ++k) {
        const float x = fv[size_t(k) * n + a], v = fv[size_t(k) * n + b];
        forward &= x <= v;
        reverse &= v <= x;
    }
    const int chain = __syncthreads_and(forward || reverse);
    if (!threadIdx.x) *dist = {0, chain ? 1 : (dense ? 2 : 0), {~0u, ~0u, ~0u}};
}

__global__ void encode(const float* cv, const float* fv, const unsigned* pivots, ull* keys,
                       int* ids, Distribution* dist, int n, int m) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const float c = i < n ? cv[i] : CUDART_NAN_F;
    unsigned valid = __ballot_sync(full, c == FEASIBLE_CV);
    if (threadIdx.x % WS == 0 && valid) atomicAdd(&dist->feasible, __popc(valid));
    if (dist->ordered == 2) {
        #pragma unroll
        for (int k = 0; k < 3; ++k) {
            const float value = i < n && c == FEASIBLE_CV ?
                (k >= m ? 0.f : fv[size_t(k) * n + i]) : CUDART_NAN_F;
            unsigned key = isnan(value) ? ~0u : front_zero_3d::ordered_key(value);
            for (int d = WS / 2; d; d /= 2) key = min(key, __shfl_down_sync(full, key, d));
            if (threadIdx.x % WS == 0) atomicMin(dist->minimum + k, key);
        }
    }
    if (i >= n) return;
    ids[i] = i;
    if (c != FEASIBLE_CV) {
        // NaN is incomparable with every infeasible CV. It shares the first
        // infeasible layer with the smallest numerical CV.
        keys[i] = (1ULL << 63) | (isnan(c) ? 0u : front_zero_3d::ordered_key(c));
    } else if (dist->ordered == 1) {
        // Every strict Pareto edge increases this integer sum, even if
        // one ULP on a small axis would disappear in a floating-point sum.
        // An int number of 32-bit keys fits below the infeasible marker.
        ull sum = 0;
        for (int k = 0; k < m; ++k)
            sum += front_zero_3d::ordered_key(fv[size_t(k) * n + i]);
        keys[i] = sum;
    } else {
        const ull x = spread(pivots, fv[i]);
        const ull y = spread(pivots + samples, fv[size_t(axis(1, m)) * n + i]);
        const ull z = spread(pivots + 2 * samples, fv[size_t(m - 1) * n + i]);
        keys[i] = (x << 2) | (y << 1) | z;
    }
}

__global__ void pack(const float* fv, const int* ids, Point* points, int n, int m, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const int id = ids[i];
    points[i] = {fv[id], fv[size_t(axis(1, m)) * n + id], m >= 3 ? fv[size_t(m - 1) * n + id] : 0.f, id};
}

template<bool Leaves, bool Ranked = false>
__global__ void summarize(const Point* points, const Node* children, Node* parents,
                          const unsigned* masks, int count, const int* ranks = nullptr) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int group = i / WS, lane = threadIdx.x % WS;
    if (group * WS >= count) return;
    float x = CUDART_INF_F, y = x, z = x;
    unsigned live;
    if constexpr (Leaves && Ranked) {
        live = i < count && ranks[i] >= 0 ? unsigned(ranks[i]) + 1 : 0;
        if (live) {
            const Point p = points[i];
            x = p.x; y = p.y; z = p.z;
        }
    } else if constexpr (Leaves) {
        live = masks ? masks[group] : __ballot_sync(full, i < count);
        if (masks && parents[group].live == live) return;
        if (live & (1u << lane)) {
            const Point p = points[i];
            x = p.x; y = p.y; z = p.z;
        }
    } else {
        const Node c = i < count ? children[i] : Node{x, y, z, 0};
        live = Ranked ? c.live : __ballot_sync(full, c.live != 0);
        if (c.live) { x = c.x; y = c.y; z = c.z; }
    }
    #pragma unroll
    for (int off = WS / 2; off > 0; off >>= 1) {
        if constexpr (Ranked) live = max(live, __shfl_down_sync(full, live, off));
        x = fminf(x, __shfl_down_sync(full, x, off));
        y = fminf(y, __shfl_down_sync(full, y, off));
        z = fminf(z, __shfl_down_sync(full, z, off));
    }
    if (!lane) parents[group] = {x, y, z, live};
}

// Every source must be no larger on every axis. A strict difference on
// any axis is sufficient, including an axis outside the spatial projection.
template<bool Projected>
__device__ bool dominates(Point p, Point q, const float* fv, int n, int m) {
    if (!(p.x <= q.x && p.y <= q.y && p.z <= q.z)) return false;
    bool strict = p.x < q.x || p.y < q.y || p.z < q.z;
    if constexpr (Projected) {
        for (int k = 2; k < m - 1; ++k) {
            const float a = fv[size_t(k) * n + p.id], b = fv[size_t(k) * n + q.id];
            if (!(a <= b)) return false;
            strict |= a < b;
        }
    }
    return strict;
}

template<bool Projected>
__device__ unsigned candidates(const Node* nodes, int first, int width, Point q, unsigned threshold) {
    const int i = first + threadIdx.x % WS;
    bool visit = false;
    if (i < width) {
        const Node c = nodes[i];
        visit = c.live > threshold && c.x <= q.x && c.y <= q.y && c.z <= q.z &&
            (Projected || c.x < q.x || c.y < q.y || c.z < q.z);
    }
    return __ballot_sync(full, visit);
}

// Warp-cooperative depth-first search. Lane k holds the remaining sibling
// mask at level k, so the traversal needs no per-thread local-memory stack.
template<bool Projected, bool Ranked = false>
__device__ int search(Point q, const Point* points, const Node* nodes, const Layout& layout,
                       const float* fv, int n, int m, const int* ranks = nullptr, int best = 0) {
    const int lane = threadIdx.x % WS;
    int level = layout.levels - 1, group = 0;
    unsigned saved = 0;
    unsigned todo = candidates<Projected>(nodes + layout.base[level], 0, layout.width[level], q, best);
    for (;;) {
        if (!todo) {
            if (++level == layout.levels) return Ranked ? best : -1;
            group /= WS;
            todo = __shfl_sync(full, saved, level);
            continue;
        }
        // Later Morton cells tend to contain closer, longer-lived witnesses.
        const int bit = 31 - __clz(todo);
        todo ^= 1u << bit;
        const int child = group * WS + bit;
        if (level) {
            if (lane == level) saved = todo;
            group = child;
            --level;
            todo = candidates<Projected>(nodes + layout.base[level], group * WS, layout.width[level], q, best);
        } else if constexpr (Ranked) {
            const int j = child * WS + lane;
            int value = best;
            if (j < n && ranks[j] >= best && dominates<false>(points[j], q, nullptr, n, m))
                value = ranks[j] + 1;
            #pragma unroll
            for (int d = WS / 2; d; d /= 2) value = max(value, __shfl_xor_sync(full, value, d));
            best = value;
        } else {
            const unsigned live = nodes[child].live;
            bool match = false;
            if (live & (1u << lane))
                match = dominates<Projected>(points[child * WS + lane], q, fv, n, m);
            const unsigned found = __ballot_sync(full, match);
            if (found) return child * WS + 31 - __clz(found);
        }
    }
}

// A layer reads one immutable tree. Deletions only take effect in the
// subsequent summarize pass. A surviving witness is still a valid proof.
template<bool Projected>
__global__ void peel(const Point* points, const Node* nodes, Layout layout, const float* fv,
                     int* pred, unsigned* next, int* fronts, int* assigned, int n, int m, int rank) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int group = i / WS, lane = threadIdx.x % WS;
    if (group >= layout.width[0]) return;
    unsigned live = nodes[group].live;
    if (!live) return;
    bool retry = (live & (1u << lane)) != 0;
    if (rank && retry) {
        const int w = pred[i];
        retry = !(nodes[w / WS].live & (1u << (w % WS)));
    }
    unsigned pending = __ballot_sync(full, retry);
    unsigned removed = 0;
    while (pending) {
        const int slot = __ffs(pending) - 1;
        pending &= pending - 1;
        const int pos = group * WS + slot;
        const Point q = points[pos];
        const int w = search<Projected>(q, points, nodes, layout, fv, n, m);
        if (w < 0) removed |= 1u << slot;
        if (lane == slot) {
            if (w < 0) fronts[q.id] = rank;
            else pred[pos] = w;
        }
    }
    if (!lane) {
        next[group] = live ^ removed;
        if (removed) atomicAdd(assigned, __popc(removed));
    }
}

__global__ void cv_heads(const float* cv, const int* ids, int* groups, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count)
        groups[i] = i > 0 && cv[ids[i - 1]] < cv[ids[i]];
}

__global__ void emit_sorted_ranks(const int* ids, const int* groups, int* fronts, int* assigned,
                          int count, int needed, int base) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const bool selected = i < count && groups[i] <= groups[needed - 1];
    if (selected) fronts[ids[i]] = base + groups[i];
    const unsigned mask = __ballot_sync(full, selected);
    if (threadIdx.x % WS == 0 && mask) atomicAdd(assigned, __popc(mask));
}

using front_iteration::read_count;
using front_iteration::extract_fronts;

// A completely ordered feasible prefix only requires a scan of strict
// changes. Verify every adjacent pair, including the non-indexed axes.
__global__ void mark_chain(const float* fv, const int* ids, int* heads, int* bad, int n, int m, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const int a = ids[i ? i - 1 : i], b = ids[i];
    bool strict = false;
    for (int k = 0; k < m; ++k) {
        const float x = fv[size_t(k) * n + a], y = fv[size_t(k) * n + b];
        if (!(x <= y)) {
            atomicExch(bad, 1);
            return;
        }
        strict |= x < y;
    }
    heads[i] = strict;
}

// An axis ray fixes all but one coordinate at the population minimum.
// Store each non-origin point on such a ray once, with its axis in the
// high word. Each distinct value on a ray adds one strict predecessor.
__device__ int ray_key(Point p, Distribution dist, unsigned (&key)[3]) {
    key[0] = front_zero_3d::ordered_key(p.x);
    key[1] = front_zero_3d::ordered_key(p.y);
    key[2] = front_zero_3d::ordered_key(p.z);
    if (isnan(p.x) || isnan(p.y) || isnan(p.z)) return -1;
    const int mask = int(key[0] != dist.minimum[0]) | (int(key[1] != dist.minimum[1]) << 1) |
                     (int(key[2] != dist.minimum[2]) << 2);
    return mask == 0 ? 3 : __popc(mask) == 1 ? __ffs(mask) - 1 : -1;
}

__global__ void collect_rays(const Point* points, ull* keys, int* origin, int n, Distribution dist) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    unsigned key[3];
    const int axis = ray_key(points[i], dist, key);
    keys[i] = axis >= 0 && axis < 3 ? (ull(axis) << 32) | key[axis] : ~0ULL;
    if (axis == 3) atomicExch(origin, 1);
}

__device__ int lower_bound(const ull* keys, int n, ull key) {
    int begin = 0;
    while (begin < n) {
        int mid = begin + (n - begin) / 2;
        if (keys[mid] < key) begin = mid + 1;
        else n = mid;
    }
    return begin;
}

__global__ void seed_rays(const Point* points, int* ranks, const ull* keys, const int* size,
                          int n, Distribution dist) {
    __shared__ int begin[4];
    if (threadIdx.x < 4)
        begin[threadIdx.x] = lower_bound(keys, size[0], ull(threadIdx.x) << 32);
    __syncthreads();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    unsigned key[3];
    const Point p = points[i];
    const int ray = ray_key(p, dist, key);
    int rank = 0;
    if (ray != 3 && !isnan(p.x) && !isnan(p.y) && !isnan(p.z)) {
        #pragma unroll
        for (int k = 0; k < 3; ++k) {
            const ull stop = ((ull(k) << 32) | key[k]) + int(k != ray);
            rank = max(rank, lower_bound(keys + begin[k], begin[k + 1] - begin[k], stop));
        }
        rank += size[1];
    }
    // A ray point's rank is already exact. Its contribution to every
    // target is included in the seeds, so never query or propagate it.
    ranks[i] = ray >= 0 ? ~rank : rank;
}

// Synchronous longest-path relaxation. A negative entry stores ~rank and
// means the previous pass already propagated this value to every target.
// Only new improvements need to appear in the next spatial index.
__global__ void raise_ranks(const Point* points, const Node* nodes, Layout layout,
                            const int* ranks, int* next, int* changed, int n, Distribution dist) {
    const int i = blockIdx.x * (blockDim.x / WS) + threadIdx.x / WS;
    if (i >= n) return;
    const Point q = points[i];
    const int old = ranks[i] < 0 ? ~ranks[i] : ranks[i];
    unsigned key[3];
    int best = old;
    if (ray_key(q, dist, key) < 0)
        best = search<false, true>(q, points, nodes, layout, nullptr, n, 3, ranks, old);
    if (threadIdx.x % WS == 0) {
        next[i] = best == old ? ~old : best;
        if (best != old) atomicExch(changed, 1);
    }
}

__global__ void restore_ranks(int* ranks, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n && ranks[i] < 0) ranks[i] = ~ranks[i];
}

__global__ void emit_ranks(const Point* points, const int* ranks, int* fronts, int* assigned, int n, int cutoff) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const bool selected = i < n && ranks[i] <= cutoff;
    if (selected) fronts[points[i].id] = ranks[i];
    const unsigned mask = __ballot_sync(full, selected);
    if (threadIdx.x % WS == 0 && mask) atomicAdd(assigned, __popc(mask));
}

inline bool prepare_rays(const Point* points, int* ranks, Distribution dist,
                         cudaMemPool_t pool, cudaStream_t stream) {
    const int n = dist.feasible, blocks = (n + block - 1) / block;
    size_t bytes = 0;
    void* temp = nullptr;
    ull *keys, *sorted;
    int* size;
    CUDA_CHECK(cudaMallocFromPoolAsync(&size, 2 * sizeof(int), pool, stream));
    CUDA_CHECK(cudaMemsetAsync(size, 0, 2 * sizeof(int), stream));
    CUDA_CHECK(cudaMallocFromPoolAsync(&keys, n * sizeof(ull), pool, stream));
    CUDA_CHECK(cudaMallocFromPoolAsync(&sorted, n * sizeof(ull), pool, stream));
    collect_rays<<<blocks, block, 0, stream>>>(points, keys, size + 1, n, dist);
    size_t unique_bytes = 0;
    CUDA_CHECK(cub::DeviceRadixSort::SortKeys(nullptr, bytes, keys, sorted, n, 0, 34, stream));
    CUDA_CHECK(cub::DeviceSelect::Unique(nullptr, unique_bytes, sorted, keys, size, n, stream));
    bytes = std::max(bytes, unique_bytes);
    CUDA_CHECK(cudaMallocFromPoolAsync(&temp, bytes, pool, stream));
    CUDA_CHECK(cub::DeviceRadixSort::SortKeys(temp, bytes, keys, sorted, n, 0, 34, stream));
    CUDA_CHECK(cub::DeviceSelect::Unique(temp, bytes, sorted, keys, size, n, stream));
    CUDA_CHECK(cudaFreeAsync(temp, stream));
    CUDA_CHECK(cudaFreeAsync(sorted, stream));
    // Skip relaxation if the sample did not yield a substantial lower bound.
    bool valid = read_count(size, stream) > 128;
    if (valid) seed_rays<<<blocks, block, 0, stream>>>(points, ranks, keys, size, n, dist);
    CUDA_CHECK(cudaFreeAsync(size, stream));
    CUDA_CHECK(cudaFreeAsync(keys, stream));
    return valid;
}

inline int rank_rays(const Point* points, int* fronts, int* assigned, Distribution dist,
                        int needed, cudaMemPool_t pool, cudaStream_t stream) {
    const int n = dist.feasible, blocks = (n + block - 1) / block;
    int *ranks, *next;
    CUDA_CHECK(cudaMallocFromPoolAsync(&ranks, n * sizeof(int), pool, stream));
    if (!prepare_rays(points, ranks, dist, pool, stream)) {
        CUDA_CHECK(cudaFreeAsync(ranks, stream));
        return -1;
    }
    int cutoff;
    const Layout layout(n);
    Node* nodes;
    CUDA_CHECK(cudaMallocFromPoolAsync(&nodes, layout.size * sizeof(Node), pool, stream));
    CUDA_CHECK(cudaMallocFromPoolAsync(&next, n * sizeof(int), pool, stream));
    for (;;) {
        summarize<true, true><<<blocks, block, 0, stream>>>(points, nullptr, nodes, nullptr, n, ranks);
        for (int k = 1; k < layout.levels; ++k) {
            const int children = layout.width[k - 1];
            summarize<false, true><<<(children + block - 1) / block, block, 0, stream>>>(
                nullptr, nodes + layout.base[k - 1], nodes + layout.base[k], nullptr, children, nullptr);
        }
        raise_ranks<<<(n + 7) / 8, 256, 0, stream>>>(points, nodes, layout, ranks, next, assigned, n, dist);
        if (!read_count(assigned, stream)) break;
        std::swap(next, ranks);
        CUDA_CHECK(cudaMemsetAsync(assigned, 0, sizeof(int), stream));
    }
    CUDA_CHECK(cudaFreeAsync(nodes, stream));
    restore_ranks<<<blocks, block, 0, stream>>>(ranks, n);
    size_t bytes = 0;
    void* temp = nullptr;
    if (needed < n) {
        CUDA_CHECK(cub::DeviceRadixSort::SortKeys(temp, bytes, ranks, next, n, 0, 31, stream));
        CUDA_CHECK(cudaMallocFromPoolAsync(&temp, bytes, pool, stream));
        CUDA_CHECK(cub::DeviceRadixSort::SortKeys(temp, bytes, ranks, next, n, 0, 31, stream));
        cutoff = read_count(next + needed - 1, stream);
    } else {
        CUDA_CHECK(cub::DeviceReduce::Max(temp, bytes, ranks, next, n, stream));
        CUDA_CHECK(cudaMallocFromPoolAsync(&temp, bytes, pool, stream));
        CUDA_CHECK(cub::DeviceReduce::Max(temp, bytes, ranks, next, n, stream));
        cutoff = read_count(next, stream);
    }
    CUDA_CHECK(cudaFreeAsync(temp, stream));
    CUDA_CHECK(cudaFreeAsync(next, stream));
    emit_ranks<<<blocks, block, 0, stream>>>(points, ranks, fronts, assigned, n, cutoff);
    CUDA_CHECK(cudaFreeAsync(ranks, stream));
    return cutoff;
}

// All feasible fronts precede the infeasible suffix. In the suffix only
// strict CV changes create new layers. Equal values leave together, and
// NaNs share the first infeasible layer as they compare less than nothing.
__global__ void cv_keys(const float* cv, const int* ids, unsigned* keys, int size) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < size) {
        const float c = cv[ids[i]];
        keys[i] = isnan(c) ? 0u : front_zero_3d::ordered_key(c);
    }
}

inline int rank_cv(const float* cv, const int* ids, int* fronts, int* assigned,
                   int size, int needed, int base, bool sorted, cudaMemPool_t pool, cudaStream_t stream) {
    const int blocks = (size + block - 1) / block;
    int* groups;
    CUDA_CHECK(cudaMallocFromPoolAsync(&groups, size_t(size) * (sorted ? 1 : 3) * sizeof(int), pool, stream));
    size_t bytes = 0;
    void* temp = nullptr;
    if (!sorted) {
        auto* keys = reinterpret_cast<unsigned*>(groups);
        int* order = groups + size_t(2) * size;
        cv_keys<<<blocks, block, 0, stream>>>(cv, ids, keys, size);
        CUDA_CHECK(cub::DeviceRadixSort::SortPairs(temp, bytes, keys, keys + size, ids, order, size, 0, 32, stream));
        CUDA_CHECK(cudaMallocFromPoolAsync(&temp, bytes, pool, stream));
        CUDA_CHECK(cub::DeviceRadixSort::SortPairs(temp, bytes, keys, keys + size, ids, order, size, 0, 32, stream));
        CUDA_CHECK(cudaFreeAsync(temp, stream));
        temp = nullptr;
        ids = order;
    }
    cv_heads<<<blocks, block, 0, stream>>>(cv, ids, groups, size);
    CUDA_CHECK(cub::DeviceScan::InclusiveSum(temp, bytes, groups, groups, size, stream));
    CUDA_CHECK(cudaMallocFromPoolAsync(&temp, bytes, pool, stream));
    CUDA_CHECK(cub::DeviceScan::InclusiveSum(temp, bytes, groups, groups, size, stream));
    CUDA_CHECK(cudaFreeAsync(temp, stream));
    emit_sorted_ranks<<<blocks, block, 0, stream>>>(ids, groups, fronts, assigned, size, needed, base);
    const int layer = base + read_count(groups + needed - 1, stream);
    CUDA_CHECK(cudaFreeAsync(groups, stream));
    return layer;
}

#include "cuda_interval_fronts.cuh"
#include "cuda_hierarchy_2d.cuh"
#include "cuda_hierarchy_3d.cuh"
#include "cuda_grid_fronts_3d.cuh"

// Rank through the complete layer covering needed rows. Both fronts and
// scratch contain n ints. Later layers remain -1. No edge list is built.
inline int rank_points(const float* cv, const float* fv, int* fronts, int* scratch, int* assigned,
                     int m, int n, int needed, cudaMemPool_t pool, cudaStream_t stream) {
    const int grid = (n + block - 1) / block;
    unsigned* pivots;
    Distribution *dist, info;
    ull *keys, *sorted;
    CUDA_CHECK(cudaMallocFromPoolAsync(&keys, n * sizeof(ull), pool, stream));
    CUDA_CHECK(cudaMallocFromPoolAsync(&sorted, n * sizeof(ull), pool, stream));
    CUDA_CHECK(cudaMallocFromPoolAsync(&dist, sizeof(Distribution), pool, stream));
    CUDA_CHECK(cudaMallocFromPoolAsync(&pivots, 3 * samples * sizeof(unsigned), pool, stream));
    sample_axes<<<3, block, 0, stream>>>(fv, pivots, n, m);
    choose_order<<<1, block, 0, stream>>>(pivots, fv, n, m, dist);
    encode<<<grid, block, 0, stream>>>(cv, fv, pivots, keys, fronts, dist, n, m);
    CUDA_CHECK(cudaFreeAsync(pivots, stream));
    void* temp = nullptr;
    size_t bytes = 0;
    CUDA_CHECK(cub::DeviceRadixSort::SortPairs(temp, bytes, keys, sorted, fronts, scratch, n, 0, 64, stream));
    CUDA_CHECK(cudaMallocFromPoolAsync(&temp, bytes, pool, stream));
    CUDA_CHECK(cub::DeviceRadixSort::SortPairs(temp, bytes, keys, sorted, fronts, scratch, n, 0, 64, stream));
    CUDA_CHECK(cudaFreeAsync(temp, stream));
    CUDA_CHECK(cudaFreeAsync(keys, stream));
    CUDA_CHECK(cudaFreeAsync(sorted, stream));
    CUDA_CHECK(cudaMemcpyAsync(&info, dist, sizeof(info), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaFreeAsync(dist, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const int count = info.feasible;
    CUDA_CHECK(cudaMemsetAsync(fronts, -1, n * sizeof(int), stream));
    CUDA_CHECK(cudaMemsetAsync(assigned, 0, sizeof(int), stream));
    int layer = -1;
    if (count && info.ordered == 1) {
        int* ranks;
        CUDA_CHECK(cudaMallocFromPoolAsync(&ranks, size_t(count) * sizeof(int), pool, stream));
        mark_chain<<<grid, block, 0, stream>>>(fv, scratch, ranks, assigned, n, m, count);
        if (!read_count(assigned, stream)) {
            temp = nullptr;
            CUDA_CHECK(cub::DeviceScan::InclusiveSum(temp, bytes, ranks, ranks, count, stream));
            CUDA_CHECK(cudaMallocFromPoolAsync(&temp, bytes, pool, stream));
            CUDA_CHECK(cub::DeviceScan::InclusiveSum(temp, bytes, ranks, ranks, count, stream));
            CUDA_CHECK(cudaFreeAsync(temp, stream));
            const int target = std::min(needed, count);
            emit_sorted_ranks<<<grid, block, 0, stream>>>(scratch, ranks, fronts, assigned, count, target, 0);
            layer = read_count(ranks + target - 1, stream);
        } else CUDA_CHECK(cudaMemsetAsync(assigned, 0, sizeof(int), stream));
        CUDA_CHECK(cudaFreeAsync(ranks, stream));
    }
    if (count && layer < 0) {
        const Layout layout(count);
        const int blocks = (count + block - 1) / block;
        Point* points;
        Node* nodes;
        unsigned* next;
        int* pred;
        CUDA_CHECK(cudaMallocFromPoolAsync(&points, count * sizeof(Point), pool, stream));
        pack<<<blocks, block, 0, stream>>>(fv, scratch, points, n, m, count);
        if (info.ordered == 2)
            layer = rank_rays(points, fronts, assigned, info, needed, pool, stream);
        if (layer < 0) {
            CUDA_CHECK(cudaMallocFromPoolAsync(&nodes, layout.size * sizeof(Node), pool, stream));
            CUDA_CHECK(cudaMallocFromPoolAsync(&next, layout.width[0] * sizeof(unsigned), pool, stream));
            CUDA_CHECK(cudaMallocFromPoolAsync(&pred, sizeof(front_iteration::Window) + count * sizeof(int), pool, stream));
            auto* window = reinterpret_cast<front_iteration::Window*>(pred + count);
            layer = extract_fronts(fronts, assigned, window, n, std::min(count, needed), stream, [&](int rank, int* width) {
                summarize<true><<<blocks, block, 0, stream>>>(points, nullptr, nodes, rank ? next : nullptr, count);
                for (int k = 1; k < layout.levels; ++k) {
                    const int children = layout.width[k - 1];
                    summarize<false><<<(children + block - 1) / block, block, 0, stream>>>(
                        nullptr, nodes + layout.base[k - 1], nodes + layout.base[k], nullptr, children);
                }
                if (m <= 3)
                    peel<false><<<blocks, block, 0, stream>>>(points, nodes, layout, fv, pred, next, fronts, width, n, m, rank);
                else
                    peel<true><<<blocks, block, 0, stream>>>(points, nodes, layout, fv, pred, next, fronts, width, n, m, rank);
            }, [](int, int) { return true; });
            if (layer < 0) throw std::runtime_error("NSGA-III ranking made no progress");
            CUDA_CHECK(cudaFreeAsync(pred, stream));
            CUDA_CHECK(cudaFreeAsync(next, stream));
            CUDA_CHECK(cudaFreeAsync(nodes, stream));
        }
        CUDA_CHECK(cudaFreeAsync(points, stream));
    }
    if (needed > count)
        layer = rank_cv(cv, scratch + count, fronts, assigned, n - count, needed - count, layer + 1, true, pool, stream);
    return layer;
}

// Both layouts perform an existence query over complete immutable
// layers. For a small directory use dense leaf masks. With more than
// three axes they also avoid the poor selectivity of a 3D projection.
// A deeper low-dimensional tree uses compact point minima instead.
inline int rank_general(const float* cv, const float* fv, int* fronts, int* scratch, int* assigned,
                        int m, int n, int needed, cudaMemPool_t pool, cudaStream_t stream,
                        bool prefer_masks = false) {
    constexpr int page_rows = WS * WS;
    constexpr int direct_pages = 128;
    if (m > 3 || (m >= 2 && (prefer_masks || n <= direct_pages * page_rows))) {
        const int cutoff = intervals::rank(cv, fv, scratch, fronts, assigned, m, n, needed, pool, stream);
        if (cutoff >= 0) return cutoff;
    }
    return rank_points(cv, fv, fronts, scratch, assigned, m, n, needed, pool, stream);
}

// Compatibility route for callers of the legacy edge-count API.
inline int rank(const float* cv, const float* fv, int* fronts, int* scratch, int* assigned,
                int m, int n, int needed, cudaMemPool_t pool, cudaStream_t stream) {
    if (m == 3 && needed < n) {
        const int cutoff = ordered_3d::rank<false>(cv, fv, fronts, scratch, assigned, n, needed, pool, stream);
        if (cutoff >= 0) return cutoff;
    }
    return rank_points(cv, fv, fronts, scratch, assigned, m, n, needed, pool, stream);
}

}  // namespace large_fronts
