#pragma once

#include "cuda_front_zero_3d.cuh"
#include "cuda_front_iteration.cuh"

namespace fronts_2d {

// Sort feasible, finite points by (x,y). In this order a point is on the
// next front precisely when its (y,x) is a non-strict prefix minimum among
// live points. Identical pairs therefore leave together, including +/-0.
static __global__ void prepare(const float* cv, const float* fv, ull* xy, int* ids, int* invalid, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float x = fv[i], y = fv[size_t(n) + i];
    if (cv[i] != FEASIBLE_CV || !isfinite(x) || !isfinite(y)) atomicExch(invalid, 1);
    xy[i] = (ull(front_zero_3d::ordered_key(x)) << 32) | front_zero_3d::ordered_key(y);
    ids[i] = i;
}

static __global__ void reverse_keys(ull* sorted, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) sorted[i] = (sorted[i] << 32) | (sorted[i] >> 32);
}

// In (x,y) order, earlier rows dominate row i exactly when their (y,x)
// key is strictly smaller. Count those keys in full sorted strips by lower
// bound and examine only the incomplete strip directly. Duplicates share a
// key and are excluded. This also preserves the legacy capacity fallback.
constexpr int strip = 256;
static __global__ void sort_strips(const ull* keys, ull* strips, int n) {
    using Sort = cub::BlockRadixSort<ull, strip / 2, 2>;
    __shared__ typename Sort::TempStorage temp;
    const int i = blockIdx.x * strip + 2 * threadIdx.x;
    ull items[2] = {i < n ? keys[i] : ~0ull, i + 1 < n ? keys[i + 1] : ~0ull};
    Sort(temp).Sort(items);
    if (i < n) strips[i] = items[0];
    if (i + 1 < n) strips[i + 1] = items[1];
}

static __global__ void count_dominators(const ull* keys, const ull* strips, ll* edges, int n) {
    const int i = (blockIdx.x * blockDim.x + threadIdx.x) / WS;
    const int lane = threadIdx.x % WS;
    if (i >= n) return;
    const ull key = keys[i];
    unsigned count = 0;
    for (int b = lane; b < i / strip; b += WS) {
        const ull* start = strips + b * strip;
        int pos = 0;
        #pragma unroll
        for (int step = strip; step; step >>= 1) {
            if (pos + step <= strip && start[pos + step - 1] < key) pos += step;
        }
        count += pos;
    }
    for (int j = i / strip * strip + lane; j < i; j += WS) count += keys[j] < key;
    for (int d = WS / 2; d; d >>= 1) count += __shfl_down_sync(~0u, count, d);
    if (!lane && count) atomicAdd(reinterpret_cast<ull*>(edges), static_cast<ull>(count));
}

static __global__ void release(ull* keys, const ull* prefix, const int* order, int* fronts,
                               int* counts, int level, int n, const int* invalid, const ll* edges, ll capacity) {
    if (*invalid || (edges && *edges > capacity)) return;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    bool selected = i < n && keys[i] != ~0ULL && keys[i] == prefix[i];
    if (selected) {
        keys[i] = ~0ULL;
        fronts[order[i]] = level;
    }
    unsigned votes = __ballot_sync(0xffffffffu, selected);
    if (votes && threadIdx.x % WS == 0) atomicAdd(counts, __popc(votes));
}

// Keep live (y,x) keys in registers when the whole grid can reside on
// the device. Each block publishes a minimum from the same live snapshot.
// All copies of a minimum are on the same front, even across block edges.
constexpr int threads = 256;
static __global__ void prefix_fronts(const ull* xy, const int* ids, ull* minima, int* fronts,
                                     int* assigned, const int* invalid, int* cutoff, int n, int needed) {
    if (*invalid) return;
    namespace cg = cooperative_groups;
    const auto grid = cg::this_grid();
    using Scan = cub::BlockScan<ull, threads>;
    using Reduce = cub::BlockReduce<ull, threads>;
    __shared__ typename Scan::TempStorage scan;
    __shared__ typename Reduce::TempStorage reduce;
    __shared__ ull before;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const ull pair = i < n ? xy[i] : ~0ULL;
    ull key = (pair << 32) | (pair >> 32);
    for (int layer = 0;; ++layer) {
        ull prefix, total;
        Scan(scan).InclusiveScan(key, prefix, cub::Min{}, total);
        if (!threadIdx.x) minima[blockIdx.x] = total;
        grid.sync();
        ull prior = ~0ULL;
        for (int j = threadIdx.x; j < blockIdx.x; j += threads) prior = min(prior, minima[j]);
        prior = Reduce(reduce).Reduce(prior, cub::Min{});
        if (!threadIdx.x) before = prior;
        __syncthreads();
        const bool selected = key != ~0ULL && key == prefix && key <= before;
        if (selected) {
            fronts[ids[i]] = layer;
            key = ~0ULL;
        }
        const int removed = __syncthreads_count(selected);
        if (!threadIdx.x && removed) atomicAdd(assigned, removed);
        grid.sync();
        if (*assigned >= needed) {
            if (!i) *cutoff = layer;
            return;
        }
        // A near-total order is better handled by the verified chain scan.
        if (layer == 7 && *assigned < 32) return;
    }
}

// A null edge counter selects the implicit path. Use the two caller
// permutations for radix sorting and keep just one batch of counts. Only
// legacy callers have a pair capacity and a bounded propagation trial.
inline int compute(const float* cv, const float* fv, int* fronts, int* assigned, int* scratch,
                   ll* edges, ll capacity, int n, int needed, cudaMemPool_t pool, cudaStream_t stream,
                   bool first_only = false) {
    constexpr int legacy_limit = 512, block = threads;
    const int grid = (n + block - 1) / block;
    const bool persistent = !edges && grid <= front_iteration::resident_blocks(prefix_fronts, threads);
    ull* workspace;
    const size_t permutation_bytes = edges ? size_t(n) * 2 * sizeof(int) : 0;
    const size_t bytes = size_t(n) * 2 * sizeof(ull) + permutation_bytes + sizeof(front_iteration::Window) + 2 * sizeof(int);
    CUDA_CHECK(cudaMallocFromPoolAsync(&workspace, bytes, pool, stream));
    ull* sorted = workspace + n;
    auto* window = reinterpret_cast<front_iteration::Window*>(sorted + n);
    int* invalid = reinterpret_cast<int*>(window + 1);
    int* ids = edges ? invalid + 2 : fronts;
    int* order = edges ? ids + n : scratch;
    CUDA_CHECK(cudaMemsetAsync(invalid, 0, sizeof(int), stream));
    prepare<<<grid, block, 0, stream>>>(cv, fv, workspace, ids, invalid, n);
    size_t sort_bytes = 0, scan_bytes = 0;
    CUDA_CHECK(cub::DeviceRadixSort::SortPairs(nullptr, sort_bytes, workspace, sorted, ids, order, n, 0, 64, stream));
    if (!persistent) CUDA_CHECK(cub::DeviceScan::InclusiveScan(nullptr, scan_bytes, sorted, workspace, cub::Min{}, n, stream));
    void* temp;
    CUDA_CHECK(cudaMallocFromPoolAsync(&temp, std::max(sort_bytes, scan_bytes), pool, stream));
    CUDA_CHECK(cub::DeviceRadixSort::SortPairs(temp, sort_bytes, workspace, sorted, ids, order, n, 0, 64, stream));
    if (!edges) CUDA_CHECK(cudaMemsetAsync(fronts, -1, size_t(n) * sizeof(int), stream));
    if (persistent) {
        int* cutoff = invalid + 1;
        CUDA_CHECK(cudaMemsetAsync(assigned, 0, sizeof(int), stream));
        CUDA_CHECK(cudaMemsetAsync(cutoff, -1, sizeof(int), stream));
        void* args[] = {&sorted, &order, &workspace, &fronts, &assigned, &invalid, &cutoff, &n, &needed};
        CUDA_CHECK(cudaLaunchCooperativeKernel(prefix_fronts, grid, threads, args, 0, stream));
        int result;
        CUDA_CHECK(cudaMemcpyAsync(&result, cutoff, sizeof(int), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaFreeAsync(temp, stream));
        CUDA_CHECK(cudaFreeAsync(workspace, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        return result;
    }
    reverse_keys<<<grid, block, 0, stream>>>(sorted, n);
    // Explicit propagation callers still need the edge count. Implicit
    // queries have no capacity bound and never enumerate dominance pairs.
    if (edges) CUDA_CHECK(cudaMemsetAsync(edges, 0, sizeof(ll), stream));
    if (edges && !first_only) {
        sort_strips<<<(n + strip - 1) / strip, strip / 2, 0, stream>>>(sorted, workspace, n);
        count_dominators<<<(n + 7) / 8, 256, 0, stream>>>(sorted, workspace, edges, n);
    }
    const int result = front_iteration::extract_fronts<16>(
        fronts, assigned, window, n, needed, stream, [&](int rank, int* width) {
            CUDA_CHECK(cub::DeviceScan::InclusiveScan(temp, scan_bytes, sorted, workspace, cub::Min{}, n, stream));
            release<<<grid, block, 0, stream>>>(sorted, workspace, order, fronts, width, rank, n, invalid, edges, capacity);
        }, [&](int rank, int total) {
            if (first_only) return false;
            return edges ? rank + 1 < legacy_limit : rank != 7 || total >= 32;
        });
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaFreeAsync(temp, stream));
    CUDA_CHECK(cudaFreeAsync(workspace, stream));
    return result;
}

} // namespace fronts_2d
