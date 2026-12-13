#pragma once

// Included inside large_fronts. A node spans an interval in (x,y)
// order and stores one live witness of minimum (y,x). Every source in
// a left sibling already satisfies x <= target.x. Its witness therefore
// proves or rules out dominance with a single strict comparison, even
// for equal y, duplicate points and signed zero. The key is lossless.
namespace hierarchy_2d {

constexpr int threads = block;
constexpr int warps = threads / WS;

struct Progress {
    int parity[2];
    int rejected;
    int layers;  // Zero until the requested complete layer has been reached.
    front_iteration::Window window;
};

// Each lane visits its sibling at every level. Only left siblings can
// contain a dominator. The second reduction builds the enclosing node.
template<int Width>
__device__ ull ascend(ull& node, int lane) {
    ull bound = ~0ULL;
    #pragma unroll
    for (int bit = 1; bit < Width; bit *= 2) {
        const ull sibling = __shfl_xor_sync(full, node, bit);
        if (lane & bit) bound = min(bound, sibling);
        node = min(node, sibling);
    }
    return bound;
}

__device__ ull swap_axes(ull xy) {
    return (xy << 32) | (xy >> 32);
}

// A CTA owns an ordered subtree. Each lane receives the bound inside
// its warp. The enclosing left siblings are shared by the whole warp.
__device__ ull local_siblings(ull node, ull* children, ull* root) {
    const int warp = threadIdx.x / WS, lane = threadIdx.x % WS;
    const ull bound = ascend<WS>(node, lane);
    if (!lane) children[warp] = node;
    __syncthreads();
    if (!warp) {
        ull child = lane < warps ? children[lane] : ~0ULL;
        const ull left = ascend<warps>(child, lane);
        if (lane < warps) children[lane] = left;
        if (!lane && root) *root = child;
    }
    return bound;
}

// Alternate root snapshots and cumulative counts. After a single grid
// barrier the previous count is complete, and no block can overwrite a
// node or a count still being read by a peer.
template<int Rows>
__global__ void peel_tree(const ull* xy, const int* ids, ull* roots, Progress* state,
                          int* fronts, int* assigned, int n, int needed) {
    if (state->rejected) return;
    const auto grid = cooperative_groups::this_grid();
    const int first = (blockIdx.x * threads + threadIdx.x) * Rows;
    ull keys[Rows];
    #pragma unroll
    for (int j = 0; j < Rows; ++j) {
        const ull key = first + j < n ? xy[first + j] : ~0ULL;
        keys[j] = swap_axes(key);
    }
    using Reduce = cub::BlockReduce<ull, threads>;
    using Sum = cub::BlockReduce<int, threads>;
    __shared__ typename Reduce::TempStorage reduce;
    __shared__ typename Sum::TempStorage sum;
    __shared__ ull children[warps], prior;
    int previous = 0;
    for (int layer = 0;; ++layer) {
        ull* snapshot = roots + (layer & 1) * gridDim.x;
        ull node = keys[0];
        #pragma unroll
        for (int j = 1; j < Rows; ++j) node = min(node, keys[j]);
        ull bound = local_siblings(node, children, snapshot + blockIdx.x);
        grid.sync();
        const int other = state->parity[(layer & 1) ^ 1];
        const int done = previous + other;
        if (done >= needed) {
            if (!first) {
                *assigned = done;
                state->layers = layer;
            }
            return;
        }
        if (layer == 8 && done < 32) return;
        previous = other;
        ull sibling = ~0ULL;
        for (int j = threadIdx.x; j < blockIdx.x; j += threads) sibling = min(sibling, snapshot[j]);
        sibling = Reduce(reduce).Reduce(sibling, cub::Min{});
        if (!threadIdx.x) prior = sibling;
        __syncthreads();
        bound = min(bound, min(prior, children[threadIdx.x / WS]));
        int removed = 0;
        #pragma unroll
        for (int j = 0; j < Rows; ++j) {
            const ull key = keys[j];
            if (key != ~0ULL && key <= bound) {
                fronts[ids[first + j]] = layer;
                keys[j] = ~0ULL;
                ++removed;
            }
            bound = min(bound, key);
        }
        const int width = Rows == 1 ? __syncthreads_count(removed) : Sum(sum).Sum(removed);
        if (!threadIdx.x && width) atomicAdd(state->parity + (layer & 1), width);
    }
}

// With more rows than can reside in registers, retain two snapshots of
// CTA witnesses and rebuild only their 32-way ancestors between layers.
using Min = cub::BlockReduce<ull, threads>;

__global__ void build_leaves(ull* keys, ull* leaves, int n) {
    const int i = blockIdx.x * threads + threadIdx.x;
    ull key = ~0ULL;
    if (i < n) keys[i] = key = swap_axes(keys[i]);
    __shared__ Min::TempStorage temp;
    const ull root = Min(temp).Reduce(key, cub::Min{});
    if (!threadIdx.x) leaves[blockIdx.x] = root;
}

__global__ void build_parents(const ull* children, ull* parents, int count) {
    const int i = blockIdx.x * threads + threadIdx.x;
    if (i / WS * WS >= count) return;
    ull key = i < count ? children[i] : ~0ULL;
    for (int d = WS / 2; d; d /= 2) key = min(key, __shfl_down_sync(full, key, d));
    if (i % WS == 0) parents[i / WS] = key;
}

__global__ void peel_leaves(ull* keys, const int* ids, const ull* leaves, const ull* parents,
                            Layout tree, ull* next, int* fronts, int* width, int layer,
                            int n, const Progress* state) {
    if (state->rejected) return;
    const int warp = threadIdx.x / WS, lane = threadIdx.x % WS;
    const ull root = leaves[blockIdx.x];
    ull sibling = ~0ULL;
    if (warp <= tree.levels) {
        const int node = blockIdx.x >> (5 * warp);
        if (lane < node % WS) {
            const ull* group = warp ? parents + tree.base[warp - 1] : leaves;
            sibling = group[node / WS * WS + lane];
        }
    }
    __shared__ Min::TempStorage temp;
    __shared__ ull prior, children[warps];
    sibling = Min(temp).Reduce(sibling, cub::Min{});
    if (!threadIdx.x) prior = sibling;
    __syncthreads();
    // A witness strictly below the best live key dominates the entire
    // subtree. Reuse its root without even touching its point array.
    if (prior < root || root == ~0ULL) {
        if (!threadIdx.x) next[blockIdx.x] = root;
        return;
    }
    const int i = blockIdx.x * threads + threadIdx.x;
    ull key = i < n ? keys[i] : ~0ULL;
    ull bound = local_siblings(key, children, nullptr);
    __syncthreads();
    bound = min(bound, min(prior, children[warp]));
    const bool selected = key != ~0ULL && key <= bound;
    if (selected) {
        fronts[ids[i]] = layer;
        keys[i] = key = ~0ULL;
    }
    const ull replacement = Min(temp).Reduce(key, cub::Min{});
    const int removed = __syncthreads_count(selected);
    if (!threadIdx.x) {
        next[blockIdx.x] = replacement;
        atomicAdd(width, removed);
    }
}

inline int rank(const float* cv, const float* fv, int* fronts, int* scratch, int* assigned,
                int n, int needed, cudaMemPool_t pool, cudaStream_t stream) {
    auto kernel = peel_tree<1>;
    const int grid = (n - 1) / threads + 1;
    int blocks = grid;
    if (blocks > front_iteration::resident_blocks(kernel, threads)) {
        kernel = peel_tree<4>;
        blocks = (n - 1) / (4 * threads) + 1;
        if (blocks > front_iteration::resident_blocks(kernel, threads)) kernel = nullptr;
    }
    const Layout tree(grid);
    // CUB can exchange the two key buffers and the two row permutations
    // during the radix passes. The unused key buffer then holds the tree.
    ull* storage;
    const int capacity = std::max(n, 2 * grid + tree.size);
    const size_t slots = 2 * size_t(capacity);
    CUDA_CHECK(cudaMallocFromPoolAsync(&storage, slots * sizeof(ull) + sizeof(Progress), pool, stream));
    cub::DoubleBuffer<ull> xy(storage, storage + capacity);
    cub::DoubleBuffer<int> ids(scratch, fronts);
    auto* state = reinterpret_cast<Progress*>(storage + slots);
    CUDA_CHECK(cudaMemsetAsync(state, 0, sizeof(Progress), stream));
    fronts_2d::prepare<<<grid, threads, 0, stream>>>(cv, fv, xy.Current(), ids.Current(), &state->rejected, n);
    size_t bytes = 0;
    void* temp = nullptr;
    auto query_xy = xy;
    auto query_ids = ids;
    CUDA_CHECK(cub::DeviceRadixSort::SortPairs(nullptr, bytes, query_xy, query_ids, n, 0, 64, stream));
    CUDA_CHECK(cudaMallocFromPoolAsync(&temp, bytes, pool, stream));
    CUDA_CHECK(cub::DeviceRadixSort::SortPairs(temp, bytes, xy, ids, n, 0, 64, stream));
    CUDA_CHECK(cudaFreeAsync(temp, stream));
    ull *sorted = xy.Current(), *keys = xy.Alternate();
    if (ids.Current() != scratch)
        CUDA_CHECK(cudaMemcpyAsync(scratch, ids.Current(), size_t(n) * sizeof(int), cudaMemcpyDeviceToDevice, stream));
    CUDA_CHECK(cudaMemsetAsync(fronts, -1, size_t(n) * sizeof(int), stream));
    int cutoff;
    if (kernel) {
        void* args[] = {&sorted, &scratch, &keys, &state, &fronts, &assigned, &n, &needed};
        CUDA_CHECK(cudaLaunchCooperativeKernel(kernel, blocks, threads, args, 0, stream));
        cutoff = read_count(&state->layers, stream) - 1;
    } else {
        ull* parents = keys + 2 * grid;
        build_leaves<<<grid, threads, 0, stream>>>(sorted, keys, n);
        cutoff = extract_fronts<16>(fronts, assigned, &state->window, n, needed, stream, [&](int rank, int* width) {
            ull* leaves = keys + (rank & 1) * grid;
            ull* next = keys + ((rank & 1) ^ 1) * grid;
            for (int k = 0; k < tree.levels; ++k) {
                const int count = k ? tree.width[k - 1] : grid;
                const ull* children = k ? parents + tree.base[k - 1] : leaves;
                build_parents<<<(count + threads - 1) / threads, threads, 0, stream>>>(
                    children, parents + tree.base[k], count);
            }
            peel_leaves<<<grid, threads, 0, stream>>>(
                sorted, scratch, leaves, parents, tree, next, fronts, width, rank, n, state);
        }, [](int rank, int done) { return rank != 7 || done >= 32; });
    }
    CUDA_CHECK(cudaFreeAsync(storage, stream));
    return cutoff;
}

} // namespace hierarchy_2d
