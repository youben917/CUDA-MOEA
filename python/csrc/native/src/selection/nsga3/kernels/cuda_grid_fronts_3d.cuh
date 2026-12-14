#pragma once

// Included inside large_fronts. The first and third objectives define
// half-open cells. Sort the second objective exactly within each leaf.
// The range tree and the earlier full prefix grid share this packing,
// the immutable snapshot, and the exact checks on the leaf boundaries.
namespace ordered_3d {

constexpr int sample_count = 32768;
constexpr int compact_side = 128;
constexpr int packed_side = 1024;

// For a sparse directory the smaller interval index is cheaper to build.
inline bool worth_building(int n) { return n > 2 * compact_side * compact_side; }

constexpr int max_cell = 8192;
constexpr int chunk = 128;
static_assert(chunk % WS == 0);

struct Head {
    float z;
    int pos;
};

// The quantiles only affect locality. All equal coordinates, including
// signed zero, go into the same bin even when many pivots coincide.
__global__ void sample(const float* fv, float* values, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int j = int(size_t(i) * n / sample_count);
    values[i] = fv[j];
    values[sample_count + i] = fv[2 * size_t(n) + j];
}

// A large grid reuses the same pivots in thousands of key-building CTAs.
// Gather them once into the idle alternate ID buffer before the pair sort.
template<int side>
__global__ void pack_cuts(const float* sorted, float* packed) {
    static_assert(sample_count % side == 0 && 2 * side % block == 0);
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    packed[i] = sorted[i * (sample_count / side)];
}

template<int side>
__device__ int bin(float x, const float* values) {
    int b = 0;
    #pragma unroll
    for (int d = side / 2; d; d /= 2)
        if (values[b + d] <= x) b += d;
    return b;
}

template<int side, bool compact>
__global__ void make_keys(const float* cv, const float* fv, const float* sorted,
                          ull* keys, int* ids, int* bad, int n) {
    __shared__ float cuts[2 * side];
    // The block sampler returns all three axes. The large sampler stores
    // axes 0 and 2 consecutively, with just the pivots for the widest grid.
    constexpr int samples = compact ? front_zero_3d::bin_count : (side == packed_side ? side : sample_count);
    static_assert(samples % side == 0);
    #pragma unroll
    for (int k = threadIdx.x; k < 2 * side; k += block) {
        const int index = compact && k >= side ? k + side : k;
        cuts[k] = sorted[index * (samples / side)];
    }
    __syncthreads();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    if constexpr (compact) {
        // Two nearly constant axes indicate long ray chains. The general
        // index can certify those chains without one launch per front.
        if (!i) {
            int repeated = 0;
            for (int k = 0; k < 3; ++k)
                repeated += sorted[k * samples + samples / 32] == sorted[k * samples + 5 * samples / 32];
            if (repeated >= 2) atomicExch(bad, 1);
        }
    }
    const float x = fv[i], y = fv[2 * size_t(n) + i], z = fv[size_t(n) + i];
    if (cv[i] != FEASIBLE_CV || !isfinite(x) || !isfinite(y) || !isfinite(z)) atomicExch(bad, 1);
    const int cell = bin<side>(x, cuts) * side + bin<side>(y, cuts + side);
    keys[i] = (ull(cell) << 32) | front_zero_3d::ordered_key(z);
    ids[i] = i;
}

__global__ void init_heads(Head* heads) {
    heads[blockIdx.x * blockDim.x + threadIdx.x] = {CUDART_INF_F, 0};
}

// Keep cell bounds and ordered z before the point array reuses both
// key buffers. The unused ID buffer holds z, avoiding a third random load.
__global__ void extract_cells(const ull* keys, float* ordered_z, Head* heads, int* ends,
                              int* status, int2* tails, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int cell = int(keys[i] >> 32);
    const unsigned u = unsigned(keys[i]);
    const float z = __uint_as_float(u & 0x80000000u ? u ^ 0x80000000u : ~u);
    ordered_z[i] = z;
    if (!i || int(keys[i - 1] >> 32) != cell) {
        heads[cell] = {z, i};
        // A long cell receives additional warps for offsets relative to its
        // current live head. No more than n / chunk descriptors are needed.
        for (int k = chunk; k < max_cell && k < n - i && int(keys[i + k] >> 32) == cell; k += chunk)
            tails[atomicAdd(status + 1, 1)] = {cell, k};
    }
    if (i + 1 == n || int(keys[i + 1] >> 32) != cell) {
        ends[cell] = i + 1;
        if (i >= max_cell && int(keys[i - max_cell] >> 32) == cell) atomicExch(status, 1);
    }
}

__global__ void build(const float* fv, const float* ordered_z, const int* ids, Point* points, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const int id = ids[i];
        points[i] = {fv[id], fv[2 * size_t(n) + id], ordered_z[i], id};
    }
}

template<int side>
__global__ void __launch_bounds__(side) snapshot(Head* heads, int* starts, float* low, float* y_nodes,
                                                const Point* points, const int* ends, const int* fronts) {
    const int i = blockIdx.x * side + threadIdx.x;
    Head h = heads[i];
    if (h.pos < 0) {
        // A tail warp may have removed some or all of the next chunk.
        int j = ~h.pos;
        // Deletions from the immediately preceding query are still
        // queued. Its immutable result is already visible in fronts.
        while (j < ends[i] && (points[j].id < 0 || fronts[points[j].id] >= 0)) ++j;
        h = {j < ends[i] ? points[j].z : CUDART_INF_F, j};
        heads[i] = h;
    }
    starts[i] = h.pos;
    low[i] = h.z;
    y_nodes[i] = hierarchy_3d::reduce_line<false>({h.z, h.z}).x;
}

template<int side, bool Tree>
__global__ void __launch_bounds__(side) summarize(const float* low, const float* y_nodes,
                                                  float* x_nodes, float* nodes, Point* points,
                                                  const int* removed, const int* previous) {
    const int i = blockIdx.x + threadIdx.x * side;
    const float2 z = hierarchy_3d::reduce_line<Tree>({low[i], y_nodes[i]});
    // Transpose the tree to coalesce both stores. The comparison grid
    // reads its full rectangle prefix in row-major order.
    const int j = Tree ? int(blockIdx.x * side + threadIdx.x) : i;
    x_nodes[j] = z.x;
    nodes[j] = z.y;

    // Advance the live snapshot while building its upper levels. The leaf
    // heads above already exclude the preceding layer via the rank array.
    if (previous) {
        const int width = *previous;
        for (size_t k = j; k < size_t(width); k += side * side) points[removed[k]].id = -1;
    }
}

// A boundary leaf is strictly earlier on one axis. Its other binned
// coordinate and its sorted coordinate still need an exact FP32 check.
template<int Step>
__device__ bool check_strip(Point q, int cell, int first, int last, const float* low,
                            const int* starts, const int* ends, const Point* points) {
    const int lane = threadIdx.x % WS;
    const int i = cell - (first + lane) * Step;
    unsigned possible = __ballot_sync(full, first + lane <= last && low[i] <= q.z);
    while (possible) {
        const int j = cell - (first + __ffs(possible) - 1) * Step;
        possible &= possible - 1;
        const int end = ends[j];
        for (int base = starts[j]; base < end; base += WS) {
            const int pos = base + lane;
            const Point p = pos < end ? points[pos] : Point{0.f, 0.f, CUDART_INF_F, -1};
            const bool hit = p.id >= 0 && p.z <= q.z && (Step == 1 ? p.x <= q.x : p.y <= q.y);
            if (__any_sync(full, hit)) return true;
            if (__any_sync(full, p.z > q.z)) break;
        }
    }
    return false;
}

template<int Step, bool Tree>
__device__ bool strip(Point q, int cell, int length, const float* minima, const float* low,
                      const int* starts, const int* ends, const Point* points) {
    // The tree stores both strip minima contiguously in walk order.
    const int index = Tree ? (cell % Step) * Step + cell / Step : cell;
    for (int d = 1; d <= length && minima[index - d * (Tree ? 1 : Step)] <= q.z; d += WS)
        if (check_strip<Step>(q, cell, d, length, low, starts, ends, points)) return true;
    return false;
}

template<int side, bool Tree>
__global__ void __launch_bounds__(block, Tree ? 6 : 1) query_leaves(
        const Point* points, Head* heads, const int* starts, const int* ends, const float* low,
        int* removed, int* fronts, int* assigned, int rank, const int2* tails, int extra) {
    const int lane = threadIdx.x % WS;
    const int task = blockIdx.x * (blockDim.x / WS) + threadIdx.x / WS;
    if (task >= side * side + extra) return;
    const int2 job = task < extra ? tails[task] : make_int2(task - extra, 0);
    const int cell = job.x;
    const int x = cell / side, y = cell % side;
    constexpr int cells = side * side;
    const float *rows = low + cells, *columns = rows + cells, *nodes = columns + cells;
    // Points in the strict interior improve both binned coordinates,
    // so even equality on the remaining objective proves dominance.
    const float stop = Tree ? hierarchy_3d::interior<side>(x, y, nodes)
                            : (x && y ? nodes[cell - side - 1] : CUDART_INF_F);
    if (low[cell] >= stop) return;
    const int begin = starts[cell], end = ends[cell];
    if (job.y >= end - begin) return;
    const int first = begin + job.y;
    // Only the first warp of a cell updates its head. Every chunk still
    // checks witnesses from the entire cell, including ties in later chunks.
    bool advance = !job.y;
    for (int base = first; base < end && base < first + chunk; base += WS) {
        const int i = base + lane;
        const Point p = i < end ? points[i] : Point{0.f, 0.f, CUDART_INF_F, -1};
        bool blocked_locally = false;
        if (base > begin) {
            // Test several early live points against an entire warp at once.
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const Point a = points[begin + k];
                blocked_locally |= a.id >= 0 && dominates<false>(a, p, nullptr, 0, 3);
            }
        }
        unsigned pending = __ballot_sync(full, p.id >= 0 && p.z < stop && !blocked_locally);
        unsigned gone = 0;
        while (pending) {
            const int slot = __ffs(pending) - 1;
            pending &= pending - 1;
            Point q{__shfl_sync(full, p.x, slot), __shfl_sync(full, p.y, slot),
                    __shfl_sync(full, p.z, slot), -1};
            bool blocked = __any_sync(full, p.id >= 0 && dominates<false>(p, q, nullptr, 0, 3));
            for (int k = begin; !blocked && k < base; k += WS) {
                const Point a = points[k + lane];
                blocked = __any_sync(full, a.id >= 0 && dominates<false>(a, q, nullptr, 0, 3));
            }
            // Equal z runs can straddle a warp boundary.
            for (int k = base + WS; !blocked && k < end && points[k].z == q.z; k += WS) {
                const int pos = k + lane;
                const Point a = pos < end ? points[pos] : Point{0.f, 0.f, CUDART_INF_F, -1};
                blocked = __any_sync(full, a.id >= 0 && dominates<false>(a, q, nullptr, 0, 3));
            }
            if (!blocked && !strip<1, Tree>(q, cell, y, rows, low, starts, ends, points) &&
                !strip<side, Tree>(q, cell, x, columns, low, starts, ends, points))
                gone |= 1u << slot;
        }
        if (gone) {
            int offset = 0;
            if (!lane) offset = atomicAdd(assigned, __popc(gone));
            offset = __shfl_sync(full, offset, 0);
            if (gone & (1u << lane)) {
                fronts[p.id] = rank;
                removed[offset + __popc(gone & ((1u << lane) - 1))] = i;
            }
        }
        if (advance) {
            const unsigned left = __ballot_sync(full, p.id >= 0) & ~gone;
            if (left) {
                if (lane == __ffs(left) - 1 && i != begin) heads[cell] = {p.z, i};
                advance = false;
            } else if (!lane) {
                if (base + WS >= end) heads[cell] = {CUDART_INF_F, end};
                else if (base + WS == first + chunk) heads[cell] = {0.f, ~(first + chunk)};
            }
        }
        if (__any_sync(full, p.z >= stop)) break;
    }
}

// Try the cell method only for finite, feasible three-objective populations.
// Fall back to the existing spatial index on a concentrated cell or a
// constraint violation. The caller rebuilds the two permutations on fallback.
template<bool Tree, int side, bool compact = false>
int rank_ordered(const float* cv, const float* fv, int* fronts, int* scratch, int* assigned,
                 int n, int needed, cudaMemPool_t pool, cudaStream_t stream) {
    static_assert(side >= WS && side <= WS * WS && (side & (side - 1)) == 0);
    constexpr int cells = side * side;
    constexpr int key_bits = [] {
        int bits = 32;
        for (int k = side; k > 1; k >>= 1) bits += 2;
        return bits;
    }();
    const int grid = (n - 1) / block + 1;
    // Share one allocation across three successive uses: sampling,
    // radix ping/pong, and the packed live points of the layer loop.
    static_assert(sizeof(Point) == 2 * sizeof(ull));
    const int capacity = std::max(n, compact ? 3 * front_zero_3d::bin_count : sample_count);
    Point* points;
    CUDA_CHECK(cudaMallocFromPoolAsync(&points, size_t(capacity) * sizeof(Point), pool, stream));
    auto* first = reinterpret_cast<ull*>(points);
    cub::DoubleBuffer<ull> keys(first, first + capacity);
    cub::DoubleBuffer<int> ids(fronts, scratch);
    float* values = reinterpret_cast<float*>(keys.Current());
    float* cuts = reinterpret_cast<float*>(keys.Alternate());
    size_t bytes = 0, sort_bytes = 0;
    void* temp = nullptr;
    if constexpr (!compact)
        CUDA_CHECK(cub::DeviceRadixSort::SortKeys(nullptr, bytes, values, cuts, sample_count, 0, 32, stream));
    auto query_keys = keys;
    auto query_ids = ids;
    CUDA_CHECK(cub::DeviceRadixSort::SortPairs(nullptr, sort_bytes, query_keys, query_ids, n, 0, key_bits, stream));
    bytes = std::max(bytes, sort_bytes);
    CUDA_CHECK(cudaMallocFromPoolAsync(&temp, bytes, pool, stream));
    if constexpr (compact) {
        // Quantiles affect occupancy only. At up to 131072 merged rows
        // a block sort per axis avoids two device-wide radix sorts.
        front_zero_3d::sample_boundaries<<<3, front_zero_3d::bin_count, 0, stream>>>(fv, cuts, n);
        CUDA_CHECK(cudaGetLastError());
    } else {
        sample<<<sample_count / block, block, 0, stream>>>(fv, values, n);
        for (int offset : {0, sample_count})
            CUDA_CHECK(cub::DeviceRadixSort::SortKeys(temp, bytes, values + offset, cuts + offset,
                                                      sample_count, 0, 32, stream));
        if constexpr (side == packed_side) {
            auto* packed = reinterpret_cast<float*>(ids.Alternate());
            pack_cuts<side><<<2 * side / block, block, 0, stream>>>(cuts, packed);
            cuts = packed;
        }
    }
    int* bounds;
    CUDA_CHECK(cudaMallocFromPoolAsync(&bounds, 2 * cells * sizeof(int) + sizeof(front_iteration::Window), pool, stream));
    int *ends = bounds + cells, *status = ends + cells;
    CUDA_CHECK(cudaMemsetAsync(status, 0, 2 * sizeof(int), stream));
    make_keys<side, compact><<<grid, block, 0, stream>>>(cv, fv, cuts, keys.Current(), ids.Current(), status, n);
    CUDA_CHECK(cub::DeviceRadixSort::SortPairs(temp, bytes, keys, ids, n, 0, key_bits, stream));
    CUDA_CHECK(cudaFreeAsync(temp, stream));
    Head* heads;
    int2* tails;
    CUDA_CHECK(cudaMallocFromPoolAsync(&heads, cells * sizeof(Head), pool, stream));
    CUDA_CHECK(cudaMallocFromPoolAsync(&tails, (n / chunk + 1) * sizeof(int2), pool, stream));
    init_heads<<<cells / block, block, 0, stream>>>(heads);
    float* ordered_z = reinterpret_cast<float*>(ids.Alternate());
    extract_cells<<<grid, block, 0, stream>>>(keys.Current(), ordered_z, heads, ends, status, tails, n);
    build<<<grid, block, 0, stream>>>(fv, ordered_z, ids.Current(), points, n);
    int layer = -1;
    int2 info;
    CUDA_CHECK(cudaMemcpyAsync(&info, status, sizeof(info), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    if (!info.x) {
        auto* window = reinterpret_cast<front_iteration::Window*>(status);
        float* low;
        CUDA_CHECK(cudaMallocFromPoolAsync(&low, 4 * cells * sizeof(float), pool, stream));
        float *rows = low + cells, *columns = rows + cells, *nodes = columns + cells;
        CUDA_CHECK(cudaMemsetAsync(fronts, -1, n * sizeof(int), stream));
        const int* previous = nullptr;
        // Alternate counter banks so the preceding width remains live
        // when a new batch starts. The removal log reuses the row scratch.
        layer = extract_fronts<8, true>(fronts, assigned, window, n, needed, stream, [&](int rank, int* width) {
            snapshot<side><<<side, side, 0, stream>>>(heads, bounds, low, rows, points, ends, fronts);
            summarize<side, Tree><<<side, side, 0, stream>>>(low, rows, columns, nodes, points, scratch, previous);
            constexpr int warps = block / WS;
            query_leaves<side, Tree><<<(cells + info.y + warps - 1) / warps, block, 0, stream>>>(
                points, heads, bounds, ends, low, scratch, fronts, width, rank, tails, info.y);
            previous = width;
        }, [](int rank, int total) { return rank != 7 || total >= 128; });
        CUDA_CHECK(cudaFreeAsync(low, stream));
    }
    CUDA_CHECK(cudaFreeAsync(tails, stream));
    CUDA_CHECK(cudaFreeAsync(bounds, stream));
    CUDA_CHECK(cudaFreeAsync(heads, stream));
    CUDA_CHECK(cudaFreeAsync(points, stream));
    return layer;
}

// Keep a comparable number of points per cell across population sizes.
// The cells only prune candidates. All ties use the original coordinates.
template<bool Tree>
inline int rank(const float* cv, const float* fv, int* fronts, int* scratch, int* assigned,
                int n, int needed, cudaMemPool_t pool, cudaStream_t stream) {
    if (n <= 0 || n > INT_MAX - max_cell || needed <= 0 || needed > n) return -1;
    if (n <= (1 << 17))
        return rank_ordered<Tree, compact_side, true>(cv, fv, fronts, scratch, assigned, n, needed, pool, stream);
    const auto solve = n <= (1 << 19) ? rank_ordered<Tree, 128> : n <= (1 << 21) ? rank_ordered<Tree, 256> :
                       n <= (1 << 23) ? rank_ordered<Tree, 512> : rank_ordered<Tree, packed_side>;
    return solve(cv, fv, fronts, scratch, assigned, n, needed, pool, stream);
}

}  // namespace ordered_3d
