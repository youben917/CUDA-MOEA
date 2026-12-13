#pragma once

#include <cub/cub.cuh>
#include <math_constants.h>
#include "cuda_moea/core/cuda/cuda_globals.cuh"

namespace front_zero_3d {

constexpr int bin_count = 256;

// Map IEEE values to unsigned keys in numerical order and coalesce signed zero.
__device__ unsigned ordered_key(float value) {
    const unsigned bits = value == 0.f ? 0u : __float_as_uint(value);
    return bits & 0x80000000u ? ~bits : bits ^ 0x80000000u;
}

struct CellMinimum {
    ull zx;  // lexicographic minimum of (z,x)
    ull zy;  // lexicographic minimum of (z,y)
};

struct Minima {
    __device__ CellMinimum operator()(CellMinimum a, CellMinimum b) const {
        return {min(a.zx, b.zx), min(a.zy, b.zy)};
    }
};

__global__ void prepare_axis_keys_kernel(const float* cv, const float* fv, unsigned* x_keys,
                                         unsigned* y_keys, int* ids, unsigned* cv_summary, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const float violation = i < n ? cv[i] : CUDART_NAN_F;
    const unsigned feasible = __ballot_sync(0xffffffffu, i < n && violation == FEASIBLE_CV);
    if (threadIdx.x % WS == 0 && feasible) atomicExch(cv_summary, 1u);
    if (i >= n) return;
    x_keys[i] = ordered_key(fv[i]);
    y_keys[i] = ordered_key(fv[n + i]);
    ids[i] = i;
    if (violation != FEASIBLE_CV && !isnan(violation)) {
        atomicMin(cv_summary + 1, ordered_key(violation));
    }
}

__device__ int upper_bound(const unsigned* values, int n, unsigned key) {
    int first = 0, last = n;
    while (first < last) {
        const int mid = first + (last - first) / 2;
        if (values[mid] <= key) first = mid + 1;
        else last = mid;
    }
    return first;
}

// Store each axis in rank order so a warp reads contiguous coordinates when it
// examines a partial bin. Equal coordinates use the end of the entire tie run.
__global__ void prepare_bins_kernel(const int* x_order, const int* y_order,
                                    const unsigned* x_sorted, const unsigned* y_sorted,
                                    const float* cv, const float* fv, float4* x_points,
                                    float4* y_points, unsigned* x_ends, unsigned* y_ends,
                                    int* x_bins, int bin_size, int n) {
    const int rank = blockIdx.x * blockDim.x + threadIdx.x;
    if (rank >= n) return;
    const int x_id = x_order[rank], y_id = y_order[rank];
    x_bins[x_id] = rank / bin_size;
    x_ends[x_id] = rank + 1 == n || x_sorted[rank + 1] != x_sorted[rank]
        ? rank + 1 : upper_bound(x_sorted, n, x_sorted[rank]);
    y_ends[y_id] = rank + 1 == n || y_sorted[rank + 1] != y_sorted[rank]
        ? rank + 1 : upper_bound(y_sorted, n, y_sorted[rank]);
    x_points[rank] = make_float4(fv[x_id], fv[n + x_id], fv[2 * n + x_id], cv[x_id] == FEASIBLE_CV);
    y_points[rank] = make_float4(fv[y_id], fv[n + y_id], fv[2 * n + y_id], cv[y_id] == FEASIBLE_CV);
}

__global__ void cell_minima_kernel(const int* y_order, const int* x_bins, const float* cv,
                                   const float* fv, CellMinimum* cells, int bin_size, int n, const int* layers = nullptr,
                                   const unsigned* y_bins = nullptr) {
    const int rank = blockIdx.x * blockDim.x + threadIdx.x;
    if (rank >= n) return;
    const int i = y_bins ? rank : y_order[rank];
    if (layers && layers[i] >= 0) return;
    const float x = fv[i], y = fv[n + i], z = fv[2 * n + i];
    if (cv[i] != FEASIBLE_CV || isnan(x) || isnan(y) || isnan(z)) return;
    const int y_bin = y_bins ? int(y_bins[i] & 255) : rank / bin_size;
    CellMinimum& cell = cells[x_bins[i] * bin_count + y_bin];
    const ull high = static_cast<ull>(ordered_key(z)) << 32;
    atomicMin(&cell.zx, high | ordered_key(x));
    atomicMin(&cell.zy, high | ordered_key(y));
}

template<bool ScanRows>
__global__ void scan_minima_kernel(CellMinimum* cells) {
    using Scan = cub::BlockScan<CellMinimum, bin_count>;
    __shared__ typename Scan::TempStorage scratch;
    const int i = ScanRows ? blockIdx.x * bin_count + threadIdx.x
                           : threadIdx.x * bin_count + blockIdx.x;
    CellMinimum value = cells[i];
    Scan(scratch).InclusiveScan(value, value, Minima{});
    cells[i] = value;
}

// One warp per target. Complete bins form a rectangle with x <= target.x and
// y <= target.y. The two minima distinguish strict dominance from an exact tie
// even when the minimum z equals target.z. Only two partial bins need a scan.
__global__ void front_zero_query_kernel(const float* cv, const float* fv,
                                        const unsigned* x_ends, const unsigned* y_ends,
                                        const float4* x_points, const float4* y_points, const CellMinimum* cells,
                                        const unsigned* cv_summary, int* has_dominator, ull* edge_bound, int bin_size, int n, const int* layers = nullptr,
                                        const unsigned* offsets = nullptr) {
    const int i = (blockIdx.x * blockDim.x + threadIdx.x) / WS;
    if (i >= n) return;
    if (layers && layers[i] >= 0) return;
    const int lane = threadIdx.x % WS;
    const float c = cv[i], x = fv[i], y = fv[n + i], z = fv[2 * n + i];
    if (c != FEASIBLE_CV || isnan(x) || isnan(y) || isnan(z)) {
        if (lane == 0) {
            has_dominator[i] = c != FEASIBLE_CV && (cv_summary[0] || (!isnan(c) && cv_summary[1] < ordered_key(c)));
            if (edge_bound && has_dominator[i]) atomicAdd(edge_bound, static_cast<ull>(n - 1));
        }
        return;
    }
    const unsigned bx = x_ends[i], by = y_ends[i];
    // A sampled bucket contains (previous pivot, pivot]. A target equal
    // to the upper pivot can safely include that entire bucket. Otherwise
    // the two boundary strips are tested with the original comparisons.
    const int x_end = offsets ? offsets[(bx & 255) + 1] : bx;
    const int y_end = offsets ? offsets[bin_count + 1 + (by & 255) + 1] : by;
    const int x_bin = offsets ? int((bx & 255) + (bx >> 8)) : x_end / bin_size;
    const int y_bin = offsets ? int((by & 255) + (by >> 8)) : y_end / bin_size;
    if (x_bin && y_bin) {
        const CellMinimum lo = cells[(x_bin - 1) * bin_count + y_bin - 1];
        const ull high = static_cast<ull>(ordered_key(z)) << 32;
        if (lo.zx < (high | ordered_key(x)) || lo.zy < (high | ordered_key(y))) {
            if (lane == 0) {
                has_dominator[i] = 1;
                if (edge_bound) atomicAdd(edge_bound, static_cast<ull>(min(x_end, y_end) - 1));
            }
            return;
        }
    }
    for (int axis = 0; axis < 2; ++axis) {
        const float4* points = axis ? y_points : x_points;
        const int end = axis ? y_end : x_end;
        const int bin = axis ? y_bin : x_bin;
        const int begin = offsets ? int(offsets[axis * (bin_count + 1) + bin]) : bin * bin_size;
        bool found = false;
        for (int rank = begin + lane; rank < end; rank += WS) {
            const float4 p = points[rank];
            found |= p.w && p.x <= x && p.y <= y && p.z <= z && (p.x < x || p.y < y || p.z < z);
        }
        if (__any_sync(0xffffffffu, found)) {
            if (lane == 0) {
                has_dominator[i] = 1;
                if (edge_bound) atomicAdd(edge_bound, static_cast<ull>(min(x_end, y_end) - 1));
            }
            return;
        }
    }
    if (lane == 0) has_dominator[i] = 0;
}

// Bound the original COO size before substituting exact Pareto layers. A
// dominating point is in a bin no higher on any axis. Ties share bins.
constexpr int hist_side = 32;
constexpr int hist_size = hist_side * hist_side * hist_side;
// For layered selection the capacity histogram and the two axis indices
// share the same quantiles. Only bucket order matters, so no device-wide
// sort of either axis is necessary.
__global__ void sample_boundaries(const float* fv, float* cuts, int n) {
    using Sort = cub::BlockRadixSort<float, bin_count, 4>;
    __shared__ typename Sort::TempStorage scratch;
    const int t = threadIdx.x;
    float samples[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) samples[j] = fv[blockIdx.x * n + size_t(4 * t + j) * n / (4 * bin_count)];
    Sort(scratch).Sort(samples);
    cuts[blockIdx.x * bin_count + t] = samples[3];
}

__global__ void histogram_points(const float* cv, const float* fv, const float* cuts,
                                 int* histogram, int* invalid, unsigned* codes, unsigned* counts, int n) {
    __shared__ float boundaries[3 * bin_count];
    for (int j = threadIdx.x; j < 3 * bin_count; j += blockDim.x) boundaries[j] = cuts[j];
    __syncthreads();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int cell = 0;
    bool valid = cv[i] == FEASIBLE_CV;
    #pragma unroll
    for (int m = 0; m < 3; ++m) {
        const float value = fv[m * n + i];
        valid &= isfinite(value);
        int low = 0;
        #pragma unroll
        for (int step = bin_count / 2; step; step >>= 1)
            if (boundaries[m * bin_count + low + step - 1] < value) low += step;
        if (m < 2) {
            // The last bucket also contains values beyond the last sample.
            const bool closed = low < bin_count - 1 && value == boundaries[m * bin_count + low];
            codes[m * n + i] = low + (closed ? bin_count : 0);
            atomicAdd(counts + m * bin_count + low, 1u);
        }
        cell = cell * hist_side + low / (bin_count / hist_side);
    }
    if (!valid) atomicExch(invalid, 1);
    atomicAdd(histogram + cell, 1);
}

__global__ void scan_axis_counts(unsigned* counts, unsigned* offsets, int n) {
    using Scan = cub::BlockScan<unsigned, bin_count>;
    __shared__ typename Scan::TempStorage temp;
    const int i = blockIdx.x * bin_count + threadIdx.x;
    unsigned prefix;
    Scan(temp).ExclusiveSum(counts[i], prefix);
    counts[i] = prefix;
    offsets[i + blockIdx.x] = prefix;
    if (!threadIdx.x) offsets[blockIdx.x * (bin_count + 1) + bin_count] = n;
}

__global__ void scatter_axis_points(const float* fv, const unsigned* codes, unsigned* cursors,
                                    int* x_bins, int* order, float4* points, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float4 point = make_float4(fv[i], fv[n + i], fv[2 * n + i], 1.f);
    x_bins[i] = codes[i] & 255;
    #pragma unroll
    for (int axis = 0; axis < 2; ++axis) {
        const unsigned bin = codes[axis * n + i] & 255;
        const int rank = axis * n + atomicAdd(cursors + axis * bin_count + bin, 1u);
        order[rank] = i;
        points[rank] = point;
    }
}

template<int Axis>
__global__ void histogram_prefix(const int* input, int* output) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    const int lane = threadIdx.x % 32;
    const int row = t / 32;
    const int i = Axis == 2 ? t : Axis == 1 ? (row / 32 * 32 + lane) * 32 + row % 32
                                            : lane * 1024 + row;
    int value = input[i];
    #pragma unroll
    for (int offset = 1; offset < 32; offset *= 2) {
        const int previous = __shfl_up_sync(0xffffffffu, value, offset);
        if (lane >= offset) value += previous;
    }
    output[i] = value;
}

__global__ void check_capacity(const int* counts, const int* prefix, ull* bound) {
    using Sum = cub::BlockReduce<ull, 256>;
    __shared__ typename Sum::TempStorage scratch;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const ull edges = counts[i] ? ull(counts[i]) * (prefix[i] - 1) : 0;
    const ull total = Sum(scratch).Sum(edges);
    if (threadIdx.x == 0) atomicAdd(bound, total);
}

__global__ void assign_layer(const int* dominated, int* layers, int* assigned, int level, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const bool selected = i < n && layers[i] < 0 && dominated[i] == 0;
    if (selected) layers[i] = level;
    const unsigned mask = __ballot_sync(0xffffffffu, selected);
    if (mask && threadIdx.x % WS == 0) atomicAdd(assigned, __popc(mask));
}

__global__ void refresh_active(const int* x_order, const int* y_order, const int* layers,
                               float4* x_points, float4* y_points, int n) {
    const int rank = blockIdx.x * blockDim.x + threadIdx.x;
    if (rank >= n) return;
    x_points[rank].w = layers[x_order[rank]] < 0;
    y_points[rank].w = layers[y_order[rank]] < 0;
}

inline int compute(const float* cv, const float* fv, int* has_dominator, int n,
                    cudaMemPool_t pool, cudaStream_t stream, ull* edge_bound = nullptr,
                   int* layers = nullptr, int* assigned = nullptr, ll capacity = 0, int limit = 0) {
    constexpr int threads = 256;
    const int grid = (n + threads - 1) / threads;
    const int bin_size = (n + bin_count - 1) / bin_count;
    unsigned* keys;
    int* indices;
    CellMinimum* cells;
    float4* points;
    const size_t key_count = layers ? 2 * size_t(n) + 2 * (bin_count + 1) : 4 * size_t(n);
    CUDA_CHECK(cudaMallocFromPoolAsync(&keys, (key_count + 2) * sizeof(unsigned), pool, stream));
    CUDA_CHECK(cudaMallocFromPoolAsync(&indices, size_t(3) * n * sizeof(int), pool, stream));
    CUDA_CHECK(cudaMallocFromPoolAsync(&cells, bin_count * bin_count * sizeof(CellMinimum), pool, stream));
    CUDA_CHECK(cudaMallocFromPoolAsync(&points, size_t(2) * n * sizeof(float4), pool, stream));
    unsigned* offsets = layers ? keys + 2 * n : nullptr;
    unsigned* cv_summary = keys + key_count;
    int* x_order = indices + n;
    int* y_order = indices + 2 * n;
    CUDA_CHECK(cudaMemsetAsync(cv_summary, 0, sizeof(unsigned), stream));
    CUDA_CHECK(cudaMemsetAsync(cv_summary + 1, 0xff, sizeof(unsigned), stream));
    int result = -1;
    void* scratch = nullptr;
    if (layers) {
        // Reuse the cell-minimum matrix here before its first use.
        int* hist = reinterpret_cast<int*>(cells);
        int* prefix = hist + hist_size;
        int* invalid = prefix + hist_size;
        float* cuts = reinterpret_cast<float*>(invalid + 1);
        CUDA_CHECK(cudaMemsetAsync(hist, 0, hist_size * sizeof(int), stream));
        CUDA_CHECK(cudaMemsetAsync(invalid, 0, sizeof(int), stream));
        CUDA_CHECK(cudaMemsetAsync(edge_bound, 0, sizeof(ull), stream));
        auto* cursors = reinterpret_cast<unsigned*>(cuts + 3 * bin_count);
        CUDA_CHECK(cudaMemsetAsync(cursors, 0, 2 * bin_count * sizeof(unsigned), stream));
        sample_boundaries<<<3, bin_count, 0, stream>>>(fv, cuts, n);
        histogram_points<<<grid, threads, 0, stream>>>(cv, fv, cuts, hist, invalid, keys, cursors, n);
        histogram_prefix<2><<<hist_size / threads, threads, 0, stream>>>(hist, prefix);
        histogram_prefix<1><<<hist_size / threads, threads, 0, stream>>>(prefix, prefix);
        histogram_prefix<0><<<hist_size / threads, threads, 0, stream>>>(prefix, prefix);
        check_capacity<<<hist_size / threads, threads, 0, stream>>>(hist, prefix, edge_bound);
        ull upper = 0;
        int bad = 0;
        CUDA_CHECK(cudaMemcpyAsync(&upper, edge_bound, sizeof(upper), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(&bad, invalid, sizeof(bad), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        if (bad || upper > static_cast<ull>(capacity)) {
            CUDA_CHECK(cudaFreeAsync(points, stream));
            CUDA_CHECK(cudaFreeAsync(cells, stream));
            CUDA_CHECK(cudaFreeAsync(indices, stream));
            CUDA_CHECK(cudaFreeAsync(keys, stream));
            return -1;
        }
        edge_bound = nullptr;
        scan_axis_counts<<<2, bin_count, 0, stream>>>(cursors, offsets, n);
        scatter_axis_points<<<grid, threads, 0, stream>>>(fv, keys, cursors, indices, x_order, points, n);
    } else {
        unsigned* x_sorted = keys + 2 * n;
        unsigned* y_sorted = keys + 3 * n;
        prepare_axis_keys_kernel<<<grid, threads, 0, stream>>>(cv, fv, keys, keys + n, indices, cv_summary, n);

        size_t bytes = 0;
        CUDA_CHECK(cub::DeviceRadixSort::SortPairs(nullptr, bytes, keys, x_sorted, indices, x_order, n, 0, 32, stream));
        CUDA_CHECK(cudaMallocFromPoolAsync(&scratch, bytes, pool, stream));
        CUDA_CHECK(cub::DeviceRadixSort::SortPairs(scratch, bytes, keys, x_sorted, indices, x_order, n, 0, 32, stream));
        CUDA_CHECK(cub::DeviceRadixSort::SortPairs(scratch, bytes, keys + n, y_sorted, indices, y_order, n, 0, 32, stream));

        // Both sorts have consumed the identity permutation. Reuse it for the inverse x bins.
        prepare_bins_kernel<<<grid, threads, 0, stream>>>(x_order, y_order, x_sorted, y_sorted, cv, fv,
                                                          points, points + n, keys, keys + n, indices, bin_size, n);
    }
    for (int level = 0; level <= limit; ++level) {
        CUDA_CHECK(cudaMemsetAsync(cells, 0xff, bin_count * bin_count * sizeof(CellMinimum), stream));
        cell_minima_kernel<<<grid, threads, 0, stream>>>(y_order, indices, cv, fv, cells, bin_size, n, layers, offsets ? keys + n : nullptr);
        scan_minima_kernel<true><<<bin_count, bin_count, 0, stream>>>(cells);
        scan_minima_kernel<false><<<bin_count, bin_count, 0, stream>>>(cells);
        if (edge_bound) CUDA_CHECK(cudaMemsetAsync(edge_bound, 0, sizeof(ull), stream));
        const int warps_per_block = threads / WS;
        front_zero_query_kernel<<<(n + warps_per_block - 1) / warps_per_block, threads, 0, stream>>>(
            cv, fv, keys, keys + n, points, points + n, cells, cv_summary, has_dominator, edge_bound, bin_size, n, layers, offsets);
        if (!layers) break;
        assign_layer<<<grid, threads, 0, stream>>>(has_dominator, layers, assigned, level, n);
        int count = 0;
        CUDA_CHECK(cudaMemcpyAsync(&count, assigned, sizeof(count), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        if (count >= n / 2) { result = level; break; }
        refresh_active<<<grid, threads, 0, stream>>>(x_order, y_order, layers, points, points + n, n);
    }
    CUDA_CHECK(cudaGetLastError());
    if (scratch) CUDA_CHECK(cudaFreeAsync(scratch, stream));
    CUDA_CHECK(cudaFreeAsync(points, stream));
    CUDA_CHECK(cudaFreeAsync(cells, stream));
    CUDA_CHECK(cudaFreeAsync(indices, stream));
    CUDA_CHECK(cudaFreeAsync(keys, stream));
    return result;
}

}  // namespace front_zero_3d
