#include "cuda_moea/core/cuda/cuda_reference_index_4d.cuh"
#include "cuda_moea/core/cuda/cuda_globals.cuh"

#include <cub/block/block_reduce.cuh>
#include <cstdint>
#include <math_constants.h>

namespace reference_index_4d {
namespace {
constexpr int build_threads = 256;
constexpr int local_capacity = 2048;
constexpr unsigned warp_mask = 0xffffffffu;

struct Shape {
    int resolution;
    int cells_per_face;
    int cell_count;
    int list_capacity;
};

Shape shape_for(int count) {
    const bool large = count > 8192;
    const int resolution = large ? 12 : 8;
    const int per_face = resolution * resolution * resolution;
    const int cell_count = 4 * per_face;
    const int average_capacity = std::min(512, 24 + count / (large ? 360 : 80));
    return {resolution, per_face, cell_count, cell_count * average_capacity};
}

struct Winner { float score; int index; };

struct Maximum {
    __device__ Winner operator()(Winner a, Winner b) const {
        return b.score > a.score || (a.score == b.score && b.index < a.index) ? b : a;
    }
};

template<int M>
__global__ void check_references(int* invalid, const float* refs, int count) {
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= count) return;
    bool valid = true;
    #pragma unroll
    for (int m = 0; m < M; ++m) valid &= fabsf(refs[size_t(m) * count + r]) <= 2.f;
    if (!valid) atomicExch(invalid, 1);
}

template<int M, typename Id>
__global__ void build_cells(int* cells, Shape shape, const float* refs, int count) {
    using Reduce = cub::BlockReduce<Winner, build_threads>;
    __shared__ typename Reduce::TempStorage scratch;
    __shared__ float anchor[M];
    __shared__ int size, offset;
    __shared__ Id candidates[local_capacity];

    const int cell = blockIdx.x;
    int* start = cells + 2;
    int* length = start + shape.cell_count;
    Id* packed = reinterpret_cast<Id*>(length + shape.cell_count);
    if (cells[1]) return;  // Queries on this reference set use the exhaustive path.

    const int face = cell / shape.cells_per_face;
    int coords = cell - face * shape.cells_per_face;
    float center[M];
    const float inv_grid = 1.f / shape.resolution;
    #pragma unroll
    for (int m = 0; m < M; ++m) {
        center[m] = 1.f;
        if (m != face) {
            center[m] = (coords % shape.resolution + .5f) * inv_grid;
            coords /= shape.resolution;
        }
    }

    const int tid = threadIdx.x;
    Winner best{-CUDART_INF_F, -1};
    for (size_t r = tid; r < size_t(count); r += build_threads) {
        float dot = 0.f;
        #pragma unroll
        for (int m = 0; m < M; ++m) dot = fmaf(center[m], refs[size_t(m) * count + r], dot);
        if (dot > best.score) best = {dot, int(r)};
    }
    const Winner seed = Reduce(scratch).Reduce(best, Maximum{});
    if (tid == 0) {
        size = 0;
        #pragma unroll
        for (int m = 0; m < M; ++m) anchor[m] = refs[size_t(m) * count + seed.index];
    }
    __syncthreads();

    // For a query divided by its largest component the face coordinate is one.
    // The other coordinates lie within half a cell of this center. Thus for
    // each r, maximize q.(r-anchor) over this box. Negative upper bounds
    // exclude a candidate even if the true query is on a cell boundary.
    for (size_t base = 0; base < size_t(count); base += build_threads) {
        size_t r = base + tid;
        bool keep = false;
        if (r < size_t(count)) {
            float dot = 0.f, width = 0.f;
            #pragma unroll
            for (int m = 0; m < M; ++m) {
                const float diff = refs[size_t(m) * count + r] - anchor[m];
                dot = fmaf(center[m], diff, dot);
                if (m != face) width += fabsf(diff);
            }
            // |reference coordinate| <= 2, M <= 6, |normalized query coordinate|
            // <= 1. Both original rounded scores, cell selection, difference
            // and upper-bound FMAs contribute < 1e-4 in q/major units.
            keep = fmaf(.5f * inv_grid, width, dot) >= -1.e-4f;
        }
        const unsigned mask = __ballot_sync(warp_mask, keep);
        if (mask) {
            const int lane = tid & 31;
            int warp_offset = 0;
            if (!lane) warp_offset = atomicAdd(&size, __popc(mask));
            warp_offset = __shfl_sync(warp_mask, warp_offset, 0);
            const int slot = warp_offset + __popc(mask & ((1u << lane) - 1u));
            if (keep && slot < local_capacity) candidates[slot] = Id(r);
        }
    }
    __syncthreads();
    if (tid == 0) {
        offset = size <= local_capacity ? atomicAdd(cells, size) : shape.list_capacity;
        length[cell] = size <= local_capacity && offset + size <= shape.list_capacity ? size : -1;
        start[cell] = offset;
    }
    __syncthreads();
    if (size <= local_capacity && offset + size <= shape.list_capacity) {
        for (int j = tid; j < size; j += build_threads) packed[offset + j] = candidates[j];
    }
}

template<int M>
__device__ __forceinline__ void evaluate(Winner& best, const float (&q)[M], float inv_norm,
                                        const float* refs, int count, int r) {
    float dot = 0.f;
    #pragma unroll
    for (int m = 0; m < M; ++m) dot = fmaf(q[m], refs[size_t(m) * count + r], dot);
    const float score = dot * inv_norm;
    if (score > best.score || (score == best.score && r < best.index)) best = {score, r};
}

template<int M, typename Id>
__global__ void associate(const int* cells, Shape shape, const float* refs, const float* fv,
                          float* angle, int* winner, int count, int population) {
    constexpr int warp = 32;
    const int i = blockIdx.x * (blockDim.x / warp) + threadIdx.x / warp;
    if (i >= population) return;
    const int lane = threadIdx.x % warp;
    float q[M], major = 0.f, norm = 0.f;
    int face = 0;
    bool nonnegative = true;
    #pragma unroll
    for (int m = 0; m < M; ++m) {
        q[m] = fv[size_t(m) * population + i];
        if (q[m] > major) { major = q[m]; face = m; }
        nonnegative &= q[m] >= 0.f;
        norm = fmaf(q[m], q[m], norm);
    }
    const float inv_norm = rsqrtf(norm + 1.e-12f);
    if (!cells[1] && nonnegative && major == 0.f) {
        if (!lane) { winner[i] = 0; angle[i] = acosf(0.f); }
        return;
    }
    const int* start = cells + 2;
    const int* lengths = start + shape.cell_count;
    const Id* candidates = nullptr;
    int length = count;
    if (!cells[1] && nonnegative && major >= 1.e-12f && major <= 1.e15f) {
        const float scale = shape.resolution / major;
        int cell = 0, stride = 1;
        #pragma unroll
        for (int m = 0; m < M; ++m) {
            if (m != face) {
                cell += min(shape.resolution - 1, __float2int_rd(q[m] * scale)) * stride;
                stride *= shape.resolution;
            }
        }
        cell += face * shape.cells_per_face;
        if (lengths[cell] >= 0) {
            candidates = reinterpret_cast<const Id*>(lengths + shape.cell_count) + start[cell];
            length = lengths[cell];
        }
    }
    Winner best{-CUDART_INF_F, -1};
    for (size_t j = lane; j < size_t(length); j += warp) {
        int r = candidates ? int(candidates[j]) : int(j);
        evaluate(best, q, inv_norm, refs, count, r);
    }
    #pragma unroll
    for (int d = 16; d; d /= 2) {
        Winner other{__shfl_down_sync(warp_mask, best.score, d),
                     __shfl_down_sync(warp_mask, best.index, d)};
        best = Maximum{}(best, other);
    }
    if (lane == 0) {
        winner[i] = best.index;
        angle[i] = best.index >= 0 ? acosf(fminf(fmaxf(best.score, 0.f), 1.f)) : CUDART_INF_F;
    }
}

template<int M>
void build(int* cells, const float* refs, int count, cudaStream_t stream) {
    const Shape shape = shape_for(count);
    CUDA_CHECK(cudaMemsetAsync(cells, 0, 2 * sizeof(int), stream));
    check_references<M><<<1 + (count - 1) / build_threads, build_threads, 0, stream>>>(cells + 1, refs, count);
    if (count <= 65536)
        build_cells<M, uint16_t><<<shape.cell_count, build_threads, 0, stream>>>(cells, shape, refs, count);
    else
        build_cells<M, uint32_t><<<shape.cell_count, build_threads, 0, stream>>>(cells, shape, refs, count);
    CUDA_CHECK(cudaGetLastError());
}

template<int M>
void launch(const int* cells, const float* refs, const float* fitness, float* angle, int* winner,
            int count, int population, cudaStream_t stream) {
    const Shape shape = shape_for(count);
    const int blocks = 1 + (population - 1) / 8;
    if (count <= 65536)
        associate<M, uint16_t><<<blocks, 256, 0, stream>>>(cells, shape, refs, fitness, angle, winner, count, population);
    else
        associate<M, uint32_t><<<blocks, 256, 0, stream>>>(cells, shape, refs, fitness, angle, winner, count, population);
    CUDA_CHECK(cudaGetLastError());
}
}

int* create(const float* refs, int count, int objectives, cudaMemPool_t pool, cudaStream_t stream) {
    if (objectives != 4 || count < 1024) return nullptr;
    const Shape shape = shape_for(count);
    const size_t bytes = (2 + 2 * shape.cell_count) * sizeof(int) +
                         size_t(shape.list_capacity) * (count <= 65536 ? sizeof(uint16_t) : sizeof(uint32_t));
    int* cells;
    CUDA_CHECK(cudaMallocFromPoolAsync(&cells, bytes, pool, stream));
    rebuild(cells, refs, count, objectives, stream);
    return cells;
}

void rebuild(int* cells, const float* refs, int count, int objectives, cudaStream_t stream) {
    if (cells && objectives == 4) build<4>(cells, refs, count, stream);
}

void assign(const int* cells, const float* refs, const float* fitness, float* angle, int* winner,
            int count, int population, int objectives, cudaStream_t stream) {
    if (population > 0 && objectives == 4)
        launch<4>(cells, refs, fitness, angle, winner, count, population, stream);
}

}
