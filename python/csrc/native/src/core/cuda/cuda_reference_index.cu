#include "cuda_moea/core/cuda/cuda_reference_index.cuh"
#include "cuda_moea/core/cuda/cuda_reference_index_2d.cuh"
#include "cuda_moea/core/cuda/cuda_reference_index_4d.cuh"
#include "cuda_moea/core/cuda/cuda_reference_lattice.cuh"
#include "cuda_moea/core/cuda/cuda_globals.cuh"
#include <cub/block/block_reduce.cuh>
#include <math_constants.h>
#include <algorithm>

namespace reference_index {
namespace {
// Build a coarse index first. Every fine cell is contained in its parent,
// so only the parent's certified candidates need to be scored again.
constexpr int coarse_resolution = 16;
constexpr int coarse_cells = 3 * coarse_resolution * coarse_resolution;
constexpr int coarse_capacity = 128 * coarse_cells;
constexpr int resolution = 64;
constexpr int cells_per_face = resolution * resolution;
constexpr int cell_count = 3 * cells_per_face;
constexpr int local_capacity = 1024;
// A compact reference ID leaves room for both levels within the old budget.
constexpr int candidate_capacity = 14 * cell_count;
// Large reference sets need more than the compact index's 16-bit lists.
// Limit each level to O(count) words. Overflow only disables pruning.
inline int wide_capacity(int count) {
    return int(std::min(8LL * count + 8 * cell_count, 1LL << 29));
}
constexpr int fine_words = 2 * cell_count + 2 + candidate_capacity;
constexpr int coarse_words = 2 * coarse_cells + 2 + coarse_capacity;
constexpr int build_threads = 256;

struct Winner {
    float score;
    int index;
};

struct Maximum {
    __device__ Winner operator()(Winner a, Winner b) const {
        return a.score > b.score || (a.score == b.score && a.index < b.index) ? a : b;
    }
};

template<int side, int capacity, typename Id = int>
__global__ void build_cells(int* lists, const float* refs, int count, const int* coarse, int budget = capacity) {
    constexpr int face_size = side * side;
    constexpr int cells = 3 * face_size;
    using Reduce = cub::BlockReduce<Winner, build_threads>;
    __shared__ typename Reduce::TempStorage scratch;
    __shared__ float anchor[3];
    __shared__ int size, invalid, offset;
    __shared__ int candidates[local_capacity];
    const int cell = blockIdx.x, face = cell / face_size;
    const int u = (face + 1) % 3, v = (face + 2) % 3;
    const int tid = threadIdx.x;
    int* starts = lists;
    int* lengths = starts + cells;
    int* cursor = lengths + cells;
    Id* packed = reinterpret_cast<Id*>(cursor + 2);
    int length = count;
    const int* subset = nullptr;
    if (coarse) {
        constexpr int ratio = side / coarse_resolution;
        const int parent = face * (coarse_cells / 3) +
            (cell / side % side / ratio) * coarse_resolution + cell % side / ratio;
        if (coarse[coarse_cells + parent] > 0) {
            length = coarse[coarse_cells + parent];
            subset = coarse + 2 * coarse_cells + 2 + coarse[parent];
        }
    }
    float center[3];
    center[face] = 1.f;
    center[u] = ((cell / side) % side + .5f) / side;
    center[v] = (cell % side + .5f) / side;
    if (tid == 0) { size = 0; invalid = 0; }
    __syncthreads();
    Winner best{-CUDART_INF_F, INT_MAX};
    for (int j = tid; j < length; j += build_threads) {
        const int r = subset ? subset[j] : j;
        float dot = 0.f;
        bool valid = true;
        #pragma unroll
        for (int m = 0; m < 3; ++m) {
            const float value = refs[m * count + r];
            valid &= fabsf(value) <= 2.f;
            dot = fmaf(center[m], value, dot);
        }
        if (!valid) atomicExch(&invalid, 1);
        if (dot > best.score) best = {dot,r};
    }
    const Winner seed = Reduce(scratch).Reduce(best, Maximum{});
    if (tid == 0 && seed.index < count) {
        #pragma unroll
        for (int m = 0; m < 3; ++m) anchor[m] = refs[m * count + seed.index];
    }
    __syncthreads();
    if (invalid) {
        if (tid == 0) { lengths[cell] = -1; atomicExch(cursor + 1, 1); }
        return;
    }
    auto eligible = [&] __device__ (int r) {
        float diff[3], dot = 0.f;
        #pragma unroll
        for (int m = 0; m < 3; ++m) {
            diff[m] = refs[m * count + r] - anchor[m];
            dot = fmaf(center[m], diff[m], dot);
        }
        // For q divided by its largest coordinate, q[face] = 1 and
        // |q[u,v]-center[u,v]| <= half a cell plus division rounding.
        // With |ref| <= 2 and |q|_inf <= 1, 2e-5 covers the errors of
        // both three-FMA scores, their final rounded products and this bound.
        const float upper = dot + (.5f / side) * (fabsf(diff[u]) + fabsf(diff[v]));
        return upper >= -2.e-5f;
    };
    for (int j = tid; j < length; j += build_threads) {
        const int r = subset ? subset[j] : j;
        if (eligible(r)) {
            const int slot = atomicAdd(&size, 1);
            if (slot < local_capacity) candidates[slot] = r;
        }
    }
    __syncthreads();
    if (tid == 0) {
        // Even a completely degenerate set cannot overflow the 32-bit
        // reservation counter (at most 12288 cells of 65536 IDs each).
        constexpr int max_length = capacity < 0 ? 65536 : local_capacity;
        offset = size <= max_length ? atomicAdd(cursor, size) : budget;
        lengths[cell] = offset + size <= budget ? size : -1;
        starts[cell] = offset;
    }
    __syncthreads();
    if (offset + size > budget) return;
    if (size <= local_capacity) {
        for (int j = tid; j < size; j += build_threads) packed[offset + j] = candidates[j];
    } else if constexpr (capacity < 0) {
        // Only unusually populated cells need the second pass. Reuse the
        // shared counter after every thread has observed the reservation.
        __syncthreads();
        if (tid == 0) size = 0;
        __syncthreads();
        for (int j = tid; j < length; j += build_threads) {
            const int r = subset ? subset[j] : j;
            if (eligible(r)) packed[offset + atomicAdd(&size, 1)] = r;
        }
    }
}

template<typename Id>
__global__ void assign_cells(const int* lists, const float* refs, const float* fv, float* angle,
                             int* winner, int count, int population) {
    const int i = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (i >= population) return;
    const int lane = threadIdx.x % 32;
    const float q[3] = {fv[i], fv[population + i], fv[2 * population + i]};
    const int face = q[0] >= q[1] && q[0] >= q[2] ? 0 : (q[1] >= q[2] ? 1 : 2);
    const float major = q[face];
    if (q[0] == 0.f && q[1] == 0.f && q[2] == 0.f && !lists[2 * cell_count + 1]) {
        if (lane == 0) { winner[i] = 0; angle[i] = acosf(0.f); }
        return;
    }
    const Id* list = nullptr;
    int length = count;
    if (q[0] >= 0.f && q[1] >= 0.f && q[2] >= 0.f && major >= 1.e-12f && major <= 1.e15f) {
        const int u = min(resolution - 1, int((q[(face + 1) % 3] / major) * resolution));
        const int v = min(resolution - 1, int((q[(face + 2) % 3] / major) * resolution));
        const int cell = face * cells_per_face + u * resolution + v;
        if (lists[cell_count + cell] >= 0) {
            list = reinterpret_cast<const Id*>(lists + 2 * cell_count + 2) + lists[cell];
            length = lists[cell_count + cell];
        }
    }
    float norm = 0.f;
    #pragma unroll
    for (int m = 0; m < 3; ++m) norm = fmaf(q[m], q[m], norm);
    const float inv_norm = rsqrtf(norm + 1.e-12f);
    Winner best{-CUDART_INF_F, -1};
    for (int j = lane; j < length; j += 32) {
        const int r = list ? list[j] : j;
        float dot = 0.f;
        #pragma unroll
        for (int m = 0; m < 3; ++m) dot = fmaf(q[m], refs[m * count + r], dot);
        const float score = dot * inv_norm;
        if (score > best.score || (score == best.score && r < best.index)) best = {score,r};
    }
    #pragma unroll
    for (int delta = 16; delta; delta /= 2) {
        Winner other{__shfl_down_sync(0xffffffffu, best.score, delta),
                     __shfl_down_sync(0xffffffffu, best.index, delta)};
        best = Maximum{}(best, other);
    }
    if (lane == 0) {
        winner[i] = best.index;
        angle[i] = best.score > -CUDART_INF_F ? acosf(fminf(fmaxf(best.score, 0.f), 1.f)) : CUDART_INF_F;
    }
}
}

void rebuild(int* cells, const float* refs, int count, cudaStream_t stream) {
    CUDA_CHECK(cudaMemsetAsync(cells + 2 * cell_count, 0, 2 * sizeof(int), stream));
    if (count > 65536) {
        const int budget = wide_capacity(count);
        auto* coarse = cells + 2 * cell_count + 2 + budget;
        CUDA_CHECK(cudaMemsetAsync(coarse + 2 * coarse_cells, 0, 2 * sizeof(int), stream));
        build_cells<coarse_resolution, -1><<<coarse_cells, build_threads, 0, stream>>>(
            coarse, refs, count, nullptr, budget);
        CUDA_CHECK(cudaGetLastError());
        build_cells<resolution, -1><<<cell_count, build_threads, 0, stream>>>(
            cells, refs, count, coarse, budget);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    auto* coarse = cells + fine_words;
    CUDA_CHECK(cudaMemsetAsync(coarse + 2 * coarse_cells, 0, 2 * sizeof(int), stream));
    build_cells<coarse_resolution, coarse_capacity><<<coarse_cells, build_threads, 0, stream>>>(
        coarse, refs, count, nullptr);
    CUDA_CHECK(cudaGetLastError());
    build_cells<resolution, 2 * candidate_capacity, unsigned short><<<cell_count, build_threads, 0, stream>>>(
        cells, refs, count, coarse);
    CUDA_CHECK(cudaGetLastError());
}

int* create(const float* refs, int count, int objectives, cudaMemPool_t pool, cudaStream_t stream) {
    if (objectives == 2) return reference_index_2d::create(refs, count, objectives, pool, stream);
    if (count >= 1024 && reference_lattice::supports(count, objectives))
        return reference_lattice::create(refs, count, objectives, pool, stream);
    if (objectives == 4) return reference_index_4d::create(refs, count, objectives, pool, stream);
    if (objectives != 3 || count < 1024) return nullptr;
    int* cells;
    const size_t words = count > 65536
        ? 2 * (size_t(cell_count) + coarse_cells + 2 + wide_capacity(count))
        : fine_words + coarse_words;
    CUDA_CHECK(cudaMallocFromPoolAsync(&cells, words * sizeof(int), pool, stream));
    rebuild(cells, refs, count, stream);
    return cells;
}

void assign(const int* cells, const float* refs, const float* fitness, float* angle, int* winner,
            int count, int population, cudaStream_t stream) {
    if (population <= 0) return;
    const int blocks = (population + 7) / 8;
    if (count > 65536)
        assign_cells<int><<<blocks, 256, 0, stream>>>(cells, refs, fitness, angle, winner, count, population);
    else
        assign_cells<unsigned short><<<blocks, 256, 0, stream>>>(cells, refs, fitness, angle, winner, count, population);
    CUDA_CHECK(cudaGetLastError());
}

void rebuild(int* cells, const float* refs, int count, int objectives, cudaStream_t stream) {
    if (objectives == 2) reference_index_2d::rebuild(cells, refs, count, objectives, stream);
    else if (objectives == 3) rebuild(cells, refs, count, stream);
    else if (reference_lattice::supports(count, objectives)) reference_lattice::rebuild(cells, refs, count, objectives, stream);
    else reference_index_4d::rebuild(cells, refs, count, objectives, stream);
}

void assign(const int* cells, const float* refs, const float* fitness, float* angle, int* winner,
            int count, int population, int objectives, cudaStream_t stream) {
    if (objectives == 2) {
        reference_index_2d::assign(cells, refs, fitness, angle, winner, count, population, objectives, stream);
    } else if (objectives == 3) {
        assign(cells, refs, fitness, angle, winner, count, population, stream);
    } else if (reference_lattice::supports(count, objectives)) {
        reference_lattice::assign(cells, refs, fitness, angle, winner, count, population, objectives, stream);
    } else {
        reference_index_4d::assign(cells, refs, fitness, angle, winner, count, population, objectives, stream);
    }
}
}
