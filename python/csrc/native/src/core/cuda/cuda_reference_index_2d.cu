#include "cuda_moea/core/cuda/cuda_reference_index_2d.cuh"
#include "cuda_moea/core/cuda/cuda_globals.cuh"
#include <cub/block/block_reduce.cuh>
#include <math_constants.h>

namespace reference_index_2d {
namespace {

constexpr int bins_per_face = 256;
constexpr int cells_count = 2 * bins_per_face;
constexpr int build_threads = 256;
constexpr int assign_threads = 256;

struct Winner {
    float score;
    int id;
};

struct MaxScore {
    __device__ Winner operator()(Winner a, Winner b) const {
        return (a.score > b.score || (a.score == b.score && a.id < b.id)) ? a : b;
    }
};

struct UnionRange {
    __device__ int2 operator()(int2 a, int2 b) const {
        return make_int2(min(a.x, b.x), max(a.y, b.y));
    }
};

// Each block owns one ratio interval. Das-Dennis references in two
// dimensions have consecutive IDs along the simplex. Storing the outermost
// surviving IDs also safely includes every survivor when IDs are unordered.
__global__ void build_cells(int2* cells, const float* refs, int count) {
    using SeedReduce = cub::BlockReduce<Winner, build_threads>;
    using RangeReduce = cub::BlockReduce<int2, build_threads>;
    __shared__ typename SeedReduce::TempStorage seed_scratch;
    __shared__ typename RangeReduce::TempStorage range_scratch;
    __shared__ float seed_major, seed_minor;

    const int face = blockIdx.x / bins_per_face;
    const int bin = blockIdx.x % bins_per_face;
    const float* major_refs = refs + face * count;
    const float* minor_refs = refs + (1 - face) * count;
    const float center = (bin + .5f) / bins_per_face;

    Winner best{-CUDART_INF_F, -1};
    bool invalid = false;
    for (int r = threadIdx.x; r < count; r += build_threads) {
        const float major = major_refs[r];
        const float minor = minor_refs[r];
        invalid |= !(fabsf(major) <= 2.f && fabsf(minor) <= 2.f);
        const float dot = fmaf(center, minor, major);
        if (dot > best.score) best = {dot, r};
    }
    if (__syncthreads_or(invalid)) {
        if (threadIdx.x == 0) cells[blockIdx.x] = make_int2(0, -1);
        return;
    }
    const Winner seed = SeedReduce(seed_scratch).Reduce(best, MaxScore{});
    if (threadIdx.x == 0) {
        seed_major = major_refs[seed.id];
        seed_minor = minor_refs[seed.id];
    }
    __syncthreads();

    // The exact minor/major ratio is within one FP32 ulp of the ratio used
    // to select this bin. Cover both endpoints and round the bound upwards.
    const float low = fmaxf(0.f, static_cast<float>(bin) / bins_per_face - 0x1p-23f);
    const float high = fminf(1.f, static_cast<float>(bin + 1) / bins_per_face + 0x1p-23f);
    int2 range = make_int2(count, -1);
    for (int r = threadIdx.x; r < count; r += build_threads) {
        const float diff_major = __fsub_ru(major_refs[r], seed_major);
        const float diff_minor = __fsub_ru(minor_refs[r], seed_minor);
        const float upper = __fmaf_ru(diff_minor >= 0.f ? high : low, diff_minor, diff_major);
        // Divide the operational score by the common positive major*inv_norm.
        // With |ref| <= 2, absolute rounding errors from the two FMAs and
        // the final multiply are bounded by (2+4+4)*2^-24 per reference
        // plus second-order terms. 2^-19 covers both scores, including ties.
        if (upper >= -0x1p-19f) {
            range.x = min(range.x, r);
            range.y = r;
        }
    }
    const int2 result = RangeReduce(range_scratch).Reduce(range, UnionRange{});
    if (threadIdx.x == 0) cells[blockIdx.x] = result;
}

__global__ void assign_cells(const int2* cells, const float* refs, const float* fitness,
                             float* angle, int* winner, int count, int population) {
    const int fit = blockIdx.x * (assign_threads / 32) + threadIdx.x / 32;
    if (fit >= population) return;
    const int lane = threadIdx.x % 32;
    const float x = fitness[fit];
    const float y = fitness[population + fit];
    int2 range = make_int2(0, count - 1);
    const float major = fmaxf(x, y);
    if (x >= 0.f && y >= 0.f && major >= 1.e-12f && major <= 1.e15f) {
        const int face = x >= y ? 0 : 1;
        const float ratio = __fdiv_rn(fminf(x, y), major);
        const int bin = min(bins_per_face - 1, static_cast<int>(ratio * bins_per_face));
        const int2 candidate = cells[face * bins_per_face + bin];
        if (candidate.y >= 0) range = candidate;
    } else if (x == 0.f && y == 0.f && cells[0].y >= 0) {
        if (lane == 0) {
            winner[fit] = 0;
            angle[fit] = acosf(0.f);
        }
        return;
    }

    const float norm_sq = fmaf(y, y, fmaf(x, x, 0.f));
    const float inv_norm = rsqrtf(norm_sq + 1.e-12f);
    Winner best{-CUDART_INF_F, -1};
    for (int r = range.x + lane; r <= range.y; r += 32) {
        const float dot = fmaf(y, refs[count + r], fmaf(x, refs[r], 0.f));
        const float score = dot * inv_norm;
        if (score > best.score) best = {score, r};
    }
    #pragma unroll
    for (int offset = 16; offset > 0; offset /= 2) {
        const Winner other{__shfl_down_sync(0xffffffffu, best.score, offset),
                           __shfl_down_sync(0xffffffffu, best.id, offset)};
        best = MaxScore{}(best, other);
    }
    if (lane == 0) {
        winner[fit] = best.id;
        angle[fit] = best.id >= 0 ? acosf(fminf(fmaxf(best.score, 0.f), 1.f)) : CUDART_INF_F;
    }
}

} // namespace

void rebuild(int* cells, const float* refs, int count, int objectives, cudaStream_t stream) {
    if (!cells || objectives != 2 || count <= 0) return;
    build_cells<<<cells_count, build_threads, 0, stream>>>(reinterpret_cast<int2*>(cells), refs, count);
    CUDA_CHECK(cudaGetLastError());
}

int* create(const float* refs, int count, int objectives, cudaMemPool_t pool, cudaStream_t stream) {
    if (objectives != 2 || count < 1024) return nullptr;
    int* cells;
    CUDA_CHECK(cudaMallocFromPoolAsync(&cells, cells_count * sizeof(int2), pool, stream));
    rebuild(cells, refs, count, objectives, stream);
    return cells;
}

void assign(const int* cells, const float* refs, const float* fitness, float* angle, int* winner,
            int count, int population, int objectives, cudaStream_t stream) {
    if (population <= 0 || objectives != 2) return;
    constexpr int fits_per_block = assign_threads / 32;
    assign_cells<<<(population + fits_per_block - 1) / fits_per_block, assign_threads, 0, stream>>>(
        reinterpret_cast<const int2*>(cells), refs, fitness, angle, winner, count, population);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace reference_index_2d
