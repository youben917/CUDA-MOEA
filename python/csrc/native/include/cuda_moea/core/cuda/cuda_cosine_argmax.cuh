#pragma once

#include <math_constants.h>

#include "cuda_moea/core/cuda/cuda_globals.cuh"

namespace cosine_argmax {

constexpr int ref_tile_size = 256;

// Compute one partial argmax per fitness vector for this 256-reference tile.
// Adjacent lanes load adjacent fitness columns. For higher objective counts,
// multiple vectors per lane reuse the same reference values from shared memory.
template<int M, int FitnessPerThread>
__global__ void tile_kernel(
    const float* __restrict__ d_ndsfv,     // (M, N_nds) normalized fitness
    const float* __restrict__ d_nrps,      // (M, N_ref) unit reference directions
    float* __restrict__ d_assoc_blkx_min,  // (ceil(N_ref / 256), N_nds) maximum cosine
    int* __restrict__ d_assoc_blkx_amin,   // corresponding reference index
    int N_nds,
    int N_ref)
{
    constexpr int threads = ref_tile_size / FitnessPerThread;
    const int first_fit = blockIdx.x * ref_tile_size + threadIdx.x;
    const int first_ref = blockIdx.y * ref_tile_size;
    __shared__ float refs[M][ref_tile_size];

    float fitness[FitnessPerThread][M];
    float inv_norm[FitnessPerThread];
    float best_cos[FitnessPerThread];
    int best_ref[FitnessPerThread];
    #pragma unroll
    for (int k = 0; k < FitnessPerThread; ++k) {
        const int fit = first_fit + k * threads;
        float norm_sq = 0.f;
        #pragma unroll
        for (int m = 0; m < M; ++m) {
            float x = fit < N_nds ? d_ndsfv[m * N_nds + fit] : 0.f;
            fitness[k][m] = x;
            norm_sq = fmaf(x, x, norm_sq);
        }
        inv_norm[k] = rsqrtf(norm_sq + 1e-12f);
        best_cos[k] = -CUDART_INF_F;
        best_ref[k] = -1;
    }

    #pragma unroll
    for (int m = 0; m < M; ++m) {
        #pragma unroll
        for (int offset = 0; offset < ref_tile_size; offset += threads) {
            const int r = offset + threadIdx.x;
            refs[m][r] = first_ref + r < N_ref ? d_nrps[m * N_ref + first_ref + r] : 0.f;
        }
    }
    __syncthreads();
    if (first_fit >= N_nds) return;

    const int ref_count = min(ref_tile_size, N_ref - first_ref);
    #pragma unroll 16
    for (int r = 0; r < ref_count; ++r) {
        float ref[M];
        #pragma unroll
        for (int m = 0; m < M; ++m) ref[m] = refs[m][r];
        #pragma unroll
        for (int k = 0; k < FitnessPerThread; ++k) {
            float dot = 0.f;
            #pragma unroll
            for (int m = 0; m < M; ++m) dot = fmaf(fitness[k][m], ref[m], dot);
            const float cosine = dot * inv_norm[k];
            // Increasing reference order keeps the first index on rounded-cosine ties.
            if (cosine > best_cos[k]) {
                best_cos[k] = cosine;
                best_ref[k] = first_ref + r;
            }
        }
    }

    #pragma unroll
    for (int k = 0; k < FitnessPerThread; ++k) {
        const int fit = first_fit + k * threads;
        if (fit < N_nds) {
            const size_t out = static_cast<size_t>(blockIdx.y) * N_nds + fit;
            d_assoc_blkx_min[out] = best_cos[k];
            d_assoc_blkx_amin[out] = best_ref[k];
        }
    }
}

// A warp scores a 256-reference tile for one individual. Stream the objective
// rows in order so register and shared-memory use are independent of M.
static __global__ void runtime_tile_kernel(
    const float* fitness, const float* refs, float* maxima, int* indices,
    int population, int ref_count, int objectives)
{
    const int individual = blockIdx.x * (blockDim.x / WS) + threadIdx.x / WS;
    if (individual >= population) return;
    const int lane = threadIdx.x % WS;
    const int first = blockIdx.y * ref_tile_size + lane;
    constexpr int per_lane = ref_tile_size / WS;
    float dots[per_lane] = {};
    float norm_sq = 0.f;
    for (int m = 0; m < objectives; ++m) {
        const float x = fitness[size_t(m) * population + individual];
        norm_sq = fmaf(x, x, norm_sq);
        #pragma unroll
        for (int k = 0; k < per_lane; ++k) {
            const int r = first + k * WS;
            if (r < ref_count) dots[k] = fmaf(x, refs[size_t(m) * ref_count + r], dots[k]);
        }
    }

    const float inv_norm = rsqrtf(norm_sq + 1.e-12f);
    float best = -CUDART_INF_F;
    int winner = -1;
    #pragma unroll
    for (int k = 0; k < per_lane; ++k) {
        const int r = first + k * WS;
        const float score = dots[k] * inv_norm;
        if (r < ref_count && score > best) {
            best = score;
            winner = r;
        }
    }
    for (int delta = WS / 2; delta; delta /= 2) {
        const float other = __shfl_down_sync(0xffffffffu, best, delta);
        const int idx = __shfl_down_sync(0xffffffffu, winner, delta);
        if (other > best || (other == best && idx >= 0 && idx < winner)) {
            best = other;
            winner = idx;
        }
    }
    if (lane == 0) {
        const size_t offset = size_t(blockIdx.y) * population + individual;
        maxima[offset] = best;
        indices[offset] = winner;
    }
}

// Each lane computes an 8-by-8 outer product. A half warp shares its
// eight fitness rows, and the block reuses every reference across queries.
// Accumulate along the original objective order and compare rounded cosines.
template<int Rows, int Groups>
__global__ void matrix_tile(const float* __restrict__ fitness, const float* __restrict__ refs,
                            float* maxima, int* indices, int n, int count, int m) {
    constexpr int queries = Groups * 8;
    constexpr int threads = Groups * 16;
    const int tid = threadIdx.x;
    const int q0 = blockIdx.x * queries;
    const int r0 = blockIdx.y * ref_tile_size;
    const int q = tid / 16;
    const int lane = tid % 16;
    __shared__ float a[Rows][queries];
    __shared__ float b[Rows][ref_tile_size];
    for (int i = tid; i < m * queries; i += threads) {
        const int x = q0 + i % queries;
        a[i / queries][i % queries] = x < n ? fitness[(i / queries) * n + x] : 0.f;
    }
    for (int i = tid; i < m * ref_tile_size; i += threads) {
        const int r = r0 + i % ref_tile_size;
        b[i / ref_tile_size][i % ref_tile_size] = r < count ? refs[(i / ref_tile_size) * count + r] : 0.f;
    }
    __syncthreads();
    float norm[8] = {}, best[8];
    int winner[8];
    #pragma unroll 4
    for (int j = 0; j < m; ++j) {
        #pragma unroll
        for (int x = 0; x < 8; ++x) {
            float f = a[j][q + x * Groups];
            norm[x] = fmaf(f, f, norm[x]);
        }
    }
    #pragma unroll
    for (int x = 0; x < 8; ++x) {
        norm[x] = rsqrtf(norm[x] + 1.e-12f);
        best[x] = -CUDART_INF_F;
        winner[x] = -1;
    }
    #pragma unroll 1
    for (int offset = 0; offset < ref_tile_size; offset += 128) {
        float dots[8][8] = {};
        #pragma unroll 4
        for (int j = 0; j < m; ++j) {
            float f[8], r[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                f[i] = a[j][q + i * Groups];
                r[i] = b[j][offset + lane + i * 16];
            }
            #pragma unroll
            for (int x = 0; x < 8; ++x) {
                #pragma unroll
                for (int y = 0; y < 8; ++y)
                    dots[x][y] = fmaf(f[x], r[y], dots[x][y]);
            }
        }
        #pragma unroll
        for (int y = 0; y < 8; ++y) {
            const int id = r0 + offset + lane + y * 16;
            #pragma unroll
            for (int x = 0; x < 8; ++x) {
                float score = dots[x][y] * norm[x];
                if (id < count && score > best[x]) {
                    best[x] = score;
                    winner[x] = id;
                }
            }
        }
    }
    #pragma unroll
    for (int x = 0; x < 8; ++x) {
        #pragma unroll
        for (int delta = 8; delta; delta /= 2) {
            float score = __shfl_down_sync(0xffffffffu, best[x], delta, 16);
            int id = __shfl_down_sync(0xffffffffu, winner[x], delta, 16);
            if (score > best[x] || (score == best[x] && id >= 0 && id < winner[x])) {
                best[x] = score;
                winner[x] = id;
            }
        }
        const int index = q0 + q + x * Groups;
        if (lane == 0 && index < n) {
            const size_t out = size_t(blockIdx.y) * n + index;
            maxima[out] = best[x];
            indices[out] = winner[x];
        }
    }
}

inline void launch_runtime(const float* fitness, const float* refs, float* maxima, int* indices,
                           int population, int ref_count, int objectives, cudaStream_t stream)
{
    if (objectives <= 38 && population >= 128 && ref_count >= 256 &&
        population <= INT_MAX / objectives && ref_count <= INT_MAX / objectives) {
        const int tiles = (ref_count + ref_tile_size - 1) / ref_tile_size;
        if (objectives <= 16)
            matrix_tile<16, 16><<<dim3((population + 127) / 128, tiles), 256, 0, stream>>>(
                fitness, refs, maxima, indices, population, ref_count, objectives);
        else if (objectives <= 32)
            matrix_tile<32, 16><<<dim3((population + 127) / 128, tiles), 256, 0, stream>>>(
                fitness, refs, maxima, indices, population, ref_count, objectives);
        else
            matrix_tile<38, 8><<<dim3((population + 63) / 64, tiles), 128, 0, stream>>>(
                fitness, refs, maxima, indices, population, ref_count, objectives);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    constexpr int warps = 4;
    const dim3 grid((population + warps - 1) / warps, (ref_count + ref_tile_size - 1) / ref_tile_size);
    runtime_tile_kernel<<<grid, warps * WS, 0, stream>>>(fitness, refs, maxima, indices,
                                                        population, ref_count, objectives);
    CUDA_CHECK(cudaGetLastError());
}

template<int M>
inline void launch(float const* d_ndsfv, float const* d_nrps, float* d_assoc_blkx_min,
                          int* d_assoc_blkx_amin, int N_nds, int N_ref, cudaStream_t exec_stream)
{
    const dim3 grid((N_nds + ref_tile_size - 1) / ref_tile_size,
                    (N_ref + ref_tile_size - 1) / ref_tile_size);
    if (M >= 4 && N_nds >= ref_tile_size) {
        tile_kernel<M, 4><<<grid, ref_tile_size / 4, 0, exec_stream>>>(
            d_ndsfv, d_nrps, d_assoc_blkx_min, d_assoc_blkx_amin, N_nds, N_ref);
    } else {
        tile_kernel<M, 1><<<grid, ref_tile_size, 0, exec_stream>>>(
            d_ndsfv, d_nrps, d_assoc_blkx_min, d_assoc_blkx_amin, N_nds, N_ref);
    }
    CUDA_CHECK(cudaGetLastError());
}

} // namespace cosine_argmax
