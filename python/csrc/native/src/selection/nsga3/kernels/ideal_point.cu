#include <math_constants.h>
#include <algorithm>
#include <stdexcept>

#include "cuda_moea/core/cuda/cuda_globals.cuh"
#include "cuda_moea/selection/nsga3/kernels/ideal_point.cuh"
#include "cuda_moea/core/cuda/cuda_warpreduce.cuh"
#include "cuda_moea/core/cuda/cuda_atomops.cuh"

///////////////////////////////////////////////////////////////////////////////////////////////
// Initialization kernel for ideal points array.
// Must be called BEFORE idpts_generation_kernel to avoid cross-block race conditions.
// Initializes per-objective ideal-point accumulators to positive infinity.
__global__ void init_idpts_kernel(
    float* idpts,  // output: (M,) - will be set to INF
    const int M    // input: scalar - number of objectives
)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < M) {
        idpts[tid] = CUDART_INF_F;
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////
///////////////////////////////////////////////////////////////////////////////////////////////
// Computes the minimum value for each row of the M x N matrix d_fv,
// storing results in idpts[tarobj_m] for each row (tarobj_m = 0 to M-1).
// Uses aligned loads and block-level reduction with atomic updates.
// IMPORTANT: idpts array MUST be pre-initialized to CUDART_INF_F before calling this kernel.
// Atomically reduces objective minima into initialized ideal-point accumulators.
template<
    const int WPB,   // input: scalar - warps per CUDA block
    const int VecLen // input: scalar - fitness values loaded per operation (1, 2, or 4)
>
__global__ void idpts_generation_kernel(
    const float* __restrict__ d_fv,  // input: (M, N) - device objective-major fitness matrix
    float* idpts,                    // update: (M,) - device objective minimum accumulators; initialize to +INF before reduction
    const int N,                     // input: scalar - population size (N % VecLen == 0)
    const int M                      // input: scalar - number of objectives
)
{
    const size_t tarobj_m = size_t(blockIdx.z) * gridDim.y + blockIdx.y;
    if (tarobj_m >= size_t(M)) return;
    const int tidx      = threadIdx.x;
    const int col_idx   = blockIdx.x * blockDim.x + tidx;
    const int col_start = col_idx * VecLen;
    const int warp_idx  = tidx / WS;
    const int lane_idx  = tidx & (WS - 1);

    // NOTE: Initialization removed from here to avoid cross-block race condition.
    // The idpts array must be initialized externally via init_idpts_kernel.

    // Initialize shared memory for warp-level partial minimums
    __shared__ float smem[WPB];
    if (tidx < WPB) smem[tidx] = CUDART_INF_F;
    __syncthreads();

    // Each thread loads VecLen elements via vectorized access using get_vec helper
    float min_row = CUDART_INF_F;
    if (col_start < N) {
        const float* values = d_fv + tarobj_m * N + col_start;
        if constexpr (VecLen == 4) {
            const float4 vec = get_vec<float4, float>(values);
            min_row = fminf(fminf(vec.x, vec.y), fminf(vec.z, vec.w));
        } else if constexpr (VecLen == 2) {
            const float2 vec = get_vec<float2, float>(values);
            min_row = fminf(vec.x, vec.y);
        } else {
            min_row = fminf(min_row, *values);
        }
    }

    // Warp-level reduction
    warp_reduce_min_f32<WS>(min_row);
    if (lane_idx == 0) smem[warp_idx] = min_row;
    __syncthreads();

    // Block-level reduction
    if (warp_idx == 0) {
        float block_min = (lane_idx < WPB) ? smem[lane_idx] : CUDART_INF_F;
        warp_reduce_min_f32<WS>(block_min);
        if (lane_idx == 0) atomicMinFloat(&idpts[tarobj_m], block_min);
    }
}

// ============================================================================================= //
// Computes ideal points (row-wise minimums) for the fitness value matrix.
// This function handles proper initialization and automatically selects optimal
// vectorization width based on row alignment, with scalar loads for odd rows.
// Initializes and reduces per-objective minima for the supplied population.
void get_idpts(
    const float* d_fv,        // input: (M, N) - fitness values
    float* d_idpts,           // output: (M,) - ideal points
    const int M,              // input: scalar - number of objectives
    const int N,              // input: scalar - population column count
    cudaStream_t exec_stream  // input: scalar - CUDA stream ordering all queued work
)
{
    if (M <= 0 || N <= 0) throw std::invalid_argument("ideal points require positive objective and population counts");

    // Step 1: Initialize output array to INF
    // This kernel completes before the main kernel due to same-stream serialization
    init_idpts_kernel<<<(M - 1) / WS + 1, WS, 0, exec_stream>>>(d_idpts, M);
    CUDA_CHECK(cudaGetLastError());

    // Step 2: Main reduction kernel with adaptive vectorization
    constexpr int WPB = 8;
    constexpr int BLK_SIZE = WPB * WS;

    // Objectives span the y and z grid axes when a single axis is too short.
    constexpr int max_grid_y = 65535;
    const int rows_y = std::min(M, max_grid_y);
    const int rows_z = (M - 1) / rows_y + 1;

    if ((N & 3) == 0) {
        // N is multiple of 4: use float4 for maximum throughput
        const int N4 = N >> 2;
        const dim3 grid_dim((N4 - 1) / BLK_SIZE + 1, rows_y, rows_z);
        idpts_generation_kernel<WPB, 4><<<grid_dim, BLK_SIZE, 0, exec_stream>>>(d_fv, d_idpts, N, M);
    } else if ((N & 1) == 0) {
        // N is multiple of 2: use float2 as fallback
        const int N2 = N >> 1;
        const dim3 grid_dim((N2 - 1) / BLK_SIZE + 1, rows_y, rows_z);
        idpts_generation_kernel<WPB, 2><<<grid_dim, BLK_SIZE, 0, exec_stream>>>(d_fv, d_idpts, N, M);
    } else {
        const dim3 grid_dim((N - 1) / BLK_SIZE + 1, rows_y, rows_z);
        idpts_generation_kernel<WPB, 1><<<grid_dim, BLK_SIZE, 0, exec_stream>>>(d_fv, d_idpts, N, M);
    }
    CUDA_CHECK(cudaGetLastError());
}

// ============================================================================================= //
// Updates ideal points by taking element-wise minimum of previous and new values.
// Writes componentwise minima of previous and offspring ideal points without changing either input.
__global__ void idealpoints_update_kernel(
    const float* d_idpts_last,  // input: (M,) - device previous ideal points
    const float* d_idpts_off,   // input: (M,) - ideal points of offspring
    float* d_idpts,             // output: (M,) - ideal points of current iteration
    const int M                 // input: scalar - number of objectives
)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < M) {
        d_idpts[tid] = fminf(d_idpts_last[tid], d_idpts_off[tid]);
    }
}

// ============================================================================================= //
// Host wrapper for updating ideal points.
// Computes element-wise minimum and also updates d_idpts_last for next iteration.
// Merges offspring ideal points and copies the result back to the previous-generation state.
void update_idpts(
    float* d_idpts_last,       // update: (M,) - device previous ideal points, replaced by componentwise minima with offspring
    const float* d_idpts_off,  // input: (M,) - ideal points of offspring
    float* d_idpts,            // output: (M,) - ideal points of current iteration
    const int M,               // input: scalar - number of objectives
    cudaStream_t exec_stream   // input: scalar - CUDA stream ordering all queued work
)
{
    if (M <= 0) throw std::invalid_argument("objective count must be positive");
    idealpoints_update_kernel<<<(M - 1) / WS + 1, WS, 0, exec_stream>>>(d_idpts_last, d_idpts_off, d_idpts, M);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpyAsync(d_idpts_last, d_idpts, M * FLOAT_SIZE, cudaMemcpyDeviceToDevice, exec_stream));
}
