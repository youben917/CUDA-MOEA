#include <math_constants.h>
#include <algorithm>
#include <cstddef>

#include "cuda_moea/selection/rvea/kernels/objective_translation.cuh"

#include "cuda_moea/core/cuda/cuda_globals.cuh"
#include "cuda_moea/core/cuda/cuda_warpreduce.cuh"
#include "cuda_moea/core/cuda/cuda_atomops.cuh"

///////////////////////////////////////////////////////////////////////////////////////////////
// Initialization kernel for z_min array.
// Must be called BEFORE zmin_reduction_kernel to avoid cross-block race conditions.
// Initializes per-objective minima to positive infinity.
__global__ void init_zmin_kernel(
    float* d_zmin,  // output: (M,) - will be set to INF
    const int M     // input: scalar - number of objectives
)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < M) {
        d_zmin[tid] = CUDART_INF_F;
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////
///////////////////////////////////////////////////////////////////////////////////////////////
// Computes the minimum value for each row of the M x N_col matrix d_fv,
// storing results in d_zmin[tarobj_m] for each row (tarobj_m = 0 to M-1).
// Uses vectorized loading (float4 or float2) and block-level reduction with atomic updates.
// Template parameter VecLen controls scalar, float2, or float4 loads.
// IMPORTANT: d_zmin array MUST be pre-initialized to CUDART_INF_F before calling this kernel.
// Atomically reduces objective minima into initialized accumulators.
template<
    const int WPB,   // input: scalar - warps per CUDA block
    const int VecLen // input: scalar - fitness values loaded per operation (1, 2, or 4)
>
__global__ void zmin_reduction_kernel(
    const float* __restrict__ d_fv,  // input: (M, N_col) - fitness values
    float* d_zmin,                   // update: (M,) - device objective minimum accumulators; initialize to +INF before reduction
    const int N_col,                 // input: scalar - number of individuals (N_col % VecLen == 0)
    const int M                      // input: scalar - objective count
)
{
    // Select vector type based on VecLen template parameter
    using VecT    = typename std::conditional<VecLen == 4, float4, float2>::type;
    using ScalarT = float;

    const std::size_t tarobj_m = blockIdx.y + blockIdx.z * gridDim.y;
    if (tarobj_m >= static_cast<std::size_t>(M)) return;
    const float* row = d_fv + tarobj_m * N_col;
    const int tidx      = threadIdx.x;
    const int col_idx   = blockIdx.x * blockDim.x + tidx;
    const int col_start = col_idx * VecLen;
    const int warp_idx  = tidx / WS;
    const int lane_idx  = tidx & (WS - 1);

    // Initialize shared memory for warp-level partial minimums
    __shared__ ScalarT smem[WPB];
    if (tidx < WPB) smem[tidx] = CUDART_INF_F;
    __syncthreads();

    // Each thread loads VecLen elements via vectorized access using get_vec helper
    ScalarT min_row = CUDART_INF_F;
    if (col_start < N_col) {
        // Compute minimum within vector (branch-free via constexpr)
        if constexpr (VecLen == 4) {
            const VecT vec = get_vec<VecT, ScalarT>(row + col_start);
            min_row = fminf(fminf(vec.x, vec.y), fminf(vec.z, vec.w));
        } else if constexpr (VecLen == 2) {
            const VecT vec = get_vec<VecT, ScalarT>(row + col_start);
            min_row = fminf(vec.x, vec.y);
        } else {
            min_row = row[col_start];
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
        if (lane_idx == 0) atomicMinFloat(&d_zmin[tarobj_m], block_min);
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////
///////////////////////////////////////////////////////////////////////////////////////////////
// Translation kernel: computes f'[m][i] = f[m][i] - z_min[m] for each element.
// Grid: column tiles in X, objective tiles in Y and Z. Block: 256.
// Subtracts per-objective minima from every fitness column.
__global__ void translate_fv_kernel(
    const float* __restrict__ d_fv,       // input: (M, N_col) - fitness values
    float* __restrict__ d_translated_fv,  // output: (M, N_col) - translated fitness values
    const float* __restrict__ d_zmin,     // input: (M,) - per-objective minimums
    const int N_col,                      // input: scalar - number of individuals
    const int M                           // input: scalar - objective count
)
{
    const std::size_t tarobj_m = blockIdx.y + blockIdx.z * gridDim.y;
    const int col_idx  = blockIdx.x * blockDim.x + threadIdx.x;

    if (col_idx < N_col && tarobj_m < static_cast<std::size_t>(M)) {
        const float zmin_m = d_zmin[tarobj_m];
        const std::size_t idx = tarobj_m * N_col + col_idx;
        d_translated_fv[idx] = d_fv[idx] - zmin_m;
    }
}

// ============================================================================================= //
// Computes z_min-translated fitness values: f'[m][i] = f[m][i] - min_i(f[m][i]).
// This function handles initialization, z_min reduction, and translation in a single call.
// Selects scalar or vector loads based on N_col's alignment.
// Computes objective minima and translates fitness columns relative to them.
void rvea::translate_fv(
    const float* d_fv,        // input: (M, N_col) - fitness values
    float* d_translated_fv,   // output: (M, N_col) - translated fitness values
    float* d_zmin,            // buffer: (M,) - per-objective minimums
    int M,                    // input: scalar - number of objectives
    int N_col,                // input: scalar - population column count
    cudaStream_t exec_stream  // input: scalar - CUDA stream ordering all queued work
)
{
    // Step 1: Initialize z_min array to INF
    // This kernel completes before the reduction kernel due to same-stream serialization
    if (M <= 0 || N_col <= 0) return;
    init_zmin_kernel<<<(M - 1) / WS + 1, WS, 0, exec_stream>>>(d_zmin, M);
    CUDA_CHECK(cudaGetLastError());

    // Step 2: Z_min reduction kernel with adaptive vectorization
    constexpr int WPB = 8;
    constexpr int BLK_SIZE = WPB * WS;
    const int grid_y = std::min(M, 65535);
    const int grid_z = (M - 1) / grid_y + 1;
    const int width = (N_col & 3) == 0 ? 4 : ((N_col & 1) == 0 ? 2 : 1);
    const dim3 grid_dim((N_col / width - 1) / BLK_SIZE + 1, grid_y, grid_z);

    // Select vectorization width based on N_col's alignment
    if (width == 4) {
        zmin_reduction_kernel<WPB, 4><<<grid_dim, BLK_SIZE, 0, exec_stream>>>(d_fv, d_zmin, N_col, M);
    } else if (width == 2) {
        zmin_reduction_kernel<WPB, 2><<<grid_dim, BLK_SIZE, 0, exec_stream>>>(d_fv, d_zmin, N_col, M);
    } else {
        zmin_reduction_kernel<WPB, 1><<<grid_dim, BLK_SIZE, 0, exec_stream>>>(d_fv, d_zmin, N_col, M);
    }
    CUDA_CHECK(cudaGetLastError());

    // Step 3: Translation kernel - f'[m][i] = f[m][i] - z_min[m]
    {
        constexpr int TRANS_BLK = 256;
        const dim3 translate_grid((N_col - 1) / TRANS_BLK + 1, grid_y, grid_z);
        translate_fv_kernel<<<translate_grid, TRANS_BLK, 0, exec_stream>>>(d_fv, d_translated_fv, d_zmin, N_col, M);
        CUDA_CHECK(cudaGetLastError());
    }
}

// Checks the complete column so one invalid objective excludes every objective's minimum.
// return: scalar - true only for a masked-in, finite, nonpenalty column
__device__ __forceinline__ bool masked_fv_column_valid(
    const float* d_fv,       // input: (M, N_col) - objective-major fitness
    const uint8_t* d_valid,  // input: (N_col,) - eligibility bytes
    int column,              // input: scalar - column to inspect
    int M,                   // input: scalar - objective count
    int N_col                // input: scalar - objective-plane stride
) {
    if (d_valid[column] == 0) return false;
    for (int objective = 0; objective < M; ++objective) {
        const float value = d_fv[static_cast<std::size_t>(objective) * N_col + column];
        if (!isfinite(value) || value >= 1e30f) return false;
    }
    return true;
}

// Reduces minima over eligible complete columns without allocating scratch storage.
__global__ void masked_zmin_kernel(
    const float* d_fv,       // input: (M, N_col) - objective-major fitness
    const uint8_t* d_valid,  // input: (N_col,) - eligibility bytes
    float* d_zmin,           // update: (M,) - initialized objective minima
    int M,                   // input: scalar - objective count
    int N_col                // input: scalar - objective-plane stride
) {
    constexpr int warps_per_block = 8;
    __shared__ float partial[warps_per_block];
    const int column = blockIdx.x * blockDim.x + threadIdx.x;
    const std::size_t objective = blockIdx.y + blockIdx.z * gridDim.y;
    if (objective >= static_cast<std::size_t>(M)) return;
    const int warp = threadIdx.x / WS;
    const int lane = threadIdx.x & (WS - 1);
    float minimum = CUDART_INF_F;
    if (column < N_col && masked_fv_column_valid(d_fv, d_valid, column, M, N_col)) {
        minimum = d_fv[static_cast<std::size_t>(objective) * N_col + column];
    }
    warp_reduce_min_f32<WS>(minimum);
    if (lane == 0) partial[warp] = minimum;
    __syncthreads();
    if (warp == 0) {
        float block_minimum = lane < warps_per_block ? partial[lane] : CUDART_INF_F;
        warp_reduce_min_f32<WS>(block_minimum);
        if (lane == 0) atomicMinFloat(d_zmin + objective, block_minimum);
    }
}

// Writes floored translated valid columns and exact zeros for invalid columns.
__global__ void masked_translation_kernel(
    const float* d_fv,       // input: (M, N_col) - objective-major fitness
    const uint8_t* d_valid,  // input: (N_col,) - eligibility bytes
    const float* d_zmin,     // input: (M,) - eligible objective minima
    float* d_translated,     // output: (M, N_col) - translated fitness
    int M,                   // input: scalar - objective count
    int N_col,               // input: scalar - objective-plane stride
    float component_floor    // input: scalar - translated-component floor
) {
    const int column = blockIdx.x * blockDim.x + threadIdx.x;
    if (column >= N_col) return;
    const bool valid = masked_fv_column_valid(d_fv, d_valid, column, M, N_col);
    for (int objective = 0; objective < M; ++objective) {
        const std::size_t index = static_cast<std::size_t>(objective) * N_col + column;
        d_translated[index] = valid
            ? fmaxf(d_fv[index] - d_zmin[objective], component_floor) : 0.f;
    }
}

// Excludes invalid complete columns from minima before applying the translated-component floor.
void rvea::translate_fv_masked(
    const float* d_fv,       // input: (M, N_col) - objective-major fitness
    const uint8_t* d_valid,  // input: (N_col,) - eligibility bytes
    float* d_translated,     // output: (M, N_col) - translated fitness
    float* d_zmin,           // output: (M,) - eligible objective minima
    int M,                   // input: scalar - objective count
    int N_col,               // input: scalar - objective-plane stride
    float component_floor,   // input: scalar - finite nonnegative component floor
    cudaStream_t stream      // input: scalar - execution stream
) {
    if (M <= 0 || N_col <= 0) return;
    constexpr int block_size = 256;
    const int blocks = (N_col - 1) / block_size + 1;
    const int grid_y = std::min(M, 65535);
    const dim3 reduction_grid(blocks, grid_y, (M - 1) / grid_y + 1);
    init_zmin_kernel<<<(M - 1) / block_size + 1, block_size, 0, stream>>>(d_zmin, M);
    CUDA_CHECK(cudaGetLastError());
    masked_zmin_kernel<<<reduction_grid, block_size, 0, stream>>>(d_fv, d_valid, d_zmin, M, N_col);
    CUDA_CHECK(cudaGetLastError());
    masked_translation_kernel<<<blocks, block_size, 0, stream>>>(
        d_fv, d_valid, d_zmin, d_translated, M, N_col, component_floor);
    CUDA_CHECK(cudaGetLastError());
}
