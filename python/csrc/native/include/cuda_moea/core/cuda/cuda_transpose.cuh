#pragma once

#include "cuda_moea/core/cuda/cuda_utils.cuh"

// swizzling version (without vectorized memory access)
// Transposes a row-major matrix using a square XOR-swizzled shared-memory tile.
// Requires blockDim=(WARP_SIZE_S, WARP_SIZE_S, 1), a power-of-two tile side,
// and separate source/output allocations covering the complete matrices.
template<typename T, const int WARP_SIZE_S>
__global__ void mat_transpose_kernel(
    T *x,          // input: (row, col) - row-major device source matrix
    T *y,          // output: (col, row) - row-major device transpose in a separate allocation
    const int row, // input: scalar - source row count
    const int col  // input: scalar - source column count
) {
    __shared__ T tile[WARP_SIZE_S][WARP_SIZE_S];

    const int loc_x = threadIdx.x;
    const int loc_y = threadIdx.y;
    const int glb_x = blockIdx.x * blockDim.x + threadIdx.x;
    const int glb_y = blockIdx.y * blockDim.y + threadIdx.y;

    if (glb_y < row && glb_x < col) {
        tile[loc_y][loc_x ^ loc_y] = x[glb_y * col + glb_x];
    }
    __syncthreads();

    const int glb_x_trans = blockIdx.y * blockDim.y + threadIdx.x;
    const int glb_y_trans = blockIdx.x * blockDim.x + threadIdx.y;

    if (glb_y_trans < col && glb_x_trans < row) {
        y[glb_y_trans * row + glb_x_trans] = tile[loc_x][loc_y ^ loc_x];
    }
}

// Enqueues an out-of-place row-major transpose; the caller must order subsequent reads.
template<typename T>
// Uses the default stream and does not wait for transpose completion.
T* transpose_matrix(
    T* d_matrix,  // input: (num_rows, num_cols) - row-major device source matrix
    int num_rows, // input: scalar - positive source row count
    int num_cols  // input: scalar - positive source column count
) // return: (num_cols, num_rows) - new device allocation; caller must cudaFree after use
{
    size_t data_size = sizeof(T);
    T* d_matrix_trans = nullptr;
    CUDA_CHECK(cudaMalloc(&d_matrix_trans, (num_rows * num_cols) * data_size));
    constexpr int BLK_SIZE_T = 16;
    dim3 block_trans(BLK_SIZE_T, BLK_SIZE_T);
    dim3 grid_trans((num_cols + block_trans.x - 1) / block_trans.x, (num_rows + block_trans.y - 1) / block_trans.y);
    mat_transpose_kernel<T, BLK_SIZE_T><<<grid_trans, block_trans>>>(d_matrix, d_matrix_trans, num_rows, num_cols);
    CUDA_CHECK(cudaGetLastError());
    // CUDA_CHECK(cudaDeviceSynchronize());
    return d_matrix_trans;
}

// overload
// Enqueues an out-of-place row-major transpose; the caller must order subsequent reads.
template<typename T>
void transpose_matrix(
    T* d_matrix,        // input: (num_rows, num_cols) - row-major device source matrix
    T* d_matrix_trans,  // output: (num_cols, num_rows) - separate caller-owned row-major device output
    int num_rows,       // input: scalar - positive source row count
    int num_cols,       // input: scalar - positive source column count
    cudaStream_t stream // input: scalar - CUDA stream ordering this operation
)
{
    constexpr int BLK_SIZE_T = 16;
    dim3 block_trans(BLK_SIZE_T, BLK_SIZE_T);
    dim3 grid_trans((num_cols + block_trans.x - 1) / block_trans.x, (num_rows + block_trans.y - 1) / block_trans.y);
    mat_transpose_kernel<T, BLK_SIZE_T><<<grid_trans, block_trans, 0 , stream>>>(d_matrix, d_matrix_trans, num_rows, num_cols);
    CUDA_CHECK(cudaGetLastError());
    // CUDA_CHECK(cudaDeviceSynchronize());
}

// // overload
// template<typename T>
// void transpose_matrix(T* d_matrix, T* d_matrix_trans, int num_rows, int num_cols) //(num_rows, num_cols) tp (num_cols, num_rows)
// {
//     constexpr int BLK_SIZE_T = 16;
//     dim3 block_trans(BLK_SIZE_T, BLK_SIZE_T);
//     dim3 grid_trans((num_cols + block_trans.x - 1) / block_trans.x, (num_rows + block_trans.y - 1) / block_trans.y);
//     mat_transpose_kernel<T, BLK_SIZE_T><<<grid_trans, block_trans>>>(d_matrix, d_matrix_trans, num_rows, num_cols);
//     CUDA_CHECK(cudaGetLastError());
//     CUDA_CHECK(cudaDeviceSynchronize());
// }
