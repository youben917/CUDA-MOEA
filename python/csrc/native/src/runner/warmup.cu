// #include <cuda_fp16.h>

// Required Thrust libraries
#include <thrust/sequence.h>
#include <thrust/transform.h>
#include <thrust/execution_policy.h>

// Custom CUDA headers
#include "cuda_moea/core/cuda/cuda_globals.cuh"
#include "cuda_moea/core/cuda/cuda_utils.cuh"
#include "cuda_moea/selection/nsga3/kernels/dynamic_workspace.cuh"
#include "cuda_moea/selection/nsga3/kernels/niching.cuh"
/////////////////////////////////////////////////////////////////////////////////////////
// Warmup function for cuSOLVER
//
// Performs a small cuSOLVER SVD to trigger initialization before later work.
// Temporary device arrays are freed; the shared cuSOLVER handle remains alive.
// Note: This function requires #include <cuda_fp16.h> for __half type support

// Runs a small cuSOLVER SVD to initialize library state while retaining the shared handle.
void warmup_cuda_libraries() {
    printf("[Warmup] Starting CUDA libraries warmup...\n");
    // ========================================
    // cuSolver warmup - using global manager
    // ========================================
    cusolverDnHandle_t cusolver_handle = CuSolverManager::getHandle();

    // Allocate memory for cuSolver SVD test
    float *d_A_solver, *d_S, *d_U, *d_VT, *d_work;
    int *d_info;
    int m = 4, n_solver = 4; // 4x4 matrix provides good balance for warmup
    int lwork = 0; // Work array size (to be determined)

    CUDA_CHECK(cudaMalloc(&d_A_solver,         m * n_solver  * FLOAT_SIZE)); // Input matrix
    CUDA_CHECK(cudaMalloc(&d_S,             min(m, n_solver) * FLOAT_SIZE)); // Singular values
    CUDA_CHECK(cudaMalloc(&d_U,                        m * m * FLOAT_SIZE)); // Left singular vectors
    CUDA_CHECK(cudaMalloc(&d_VT,         n_solver * n_solver * FLOAT_SIZE)); // Right singular vectors (transposed)
    CUDA_CHECK(cudaMalloc(&d_info, INT_SIZE));                               // Info flag

    // Create simple but effective test matrix
    float h_data[16];
    for(int i = 0; i < 16; i++) h_data[i] = (float)(i + 1); // Sequential values 1-16
    CUDA_CHECK(cudaMemcpy(d_A_solver, h_data, m * n_solver * FLOAT_SIZE, cudaMemcpyHostToDevice));

    // Query workspace size needed for SVD
    CUSOLVER_CHECK(cusolverDnSgesvd_bufferSize(cusolver_handle, m, n_solver, &lwork));
    CUDA_CHECK(cudaMalloc(&d_work, lwork * FLOAT_SIZE));
    // Initialize padding copied by the same solver used for normalization.
    CUDA_CHECK(cudaMemset(d_work, 0, size_t(lwork) * FLOAT_SIZE));

    // Perform SVD: A = U * S * VT
    CUSOLVER_CHECK(cusolverDnSgesvd(cusolver_handle, 'A', 'A', m, n_solver, d_A_solver, m,
                                    d_S, d_U, m, d_VT, n_solver, d_work, lwork, nullptr, d_info));

    // Wait for all operations to complete
    // CUDA_CHECK(cudaDeviceSynchronize());

    // Clean up memory (don't destroy handles as they are globally shared)
    CUDA_CHECK(cudaFree(d_A_solver));
    CUDA_CHECK(cudaFree(d_S));
    CUDA_CHECK(cudaFree(d_U));
    CUDA_CHECK(cudaFree(d_VT));
    CUDA_CHECK(cudaFree(d_work));
    CUDA_CHECK(cudaFree(d_info));

    printf("[Warmup] CUDA libraries warm-up completed!\n");
}

// /**
//  * @brief Warmup function for histogram kernel compilation
//  *
//  * This function pre-compiles the histogram_atomic_kernel by running it once
//  * with small test data. This avoids compilation overhead during the first
//  * actual use of the kernel, improving performance consistency.
//  */
// void warmup_histogram_kernel() {
//     printf("Pre-compiling histogram_atomic_kernel...\n");

//     // Create small-scale test data to trigger kernel compilation
//     const int test_N_target = 256;  // Small scale test - number of input elements
//     const int test_N_ref = 32;      // Number of histogram bins

//     int* d_test_input = nullptr;   // Device input array
//     int* d_test_output = nullptr;  // Device output histogram

//     // Allocate test memory on device
//     CUDA_CHECK(cudaMalloc(&d_test_input, test_N_target * INT_SIZE));
//     CUDA_CHECK(cudaMalloc(&d_test_output, test_N_ref * INT_SIZE));

//     // Initialize test data using Thrust
//     // Create sequence 0, 1, 2, ..., test_N_target-1
//     thrust::sequence(thrust::device, d_test_input, d_test_input + test_N_target);

//     // Transform sequence to histogram bin indices (modulo operation)
//     // This distributes values across all histogram bins
//     thrust::transform(thrust::device, d_test_input, d_test_input + test_N_target,
//                       d_test_input, [=] __device__ (int x) { return x % test_N_ref; });

//     // Initialize output histogram to zeros
//     CUDA_CHECK(cudaMemset(d_test_output, 0, test_N_ref * INT_SIZE));

//     // Configure kernel launch parameters
//     int block_size = 256;                                              // Threads per block
//     int grid_size = (test_N_target + block_size - 1) / block_size;    // Number of blocks

//     // Launch histogram kernel to trigger compilation
//     histogram_atomic_kernel<<<grid_size, block_size>>>(d_test_input, d_test_output, test_N_target, test_N_ref);

//     // Check for kernel launch errors
//     CUDA_CHECK(cudaGetLastError());

//     // Wait for kernel completion
//     // CUDA_CHECK(cudaDeviceSynchronize());

//     // Clean up test memory
//     CUDA_CHECK(cudaFree(d_test_input));
//     CUDA_CHECK(cudaFree(d_test_output));

//     printf("Histogram kernel pre-compiled successfully.\n");
// }
