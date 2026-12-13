#pragma once

#include <cuda_runtime.h>

namespace rvea {

// Computes the generation-dependent penalty and launches angle-penalized distance evaluation.
void compute_apd(
    const float* d_translated_fv,  // input: (M, pop_size) - z_min-translated fitness (transposed)
    const float* d_theta,          // input: (pop_size,) - device angle to the assigned reference direction, in radians
    // const float* d_gamma,             // input:  (n_refvec,)   - minimum reference-vector angle per ref
    const int* d_refvec_idx,       // input: (pop_size,) - assigned reference-vector index
    float* d_apd,                  // output: (pop_size,) - APD metric
    float* d_norm,                 // output: (pop_size,) - optional L2 norm of translated fitness
    int pop_size,                  // input: scalar - number of individuals
    int M,                         // input: scalar - number of objectives
    int n_refvec,                  // input: scalar - number of reference vectors
    int n_iter,                    // input: scalar - current iteration
    int N_iter,                    // input: scalar - total iterations
    float alpha,                   // input: scalar - APD penalty exponent
    cudaStream_t exec_stream       // input: scalar - CUDA stream ordering all queued work
);

// Computes gamma-normalized APD with a 1-based completed-generation count.
void compute_apd(
    const float* d_translated_fv,  // input: (M, pop_size) - translated fitness (transposed)
    const float* d_theta,          // input: (pop_size,) - assigned reference angle in radians
    const float* d_gamma,          // input: (n_refvec,) - minimum reference angles, floored at 1e-6
    const int* d_refvec_idx,       // input: (pop_size,) - assigned reference-vector index
    float* d_apd,                  // output: (pop_size,) - gamma-normalized APD
    float* d_norm,                 // output: (pop_size,) - translated-fitness L2 norm
    int pop_size,                  // input: scalar - number of individuals
    int M,                         // input: scalar - number of objectives
    int n_refvec,                  // input: scalar - number of reference vectors
    int completed_generation,      // input: scalar - 1-based number of completed generations
    int N_iter,                    // input: scalar - total generation budget
    float alpha,                   // input: scalar - APD penalty exponent
    cudaStream_t exec_stream       // input: scalar - CUDA stream ordering all queued work
);

// Computes each unit reference vector's minimum angle to another reference vector.
void compute_gamma(
    const float* d_refvec,    // input: (M, n_refvec) - L2-normalized reference vectors (transposed)
    float* d_gamma_blkx_max,  // buffer: (N_btr, n_refvec) - partial max cosine across candidate tiles
    float* d_gamma,           // output: (n_refvec,) - gamma angle per reference vector (radians)
    int M,                    // input: scalar - number of objectives
    int n_refvec,             // input: scalar - number of reference vectors
    cudaStream_t exec_stream  // input: scalar - CUDA stream ordering all queued work
);

} // namespace rvea
