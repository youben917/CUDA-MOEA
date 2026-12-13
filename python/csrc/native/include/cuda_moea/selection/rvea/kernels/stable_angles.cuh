#pragma once

#include <cuda_runtime.h>

namespace rvea {

// Computes nearest-reference angles with normalized double arithmetic and stable half-angle distances.
void compute_gamma_stable(
    const float* d_reference,  // input: (M, reference_count) - finite nonzero reference columns
    float* d_gamma,             // output: (reference_count,) - minimum angle, PI for a singleton
    int M,                      // input: scalar - positive objective count
    int reference_count,        // input: scalar - number of reference columns
    cudaStream_t stream         // input: scalar - stream ordering allocation-free kernels
);

// Associates all columns by stable angle; exact ties choose the smaller reference index.
void associate_stable(
    const float* d_translated,  // input: (M, columns) - translated fitness columns
    const float* d_reference,   // input: (M, reference_count) - finite nonzero reference columns
    float* d_theta,             // output: (columns,) - angle; zero vector maps to reference zero at angle zero
    int* d_indices,             // output: (columns,) - closest reference, or -1 for nonfinite fitness
    int M,                      // input: scalar - positive objective count
    int columns,                // input: scalar - fitness column count, including masked tails
    int reference_count,        // input: scalar - number of reference columns
    cudaStream_t stream         // input: scalar - stream ordering allocation-free kernels
);

} // namespace rvea
