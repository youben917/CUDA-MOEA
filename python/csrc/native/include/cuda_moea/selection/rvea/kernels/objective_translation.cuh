#pragma once

#include <cuda_runtime.h>
#include <cstdint>

namespace rvea {

// Computes objective minima and translates fitness columns relative to them.
void translate_fv(
    const float* d_fv,        // input: (M, N_col) - fitness values (transposed)
    float* d_translated_fv,   // output: (M, N_col) - translated fitness values
    float* d_zmin,            // buffer: (M,) - per-objective minimums
    int M,                    // input: scalar - number of objectives
    int N_col,                // input: scalar - population column count
    cudaStream_t exec_stream  // input: scalar - CUDA stream ordering all queued work
);

// Excludes masked, nonfinite, or >=1e30 columns from minima and zeroes their translations.
void translate_fv_masked(
    const float* d_fv,       // input: (M, N_col) - objective-major fitness
    const uint8_t* d_valid,  // input: (N_col,) - nonzero for eligible columns
    float* d_translated,     // output: (M, N_col) - valid max(f-zmin,floor), invalid zero
    float* d_zmin,           // output: (M,) - minima over eligible finite columns
    int M,                   // input: scalar - positive number of objectives
    int N_col,               // input: scalar - column count, including odd counts
    float component_floor,   // input: scalar - finite nonnegative translated-component floor
    cudaStream_t stream      // input: scalar - CUDA stream ordering all queued work
); // caller must provide at least one eligible finite column

} // namespace rvea
