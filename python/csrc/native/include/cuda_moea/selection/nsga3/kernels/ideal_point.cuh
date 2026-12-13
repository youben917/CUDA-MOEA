#pragma once

#include <cuda_runtime.h>

// Initializes and reduces per-objective minima for the supplied population.
void get_idpts(
    const float* d_fv,        // input: (M, N) - fitness values
    float* d_idpts,           // output: (M,) - ideal points
    const int M,              // input: scalar - number of objectives
    const int N,              // input: scalar - population column count
    cudaStream_t exec_stream  // input: scalar - CUDA stream ordering all queued work
);

// Merges offspring ideal points and copies the result back to the previous-generation state.
void update_idpts(
    float* d_idpts_last,       // update: (M,) - device previous ideal points, replaced by componentwise minima with offspring
    const float* d_idpts_off,  // input: (M,) - ideal points of offspring
    float* d_idpts,            // output: (M,) - ideal points of current iteration
    const int M,               // input: scalar - number of objectives
    cudaStream_t exec_stream   // input: scalar - CUDA stream ordering all queued work
);
