#pragma once

#include "cuda_runtime.h"

namespace rvea {

// Shared crossover point for standalone and composable three-objective selection.
inline constexpr int grid_3d_min_capacity = 24576;

// Save inverse axis scales before the next translation reuses the minima.
// A zero fourth component requests exact exhaustive scoring.
void prepare_adapted_grid(const float* minima, const float* maxima, float4* grid, cudaStream_t stream);

// Computes objective extrema over active columns of the strided population matrix.
void compute_zmin_zmax(
    const float* d_fv_next,   // input: (M, N_stride) - next-population fitness
    float* d_zmin,            // output: (M,) - device objective minima over active columns
    float* d_zmax,            // output: (M,) - device objective maxima over active columns
    int M,                    // input: scalar - objective count
    int N_active,             // input: scalar - active column count (loop bound)
    int N_stride,             // input: scalar - row stride in d_fv
    cudaStream_t exec_stream,  // input: scalar - CUDA stream ordering all queued work
    const int* d_active = nullptr  // optional device live prefix length, overrides N_active
);

// At scheduled progress thresholds, adapts initial reference directions to current objective ranges.
void adapt_refvecs(
    const float* d_nrps_init,  // input: (M, N_ref) - immutable initial reference vectors V0
    const float* d_fv_next,    // input: (M, N_stride) - selected next-population fitness
    float* d_nrps,             // update: (M, N_ref) - device unit directions; retained when adaptation is not due, replaced when it runs
    float* d_zmin,             // buffer: (M,) - caller-owned device objective minima workspace, populated when adaptation runs
    float* d_zmax,             // buffer: (M,) - caller-owned device objective maxima workspace, populated when adaptation runs
    int n_iter,                // input: scalar - current iteration index
    int N_iter,                // input: scalar - total number of iterations
    float fr,                  // input: scalar - refvec adaptation interval ratio
    float& next_fr_trigger,    // update: scalar - next progress threshold; advanced by fr when the threshold is reached
    // float*       d_gamma_blkx_max,  // buffer: (N_btr_gamma, N_ref) - gamma phase1 buffer
    // float*       d_gamma,           // output: (N_ref,)   - recomputed gamma
    int M,                     // input: scalar - objective count
    int N_ref,                 // input: scalar - reference vector count
    int N_active,              // input: scalar - active column count
    int N_stride,              // input: scalar - row stride in d_fv
    cudaStream_t exec_stream,  // input: scalar - CUDA stream ordering all queued work
    const int* d_active = nullptr  // optional device live prefix length, overrides N_active
);

} // namespace rvea
