#pragma once

#include <cstdint>

#include "cuda_moea/core/cuda/cuda_globals.cuh"

namespace rvea {

// Compacts active undominated individuals and returns their count to the host.
void extract_ndsort_frontzero(
    const float* d_cv,              // input: (N,) - constraint values
    const float* d_fv,              // input: (M, N) - fitness values
    uint32_t* d_dominatee_bitmask,  // buffer: (N, ceil(N / WS)) - optional packed edges; null computes presence directly
    int* d_dominatee,               // buffer: (N,) - incoming count with a mask, presence flag without one
    int* d_frontzero_idx,           // output: (N,) - device capacity; first frontzero_cnt entries are active undominated population indices
    int& frontzero_cnt,             // output: scalar - number of front-zero individuals
    int N_active,                   // input: scalar - number of active individuals [0, N_active)
    int M,                          // input: scalar - number of objectives
    int N,                          // input: scalar - population capacity
    cudaMemPool_t exec_pool,        // input: scalar - memory pool (reserved)
    cudaStream_t exec_stream        // input: scalar - CUDA stream ordering all queued work
);

} // namespace rvea
