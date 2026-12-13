#pragma once

#include "cuda_moea/problem/dtlz/dtlz_kernels.cuh"

namespace rvea {

// Samples N parent indices from the active prefix and gathers decision rows with replacement.
void run_random_mating(
    ull            rnd_seed,        // input: scalar - random seed; reproducibility also depends on offset and launch policy
    ull&           glb_rnd_offset,  // update: scalar - host random offset advanced by each launcher under its documented policy
    const PopData& d_pop,           // input: object - borrowed device decisions (N, D)
    int*           d_rand_idx,      // buffer: (N,) - device parent row indices in [0, N_active); gather caller supplies a valid prefix
    PopData&       d_selpop,        // output: object - optional selected decisions (N, D); null requests indices only
    int            D,               // input: scalar - positive scalar decision-variable count and physical decision-row stride
    int            N,               // input: scalar - positive row count; merge operations allocate space for twice this count
    int            N_active,        // input: scalar - positive active prefix length, at most the allocated population capacity
    cudaStream_t   exec_stream,  // input: scalar - borrowed CUDA stream ordering all queued reads and writes
    const int* d_active = nullptr  // optional device live prefix length, overrides N_active
);

} // namespace rvea
