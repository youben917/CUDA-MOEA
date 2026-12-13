#pragma once

#include "cuda_moea/problem/dtlz/dtlz_kernels.cuh"
// ================================================================================================================================ //
namespace nsga3 {

// Generates N tournament pairs, selects winners, and gathers decision rows on exec_stream.
void run_mating_selection(
    ull            rnd_seed,        // input: scalar - random seed; reproducibility also depends on offset and launch policy
    ull&           glb_rnd_offset,  // update: scalar - host random offset advanced by each launcher under its documented policy
    const PopData& d_pop,           // input: object - borrowed device decisions (N, D)
    const int*     d_fronts,        // input: (N,) - device non-dominated front rank per individual
    const float*   d_cv,            // input: (N,) - device constraint violations; feasibility uses equality to FEASIBLE_CV
    int2*          d_mpl_rint,      // buffer: (N,) - device int2 tournament pairs; each component indexes [0, N)
    int*           d_winner,        // buffer: (N,) - device winning parent row indices
    PopData&       d_selpop,        // output: object - optional selected decisions (N, D); null requests indices only
    int            D,               // input: scalar - positive scalar decision-variable count and physical decision-row stride
    int            N,               // input: scalar - positive row count; merge operations allocate space for twice this count
    const bool     enable_h_save,   // input: scalar - enables variation snapshots; mating selection currently ignores this flag
    cudaStream_t   exec_stream      // input: scalar - borrowed CUDA stream ordering all queued reads and writes
);

} // namespace nsga3
