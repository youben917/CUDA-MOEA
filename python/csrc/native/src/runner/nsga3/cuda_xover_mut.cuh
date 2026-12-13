#pragma once

#include "cuda_moea/problem/dtlz/dtlz_kernels.cuh"
#include "cuda_moea/core/cuda/cuda_globals.cuh"
// ===================================================================================================== //
namespace nsga3 {

// Queues random generation, annealed SBX, and polynomial mutation; requires even positive N and positive D and N_iter.
void run_xover_and_mut(
    cudaStreamSync cuda_streams,         // input: object - borrowed stream/event bundle; variation uses exec_stream only
    ull            rnd_seed,             // input: scalar - random seed; reproducibility also depends on offset and launch policy
    ull&           glb_rnd_offset,       // update: scalar - host random offset advanced by each launcher under its documented policy
    PopData&       d_selpop,             // input: object - selected parent decisions (N, D); read without changing metadata
    const float*   d_bound,              // input: (2 * D,) - float2-aligned device lower/upper bound pairs; finite strict lower < upper for mutation
    float2*        d_xover_uniform_cco,  // buffer: (N / 2, D) - device float2 random pairs in [0, 1), one vector per crossed gene
    int*           d_xover_bool_cco,     // buffer: (N / 2, D) - device integer sign bits, each zero or one
    float2*        d_mut_uniform,        // buffer: (N, D) - device float2 pairs for mutation decision and polynomial displacement
    PopData&       d_off,                // output: object - allocated offspring decisions (N, D); metadata unchanged
    float          xover_eta_init,       // input: scalar - initial SBX distribution index; finite and greater than -1
    float          xover_eta_end,        // input: scalar - terminal SBX distribution index; finite and greater than -1
    float          mut_eta_init,         // input: scalar - initial mutation distribution index; finite and greater than -1
    float          mut_eta_end,          // input: scalar - terminal mutation distribution index; finite and greater than -1
    float          mut_prob,             // input: scalar - mutation intensity; per-gene probability is mut_prob / D, expected in [0, 1]
    int            n_iter,               // input: scalar - zero-based generation index; annealing clamps n_iter / N_iter to [0, 1]
    int            N_iter,               // input: scalar - positive total generation budget used as the annealing denominator
    int            D,                    // input: scalar - positive scalar decision-variable count and physical decision-row stride
    int            N,                    // input: scalar - positive row count; merge operations allocate space for twice this count
    bool           enable_h_save,
    const int*     parent_rows = nullptr   // optional mapping from mating slots to rows in d_selpop
);

} // namespace nsga3
