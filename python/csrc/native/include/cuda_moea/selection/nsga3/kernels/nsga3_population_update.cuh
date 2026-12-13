#pragma once

namespace survivor_gather { struct RowMap; }

#include "cuda_moea/problem/dtlz/dtlz_kernels.cuh"
// ===================================================================================================== //
namespace nsga3 {

// Stacks parent then offspring decision rows into a preallocated population of size 2 * N.
void merge_pop(
    const PopData& d_pop,     // input: object - borrowed device decisions (N, D)
    const PopData& d_off,     // input: object - offspring decisions (N, D)
    PopData&       d_mixpop,  // output: object - allocated merged decisions (2 * N, D)
    const int D,              // input: scalar - positive scalar decision-variable count and physical decision-row stride
    const int N,              // input: scalar - positive row count; merge operations allocate space for twice this count
    cudaStream_t exec_stream  // input: scalar - borrowed CUDA stream ordering all queued reads and writes
);

// Queues objective-row concatenation from two populations of N into physical stride 2 * N.
void merge_fv(
    const float* d_fv,        // input: (M, N) - objective-major device values; physical row stride N
    const float* d_offfv,     // input: (M, N) - contiguous offspring objectives in objective-major order
    float*       d_mixfv,     // output: (M, N_mix) - merged device objectives with physical stride N_mix; merge/update wrappers use N_mix = 2 * N
    const int M,              // input: scalar - positive objective count
    const int N,              // input: scalar - positive row count; merge operations allocate space for twice this count
    cudaStream_t exec_stream  // input: scalar - borrowed CUDA stream ordering all queued reads and writes
);

// Queues parent and offspring CV concatenation into a preallocated vector of length 2 * N.
void merge_cv(
    const float* d_cv,        // input: (N,) - device constraint violations; feasibility uses equality to FEASIBLE_CV
    const float* d_offcv,     // input: (N,) - device offspring constraint violations
    float*       d_mixcv,     // output: (N_mix,) - merged device constraint violations; merge/update wrappers use N_mix = 2 * N
    const int N,              // input: scalar - positive row count; merge operations allocate space for twice this count
    cudaStream_t exec_stream  // input: scalar - borrowed CUDA stream ordering all queued reads and writes
);

// Sorts selected indices in place, gathers the next population, and carries the current ideal point forward.
void update_iter_vars(
    const PopData& d_mixpop,       // input: object - merged device decisions (2 * N, D)
    const float*   d_mixcv,        // input: (N_mix,) - merged device constraint violations; merge/update wrappers use N_mix = 2 * N
    const float*   d_mixfv,        // input: (M, N_mix) - merged device objectives with physical stride N_mix; merge/update wrappers use N_mix = 2 * N
    const int*     d_mixfronts,    // input: (N_mix,) - merged device front ranks; merge/update wrappers use N_mix = 2 * N
    const float*   d_idpts,        // input: (M,) - device current ideal point to retain for the next generation
    int*           d_newpop_gidx,  // update: (N,) - device selected merged-row indices, sorted in place before all gathers
    PopData&       d_pop,          // output: object - allocated device decisions (N, D)
    float*         d_cv,           // output: (N,) - device gathered constraint violations
    float*         d_fv,           // output: (M, N) - objective-major device values; physical row stride N
    int*           d_fronts,       // output: (N,) - device non-dominated front rank per individual
    float*         d_idpts_last,   // output: (M,) - device retained ideal point copied from d_idpts
    const int D,                   // input: scalar - positive scalar decision-variable count and physical decision-row stride
    const int M,                   // input: scalar - positive objective count
    const int N,                   // input: scalar - positive row count; merge operations allocate space for twice this count
    cudaStream_t   exec_stream,
    const float* parents = nullptr,
    const float* offspring = nullptr,
    unsigned* selected_bits = nullptr,  // optional workspace of 2 * ceil(2*N/32) words
    survivor_gather::RowMap* row_map = nullptr,  // optional in-place storage for sorted survivors
    bool defer_decisions = false  // caller replays decisions after releasing mixed metadata
);

} // namespace nsga3
