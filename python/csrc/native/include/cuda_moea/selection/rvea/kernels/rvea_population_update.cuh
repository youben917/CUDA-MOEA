#pragma once

namespace survivor_gather { struct RowMap; }

#include "cuda_moea/problem/dtlz/dtlz_kernels.cuh"

namespace rvea {

// Gather only the live prefix. Decision rows are handled by a row map or
// replay, and all unused fitness and CV slots get the legacy sentinel.
void gather_active_fitness(const float* mixcv, const float* mixfv, int* selected,
                           float* cv, float* fv, int n, int m, const int* active, cudaStream_t stream);

// Stacks parent then offspring decision rows into a preallocated population of size 2 * N.
void merge_pop(
    const PopData& d_pop,       // input: object - borrowed device decisions (N, D)
    const PopData& d_off,       // input: object - offspring decisions (N, D)
    PopData&       d_mixpop,    // output: object - allocated merged decisions (2 * N, D)
    const int      D,           // input: scalar - positive scalar decision-variable count and physical decision-row stride
    const int      N,           // input: scalar - positive row count; merge operations allocate space for twice this count
    cudaStream_t   exec_stream  // input: scalar - borrowed CUDA stream ordering all queued reads and writes
);

// Queues objective-row concatenation from two populations of N into physical stride 2 * N.
void merge_fv(
    const float* d_fv,        // input: (M, N) - objective-major device values; physical row stride N
    const float* d_offfv,     // input: (M, N) - contiguous offspring objectives in objective-major order
    float*       d_mixfv,     // output: (M, N_mix) - merged device objectives with physical stride N_mix; merge/update wrappers use N_mix = 2 * N
    const int    M,           // input: scalar - positive objective count
    const int    N,           // input: scalar - positive row count; merge operations allocate space for twice this count
    cudaStream_t exec_stream  // input: scalar - borrowed CUDA stream ordering all queued reads and writes
);

// Queues parent and offspring CV concatenation into a preallocated vector of length 2 * N.
void merge_cv(
    const float* d_cv,        // input: (N,) - device constraint violations; feasibility uses equality to FEASIBLE_CV
    const float* d_offcv,     // input: (N,) - device offspring constraint violations
    float*       d_mixcv,     // output: (N_mix,) - merged device constraint violations; merge/update wrappers use N_mix = 2 * N
    const int    N,           // input: scalar - positive row count; merge operations allocate space for twice this count
    cudaStream_t exec_stream  // input: scalar - borrowed CUDA stream ordering all queued reads and writes
);

// Sorts active selected indices in place, gathers their decisions and scores, and fills inactive scores with 1e15.
void update_iter_vars(
    const PopData& d_mixpop,       // input: object - merged device decisions (2 * N, D)
    const float*   d_mixcv,        // input: (N_mix,) - merged device constraint violations; merge/update wrappers use N_mix = 2 * N
    const float*   d_mixfv,        // input: (M, N_mix) - merged device objectives with physical stride N_mix; merge/update wrappers use N_mix = 2 * N
    int*           d_newpop_gidx,  // update: (N_active,) - device selected merged-row indices, sorted in place before all gathers
    PopData&       d_pop,          // output: object - allocated (N, D) device decisions; only the active prefix is overwritten
    float*         d_cv,           // update: (N,) - device CV; active values gathered and inactive suffix filled with 1e15
    float*         d_fv,           // update: (M, N) - objective-major device values; active prefix gathered, inactive suffix filled with 1e15
    const int      D,              // input: scalar - positive scalar decision-variable count and physical decision-row stride
    const int      M,              // input: scalar - positive objective count
    const int      N_active,       // input: scalar - positive active prefix length, at most the allocated population capacity
    const int      N,              // input: scalar - positive row count; merge operations allocate space for twice this count
    cudaStream_t   exec_stream,
    const float* parents = nullptr,
    const float* offspring = nullptr,
    int previous_active = 0,
    bool sorted = false,
    const int* d_previous = nullptr, const int* d_current = nullptr,  // optional device live counts for sorted double-buffered updates
    survivor_gather::RowMap* row_map = nullptr  // optional in-place storage for sorted survivors
);

} // namespace rvea
