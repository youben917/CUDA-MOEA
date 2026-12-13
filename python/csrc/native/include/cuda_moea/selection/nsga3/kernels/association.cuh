#pragma once

#include <cuda_runtime.h>

// Associates each normalized fitness vector with the reference direction of maximum cosine.
void execute_association(
    float* d_ndsfv,           // input: (M, N_nds) - normalized fitness (transposed)
    float* d_nrps,            // input: (M, N_ref) - normalized ref points (transposed)
    float* d_assoc_blkx_min,  // buffer: (N_btr, N_nds) - device partial maximum cosine; N_btr = ceil(N_ref / 256)
    int* d_assoc_blkx_amin,   // buffer: (N_btr, N_nds) - device reference index attaining the partial maximum cosine; N_btr = ceil(N_ref / 256)
    float* d_asdist,          // output: (N_nds,) - device angle to the associated reference direction, in radians
    int* d_asrpts_idx,        // output: (N_nds,) - final ref point indices
    int N_ref,                // input: scalar - number of reference points
    int M,                    // input: scalar - number of objectives
    int N_nds,                // input: scalar - number of non-dominated individuals
    cudaStream_t exec_stream  // input: scalar - CUDA stream ordering all queued work
);

// Bounded-workspace association. A positive h is the subdivision count
// of a single-layer 3D Das-Dennis grid in separator order.
// Use zero for arbitrary references. Scores and tie breaking remain FP32.
// For an adapted layer pass (min(s)/s_j, max(s)/min(s)). The optional
// live count excludes dead parents from the first half of an even input.
// Optional workspace provides n ints for the large-grid query order.
void execute_large_association(float* fv, float* refs, float* angles, int* indices,
                               int count, int m, int n, int h, cudaMemPool_t pool, cudaStream_t stream,
                               const float4* inverse_scale = nullptr, const int* active_parents = nullptr,
                               int* workspace = nullptr);
