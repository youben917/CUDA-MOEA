#pragma once

#include "cuda_moea/core/cuda/cuda_globals.cuh"

// ======================================================================================================================================================= //
//                                              MOPType Enum - Standard Test Problems                                                                        //
// ======================================================================================================================================================= //
// Selects implemented unconstrained, constrained, and CSDP benchmark formulas.
enum MOPType {
    DTLZ1          = 1,
    DTLZ2          = 2,
    DTLZ3          = 3,
    DTLZ4          = 4,
    DTLZ5          = 5,
    DTLZ6          = 6,
    DTLZ7          = 7,
    CONVEX_DTLZ2   = 8,
    C1_DTLZ1       = 9,
    C1_DTLZ3       = 10,
    C2_DTLZ2       = 11,
    C2_CONVEX_DTLZ2 = 12,
    C3_DTLZ1       = 13,
    C3_DTLZ4       = 14,
    CSDP            = 15
};

// ======================================================================================================================================================= //
//                                              MOPAuxData - Auxiliary Data for Standard Test Problems                                                        //
// ======================================================================================================================================================= //
// Owns an explicitly released transpose workspace; initialize problem and dimensions before evaluation.
// No destructor releases device storage, and copies would alias it. Do not duplicate ownership.
struct MOPAuxData {
    MOPType mop_type;  // scalar - problem selector supplied by the caller
    int N, D, M;  // scalar - individuals, decision variables, objectives; allocation sets only N and M
    float* d_fv_trans = nullptr;  // (N, M) - owned device individual-major objective workspace

    // Store dimensions and optionally allocate the individual-major output (required by CSDP).
    void mallocfrompool(
        int _M,              // input: scalar - objective count stored by this object
        int _N,              // input: scalar - individual count stored by this object
        cudaMemPool_t pool,  // input: scalar - borrowed CUDA memory pool; storage is explicitly released with free
        cudaStream_t stream, // input: scalar - stream ordering allocation
        bool individual_major = true  // input: retain both layouts when requested by callers
    );
    // Queues release of owned device storage and clears its pointers; repeated calls are safe.
    void free(
        cudaStream_t stream  // input: scalar - CUDA stream ordering this operation; caller keeps buffers alive until completion
    );
};
