#include "cuda_moea/problem/dtlz/evaluation_workspace.cuh"

// Store dimensions and optionally allocate the individual-major output (required by CSDP).
void MOPAuxData::mallocfrompool(
    int _M,              // input: scalar - objective count stored by this object
    int _N,              // input: scalar - individual count stored by this object
    cudaMemPool_t pool,  // input: scalar - borrowed CUDA memory pool; storage is explicitly released with free
    cudaStream_t stream, // input: scalar - stream ordering allocation
    bool individual_major  // input: retain both layouts when requested by callers
)
{
    M = _M;
    N = _N;
    if (!individual_major && mop_type != CSDP) return;
    const size_t fv_trans_bytes = static_cast<size_t>(N) * M * FLOAT_SIZE;
    CUDA_CHECK(cudaMallocFromPoolAsync(&d_fv_trans, fv_trans_bytes, pool, stream));
}

// Queues release of owned device storage and clears its pointers; repeated calls are safe.
void MOPAuxData::free(
    cudaStream_t stream  // input: scalar - CUDA stream ordering this operation; caller keeps buffers alive until completion
)
{
    if (d_fv_trans) CUDA_CHECK(cudaFreeAsync(d_fv_trans, stream));
    d_fv_trans = nullptr;
}
