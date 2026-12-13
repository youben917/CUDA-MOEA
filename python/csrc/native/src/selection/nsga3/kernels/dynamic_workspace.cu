#include "cuda_moea/selection/nsga3/kernels/dynamic_workspace.cuh"
// ======================================================================================================================================== //
// Allocates caller-owned NDS, normalization, association, and niching arrays from the execution pool.
// return: scalar - cudaSuccess after checked allocations; CUDA_CHECK handles failures
cudaError_t malloc_dynmem(
    cudaStreamSync cuda_streams,    // input: object - CUDA stream and synchronization-event bundle; execution stream orders allocations and kernels
    cudaMemPools& cuda_mempools,    // input: object - pool bundle providing the execution allocation pool
    // Mask indices in non-dominated sorting process
    int*& d_prior_gidx,             // output: (N_prior,) - caller-owned device allocation for merged-population indices for fronts before the cutoff; elements are uninitialized
    int*& d_last_gidx,              // output: (N_last,) - caller-owned device allocation for merged-population indices for the cutoff front; elements are uninitialized
    int*& d_nds_gidx,               // output: (N_nds,) - caller-owned device allocation for merged-population indices in prior-then-cutoff-front order; elements are uninitialized
    float*& d_ndsfv,                // output: (M, N_nds) - caller-owned device allocation for objective-major candidate fitness matrix; elements are uninitialized
    float*& d_expts_blk_min,        // output: (ceil(N_nds / 512), M) - caller-owned device allocation for blockwise minimum achievement scalarizing values; elements are uninitialized
    int*& d_expts_blk_amin,         // output: (ceil(N_nds / 512), M) - caller-owned device allocation for candidate indices attaining blockwise minimum ASF values; elements are uninitialized
    float*& d_assoc_blkx_min,       // output: (ceil(N_ref / 256), N_nds) - caller-owned device allocation for partial maximum fitness/reference cosines; elements are uninitialized
    int*& d_assoc_blkx_amin,        // output: (ceil(N_ref / 256), N_nds) - caller-owned device allocation for reference indices attaining partial maximum cosines; elements are uninitialized
    // Niching process
    float*& d_asdist,               // output: (N_nds,) - caller-owned device allocation for candidate-to-associated-reference angles in radians; elements are uninitialized
    int*& d_asrpts_idx,             // output: (N_nds,) - caller-owned device allocation for associated reference indices for candidates; elements are uninitialized
    ull*& d_sorted_keys_ping,       // output: (N_last,) - caller-owned device allocation for primary radix-sort keys for cutoff-front niching; elements are uninitialized
    ull*& d_sorted_keys_pong,       // output: (N_last,) - caller-owned device allocation for alternate radix-sort keys for cutoff-front niching; elements are uninitialized
    int*& d_sorted_lfidx_ping,      // output: (N_last,) - caller-owned device allocation for primary sorted cutoff-front-local indices; elements are uninitialized
    int*& d_sorted_lfidx_pong,      // output: (N_last,) - caller-owned device allocation for alternate sorted cutoff-front-local indices; elements are uninitialized
    int*& d_seg_head_idx,           // output: (N_last,) - caller-owned device allocation for segment boundaries and propagated segment-head positions; elements are uninitialized
    int*& d_sorted_rpts_idx,        // output: (N_last,) - caller-owned device allocation for reference IDs aligned with the sorted cutoff front; elements are uninitialized
    int*& d_niche_lf_rank,          // output: (N_last,) - caller-owned device allocation for within-reference candidate rank used in virtual occupancy rounds; elements are uninitialized
    uint*& d_uint32_niching,        // output: (N_last,) - caller-owned device allocation for random integer workspace for niching tie breaks; elements are uninitialized
    const NumNDSData& num_ndsdata,  // input: object - prior-front, cutoff-front, remaining-slot, and combined candidate counts
    int N_ref,                      // input: scalar - number of reference points
    int M,
    bool allocate_association_tiles,
    bool packed_fronts
)
{
    cudaStream_t&  exec_stream = cuda_streams.exec_stream;
    cudaMemPool_t& exec_pool   = cuda_mempools.exec_pool;

    const int N_prior = num_ndsdata.N_prior;
    const int N_last  = num_ndsdata.N_last;
    const int N_nds   = num_ndsdata.N_nds;

    // Mask & mask indices in non-dominated sorting process
    d_prior_gidx = nullptr;
    d_last_gidx = nullptr;
    if (!packed_fronts) {
        CUDA_CHECK(cudaMallocFromPoolAsync(&d_prior_gidx, N_prior * INT_SIZE, exec_pool, exec_stream));
        CUDA_CHECK(cudaMallocFromPoolAsync(&d_last_gidx,  N_last  * INT_SIZE, exec_pool, exec_stream));
    }
    CUDA_CHECK(cudaMallocFromPoolAsync(&d_nds_gidx,    N_nds  * INT_SIZE, exec_pool, exec_stream));

    // Normalization
    constexpr int WPB_NORM = 8;
    constexpr int BPT      = 2;
    constexpr int TS       = WPB_NORM * WS * BPT;
    const int N_tiles      = (N_nds + TS - 1) / TS;
    CUDA_CHECK(cudaMallocFromPoolAsync(&d_ndsfv,          size_t(M) * N_nds * FLOAT_SIZE, exec_pool, exec_stream));
    CUDA_CHECK(cudaMallocFromPoolAsync(&d_expts_blk_min,  size_t(N_tiles) * M * FLOAT_SIZE, exec_pool, exec_stream));
    CUDA_CHECK(cudaMallocFromPoolAsync(&d_expts_blk_amin, size_t(N_tiles) * M *   INT_SIZE, exec_pool, exec_stream));

    // Association
    constexpr int WPB_ASSOC = 8;
    constexpr int BTR       = WPB_ASSOC * WS;           // block tile along reference points dimension
    const     int N_btr     = (N_ref + BTR - 1) / BTR;
    d_assoc_blkx_min = nullptr;
    d_assoc_blkx_amin = nullptr;
    if (allocate_association_tiles) {
        CUDA_CHECK(cudaMallocFromPoolAsync(&d_assoc_blkx_min,  (size_t(N_btr) * N_nds) * FLOAT_SIZE, exec_pool, exec_stream));
        CUDA_CHECK(cudaMallocFromPoolAsync(&d_assoc_blkx_amin, (size_t(N_btr) * N_nds) *   INT_SIZE, exec_pool, exec_stream));
    }

    // Niching process
    CUDA_CHECK(cudaMallocFromPoolAsync(&d_asdist,             N_nds * FLOAT_SIZE, exec_pool, exec_stream));
    CUDA_CHECK(cudaMallocFromPoolAsync(&d_asrpts_idx,         N_nds *   INT_SIZE, exec_pool, exec_stream));

    CUDA_CHECK(cudaMallocFromPoolAsync(&d_sorted_keys_ping,  N_last *   ULL_SIZE, exec_pool, exec_stream));
    CUDA_CHECK(cudaMallocFromPoolAsync(&d_sorted_keys_pong,  N_last *   ULL_SIZE, exec_pool, exec_stream));
    CUDA_CHECK(cudaMallocFromPoolAsync(&d_sorted_lfidx_ping, N_last *   INT_SIZE, exec_pool, exec_stream));
    CUDA_CHECK(cudaMallocFromPoolAsync(&d_sorted_lfidx_pong, N_last *   INT_SIZE, exec_pool, exec_stream));
    CUDA_CHECK(cudaMallocFromPoolAsync(&d_seg_head_idx,      N_last *   INT_SIZE, exec_pool, exec_stream));
    CUDA_CHECK(cudaMallocFromPoolAsync(&d_sorted_rpts_idx,   N_last *   INT_SIZE, exec_pool, exec_stream));
    CUDA_CHECK(cudaMallocFromPoolAsync(&d_niche_lf_rank,     N_last *   INT_SIZE, exec_pool, exec_stream));
    CUDA_CHECK(cudaMallocFromPoolAsync(&d_uint32_niching,    N_last *  UINT_SIZE, exec_pool, exec_stream));

    return cudaSuccess;
}
// ============================================================================================================================== //
// Enqueues release of the dynamic selection arrays; pointer values are not reset.
// return: scalar - cudaSuccess after checked asynchronous releases
cudaError_t free_dynmem(
    cudaStream_t exec_stream,   // input: scalar - CUDA stream ordering all queued work
    // non-dominated sorting - front mask indices
    int*& d_prior_gidx,         // update: (N_prior,) - device allocation for merged-population indices for fronts before the cutoff; released on exec_stream, pointer remains unchanged
    int*& d_last_gidx,          // update: (N_last,) - device allocation for merged-population indices for the cutoff front; released on exec_stream, pointer remains unchanged
    int*& d_nds_gidx,           // update: (N_nds,) - device allocation for merged-population indices in prior-then-cutoff-front order; released on exec_stream, pointer remains unchanged
    float*& d_ndsfv,            // update: (M, N_nds) - device allocation for objective-major candidate fitness matrix; released on exec_stream, pointer remains unchanged
    float*& d_expts_blk_min,    // update: (ceil(N_nds / 512), M) - device allocation for blockwise minimum achievement scalarizing values; released on exec_stream, pointer remains unchanged
    int*& d_expts_blk_amin,     // update: (ceil(N_nds / 512), M) - device allocation for candidate indices attaining blockwise minimum ASF values; released on exec_stream, pointer remains unchanged
    float*& d_assoc_blkx_min,   // update: (ceil(N_ref / 256), N_nds) - device allocation for partial maximum fitness/reference cosines; released on exec_stream, pointer remains unchanged
    int*& d_assoc_blkx_amin,    // update: (ceil(N_ref / 256), N_nds) - device allocation for reference indices attaining partial maximum cosines; released on exec_stream, pointer remains unchanged
    // Niching process
    float*& d_asdist,           // update: (N_nds,) - device allocation for candidate-to-associated-reference angles in radians; released on exec_stream, pointer remains unchanged
    int*& d_asrpts_idx,         // update: (N_nds,) - device allocation for associated reference indices for candidates; released on exec_stream, pointer remains unchanged
    ull*& d_sorted_keys_ping,   // update: (N_last,) - device allocation for primary radix-sort keys for cutoff-front niching; released on exec_stream, pointer remains unchanged
    ull*& d_sorted_keys_pong,   // update: (N_last,) - device allocation for alternate radix-sort keys for cutoff-front niching; released on exec_stream, pointer remains unchanged
    int*& d_sorted_lfidx_ping,  // update: (N_last,) - device allocation for primary sorted cutoff-front-local indices; released on exec_stream, pointer remains unchanged
    int*& d_sorted_lfidx_pong,  // update: (N_last,) - device allocation for alternate sorted cutoff-front-local indices; released on exec_stream, pointer remains unchanged
    int*& d_seg_head_idx,       // update: (N_last,) - device allocation for segment boundaries and propagated segment-head positions; released on exec_stream, pointer remains unchanged
    int*& d_sorted_rpts_idx,    // update: (N_last,) - device allocation for reference IDs aligned with the sorted cutoff front; released on exec_stream, pointer remains unchanged
    int*& d_niche_lf_rank,      // update: (N_last,) - device allocation for within-reference candidate rank used in virtual occupancy rounds; released on exec_stream, pointer remains unchanged
    uint*& d_uint32_niching     // update: (N_last,) - device allocation for random integer workspace for niching tie breaks; released on exec_stream, pointer remains unchanged
)
{
    // Generate ndsorted frontmask indices & mixpopfit
    if (d_prior_gidx) CUDA_CHECK(cudaFreeAsync(d_prior_gidx,        exec_stream));
    if (d_last_gidx) CUDA_CHECK(cudaFreeAsync(d_last_gidx,         exec_stream));
    CUDA_CHECK(cudaFreeAsync(d_nds_gidx,          exec_stream));
    // Normalization
    CUDA_CHECK(cudaFreeAsync(d_ndsfv,             exec_stream));
    CUDA_CHECK(cudaFreeAsync(d_expts_blk_min,     exec_stream));
    CUDA_CHECK(cudaFreeAsync(d_expts_blk_amin,    exec_stream));
    // Association
    if (d_assoc_blkx_min) CUDA_CHECK(cudaFreeAsync(d_assoc_blkx_min,    exec_stream));
    if (d_assoc_blkx_amin) CUDA_CHECK(cudaFreeAsync(d_assoc_blkx_amin,   exec_stream));
    CUDA_CHECK(cudaFreeAsync(d_asdist,            exec_stream));
    CUDA_CHECK(cudaFreeAsync(d_asrpts_idx ,       exec_stream));
    // Niching process
    CUDA_CHECK(cudaFreeAsync(d_sorted_keys_ping,  exec_stream));
    CUDA_CHECK(cudaFreeAsync(d_sorted_keys_pong,  exec_stream));
    CUDA_CHECK(cudaFreeAsync(d_sorted_lfidx_ping, exec_stream));
    CUDA_CHECK(cudaFreeAsync(d_sorted_lfidx_pong, exec_stream));
    CUDA_CHECK(cudaFreeAsync(d_seg_head_idx,      exec_stream));
    CUDA_CHECK(cudaFreeAsync(d_sorted_rpts_idx,   exec_stream));
    CUDA_CHECK(cudaFreeAsync(d_niche_lf_rank,     exec_stream));
    CUDA_CHECK(cudaFreeAsync(d_uint32_niching,    exec_stream));

    return cudaSuccess;
}
// ============================================================================================================================== //
