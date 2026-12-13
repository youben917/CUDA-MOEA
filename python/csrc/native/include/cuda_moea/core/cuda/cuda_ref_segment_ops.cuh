#pragma once

#include "cuda_moea/core/cuda/cuda_globals.cuh"

namespace ref_segment_ops {

// Sorts device key/index pairs and rebinds active pointers to the resulting ping-pong buffers.
void run_cub_radix_sorting(
    ull*& d_keys_buf,         // update: (N,) - device keys; pointer rebound to the active sorted buffer
    int*& d_locidx_buf,       // update: (N,) - device value indices; pointer rebound to the active sorted buffer
    ull* d_keys_buf_alt,      // buffer: (N,) - alternate device key allocation, distinct from the active buffer
    int* d_locidx_buf_alt,    // buffer: (N,) - alternate device value-index allocation, distinct from the active buffer
    int N,                    // input: scalar - number of sorted key/value elements
    cudaMemPool_t& exec_pool, // input: scalar - caller-owned CUDA pool for temporary allocations
    cudaStream_t exec_stream, // input: scalar - CUDA stream ordering this operation
    int begin_bit = 0,        // input: scalar - first radix key bit, inclusive
    int end_bit = 64          // input: scalar - last radix key bit, exclusive
);

// Extracts reference indices and marks the start of each sorted reference segment.
void mark_boundaries_extract_ref(
    const ull* d_sorted_keys, // input: (N,) - sorted device keys with reference index in the high 32 bits
    int* d_seg_head_idx,      // output: (N,) - device head markers: head position or -1 for non-heads
    int* d_sorted_rpts_idx,   // output: (N,) - device reference index per sorted position
    int N,                    // input: scalar - number of sorted key/value elements
    cudaStream_t exec_stream  // input: scalar - CUDA stream ordering this operation
);

// Propagates segment-head positions in place with an inclusive device scan.
void run_segment_head_scan(
    int* d_seg_head_idx,      // update: (N,) - device head markers replaced by propagated head positions
    int N,                    // input: scalar - number of sorted key/value elements
    cudaMemPool_t& exec_pool, // input: scalar - caller-owned CUDA pool for temporary allocations
    cudaStream_t exec_stream  // input: scalar - CUDA stream ordering this operation
);

// Computes each sorted element position relative to its segment head.
void compute_niche_rank(
    const int* d_seg_head_idx, // input: (N,) - device propagated segment-head position per sorted element
    int* d_niche_rank,         // output: (N,) - device zero-based rank within each reference segment
    int N,                     // input: scalar - number of sorted key/value elements
    cudaStream_t exec_stream   // input: scalar - CUDA stream ordering this operation
);

} // namespace ref_segment_ops
