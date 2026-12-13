#include <cub/cub.cuh>

#include "cuda_moea/core/cuda/cuda_ref_segment_ops.cuh"

namespace {

constexpr int BLK_SIZE_COMMON = 256;

// Combines head markers for an inclusive scan; no state or resources are owned.
struct SegHeadPropagateOp {
    // Keeps the new nonnegative segment head, otherwise retaining the preceding head.
    // return: scalar - most recent nonnegative segment-head marker
    __host__ __device__ __forceinline__
    int operator()(
        int a, // input: scalar - preceding propagated segment head
        int b  // input: scalar - next head marker, negative when no head starts here
    ) const
    {
        return (b >= 0) ? b : a;
    }
};

// Extracts reference indices and marks the start of each sorted reference segment.
__global__ void mark_boundaries_extract_ref_kernel(
    const ull* __restrict__ d_sorted_keys, // input: (N,) - sorted device keys with reference index in the high 32 bits
    int* __restrict__ d_seg_head_idx,      // output: (N,) - device head markers: head position or -1 for non-heads
    int* __restrict__ d_sorted_rpts_idx,   // output: (N,) - device reference index per sorted position
    int N                                  // input: scalar - number of sorted key/value elements
)
{
    const int tidx = blockIdx.x * blockDim.x + threadIdx.x;
    if (tidx >= N) return;

    const int curr_ref = static_cast<int>(d_sorted_keys[tidx] >> 32);
    d_sorted_rpts_idx[tidx] = curr_ref;

    const int prev_ref = (tidx > 0) ? static_cast<int>(d_sorted_keys[tidx - 1] >> 32) : -1;
    const int is_boundary = (tidx == 0) | (curr_ref != prev_ref);
    d_seg_head_idx[tidx] = is_boundary * tidx - (1 - is_boundary);
}

// Computes each sorted element position relative to its segment head.
__global__ void compute_niche_rank_kernel(
    const int* __restrict__ d_seg_head_idx, // input: (N,) - device propagated segment-head position per sorted element
    int* __restrict__ d_niche_rank,         // output: (N,) - device zero-based rank within each reference segment
    int N                                   // input: scalar - number of sorted key/value elements
)
{
    const int tidx = blockIdx.x * blockDim.x + threadIdx.x;
    if (tidx < N) {
        d_niche_rank[tidx] = tidx - d_seg_head_idx[tidx];
    }
}

} // namespace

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
    int begin_bit,            // input: scalar - first radix key bit, inclusive
    int end_bit               // input: scalar - last radix key bit, exclusive
)
{
    if (N <= 0) return;

    void*  d_temp_storage     = nullptr;
    size_t temp_storage_bytes = 0;

    cub::DoubleBuffer<ull> keys_double_buf(d_keys_buf, d_keys_buf_alt);
    cub::DoubleBuffer<int> idx_double_buf(d_locidx_buf, d_locidx_buf_alt);

    cub::DeviceRadixSort::SortPairs(
        d_temp_storage, temp_storage_bytes, keys_double_buf, idx_double_buf, N, begin_bit, end_bit, exec_stream
    );

    CUDA_CHECK(cudaMallocFromPoolAsync(&d_temp_storage, temp_storage_bytes, exec_pool, exec_stream));
    cub::DeviceRadixSort::SortPairs(
        d_temp_storage, temp_storage_bytes, keys_double_buf, idx_double_buf, N, begin_bit, end_bit, exec_stream
    );
    CUDA_CHECK(cudaFreeAsync(d_temp_storage, exec_stream));

    d_keys_buf   = keys_double_buf.Current();
    d_locidx_buf = idx_double_buf.Current();
}

// Extracts reference indices and marks the start of each sorted reference segment.
void mark_boundaries_extract_ref(
    const ull* d_sorted_keys, // input: (N,) - sorted device keys with reference index in the high 32 bits
    int* d_seg_head_idx,      // output: (N,) - device head markers: head position or -1 for non-heads
    int* d_sorted_rpts_idx,   // output: (N,) - device reference index per sorted position
    int N,                    // input: scalar - number of sorted key/value elements
    cudaStream_t exec_stream  // input: scalar - CUDA stream ordering this operation
)
{
    if (N <= 0) return;

    const int grid_size = (N + BLK_SIZE_COMMON - 1) / BLK_SIZE_COMMON;
    mark_boundaries_extract_ref_kernel<<<grid_size, BLK_SIZE_COMMON, 0, exec_stream>>>(
        d_sorted_keys, d_seg_head_idx, d_sorted_rpts_idx, N
    );
    CUDA_CHECK(cudaGetLastError());
}

// Propagates segment-head positions in place with an inclusive device scan.
void run_segment_head_scan(
    int* d_seg_head_idx,      // update: (N,) - device head markers replaced by propagated head positions
    int N,                    // input: scalar - number of sorted key/value elements
    cudaMemPool_t& exec_pool, // input: scalar - caller-owned CUDA pool for temporary allocations
    cudaStream_t exec_stream  // input: scalar - CUDA stream ordering this operation
)
{
    if (N <= 0) return;

    void*  d_temp_storage     = nullptr;
    size_t temp_storage_bytes = 0;

    SegHeadPropagateOp op;
    cub::DeviceScan::InclusiveScan(
        d_temp_storage, temp_storage_bytes, d_seg_head_idx, d_seg_head_idx, op, N, exec_stream
    );

    CUDA_CHECK(cudaMallocFromPoolAsync(&d_temp_storage, temp_storage_bytes, exec_pool, exec_stream));
    cub::DeviceScan::InclusiveScan(
        d_temp_storage, temp_storage_bytes, d_seg_head_idx, d_seg_head_idx, op, N, exec_stream
    );
    CUDA_CHECK(cudaFreeAsync(d_temp_storage, exec_stream));
}

// Computes each sorted element position relative to its segment head.
void compute_niche_rank(
    const int* d_seg_head_idx, // input: (N,) - device propagated segment-head position per sorted element
    int* d_niche_rank,         // output: (N,) - device zero-based rank within each reference segment
    int N,                     // input: scalar - number of sorted key/value elements
    cudaStream_t exec_stream   // input: scalar - CUDA stream ordering this operation
)
{
    if (N <= 0) return;

    const int grid_size = (N + BLK_SIZE_COMMON - 1) / BLK_SIZE_COMMON;
    compute_niche_rank_kernel<<<grid_size, BLK_SIZE_COMMON, 0, exec_stream>>>(d_seg_head_idx, d_niche_rank, N);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ref_segment_ops
