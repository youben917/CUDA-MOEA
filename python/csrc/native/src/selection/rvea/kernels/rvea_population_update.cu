#include "runner/cuda_gather_survivors.cuh"
#include "cuda_moea/selection/rvea/kernels/rvea_population_update.cuh"

#include <thrust/sort.h>

namespace {

// Vertical Stack Two-Pass Kernel - Single Source Copy
// Copies one contiguous source segment into a destination scalar offset; other destination elements are unchanged.
__global__ void vstack_twopass_kernel(
    const float* __restrict__ d_src,  // input: (total_elements,) - contiguous device source scalars
    float* __restrict__ d_dst,        // update: (capacity,) - device destination; only [offset, offset + total_elements) is written
    int total_elements,               // input: scalar - number of source float scalars to copy; destination capacity must include offset
    int offset                        // input: scalar - nonnegative destination offset in float scalars; normally zero or N * D
)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;

    if (tid < total_elements) {
        d_dst[tid + offset] = d_src[tid];
    }
}

// Horizontal Stack Kernel for Fitness Matrices
// Concatenates parent and offspring columns independently in each objective row.
__global__ void matrices_hstack_kernel(
    const float* __restrict__ d_fit,     // input: (M, N) - objective-major device values; physical row stride N
    const float* __restrict__ d_offit,   // input: (M, N) - contiguous offspring objectives in objective-major order
    float* __restrict__       d_mixfit,  // output: (M, N_mix) - merged device objectives with physical stride N_mix; merge/update wrappers use N_mix = 2 * N
    int                       M,         // input: scalar - positive objective count
    int                       N          // input: scalar - positive row count; merge operations allocate space for twice this count
)
{
    int col_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (col_idx >= N) return;

    for (int m = 0; m < M; m++) {
        int input_idx = m * N + col_idx;

        float val_fit   = d_fit[input_idx];
        float val_offit = d_offit[input_idx];

        int output_row_base = m * (2 * N);

        d_mixfit[output_row_base + col_idx]     = val_fit;
        d_mixfit[output_row_base + N + col_idx] = val_offit;
    }
}

// Horizontal Stack Kernel for Constraint Values
// Copies parent CV then offspring CV into the two halves of a merged vector.
__global__ void constraint_value_hstack_kernel(
    const float* __restrict__ d_cv,     // input: (N,) - device constraint violations; feasibility uses equality to FEASIBLE_CV
    const float* __restrict__ d_offcv,  // input: (N,) - device offspring constraint violations
    float* __restrict__       d_mixcv,  // output: (N_mix,) - merged device constraint violations; merge/update wrappers use N_mix = 2 * N
    int                       N         // input: scalar - positive row count; merge operations allocate space for twice this count
)
{
    int tidx = blockIdx.x * blockDim.x + threadIdx.x;
    if (tidx >= N) return;

    d_mixcv[tidx]     = d_cv[tidx];
    d_mixcv[N + tidx] = d_offcv[tidx];
}

// Population Update Kernel - Float4 Vectorized Path (D % 4 == 0)
// Gathers N decision rows using aligned float4 copies; requires D divisible by four.
__global__ void pop_update_float4_kernel(
    const float* __restrict__ d_mixpop,       // input: (capacity, D) - device merged decisions; every selected source row must fit capacity
    const int*   __restrict__ d_nextpop_idx,  // input: (N,) - device source row indices in the merged population; no sorting here
    float*       __restrict__ d_pop,          // output: (N, D) - device gathered decision rows
    int N,                                    // input: scalar - positive row count; merge operations allocate space for twice this count
    int D                                     // input: scalar - positive scalar decision-variable count and physical decision-row stride
)
{
    const int row_idx = blockIdx.x;
    if (row_idx >= N) return;

    const int src_row = d_nextpop_idx[row_idx];
    const int tid = threadIdx.x;
    const int stride = blockDim.x;
    const int D4 = D >> 2;

    const int src_base = src_row * D;
    const int dst_base = row_idx * D;

    const float4* __restrict__ src_ptr4 = reinterpret_cast<const float4*>(d_mixpop + src_base);
    float4*       __restrict__ dst_ptr4 = reinterpret_cast<float4*>(d_pop + dst_base);

    #pragma unroll 4
    for (int col4 = tid; col4 < D4; col4 += stride) {
        dst_ptr4[col4] = src_ptr4[col4];
    }
}

// Population Update Kernel - Scalar Fallback Path
// Gathers N decision rows with scalar copies for arbitrary positive D.
__global__ void pop_update_scalar_kernel(
    const float* __restrict__ d_mixpop,       // input: (capacity, D) - device merged decisions; every selected source row must fit capacity
    const int*   __restrict__ d_nextpop_idx,  // input: (N,) - device source row indices in the merged population; no sorting here
    float*       __restrict__ d_pop,          // output: (N, D) - device gathered decision rows
    int N,                                    // input: scalar - positive row count; merge operations allocate space for twice this count
    int D                                     // input: scalar - positive scalar decision-variable count and physical decision-row stride
)
{
    const int row_idx = blockIdx.x;
    if (row_idx >= N) return;

    const int src_row = d_nextpop_idx[row_idx];
    const int tid = threadIdx.x;
    const int stride = blockDim.x;

    const int src_base = src_row * D;
    const int dst_base = row_idx * D;

    for (int col = tid; col < D; col += stride) {
        d_pop[dst_base + col] = d_mixpop[src_base + col];
    }
}

// Queues a decision-row gather, choosing float4 copies when D is divisible by four.
void launch_pop_update_kernel(
    const float* d_mixpop,       // input: (capacity, D) - device merged decisions; every selected source row must fit capacity
    const int*   d_nextpop_idx,  // input: (N,) - device source row indices in the merged population; no sorting here
    float*       d_pop,          // output: (N, D) - device gathered decision rows
    int          N,              // input: scalar - positive row count; merge operations allocate space for twice this count
    int          D,              // input: scalar - positive scalar decision-variable count and physical decision-row stride
    cudaStream_t exec_stream     // input: scalar - borrowed CUDA stream ordering all queued reads and writes
)
{
    constexpr int BLOCK_SIZE = 256;
    const int grid_size = N;

    if ((D & 3) == 0) {
        pop_update_float4_kernel<<<grid_size, BLOCK_SIZE, 0, exec_stream>>>(d_mixpop, d_nextpop_idx, d_pop, N, D);
    } else {
        pop_update_scalar_kernel<<<grid_size, BLOCK_SIZE, 0, exec_stream>>>(d_mixpop, d_nextpop_idx, d_pop, N, D);
    }
    CUDA_CHECK(cudaGetLastError());
}

// Fitness + constraint values update kernel (RVEA variant: no fronts gather).
constexpr float SENTINEL_FV = 1e15f;
constexpr float SENTINEL_CV = 1e15f;

// Gathers only active winners while retaining the allocated physical objective stride.
__global__ void fv_cv_update_kernel(
    const float* __restrict__ d_mixcv,        // input: (N_mix,) - merged device constraint violations; merge/update wrappers use N_mix = 2 * N
    const float* __restrict__ d_mixfv,        // input: (M, N_mix) - merged device objectives with physical stride N_mix; merge/update wrappers use N_mix = 2 * N
    const int*   __restrict__ d_nextpop_idx,  // input: (N_active,) - device source row indices in the merged population; no sorting here
    float*       __restrict__ d_cv,           // output: (N_active,) - device gathered constraint violations
    float*       __restrict__ d_fv,           // update: (M, N_stride) - objective-major device values; only first N_active columns written
    int N_active,                             // input: scalar - positive active prefix length, at most the allocated population capacity
    int N_mix,                                // input: scalar - merged population capacity and physical source objective stride
    int N_stride,                             // input: scalar - physical destination objective-row stride; at least the active count
    int M,  // input: scalar - positive objective count
    const int* d_current
)
{
    int glb_idx = blockDim.x * blockIdx.x + threadIdx.x;
    if (glb_idx >= N_active) return;
    if (d_current && glb_idx >= *d_current) {
        d_cv[glb_idx] = SENTINEL_CV;
        for (int m = 0; m < M; ++m) d_fv[m * N_stride + glb_idx] = SENTINEL_FV;
        return;
    }

    const int src_idx = d_nextpop_idx[glb_idx];

    #pragma unroll
    for (int m = 0; m < M; m++) {
        d_fv[m * N_stride + glb_idx] = d_mixfv[m * N_mix + src_idx];
    }

    d_cv[glb_idx] = d_mixcv[src_idx];
}

// Queues active-winner objective and CV gathering with independent source and destination strides.
void launch_fv_cv_update_kernel(
    const float* d_mixcv,        // input: (N_mix,) - merged device constraint violations; merge/update wrappers use N_mix = 2 * N
    const float* d_mixfv,        // input: (M, N_mix) - merged device objectives with physical stride N_mix; merge/update wrappers use N_mix = 2 * N
    int*         d_nextpop_idx,  // input: (N_active,) - device source row indices in the merged population; no sorting here
    float*       d_cv,           // output: (N_active,) - device gathered constraint violations
    float*       d_fv,           // update: (M, N_stride) - objective-major device values; only first N_active columns written
    int          N_active,       // input: scalar - positive active prefix length, at most the allocated population capacity
    int          N_mix,          // input: scalar - merged population capacity and physical source objective stride
    int          N_stride,       // input: scalar - physical destination objective-row stride; at least the active count
    int          M,              // input: scalar - positive objective count
    cudaStream_t exec_stream,  // input: scalar - borrowed CUDA stream ordering all queued reads and writes
    const int* d_current
)
{
    constexpr int BLK_SIZE = 256;
    const int GRID_SIZE = (N_active + BLK_SIZE - 1) / BLK_SIZE;
    fv_cv_update_kernel<<<GRID_SIZE, BLK_SIZE, 0, exec_stream>>>(
        d_mixcv, d_mixfv, d_nextpop_idx, d_cv, d_fv, N_active, N_mix, N_stride, M, d_current);
    CUDA_CHECK(cudaGetLastError());
}


// Writes 1e15 objective/CV sentinels into the inactive suffix; decision rows remain unchanged.
__global__ void write_sentinels_kernel(
    float* __restrict__ d_fv,  // update: (M, N_stride) - objective-major device values; only inactive suffix is filled with 1e15
    float* __restrict__ d_cv,  // update: (N,) - device CV; only [N_active, N) receives 1e15
    int N_active,              // input: scalar - positive active prefix length, at most the allocated population capacity
    int N,                     // input: scalar - positive row count; merge operations allocate space for twice this count
    int N_stride,              // input: scalar - physical destination objective-row stride; at least the active count
    int M                      // input: scalar - positive objective count
)
{
    int tidx = blockIdx.x * blockDim.x + threadIdx.x;
    int dead_idx = N_active + tidx;
    if (dead_idx >= N) return;

    d_cv[dead_idx] = SENTINEL_CV;

    for (int m = 0; m < M; m++) {
        d_fv[m * N_stride + dead_idx] = SENTINEL_FV;
    }
}

} // namespace

void rvea::gather_active_fitness(const float* mixcv, const float* mixfv, int* selected,
                                 float* cv, float* fv, int n, int m, const int* active, cudaStream_t stream) {
    launch_fv_cv_update_kernel(mixcv, mixfv, selected, cv, fv, n, 2 * n, n, m, stream, active);
}

// Stacks parent then offspring decision rows into a preallocated population of size 2 * N.
void rvea::merge_pop(
    const PopData& d_pop,       // input: object - borrowed device decisions (N, D)
    const PopData& d_off,       // input: object - offspring decisions (N, D)
    PopData&       d_mixpop,    // output: object - allocated merged decisions (2 * N, D)
    const int      D,           // input: scalar - positive scalar decision-variable count and physical decision-row stride
    const int      N,           // input: scalar - positive row count; merge operations allocate space for twice this count
    cudaStream_t   exec_stream  // input: scalar - borrowed CUDA stream ordering all queued reads and writes
)
{
    constexpr int WPB = 8;
    constexpr int BLK_SIZE = WPB * WS;
    const int tot_eles = N * D;
    const int N_BLKS   = (tot_eles + BLK_SIZE - 1) / BLK_SIZE;

    // Pass 1: Copy d_pop to first half
    vstack_twopass_kernel<<<N_BLKS, BLK_SIZE, 0, exec_stream>>>(d_pop.d_pop, d_mixpop.d_pop, tot_eles, 0);
    // The production iterator evaluates offspring in their final merged rows.
    if (d_off.d_pop != d_mixpop.d_pop + tot_eles) {
        vstack_twopass_kernel<<<N_BLKS, BLK_SIZE, 0, exec_stream>>>(d_off.d_pop, d_mixpop.d_pop, tot_eles, tot_eles);
    }
    CUDA_CHECK(cudaGetLastError());
}

// Queues objective-row concatenation from two populations of N into physical stride 2 * N.
void rvea::merge_fv(
    const float* d_fv,        // input: (M, N) - objective-major device values; physical row stride N
    const float* d_offfv,     // input: (M, N) - contiguous offspring objectives in objective-major order
    float*       d_mixfv,     // output: (M, N_mix) - merged device objectives with physical stride N_mix; merge/update wrappers use N_mix = 2 * N
    const int    M,           // input: scalar - positive objective count
    const int    N,           // input: scalar - positive row count; merge operations allocate space for twice this count
    cudaStream_t exec_stream  // input: scalar - borrowed CUDA stream ordering all queued reads and writes
)
{
    constexpr int WPB = 8;
    constexpr int BLK_SIZE = WPB * WS;
    const int N_BLKS = (N + BLK_SIZE - 1) / BLK_SIZE;

    matrices_hstack_kernel<<<N_BLKS, BLK_SIZE, 0, exec_stream>>>(d_fv, d_offfv, d_mixfv, M, N);
    CUDA_CHECK(cudaGetLastError());
}

// Queues parent and offspring CV concatenation into a preallocated vector of length 2 * N.
void rvea::merge_cv(
    const float* d_cv,        // input: (N,) - device constraint violations; feasibility uses equality to FEASIBLE_CV
    const float* d_offcv,     // input: (N,) - device offspring constraint violations
    float*       d_mixcv,     // output: (N_mix,) - merged device constraint violations; merge/update wrappers use N_mix = 2 * N
    const int    N,           // input: scalar - positive row count; merge operations allocate space for twice this count
    cudaStream_t exec_stream  // input: scalar - borrowed CUDA stream ordering all queued reads and writes
)
{
    constexpr int WPB = 8;
    constexpr int BLK_SIZE = WPB * WS;
    const int N_BLKS = (N + BLK_SIZE - 1) / BLK_SIZE;

    constraint_value_hstack_kernel<<<N_BLKS, BLK_SIZE, 0, exec_stream>>>(d_cv, d_offcv, d_mixcv, N);
    CUDA_CHECK(cudaGetLastError());
}

// Sorts active selected indices in place, gathers their decisions and scores, and fills inactive scores with 1e15.
void rvea::update_iter_vars(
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
    const float* parents,
    const float* offspring,
    int previous_active,
    bool sorted,
    const int* d_previous, const int* d_current,  // optional device live counts for sorted double-buffered updates
    survivor_gather::RowMap* row_map  // optional in-place storage for sorted survivors
)
{
    const int N_mix = 2 * N;

    // Sort only N_active indices for better memory coalescing in gather kernels.
    if (!sorted) thrust::sort(thrust::cuda::par.on(exec_stream), d_newpop_gidx, d_newpop_gidx + N_active);

    if (row_map) {
        survivor_gather::replace(*row_map, d_pop.d_pop, offspring, d_newpop_gidx, N, D, d_current, exec_stream);
    } else if (parents) {
        survivor_gather::launch(parents, offspring, d_newpop_gidx, d_pop.d_pop, N, N_active, previous_active, D, exec_stream, d_previous, d_current);
    } else {
        launch_pop_update_kernel(d_mixpop.d_pop, d_newpop_gidx, d_pop.d_pop, N_active, D, exec_stream);
    }
    launch_fv_cv_update_kernel(d_mixcv, d_mixfv, d_newpop_gidx, d_cv, d_fv, N_active, N_mix, N, M, exec_stream, d_current);
    const int N_dead = N - N_active;
    if (N_dead <= 0) return;

    constexpr int BLK_SIZE = 256;
    const int GRID_SIZE = (N_dead + BLK_SIZE - 1) / BLK_SIZE;
    write_sentinels_kernel<<<GRID_SIZE, BLK_SIZE, 0, exec_stream>>>(
        d_fv, d_cv, N_active, N, N, M);
    CUDA_CHECK(cudaGetLastError());
}
