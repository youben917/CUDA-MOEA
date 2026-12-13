#include <cub/block/block_scan.cuh>
#include <cub/block/block_reduce.cuh>
#include "runner/cuda_gather_survivors.cuh"
#include "cuda_moea/selection/nsga3/kernels/nsga3_population_update.cuh"
#include "cuda_moea/selection/nsga3/kernels/non_dominated_sort.cuh"

#include <thrust/sort.h>
// ==================================================================================== //
// Stacks parent then offspring decision rows into a preallocated population of size 2 * N.
void nsga3::merge_pop(
    const PopData& d_pop,     // input: object - borrowed device decisions (N, D)
    const PopData& d_off,     // input: object - offspring decisions (N, D)
    PopData&       d_mixpop,  // output: object - allocated merged decisions (2 * N, D)
    const int D,              // input: scalar - positive scalar decision-variable count and physical decision-row stride
    const int N,              // input: scalar - positive row count; merge operations allocate space for twice this count
    cudaStream_t exec_stream  // input: scalar - borrowed CUDA stream ordering all queued reads and writes
)
{
    const size_t genes = size_t(N) * D;
    if (d_pop.d_pop != d_mixpop.d_pop)
        CUDA_CHECK(cudaMemcpyAsync(d_mixpop.d_pop, d_pop.d_pop, genes * sizeof(float), cudaMemcpyDeviceToDevice, exec_stream));
    if (d_off.d_pop != d_mixpop.d_pop + genes)
        CUDA_CHECK(cudaMemcpyAsync(d_mixpop.d_pop + genes, d_off.d_pop, genes * sizeof(float), cudaMemcpyDeviceToDevice, exec_stream));
}
// ==================================================================================== //
// Horizontal Stack Kernel for Fitness Matrices
// ==================================================================================== //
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
        const size_t input_idx = size_t(m) * N + col_idx;

        float val_fit   = d_fit[input_idx];
        float val_offit = d_offit[input_idx];

        const size_t output_row_base = size_t(m) * (2 * N);

        d_mixfit[output_row_base + col_idx] = val_fit;
        d_mixfit[output_row_base + N + col_idx] = val_offit;
    }
}
// ==================================================================================== //
// Queues objective-row concatenation from two populations of N into physical stride 2 * N.
void nsga3::merge_fv(
    const float* d_fv,        // input: (M, N) - objective-major device values; physical row stride N
    const float* d_offfv,     // input: (M, N) - contiguous offspring objectives in objective-major order
    float*       d_mixfv,     // output: (M, N_mix) - merged device objectives with physical stride N_mix; merge/update wrappers use N_mix = 2 * N
    const int M,              // input: scalar - positive objective count
    const int N,              // input: scalar - positive row count; merge operations allocate space for twice this count
    cudaStream_t exec_stream  // input: scalar - borrowed CUDA stream ordering all queued reads and writes
)
{
    constexpr int WPB = 8;
    constexpr int BLK_SIZE = WPB * WS;
    const int N_BLKS = (N + BLK_SIZE - 1) / BLK_SIZE;

    matrices_hstack_kernel<<<N_BLKS, BLK_SIZE, 0, exec_stream>>>(d_fv, d_offfv, d_mixfv, M, N);
    CUDA_CHECK(cudaGetLastError());
}
// ==================================================================================== //
// Horizontal Stack Kernel for Constraint Values
// ==================================================================================== //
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
// ==================================================================================== //
// Queues parent and offspring CV concatenation into a preallocated vector of length 2 * N.
void nsga3::merge_cv(
    const float* d_cv,        // input: (N,) - device constraint violations; feasibility uses equality to FEASIBLE_CV
    const float* d_offcv,     // input: (N,) - device offspring constraint violations
    float*       d_mixcv,     // output: (N_mix,) - merged device constraint violations; merge/update wrappers use N_mix = 2 * N
    const int N,              // input: scalar - positive row count; merge operations allocate space for twice this count
    cudaStream_t exec_stream  // input: scalar - borrowed CUDA stream ordering all queued reads and writes
)
{
    constexpr int WPB = 8;
    constexpr int BLK_SIZE = WPB * WS;
    const int N_BLKS = (N + BLK_SIZE - 1) / BLK_SIZE;

    constraint_value_hstack_kernel<<<N_BLKS, BLK_SIZE, 0, exec_stream>>>(d_cv, d_offcv, d_mixcv, N);
    CUDA_CHECK(cudaGetLastError());
}
// ==================================================================================== //
// Population Update Kernel - Float4 Vectorized Path (D % 4 == 0)
// ==================================================================================== //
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

    const size_t src_base = size_t(src_row) * D;
    const size_t dst_base = size_t(row_idx) * D;

    const float4* __restrict__ src_ptr4 = reinterpret_cast<const float4*>(d_mixpop + src_base);
    float4*       __restrict__ dst_ptr4 = reinterpret_cast<float4*>(d_pop + dst_base);

    #pragma unroll 4
    for (int col4 = tid; col4 < D4; col4 += stride) {
        dst_ptr4[col4] = src_ptr4[col4];
    }
}
// ==================================================================================== //
// Population Update Kernel - Scalar Fallback Path
// ==================================================================================== //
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

    const size_t src_base = size_t(src_row) * D;
    const size_t dst_base = size_t(row_idx) * D;

    for (int col = tid; col < D; col += stride) {
        d_pop[dst_base + col] = d_mixpop[src_base + col];
    }
}
// ==================================================================================== //
// Host Function: Population Update Launcher with Smart Dispatch
// ==================================================================================== //
// Queues a decision-row gather, choosing float4 copies when D is divisible by four.
void launch_pop_update_kernel(
    const float* d_mixpop,       // input: (capacity, D) - device merged decisions; every selected source row must fit capacity
    const int*   d_nextpop_idx,  // input: (N,) - device source row indices in the merged population; no sorting here
    float*       d_pop,          // output: (N, D) - device gathered decision rows
    int N,                       // input: scalar - positive row count; merge operations allocate space for twice this count
    int D,                       // input: scalar - positive scalar decision-variable count and physical decision-row stride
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
// ==================================================================================== //
// Fitness, Constraint Values and Fronts Update Kernel
// ==================================================================================== //
// Gathers objective values, CV, and front ranks using selected merged-population indices.
__global__ void fit_and_fronts_update_kernel(
    const float* __restrict__ d_mixcv,        // input: (N_mix,) - merged device constraint violations; merge/update wrappers use N_mix = 2 * N
    const float* __restrict__ d_mixfit,       // input: (M, N_mix) - merged device objectives with physical stride N_mix; merge/update wrappers use N_mix = 2 * N
    const int*   __restrict__ d_mixfronts,    // input: (N_mix,) - merged device front ranks; merge/update wrappers use N_mix = 2 * N
    const int*   __restrict__ d_nextpop_idx,  // input: (N,) - device source row indices in the merged population; no sorting here
    float*       __restrict__ d_cv,           // output: (N,) - device gathered constraint violations
    float*       __restrict__ d_fit,          // output: (M, N) - objective-major device values; physical row stride N
    int*         __restrict__ d_fronts,       // output: (N,) - device non-dominated front rank per individual
    int N,                                    // input: scalar - positive row count; merge operations allocate space for twice this count
    int N_mix,                                // input: scalar - merged population capacity and physical source objective stride
    int M                                     // input: scalar - positive objective count
)
{
    int glb_idx = blockDim.x * blockIdx.x + threadIdx.x;
    if (glb_idx >= N) return;

    int src_idx = d_nextpop_idx[glb_idx];

    // Update fitness values
    #pragma unroll
    for (int m = 0; m < M; m++) {
        d_fit[size_t(m) * N + glb_idx] = d_mixfit[size_t(m) * N_mix + src_idx];
    }

    // Update pareto fronts
    d_fronts[glb_idx] = d_mixfronts[src_idx];

    // Update constraint values
    d_cv[glb_idx] = d_mixcv[src_idx];
}
// ==================================================================================== //
// Queues the selected objective, CV, and front-rank gather with output stride N.
void launch_fit_and_fronts_update_kernel(
    const float* d_mixcv,        // input: (N_mix,) - merged device constraint violations; merge/update wrappers use N_mix = 2 * N
    const float* d_mixfit,       // input: (M, N_mix) - merged device objectives with physical stride N_mix; merge/update wrappers use N_mix = 2 * N
    const int*   d_mixfronts,    // input: (N_mix,) - merged device front ranks; merge/update wrappers use N_mix = 2 * N
    int*         d_nextpop_idx,  // input: (N,) - device source row indices in the merged population; no sorting here
    float*       d_cv,           // output: (N,) - device gathered constraint violations
    float*       d_fit,          // output: (M, N) - objective-major device values; physical row stride N
    int*         d_fronts,       // output: (N,) - device non-dominated front rank per individual
    int N,                       // input: scalar - positive row count; merge operations allocate space for twice this count
    int N_mix,                   // input: scalar - merged population capacity and physical source objective stride
    int M,                       // input: scalar - positive objective count
    cudaStream_t exec_stream     // input: scalar - borrowed CUDA stream ordering all queued reads and writes
)
{
    constexpr int BLK_SIZE = 256;
    const int GRID_SIZE = (N + BLK_SIZE - 1) / BLK_SIZE;
    fit_and_fronts_update_kernel<<<GRID_SIZE, BLK_SIZE, 0, exec_stream>>>(
        d_mixcv, d_mixfit, d_mixfronts, d_nextpop_idx, d_cv, d_fit, d_fronts, N, N_mix, M);
    CUDA_CHECK(cudaGetLastError());
}
// ==================================================================================== //
// Sorts selected indices in place, gathers the next population, and carries the current ideal point forward.
namespace {
__global__ void mark_survivors(const int* selected, unsigned* words, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) atomicOr(words + selected[i] / 32, 1u << (selected[i] % 32));
}

template<bool Tiled, bool Paired = false>
__global__ void emit_ordered_rows(const unsigned* words, int* selected, int nwords,
                                  const int* current = nullptr, int* next = nullptr, int n = 0) {
    using Sum = cub::BlockReduce<int, 128>;
    using Scan = cub::BlockScan<int, 128>;
    __shared__ typename Sum::TempStorage sum;
    __shared__ typename Scan::TempStorage scan;
    __shared__ int begin;
    const int lane = threadIdx.x, first = blockIdx.x * 128;
    static_assert(packed_tile_words == 128);
    if constexpr (Tiled) {
        if (!lane) begin = words[nwords + first];
    } else {
        int before = 0;
        for (int i = lane; i < first; i += 128) before += __popc(words[i]);
        int total = Sum(sum).Sum(before);
        if (!lane) begin = total;
    }
    __syncthreads();
    const int word = first + lane;
    unsigned mask = word < nwords ? words[word] : 0;
    int pos;
    Scan(scan).ExclusiveSum(__popc(mask), pos);
    pos += begin;
    if (word >= nwords) return;
    if constexpr (Paired) {
        // Emit only real holes in the last word of a partial warp.
        const int valid = min(WS, 2 * n - WS * word);
        unsigned holes = ~mask & (0xffffffffu >> (WS - valid));
        int unused = n + WS * word - pos;
        while (holes) {
            next[unused++] = current[32 * word + __ffs(holes) - 1];
            holes &= holes - 1;
        }
    }
    while (mask) {
        const int id = 32 * word + __ffs(mask) - 1;
        if constexpr (Paired) next[pos] = current[id];
        selected[pos++] = id;
        mask &= mask - 1;
    }
}
}

void nsga3::update_iter_vars(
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
    const float* parents,
    const float* offspring,
    unsigned* selected_bits,
    survivor_gather::RowMap* row_map,  // optional in-place storage for sorted survivors
    bool defer_decisions  // caller replays decisions after releasing mixed metadata
)
{
    const int N_mix = 2 * N;

    // Sort d_newpop_gidx for better memory access coalescing
    if (selected_bits) {
        const int words = (2 * N + 31) / 32;
        CUDA_CHECK(cudaMemsetAsync(selected_bits, 0, words * sizeof(unsigned), exec_stream));
        mark_survivors<<<(N + 255) / 256, 256, 0, exec_stream>>>(d_newpop_gidx, selected_bits, N);
        const int tiles = (words + packed_tile_words - 1) / packed_tile_words;
        // A paired map needs both the sorted survivors and the unused
        // physical slots, including when the ranker uses the smaller path.
        if (use_large_fronts(N) || (row_map && row_map->paired)) {
            prefix_packed_tiles(selected_bits, nullptr, words, exec_stream);
            if (row_map && row_map->paired) {
                emit_ordered_rows<true, true><<<tiles, packed_tile_words, 0, exec_stream>>>(
                    selected_bits, d_newpop_gidx, words, row_map->current, row_map->next, N);
            } else {
                emit_ordered_rows<true><<<tiles, packed_tile_words, 0, exec_stream>>>(selected_bits, d_newpop_gidx, words);
            }
        } else {
            emit_ordered_rows<false><<<tiles, packed_tile_words, 0, exec_stream>>>(selected_bits, d_newpop_gidx, words);
        }
        CUDA_CHECK(cudaGetLastError());
    } else {
        thrust::sort(thrust::cuda::par.on(exec_stream), d_newpop_gidx, d_newpop_gidx + N);
    }

    // Every selected row overwrites its rank. Finish all reads of the
    // mixed arrays before the caller recycles them for the replay slab.
    launch_fit_and_fronts_update_kernel(d_mixcv, d_mixfv, d_mixfronts, d_newpop_gidx, d_cv, d_fv,
                                        d_fronts, N, N_mix, M, exec_stream);
    CUDA_CHECK(cudaMemcpyAsync(d_idpts_last, d_idpts, M * FLOAT_SIZE, cudaMemcpyDeviceToDevice, exec_stream));
    if (defer_decisions) return;

    if (row_map && row_map->paired) {
        std::swap(row_map->current, row_map->next);
    } else if (row_map) {
        survivor_gather::replace(*row_map, d_pop.d_pop, offspring, d_newpop_gidx, N, D, nullptr, exec_stream);
    } else if (parents) {
        survivor_gather::launch(parents, offspring, d_newpop_gidx, d_pop.d_pop, N, N, N, D, exec_stream);
    } else {
        launch_pop_update_kernel(d_mixpop.d_pop, d_newpop_gidx, d_pop.d_pop, N, D, exec_stream);
    }
}
