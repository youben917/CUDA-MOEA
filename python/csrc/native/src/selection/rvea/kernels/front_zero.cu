#include "cuda_moea/selection/rvea/kernels/front_zero.cuh"
#include "cuda_moea/core/cuda/cuda_runtime_dominance.cuh"

#include <math_constants.h>
#include <algorithm>
#include <cstdio>

#include <thrust/copy.h>
#include <thrust/execution_policy.h>
#include <thrust/functional.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/transform_reduce.h>

namespace {

// Pads even objective counts to an odd shared-memory stride.
// return: scalar - odd objective tile stride
template<
    int M // input: scalar - compile-time objective count
>
constexpr int padded_M() {
    return (M % 2 == 0) ? (M + 1) : M;
}

// Builds packed constraint-dominance rows for active population columns only.
template<
    int M = 3,  // input: scalar - compile-time objective count
    int WPB = 6 // input: scalar - warps per CUDA block
>
__global__ void constraint_dominatee_bitmask_kernel_active(
    const float* __restrict__ d_cv,           // input: (N,) - constraint values
    const float* __restrict__ d_fv,           // input: (M, N_stride) - fitness values
    uint32_t* __restrict__ d_dominatee_mask,  // output: (N_active, N_tiles) - dominatee bitmask
    int N_active,                             // input: scalar - number of active individuals
    int N_stride,
    int* presence
)
{
    constexpr uint32_t FMASK = 0xFFFFFFFFu;
    constexpr int M_PAD = padded_M<M>();

    const int N_tiles = (N_active + WS - 1) / WS;
    const ll TOT_TILES = ll(N_tiles) * N_tiles;

    const int tidx = threadIdx.x;
    const int warp_idx = tidx / WS;
    const int lane_idx = tidx % WS;

    __shared__ float    s_tiles_p[WPB][WS][M_PAD];
    __shared__ float    s_tiles_q[WPB][WS][M_PAD];

    const int tile_base = blockIdx.x * WPB + warp_idx;
    const int stride = gridDim.x * WPB;

    for (ll tile_idx = tile_base; tile_idx < TOT_TILES; tile_idx += stride) {
        const int tile_row = tile_idx / N_tiles;
        const int tile_col = tile_idx % N_tiles;
        const int tile_p_base = tile_row * WS;
        const int tile_q_base = tile_col * WS;

        const int glb_p = tile_p_base + lane_idx;
        const int glb_q = tile_q_base + lane_idx;

        const float cv_q = (glb_q < N_active) ? __ldg(&d_cv[glb_q]) : CUDART_INF_F;
        const float cv_p_reg = (glb_p < N_active) ? __ldg(&d_cv[glb_p]) : CUDART_INF_F;

        #pragma unroll
        for (int m = 0; m < M; ++m) {
            s_tiles_p[warp_idx][lane_idx][m] =
                (glb_p < N_active) ? __ldg(&d_fv[m * N_stride + glb_p]) : CUDART_INF_F;
            s_tiles_q[warp_idx][lane_idx][m] =
                (glb_q < N_active) ? __ldg(&d_fv[m * N_stride + glb_q]) : CUDART_INF_F;
        }
        __syncwarp();

        const bool q_feas = (cv_q == FEASIBLE_CV);
        uint32_t target_mask = 0;

        #pragma unroll
        for (int bmsk_idx = 0; bmsk_idx < WS; ++bmsk_idx) {
            const int glb_row = tile_p_base + bmsk_idx;
            const int glb_col = tile_q_base + lane_idx;

            const bool lane_valid = (glb_row < N_active) && (glb_col < N_active) && (glb_row != glb_col);

            const float cv_p = __shfl_sync(FMASK, cv_p_reg, bmsk_idx);
            const bool p_feas = (cv_p == FEASIBLE_CV);

            const bool fs_dom = q_feas && !p_feas;
            const bool cv_dom = !q_feas && !p_feas && (cv_q < cv_p);
            const bool need_fv = q_feas && p_feas;

            bool lane_nw = lane_valid;
            bool lane_sb = false;

            #pragma unroll
            for (int m = 0; m < M; ++m) {
                const float pv = s_tiles_p[warp_idx][bmsk_idx][m];
                const float qv = s_tiles_q[warp_idx][lane_idx][m];
                const bool nw_step = (qv <= pv);
                const bool sb_step = (qv < pv);
                lane_nw &= (nw_step || !need_fv);
                lane_sb |= (sb_step && need_fv);
            }

            const bool fv_dom = need_fv && lane_nw && lane_sb;
            const bool lane_dom = lane_valid && (fs_dom || cv_dom || fv_dom);

            const uint32_t q_dom_p = __ballot_sync(FMASK, lane_dom);
            if (lane_idx == bmsk_idx) target_mask = q_dom_p;
        }

        const int glb_row = tile_p_base + lane_idx;
        if (glb_row < N_active) {
            if (d_dominatee_mask) d_dominatee_mask[size_t(glb_row) * N_tiles + tile_col] = target_mask;
            else if (target_mask) atomicExch(presence + glb_row, 1);
        }
        __syncwarp();
    }
}

// Each lane computes the incoming mask for one active target and one source tile.
__global__ void runtime_frontzero_kernel(
    const float* cv, const float* fitness, uint32_t* masks, int* presence,
    int active, int stride, int objectives, int tiles
) {
    const int target = blockIdx.x * blockDim.x + threadIdx.x;
    if (target >= active) return;
    for (int tile = blockIdx.y; tile < tiles; tile += gridDim.y) {
        const uint32_t word = runtime_dominators(cv, fitness, active, stride, objectives, target, tile * WS);
        if (masks) masks[static_cast<size_t>(target) * tiles + tile] = word;
        else if (word) atomicExch(presence + target, 1);
    }
}

// One warp per target, with early exit on the first incoming edge.
// This avoids squaring the tile count when only presence is requested.
// N_active may be much smaller than the physical objective stride.
__global__ void frontzero_presence_kernel(
    const float* cv, const float* fv, int* presence, int active, int stride, int objectives) {
    const int target = (blockIdx.x * blockDim.x + threadIdx.x) / WS;
    if (target >= active) return;
    const int lane = threadIdx.x % WS;
    const float target_cv = cv[target];
    bool found = false;
    for (int base = 0; base < active; base += WS) {
        const int source = base + lane;
        bool dominates = false;
        if (source < active && source != target) {
            const float source_cv = cv[source];
            if (target_cv != FEASIBLE_CV) {
                dominates = source_cv == FEASIBLE_CV || source_cv < target_cv;
            } else if (source_cv == FEASIBLE_CV) {
                bool weak = true, strict = false;
                for (int k = 0; k < objectives; ++k) {
                    const size_t row = size_t(k) * stride;
                    const float a = fv[row + source], b = fv[row + target];
                    weak &= a <= b;
                    strict |= a < b;
                }
                dominates = weak && strict;
            }
        }
        found = __any_sync(0xffffffffu, dominates);
        if (found) break;
    }
    if (lane == 0) presence[target] = found;
}

// Dispatches active-column constraint-dominance comparisons.
void compute_dominatee_bitmask_active(
    const float* d_cv,           // input: (N,) - constraint values
    const float* d_fv,           // input: (M, N_stride) - fitness values
    uint32_t* d_dominatee_mask,  // output: (N_active, N_tiles) - dominatee bitmask
    int N_active,                // input: scalar - number of active individuals
    int N_stride,                // input: scalar - row stride for d_fv
    int M,                       // input: scalar - number of objectives
    cudaStream_t exec_stream,
    int* presence
)
{
    if (N_active <= 0) return;

    constexpr int WPB = 6;
    const int BLK_SIZE = WPB * WS;
    const int N_tiles = (N_active + WS - 1) / WS;
    const ll TOT_TILES = ll(N_tiles) * N_tiles;
    const ll GRID_SIZE = (TOT_TILES + WPB - 1) / WPB;
    int APPLIED_GRID_SIZE = std::min<ll>(GRID_SIZE, SM_COUNT * BLK_SIZE);
    APPLIED_GRID_SIZE = std::max(1, APPLIED_GRID_SIZE);

    // Launches the objective-specialized kernel using the enclosing launch configuration.

    // M_VAL: input: scalar - compile-time objective count passed to the kernel template

    #define LAUNCH_CONSTRAINT_DOMINATEE_BITMASK_KERNEL(M_VAL) \
        constraint_dominatee_bitmask_kernel_active<M_VAL, WPB> \
            <<<APPLIED_GRID_SIZE, BLK_SIZE, 0, exec_stream>>>(d_cv, d_fv, d_dominatee_mask, N_active, N_stride, presence)

    switch (M) {
        case 1: LAUNCH_CONSTRAINT_DOMINATEE_BITMASK_KERNEL(1); break;
        case 2: LAUNCH_CONSTRAINT_DOMINATEE_BITMASK_KERNEL(2); break;
        case 3: LAUNCH_CONSTRAINT_DOMINATEE_BITMASK_KERNEL(3); break;
        case 4: LAUNCH_CONSTRAINT_DOMINATEE_BITMASK_KERNEL(4); break;
        case 5: LAUNCH_CONSTRAINT_DOMINATEE_BITMASK_KERNEL(5); break;
        case 6: LAUNCH_CONSTRAINT_DOMINATEE_BITMASK_KERNEL(6); break;
        case 7: LAUNCH_CONSTRAINT_DOMINATEE_BITMASK_KERNEL(7); break;
        case 8: LAUNCH_CONSTRAINT_DOMINATEE_BITMASK_KERNEL(8); break;
        default:
            constexpr int block_size = 128;
            runtime_frontzero_kernel<<<dim3((N_active - 1) / block_size + 1, std::min(65535, N_tiles)), block_size, 0, exec_stream>>>(
                d_cv, d_fv, d_dominatee_mask, presence, N_active, N_stride, M, N_tiles);
            break;
    }
    #undef LAUNCH_CONSTRAINT_DOMINATEE_BITMASK_KERNEL

    CUDA_CHECK(cudaGetLastError());
}

// Counts incoming domination bits for active individuals.
template<
    unsigned int WPB // input: scalar - warps per CUDA block
>
__global__ void count_dominatee_from_bitmask_kernel_active(
    const uint32_t* __restrict__ d_dominatee_mask,  // input: (N_active, N_tiles) - dominatee bitmask
    int* __restrict__ d_dominatee,                  // output: (N_active,) - incoming count with a mask, presence flag without one
    int N_active,                                   // input: scalar - number of active individuals
    int N_tiles                                     // input: scalar - bitmask words per row
)
{
    constexpr unsigned int BLK_SIZE = WPB * WS;

    const int row = blockIdx.x;
    if (row >= N_active) return;

    const size_t row_offset = static_cast<size_t>(row) * static_cast<size_t>(N_tiles);
    int local_sum = 0;

    const bool is_aligned = ((row_offset & 1) == 0);
    if (is_aligned && N_tiles >= 2) {
        const uint2* row_ptr_u2 = reinterpret_cast<const uint2*>(d_dominatee_mask + row_offset);
        const int u2_count = N_tiles / 2;

        for (int i = threadIdx.x; i < u2_count; i += BLK_SIZE) {
            const uint2 data = row_ptr_u2[i];
            local_sum += __popc(data.x) + __popc(data.y);
        }
        if ((N_tiles & 1) && threadIdx.x == 0) {
            local_sum += __popc(d_dominatee_mask[row_offset + N_tiles - 1]);
        }
    } else {
        for (int i = threadIdx.x; i < N_tiles; i += BLK_SIZE) {
            local_sum += __popc(d_dominatee_mask[row_offset + i]);
        }
    }

    #pragma unroll
    for (int offset = WS >> 1; offset > 0; offset >>= 1) {
        local_sum += __shfl_down_sync(0xFFFFFFFFu, local_sum, offset);
    }

    __shared__ int warp_sums[WPB];
    const int warp_idx = threadIdx.x / WS;
    const int lane_idx = threadIdx.x % WS;

    if (lane_idx == 0) {
        warp_sums[warp_idx] = local_sum;
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        int final_sum = 0;
        #pragma unroll
        for (int i = 0; i < WPB; ++i) {
            final_sum += warp_sums[i];
        }
        d_dominatee[row] = final_sum;
    }
}

// Launches active-row domination popcounts.
void count_dominatee_from_bitmask_active(
    const uint32_t* d_dominatee_mask,  // input: (N_active, N_tiles) - dominatee bitmask
    int* d_dominatee,                  // output: (N_active,) - incoming count with a mask, presence flag without one
    int N_active,                      // input: scalar - number of active individuals
    cudaStream_t exec_stream           // input: scalar - CUDA stream ordering all queued work
)
{
    if (N_active <= 0) return;

    const int N_tiles = (N_active + WS - 1) / WS;
    constexpr int WPB = 8;
    constexpr int BLK_SIZE = WPB * WS;

    count_dominatee_from_bitmask_kernel_active<WPB>
        <<<N_active, BLK_SIZE, 0, exec_stream>>>(d_dominatee_mask, d_dominatee, N_active, N_tiles);
    CUDA_CHECK(cudaGetLastError());
}

// Stateless transform used to count individuals with no incoming domination edges.
struct is_zero_to_one_op {
    // Converts an incoming domination count into a front-zero indicator.
    // return: scalar - one when the domination count is zero, otherwise zero
    __host__ __device__ int operator()(
        int x  // input: scalar - incoming domination count for one individual
    ) const {
        return (x == 0) ? 1 : 0;
    }
};

// Stateless predicate used to compact indices of undominated individuals.
struct is_zero_pred {
    // Tests whether an individual has zero incoming domination count.
    // return: scalar - true for an undominated individual
    __host__ __device__ bool operator()(
        int x  // input: scalar - incoming domination count for one individual
    ) const {
        return x == 0;
    }
};

} // namespace

// Compacts active undominated individuals and returns their count to the host.
void rvea::extract_ndsort_frontzero(
    const float* d_cv,              // input: (N,) - constraint values
    const float* d_fv,              // input: (M, N) - fitness values
    uint32_t* d_dominatee_bitmask,  // buffer: (N, ceil(N / WS)) - optional packed edges; null computes presence directly
    int* d_dominatee,               // buffer: (N,) - incoming count with a mask, presence flag without one
    int* d_frontzero_idx,           // output: (N,) - device capacity; first frontzero_cnt entries are active undominated population indices
    int& frontzero_cnt,             // output: scalar - number of front-zero individuals
    int N_active,                   // input: scalar - number of active individuals [0, N_active)
    int M,                          // input: scalar - number of objectives
    int N,                          // input: scalar - population capacity
    cudaMemPool_t exec_pool,        // input: scalar - memory pool (reserved)
    cudaStream_t exec_stream        // input: scalar - CUDA stream ordering all queued work
)
{
    (void)exec_pool;
    frontzero_cnt = 0;

    if (d_cv == nullptr || d_fv == nullptr ||
        d_dominatee == nullptr || d_frontzero_idx == nullptr) {
        printf("ERROR (RVEA frontzero): Null pointer input.\n");
        return;
    }
    if (N <= 0 || N_active < 0 || N_active > N || M < 1) {
        printf("ERROR (RVEA frontzero): Invalid input. N=%d, N_active=%d, M=%d\n", N, N_active, M);
        return;
    }
    if (N_active == 0) {
        return;
    }

    if (!d_dominatee_bitmask && N_active >= 65536) {
        frontzero_presence_kernel<<<(N_active + 7) / 8, 256, 0, exec_stream>>>(
            d_cv, d_fv, d_dominatee, N_active, N, M);
        CUDA_CHECK(cudaGetLastError());
    } else {
        if (!d_dominatee_bitmask) CUDA_CHECK(cudaMemsetAsync(d_dominatee, 0, size_t(N_active) * sizeof(int), exec_stream));
        compute_dominatee_bitmask_active(d_cv, d_fv, d_dominatee_bitmask, N_active, N, M, exec_stream, d_dominatee);
        if (d_dominatee_bitmask) count_dominatee_from_bitmask_active(d_dominatee_bitmask, d_dominatee, N_active, exec_stream);
    }

    frontzero_cnt = thrust::transform_reduce(
        thrust::cuda::par.on(exec_stream),
        d_dominatee,
        d_dominatee + N_active,
        is_zero_to_one_op{},
        0,
        thrust::plus<int>());

    thrust::copy_if(
        thrust::cuda::par.on(exec_stream),
        thrust::make_counting_iterator<int>(0),
        thrust::make_counting_iterator<int>(N_active),
        d_dominatee,
        d_frontzero_idx,
        is_zero_pred{});
    CUDA_CHECK(cudaGetLastError());
}
