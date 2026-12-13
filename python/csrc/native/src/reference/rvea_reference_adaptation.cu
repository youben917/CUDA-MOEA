#include <math_constants.h>
#include <algorithm>
#include <cstddef>

#include "cuda_moea/core/cuda/cuda_globals.cuh"
#include "cuda_moea/core/cuda/cuda_warpreduce.cuh"
#include "cuda_moea/core/cuda/cuda_atomops.cuh"

#include "cuda_moea/selection/rvea/kernels/angle_penalized_distance.cuh"
#include "cuda_moea/reference/rvea_reference_adaptation.cuh"

namespace {

constexpr float RANGE_EPS = 1e-12f;
constexpr float NORM_EPS  = 1e-12f;

__global__ void save_grid_scale(const float* minima, const float* maxima, float4* grid) {
    float s[3];
    for (int i = 0; i < 3; ++i) {
        float r = maxima[i] - minima[i];
        s[i] = isfinite(r) && r >= RANGE_EPS ? r : RANGE_EPS;
    }
    float lo = fminf(s[0], fminf(s[1], s[2]));
    float hi = fmaxf(s[0], fmaxf(s[1], s[2]));
    // All columns fall back to their original directions when even the
    // largest axis is below the normalization floor. In the transition
    // region some columns fall back and others do not form a single grid.
    if (hi <= 0.5f * sqrtf(NORM_EPS)) *grid = make_float4(1.f, 1.f, 1.f, 1.f);
    else if (lo > 2.f * sqrtf(NORM_EPS) && hi < 1.e15f)
        *grid = make_float4(lo / s[0], lo / s[1], lo / s[2], hi / lo);
    else *grid = make_float4(0.f, 0.f, 0.f, 0.f);
}

// ============================================================================================= //
// KERNEL: initialize zmin/zmax
// ============================================================================================= //
// Initializes minimum and maximum accumulators to positive and negative infinity.
__global__ void init_zmin_zmax_kernel(
    float* d_zmin,  // output: (M,) - device objective minima initialized to +INF
    float* d_zmax,  // output: (M,) - device objective maxima initialized to -INF
    int M           // input: scalar - number of objectives
)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < M) {
        d_zmin[idx] = CUDART_INF_F;
        d_zmax[idx] = -CUDART_INF_F;
    }
}

// ============================================================================================= //
// KERNEL: row-wise zmin/zmax reduction with adaptive vector width
// ============================================================================================= //
// Atomically reduces extrema over active columns using the reserved row stride.
template<
    const int WPB,   // input: scalar - warps per CUDA block
    const int VecLen // input: scalar - fitness values loaded per vector operation (1, 2, or 4)
>
__global__ void zmin_zmax_reduction_kernel(
    const float* __restrict__ d_fv,  // input: (M, N_stride) - device objective-major fitness; only the first N_active columns are live
    float* __restrict__ d_zmin,      // update: (M,) - device objective minimum accumulators; initialize to +INF before reduction
    float* __restrict__ d_zmax,      // update: (M,) - device objective maximum accumulators; initialize to -INF before reduction
    int N_active,                    // input: scalar - number of live columns at the start of each objective row
    int N_stride,                    // input: scalar - reserved columns per objective row in the fitness allocation
    int M,  // input: scalar - objective count
    const int* d_active  // optional device live prefix length, overrides N_active
)
{
    if (d_active) N_active = *d_active;
    const std::size_t tarobj_m = blockIdx.y + blockIdx.z * gridDim.y;
    if (tarobj_m >= static_cast<std::size_t>(M)) return;
    const float* row = d_fv + tarobj_m * N_stride;
    const int tidx      = threadIdx.x;
    const int vec_idx   = blockIdx.x * blockDim.x + tidx;
    const int col_start = vec_idx * VecLen;
    const int warp_idx  = tidx / WS;
    const int lane_idx  = tidx & (WS - 1);

    __shared__ float smem_min[WPB];
    __shared__ float smem_max[WPB];
    if (tidx < WPB) {
        smem_min[tidx] = CUDART_INF_F;
        smem_max[tidx] = -CUDART_INF_F;
    }
    __syncthreads();

    float local_min = CUDART_INF_F;
    float local_max = -CUDART_INF_F;

    if (col_start < N_active) {
        if constexpr (VecLen == 4) {
            if (col_start + 3 < N_active) {
                const float4 vec = get_vec<float4, float>(row + col_start);
                local_min = fminf(fminf(vec.x, vec.y), fminf(vec.z, vec.w));
                local_max = fmaxf(fmaxf(vec.x, vec.y), fmaxf(vec.z, vec.w));
            } else {
                #pragma unroll
                for (int u = 0; u < 4; ++u) {
                    const int col = col_start + u;
                    if (col < N_active) {
                        const float v = row[col];
                        local_min = fminf(local_min, v);
                        local_max = fmaxf(local_max, v);
                    }
                }
            }
        } else if constexpr (VecLen == 2) {
            if (col_start + 1 < N_active) {
                const float2 vec = get_vec<float2, float>(row + col_start);
                local_min = fminf(vec.x, vec.y);
                local_max = fmaxf(vec.x, vec.y);
            } else {
                #pragma unroll
                for (int u = 0; u < 2; ++u) {
                    const int col = col_start + u;
                    if (col < N_active) {
                        const float v = row[col];
                        local_min = fminf(local_min, v);
                        local_max = fmaxf(local_max, v);
                    }
                }
            }
        } else {
            const float v = row[col_start];
            local_min = v;
            local_max = v;
        }
    }

    warp_reduce_min_f32<WS>(local_min);
    warp_reduce_max_f32<WS>(local_max);
    if (lane_idx == 0) {
        smem_min[warp_idx] = local_min;
        smem_max[warp_idx] = local_max;
    }
    __syncthreads();

    if (warp_idx == 0) {
        float block_min = (lane_idx < WPB) ? smem_min[lane_idx] : CUDART_INF_F;
        float block_max = (lane_idx < WPB) ? smem_max[lane_idx] : -CUDART_INF_F;
        warp_reduce_min_f32<WS>(block_min);
        warp_reduce_max_f32<WS>(block_max);
        if (lane_idx == 0) {
            atomicMinFloat(&d_zmin[tarobj_m], block_min);
            atomicMaxFloat(&d_zmax[tarobj_m], block_max);
        }
    }
}

// ============================================================================================= //
// KERNEL: adapt refvecs by objective range and normalize per column
// ============================================================================================= //
// Scales initial reference components by objective ranges and normalizes each direction.
template<
    int M // input: scalar - compile-time objective count
>
__global__ void adapt_refvec_scale_normalize_kernel(
    const float* __restrict__ d_nrps_init,  // input: (M, N_ref) - device immutable initial unit directions in objective-major storage
    const float* __restrict__ d_zmin,       // input: (M,) - device minimum fitness per objective
    const float* __restrict__ d_zmax,       // input: (M,) - device maximum fitness per objective
    float* __restrict__ d_nrps,             // output: (M, N_ref) - device adapted unit directions in objective-major storage
    int N_ref                               // input: scalar - number of reference directions
)
{
    __shared__ float s_range[M];

    if (threadIdx.x < M) {
        const int m = threadIdx.x;
        float range = d_zmax[m] - d_zmin[m];
        if (!isfinite(range) || range < RANGE_EPS) {
            range = RANGE_EPS;
        }
        s_range[m] = range;
    }
    __syncthreads();

    for (int j = blockIdx.x * blockDim.x + threadIdx.x;
         j < N_ref;
         j += gridDim.x * blockDim.x) {

        float base_reg[M];
        float scaled_reg[M];
        float base_norm_sq = 0.f;
        float scaled_norm_sq = 0.f;

        #pragma unroll
        for (int m = 0; m < M; ++m) {
            float base_val = d_nrps_init[m * N_ref + j];
            if (!isfinite(base_val)) base_val = 0.f;
            base_reg[m] = base_val;
            base_norm_sq = fmaf(base_val, base_val, base_norm_sq);

            float scaled_val = base_val * s_range[m];
            if (!isfinite(scaled_val)) scaled_val = 0.f;
            scaled_reg[m] = scaled_val;
            scaled_norm_sq = fmaf(scaled_val, scaled_val, scaled_norm_sq);
        }

        const bool use_scaled = isfinite(scaled_norm_sq) && (scaled_norm_sq > NORM_EPS);
        const bool use_base   = isfinite(base_norm_sq)   && (base_norm_sq > NORM_EPS);

        const float inv_scaled = use_scaled ? rsqrtf(scaled_norm_sq) : 0.f;
        const float inv_base   = use_base   ? rsqrtf(base_norm_sq)   : 0.f;

        #pragma unroll
        for (int m = 0; m < M; ++m) {
            float out_val = 0.f;
            if (use_scaled) {
                out_val = scaled_reg[m] * inv_scaled;
            } else if (use_base) {
                out_val = base_reg[m] * inv_base;
            } else {
                out_val = (m == 0) ? 1.f : 0.f;
            }
            d_nrps[m * N_ref + j] = out_val;
        }
    }
}

// Scales one finite reference component with the same range floor as the fixed-dimension kernel.
__device__ float scale_reference_component(float base, float range)
{
    if (!isfinite(range) || range < RANGE_EPS) range = RANGE_EPS;
    const float scaled = base * range;
    return isfinite(scaled) ? scaled : 0.f;
}

// Accumulates the two column norms before streaming components again to normalize the output.
__global__ void adapt_refvec_runtime_kernel(
    const float* __restrict__ d_nrps_init,  // input: (M, N_ref) - initial unit directions
    const float* __restrict__ d_zmin,       // input: (M,) - objective minima
    const float* __restrict__ d_zmax,       // input: (M,) - objective maxima
    float* __restrict__ d_nrps,             // output: (M, N_ref) - adapted unit directions
    int N_ref,                             // input: scalar - reference count
    int M                                  // input: scalar - objective count
) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= N_ref) return;

    double base_norm_sq = 0.;
    double scaled_norm_sq = 0.;
    for (int m = 0; m < M; ++m) {
        const auto i = static_cast<std::size_t>(m) * N_ref + j;
        const float value = d_nrps_init[i];
        const double base = isfinite(value) ? value : 0.f;
        const double scaled = scale_reference_component(static_cast<float>(base), d_zmax[m] - d_zmin[m]);
        base_norm_sq = fma(base, base, base_norm_sq);
        scaled_norm_sq = fma(scaled, scaled, scaled_norm_sq);
    }

    const bool use_scaled = isfinite(scaled_norm_sq) && scaled_norm_sq > NORM_EPS;
    const double norm_sq = use_scaled ? scaled_norm_sq : base_norm_sq;
    const bool valid = isfinite(norm_sq) && norm_sq > NORM_EPS;
    const double inverse = valid ? 1. / sqrt(norm_sq) : 0.;
    for (int m = 0; m < M; ++m) {
        const auto i = static_cast<std::size_t>(m) * N_ref + j;
        float out = (m == 0) ? 1.f : 0.f;
        if (valid) {
            const float value = d_nrps_init[i];
            const float base = isfinite(value) ? value : 0.f;
            const float component = use_scaled
                ? scale_reference_component(base, d_zmax[m] - d_zmin[m]) : base;
            out = static_cast<float>(component * inverse);
        }
        d_nrps[i] = out;
    }
}

// Launches range scaling and reference normalization for a compile-time objective count.
template<
    int M // input: scalar - compile-time objective count
>
void launch_adapt_refvec_scale_normalize_kernel_with_M(
    const float* d_nrps_init,  // input: (M, N_ref) - device immutable initial unit directions in objective-major storage
    const float* d_zmin,       // input: (M,) - device minimum fitness per objective
    const float* d_zmax,       // input: (M,) - device maximum fitness per objective
    float* d_nrps,             // output: (M, N_ref) - device adapted unit directions in objective-major storage
    int N_ref,                 // input: scalar - number of reference directions
    cudaStream_t exec_stream   // input: scalar - CUDA stream ordering all queued work
)
{
    constexpr int BLK_SIZE = 256;
    const int grid = (N_ref + BLK_SIZE - 1) / BLK_SIZE;

    adapt_refvec_scale_normalize_kernel<M><<<grid, BLK_SIZE, 0, exec_stream>>>(
        d_nrps_init, d_zmin, d_zmax, d_nrps, N_ref);
    CUDA_CHECK(cudaGetLastError());
}

// Dispatches reference adaptation for the runtime objective count.
void launch_adapt_refvec_scale_normalize_kernel(
    const float* d_nrps_init,  // input: (M, N_ref) - device immutable initial unit directions in objective-major storage
    const float* d_zmin,       // input: (M,) - device minimum fitness per objective
    const float* d_zmax,       // input: (M,) - device maximum fitness per objective
    float* d_nrps,             // output: (M, N_ref) - device adapted unit directions in objective-major storage
    int N_ref,                 // input: scalar - number of reference directions
    int M,                     // input: scalar - number of objectives
    cudaStream_t exec_stream   // input: scalar - CUDA stream ordering all queued work
)
{
    switch (M) {
        case 1: launch_adapt_refvec_scale_normalize_kernel_with_M<1>(d_nrps_init, d_zmin, d_zmax, d_nrps, N_ref, exec_stream); break;
        case 2: launch_adapt_refvec_scale_normalize_kernel_with_M<2>(d_nrps_init, d_zmin, d_zmax, d_nrps, N_ref, exec_stream); break;
        case 3: launch_adapt_refvec_scale_normalize_kernel_with_M<3>(d_nrps_init, d_zmin, d_zmax, d_nrps, N_ref, exec_stream); break;
        case 4: launch_adapt_refvec_scale_normalize_kernel_with_M<4>(d_nrps_init, d_zmin, d_zmax, d_nrps, N_ref, exec_stream); break;
        case 5: launch_adapt_refvec_scale_normalize_kernel_with_M<5>(d_nrps_init, d_zmin, d_zmax, d_nrps, N_ref, exec_stream); break;
        case 6: launch_adapt_refvec_scale_normalize_kernel_with_M<6>(d_nrps_init, d_zmin, d_zmax, d_nrps, N_ref, exec_stream); break;
        case 7: launch_adapt_refvec_scale_normalize_kernel_with_M<7>(d_nrps_init, d_zmin, d_zmax, d_nrps, N_ref, exec_stream); break;
        case 8: launch_adapt_refvec_scale_normalize_kernel_with_M<8>(d_nrps_init, d_zmin, d_zmax, d_nrps, N_ref, exec_stream); break;
        default:
            constexpr int block_size = 256;
            adapt_refvec_runtime_kernel<<<(N_ref - 1) / block_size + 1, block_size, 0, exec_stream>>>(
                d_nrps_init, d_zmin, d_zmax, d_nrps, N_ref, M);
            CUDA_CHECK(cudaGetLastError());
            break;
    }
}

} // namespace

// Computes objective extrema over active columns of the strided population matrix.
void rvea::compute_zmin_zmax(
    const float* d_fv_next,   // input: (M, N_stride) - device selected fitness; only the first N_active columns are live
    float* d_zmin,            // output: (M,) - device objective minima over active columns
    float* d_zmax,            // output: (M,) - device objective maxima over active columns
    int M,                    // input: scalar - number of objectives
    int N_active,             // input: scalar - active column count
    int N_stride,             // input: scalar - row stride in d_fv
    cudaStream_t exec_stream,  // input: scalar - CUDA stream ordering all queued work
    const int* d_active  // optional device live prefix length, overrides N_active
)
{
    if (M <= 0 || N_active <= 0) return;

    constexpr int INIT_BLK = 256;
    const int init_grid = (M - 1) / INIT_BLK + 1;
    init_zmin_zmax_kernel<<<init_grid, INIT_BLK, 0, exec_stream>>>(d_zmin, d_zmax, M);
    CUDA_CHECK(cudaGetLastError());

    constexpr int WPB = 8;
    constexpr int BLK_SIZE = WPB * WS;

    // Vectorization requires BOTH N_active (element count) and N_stride (row stride)
    // to be aligned, since row starts are at tarobj_m * N_stride.
    int n_vec = N_active;
    int vec_len = 1;
    if (((N_active & 3) == 0) && ((N_stride & 3) == 0)) {
        n_vec = N_active >> 2;
        vec_len = 4;
    } else if (((N_active & 1) == 0) && ((N_stride & 1) == 0)) {
        n_vec = N_active >> 1;
        vec_len = 2;
    }

    const int grid_x = (n_vec - 1) / BLK_SIZE + 1;
    const int grid_y = std::min(M, 65535);
    const dim3 grid_dim(grid_x, grid_y, (M - 1) / grid_y + 1);

    if (vec_len == 4) {
        zmin_zmax_reduction_kernel<WPB, 4><<<grid_dim, BLK_SIZE, 0, exec_stream>>>(d_fv_next, d_zmin, d_zmax, N_active, N_stride, M, d_active);
    } else if (vec_len == 2) {
        zmin_zmax_reduction_kernel<WPB, 2><<<grid_dim, BLK_SIZE, 0, exec_stream>>>(d_fv_next, d_zmin, d_zmax, N_active, N_stride, M, d_active);
    } else {
        zmin_zmax_reduction_kernel<WPB, 1><<<grid_dim, BLK_SIZE, 0, exec_stream>>>(d_fv_next, d_zmin, d_zmax, N_active, N_stride, M, d_active);
    }
    CUDA_CHECK(cudaGetLastError());
}

// At scheduled progress thresholds, adapts initial reference directions to current objective ranges.
void rvea::adapt_refvecs(
    const float* d_nrps_init,  // input: (M, N_ref) - device immutable initial unit directions in objective-major storage
    const float* d_fv_next,    // input: (M, N_stride) - device selected fitness; only the first N_active columns are live
    float* d_nrps,             // update: (M, N_ref) - device unit directions; retained when adaptation is not due, replaced when it runs
    float* d_zmin,             // buffer: (M,) - caller-owned device objective minima workspace, populated when adaptation runs
    float* d_zmax,             // buffer: (M,) - caller-owned device objective maxima workspace, populated when adaptation runs
    int n_iter,                // input: scalar - zero-based generation index
    int N_iter,                // input: scalar - configured number of generations
    float fr,                  // input: scalar - adaptation interval as a fraction of total progress; nonpositive disables adaptation
    float& next_fr_trigger,    // update: scalar - next progress threshold; advanced by fr when the threshold is reached
    // float*       d_gamma_blkx_max,  // buffer: (N_btr_gamma, N_ref)
    // float*       d_gamma,           // output: (N_ref,)
    int M,                     // input: scalar - number of objectives
    int N_ref,                 // input: scalar - number of reference directions
    int N_active,              // input: scalar - active column count
    int N_stride,              // input: scalar - row stride in d_fv
    cudaStream_t exec_stream,  // input: scalar - CUDA stream ordering all queued work
    const int* d_active  // optional device live prefix length, overrides N_active
)
{
    const float progress = static_cast<float>(n_iter + 1) / static_cast<float>(std::max(1, N_iter));
    if (fr <= 0.0f || progress < next_fr_trigger) return;
    next_fr_trigger += fr;

    if (N_ref <= 0 || N_active <= 0) return;
    if (M < 1) {
        printf("ERROR (RVEA Adapt): Invalid objective count M = %d\n", M);
        return;
    }

    // Stage 1: per-objective extrema from selected next population.
    compute_zmin_zmax(d_fv_next, d_zmin, d_zmax, M, N_active, N_stride, exec_stream, d_active);

    // Stage 2: scale V0 by objective ranges and re-normalize columns -> Vt.
    launch_adapt_refvec_scale_normalize_kernel(
        d_nrps_init, d_zmin, d_zmax, d_nrps, N_ref, M, exec_stream);

    // // Stage 3: gamma must be refreshed immediately after any reference-vector update.
    // compute_gamma(d_nrps, d_gamma_blkx_max, d_gamma, M, N_ref, exec_stream);
}


void rvea::prepare_adapted_grid(const float* minima, const float* maxima, float4* grid, cudaStream_t stream) {
    save_grid_scale<<<1, 1, 0, stream>>>(minima, maxima, grid);
    CUDA_CHECK(cudaGetLastError());
}
