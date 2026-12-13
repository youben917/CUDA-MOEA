#include "math_constants.h"

#include "cuda_moea/core/cuda/cuda_utils.cuh"
#include "cuda_moea/core/cuda/cuda_warpreduce.cuh"
#include "cuda_moea/problem/dtlz/dtlz_kernels.cuh"
#include "cuda_moea/core/cuda/cuda_transpose.cuh"

#include <stdexcept>

namespace {

// Returns the benchmark radius for dimension-dependent constrained DTLZ problems.
// Throws when the selected problem has no radius for M.
float dtlz_constraint_radius(
    MOPType problem,  // input: scalar - C1-DTLZ3, C2-DTLZ2, or C2-CONVEX-DTLZ2
    int M             // input: scalar - objective count
) {
    switch (problem) {
        case C1_DTLZ3:
            switch (M) {
                case 2: return 6.0f;
                case 3: return 5.0f;
                case 5: return 12.5f;
                case 8: case 10: case 15: return 15.0f;
            }
            break;
        case C2_DTLZ2:
            switch (M) {
                case 2: return 0.15f;
                case 3: return 0.40f;
                case 5: case 8: case 10: case 15: return 1.0f;
            }
            break;
        case C2_CONVEX_DTLZ2:
            switch (M) {
                case 3: return 0.20f;
                case 5: return 0.225f;
                case 8: case 10: return 0.26f;
                case 15: return 0.27f;
            }
            break;
        default:
            throw std::invalid_argument("selected DTLZ problem has no dimension-dependent radius");
    }
    throw std::invalid_argument("unsupported objective count for the selected constrained DTLZ problem");
}

} // namespace

// Checks the benchmark dimensions before evaluation.
void validate_mop_dimensions(
    MOPType problem,  // input: scalar - selected benchmark problem
    int D,            // input: scalar - decision-variable count
    int M             // input: scalar - objective count
) {
    if (problem == CSDP) {
        if (D != 7 || M != 3) {
            throw std::invalid_argument("CSDP requires D=7 and M=3");
        }
        return;
    }
    if (M <= 0 || D < M) {
        throw std::invalid_argument("DTLZ requires D >= M and M > 0");
    }
    if (problem == C1_DTLZ3 || problem == C2_DTLZ2 || problem == C2_CONVEX_DTLZ2) {
        dtlz_constraint_radius(problem, M);
    }
}

// ========================================================================================================================= //
// ================ Helper Functions for Numerical Stability ================
/**
 * Clamp value to range [min_val, max_val]
 */
// Clamps a device value with fminf/fmaxf semantics.
// return: scalar - value limited to the supplied interval
__device__ __forceinline__ float clamp_value(
    float val,      // input: scalar - device value to clamp
    float min_val,  // input: scalar - lower interval endpoint
    float max_val   // input: scalar - upper interval endpoint; at least min_val
) {
    return fmaxf(min_val, fminf(max_val, val));
}
/**
 * Safe cosine function that ensures non-negative results
 * Critical for numerical stability in DTLZ2-6
 */
// Evaluates cosine in radians and clips negative results to zero.
// return: scalar - max(0, cos(x))
__device__ __forceinline__ float safe_cos(
    float x  // input: scalar - angle in radians
) {
    return fmaxf(0.0f, cosf(x));
}
// ========================================================================================================================= //
// CSDP: three objectives with ten inequality constraints, D = 7
// Computes CSDP objectives in individual-major device storage.
// input: scalar - WPB is warps per block for DTLZ reductions; launch WPB * WS threads.
// CSDP keeps this template parameter for interface compatibility and does not use it.
template<const int WPB>
__global__ void csdp_func_kernel(
    const float* d_pop,  // input: (N, 7) - contiguous device CSDP decisions; physical stride is seven
    float* d_fit_trans,  // output: (N, 3) - contiguous device CSDP objectives; M must be three in the wrapper
    int N                // input: scalar - individual count and physical objective-row stride; positive for kernel launches
) {

    const size_t tidx = blockIdx.x * blockDim.x + threadIdx.x;
    if (tidx >= N) return;

    float x1 = d_pop[tidx * 7 + 0];
    float x2 = d_pop[tidx * 7 + 1];
    float x3 = d_pop[tidx * 7 + 2];
    float x4 = d_pop[tidx * 7 + 3];
    float x5 = d_pop[tidx * 7 + 4];
    float x6 = d_pop[tidx * 7 + 5];
    float x7 = d_pop[tidx * 7 + 6];

    float F     = 4.72 - 0.5   * x4 - 0.19    * x2 * x3;
    float V_MBP = 10.58 - 0.674 * x1 * x2 - 0.67275 * x2;
    float V_FD  = 16.45 - 0.489 * x3 * x7 - 0.843   * x5 * x6;

    d_fit_trans[tidx * 3 + 0] = 1.98 + 4.9 * x1 + 6.67 * x2 + 6.98 * x3 + 4.01 * x4 + 1.78 * x5 + 0.00001 * x6 + 2.73 * x7;
    d_fit_trans[tidx * 3 + 1] = F;
    d_fit_trans[tidx * 3 + 2] = 0.5f * (V_MBP + V_FD);
}

// Retain the original 256-lane reduction tree. The leading row of the
// objective-major output is scratch until the next kernel produces f[0].
template<MOPType Problem, int WPB>
__global__ void dtlz_distance_kernel(
    const float* __restrict__ d_pop,       // input: (N, D) - contiguous decisions by individual
    float* __restrict__ totals,            // output: (N,) - per-individual distance sums
    int D,                                // input: scalar - decision-variable count, at least M
    int M                                 // input: scalar - runtime objective count
) {
    constexpr int block_size = WPB * WS;
    __shared__ float warp_sums[WPB];

    const size_t individual = blockIdx.x;
    const int tid = threadIdx.x;
    const float* decisions = d_pop + individual * D;

    float distance_sum = 0.0f;
    for (size_t i = static_cast<size_t>(M - 1) + tid; i < static_cast<size_t>(D); i += block_size) {
        const float x = decisions[i];
        if constexpr (Problem == DTLZ6) {
            distance_sum += powf(x, 0.1f);
        } else if constexpr (Problem == DTLZ7) {
            distance_sum += x;
        } else {
            const float delta = x - 0.5f;
            if constexpr (Problem == DTLZ1 || Problem == DTLZ3) {
                distance_sum += delta * delta - cosf(20.0f * M_PI * delta);
            } else {
                distance_sum += delta * delta;
            }
        }
    }
    distance_sum = warp_reduce_sum<float, WS>(distance_sum);
    if (tid % WS == 0) warp_sums[tid / WS] = distance_sum;
    __syncthreads();

    if constexpr (Problem == DTLZ5) {
        // Small DTLZ5 originally used a second warp reduction. Changing
        // the addition order here affects mating decisions generations later.
        if (M <= MAX_M) {
            if (tid < WS) {
                const float part = tid < WPB ? warp_sums[tid] : 0.0f;
                const float total = warp_reduce_sum<float, WS>(part);
                if (tid == 0) totals[individual] = total;
            }
            return;
        }
    }
    if (tid == 0) {
        float total = 0.0f;
        for (int warp = 0; warp < WPB; ++warp) total += warp_sums[warp];
        totals[individual] = total;
    }
}

// A lane now owns an individual, so the other lanes need not wait for a
// single thread to finish all the trigonometry. Reuse the left-to-right
// product prefixes without reassociating any floating-point operations.
template<MOPType Problem>
__global__ void dtlz_objectives_kernel(
    const float* __restrict__ d_pop,        // input: (N, D) - contiguous decisions
    float* __restrict__ d_fit_trans,        // output: (N, M) - optional individual-major objectives
    float* __restrict__ d_fit,              // update: (M, N) - totals in row zero, then objectives
    int N, int D, int M
) {
    const size_t individual = blockIdx.x * blockDim.x + threadIdx.x;
    if (individual >= N) return;
    const float* decisions = d_pop + individual * D;
    const int n_dist = D - M + 1;
    const float total = d_fit[individual];
    auto write = [=] __device__ (int objective, float value) {
        if (d_fit_trans) d_fit_trans[individual * M + objective] = value;
        d_fit[static_cast<size_t>(objective) * N + individual] = value;
    };

    if constexpr (Problem == DTLZ7) {
        const float g = 1.0f + (9.0f / static_cast<float>(n_dist)) * total;
        const float scale = 1.0f + g;
        float h_sum = 0.0f;
        for (int i = 0; i < M - 1; ++i) {
            const float f = decisions[i];
            write(i, f);
            h_sum += (f / scale) * (1.0f + sinf(3.0f * M_PI * f));
        }
        write(M - 1, scale * (static_cast<float>(M) - h_sum));
    } else {
        float g = total;
        if constexpr (Problem == DTLZ1 || Problem == DTLZ3) {
            g = 100.0f * (static_cast<float>(n_dist) + total);
        }
        float prefix = 1.0f + g;
        if constexpr (Problem == DTLZ1) prefix *= 0.5f;

        // Objective M-1-i needs the first i factors and the diversity term at i.
        for (int i = 0; i < M - 1; ++i) {
            const float x = decisions[i];
            const int objective = M - 1 - i;
            if constexpr (Problem == DTLZ1) {
                write(objective, prefix * fmaxf(0.0f, 1.0f - x));
                prefix *= clamp_value(x, 0.0f, 1.0f);
            } else {
                float theta = x;
                if constexpr (Problem == DTLZ4) {
                    theta = powf(x, 100.0f);
                } else if constexpr (Problem == DTLZ5 || Problem == DTLZ6) {
                    if (i != 0) {
                        theta = (1.0f + 2.0f * g * x) / (2.0f * (1.0f + g));
                        if constexpr (Problem == DTLZ5) {
                            theta = clamp_value(theta, 0.0f, 1.0f);
                        }
                    }
                }
                const float angle = theta * M_PI * 0.5f;
                if constexpr (Problem == DTLZ5) {
                    write(objective, prefix * __sinf(angle));
                    prefix *= fmaxf(0.0f, __cosf(angle));
                } else {
                    float f = prefix * sinf(angle);
                    if constexpr (Problem == CONVEX_DTLZ2) {
                        f *= f;
                        if (i != 0) f *= f;
                    }
                    write(objective, f);
                    prefix *= safe_cos(angle);
                }
            }
        }

        if constexpr (Problem == CONVEX_DTLZ2) {
            prefix *= prefix;
            if (M > 1) prefix *= prefix;
        }
        write(0, prefix);
    }
}

template<MOPType Problem>
static void launch_dtlz(float* population, float* transposed, float* objectives,
                        int n, int dimensions, int m, cudaStream_t stream) {
    constexpr int warps = 8;
    constexpr int threads = 128;
    dtlz_distance_kernel<Problem, warps><<<n, warps * WS, 0, stream>>>(
        population, objectives, dimensions, m);
    CUDA_CHECK(cudaGetLastError());
    dtlz_objectives_kernel<Problem><<<(n + threads - 1) / threads, threads, 0, stream>>>(
        population, transposed, objectives, n, dimensions, m);
}

// ========================================================================================================================= //
/**
 * Unified compute function for all DTLZ test functions (1D Thread Structure)
 */
// DTLZ writes objective-major data directly. Only CSDP requires a transpose workspace.
void compute_fv(
    float* d_pop,             // input: (N, D) - contiguous device decisions by individual; never rebound or modified
    float* d_fit_trans,       // output: (N, M) - optional individual-major output, required for CSDP
    float* d_fit,             // output: (M, N) - contiguous objective-major device values; physical row stride N
    int N,                    // input: scalar - individual count and physical objective-row stride; positive for kernel launches
    int D,                    // input: scalar - decision-variable count; D >= M for DTLZ, D = 7 for CSDP
    int M,                    // input: scalar - objective count; CSDP requires 3
    cudaStream_t fit_stream,  // input: scalar - CUDA stream ordering objective, transpose, and optional CV kernels
    MOPType dtlz_type         // input: scalar - unconstrained DTLZ, convex DTLZ2, or CSDP objective selector
)
{
    validate_mop_dimensions(dtlz_type, D, M);

    // Launch appropriate kernel based on DTLZ type
    switch(dtlz_type) {
        case DTLZ1:
            launch_dtlz<DTLZ1>(d_pop, d_fit_trans, d_fit, N, D, M, fit_stream);
            break;

        case DTLZ2:
            launch_dtlz<DTLZ2>(d_pop, d_fit_trans, d_fit, N, D, M, fit_stream);
            break;

        case DTLZ3:
            launch_dtlz<DTLZ3>(d_pop, d_fit_trans, d_fit, N, D, M, fit_stream);
            break;

        case DTLZ4:
            launch_dtlz<DTLZ4>(d_pop, d_fit_trans, d_fit, N, D, M, fit_stream);
            break;

        case DTLZ5:
            launch_dtlz<DTLZ5>(d_pop, d_fit_trans, d_fit, N, D, M, fit_stream);
            break;

        case DTLZ6:
            launch_dtlz<DTLZ6>(d_pop, d_fit_trans, d_fit, N, D, M, fit_stream);
            break;

        case DTLZ7:
            launch_dtlz<DTLZ7>(d_pop, d_fit_trans, d_fit, N, D, M, fit_stream);
            break;

        case CONVEX_DTLZ2:
            launch_dtlz<CONVEX_DTLZ2>(d_pop, d_fit_trans, d_fit, N, D, M, fit_stream);
            break;

        case CSDP:
            csdp_func_kernel<8><<<(N + 255) / 256, 256, 0, fit_stream>>>(d_pop, d_fit_trans, N);
            CUDA_CHECK(cudaGetLastError());
            transpose_matrix(d_fit_trans, d_fit, N, M, fit_stream);
            break;
        default:
            printf("Error: Invalid DTLZ type %d. Valid types are 1-7.\n", dtlz_type);
            return;
    }

    CUDA_CHECK(cudaGetLastError());
}
// ========================================================================================================================= //
/**
 * C1-DTLZ1 Constraint Violation Kernel
 */
// Writes max(f_last / 0.6 + sum(other objectives) / 0.5 - 1, 0) per individual.
__global__ void c1_dtlz1_cv_kernel(
    const float* __restrict__ d_fit,  // input: (M, N) - contiguous objective-major device values; physical row stride N
    float* __restrict__ d_cv,         // output: (N,) - device nonnegative constraint violation; zero denotes feasibility
    const int N,                      // input: scalar - individual count and physical objective-row stride; positive for kernel launches
    const int M                       // input: scalar - objective count; CSDP requires 3
)
{
    const int tidx = blockIdx.x * blockDim.x + threadIdx.x;
    if (tidx >= N) return;

    // Start with f_M / 0.6 (last objective with different normalization)
    float constraint = d_fit[(M - 1) * N + tidx] / 0.6f;

    // Add sum of f_i / 0.5 for i = 1, ..., M-1
    #pragma unroll
    for (int m = 0; m < M - 1; m++) {
        float f_m = d_fit[m * N + tidx];
        constraint += f_m / 0.5f;
    }

    // Subtract 1 to complete constraint formula
    float cv = constraint - 1.0f;

    // Constraint violation = max(constraint, 0)
    d_cv[tidx] = fmaxf(cv, 0.0f);
}
// ========================================================================================================================= //
/**
 * C1-DTLZ3 Constraint Violation Kernel
 */
// Writes the positive product of squared-radius residuals for the annulus between radii 4 and R.
__global__ void c1_dtlz3_cv_kernel(
    const float* __restrict__ d_fit,  // input: (M, N) - contiguous objective-major device values; physical row stride N
    float* __restrict__ d_cv,         // output: (N,) - device nonnegative constraint violation; zero denotes feasibility
    const float R,                    // input: scalar - positive constraint radius in objective coordinates
    const int   N,                    // input: scalar - individual count and physical objective-row stride; positive for kernel launches
    const int   M                     // input: scalar - objective count; CSDP requires 3
)
{
    const float R_sqr = R * R;

    const int tidx = blockIdx.x * blockDim.x + threadIdx.x;
    if (tidx >= N) return;

    // Compute sum of squared fitness values
    float fv_sqr = 0.0f;
    #pragma unroll
    for (int m = 0; m < M; m++) {
        float f_m = d_fit[m * N + tidx];
        fv_sqr += f_m * f_m;
    }

    // Positive violation occurs strictly between radii 4 and R; endpoints give zero.
    float cv_inner = fv_sqr - 16.0f;
    float cv_outer = R_sqr - fv_sqr;

    float cv = fmaxf(cv_inner * cv_outer, 0.0f);

    d_cv[tidx] = cv;
}
// ========================================================================================================================= //
/**
 * C2-DTLZ2 Constraint Violation Kernel
 */
// Writes positive normalized distance outside the union of axis-centered and diagonal-centered spheres.
__global__ void c2_dtlz2_cv_kernel(
    const float* __restrict__ d_fit,  // input: (M, N) - contiguous objective-major device values; physical row stride N
    float* __restrict__ d_cv,         // output: (N,) - device nonnegative constraint violation; zero denotes feasibility
    const float R,                    // input: scalar - positive constraint radius in objective coordinates
    const int N,                      // input: scalar - individual count and physical objective-row stride; positive for kernel launches
    const int M                       // input: scalar - objective count; CSDP requires 3
){
    const int tidx = blockIdx.x * blockDim.x + threadIdx.x;
    if (tidx >= N) return;

    const float inv_sqrt_M = 1.0f / sqrtf((float)M);
    const float r2 = R * R;
    const float inv_r2 = 1.0f / r2;

    // Compute sum of squared fitness
    float sum_f2 = 0.0f;
    #pragma unroll
    for (int m = 0; m < M; ++m) {
        float fm = d_fit[m * N + tidx];
        sum_f2 = fmaf(fm, fm, sum_f2);
    }

    // Union: take min of all sphere constraints
    float min_cv = CUDART_INF_F;

    #pragma unroll
    for (int m = 0; m < M; ++m) {
        float fm = d_fit[m * N + tidx];
        float diff = fm - 1.0f;
        float dist2 = fmaf(diff, diff, sum_f2 - fm * fm);
        float cv_m = dist2 * inv_r2 - 1.0f;
        min_cv = fminf(min_cv, cv_m);
    }

    // Center sphere
    float center_sum2 = 0.0f;
    #pragma unroll
    for (int m = 0; m < M; ++m) {
        float fm = d_fit[m * N + tidx];
        float df = fm - inv_sqrt_M;
        center_sum2 = fmaf(df, df, center_sum2);
    }
    float center_cv = center_sum2 * inv_r2 - 1.0f;

    // Union → take min
    float g = fminf(min_cv, center_cv);

    // Violation = max(g, 0)
    d_cv[tidx] = fmaxf(g, 0.0f);
}
// ========================================================================================================================= //
/**
 * Convex-C2-DTLZ2 Constraint Violation Kernel (Single-Pass)
 */
// Writes max(1 - sum of squared deviations from the objective mean / R squared, 0).
__global__ void convex_c2_dtlz2_cv_kernel(
    const float* __restrict__ d_fit,  // input: (M, N) - contiguous objective-major device values; physical row stride N
    float* __restrict__ d_cv,         // output: (N,) - device nonnegative constraint violation; zero denotes feasibility
    const float R,                    // input: scalar - positive constraint radius in objective coordinates
    const int N,                      // input: scalar - individual count and physical objective-row stride; positive for kernel launches
    const int M                       // input: scalar - objective count; CSDP requires 3
)
{
    const float inv_M = 1.0f / static_cast<float>(M);
    const float inv_R_sqr = 1.0f / (R * R);

    const int tidx = blockIdx.x * blockDim.x + threadIdx.x;
    if (tidx >= N) return;

    // Single-pass computation of sum and sum of squares
    float sum    = 0.0f;
    float sum_sq = 0.0f;

    #pragma unroll
    for (int m = 0; m < M; m++) {
        float f_m = d_fit[m * N + tidx];
        sum    += f_m;
        sum_sq += f_m * f_m;
    }

    // Variance formula: Var = E[X²] - E[X]²
    float mean = sum * inv_M;
    float variance = sum_sq - static_cast<float>(M) * mean * mean;

    // Positive 1 - sum_squared_deviations / R² contributes to violation.
    float constraint = 1.0f - variance * inv_R_sqr;

    d_cv[tidx] = fmaxf(constraint, 0.0f);
}
// ========================================================================================================================= //
/**
 * C3-DTLZ1 Constraint Violation Kernel
 */
// Sums positive residuals f_m + 1 - 2 * sum(all objectives) per individual.
__global__ void c3_dtlz1_cv_kernel(
    const float* __restrict__ d_fit,  // input: (M, N) - contiguous objective-major device values; physical row stride N
    float* __restrict__ d_cv,         // output: (N,) - device nonnegative constraint violation; zero denotes feasibility
    const int N,                      // input: scalar - individual count and physical objective-row stride; positive for kernel launches
    const int M                       // input: scalar - objective count; CSDP requires 3
)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    // Compute twice the sum of all M objective values.
    float fv_sum = 0.0f;
    #pragma unroll
    for (int m = 0; m < M; m++) {
        float f_m = d_fit[m * N + idx];
        fv_sum += f_m;
    }
    fv_sum *= 2.0f;

    // Compute M constraints
    float cv = 0.0f;
    #pragma unroll
    for (int m = 0; m < M; m++) {
        float f_m = d_fit[m * N + idx];
        float constraint = f_m + 1.0f - fv_sum;
        constraint = fmaxf(constraint, 0.0f);
        cv += constraint;
    }

    d_cv[idx] = cv;
}
// ========================================================================================================================= //
/**
 * C3-DTLZ4 Constraint Violation Kernel
 */
// Sums positive residuals 1 + 0.75 * f_m squared - sum(all squared objectives).
__global__ void c3_dtlz4_cv_kernel(
    const float* __restrict__ d_fit,  // input: (M, N) - contiguous objective-major device values; physical row stride N
    float* __restrict__ d_cv,         // output: (N,) - device nonnegative constraint violation; zero denotes feasibility
    const int N,                      // input: scalar - individual count and physical objective-row stride; positive for kernel launches
    const int M                       // input: scalar - objective count; CSDP requires 3
)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    // Compute sum of squared fitness
    float fv_sqr = 0.0f;
    #pragma unroll
    for (int m = 0; m < M; m++) {
        float f_m = d_fit[m * N + idx];
        fv_sqr += f_m * f_m;
    }

    // Compute M weighted constraints
    float cv = 0.0f;
    #pragma unroll
    for (int m = 0; m < M; m++) {
        float f_m = d_fit[m * N + idx];
        float constraint = 0.75f * (f_m * f_m) - fv_sqr;
        constraint += 1.0f;
        cv += fmaxf(constraint, 0.0f);
    }

    d_cv[idx] = cv;
}
// ========================================================================================================================= //
// CSDP: ten inequality constraints, D = 7
// Sums ten positive CSDP constraint residuals per seven-variable individual.
__global__ void csdp_cv_kernel(
    const float* __restrict__ d_pop,  // input: (N, 7) - contiguous device CSDP decisions; physical stride is seven
    float* __restrict__ d_cv,         // output: (N,) - device nonnegative constraint violation; zero denotes feasibility
    const int N                       // input: scalar - individual count and physical objective-row stride; positive for kernel launches
) {
    const size_t tidx = blockIdx.x * blockDim.x + threadIdx.x;
    if (tidx >= N) return;

    float x1 = d_pop[tidx * 7 + 0];
    float x2 = d_pop[tidx * 7 + 1];
    float x3 = d_pop[tidx * 7 + 2];
    float x4 = d_pop[tidx * 7 + 3];
    float x5 = d_pop[tidx * 7 + 4];
    float x6 = d_pop[tidx * 7 + 5];
    float x7 = d_pop[tidx * 7 + 6];

    float F     = 4.72f - 0.5f * x4 - 0.19f * x2 * x3;
    float V_MBP = 10.58f - 0.674f * x1 * x2 - 0.67275f * x2;
    float V_FD  = 16.45f - 0.489f * x3 * x7 - 0.843f * x5 * x6;

    float g1  = 1.16f - 0.3717f * x2 * x4 - 0.0092928f * x3 - 1.0f;
    float g2  = 0.261f - 0.0159f * x1 * x2 - 0.06486f * x1 - 0.019f * x2 * x7 + 0.0144f * x3 * x5 + 0.0154464f * x6 - 0.32f;
    float g3  = 0.214f + 0.00817f * x5 - 0.045195f * x1 - 0.0135168f * x1 + 0.03099f * x2 * x6 - 0.018f * x2 * x7 + 0.007176f * x3 + 0.023232f * x3 - 0.00364f * x5 * x6 - 0.018f * x2 * x2 - 0.32f;
    float g4  = 0.74f - 0.61f * x2 - 0.031296f * x3 - 0.031872f * x7 + 0.227f * x2 * x2 - 0.32f;
    float g5  = 28.98f + 3.818f * x3 - 4.2f * x1 * x2 + 1.27296f * x6 - 2.68065f * x7 - 32.0f;
    float g6  = 33.86f + 2.95f * x3 - 5.057f * x1 * x2 - 3.795f * x2 - 3.4431f * x7 + 1.45728f - 32.0f;
    float g7  = 46.36f - 9.9f * x2 - 4.4505f * x1 - 32.0f;
    float g8  = F - 4.0f;
    float g9  = V_MBP - 9.9f;
    float g10 = V_FD - 15.7f;

    g1  = fmaxf(g1, 0.0f);
    g2  = fmaxf(g2, 0.0f);
    g3  = fmaxf(g3, 0.0f);
    g4  = fmaxf(g4, 0.0f);
    g5  = fmaxf(g5, 0.0f);
    g6  = fmaxf(g6, 0.0f);
    g7  = fmaxf(g7, 0.0f);
    g8  = fmaxf(g8, 0.0f);
    g9  = fmaxf(g9, 0.0f);
    g10 = fmaxf(g10, 0.0f);

    d_cv[tidx] = g1 + g2 + g3 + g4 + g5 + g6 + g7 + g8 + g9 + g10;
}
// ========================================================================================================================= //
/**
 * Unified CV dispatch for constraint DTLZ variants
 */
// Dispatches raw nonnegative DTLZ constraint violation.
void compute_cv(
    const float* d_fit,   // input: (M, N) - contiguous objective-major device values; physical row stride N
    float* d_cv,          // output: (N,) - device nonnegative constraint violation; zero denotes feasibility
    int N,                // input: scalar - individual count and physical objective-row stride; positive for kernel launches
    int M,                // input: scalar - objective count; CSDP requires 3
    cudaStream_t stream,  // input: scalar - CUDA stream ordering this operation; caller keeps buffers alive until completion
    MOPType c_dtlz_type   // input: scalar - constrained DTLZ selector; supported dimensions depend on the selected variant
)
{
    constexpr int BLK_SIZE = 256;
    int grid_size = (N + BLK_SIZE - 1) / BLK_SIZE;

    dim3 block(BLK_SIZE);
    dim3 grid(grid_size);

    switch(c_dtlz_type) {
        case C1_DTLZ1:
            c1_dtlz1_cv_kernel<<<grid, block, 0, stream>>>(d_fit, d_cv, N, M);
            break;
        case C1_DTLZ3: {
            const float radius = dtlz_constraint_radius(c_dtlz_type, M);
            c1_dtlz3_cv_kernel<<<grid, block, 0, stream>>>(d_fit, d_cv, radius, N, M);
            break;
        }
        case C2_DTLZ2: {
            const float radius = dtlz_constraint_radius(c_dtlz_type, M);
            c2_dtlz2_cv_kernel<<<grid, block, 0, stream>>>(d_fit, d_cv, radius, N, M);
            break;
        }
        case C2_CONVEX_DTLZ2: {
            const float radius = dtlz_constraint_radius(c_dtlz_type, M);
            convex_c2_dtlz2_cv_kernel<<<grid, block, 0, stream>>>(d_fit, d_cv, radius, N, M);
            break;
        }
        case C3_DTLZ1:
            c3_dtlz1_cv_kernel<<<grid, block, 0, stream>>>(d_fit, d_cv, N, M);
            break;
        case C3_DTLZ4:
            c3_dtlz4_cv_kernel<<<grid, block, 0, stream>>>(d_fit, d_cv, N, M);
            break;
        default:
            printf("Error: Invalid Constraint DTLZ type %d, please check input expression.\n", c_dtlz_type);
            return;
    }

    CUDA_CHECK(cudaGetLastError());
}

// Queues the sum of ten positive CSDP constraint residuals for seven decision variables.
void compute_csdp_cv(
    const float* d_pop,  // input: (N, 7) - contiguous device CSDP decisions; physical stride is seven
    float* d_cv,         // output: (N,) - device nonnegative constraint violation; zero denotes feasibility
    int N,               // input: scalar - individual count and physical objective-row stride; positive for kernel launches
    cudaStream_t stream  // input: scalar - CUDA stream ordering this operation; caller keeps buffers alive until completion
)
{
    constexpr int BLK_SIZE = 256;
    int grid_size = (N + BLK_SIZE - 1) / BLK_SIZE;
    dim3 block(BLK_SIZE);
    dim3 grid(grid_size);
    csdp_cv_kernel<<<grid, block, 0, stream>>>(d_pop, d_cv, N);
}
// ========================================================================================================================= //
// ==================================================== Unconstrained DTLZ ================================================ //
// Queues DTLZ1 objectives and their transpose.
void compute_dtlz1(
    float* d_pop,            // input: (N, D) - contiguous device decisions by individual; never rebound or modified
    float* d_fit_trans,      // output: (N, M) - contiguous device objectives by individual; caller-owned workspace
    float* d_fit,            // output: (M, N) - contiguous objective-major device values; physical row stride N
    int N,                   // input: scalar - individual count and physical objective-row stride; positive for kernel launches
    int D,                   // input: scalar - decision-variable count; D >= M for DTLZ, D = 7 for CSDP
    int M,                   // input: scalar - objective count; CSDP requires 3
    cudaStream_t fit_stream  // input: scalar - CUDA stream ordering objective, transpose, and optional CV kernels
) {
    compute_fv(d_pop, d_fit_trans, d_fit, N, D, M, fit_stream, DTLZ1);
}
// Queues DTLZ2 objectives and their transpose.
void compute_dtlz2(
    float* d_pop,            // input: (N, D) - contiguous device decisions by individual; never rebound or modified
    float* d_fit_trans,      // output: (N, M) - contiguous device objectives by individual; caller-owned workspace
    float* d_fit,            // output: (M, N) - contiguous objective-major device values; physical row stride N
    int N,                   // input: scalar - individual count and physical objective-row stride; positive for kernel launches
    int D,                   // input: scalar - decision-variable count; D >= M for DTLZ, D = 7 for CSDP
    int M,                   // input: scalar - objective count; CSDP requires 3
    cudaStream_t fit_stream  // input: scalar - CUDA stream ordering objective, transpose, and optional CV kernels
) {
    compute_fv(d_pop, d_fit_trans, d_fit, N, D, M, fit_stream, DTLZ2);
}
// Queues DTLZ3 objectives and their transpose.
void compute_dtlz3(
    float* d_pop,            // input: (N, D) - contiguous device decisions by individual; never rebound or modified
    float* d_fit_trans,      // output: (N, M) - contiguous device objectives by individual; caller-owned workspace
    float* d_fit,            // output: (M, N) - contiguous objective-major device values; physical row stride N
    int N,                   // input: scalar - individual count and physical objective-row stride; positive for kernel launches
    int D,                   // input: scalar - decision-variable count; D >= M for DTLZ, D = 7 for CSDP
    int M,                   // input: scalar - objective count; CSDP requires 3
    cudaStream_t fit_stream  // input: scalar - CUDA stream ordering objective, transpose, and optional CV kernels
) {
    compute_fv(d_pop, d_fit_trans, d_fit, N, D, M, fit_stream, DTLZ3);
}
// Queues DTLZ4 objectives and their transpose.
void compute_dtlz4(
    float* d_pop,            // input: (N, D) - contiguous device decisions by individual; never rebound or modified
    float* d_fit_trans,      // output: (N, M) - contiguous device objectives by individual; caller-owned workspace
    float* d_fit,            // output: (M, N) - contiguous objective-major device values; physical row stride N
    int N,                   // input: scalar - individual count and physical objective-row stride; positive for kernel launches
    int D,                   // input: scalar - decision-variable count; D >= M for DTLZ, D = 7 for CSDP
    int M,                   // input: scalar - objective count; CSDP requires 3
    cudaStream_t fit_stream  // input: scalar - CUDA stream ordering objective, transpose, and optional CV kernels
) {
    compute_fv(d_pop, d_fit_trans, d_fit, N, D, M, fit_stream, DTLZ4);
}
// Queues DTLZ5 objectives and their transpose.
void compute_dtlz5(
    float* d_pop,            // input: (N, D) - contiguous device decisions by individual; never rebound or modified
    float* d_fit_trans,      // output: (N, M) - contiguous device objectives by individual; caller-owned workspace
    float* d_fit,            // output: (M, N) - contiguous objective-major device values; physical row stride N
    int N,                   // input: scalar - individual count and physical objective-row stride; positive for kernel launches
    int D,                   // input: scalar - decision-variable count; D >= M for DTLZ, D = 7 for CSDP
    int M,                   // input: scalar - objective count; CSDP requires 3
    cudaStream_t fit_stream  // input: scalar - CUDA stream ordering objective, transpose, and optional CV kernels
) {
    compute_fv(d_pop, d_fit_trans, d_fit, N, D, M, fit_stream, DTLZ5);
}
// Queues DTLZ6 objectives and their transpose.
void compute_dtlz6(
    float* d_pop,            // input: (N, D) - contiguous device decisions by individual; never rebound or modified
    float* d_fit_trans,      // output: (N, M) - contiguous device objectives by individual; caller-owned workspace
    float* d_fit,            // output: (M, N) - contiguous objective-major device values; physical row stride N
    int N,                   // input: scalar - individual count and physical objective-row stride; positive for kernel launches
    int D,                   // input: scalar - decision-variable count; D >= M for DTLZ, D = 7 for CSDP
    int M,                   // input: scalar - objective count; CSDP requires 3
    cudaStream_t fit_stream  // input: scalar - CUDA stream ordering objective, transpose, and optional CV kernels
) {
    compute_fv(d_pop, d_fit_trans, d_fit, N, D, M, fit_stream, DTLZ6);
}
// Queues DTLZ7 objectives and their transpose.
void compute_dtlz7(
    float* d_pop,            // input: (N, D) - contiguous device decisions by individual; never rebound or modified
    float* d_fit_trans,      // output: (N, M) - contiguous device objectives by individual; caller-owned workspace
    float* d_fit,            // output: (M, N) - contiguous objective-major device values; physical row stride N
    int N,                   // input: scalar - individual count and physical objective-row stride; positive for kernel launches
    int D,                   // input: scalar - decision-variable count; D >= M for DTLZ, D = 7 for CSDP
    int M,                   // input: scalar - objective count; CSDP requires 3
    cudaStream_t fit_stream  // input: scalar - CUDA stream ordering objective, transpose, and optional CV kernels
) {
    compute_fv(d_pop, d_fit_trans, d_fit, N, D, M, fit_stream, DTLZ7);
}
// ====================================== Constrained DTLZ ================================================================ //
// Queues C1-DTLZ1 objectives and their transpose followed by raw constraint violation.
void compute_c1_dtlz1(
    float* d_pop,            // input: (N, D) - contiguous device decisions by individual; never rebound or modified
    float* d_fit_trans,      // output: (N, M) - contiguous device objectives by individual; caller-owned workspace
    float* d_fit,            // output: (M, N) - contiguous objective-major device values; physical row stride N
    float* d_cv,             // output: (N,) - device nonnegative constraint violation; zero denotes feasibility
    int N,                   // input: scalar - individual count and physical objective-row stride; positive for kernel launches
    int D,                   // input: scalar - decision-variable count; D >= M for DTLZ, D = 7 for CSDP
    int M,                   // input: scalar - objective count; CSDP requires 3
    cudaStream_t fit_stream  // input: scalar - CUDA stream ordering objective, transpose, and optional CV kernels
) {
    compute_fv(d_pop, d_fit_trans, d_fit, N, D, M, fit_stream, DTLZ1);
    compute_cv(d_fit, d_cv, N, M, fit_stream, C1_DTLZ1);
}
// Queues C1-DTLZ3 objectives and their transpose followed by raw constraint violation.
void compute_c1_dtlz3(
    float* d_pop,            // input: (N, D) - contiguous device decisions by individual; never rebound or modified
    float* d_fit_trans,      // output: (N, M) - contiguous device objectives by individual; caller-owned workspace
    float* d_fit,            // output: (M, N) - contiguous objective-major device values; physical row stride N
    float* d_cv,             // output: (N,) - device nonnegative constraint violation; zero denotes feasibility
    int N,                   // input: scalar - individual count and physical objective-row stride; positive for kernel launches
    int D,                   // input: scalar - decision-variable count; D >= M for DTLZ, D = 7 for CSDP
    int M,                   // input: scalar - objective count; CSDP requires 3
    cudaStream_t fit_stream  // input: scalar - CUDA stream ordering objective, transpose, and optional CV kernels
) {
    compute_fv(d_pop, d_fit_trans, d_fit, N, D, M, fit_stream, DTLZ3);
    compute_cv(d_fit, d_cv, N, M, fit_stream, C1_DTLZ3);
}
// Queues C2-DTLZ2 objectives and their transpose followed by raw constraint violation.
void compute_c2_dtlz2(
    float* d_pop,            // input: (N, D) - contiguous device decisions by individual; never rebound or modified
    float* d_fit_trans,      // output: (N, M) - contiguous device objectives by individual; caller-owned workspace
    float* d_fit,            // output: (M, N) - contiguous objective-major device values; physical row stride N
    float* d_cv,             // output: (N,) - device nonnegative constraint violation; zero denotes feasibility
    int N,                   // input: scalar - individual count and physical objective-row stride; positive for kernel launches
    int D,                   // input: scalar - decision-variable count; D >= M for DTLZ, D = 7 for CSDP
    int M,                   // input: scalar - objective count; CSDP requires 3
    cudaStream_t fit_stream  // input: scalar - CUDA stream ordering objective, transpose, and optional CV kernels
) {
    compute_fv(d_pop, d_fit_trans, d_fit, N, D, M, fit_stream, DTLZ2);
    compute_cv(d_fit, d_cv, N, M, fit_stream, C2_DTLZ2);
}
// Queues C2-CONVEX-DTLZ2 objectives and their transpose followed by raw constraint violation.
void compute_c2_convex_dtlz2(
    float* d_pop,            // input: (N, D) - contiguous device decisions by individual; never rebound or modified
    float* d_fit_trans,      // output: (N, M) - contiguous device objectives by individual; caller-owned workspace
    float* d_fit,            // output: (M, N) - contiguous objective-major device values; physical row stride N
    float* d_cv,             // output: (N,) - device nonnegative constraint violation; zero denotes feasibility
    int N,                   // input: scalar - individual count and physical objective-row stride; positive for kernel launches
    int D,                   // input: scalar - decision-variable count; D >= M for DTLZ, D = 7 for CSDP
    int M,                   // input: scalar - objective count; CSDP requires 3
    cudaStream_t fit_stream  // input: scalar - CUDA stream ordering objective, transpose, and optional CV kernels
) {
    compute_fv(d_pop, d_fit_trans, d_fit, N, D, M, fit_stream, CONVEX_DTLZ2);
    compute_cv(d_fit, d_cv, N, M, fit_stream, C2_CONVEX_DTLZ2);
}
// Queues C3-DTLZ1 objectives and their transpose followed by raw constraint violation.
void compute_c3_dtlz1(
    float* d_pop,            // input: (N, D) - contiguous device decisions by individual; never rebound or modified
    float* d_fit_trans,      // output: (N, M) - contiguous device objectives by individual; caller-owned workspace
    float* d_fit,            // output: (M, N) - contiguous objective-major device values; physical row stride N
    float* d_cv,             // output: (N,) - device nonnegative constraint violation; zero denotes feasibility
    int N,                   // input: scalar - individual count and physical objective-row stride; positive for kernel launches
    int D,                   // input: scalar - decision-variable count; D >= M for DTLZ, D = 7 for CSDP
    int M,                   // input: scalar - objective count; CSDP requires 3
    cudaStream_t fit_stream  // input: scalar - CUDA stream ordering objective, transpose, and optional CV kernels
) {
    compute_fv(d_pop, d_fit_trans, d_fit, N, D, M, fit_stream, DTLZ1);
    compute_cv(d_fit, d_cv, N, M, fit_stream, C3_DTLZ1);
}
// Queues C3-DTLZ4 objectives and their transpose followed by raw constraint violation.
void compute_c3_dtlz4(
    float* d_pop,            // input: (N, D) - contiguous device decisions by individual; never rebound or modified
    float* d_fit_trans,      // output: (N, M) - contiguous device objectives by individual; caller-owned workspace
    float* d_fit,            // output: (M, N) - contiguous objective-major device values; physical row stride N
    float* d_cv,             // output: (N,) - device nonnegative constraint violation; zero denotes feasibility
    int N,                   // input: scalar - individual count and physical objective-row stride; positive for kernel launches
    int D,                   // input: scalar - decision-variable count; D >= M for DTLZ, D = 7 for CSDP
    int M,                   // input: scalar - objective count; CSDP requires 3
    cudaStream_t fit_stream  // input: scalar - CUDA stream ordering objective, transpose, and optional CV kernels
) {
    compute_fv(d_pop, d_fit_trans, d_fit, N, D, M, fit_stream, DTLZ4);
    compute_cv(d_fit, d_cv, N, M, fit_stream, C3_DTLZ4);
}
// Queues CSDP objectives and their transpose followed by raw constraint violation.
void compute_csdp(
    float* d_pop,            // input: (N, 7) - contiguous device CSDP decisions; physical stride is seven
    float* d_fit_trans,      // output: (N, 3) - contiguous device CSDP objectives; M must be three in the wrapper
    float* d_fit,            // output: (M, N) - contiguous objective-major device values; physical row stride N
    float* d_cv,             // output: (N,) - device nonnegative constraint violation; zero denotes feasibility
    int N,                   // input: scalar - individual count and physical objective-row stride; positive for kernel launches
    int D,                   // input: scalar - decision-variable count; D >= M for DTLZ, D = 7 for CSDP
    int M,                   // input: scalar - objective count; CSDP requires 3
    cudaStream_t fit_stream  // input: scalar - CUDA stream ordering objective, transpose, and optional CV kernels
) {
    compute_fv(d_pop, d_fit_trans, d_fit, N, D, M, fit_stream, CSDP);
    compute_csdp_cv(d_pop, d_cv, N, fit_stream);
}

// ======================================================================================================================================================= //
//                                              MOEAStdTestEvaluator Implementation                                                                         //
// ======================================================================================================================================================= //
namespace {

// Maps supported constrained DTLZ problems to their base objectives; other values fall back to DTLZ1.
// return: scalar - base problem enum or DTLZ1 fallback
MOPType base_mop_type_for_constrained_dtlz(
    MOPType mop_type  // input: scalar - problem enum to map
) {
    switch (mop_type) {
        case C1_DTLZ1: return DTLZ1;
        case C1_DTLZ3: return DTLZ3;
        case C2_DTLZ2: return DTLZ2;
        case C2_CONVEX_DTLZ2: return CONVEX_DTLZ2;
        case C3_DTLZ1: return DTLZ1;
        case C3_DTLZ4: return DTLZ4;
        default: return DTLZ1;
    }
}

// Queues raw constraint violation from existing objectives or CSDP decisions; unconstrained types produce zeros.
static void compute_stdtest_raw_cv_only(
    cudaStreamSync cuda_streams,  // input: object - borrowed execution/evaluation streams and synchronization events
    const PopData& d_pop,         // input: object - borrowed population with contiguous device decisions (N, D)
    MOPAuxData&    d_auxdata,     // input: object - borrowed auxiliary metadata; raw CV dispatch reads only the problem selector
    const float*   d_fv,          // input: (M, N) - existing objective-major device values; physical row stride N
    float*         d_cv,          // output: (N,) - device nonnegative constraint violation; zero denotes feasibility
    int            M,             // input: scalar - objective count; CSDP requires 3
    int            N              // input: scalar - individual count and physical objective-row stride; positive for kernel launches
) {
    cudaStream_t& fcal_stream = cuda_streams.fcal_stream;
    const MOPType mop_type = d_auxdata.mop_type;

    if (mop_type < C1_DTLZ1) {
        CUDA_CHECK(cudaMemsetAsync(d_cv, 0, static_cast<size_t>(N) * sizeof(float), fcal_stream));
    } else if (mop_type == CSDP) {
        compute_csdp_cv(d_pop.d_pop, d_cv, N, fcal_stream);
    } else {
        compute_cv(d_fv, d_cv, N, M, fcal_stream, mop_type);
    }
}

} // namespace

// Stores the current evaluation index and total iteration budget for delayed CV activation.
void MOEAStdTestEvaluator::set_iteration_context(
    int n_iter,  // input: scalar - zero-based evaluation index; negative denotes initialization
    int N_iter   // input: scalar - total generation count; nonpositive disables positive-ratio activation
) {
    n_iter_ = n_iter;
    N_iter_ = N_iter;
}

// Tests one-based progress against the ratio; nonpositive ratios activate even before iteration zero.
// return: scalar - whether CV contributes at this evaluation index
bool MOEAStdTestEvaluator::is_cv_active(
    int eval_iter  // input: scalar - zero-based evaluation index; negative denotes initialization
) const {
    if (cv_activation_ratio <= 0.0f) return true;
    if (N_iter_ <= 0 || eval_iter < 0) return false;

    const float progress = static_cast<float>(eval_iter + 1) / static_cast<float>(N_iter_);
    return progress >= cv_activation_ratio;
}

// Detects a CV activation transition within the configured iteration range.
// return: scalar - whether activation differs from the preceding evaluation
bool MOEAStdTestEvaluator::is_cv_activation_switch_node(
    int target_iter  // input: scalar - zero-based generation whose parent CV is being prepared
) const {
    if (target_iter < 0 || N_iter_ <= 0 || target_iter >= N_iter_) return false;

    const bool prev_active = (target_iter == 0)
        ? is_cv_active(-1)
        : is_cv_active(target_iter - 1);
    const bool curr_active = is_cv_active(target_iter);
    return prev_active != curr_active;
}

// Refreshes parent CV once at an activation transition and orders execution after that refresh.
// return: scalar - true only when a parent CV refresh was queued
bool MOEAStdTestEvaluator::prepare_parent_cv(
    cudaStreamSync cuda_streams,  // input: object - borrowed execution/evaluation streams and synchronization events
    const PopData& d_parent,      // input: object - borrowed parent decisions; first K = min(n_active, N) individuals are read
    const float*   d_fv,          // input: (M, K) - existing objective-major device values; physical row stride K = min(n_active, N)
    float*         d_cv,          // update: (K,) - device CV for K = min(n_active, N); unchanged when the refresh is skipped
    int            target_iter,   // input: scalar - zero-based generation whose parent CV is being prepared
    int            n_active       // input: scalar - active parent count; effective count K = min(n_active, N), positive to refresh
) {
    if (d_auxdata.mop_type < C1_DTLZ1) return false;
    if (d_cv == nullptr || d_fv == nullptr || n_active <= 0) return false;
    if (target_iter == last_prepared_target_iter_) return false;
    if (!is_cv_activation_switch_node(target_iter)) return false;

    cuda_streams.wait_execstream_done_and_execute(cuda_streams.fcal_stream);
    compute_stdtest_raw_cv_only(
        cuda_streams,
        d_parent,
        d_auxdata,
        d_fv,
        d_cv,
        M,
        std::min(n_active, N));
    cuda_streams.wait_fcalstream_done_and_execute(cuda_streams.exec_stream);
    last_prepared_target_iter_ = target_iter;
    printf(
        "[StdTest-CV] parent CV activated at target_iter=%d (progress=%.6f, ratio=%.6f); refreshed fronts.\n",
        target_iter,
        static_cast<double>(target_iter + 1) / static_cast<double>(N_iter_),
        static_cast<double>(cv_activation_ratio));
    return true;
}

// Evaluates objectives and raw CV on fcal_stream, masks inactive CV, and orders exec_stream after completion.
void MOEAStdTestEvaluator::evaluate(
    cudaStreamSync cuda_streams,  // input: object - borrowed execution/evaluation streams and synchronization events
    const PopData& d_pop,         // input: object - borrowed population with contiguous device decisions (N, D)
    float* d_cv,                  // output: (N,) - device CV; zero for unconstrained problems or inactive CV iterations
    float* d_fv                   // output: (M, N) - objective-major device values; physical row stride N
) {
    cudaStream_t& fcal_stream = cuda_streams.fcal_stream;

    // Synchronize exec_stream → fcal_stream (pop/off updated on exec_stream)
    cuda_streams.wait_execstream_done_and_execute(fcal_stream);

    const int D = d_auxdata.D;
    MOPType mop_type = d_auxdata.mop_type;

    // Determine if this is a constrained problem
    bool is_constrained = (mop_type >= C1_DTLZ1);

    if (!is_constrained) {
        // Unconstrained: compute fv, zero out cv
        compute_fv(d_pop.d_pop, d_auxdata.d_fv_trans, d_fv, N, D, M, fcal_stream, mop_type);
        CUDA_CHECK(cudaMemsetAsync(d_cv, 0, static_cast<size_t>(N) * sizeof(float), fcal_stream));
    } else if (mop_type == CSDP) {
        // CSDP: special handling (cv depends on d_pop, not d_fv)
        compute_fv(d_pop.d_pop, d_auxdata.d_fv_trans, d_fv, N, D, M, fcal_stream, CSDP);
        compute_stdtest_raw_cv_only(cuda_streams, d_pop, d_auxdata, d_fv, d_cv, M, N);
    } else {
        // Constrained DTLZ: compute fv first, then cv from d_fv
        compute_fv(d_pop.d_pop, d_auxdata.d_fv_trans, d_fv, N, D, M, fcal_stream, base_mop_type_for_constrained_dtlz(mop_type));
        compute_stdtest_raw_cv_only(cuda_streams, d_pop, d_auxdata, d_fv, d_cv, M, N);
    }

    if (is_constrained && !is_cv_active(n_iter_)) {
        CUDA_CHECK(cudaMemsetAsync(d_cv, 0, static_cast<size_t>(N) * sizeof(float), fcal_stream));
    }

    // Save fitness values to host if enabled
    saveDeviceArrayToBin<float>("h_fv", d_fv, static_cast<size_t>(M) * N, enable_h_save);
    saveDeviceArrayToBin<float>("h_cv", d_cv, N, enable_h_save);

    // Signal fcal_stream done → exec_stream can proceed
    cuda_streams.wait_fcalstream_done_and_execute(cuda_streams.exec_stream);
}
