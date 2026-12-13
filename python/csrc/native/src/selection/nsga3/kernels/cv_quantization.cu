#include <cmath>

#include "cuda_moea/core/cuda/cuda_globals.cuh"
#include "cuda_moea/selection/nsga3/kernels/cv_quantization.cuh"

namespace {

// Selects the monotone space used to quantize infeasible constraint violations.
enum class CVQuantSpace : int {
    Linear = 0, // scalar - uniformly spaced bins in clipped raw CV
    Log = 1     // scalar - uniformly spaced bins after log1p scaling
};

// Maps one constraint violation to zero for feasibility or an integer-valued bin in [1, B].
// return: scalar - zero for a feasible value, otherwise a float-encoded bin in [1, B]
template<
    CVQuantSpace SPACE // input: scalar - linear or logarithmic CV quantization mapping
>
__device__ __forceinline__ float quantize_cv_impl(
    float cv_raw,          // input: scalar - raw constraint violation to classify and quantize
    float eps_feas,        // input: scalar - feasibility tolerance; zero preserves strict FEASIBLE_CV equality
    float clip_upper,      // input: scalar - positive finite upper clipping bound for infeasible CV
    float inv_clip_log,    // input: scalar - reciprocal log1p(log_alpha * clip_upper) for logarithmic normalization
    float log_alpha,       // input: scalar - nonnegative logarithmic scale; zero selects linear mapping
    float inv_clip_upper,  // input: scalar - reciprocal clipping bound for linear normalization
    int B                  // input: scalar - positive number of infeasible quantization bins
)
{
    const float cv_pos = fmaxf(cv_raw, 0.0f);
    const float u = fminf(cv_pos, clip_upper);

    float x = 0.0f;
    if constexpr (SPACE == CVQuantSpace::Log) {
        x = log1pf(log_alpha * u) * inv_clip_log;
    } else {
        x = u * inv_clip_upper;
    }

    int bin = 1 + __float2int_rd(x * __int2float_rn(B));
    bin = max(1, min(B, bin));

    // Phase 1 compatibility:
    // - eps_feas == 0.0f  -> preserve existing strict FEASIBLE_CV == 0.0f semantics
    // - eps_feas >  0.0f  -> future mode (warned by caller), absorb cv <= eps_feas to feasible
    const int infeas = (eps_feas == 0.0f)
        ? static_cast<int>(cv_raw != FEASIBLE_CV)
        : static_cast<int>(cv_raw > eps_feas);
    const int mask = -infeas;
    return __int_as_float(__float_as_int(__int2float_rn(bin)) & mask);
}

// Quantizes device constraint violations with the selected linear or logarithmic mapping.
template<
    CVQuantSpace SPACE // input: scalar - linear or logarithmic CV quantization mapping
>
__global__ void cv_quantize_kernel(
    const float* __restrict__ d_cv_raw,  // input: (N,) - device raw constraint violations
    float* __restrict__ d_cv_quant,      // output: (N,) - device zero-feasible or integer-bin constraint violations
    const float eps_feas,                // input: scalar - feasibility tolerance; zero preserves strict FEASIBLE_CV equality
    const float clip_upper,              // input: scalar - positive finite upper clipping bound for infeasible CV
    const float inv_clip_log,            // input: scalar - reciprocal log1p(log_alpha * clip_upper) for logarithmic normalization
    const float log_alpha,               // input: scalar - nonnegative logarithmic scale; zero selects linear mapping
    const float inv_clip_upper,          // input: scalar - reciprocal clipping bound for linear normalization
    const int B,                         // input: scalar - positive number of infeasible quantization bins
    const int N                          // input: scalar - number of population columns
)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;
    d_cv_quant[idx] = quantize_cv_impl<SPACE>(
        d_cv_raw[idx], eps_feas, clip_upper, inv_clip_log, log_alpha, inv_clip_upper, B);
}

} // namespace

// Selects linear or logarithmic CV quantization and launches it on the supplied stream.
void nsga3::quantize_cv(
    const float* d_cv_raw,  // input: (N,) - device raw constraint violations
    float* d_cv_quant,      // output: (N,) - device zero-feasible or integer-bin constraint violations
    int N,                  // input: scalar - number of population columns
    float eps_feas,         // input: scalar - feasibility tolerance; zero preserves strict FEASIBLE_CV equality
    float clip_upper,       // input: scalar - positive finite upper clipping bound for infeasible CV
    float log_alpha,        // input: scalar - nonnegative logarithmic scale; zero selects linear mapping
    int B,                  // input: scalar - positive number of infeasible quantization bins
    cudaStream_t stream     // input: scalar - CUDA stream ordering all queued work
)
{
    if (d_cv_raw == nullptr || d_cv_quant == nullptr || N <= 0 || B <= 0) return;

    constexpr int WPB = 8;
    constexpr int BLK = WPB * 32;
    const int NBLK = (N + BLK - 1) / BLK;

    const float inv_clip_upper = 1.0f / clip_upper;
    const float inv_clip_log = (log_alpha > 0.0f)
        ? (1.0f / log1pf(log_alpha * clip_upper))
        : 0.0f;

    if (log_alpha > 0.0f) {
        cv_quantize_kernel<CVQuantSpace::Log><<<NBLK, BLK, 0, stream>>>(
            d_cv_raw, d_cv_quant, eps_feas, clip_upper, inv_clip_log, log_alpha, inv_clip_upper, B, N);
    } else {
        cv_quantize_kernel<CVQuantSpace::Linear><<<NBLK, BLK, 0, stream>>>(
            d_cv_raw, d_cv_quant, eps_feas, clip_upper, inv_clip_log, log_alpha, inv_clip_upper, B, N);
    }
    CUDA_CHECK(cudaGetLastError());
}

// Checks finite bounds and a representable positive logarithmic normalization denominator.
// return: scalar - true when all quantization parameters are valid
bool nsga3::validate_cv_quant_params(
    int B,             // input: scalar - positive number of infeasible quantization bins
    float clip_upper,  // input: scalar - positive finite upper clipping bound for infeasible CV
    float log_alpha,   // input: scalar - nonnegative logarithmic scale; zero selects linear mapping
    float eps_feas     // input: scalar - feasibility tolerance; zero preserves strict FEASIBLE_CV equality
)
{
    if (B <= 0) return false;
    if (clip_upper <= 0.0f || !std::isfinite(clip_upper)) return false;
    if (log_alpha < 0.0f  || !std::isfinite(log_alpha)) return false;
    if (eps_feas < 0.0f   || !std::isfinite(eps_feas)) return false;
    if (log_alpha > 0.0f) {
        const float clip_log = log1pf(log_alpha * clip_upper);
        if (!(clip_log > 0.0f) || !std::isfinite(clip_log)) return false;
    }
    return true;
}
