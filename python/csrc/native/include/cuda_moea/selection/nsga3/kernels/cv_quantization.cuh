#pragma once

#include "cuda_runtime.h"

namespace nsga3 {

// Selects linear or logarithmic CV quantization and launches it on the supplied stream.
void quantize_cv(
    const float* d_cv_raw,  // input: (N,) - raw CV values
    float* d_cv_quant,      // output: (N,) - quantized CV values for ndsort
    int N,                  // input: scalar - number of individuals
    float eps_feas,         // input: scalar - feasibility epsilon (Phase 1 uses strict-zero when == 0)
    float clip_upper,       // input: scalar - positive clip upper bound
    float log_alpha,        // input: scalar - log mapping alpha (0 = linear)
    int B,                  // input: scalar - quantization bin count (> 0)
    cudaStream_t stream     // input: scalar - CUDA stream ordering all queued work
);

// Checks finite bounds and a representable positive logarithmic normalization denominator.
bool validate_cv_quant_params(
    int B,             // input: scalar - positive number of infeasible quantization bins
    float clip_upper,  // input: scalar - positive finite upper clipping bound for infeasible CV
    float log_alpha,   // input: scalar - nonnegative logarithmic scale; zero selects linear mapping
    float eps_feas     // input: scalar - feasibility tolerance; zero preserves strict FEASIBLE_CV equality
); // return: scalar - true when all quantization parameters are valid

} // namespace nsga3
