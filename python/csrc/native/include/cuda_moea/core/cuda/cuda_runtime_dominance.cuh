#pragma once

#include "cuda_moea/core/cuda/cuda_globals.cuh"

// Compute one word of incoming constraint-dominance edges from objective-major
// fitness with physical row stride `stride` and `active` populated columns.
__device__ __forceinline__ unsigned runtime_dominators(
    const float* cv, const float* fv, int active, int stride, int objectives,
    int target, int first_source)
{
    if (target >= active) return 0;
    const float target_cv = cv[target];
    const int source_count = min(WS, active - first_source);
    unsigned mask = 0;
    for (int bit = 0; bit < source_count; ++bit) {
        const int source = first_source + bit;
        const float source_cv = cv[source];
        bool dominates = false;
        if (target_cv != FEASIBLE_CV) {
            dominates = source_cv == FEASIBLE_CV || source_cv < target_cv;
        } else if (source_cv == FEASIBLE_CV && source != target) {
            for (int m = 0; m < objectives; ++m) {
                const size_t row = static_cast<size_t>(m) * stride;
                const float a = fv[row + source], b = fv[row + target];
                if (!(a <= b)) {
                    dominates = false;
                    break;
                }
                dominates |= a < b;
            }
        }
        if (dominates) mask |= 1u << bit;
    }
    return mask;
}
