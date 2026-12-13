#pragma once

#include <curand_kernel.h>
#include "cuda_moea/core/cuda/cuda_globals.cuh"

namespace packed_mutation {
__device__ inline float mutate_value(float value, float2 bound, float mu,
                                     bool selected, bool whole_warp, float mut_eta_cco) {
    const float lb = bound.x, ub = bound.y;
    const float range = ub - lb;
    const float norm_value = (value - lb) * __fdividef(1.0f, range);
    const float mu_flag  = __int2float_rn(mu <= 0.5f);
    const float inv_mask = 1.0f - mu_flag;

    const float xy    = mu_flag * (1.0f - norm_value) + inv_mask * norm_value;
    const float coeff = mu_flag * (1.0f - 2.0f * mu) + inv_mask * (2.0f * (mu - 0.5f));
    const float base  = 2.0f * (mu_flag * mu + inv_mask * (1.0f - mu));

    const float exponent  = mut_eta_cco + 1.0f;
    const float mut_value = base + coeff * __powf(xy, exponent);
    const float power     = __fdividef(1.0f, exponent);

    const float norm_delta = mu_flag * (__powf(mut_value, power) - 1.0f)
                           + inv_mask * (1.0f - __powf(mut_value, power));

    // Scale delta and apply
    const float actual_delta = norm_delta * range;
    const float mutated_value = fminf(fmaxf(value + actual_delta, lb), ub);

    return whole_warp ? mutated_value : fmaf(float(selected), mutated_value - value, value);
}

template<typename Index>
__device__ inline void apply(float* output, const float2* bounds, Index i, int dimensions,
                             float mu, bool selected, bool whole_warp, float mut_eta_cco) {
    output[i] = mutate_value(output[i], bounds[i % dimensions], mu, selected, whole_warp, mut_eta_cco);
}

// Each Philox subsequence emits two consecutive genes. A half warp here
// corresponds to one warp in the materialized polynomial-mutation kernel.
template<bool Slice = false, typename Index>
static __global__ void mutate(float* output, const float2* bounds, Index genes, int dimensions,
                              float eta, float probability, ull seed, ull offset, size_t first_gene = 0) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = blockDim.x * gridDim.x;
    curandStatePhilox4_32_10_t state;
    int sequence = t;
    if constexpr (Slice) {
        const size_t pair = first_gene / 2 + t;
        sequence = int(pair % stride);
        offset += 4 * (pair / stride);
    }
    curand_init(seed, sequence, offset, &state);
    const float threshold = probability / float(dimensions);
    const unsigned half = threadIdx.x % 32 < 16 ? 0xffffu : 0xffff0000u;
    for (Index base = 0; base < genes; base += 2 * stride) {
        const Index i = base + 2 * t;
        const float4 samples = curand_uniform4(&state);
        const bool first = i < genes && (samples.x == 1.f ? 0.f : samples.x) < threshold;
        const bool second = i + 1 < genes && (samples.z == 1.f ? 0.f : samples.z) < threshold;
        const unsigned any = __ballot_sync(0xffffffffu, first || second);
        if (!(half & any)) continue;
        const unsigned rejected = __ballot_sync(half, (i < genes && !first) || (i + 1 < genes && !second));
        const bool all = (rejected & half) == 0;
        if (i < genes) apply(output, bounds, i, dimensions, samples.y == 1.f ? 0.f : samples.y, first, all, eta);
        if (i + 1 < genes) apply(output, bounds, i + 1, dimensions, samples.w == 1.f ? 0.f : samples.w, second, all, eta);
    }
}
}
