#pragma once

#include <curand_kernel.h>
#include "cuda_moea/core/cuda/cuda_globals.cuh"

namespace packed_crossover {
__device__ inline float2 cross(float a, float b, float2 bound, float mu, float gate,
                               unsigned sign, float power) {
    if (gate == 1.f || gate < .5f) return make_float2(a, b);
    if (mu == 1.f) mu = 0.f;
    float beta = mu < .5f ? __powf(2.f * mu, power)
                          : __powf(__fdividef(1.f, 2.f - 2.f * mu), power);
    beta *= 2 * int(sign & 1u) - 1;
    const float mid = .5f * (a + b);
    const float diff = .5f * beta * (a - b);
    return make_float2(fminf(fmaxf(mid + diff, bound.x), bound.y),
                       fminf(fmaxf(mid - diff, bound.x), bound.y));
}

// Float2 uniforms use subsequence t for genes [2t,2t+1]. Boolean draws
// use one subsequence per gene modulo stride and expose four strided planes.
template<bool Scalar = false, bool Slice = false, typename Index>
static __global__ void generate(const float2* parents, const int* rows, const float2* bounds,
                                float2* offspring, Index genes, int width, float eta, ull seed,
                                ull uniform_offset, ull sign_offset, size_t first_gene = 0) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = blockDim.x * gridDim.x;
    // The first gene of a row batch is even. A packed pass consumes
    // four uniform components and two strided sign planes.
    int sequence = t;
    if constexpr (Slice) {
        const size_t j = first_gene / 2 + t;
        sequence = int(j % stride);
        uniform_offset += 4 * (j / stride);
        sign_offset += 2 * (j / stride);
    }
    const int sign_lane = 2 * sequence % stride;
    const bool odd_plane = sequence >= stride / 2;
    curandStatePhilox4_32_10_t uniform, sign_a, sign_b;
    curand_init(seed, sequence, uniform_offset, &uniform);
    curand_init(seed, sign_lane, sign_offset, &sign_a);
    curand_init(seed, sign_lane + 1, sign_offset, &sign_b);
    const float power = __fdividef(1.f, 1.f + eta);
    unsigned next_a = 0, next_b = 0;
    unsigned pass = 0;
    for (Index j = t; j < (genes + int(Scalar)) / 2; j += stride, ++pass) {
        unsigned a, b;
        if ((pass & 1) == 0) {
            const uint4 va = curand4(&sign_a), vb = curand4(&sign_b);
            a = odd_plane ? va.y : va.x;
            b = odd_plane ? vb.y : vb.x;
            next_a = odd_plane ? va.w : va.z;
            next_b = odd_plane ? vb.w : vb.z;
        } else { a = next_a; b = next_b; }
        const float4 r = curand_uniform4(&uniform);
        if constexpr (Scalar) {
            // With odd D the second component may belong to the next
            // parent pair. Preserve the two Philox components independently.
            const float* src = reinterpret_cast<const float*>(parents);
            float* dst = reinterpret_cast<float*>(offspring);
            #pragma unroll
            for (int k = 0; k < 2; ++k) {
                const Index i = 2 * j + k;
                if (i >= genes) break;
                const int first = 2 * int(i / width), col = int(i % width);
                const float2 child = cross(src[Index(rows[first]) * width + col],
                    src[Index(rows[first + 1]) * width + col], bounds[col],
                    k ? r.z : r.x, k ? r.w : r.y, k ? b : a, power);
                dst[Index(first) * width + col] = child.x;
                dst[Index(first + 1) * width + col] = child.y;
            }
        } else {
            const int pair = int(j / width), col = int(j % width);
            const int first = 2 * pair, second = first + 1;
            const float2 p = parents[Index(rows[first]) * width + col];
            const float2 q = parents[Index(rows[second]) * width + col];
            const float2 x = cross(p.x, q.x, bounds[2 * col], r.x, r.y, a, power);
            const float2 y = cross(p.y, q.y, bounds[2 * col + 1], r.z, r.w, b, power);
            offspring[Index(first) * width + col] = make_float2(x.x, y.x);
            offspring[Index(second) * width + col] = make_float2(x.y, y.y);
        }
    }
}
}
