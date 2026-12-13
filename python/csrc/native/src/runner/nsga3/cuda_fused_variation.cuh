#pragma once

#include "cuda_offspring_replay.cuh"
#include "cuda_moea/core/cuda/cuda_warpreduce.cuh"
#include "../cuda_packed_crossover.cuh"
#include "../cuda_packed_mutation.cuh"

namespace nsga3 {
namespace fused_variation {

constexpr unsigned dimensions = 500;
constexpr unsigned width = dimensions / 2;
constexpr unsigned threads = 256;

// Counter and sequence of the first float2 pair in a row. The fixed-point
// reciprocal rounds down, so the quotient is at most one short. Both terms
// in the subtraction may wrap, but their difference is below 2 * stride.
struct Address {
    unsigned counter, sequence;

    __device__ __forceinline__ Address advance(unsigned delta, unsigned stride) const {
        unsigned next = sequence + delta;
        const bool carry = next >= stride;
        return {counter + carry, carry ? next - stride : next};
    }
};

__device__ __forceinline__ Address row_start(unsigned row, unsigned ratio, unsigned stride) {
    const unsigned q = __umulhi(row, ratio);
    return Address{q, row * width - q * stride}.advance(0, stride);
}

// Address the same curand4 draw directly. A scalar offset can straddle two
// Philox counters, e.g. after niching consumes twice an odd front size.
__device__ __forceinline__ uint4 draw(ull seed, ull counter, unsigned sequence) {
    return curand_Philox4x32_10(make_uint4(unsigned(counter), unsigned(counter >> 32), sequence, 0),
                               make_uint2(unsigned(seed), unsigned(seed >> 32)));
}

__device__ __forceinline__ float4 uniform(ull seed, ull offset, Address a) {
    const ull counter = (offset >> 2) + a.counter;
    const uint4 v = draw(seed, counter, a.sequence);
    if (!(offset & 3)) return _curand_uniform4(v);
    const uint4 w = draw(seed, counter + 1, a.sequence);
    if ((offset & 3) == 2) return _curand_uniform4(make_uint4(v.z, v.w, w.x, w.y));
    if ((offset & 3) == 1) return _curand_uniform4(make_uint4(v.y, v.z, v.w, w.x));
    return _curand_uniform4(make_uint4(v.w, w.x, w.y, w.z));
}

__device__ __forceinline__ unsigned sign(ull seed, ull offset, Address a) {
    const ull word = offset + a.counter;
    const uint4 bits = draw(seed, word >> 2, a.sequence);
    return (word & 2) ? ((word & 1) ? bits.w : bits.z) : ((word & 1) ? bits.y : bits.x);
}

// One half warp covers exactly the 32 flattened genes of the original
// mutation ballot. Halo samples count in the vote but belong to another
// block's output. Exclude only samples past the final partial ballot.
__device__ __forceinline__ void mutate(
    const OffspringReplay& plan, float2* values, const float2* bounds, Address sample, int local
) {
    const float4 r = uniform(plan.seed, plan.mutation_offset, sample);
    const float threshold = plan.probability / float(dimensions);
    const bool valid = blockIdx.x + 1 < gridDim.x || local < int(2 * width);
    const bool x = valid && (r.x == 1.f ? 0.f : r.x) < threshold;
    const bool y = valid && (r.z == 1.f ? 0.f : r.z) < threshold;
    const unsigned half = threadIdx.x % 32 < 16 ? 0xffffu : 0xffff0000u;
    const unsigned any = __ballot_sync(0xffffffffu, x || y);
    if (!(any & half)) return;
    const bool all = (__ballot_sync(half, valid && (!x || !y)) & half) == 0;
    if (unsigned(local) >= 2 * width) return;
    const unsigned col = 2 * (local >= width ? local - width : local);
    float2 v = values[local];
    v.x = packed_mutation::mutate_value(v.x, bounds[col], r.y == 1.f ? 0.f : r.y, x, all, plan.mutation_eta);
    v.y = packed_mutation::mutate_value(v.y, bounds[col + 1], r.w == 1.f ? 0.f : r.w, y, all, plan.mutation_eta);
    values[local] = v;
}

__device__ __forceinline__ float2* physical_row(float2* parents, float2* children, int n, int slot) {
    return slot < n ? parents + size_t(slot) * width : children + size_t(slot - n) * width;
}

// Preserve the two sequential squares per lane and the 8-warp tree used in
// dtlz_distance_kernel. The second square contributes only for lanes 0..241.
__device__ __forceinline__ float warp_distance(const float* row, unsigned t) {
    const float a = row[t + 2] - .5f;
    float sum = a * a;
    if (t + threads + 2 < dimensions) {
        const float b = row[t + threads + 2] - .5f;
        sum += b * b;
    }
    return warp_reduce_sum<float, WS>(sum);
}

// Each CTA produces two complete rows, including both sides of every SBX.
// The slot map (when provided) assigns distinct read and write rows in the
// two physical matrices. Replay needs only the two angles and distance.
template<bool Store>
static __global__ void generate_distance(OffspringReplay plan, float2* parents,
                                         const float2* bounds, float2* children, float* fv,
                                         unsigned cross_ratio, unsigned mutation_ratio) {
    __shared__ float2 values[2 * width];
    __shared__ float sums[2][threads / WS];
    const unsigned t = threadIdx.x;
    const int first = 2 * blockIdx.x;
    const Address cross = row_start(blockIdx.x, cross_ratio, plan.cross_stride);
    const Address origin = cross.advance(cross.sequence, plan.cross_stride);
    const Address sign_base{origin.counter + cross.counter, origin.sequence};
    if (t < width) {
        const int a = plan.winners[first], b = plan.winners[first + 1];
        const float2 p = physical_row(parents, children, plan.n, a)[t];
        const float2 q = physical_row(parents, children, plan.n, b)[t];
        const float4 r = uniform(plan.seed, plan.cross_offset, cross.advance(t, plan.cross_stride));
        const Address s = sign_base.advance(2 * t, plan.cross_stride);
        const unsigned sx = sign(plan.seed, plan.sign_offset, s);
        const unsigned sy = sign(plan.seed, plan.sign_offset, Address{s.counter, s.sequence + 1});
        const float power = __fdividef(1.f, 1.f + plan.cross_eta);
        const float2 x = packed_crossover::cross(p.x, q.x, bounds[2*t], r.x, r.y, sx, power);
        const float2 y = packed_crossover::cross(p.y, q.y, bounds[2*t + 1], r.z, r.w, sy, power);
        values[t] = make_float2(x.x, y.x);
        values[t + width] = make_float2(x.y, y.y);
    }
    __syncthreads();

    // A row pair occupies 500 float2 samples. Rounding its start down to a
    // 16-sample boundary adds at most 12 leading samples, so two passes fit.
    Address mut = row_start(first, mutation_ratio, plan.mutation_stride);
    const int local = int(t) - int(mut.sequence & 15u);
    mut.sequence &= ~15u;
    mutate(plan, values, bounds, mut.advance(t, plan.mutation_stride), local);
    mutate(plan, values, bounds, mut.advance(t + threads, plan.mutation_stride), local + threads);
    __syncthreads();

    if constexpr (Store) {
        if (t < width) {
            if (plan.slots) {
                physical_row(parents, children, plan.n, plan.slots[plan.n + first])[t] = values[t];
                physical_row(parents, children, plan.n, plan.slots[plan.n + first + 1])[t] = values[t + width];
            } else {
                children[size_t(first) * width + t] = values[t];
                children[size_t(first + 1) * width + t] = values[t + width];
            }
        }
    }
    const float* row = reinterpret_cast<const float*>(values);
    const float u = warp_distance(row, t), v = warp_distance(row + dimensions, t);
    if (t % WS == 0) {
        sums[0][t / WS] = u;
        sums[1][t / WS] = v;
    }
    __syncthreads();
    if (t < 2) {
        float total = 0.f;
        #pragma unroll
        for (int warp = 0; warp < threads / WS; ++warp) total += sums[t][warp];
        const float2 head = values[t * width];
        fv[first + t] = total;
        fv[plan.n + first + t] = head.x;
        fv[2 * size_t(plan.n) + first + t] = head.y;
    }
}

// Keep trigonometry fully occupied by processing one row per lane. The three
// objective planes double as temporary storage, even without saved children.
static __global__ void finish_objectives(float* fv, int n) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float scale = 1.f + fv[i];
    const float a = fv[n + i] * M_PI * .5f;
    const float b = fv[2 * size_t(n) + i] * M_PI * .5f;
    const float prefix = scale * fmaxf(0.f, cosf(a));
    fv[2 * size_t(n) + i] = scale * sinf(a);
    fv[n + i] = prefix * sinf(b);
    fv[i] = prefix * fmaxf(0.f, cosf(b));
}

} // namespace fused_variation

// Unconstrained M=3, D=500 with packed Philox streams and even N.
// The caller reserves all offsets and clears CV on the same execution stream.
inline void launch_fused_dtlz2(const OffspringReplay& plan, float* parents, const float* bounds,
                               float* children, float* fv, cudaStream_t stream) {
    using namespace fused_variation;
    const unsigned cross_ratio = (ull(width) << 32) / plan.cross_stride;
    const unsigned mutation_ratio = (ull(width) << 32) / plan.mutation_stride;
    auto launch = [&](auto store) {
        generate_distance<decltype(store)::value><<<plan.n / 2, threads, 0, stream>>>(
            plan, reinterpret_cast<float2*>(parents), reinterpret_cast<const float2*>(bounds),
            reinterpret_cast<float2*>(children), fv, cross_ratio, mutation_ratio);
    };
    if (children) launch(std::true_type{});
    else launch(std::false_type{});
    CUDA_CHECK(cudaGetLastError());
    finish_objectives<<<(plan.n + 127) / 128, 128, 0, stream>>>(fv, plan.n);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace nsga3
