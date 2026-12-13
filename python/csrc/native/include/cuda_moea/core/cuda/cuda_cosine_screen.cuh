#pragma once

#include "cuda_moea/core/cuda/cuda_globals.cuh"
#include <cuda_fp16.h>
#include <math_constants.h>

namespace cosine_screen {

// Each warp reads eight vectors in the m16n8k16 operand layout. Only the
// screening pass uses these rounded values. Winners always come from FP32.
template<int Chunks, bool Normalize>
static __global__ void pack(const float* values, unsigned* packed, int* unsafe,
                            int count, int padded, int m) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= padded) return;
    float x[Chunks * 16];
    float norm = 0.f;
    bool valid = true;
    #pragma unroll
    for (int j = 0; j < 16 * Chunks; ++j) {
        float value = i < count && j < m ? values[j * count + i] : 0.f;
        valid &= value >= 0.f && value <= 1.e15f;
        norm = fmaf(value, value, norm);
        x[j] = value;
    }
    const float scale = Normalize ? rsqrtf(norm + 1.e-12f) : 1.f;
    if (!valid || (!Normalize && norm > 1.01f)) atomicExch(unsafe, 1);
    #pragma unroll
    for (int j = 0; j < Chunks * 8; ++j) {
        __half2 v = __floats2half2_rn(x[2*j] * scale, x[2*j+1] * scale);
        packed[(i / 8 * Chunks * 2 + j / 4) * 32 + i % 8 * 4 + j % 4] = __half_as_ushort(v.x) | (unsigned(__half_as_ushort(v.y)) << 16);
    }
}

// One warp screens 64 queries against a tile of 256 directions. Accumulate
// into float, then pack two 128-direction maxima per 32-bit scratch word.
template<int Chunks>
static __global__ void screen(const unsigned* queries, const unsigned* refs, float* scores, int n) {
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    const int lane = threadIdx.x % 32;
    if (warp * 64 >= n) return;
    unsigned a[4][Chunks][4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        #pragma unroll
        for (int j = 0; j < Chunks; ++j) {
            const unsigned* addr = queries + ((warp * 8 + i * 2) * Chunks + j) * 64 + lane;
            a[i][j][0] = addr[0];
            a[i][j][1] = addr[Chunks * 64];
            a[i][j][2] = addr[32];
            a[i][j][3] = addr[Chunks * 64 + 32];
        }
    }
    float best[2][8] = {};
    #pragma unroll 4
    for (int r = 0; r < 32; ++r) {
        float dot[4][4] = {};
        #pragma unroll
        for (int j = 0; j < Chunks; ++j) {
            const unsigned* b = refs + ((blockIdx.y * 32 + r) * Chunks + j) * 64 + lane;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
#if __CUDA_ARCH__ >= 800
                asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                    : "+f"(dot[i][0]), "+f"(dot[i][1]), "+f"(dot[i][2]), "+f"(dot[i][3])
                    : "r"(a[i][j][0]), "r"(a[i][j][1]), "r"(a[i][j][2]), "r"(a[i][j][3]),
                      "r"(b[0]), "r"(b[32]));
#endif
            }
        }
        #pragma unroll
        for (int i = 0; i < 8; ++i)
            best[r / 16][i] = fmaxf(best[r / 16][i], fmaxf(dot[i/2][i%2*2], dot[i/2][i%2*2+1]));
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        float v[2];
        #pragma unroll
        for (int k = 0; k < 2; ++k) {
            v[k] = best[k][i];
            v[k] = fmaxf(v[k], __shfl_xor_sync(~0u, v[k], 1));
            v[k] = fmaxf(v[k], __shfl_xor_sync(~0u, v[k], 2));
        }
        const int id = warp * 64 + i * 8 + lane / 4;
        if (lane % 4 == 0 && id < n) {
            const auto pair = __floats2half2_rn(v[0], v[1]);
            reinterpret_cast<__half2*>(scores)[size_t(blockIdx.y) * n + id] = pair;
        }
    }
}

// For nonnegative inputs with both scaled L2 norms <= 1.01, conversion to
// half perturbs either vector by <= 2^-11 * 1.01 + sqrt(48)*2^-24 in L2.
// Cauchy-Schwarz bounds the dot perturbation by 0.00101. Packing a
// maximum below 2 to half adds at most 2^-11. Leave another 0.00010
// per score for FP32 normalization, accumulation and tensor rounding.
// Two scores must be separated by > 0.0032 before dropping a subtile.
// Invalid input bypasses pruning. Disabled MMA yields equal bounds as well.
static __global__ void refine(const float* fv, const float* refs, const float* scores,
                              const int* unsafe, float* angles, int* indices, int n, int count, int m, int active, int parents, const int* d_active) {
    if (d_active) active = *d_active;
    int id = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (id >= n) return;
    // Inactive parent columns normally contain the same translated sentinel.
    // Compare the actual input before sharing its angle, including for callers
    // that keep arbitrary values in the inactive tail.
    if (id > active && id < parents) {
        bool equal = true;
        for (int j = threadIdx.x % 32; j < m; j += 32)
            equal &= __float_as_uint(fv[j*n + id]) == __float_as_uint(fv[j*n + active]);
        if (__all_sync(~0u, equal)) {
            if (threadIdx.x % 32 == 0) indices[id] = -2;
            return;
        }
    }
    int lane = threadIdx.x % 32, tiles = (count + 127) / 128;
    float high = 0.f;
    float local[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int t = i * 32 + lane;
        local[i] = -CUDART_INF_F;
        if (t < tiles) {
            const auto packed = reinterpret_cast<const __half2*>(scores)[size_t(t / 2) * n + id];
            local[i] = t % 2 ? __high2float(packed) : __low2float(packed);
        }
        high = fmaxf(high, local[i]);
    }
    for (int d = 16; d; d /= 2) high = fmaxf(high, __shfl_xor_sync(~0u, high, d));
    float threshold = *unsafe ? -CUDART_INF_F : high - .0032f;
    float norm = 0.f;
    for (int j = 0; j < m; ++j) {
        const float x = fv[j*n + id];
        norm = fmaf(x, x, norm);
    }
    float inv = rsqrtf(norm + 1.e-12f);
    float best = -CUDART_INF_F;
    int winner = -1;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int t = i * 32;
        unsigned mask = __ballot_sync(~0u, t + lane < tiles && !(local[i] < threshold));
        while (mask) {
            const int r = (t + __ffs(mask) - 1) * 128 + lane;
            mask &= mask - 1;
            float dot[4] = {};
            for (int j = 0; j < m; ++j) {
                float x = fv[j*n + id];
                #pragma unroll
                for (int k = 0; k < 4; ++k)
                    if (r + k*32 < count) dot[k] = fmaf(x, refs[j*count + r + k*32], dot[k]);
            }
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float score = dot[k] * inv;
                if (r + k*32 < count && score > best) {
                    best = score;
                    winner = r + k*32;
                }
            }
        }
    }
    for (int d = 16; d; d /= 2) {
        float other = __shfl_down_sync(~0u, best, d);
        int index = __shfl_down_sync(~0u, winner, d);
        if (other > best || (other == best && index >= 0 && index < winner)) {
            best = other;
            winner = index;
        }
    }
    if (!lane) {
        indices[id] = winner;
        angles[id] = best > -CUDART_INF_F ? acosf(fminf(fmaxf(best, 0.f), 1.f)) : CUDART_INF_F;
    }
}

template<int Chunks>
inline void launch(const float* fv, const float* refs, float* scores, int* scratch, float* angles,
                   int* indices, int n, int count, int m, int active, int parents, cudaStream_t stream, const int* d_active = nullptr) {
    const int queries = (n + 63) / 64 * 64;
    const int directions = (count + 255) / 256 * 256;
    auto* a = reinterpret_cast<unsigned*>(scratch);
    auto* b = a + queries * Chunks * 8;
    int* unsafe = scratch + (queries + directions) * Chunks * 8;
    CUDA_CHECK(cudaMemsetAsync(unsafe, 0, sizeof(int), stream));
    pack<Chunks,true><<<(queries+127)/128,128,0,stream>>>(fv,a,unsafe,n,queries,m);
    pack<Chunks,false><<<(directions+127)/128,128,0,stream>>>(refs,b,unsafe,count,directions,m);
    screen<Chunks><<<dim3((n+255)/256,directions/256),128,0,stream>>>(a,b,scores,n);
    refine<<<(n+3)/4,128,0,stream>>>(fv,refs,scores,unsafe,angles,indices,n,count,m,active,parents,d_active);
    CUDA_CHECK(cudaGetLastError());
}
inline size_t packed_words(int n, int count, int m) {
    const size_t tiles = (count + 255) / 256;
    return ((n + 63) / 64 * 64 + tiles * 256) * ((m + 15) / 16) * 8 + 1;
}

inline bool fits(int n, int count, int m) {
    if (m < 9 || m > 48 || n < 4096 || count < 4096 || n > 262144 || count > 32768) return false;
    size_t tiles = (count + 255) / 256;
    return packed_words(n, count, m) <= size_t(n) * tiles;
}
} // namespace cosine_screen
