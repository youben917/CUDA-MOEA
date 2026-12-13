// Test the 3-D inverse-grid search against exhaustive scoring of the actual
// FP32 adapted vectors. Both the angle bits and the smallest winning ID matter.
#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <iostream>
#include <random>
#include <stdexcept>
#include <vector>

#include "cuda_moea/reference/nsga3_reference_generator.cuh"
#include "cuda_moea/reference/rvea_reference_adaptation.cuh"
#include "cuda_moea/selection/nsga3/kernels/association.cuh"

namespace {
void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

__global__ void score_all(const float* fv, const float* directions, int n, int count,
                          float* angles, int* ids) {
    const int i = blockIdx.x, lane = threadIdx.x;
    const float x = fv[i], y = fv[n + i], z = fv[2 * n + i];
    const float norm2 = fmaf(z, z, fmaf(y, y, fmaf(x, x, 0.f)));
    const float inv = rsqrtf(norm2 + 1.e-12f);
    float best = -1.f;
    int id = count;
    for (int j = lane; j < count; j += blockDim.x) {
        float dot = fmaf(x, directions[j], 0.f);
        dot = fmaf(y, directions[count + j], dot);
        dot = fmaf(z, directions[2 * count + j], dot);
        const float score = dot * inv;
        if (score > best) { best = score; id = j; }
    }
    __shared__ float scores[256];
    __shared__ int winners[256];
    scores[lane] = best;
    winners[lane] = id;
    for (int step = 128; step; step /= 2) {
        __syncthreads();
        if (lane < step && (scores[lane + step] > scores[lane] ||
            (scores[lane + step] == scores[lane] && winners[lane + step] < winners[lane]))) {
            scores[lane] = scores[lane + step];
            winners[lane] = winners[lane + step];
        }
    }
    if (lane == 0) {
        angles[i] = acosf(fminf(fmaxf(scores[0], 0.f), 1.f));
        ids[i] = winners[0];
    }
}

struct Storage {
    cudaStream_t stream;
    cudaMemPool_t pool;
    std::vector<void*> buffers;
    template<class T> T* make(size_t count) {
        T* ptr;
        check(cudaMallocFromPoolAsync(&ptr, count * sizeof(T), pool, stream));
        buffers.push_back(ptr);
        return ptr;
    }
    ~Storage() {
        for (auto ptr : buffers) cudaFreeAsync(ptr, stream);
    }
};

void verify(int h, int n, cudaStream_t stream, cudaMemPool_t pool) {
    Storage storage{stream, pool, {}};
    const int count = (h + 1) * (h + 2) / 2;
    auto* original = storage.make<float>(3 * count);
    auto* directions = storage.make<float>(3 * count);
    auto* endpoints = storage.make<float>(6);
    auto* minima = storage.make<float>(3);
    auto* maxima = storage.make<float>(3);
    auto* axis = storage.make<float4>(1);
    auto* fv = storage.make<float>(3 * n);
    auto* angles = storage.make<float>(2 * n);
    auto* indices = storage.make<int>(2 * n);
    generate_simplex_directions(original, h, count, 3, stream);
    std::mt19937 rng(917);
    std::uniform_real_distribution<float> draw(0.f, 1.f);
    std::vector<float> queries(3 * n), a(2 * n);
    std::vector<int> ids(2 * n);
    for (const std::array<float, 3>& ranges : std::vector<std::array<float, 3>>{
             {1, 1, 1}, {1, 2.001f, 1}, {1, 5, 31}, {1, 32, 2},
             {64, 2, 1}, {1, 3, 250}, {1, 4096, 4096}}) {
        float endpoints_host[6] = {0, ranges[0], 0, ranges[1], 0, ranges[2]};
        check(cudaMemcpyAsync(endpoints, endpoints_host, sizeof(endpoints_host),
                              cudaMemcpyHostToDevice, stream));
        float trigger = 0.f;
        rvea::adapt_refvecs(original, endpoints, directions, minima, maxima,
                            0, 2, .1f, trigger, 3, count, 2, 2, stream);
        rvea::prepare_adapted_grid(minima, maxima, axis, stream);
        for (int i = 0; i < n; ++i) {
            for (int k = 0; k < 3; ++k) {
                float v = draw(rng) * ((i & 1) ? ranges[k] : 1.f);
                if (i < 8) v = (i >> k) & 1;
                else if (i % 7 == 0 && k == i % 3) v = 0.f;
                else if (i % 11 == 0) v *= 1.e-8f;
                else if (i % 13 == 0 && k != i % 3) v *= 1.e-5f;
                queries[k * n + i] = v;
            }
        }
        check(cudaMemcpyAsync(fv, queries.data(), queries.size() * sizeof(float),
                              cudaMemcpyHostToDevice, stream));
        execute_large_association(fv, directions, angles, indices, count, 3, n,
                                  h, pool, stream, axis);
        score_all<<<n, 256, 0, stream>>>(fv, directions, n, count, angles + n, indices + n);
        check(cudaGetLastError());
        check(cudaMemcpyAsync(ids.data(), indices, ids.size() * sizeof(int),
                              cudaMemcpyDeviceToHost, stream));
        check(cudaMemcpyAsync(a.data(), angles, a.size() * sizeof(float),
                              cudaMemcpyDeviceToHost, stream));
        check(cudaStreamSynchronize(stream));
        for (int i = 0; i < n; ++i) {
            if (ids[i] != ids[n + i] || std::memcmp(&a[i], &a[n + i], sizeof(float))) {
                std::cerr << "h=" << h << " query=" << i << " winner=" << ids[i]
                          << " expected=" << ids[n + i] << '\n';
                throw std::runtime_error("Adapted association mismatch");
            }
        }
    }
    std::cout << count << " directions, " << 7 * n << " queries passed\n";
}
} // namespace

int main() try {
    cudaStream_t stream;
    cudaMemPool_t pool;
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    check(cudaDeviceGetDefaultMemPool(&pool, 0));
    verify(15, 2048, stream, pool);
    verify(180, 4096, stream, pool);
    verify(722, 1024, stream, pool);
    verify(2046, 256, stream, pool);
    verify(8190, 64, stream, pool);
    check(cudaStreamSynchronize(stream));
    check(cudaStreamDestroy(stream));
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
