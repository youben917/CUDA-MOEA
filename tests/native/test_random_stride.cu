// Compare the fast and runtime grid-stride launchers to direct Philox addressing.
// A block of 224 threads cannot produce any of the fixed stride specializations.
#include "cuda_moea/core/cuda/cuda_random.cuh"

#include <curand_kernel.h>

#include <cstdio>
#include <stdexcept>
#include <vector>

namespace {
constexpr ull seed = 2887;
constexpr ull start = 13;

void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

struct Buffers {
    cudaStream_t stream;
    std::vector<void*> allocated;

    template<class T>
    T* make(int n) {
        T* ptr;
        check(cudaMallocAsync(&ptr, n * sizeof(T), stream));
        allocated.push_back(ptr);
        check(cudaMemsetAsync(ptr, 0xff, n * sizeof(T), stream));
        return ptr;
    }
    ~Buffers() {
        for (void* ptr : allocated) cudaFreeAsync(ptr, stream);
    }
};

__device__ float uniform(curandStatePhilox4_32_10_t& state) {
    float value = curand_uniform(&state);
    return value == 1.f ? 0.f : value;
}

__global__ void compare_draws(int n, int stride, const float* scalar, const float* bounded,
                              const int* bits, const int* integers, const float2* pairs,
                              const float2* intervals, const int2* indices, const float4* quads,
                              unsigned* errors) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    unsigned failures = 0;
    curandStatePhilox4_32_10_t state, raw;
    curand_init(seed, i % stride, start + i / stride, &state);
    raw = state;
    const float value = uniform(state);
    const unsigned word = curand(&raw);
    if (scalar[i] != value || bounded[i] != 2.f * value - 1.f) failures |= 1;
    if (bits[i] != int(word & 1) || integers[i] != int(3 + word % 17)) failures |= 2;

    curand_init(seed, (i / 2) % stride, start + 4 * ((i / 2) / stride) + 2 * (i & 1), &state);
    raw = state;
    const float a = uniform(state), b = uniform(state);
    if (pairs[i].x != a || pairs[i].y != b) failures |= 4;
    if (intervals[i].x != 2.f * a - 1.f || intervals[i].y != 2.f * b - 1.f) failures |= 8;
    const int x = 3 + curand(&raw) % 17, y = 3 + curand(&raw) % 17;
    if (indices[i].x != x || indices[i].y != y) failures |= 16;

    curand_init(seed, i % stride, start + 4 * (i / stride), &state);
    const float4 q = quads[i];
    if (q.x != uniform(state) || q.y != uniform(state) ||
        q.z != uniform(state) || q.w != uniform(state)) failures |= 32;
    if (failures) atomicOr(errors, failures);
}

void verify(int block, const cudaDeviceProp& prop, cudaStream_t stream) {
    const int stride = prop.multiProcessorCount * prop.maxThreadsPerMultiProcessor / block * block;
    // One full 4-plane group followed by an odd tail tests all boundaries.
    const int n = 4 * stride + 17;
    if (stride <= 0 || !supports_scalar_random_count(n, block) ||
        packed_float2_stride(n, block) != stride || packed_float2_stride(2 * stride, block) != 0)
        throw std::runtime_error("Incorrect random grid configuration");

    Buffers storage{stream, {}};
    auto* values = storage.make<float>(n);
    auto* bounded = storage.make<float>(n);
    auto* bits = storage.make<int>(n);
    auto* integers = storage.make<int>(n);
    auto* pairs = storage.make<float2>(n);
    auto* intervals = storage.make<float2>(n);
    auto* indices = storage.make<int2>(n);
    auto* quads = storage.make<float4>(n);
    auto* errors = storage.make<unsigned>(1);
    check(cudaMemsetAsync(errors, 0, sizeof(unsigned), stream));

    ull offsets[8] = {start, start, start, start, start, start, start, start};
    launch_random_uniform_kernel(values, n, seed, offsets[0], block, stream);
    launch_random_bounded_uniform_kernel(bounded, n, -1.f, 1.f, seed, offsets[1], block, stream);
    launch_random_boolean_kernel(bits, n, seed, offsets[2], block, stream);
    launch_random_int_kernel(integers, n, 3, 20, seed, offsets[3], block, stream);
    launch_random_float2_kernel(pairs, n, seed, offsets[4], block, stream);
    launch_random_bounded_float2_kernel(intervals, n, -1.f, 1.f, seed, offsets[5], block, stream);
    launch_random_int2_kernel(indices, n, 3, 20, seed, offsets[6], block, stream);
    launch_random_float4_kernel(quads, n, seed, offsets[7], block, stream);
    for (int i = 0; i < 8; ++i) {
        const ull expected = start + (i < 4 ? 8 : i < 7 ? 12 : 32);
        if (offsets[i] != expected) throw std::runtime_error("Incorrect Philox offset");
    }
    compare_draws<<<(n + 255) / 256, 256, 0, stream>>>(
        n, stride, values, bounded, bits, integers, pairs, intervals, indices, quads, errors);
    check(cudaGetLastError());
    unsigned mask = 0;
    check(cudaMemcpyAsync(&mask, errors, sizeof(mask), cudaMemcpyDeviceToHost, stream));
    check(cudaStreamSynchronize(stream));
    std::printf("block=%d stride=%d count=%d mismatch mask=%u\n", block, stride, n, mask);
    if (mask) throw std::runtime_error("Incorrect Philox draws");
}
} // namespace

int main() try {
    cudaDeviceProp prop;
    check(cudaGetDeviceProperties(&prop, 0));
    cudaStream_t stream;
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    verify(256, prop, stream);
    verify(224, prop, stream);
    check(cudaStreamDestroy(stream));
    return 0;
} catch (const std::exception& error) {
    std::fprintf(stderr, "%s\n", error.what());
    return 1;
}
