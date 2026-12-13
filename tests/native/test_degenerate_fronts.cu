// A curve in three-objective space with exact duplicate rows. The four
// copies of the curve have analytically known ranks, including at the cutoff.
#include <cuda_runtime.h>
#include <iostream>
#include <stdexcept>
#include <vector>

#include "cuda_moea/selection/nsga3/kernels/non_dominated_sort.cuh"

namespace {
void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

void verify(bool concentrated, cudaStream_t stream, cudaMemPool_t pool) {
    constexpr int n = 1 << 18;
    constexpr int locations = 4096;
    constexpr int layers = 4;
    // The budget crosses into layer 1, which must be returned in full.
    constexpr int needed = n / layers + 13;
    constexpr int expected_count = 2 * (n / layers);
    std::vector<float> objectives(3 * n);
    std::vector<int> expected(n), actual(n);
    for (int i = 0; i < n; ++i) {
        // Odd multiplication permutes the row IDs of a power-of-two array.
        const unsigned row = (40503u * i) % n;
        const int layer = row % layers;
        int location = (row / layers) % locations;
        // More than 8192 exact copies in one leaf force the general index.
        if (concentrated && location < 1024) location = 0;
        const float t = float(location) / locations;
        const float shift = float(layer) / (locations * layers);
        // Different locations always trade one objective against another.
        // Only smaller layers at the same location dominate a row.
        objectives[i] = t + shift;
        objectives[n + i] = t + shift;
        objectives[2 * n + i] = 1.f - t + shift;
        expected[i] = layer <= 1 ? layer : -1;
    }

    float* data = nullptr;
    int* buffer = nullptr;
    check(cudaMallocFromPoolAsync(&data, 4 * n * sizeof(float), pool, stream));
    check(cudaMallocFromPoolAsync(&buffer, (2 * n + 1) * sizeof(int), pool, stream));
    check(cudaMemcpyAsync(data, objectives.data(), objectives.size() * sizeof(float),
                          cudaMemcpyHostToDevice, stream));
    check(cudaMemsetAsync(data + 3 * n, 0, n * sizeof(float), stream));
    const int cutoff = rank_implicit_fronts(data + 3 * n, data, buffer, buffer + n,
                                            buffer + 2 * n, 3, n, needed, pool, stream);
    int count = 0;
    check(cudaMemcpyAsync(actual.data(), buffer, n * sizeof(int), cudaMemcpyDeviceToHost, stream));
    check(cudaMemcpyAsync(&count, buffer + 2 * n, sizeof(count), cudaMemcpyDeviceToHost, stream));
    check(cudaFreeAsync(buffer, stream));
    check(cudaFreeAsync(data, stream));
    check(cudaStreamSynchronize(stream));
    if (cutoff != 1 || count != expected_count || actual != expected) {
        std::cerr << "concentrated=" << concentrated << " cutoff=" << cutoff
                  << " assigned=" << count << '\n';
        throw std::runtime_error("Incorrect rank or incomplete boundary front");
    }
}
} // namespace

int main() try {
    cudaStream_t stream;
    cudaMemPool_t pool;
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    check(cudaDeviceGetDefaultMemPool(&pool, 0));
    verify(false, stream, pool);
    verify(true, stream, pool);
    check(cudaStreamDestroy(stream));
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
