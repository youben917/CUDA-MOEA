// Check cutoff semantics, not just the size of the first front. Triples
// of (group, layer, copy) have analytic ranks even after shuffling.
#include "cuda_moea/selection/nsga3/kernels/non_dominated_sort.cuh"

#include <algorithm>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

namespace {
using nsga3::merge_front_index;
static_assert(merge_front_index(2, 16384, false) == FrontIndex::Hierarchical);
static_assert(merge_front_index(2, 16384, true) == FrontIndex::Owim);
static_assert(merge_front_index(2, 16386, true) == FrontIndex::Hierarchical);
static_assert(merge_front_index(3, 65536, false) == FrontIndex::Owim);
static_assert(merge_front_index(3, 131072, false) == FrontIndex::Hierarchical);
static_assert(merge_front_index(3, 131072, true) == FrontIndex::Owim);
static_assert(merge_front_index(3, 131074, true) == FrontIndex::Hierarchical);

void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

void verify(int m, int n, cudaStream_t stream, cudaMemPool_t pool) {
    constexpr int groups = 1021;
    const int feasible = n - n % (groups * 4);
    std::vector<int> ids(n), expected(n), ranks(n);
    std::iota(ids.begin(), ids.end(), 0);
    std::shuffle(ids.begin(), ids.end(), std::mt19937(3857));
    std::vector<float> input(size_t(m + 1) * n);
    for (int i = 0; i < n; ++i) {
        const int group = ids[i] % groups;
        const int layer = ids[i] / groups % 4;
        for (int k = 0; k < m; ++k)
            input[k * n + i] = float(k == m - 1 ? -8 * group : group);
        // Only the middle axis distinguishes copies of a location.
        // This axis is outside the 16-axis projection for m=17 and 37.
        if (m == 2) input[n + i] += float(layer);
        else input[(m / 2) * n + i] = layer ? float(layer) : (i % 2 ? -0.f : 0.f);
        expected[i] = layer;
        if (ids[i] >= feasible) {
            input[m * n + i] = float(1 + ids[i] % 2);
            expected[i] = 4 + ids[i] % 2;
        }
    }
    float* data = nullptr;
    int* buffer = nullptr;
    check(cudaMallocFromPoolAsync(&data, input.size() * sizeof(float), pool, stream));
    check(cudaMallocFromPoolAsync(&buffer, (2 * n + 1) * sizeof(int), pool, stream));
    check(cudaMemcpyAsync(data, input.data(), input.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
    auto sorted = expected;
    std::sort(sorted.begin(), sorted.end());
    for (int needed : {1, n / 2 + 1, n}) {
        const int last = sorted[needed - 1];
        const int total = int(std::upper_bound(sorted.begin(), sorted.end(), last) - sorted.begin());
        const int cutoff = rank_implicit_fronts(data + m * n, data, buffer, buffer + n,
            buffer + 2 * n, m, n, needed, pool, stream, FrontIndex::Owim);
        int count = 0;
        check(cudaMemcpyAsync(&count, buffer + 2 * n, sizeof(int), cudaMemcpyDeviceToHost, stream));
        check(cudaMemcpyAsync(ranks.data(), buffer, n * sizeof(int), cudaMemcpyDeviceToHost, stream));
        check(cudaStreamSynchronize(stream));
        if (count != total || cutoff != last) throw std::runtime_error("Incorrect cutoff or count");
        for (int i = 0; i < n; ++i) {
            if (ranks[i] != (expected[i] > last ? -1 : expected[i])) {
                std::cerr << "M=" << m << " rows=" << n << " needed=" << needed << " index=" << i << '\n';
                throw std::runtime_error("Incorrect OWIM rank");
            }
        }
    }
    check(cudaFreeAsync(buffer, stream));
    check(cudaFreeAsync(data, stream));
}
} // namespace

int main() try {
    cudaStream_t stream;
    cudaMemPool_t pool;
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    check(cudaDeviceGetDefaultMemPool(&pool, 0));
    for (int m : {2, 3, 4, 9, 16, 17, 37}) verify(m, 65536 + (m % 3), stream, pool);
    verify(3, 16384, stream, pool);
    verify(17, 32769, stream, pool);
    check(cudaStreamDestroy(stream));
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
