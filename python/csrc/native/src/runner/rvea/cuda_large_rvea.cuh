#pragma once

#include <algorithm>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

#include "runner/rvea/cuda_rvea.cuh"
#include "cuda_moea/reference/rvea_reference_adaptation.cuh"

namespace rvea {

inline constexpr int regular_capacity_limit = 65536;

// The exact three-objective grid pays off before the other large-population
// kernels do. Stage dumps need the regular loop's intermediate arrays.
inline constexpr bool use_large_path(int n, int m, bool enable_h_save, bool enable_snapshot) {
    return !enable_h_save && !enable_snapshot &&
        (n > regular_capacity_limit || (m == 3 && n >= grid_3d_min_capacity));
}

// Population IDs, active counts and objective strides stay in int. Flattened
// decision indices and random stream positions use size_t or unsigned long long.
inline void validate_population_shape(int n, int m, int d) {
    if (n <= 0 || (n & 1) || m <= 0 || d <= 0)
        throw std::invalid_argument("RVEA requires a positive even capacity and positive M and D");
    if (n > (INT_MAX - 1024) / 2 || 2LL * n * m > INT_MAX || 1LL * m * m > INT_MAX)
        throw std::overflow_error("RVEA merged rows or fitness matrix exceed the int index range");
    if (d > INT_MAX / 2 || size_t(n) > SIZE_MAX / (2 * sizeof(float)) / size_t(d))
        throw std::overflow_error("RVEA decision matrix or bounds exceed addressable storage");
}

// Budget two fitness/CV pairs, a merged pair, both direction sets, the
// translated objectives, direction/APD work and row maps. The last stage
// reuses the translated planes. Keep separate headroom for CUB and the pools.
inline size_t resident_bytes(int n, int m, int d, bool replay) {
    validate_population_shape(n, m, d);
    const size_t decisions = size_t(d) * (replay ? 1 : 2);
    const size_t metadata = 6 * size_t(m) + 4 + 2 * size_t(std::max(m, 3)) + 12;
    const size_t bytes = (decisions + metadata + (replay ? 32 : 0)) * sizeof(float);
    if (size_t(n) > SIZE_MAX / bytes) throw std::overflow_error("RVEA allocation exceeds size_t");
    return size_t(n) * bytes;
}

// Standard evaluator, large even capacity, no intermediate binary dumps.
// Only the command-line owner opts in to consuming the initial decisions.
void run_large(cudaStreamSync& streams, cudaMemPools& pools, RNDManager& random,
               PopInitData& initial, MOEAStdTestEvaluator& evaluator, const RVEAHyperParams& hp,
               int n, int m, int iterations, int print_interval, bool consume_initial, bool replay);

} // namespace rvea
