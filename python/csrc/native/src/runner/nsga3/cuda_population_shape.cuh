#pragma once

#include <algorithm>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include "cuda_moea/problem/dtlz/evaluation_workspace.cuh"

namespace nsga3 {

// DTLZ constraints refresh from fitness alone. CSDP reads the parent
// decisions themselves and needs logical rows to remain contiguous.
inline bool use_indexed_parents(int n, int d, MOPType problem) {
    if (n > 65536) return d > 2 && problem != CSDP;
    return n >= 4096 && d >= 128 && problem < C1_DTLZ1;
}

// IDs, CUB item counts and front labels remain int. Include the padding
// added by the largest fixed-size row tiles before division. The objective
// kernels still have some int row-stride products. Genes have a wider path.
inline void validate_population_shape(int n, int m, int d) {
    if (n <= 0 || n % 2 || m <= 0 || d <= 0)
        throw std::invalid_argument("NSGA-III requires a positive even N and positive M and D");
    if (n > (INT_MAX - 1024) / 2 || 2LL * n * m > INT_MAX || 1LL * m * m > INT_MAX)
        throw std::overflow_error("NSGA-III merged rows or objective matrix exceed 32-bit index range");
    if (d > INT_MAX / 2 || size_t(n) > SIZE_MAX / (2 * sizeof(float)) / size_t(d))
        throw std::overflow_error("NSGA-III decision matrix or bounds exceed addressable storage");
}

// The last padded Philox pass must also fit in the narrow loop index.
inline bool wide_genes(size_t count) {
    return count > (size_t{1} << 30);
}

// Mandatory resident buffers plus the larger of the replay slab and the
// two merged sort-key arrays. Exclude temporary CUB, library workspaces,
// allocation granularity and the data-dependent cutoff-front length.
inline size_t resident_bytes(int n, int m, int d, int matrices, int strip) {
    const size_t decisions = size_t(matrices) * d * sizeof(float);
    const size_t fitness = 2 * (size_t(m) + 1) * sizeof(float);
    // Large runs share tournament/sort scratch and reuse winners for
    // selected IDs unless replay needs the winners until reconstruction.
    const size_t indices = (n > 65536 ? 1 + 2 + 1 + int(strip > 0) : 7) * sizeof(int);
    const size_t mixed = fitness + 2 * sizeof(int);
    const size_t stage = std::max(mixed + 4 * sizeof(uint64_t), size_t(strip) * sizeof(float));
    const size_t bytes_per_row = decisions + fitness + indices + stage;
    if (size_t(n) > SIZE_MAX / bytes_per_row) throw std::overflow_error("NSGA-III storage exceeds size_t");
    return size_t(n) * bytes_per_row;
}

}  // namespace nsga3
