#include <climits>
#include "simplex_layer.cuh"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <tuple>
#include <utility>

#include "cuda_moea/reference/nsga3_reference_generator.cuh"
#include "cuda_moea/core/cuda/cuda_globals.cuh"

// ==================================================================================== //
// Helper functions
namespace {

    template<int M>
    __global__ void simplex_directions(float* out, int h, int count) {
        const int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= count) return;
        int a = i, b = h - i;
        if constexpr (M == 3) {
            // The remaining rows have lengths t+1, t, ..., 1. Correct the
            // square-root estimate with integer tests at triangular numbers.
            const int v = count - 1 - i;
            int t = int((sqrtf(8.f * v + 1.f) - 1.f) * .5f);
            while (1LL * t * (t + 1) / 2 > v) --t;
            while (1LL * (t + 1) * (t + 2) / 2 <= v) ++t;
            a = h - t;
            b = i - int(1LL * a * (2 * h + 3 - a) / 2);
        }
        const int coord[3] = {a, b, h - a - b};
        float w[M], norm2 = 0.f;
        #pragma unroll
        for (int k = 0; k < M; ++k) {
            w[k] = __fdiv_rn(float(coord[k]), float(h));
            norm2 = __fadd_rn(norm2, __fmul_rn(w[k], w[k]));
        }
        const float norm = __fsqrt_rn(norm2);
        #pragma unroll
        for (int k = 0; k < M; ++k) out[size_t(k) * count + i] = __fdiv_rn(w[k], norm);
    }

    // Counts simplex lattice points up to the available budget. Stop before
    // an unneeded coefficient can overflow.
    long long layer_size(
        int h,       // input: scalar - simplex subdivisions
        int M,       // input: scalar - objective count
        int budget   // input: scalar - saturation threshold; return budget + 1 if exceeded
    ) {
        const long long n = static_cast<long long>(h) + M - 1;
        const int k = std::min(M - 1, h);
        long long result = 1;
        for (int i = 1; i <= k; ++i) {
            result = result * (n - k + i) / i;
            if (result > budget) return static_cast<long long>(budget) + 1;
        }
        return result;
    }

} // end anonymous namespace

std::pair<int, int> single_simplex_layer(int budget, int objectives) {
    if (objectives == 2 && budget >= 2) return {budget - 1, budget};
    if (objectives == 3 && budget >= 10) {
        const int h = int((std::sqrt(8.0 * budget + 1.0) - 3.0) * .5);
        return {h, int(1LL * (h + 1) * (h + 2) / 2)};
    }
    return {0, 0};
}

void generate_simplex_directions(float* directions, int h, int count, int objectives, cudaStream_t stream) {
    if (h <= 0 || single_simplex_layer(count, objectives) != std::make_pair(h, count))
        throw std::invalid_argument("expected a complete single-layer reference grid");
    const int blocks = (count - 1) / 256 + 1;
    if (objectives == 2) simplex_directions<2><<<blocks, 256, 0, stream>>>(directions, h, count);
    else simplex_directions<3><<<blocks, 256, 0, stream>>>(directions, h, count);
    CUDA_CHECK(cudaGetLastError());
}

// ==================================================================================== //
// Generates reference points using Das & Dennis method with two-layer approach
//
// ALGORITHM:
// 1. Primary layer (H1): Generate main reference points on unit simplex
// 2. Secondary layer (H2): Add scaled inner layer points if h1 < M for better coverage
// - Inner points are scaled by 0.5 and shifted toward centroid (1/M, ..., 1/M)
//
// Returns: pair of (transposed_points, N_ref)
// transposed_points: vector of size M * N_ref, row-major layout (M, N_ref)
// N_ref: actual number of reference points generated (combining both layers)
// Layout: each column represents one reference point, in objective-major row-major storage
// Combines an outer simplex layer with an optional half-scaled inner layer.
// return: object - host (M, N_ref) objective-major coordinates and actual point count
std::pair<std::vector<float>, int> reference_points(
    int N,  // input: scalar - approximate host reference-point budget
    int M   // input: scalar - number of objectives
) {
    if (N <= 0 || M <= 0) throw std::invalid_argument("reference points require positive budget and objective count");
    if (M == 1 || N < M) return {std::vector<float>(M, 1.0f / M), 1};

    // A positive subdivision count is possible because the first layer has M points.
    int h1 = 1;
    int N_layer1 = M;
    if (M == 2) { h1 = N - 1; N_layer1 = N; }
    for (long long count; (count = layer_size(h1 + 1, M, N)) <= N;) {
        ++h1;
        N_layer1 = static_cast<int>(count);
    }

    // Step 2: Generate primary layer points
    auto layer1_points = reference_grid::simplex_layer(h1, M, N_layer1);

    // Step 3: Determine if secondary layer is needed and feasible
    int h2 = 0;
    std::vector<float> layer2_points;
    int N_layer2 = 0;

    const int remaining = N - N_layer1;
    if (h1 < M && remaining >= M) {
        // Find largest h2 such that combined points don't exceed N
        h2 = 1;
        N_layer2 = M;
        for (long long count; (count = layer_size(h2 + 1, M, remaining)) <= remaining;) {
            ++h2;
            N_layer2 = static_cast<int>(count);
        }

        layer2_points = reference_grid::simplex_layer(h2, M, N_layer2);
        const float centroid = 1.0f / M;
        for (float& value : layer2_points) {
            value = 0.5f * (value + centroid);
        }
    }

    if (!N_layer2) return {std::move(layer1_points), N_layer1};

    // Step 4: Combine both layers into final output
    int N_ref = N_layer1 + N_layer2;
    std::vector<float> transposed(size_t(M) * N_ref, 0.0f);

    // Copy primary layer
    for (int point_idx = 0; point_idx < N_layer1; ++point_idx) {
        for (int dim_idx = 0; dim_idx < M; ++dim_idx) {
            transposed[size_t(dim_idx) * N_ref + point_idx] =
                layer1_points[size_t(dim_idx) * N_layer1 + point_idx];
        }
    }

    // Copy secondary layer (if exists)
    if (N_layer2 > 0) {
        for (int point_idx = 0; point_idx < N_layer2; ++point_idx) {
            for (int dim_idx = 0; dim_idx < M; ++dim_idx) {
                transposed[size_t(dim_idx) * N_ref + N_layer1 + point_idx] =
                    layer2_points[size_t(dim_idx) * N_layer2 + point_idx];
            }
        }
    }

    return {std::move(transposed), N_ref};
}

// ==================================================================================== //
// Generate reference points on host side with normalization
// Returns: tuple of (h_rps_trans, h_nrps_trans, N_ref)
// h_rps_trans:  (M, N_ref) - reference points in objective-major row-major storage
// h_nrps_trans: (M, N_ref) - normalized reference points in objective-major row-major storage
// N_ref: actual number of reference points generated (including both layers)
// Layout: row-major (M, N_ref), where each column represents one reference point
// Generates host simplex reference points and their L2-normalized directions.
// return: object - host (M, N_ref) raw points, unit directions, and actual point count
std::tuple<std::vector<float>, std::vector<float>, int> initialize_refpts(
    int N,  // input: scalar - approximate host reference-point budget
    int M   // input: scalar - number of objectives
) {
    // Step 1: Generate reference points in transposed layout (M, N_ref)
    // This now includes both primary and secondary layers
    auto [h_rps_trans, N_ref] = reference_points(N, M);

    // Step 2: Allocate normalized array in fp32 for computation
    std::vector<float> h_nrps_trans_fp32(size_t(M) * N_ref, 0.0f);

    // Step 3: Compute normalized reference points in fp32 (high precision)
    for (int point_idx = 0; point_idx < N_ref; ++point_idx) {
        // Calculate L2 norm in fp32
        float sum_sq = 0.0f;
        for (int dim_idx = 0; dim_idx < M; ++dim_idx) {
            float val = h_rps_trans[size_t(dim_idx) * N_ref + point_idx];
            sum_sq += val * val;
        }
        float norm = sqrtf(sum_sq);

        // Normalize in fp32
        for (int dim_idx = 0; dim_idx < M; ++dim_idx) {
            h_nrps_trans_fp32[size_t(dim_idx) * N_ref + point_idx] =
                h_rps_trans[size_t(dim_idx) * N_ref + point_idx] / norm;
        }
    }

    return std::make_tuple(std::move(h_rps_trans), std::move(h_nrps_trans_fp32), N_ref);
}

std::tuple<std::vector<float>, std::vector<float>, int>
initialize_refpts_by_partitions(
    int partitions,
    int objective_count)
{
    if (partitions <= 0 || objective_count <= 0) {
        throw std::invalid_argument(
            "Reference partitions and objective count must be positive");
    }

    const long long count64 = layer_size(partitions, objective_count, INT_MAX);
    if (count64 > INT_MAX / objective_count || partitions > INT_MAX - objective_count)
        throw std::overflow_error("Reference grid exceeds the index range");
    const int count = static_cast<int>(count64);
    auto raw = reference_grid::simplex_layer(partitions, objective_count, count);
    std::vector<float> normalized(raw.size(), 0.0f);

    for (int point = 0; point < count; ++point) {
        float norm2 = 0.0f;
        for (int objective = 0;
             objective < objective_count;
             ++objective) {
            const float value =
                raw[objective * count + point];
            norm2 += value * value;
        }
        const float inverse = 1.0f / std::sqrt(norm2);
        for (int objective = 0;
             objective < objective_count;
             ++objective) {
            normalized[objective * count + point] =
                raw[objective * count + point] * inverse;
        }
    }

    return {
        std::move(raw),
        std::move(normalized),
        count
    };
}
