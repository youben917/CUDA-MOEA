#include "simplex_layer.cuh"
#include "cuda_moea/reference/rvea_reference_generator.cuh"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <utility>

// ==================================================================================== //
// Helper functions
namespace {

    constexpr long long kMaxCount = std::numeric_limits<int>::max();

    // Counts simplex points, saturating above the largest representable budget.
    long long layer_size(
        int divisions,  // input: scalar - positive simplex subdivision count
        int M           // input: scalar - objective count
    ) {
        const long long n = static_cast<long long>(divisions) + M - 1;
        const int k = std::min(M - 1, divisions);
        long long result = 1;
        for (int i = 1; i <= k; ++i) {
            result = result * (n - k + i) / i;
            if (result > kMaxCount) return kMaxCount + 1;
        }
        return result;
    }

    struct LayerPlan {
        int outer_divisions;
        int outer_count;
        int inner_divisions;
        int inner_count;
        long long next_budget;
    };

    // Selects the two simplex layers and the first budget that would change the selection.
    LayerPlan plan_layers(
        int budget,  // input: scalar - approximate reference budget
        int M        // input: scalar - objective count of at least two
    ) {
        budget = std::max(budget, M);
        if (M == 2) return {budget - 1, budget, 0, 0, static_cast<long long>(budget) + 1};

        LayerPlan plan{1, M, 0, 0, 0};
        long long next_outer = layer_size(2, M);
        while (next_outer <= budget) {
            ++plan.outer_divisions;
            plan.outer_count = static_cast<int>(next_outer);
            next_outer = layer_size(plan.outer_divisions + 1, M);
        }
        plan.next_budget = next_outer;

        if (plan.outer_divisions < M) {
            const int remaining = budget - plan.outer_count;
            long long next_inner = M;
            while (next_inner <= remaining) {
                ++plan.inner_divisions;
                plan.inner_count = static_cast<int>(next_inner);
                next_inner = layer_size(plan.inner_divisions + 1, M);
            }
            plan.next_budget = std::min(next_outer, plan.outer_count + next_inner);
        }
        return plan;
    }

    // Advances to the next layer boundary while the generated point count is odd.
    int compute_even_n_ref_from_approx(
        int N_approx,  // input: scalar - approximate budget used to admit simplex layers
        int M          // input: scalar - number of objectives
    ) {
        for (long long budget = N_approx; budget <= kMaxCount;) {
            const auto plan = plan_layers(static_cast<int>(budget), M);
            const int count = plan.outer_count + plan.inner_count;
            if ((count & 1) == 0) return count;
            budget = plan.next_budget;
        }
        throw std::overflow_error("no even RVEA reference count fits in int");
    }

    // Combines an outer simplex layer with an optional half-scaled inner layer.
    // return: object - host (M, N_ref) objective-major coordinates and actual point count
    std::pair<std::vector<float>, int> reference_points(
        int N,  // input: scalar - approximate host reference-point budget
        int M   // input: scalar - number of objectives
    ) {
        if (M == 1) return {{1.f}, 1};
        const LayerPlan plan = plan_layers(N, M);
        auto outer = reference_grid::simplex_layer(plan.outer_divisions, M, plan.outer_count);
        if (plan.inner_count == 0) return {std::move(outer), plan.outer_count};

        const auto inner = reference_grid::simplex_layer(plan.inner_divisions, M, plan.inner_count);
        const int N_ref = plan.outer_count + plan.inner_count;
        const float centroid = 1.f / M;
        std::vector<float> transposed(static_cast<std::size_t>(M) * N_ref);
        for (int m = 0; m < M; ++m) {
            auto output_row = transposed.data() + static_cast<std::size_t>(m) * N_ref;
            const auto outer_row = outer.data() + static_cast<std::size_t>(m) * plan.outer_count;
            const auto inner_row = inner.data() + static_cast<std::size_t>(m) * plan.inner_count;
            std::copy_n(outer_row, plan.outer_count, output_row);
            for (int i = 0; i < plan.inner_count; ++i) {
                output_row[plan.outer_count + i] = 0.5f * (inner_row[i] + centroid);
            }
        }

        return {std::move(transposed), N_ref};
    }

    // Normalizes objective-major reference columns using the selected accumulation type.
    template<typename Norm>
    std::vector<float> normalize_columns(
        const std::vector<float>& points,  // input: (M, count) - nonzero reference columns
        int M,                            // input: scalar - objective count
        int count                         // input: scalar - reference count
    ) {
        std::vector<float> normalized(points.size());
        for (int point = 0; point < count; ++point) {
            Norm norm_sq = 0;
            for (int m = 0; m < M; ++m) {
                const Norm value = points[static_cast<std::size_t>(m) * count + point];
                norm_sq += value * value;
            }
            const Norm norm = std::sqrt(norm_sq);
            for (int m = 0; m < M; ++m) {
                const auto index = static_cast<std::size_t>(m) * count + point;
                normalized[index] = static_cast<float>(points[index] / norm);
            }
        }
        return normalized;
    }

} // end anonymous namespace

// Computes an even population count using the two-layer simplex construction.
int rvea::compute_N_ref(
    int N_approx,  // input: scalar - approximate budget used to admit simplex layers
    int M          // input: scalar - number of objectives
) {
    if (N_approx <= 0 || M <= 0) throw std::invalid_argument("RVEA requires positive budget and objective count");
    // A singleton reference still needs a pair of individuals for crossover.
    if (M == 1) return 2;
    return compute_even_n_ref_from_approx(N_approx, M);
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
std::tuple<std::vector<float>, std::vector<float>, int> rvea::initialize_refpts(
    int N,  // input: scalar - approximate host reference-point budget
    int M   // input: scalar - number of objectives
) {
    if (N <= 0 || M <= 0) throw std::invalid_argument("RVEA requires positive budget and objective count");
    auto [points, count] = reference_points(N, M);
    auto normalized = M <= 8 ? normalize_columns<float>(points, M, count)
                             : normalize_columns<double>(points, M, count);
    return {std::move(points), std::move(normalized), count};
}

// Floors simplex components before L2 normalization.
// return: object - host (M, N_ref) floored points, normalized directions, and actual count
std::tuple<std::vector<float>, std::vector<float>, int> rvea::initialize_refpts(
    int budget,             // input: scalar - approximate reference budget, raised to M
    int M,                  // input: scalar - positive objective count
    float component_floor   // input: scalar - finite nonnegative raw-component floor
) {
    if (M <= 0 || !std::isfinite(component_floor) || component_floor < 0.f) {
        throw std::invalid_argument("reference points require M > 0 and a finite nonnegative floor");
    }
    if (M == 1) {
        const float raw = std::max(1.f, component_floor);
        return {{raw}, {1.f}, 1};
    }
    auto [points, count] = reference_points(budget, M);
    for (float& value : points) value = std::max(value, component_floor);
    auto normalized = normalize_columns<double>(points, M, count);
    return {std::move(points), std::move(normalized), count};
}
