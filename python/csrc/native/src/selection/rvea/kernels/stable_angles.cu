#include "cuda_moea/selection/rvea/kernels/stable_angles.cuh"

#include "cuda_moea/core/cuda/cuda_globals.cuh"

#include <math_constants.h>
#include <cstddef>

namespace {
constexpr int kCachedObjectives = 8;

// Caches normalized components for small dimensions and streams them otherwise.
template<bool Cache>
struct NormalizedColumn {
    const float* column;
    int stride;
    double square = 0.;
    double inverse = 1.;
    double unit[Cache ? kCachedObjectives : 1];

    __device__ NormalizedColumn(
        const float* matrix, int index, int columns, int objectives
    ) : column(matrix + index), stride(columns) {
        for (int objective = 0; objective < objectives; ++objective) {
            const double value = column[static_cast<std::size_t>(objective) * stride];
            if (!isfinite(value)) {
                square = CUDART_NAN;
                return;
            }
            if constexpr (Cache) unit[objective] = value;
            square = fma(value, value, square);
        }
        if (square > 0.) {
            inverse = 1. / sqrt(square);
            if constexpr (Cache) {
                for (int objective = 0; objective < objectives; ++objective) unit[objective] *= inverse;
            }
        }
    }

    __device__ double operator[](int objective) const {
        if constexpr (Cache) return unit[objective];
        return __dmul_rn(column[static_cast<std::size_t>(objective) * stride], inverse);
    }
};

// Evaluates tan(angle/2)^2 without subtracting a rounded cosine from one.
// return: scalar - nonnegative half-angle ratio; infinity for opposite directions
template<bool Cache>
__device__ double half_angle_ratio(
    const NormalizedColumn<Cache>& a,  // input: (M,) - normalized first vector
    const NormalizedColumn<Cache>& b,  // input: (M,) - normalized second vector
    int M                              // input: scalar - objective count
) {
    double difference_square = 0.;
    double sum_square = 0.;
    for (int objective = 0; objective < M; ++objective) {
        const double value_a = a[objective];
        const double value_b = b[objective];
        const double difference = value_a - value_b;
        const double sum = value_a + value_b;
        difference_square = fma(difference, difference, difference_square);
        sum_square = fma(sum, sum, sum_square);
    }
    return sum_square > 0. ? difference_square / sum_square : CUDART_INF;
}

// Associates each fitness column independently; winner publication has no cross-thread races.
template<bool Cache>
__global__ void stable_association_kernel(
    const float* translated,  // input: (M, columns) - translated fitness
    const float* references,  // input: (M, reference_count) - reference directions
    float* theta,              // output: (columns,) - assigned angles in radians
    int* indices,              // output: (columns,) - deterministic reference indices
    int M,                     // input: scalar - objective count
    int columns,               // input: scalar - number of fitness columns
    int reference_count        // input: scalar - number of reference columns
) {
    const int lane = blockIdx.x * blockDim.x + threadIdx.x;
    if (lane >= columns) return;
    const NormalizedColumn<Cache> fitness(translated, lane, columns, M);
    if (!isfinite(fitness.square)) {
        indices[lane] = -1;
        theta[lane] = CUDART_INF_F;
        return;
    }
    if (fitness.square == 0.) {
        indices[lane] = 0;
        theta[lane] = 0.f;
        return;
    }
    int best = -1;
    double minimum = CUDART_INF;
    for (int ref = 0; ref < reference_count; ++ref) {
        const NormalizedColumn<Cache> direction(references, ref, reference_count, M);
        if (!(direction.square > 0.) || !isfinite(direction.square)) continue;
        const double ratio = half_angle_ratio(fitness, direction, M);
        if (best < 0 || ratio < minimum) { minimum = ratio; best = ref; }
    }
    indices[lane] = best;
    theta[lane] = best >= 0 ? static_cast<float>(2. * atan2(sqrt(minimum), 1.)) : CUDART_INF_F;
}

// Finds the smallest stable half-angle ratio to another reference.
template<bool Cache>
__global__ void stable_gamma_kernel(
    const float* references,  // input: (M, reference_count) - reference directions
    float* gamma,              // output: (reference_count,) - nearest-reference angle
    int M,                     // input: scalar - objective count
    int reference_count        // input: scalar - number of reference columns
) {
    const int query = blockIdx.x * blockDim.x + threadIdx.x;
    if (query >= reference_count) return;
    const NormalizedColumn<Cache> direction(references, query, reference_count, M);
    if (!(direction.square > 0.) || !isfinite(direction.square)) { gamma[query] = CUDART_PI_F; return; }
    double minimum = CUDART_INF;
    bool neighbor = false;
    for (int ref = 0; ref < reference_count; ++ref) {
        if (ref == query) continue;
        const NormalizedColumn<Cache> candidate(references, ref, reference_count, M);
        if (!(candidate.square > 0.) || !isfinite(candidate.square)) continue;
        minimum = fmin(minimum, half_angle_ratio(direction, candidate, M));
        neighbor = true;
    }
    gamma[query] = neighbor ? static_cast<float>(2. * atan2(sqrt(minimum), 1.)) : CUDART_PI_F;
}
} // namespace

// Computes stable nearest-reference separation without temporary arrays or host synchronization.
void rvea::compute_gamma_stable(
    const float* d_reference,  // input: (M, reference_count) - reference directions
    float* d_gamma,             // output: (reference_count,) - nearest-reference angles
    int M,                      // input: scalar - positive objective count
    int reference_count,        // input: scalar - reference count
    cudaStream_t stream         // input: scalar - ordered execution stream
) {
    if (reference_count <= 0) return;
    if (M < 1) {
        printf("ERROR (stable gamma): Invalid objective count M = %d\n", M);
        return;
    }
    constexpr int block_size = 128;
    const int blocks = (reference_count - 1) / block_size + 1;
    if (M <= kCachedObjectives) {
        stable_gamma_kernel<true><<<blocks, block_size, 0, stream>>>(d_reference, d_gamma, M, reference_count);
    } else {
        stable_gamma_kernel<false><<<blocks, block_size, 0, stream>>>(d_reference, d_gamma, M, reference_count);
    }
    CUDA_CHECK(cudaGetLastError());
}

// Associates every fitness column using stable half-angle comparisons and deterministic ties.
void rvea::associate_stable(
    const float* d_translated,  // input: (M, columns) - translated fitness
    const float* d_reference,   // input: (M, reference_count) - reference directions
    float* d_theta,             // output: (columns,) - nearest-reference angles
    int* d_indices,             // output: (columns,) - assigned reference indices
    int M,                      // input: scalar - positive objective count
    int columns,                // input: scalar - fitness count
    int reference_count,        // input: scalar - reference count
    cudaStream_t stream         // input: scalar - ordered execution stream
) {
    if (columns <= 0 || reference_count <= 0) return;
    if (M < 1) {
        printf("ERROR (stable association): Invalid objective count M = %d\n", M);
        return;
    }
    constexpr int block_size = 128;
    const int blocks = (columns - 1) / block_size + 1;
    if (M <= kCachedObjectives) {
        stable_association_kernel<true><<<blocks, block_size, 0, stream>>>(
            d_translated, d_reference, d_theta, d_indices, M, columns, reference_count);
    } else {
        stable_association_kernel<false><<<blocks, block_size, 0, stream>>>(
            d_translated, d_reference, d_theta, d_indices, M, columns, reference_count);
    }
    CUDA_CHECK(cudaGetLastError());
}
