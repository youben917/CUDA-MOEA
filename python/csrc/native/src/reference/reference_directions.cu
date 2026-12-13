#include "cuda_moea/reference/reference_direction_provider.cuh"

#include <algorithm>
#include <cmath>
#include <math_constants.h>
#include <stdexcept>
#include <utility>

#include "cuda_moea/reference/nsga3_reference_generator.cuh"
#include "cuda_moea/reference/rvea_reference_adaptation.cuh"
#include "cuda_moea/reference/rvea_reference_generator.cuh"
#include "cuda_moea/selection/rvea/kernels/angle_penalized_distance.cuh"
#include "cuda_moea/core/cuda/cuda_utils.cuh"
#include "cuda_moea/core/cuda/cuda_reference_index.cuh"

namespace cuda_moea {

detail::ReferenceCells::~ReferenceCells()
{
    if (cells_) cudaFreeAsync(cells_, stream_);
}

void detail::ReferenceCells::create(
    const float* refs, int count, int objectives, CudaContext& cuda)
{
    if (cells_) CUDA_CHECK(cudaFreeAsync(cells_, stream_));
    stream_ = cuda.execution_stream();
    cells_ = nullptr;
    cells_ = reference_index::create(
        refs, count, objectives, cuda.execution_pool(), stream_);
}

void detail::ReferenceCells::rebuild(
    const float* refs, int count, int objectives, cudaStream_t stream)
{
    if (cells_) reference_index::rebuild(cells_, refs, count, objectives, stream);
}

namespace {

// For large reference sets, keep one warp per query and stream the candidates
// instead of storing count * ceil(count / 256) partial maxima. Each dot product
// retains the same FP32 FMA order and self-exclusion as the tiled kernel.
__global__ void streaming_gamma(
    const float* refs, float* gamma, int m, int count)
{
    const int query = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (query >= count) return;
    const int lane = threadIdx.x % 32;
    float best = -CUDART_INF_F;
    for (int j = lane; j < count; j += 32) {
        if (j == query) continue;
        float dot = 0;
        for (int k = 0; k < m; ++k) {
            const auto* row = refs + static_cast<std::size_t>(k) * count;
            dot = fmaf(row[query], row[j], dot);
        }
        best = fmaxf(best, dot);
    }
    for (int step = 16; step; step /= 2)
        best = fmaxf(best, __shfl_down_sync(0xffffffffu, best, step));
    if (lane == 0) gamma[query] = acosf(fminf(1.f, fmaxf(0.f, best)));
}

void update_gamma(const float* directions, float* tiles, float* gamma,
                  int objectives, int count, cudaStream_t stream)
{
    if (tiles) {
        rvea::compute_gamma(directions, tiles, gamma, objectives, count, stream);
    } else {
        streaming_gamma<<<(count + 7) / 8, 256, 0, stream>>>(
            directions, gamma, objectives, count);
        CUDA_CHECK(cudaGetLastError());
    }
}

} // namespace


DasDennisDirections::DasDennisDirections(DasDennisConfig config)
    : config_(config)
{
    if (config_.partitions < 0) {
        throw std::invalid_argument(
            "Das-Dennis partitions cannot be negative");
    }
}

void DasDennisDirections::initialize(
    int requested_count,
    int objective_count,
    CudaContext& cuda)
{
    simplex_h_ = 0;
    if (!config_.partitions && objective_count == 3 && requested_count >= 16384) {
        const auto [h, count] = single_simplex_layer(requested_count, objective_count);
        simplex_h_ = h;
        count_ = count;
        objective_count_ = objective_count;
        directions_.allocate(static_cast<std::size_t>(count) * objective_count,
                             cuda.execution_pool(), cuda.execution_stream());
        generate_simplex_directions(directions_.data(), h, count, objective_count,
                                    cuda.execution_stream());
        return;
    }
    auto generated = config_.partitions > 0
        ? initialize_refpts_by_partitions(
              config_.partitions,
              objective_count)
        : initialize_refpts(requested_count, objective_count);
    auto& [raw, normalized, count] = generated;
    (void)raw;
    objective_count_ = objective_count;
    count_ = count;
    directions_.allocate(
        normalized.size(),
        cuda.execution_pool(),
        cuda.execution_stream());
    CUDA_CHECK(cudaMemcpyAsync(
        directions_.data(),
        normalized.data(),
        normalized.size() * sizeof(float),
        cudaMemcpyHostToDevice,
        cuda.execution_stream()));
    cells_.create(directions_.data(), count_, objective_count_, cuda);
}

ReferenceDirectionView DasDennisDirections::view() noexcept {
    return {
        directions_.data(),
        directions_.data(),
        nullptr,
        objective_count_,
        count_,
        simplex_h_ ? nullptr : cells_.data(),
        simplex_h_
    };
}

AdaptiveRVEADirections::AdaptiveRVEADirections(
    AdaptiveDirectionConfig config)
    : config_(config) {}

void AdaptiveRVEADirections::initialize(
    int requested_count,
    int objective_count,
    CudaContext& cuda)
{
    if (!(config_.frequency > 0.0f && config_.frequency <= 1.0f)) {
        throw std::invalid_argument(
            "RVEA reference adaptation frequency must be in (0, 1]");
    }

    auto [raw, normalized, count] =
        rvea::initialize_refpts(requested_count, objective_count);
    (void)raw;
    simplex_h_ = 0;
    adapted_ = false;
    // Keep the provider's original FP32 directions and gamma values.
    // A complete outer layer uses the same row order as the CUDA lattice.
    if (objective_count == 3 && requested_count >= rvea::grid_3d_min_capacity) {
        const auto layer = single_simplex_layer(requested_count, objective_count);
        if (layer.second == count) simplex_h_ = layer.first;
    }
    objective_count_ = objective_count;
    count_ = count;
    directions_.allocate(
        normalized.size(),
        cuda.execution_pool(),
        cuda.execution_stream());
    initial_directions_.allocate(
        normalized.size(),
        cuda.execution_pool(),
        cuda.execution_stream());
    zmin_.allocate(
        objective_count,
        cuda.execution_pool(),
        cuda.execution_stream());
    zmax_.allocate(
        objective_count,
        cuda.execution_pool(),
        cuda.execution_stream());
    const int gamma_tiles = (count_ + 255) / 256;
    gamma_block_max_.allocate(
        count_ <= 32768 ? static_cast<std::size_t>(gamma_tiles) * count_ : 0,
        cuda.execution_pool(),
        cuda.execution_stream());
    gamma_.allocate(
        count_, cuda.execution_pool(), cuda.execution_stream());

    const std::size_t bytes = normalized.size() * sizeof(float);
    CUDA_CHECK(cudaMemcpyAsync(
        directions_.data(),
        normalized.data(),
        bytes,
        cudaMemcpyHostToDevice,
        cuda.execution_stream()));
    CUDA_CHECK(cudaMemcpyAsync(
        initial_directions_.data(),
        normalized.data(),
        bytes,
        cudaMemcpyHostToDevice,
        cuda.execution_stream()));
    update_gamma(
        directions_.data(), gamma_block_max_.data(), gamma_.data(),
        objective_count_, count_, cuda.execution_stream());
    if (simplex_h_) {
        inverse_scale_.allocate(1, cuda.execution_pool(), cuda.execution_stream());
    } else {
        cells_.create(directions_.data(), count_, objective_count_, cuda);
    }
}

ReferenceDirectionView AdaptiveRVEADirections::view() noexcept {
    return {
        directions_.data(),
        initial_directions_.data(),
        gamma_.data(),
        objective_count_,
        count_,
        simplex_h_ ? nullptr : cells_.data(),
        simplex_h_,
        adapted_ ? inverse_scale_.data() : nullptr
    };
}

void AdaptiveRVEADirections::update(
    ConstPopulationView population,
    int active_count,
    const GenerationContext& context,
    cudaStream_t stream)
{
    const int update_interval = std::max(
        1, static_cast<int>(std::lround(config_.frequency * context.max_generations)));
    const int completed_generation = context.generation + 1;
    if (completed_generation % update_interval != 0) return;

    float immediate_trigger = 0.0f;
    rvea::adapt_refvecs(
        initial_directions_.data(),
        population.objectives,
        directions_.data(),
        zmin_.data(),
        zmax_.data(),
        context.generation,
        context.max_generations,
        1.0f,
        immediate_trigger,
        objective_count_,
        count_,
        active_count,
        population.size,
        stream);
    if (simplex_h_) {
        rvea::prepare_adapted_grid(zmin_.data(), zmax_.data(), inverse_scale_.data(), stream);
        adapted_ = true;
    } else {
        cells_.rebuild(directions_.data(), count_, objective_count_, stream);
    }
    update_gamma(
        directions_.data(), gamma_block_max_.data(), gamma_.data(),
        objective_count_, count_, stream);
}

void AdaptiveRVEADirections::reset(cudaStream_t stream)
{
    if (!directions_.empty() && !initial_directions_.empty()) {
        CUDA_CHECK(cudaMemcpyAsync(
            directions_.data(),
            initial_directions_.data(),
            directions_.size() * sizeof(float),
            cudaMemcpyDeviceToDevice,
            stream));
    }
    adapted_ = false;
    if (!simplex_h_) cells_.rebuild(directions_.data(), count_, objective_count_, stream);
    if (!gamma_.empty()) {
        update_gamma(
            directions_.data(), gamma_block_max_.data(), gamma_.data(),
            objective_count_, count_, stream);
    }
}

UserDefinedDirections::UserDefinedDirections(
    std::vector<float> objective_major_values,
    int objective_count,
    bool normalize)
    : host_values_(std::move(objective_major_values)),
      objective_count_(objective_count),
      normalize_(normalize)
{
    if (objective_count_ <= 0 ||
        host_values_.empty() ||
        host_values_.size() % objective_count_ != 0) {
        throw std::invalid_argument(
            "User directions must have shape (objective_count, count)");
    }
    count_ = static_cast<int>(host_values_.size() / objective_count_);
}

void UserDefinedDirections::initialize(
    int,
    int objective_count,
    CudaContext& cuda)
{
    if (objective_count != objective_count_) {
        throw std::invalid_argument(
            "User direction objective count does not match the problem");
    }

    if (normalize_) {
        for (int k = 0; k < count_; ++k) {
            float norm2 = 0.0f;
            for (int m = 0; m < objective_count_; ++m) {
                const float value = host_values_[m * count_ + k];
                norm2 += value * value;
            }
            if (norm2 <= 0.0f) {
                throw std::invalid_argument(
                    "Reference directions must be non-zero");
            }
            const float inverse = 1.0f / std::sqrt(norm2);
            for (int m = 0; m < objective_count_; ++m) {
                host_values_[m * count_ + k] *= inverse;
            }
        }
    }

    directions_.allocate(
        host_values_.size(),
        cuda.execution_pool(),
        cuda.execution_stream());
    CUDA_CHECK(cudaMemcpyAsync(
        directions_.data(),
        host_values_.data(),
        host_values_.size() * sizeof(float),
        cudaMemcpyHostToDevice,
        cuda.execution_stream()));
}

ReferenceDirectionView UserDefinedDirections::view() noexcept {
    return {
        directions_.data(),
        directions_.data(),
        nullptr,
        objective_count_,
        count_
    };
}

} // namespace cuda_moea
