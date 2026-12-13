#include "cuda_moea/algorithms/rvea.cuh"

#include <stdexcept>

#include "selection/association_workspace.cuh"
#include "cuda_moea/core/cuda/cuda_utils.cuh"

#include "cuda_moea/selection/rvea/kernels/angle_penalized_distance.cuh"
#include "cuda_moea/selection/rvea/kernels/elitism_selection.cuh"
#include "cuda_moea/selection/rvea/kernels/objective_translation.cuh"
#include "cuda_moea/selection/rvea/kernels/rvea_population_update.cuh"
#include "cuda_moea/selection/nsga3/kernels/association.cuh"
#include "cuda_moea/selection/nsga3/kernels/non_dominated_sort.cuh"
#include "cuda_moea/selection/rvea/kernels/reference_partition.cuh"
#include "cuda_moea/problem/dtlz/population_adapter.cuh"
#include "cuda_moea/core/context_access.cuh"

namespace cuda_moea {
namespace {

PopData make_pop(PopulationView view)
{
    PopData pop(view.size, view.dimension);
    pop.d_pop = view.variables;
    pop.d_bound = const_cast<float*>(view.bounds);
    return pop;
}

} // namespace

struct RVEAEnvironmentSelector::Impl {
    explicit Impl(RVEASelectionConfig value) : config(value) {}

    RVEASelectionConfig config;
    AlgorithmInfo info;
    CudaContext* cuda = nullptr;
    IReferenceDirectionProvider* references = nullptr;
    int active = 0;
    int frontzero_count = 0;

    DeviceBuffer<float> mixed_cv;
    DeviceBuffer<float> mixed_objectives;
    DeviceBuffer<float> translated_objectives;
    DeviceBuffer<float> zmin;
    DeviceBuffer<float> apd;
    DeviceBuffer<float> theta;
    DeviceBuffer<float> norm;
    DeviceBuffer<int> reference_index;
    DeviceBuffer<ull> sort_keys_ping;
    DeviceBuffer<ull> sort_keys_pong;
    DeviceBuffer<int> sort_index_ping;
    DeviceBuffer<int> sort_index_pong;
    DeviceBuffer<int> segment_head;
    DeviceBuffer<int> sorted_reference;
    DeviceBuffer<int> niche_rank;
    DeviceBuffer<int> winner_indices;
    DeviceBuffer<int> winner_count;
    DeviceBuffer<int> selected_indices;
    DeviceBuffer<float> partition_block_max;
    DeviceBuffer<int> partition_block_argmax;

    DeviceBuffer<int> frontzero_indices;

    void allocate()
    {
        const int n = info.population_size;
        const int mixed_n = 2 * n;
        const int m = info.objective_count;
        const auto refs = references->view();
        if (!refs.values || refs.count <= 0) {
            throw std::invalid_argument(
                "RVEA requires non-empty reference directions");
        }

        const auto pool = cuda->execution_pool();
        const auto stream = cuda->execution_stream();
        mixed_cv.allocate(mixed_n, pool, stream);
        mixed_objectives.allocate(
            static_cast<std::size_t>(m) * mixed_n, pool, stream);
        translated_objectives.allocate(
            static_cast<std::size_t>(m) * mixed_n, pool, stream);
        zmin.allocate(m, pool, stream);
        apd.allocate(mixed_n, pool, stream);
        theta.allocate(mixed_n, pool, stream);
        norm.allocate(mixed_n, pool, stream);
        reference_index.allocate(mixed_n, pool, stream);
        sort_keys_ping.allocate(mixed_n, pool, stream);
        sort_keys_pong.allocate(mixed_n, pool, stream);
        sort_index_ping.allocate(mixed_n, pool, stream);
        sort_index_pong.allocate(mixed_n, pool, stream);
        segment_head.allocate(mixed_n, pool, stream);
        sorted_reference.allocate(mixed_n, pool, stream);
        niche_rank.allocate(mixed_n, pool, stream);
        winner_indices.allocate(mixed_n, pool, stream);
        winner_count.allocate(1, pool, stream);
        selected_indices.allocate(n, pool, stream);

        if (!refs.cells && !refs.simplex_h && !detail::batch_association(mixed_n, refs.count)) {
            const auto elements = static_cast<std::size_t>((refs.count - 1) / 256 + 1) * mixed_n;
            partition_block_max.allocate(elements, pool, stream);
            partition_block_argmax.allocate(elements, pool, stream);
        }
        frontzero_indices.allocate(n, pool, stream);
        active = n;
    }
};

RVEAEnvironmentSelector::RVEAEnvironmentSelector(
    RVEASelectionConfig config)
    : impl_(std::make_unique<Impl>(config)) {}

RVEAEnvironmentSelector::~RVEAEnvironmentSelector() = default;

void RVEAEnvironmentSelector::initialize(
    const AlgorithmInfo& info,
    IReferenceDirectionProvider* references,
    CudaContext& cuda)
{
    if (!references) {
        throw std::invalid_argument(
            "RVEAEnvironmentSelector requires reference directions");
    }
    if (!(impl_->config.alpha > 0.0f)) {
        throw std::invalid_argument("RVEA alpha must be positive");
    }
    impl_->info = info;
    impl_->references = references;
    impl_->cuda = &cuda;
    impl_->allocate();
}

void RVEAEnvironmentSelector::prepare(
    ConstPopulationView,
    const GenerationContext&)
{
    // Keep the active count produced by the previous selection. Empty
    // reference-vector slots must not be reintroduced into random mating.
}

void RVEAEnvironmentSelector::select(
    ConstPopulationView parents,
    ConstPopulationView offspring,
    PopulationView next,
    const GenerationContext& context)
{
    auto& ctx = *impl_->cuda;
    auto& native = detail::ContextAccess::get(ctx);
    auto stream = ctx.execution_stream();
    auto& pool = native.pools.exec_pool;
    const int n = impl_->info.population_size;
    const int mixed_n = 2 * n;
    const int m = impl_->info.objective_count;
    const int d = impl_->info.dimension;
    const auto refs = impl_->references->view();
    if (!refs.gamma) {
        throw std::logic_error("RVEA reference directions require gamma values");
    }

    // Selection uses objective and constraint data only. Gather each surviving
    // decision row directly from its source, without a 2*N by D concatenation.
    PopData mixed_pop(mixed_n, d);
    PopData next_pop = make_pop(next);

    ctx.wait_evaluation_on_execution();
    rvea::merge_cv(
        parents.constraints,
        offspring.constraints,
        impl_->mixed_cv.data(),
        n,
        stream);
    rvea::merge_fv(
        parents.objectives,
        offspring.objectives,
        impl_->mixed_objectives.data(),
        m,
        n,
        stream);

    rvea::translate_fv(
        impl_->mixed_objectives.data(),
        impl_->translated_objectives.data(),
        impl_->zmin.data(),
        m,
        mixed_n,
        stream);

    if (refs.cells || !impl_->partition_block_max.empty()) {
        rvea::execute_partition(
            impl_->translated_objectives.data(), refs.values,
            impl_->partition_block_max.data(), impl_->partition_block_argmax.data(),
            impl_->theta.data(), impl_->reference_index.data(),
            refs.count, m, mixed_n, impl_->active, n, stream, refs.cells);
    } else {
        CUDA_CHECK(cudaMemcpyAsync(impl_->winner_count.data(), &impl_->active,
                                   sizeof(int), cudaMemcpyHostToDevice, stream));
        execute_large_association(
            impl_->translated_objectives.data(), refs.values, impl_->theta.data(),
            impl_->reference_index.data(), refs.count, m, mixed_n, refs.simplex_h, pool, stream,
            refs.inverse_scale, impl_->winner_count.data(), reinterpret_cast<int*>(impl_->apd.data()));
    }
    rvea::compute_apd(
        impl_->translated_objectives.data(),
        impl_->theta.data(),
        refs.gamma,
        impl_->reference_index.data(),
        impl_->apd.data(),
        impl_->norm.data(),
        mixed_n,
        m,
        refs.count,
        // EvoX increments gen before environmental selection, so its first
        // selection uses 1 / max_gen and its last uses max_gen / max_gen.
        context.generation + 1,
        context.max_generations,
        impl_->config.alpha,
        stream);

    const int previous_active = impl_->active;
    bool sorted = false;
    rvea::run_elitism_selection(
        impl_->reference_index.data(),
        impl_->mixed_cv.data(),
        impl_->apd.data(),
        impl_->sort_keys_ping.data(),
        impl_->sort_keys_pong.data(),
        impl_->sort_index_ping.data(),
        impl_->sort_index_pong.data(),
        impl_->segment_head.data(),
        impl_->sorted_reference.data(),
        impl_->niche_rank.data(),
        impl_->winner_indices.data(),
        impl_->winner_count.data(),
        impl_->selected_indices.data(),
        n,
        mixed_n,
        refs.count,
        impl_->active,
        pool,
        stream,
        &sorted);

    rvea::update_iter_vars(
        mixed_pop,
        impl_->mixed_cv.data(),
        impl_->mixed_objectives.data(),
        impl_->selected_indices.data(),
        next_pop,
        next.constraints,
        next.objectives,
        d,
        m,
        impl_->active,
        n,
        stream,
        parents.variables,
        offspring.variables,
        previous_active,
        sorted);

    // Python operators and snapshots identify inactive individuals by NaN
    // decisions. The native runner only exposes the live prefix.
    if (impl_->active < n) {
        const auto first = static_cast<std::size_t>(impl_->active) * d;
        const auto dead = static_cast<std::size_t>(n - impl_->active) * d;
        CUDA_CHECK(cudaMemsetAsync(next.variables + first, 0xff, dead * sizeof(float), stream));
    }

    next_pop.d_pop = nullptr;
    next_pop.d_bound = nullptr;
}

MatingStateView RVEAEnvironmentSelector::mating_state() const noexcept
{
    return {{}, {}, {}, impl_->active};
}

int RVEAEnvironmentSelector::active_count() const noexcept {
    return impl_->active;
}

DeviceSpan<const int>
RVEAEnvironmentSelector::result_indices() const noexcept
{
    return {
        impl_->frontzero_indices.data(),
        static_cast<std::size_t>(impl_->frontzero_count)
    };
}

void RVEAEnvironmentSelector::finalize(
    ConstPopulationView population,
    const GenerationContext&)
{
    auto& ctx = *impl_->cuda;
    const int active = impl_->active;
    if (active == 0) {
        impl_->frontzero_count = 0;
        return;
    }
    // Pack the live prefix into idle merge storage before ranking. The input
    // has physical stride N even when only the first active rows are alive.
    const auto stream = ctx.execution_stream();
    const auto bytes = static_cast<std::size_t>(active) * sizeof(float);
    const float* fv = population.objectives;
    if (active != population.size) {
        CUDA_CHECK(cudaMemcpy2DAsync(
            impl_->mixed_objectives.data(), bytes, fv, population.size * sizeof(float),
            bytes, population.objective_count, cudaMemcpyDeviceToDevice, stream));
        fv = impl_->mixed_objectives.data();
    }
    impl_->frontzero_count = select_spatial_front_zero(
        population.constraints, fv, impl_->reference_index.data(),
        impl_->sort_index_ping.data(), impl_->winner_count.data(),
        impl_->frontzero_indices.data(), population.objective_count, active,
        ctx.execution_pool(), stream);
}

void RVEAEnvironmentSelector::reset()
{
    impl_->active = impl_->info.population_size;
    impl_->frontzero_count = 0;
}

} // namespace cuda_moea
