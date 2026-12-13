#include "runner/run_trace.cuh"
#include "cuda_large_rvea.cuh"

#include <iostream>
#include <utility>
#include "cuda_moea/core/cuda/cuda_random.cuh"
#include "cuda_moea/core/cuda/cuda_reference_index.cuh"
#include "cuda_moea/selection/nsga3/kernels/dynamic_workspace.cuh"
#include "runner/warmup.cuh"
#include "cuda_moea/core/cuda/time_utils.h"

#include "runner/cuda_gather_survivors.cuh"
#include "../nsga3/cuda_fused_variation.cuh"
#include "../nsga3/cuda_paired_rows.cuh"
#include "../nsga3/cuda_xover_mut.cuh"
#include "cuda_mating_selection.cuh"
#include "cuda_moea/selection/rvea/kernels/rvea_population_update.cuh"
#include "cuda_moea/reference/nsga3_reference_generator.cuh"
#include "cuda_moea/selection/nsga3/kernels/non_dominated_sort.cuh"
#include "cuda_moea/selection/rvea/kernels/front_zero.cuh"
#include "cuda_moea/selection/nsga3/kernels/association.cuh"
#include "cuda_moea/reference/rvea_reference_generator.cuh"
#include "cuda_moea/selection/rvea/kernels/objective_translation.cuh"
#include "cuda_moea/selection/rvea/kernels/reference_partition.cuh"
#include "cuda_moea/selection/rvea/kernels/angle_penalized_distance.cuh"
#include "cuda_moea/selection/rvea/kernels/elitism_selection.cuh"
#include "cuda_moea/reference/rvea_reference_adaptation.cuh"

namespace {

// A full permutation places all survivors first, then the unused slots.
// The last n entries are safe destinations for the next n children even
// if the active parent prefix shrank or grew at this generation.
__global__ void permute_slots(const int* current, const int* permutation, int* next, int rows) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < rows) next[i] = current[permutation[i]];
}

template<class T>
T* allocate(size_t count, cudaMemPool_t pool, cudaStream_t stream) {
    T* storage;
    CUDA_CHECK(cudaMallocFromPoolAsync(&storage, count * sizeof(T), pool, stream));
    return storage;
}

// Keep the original layer construction for arbitrary objective counts.
int initialize_layer(float*& original, int& h, int n, int m, cudaMemPool_t pool, cudaStream_t stream) {
    const auto layer = single_simplex_layer(n, m);
    h = layer.first;
    if (h) {
        original = allocate<float>(size_t(layer.second) * m, pool, stream);
        generate_simplex_directions(original, h, layer.second, m, stream);
        return layer.second;
    }
    auto [points, directions, count] = rvea::initialize_refpts(n, m);
    if (count > n) throw std::invalid_argument("reference layer exceeds RVEA capacity");
    original = allocate<float>(directions.size(), pool, stream);
    CUDA_CHECK(cudaMemcpyAsync(original, directions.data(), directions.size() * sizeof(float),
                               cudaMemcpyHostToDevice, stream));
    return count;
}

} // namespace

void rvea::run_large(cudaStreamSync& streams, cudaMemPools& pools, RNDManager& random,
                     PopInitData& initial, MOEAStdTestEvaluator& evaluator, const RVEAHyperParams& hp,
                     int n, int m, int iterations, int print_interval, bool consume_initial, bool replay) {
    const int d = initial.D, rows = 2 * n;
    const size_t genes = size_t(n) * d;
    const int cross_stride = packed_float2_stride(genes / 2, 256);
    const int mut_stride = packed_float2_stride(genes, 128);
    if ((replay || genes > (size_t{1} << 30)) && (!cross_stride || !mut_stride))
        throw std::invalid_argument("wide or replay RVEA variation needs packed Philox");
    const bool fused = evaluator.d_auxdata.mop_type == DTLZ2 && d == 500 && m == 3 && cross_stride && mut_stride;
    const bool mapped_replay = replay && d == 500 && n <= (1 << 25) &&
        cross_stride == gpu::models::rtx6000pro::MAX_THREADS &&
        mut_stride == gpu::models::rtx6000pro::MAX_THREADS;

    streams.sync_with_all_streams(0);
    const auto stream = streams.exec_stream;
    const auto pool = pools.exec_pool;
    PopData parents(n, d), children(n, d), selection(n, d);
    if (consume_initial) {
        parents = std::move(static_cast<PopData&>(initial));
    } else {
        parents.mallocfrompool(pool, stream);
        CUDA_CHECK(cudaMemcpyAsync(parents.d_pop, initial.d_pop, genes * sizeof(float),
                                   cudaMemcpyDeviceToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(parents.d_bound, initial.d_bound, size_t(2) * d * sizeof(float),
                                   cudaMemcpyDeviceToDevice, stream));
    }
    const auto eval = streams.fcal_stream;
    float* cv = allocate<float>(n, pools.fcal_pool, eval);
    float* fv = allocate<float>(size_t(n) * m, pools.fcal_pool, eval);
    float* offcv = allocate<float>(n, pools.fcal_pool, eval);
    float* offfv = allocate<float>(size_t(n) * m, pools.fcal_pool, eval);
    if (fused) CUDA_CHECK(cudaMemsetAsync(offcv, 0, n * sizeof(float), eval));
    evaluator.set_iteration_context(-1, iterations);
    evaluator.evaluate(streams, parents, cv, fv);

    int h;
    float* original;
    const int count = initialize_layer(original, h, n, m, pool, stream);
    std::cout << "N_ref = " << count << std::endl;
    float* refs = allocate<float>(size_t(count) * m, pool, stream);
    CUDA_CHECK(cudaMemcpyAsync(refs, original, size_t(count) * m * sizeof(float), cudaMemcpyDeviceToDevice, stream));
    int* cells = m == 3 ? nullptr : reference_index::create(refs, count, m, pool, stream);
    float4* scale = m == 3 ? allocate<float4>(1, pool, stream) : nullptr;
    const float4* adapted = nullptr;
    float* minima = allocate<float>(m, pool, stream);
    float* maxima = allocate<float>(m, pool, stream);
    if (!replay) children.mallocfrompool_pop(pool, stream);
    survivor_gather::RowMap map;
    map.paired = fused && !replay;
    if (!replay || mapped_replay) survivor_gather::initialize(map, map.paired ? rows : n, pool, stream);

    float2* cross = cross_stride ? nullptr : allocate<float2>(genes / 2, pool, stream);
    int* signs = cross_stride ? nullptr : allocate<int>(genes / 2, pool, stream);
    float2* mutation = mut_stride ? nullptr : allocate<float2>(genes, pool, stream);
    int* mating = allocate<int>(n, pool, stream);
    int* counts = allocate<int>(2, pool, stream);
    int *active = counts, *next = counts + 1;
    CUDA_CHECK(cudaMemcpyAsync(active, &n, sizeof(int), cudaMemcpyHostToDevice, stream));

    float* mixcv = allocate<float>(rows, pool, stream);
    float* mixfv = allocate<float>(size_t(rows) * m, pool, stream);
    float* translated = allocate<float>(size_t(rows) * std::max(m, 3), pool, stream);
    float* theta = allocate<float>(rows, pool, stream);
    float* apd = allocate<float>(rows, pool, stream);
    int* indices = allocate<int>(rows, pool, stream);
    // Each generation reads translated fitness for the last time in APD.
    // Winner keys and compaction scratch then expire before decision replay.
    auto* selected = reinterpret_cast<int*>(theta);
    auto* winners = reinterpret_cast<ull*>(translated);
    auto* scratch = reinterpret_cast<int*>(winners + count + 1);

    const ull seed = random.get_seed();
    ull& offset = random.get_offset_ref();
    float trigger = 0.f;
    Timer total_timer;
    nsga_iteration_start_output("rvea");
    streams.wait_fcalstream_done_and_execute(streams.exec_stream);
    runner::RunTrace trace(iterations, stream);
    for (int iter = 0; iter < iterations; ++iter) {
        const bool last = iter + 1 == iterations;
        run_random_mating(seed, offset, parents, mating, selection, d, n, n, stream, active);
        survivor_gather::resolve(map.storage ? &map : nullptr, mating, n, stream);
        nsga3::OffspringReplay plan{};
        plan.n = n;
        plan.d = d;
        plan.pool = pool;
        plan.winners = mating;
        plan.active = next;
        plan.slots = map.paired ? map.current : nullptr;
        plan.workspace = reinterpret_cast<int*>(translated);
        plan.spare = reinterpret_cast<int*>(apd);
        plan.row_map = mapped_replay ? &map : nullptr;
        plan.materialize = last;
        if (fused) {
            plan.reserve(hp, iter, iterations, seed, offset);
            nsga3::launch_fused_dtlz2(plan, parents.d_pop, parents.d_bound, children.d_pop, offfv, stream);
        } else if (replay) {
            plan.evaluate(streams, evaluator, hp, parents, offcv, offfv, iter, iterations, seed, offset);
        } else {
            nsga3::run_xover_and_mut(streams, seed, offset, parents, parents.d_bound, cross, signs, mutation,
                children, hp.xover_eta_init, hp.xover_eta_end, hp.mut_eta_init, hp.mut_eta_end, hp.mut_prob,
                iter, iterations, d, n, false, mating);
            evaluator.set_iteration_context(iter, iterations);
            evaluator.evaluate(streams, children, offcv, offfv);
            streams.wait_fcalstream_done_and_execute(streams.exec_stream);
        }

        merge_cv(cv, offcv, mixcv, n, stream);
        merge_fv(fv, offfv, mixfv, m, n, stream);
        translate_fv(mixfv, translated, minima, m, rows, stream);
        if (cells) {
            execute_partition(translated, refs, nullptr, nullptr, theta, indices, count, m, rows,
                              n, n, stream, cells, active);
        } else {
            execute_large_association(translated, refs, theta, indices, count, m, rows,
                                      m == 3 ? h : 0, pool, stream, adapted, active, reinterpret_cast<int*>(apd));
        }
        compute_apd(translated, theta, indices, apd, nullptr, rows, m, count, iter, iterations, hp.alpha, stream);
        select_active_prefix(indices, mixcv, apd, winners, scratch, selected, next, n, count, stream, map.paired);
        gather_active_fitness(mixcv, mixfv, selected, cv, fv, n, m, next, stream);
        if (replay) {
            plan.gather(parents.d_pop, parents.d_bound, selected, stream);
        } else if (map.paired) {
            permute_slots<<<(rows + 255) / 256, 256, 0, stream>>>(map.current, selected, map.next, rows);
            CUDA_CHECK(cudaGetLastError());
            std::swap(map.current, map.next);
            if (last) survivor_gather::materialize_paired(map, parents.d_pop, children.d_pop, n,
                                                          reinterpret_cast<int*>(apd), stream, next);
        } else {
            survivor_gather::replace(map, parents.d_pop, children.d_pop, selected, n, d, next, stream);
            if (last) {
                survivor_gather::launch(parents.d_pop, nullptr, map.current, children.d_pop,
                                        n, n, n, d, stream, next, next);
                std::swap(parents.d_pop, children.d_pop);
            }
        }

        const float previous_trigger = trigger;
        adapt_refvecs(original, fv, refs, minima, maxima, iter, iterations, hp.fr, trigger,
                      m, count, n, n, stream, next);
        if (!last && trigger != previous_trigger) {
            if (cells) reference_index::rebuild(cells, refs, count, m, stream);
            if (scale) {
                prepare_adapted_grid(minima, maxima, scale, stream);
                adapted = scale;
            }
        }
        std::swap(active, next);
        trace.mark(iter + 1);
        if (last || (iter + 1) % print_interval == 0)
            std::cout << "Iteration " << iter + 1 << " is done." << std::endl;
    }

    // Return the expired decision slots, reference layers and APD work to
    // the execution pool before the spatial query requests any temporary
    // storage. theta still owns the output IDs.
    for (auto* p : {children.d_pop, original, refs, minima, maxima, translated, apd})
        if (p) CUDA_CHECK(cudaFreeAsync(p, stream));
    for (auto* p : {map.storage, cells, signs, indices})
        if (p) CUDA_CHECK(cudaFreeAsync(p, stream));
    if (cross) CUDA_CHECK(cudaFreeAsync(cross, stream));
    if (mutation) CUDA_CHECK(cudaFreeAsync(mutation, stream));
    if (scale) CUDA_CHECK(cudaFreeAsync(scale, stream));

    int live;
    CUDA_CHECK(cudaMemcpyAsync(&live, active, sizeof(int), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    if (live <= 0 || live > n) throw std::runtime_error("invalid RVEA survivor count");
    int front;
    if (n <= regular_capacity_limit) {
        // Read the live prefix at its original stride. Reuse mating for
        // incoming flags and avoid packing columns or building a spatial index.
        extract_ndsort_frontzero(cv, fv, nullptr, mating, selected, front, live, m, n, pool, stream);
    } else {
        // Pack only current columns. The spatial ranker reuses the expired
        // merged CV, mating IDs and active counts for the first complete front.
        CUDA_CHECK(cudaMemcpy2DAsync(mixfv, live * sizeof(float), fv, n * sizeof(float),
                                    live * sizeof(float), m, cudaMemcpyDeviceToDevice, stream));
        front = select_spatial_front_zero(cv, mixfv, reinterpret_cast<int*>(mixcv), mating,
                                          counts, selected, m, live, pool, stream);
    }
    std::cout << "Front-zero count: " << front << " / " << live << std::endl;
    const double elapsed = total_timer.elapsed_ms();
    trace.save(fv, cv, n, m, live, count);
    std::cout << "\n=== RVEA Timing Summary ===\nPopulation size: " << n
              << "\nTotal iterations: " << iterations << std::fixed << std::setprecision(3)
              << "\nTotal time: " << elapsed / 1000.0 << " s\nAverage time per iteration: "
              << elapsed / iterations << " ms\n";

    for (auto* p : {parents.d_pop, parents.d_bound, cv, fv, offcv, offfv, mixcv, mixfv, theta})
        CUDA_CHECK(cudaFreeAsync(p, stream));
    CUDA_CHECK(cudaFreeAsync(mating, stream));
    CUDA_CHECK(cudaFreeAsync(counts, stream));

}
