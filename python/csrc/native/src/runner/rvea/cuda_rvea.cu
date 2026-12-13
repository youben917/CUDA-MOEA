#include "runner/run_trace.cuh"
#include "runner/cuda_gather_survivors.cuh"
#include <typeinfo>
#include "cuda_moea/core/cuda/cuda_random.cuh"
#include "cuda_moea/core/cuda/cuda_reference_index.cuh"
#include "cuda_moea/core/cuda/cuda_reference_lattice.cuh"
#include "cuda_moea/core/cuda/time_utils.h"

#include "runner/rvea/cuda_rvea.cuh"
#include "cuda_large_rvea.cuh"

#include "cuda_moea/selection/nsga3/kernels/dynamic_workspace.cuh"
#include "runner/warmup.cuh"

#include "cuda_mating_selection.cuh"
#include "cuda_moea/selection/rvea/kernels/rvea_population_update.cuh"
#include "cuda_xover_mut.cuh"

#include "cuda_moea/reference/rvea_reference_generator.cuh"
#include "cuda_moea/selection/rvea/kernels/front_zero.cuh"

#include "cuda_moea/selection/rvea/kernels/objective_translation.cuh"
#include "cuda_moea/selection/rvea/kernels/reference_partition.cuh"
#include "cuda_moea/core/cuda/cuda_cosine_screen.cuh"
#include "cuda_moea/selection/rvea/kernels/angle_penalized_distance.cuh"
#include "cuda_moea/selection/rvea/kernels/elitism_selection.cuh"
#include "cuda_moea/reference/rvea_reference_adaptation.cuh"
// ================================================================================================================================================== //
// Waits for evaluation, selects parents, and queues annealed SBX and polynomial mutation.
void rvea::run_ga_operators(
    cudaStreamSync         cuda_streams,         // input: object - borrowed execution/evaluation streams and dependency events
    ull                    rnd_seed,             // input: scalar - random seed; reproducibility also depends on offset and launch policy
    ull&                   glb_rnd_offset,       // update: scalar - host random offset advanced by each launcher under its documented policy
    const RVEAHyperParams& hp,                   // input: object - algorithm hyperparameters; variation and sorting read the relevant fields
    PopData&               d_pop,                // input: object - parent device decisions (N, D) and borrowed bounds; metadata is unchanged
    PopData&               d_selpop,             // buffer: object - optional selected decisions (N, D); a null data pointer selects indexed SBX
    int*                   d_rand_idx,           // buffer: (N,) - device random parent indices in [0, N_active)
    float2*                d_xover_uniform_cco,  // buffer: (N / 2, D) - device float2 random pairs in [0, 1), one vector per crossed gene
    int*                   d_xover_bool_cco,     // buffer: (N / 2, D) - device integer sign bits, each zero or one
    float2*                d_mut_uniform,        // buffer: (N, D) - device float2 pairs for mutation decision and polynomial displacement
    PopData&               d_off,                // output: object - allocated offspring decisions (N, D); bounds and metadata unchanged
    int                    n_iter,               // input: scalar - zero-based generation index; annealing clamps n_iter / N_iter to [0, 1]
    int                    N_iter,               // input: scalar - positive total generation budget used as the annealing denominator
    int                    D,                    // input: scalar - positive scalar decision-variable count and physical decision-row stride
    int                    N,                    // input: scalar - positive even population capacity; merged arrays use N_mix = 2 * N
    int                    N_active,             // input: scalar - live parent prefix length within capacity N; selection replaces it with retained winner count
    bool                   print_time,           // input: scalar - compatibility timing flag; this implementation prints its final timing summary regardless
    bool                   enable_h_save,  // input: scalar - enables binary host snapshots at implemented capture points
    const int* d_active,  // optional device live prefix length, overrides N_active
    survivor_gather::RowMap* row_map  // optional in-place storage for sorted survivors
)
{
    cudaStream_t& exec_stream = cuda_streams.exec_stream;
    cuda_streams.wait_fcalstream_done_and_execute(exec_stream);

    // make mating pair randomly
    rvea::run_random_mating(rnd_seed, glb_rnd_offset, d_pop, d_rand_idx, d_selpop, D, N, N_active, exec_stream, d_active);
    // run sbx crossover and polynomial mutation
    survivor_gather::resolve(row_map, d_rand_idx, N, exec_stream);
    rvea::run_xover_and_mut(
        cuda_streams, rnd_seed, glb_rnd_offset,
        d_selpop.d_pop ? d_selpop : d_pop, d_pop.d_bound,
        d_xover_uniform_cco, d_xover_bool_cco, d_mut_uniform,
        d_off,
        hp.xover_eta_init, hp.xover_eta_end,
        hp.mut_eta_init, hp.mut_eta_end, hp.mut_prob,
        n_iter, N_iter, D, N,
        enable_h_save, d_selpop.d_pop ? nullptr : d_rand_idx);
}
// =============================================================================================================================================== //
// Merges populations, partitions by reference direction, selects APD/CV winners, gathers active parents, and adapts references.
void rvea::run_environmental_selection(
    cudaStreamSync cuda_streams,        // input: object - borrowed execution/evaluation streams and dependency events
    cudaMemPools&  cuda_mempools,       // input: object - borrowed evaluation and execution allocation pools
    PopData&       d_pop,               // update: object - parent device decisions (N, D) and borrowed bounds; metadata is unchanged
    PopData&       d_off,               // input: object - allocated offspring decisions (N, D); bounds and metadata unchanged
    float*         d_cv,                // update: (N,) - device parent raw constraint violations
    float*         d_offcv,             // input: (N,) - device offspring raw constraint violations
    float*         d_fv,                // update: (M, N) - device parent objectives with physical row stride N
    float*         d_offfv,             // input: (M, N) - device offspring objectives with physical stride N
    PopData&       d_mixpop,            // buffer: object - allocated merged decisions (2 * N, D); parent rows precede offspring
    float*         d_mixcv,             // buffer: (2 * N,) - device merged raw constraint violations
    float*         d_mixfv,             // buffer: (M, 2 * N) - device merged objectives with physical stride 2 * N
    float*         d_translated_mixfv,  // buffer: (M, 2 * N) - device objective-major values after subtracting the merged ideal point
    float*         d_apd,               // buffer: (2 * N,) - device angle-penalized distance; current path omits gamma normalization
    float*         d_theta,             // buffer: (2 * N,) - device angle to the maximum-cosine reference direction in radians
    float*         d_norm,              // buffer: (2 * N,) - device L2 norm of each translated objective vector
    int*           d_refvec_idx,        // buffer: (2 * N,) - device assigned reference index; inactive parent slots are invalidated
    ull*           d_sort_keys_ping,    // buffer: (2 * N,) - device primary constrained reference/APD radix-sort keys
    ull*           d_sort_keys_pong,    // buffer: (2 * N,) - device alternate constrained radix-sort keys
    int*           d_sort_idx_ping,     // buffer: (2 * N,) - device primary merged-row permutation
    int*           d_sort_idx_pong,     // buffer: (2 * N,) - device alternate merged-row permutation
    int*           d_seg_head_idx,      // buffer: (2 * N,) - device segment heads propagated across sorted reference niches
    int*           d_sorted_rpts_idx,   // buffer: (2 * N,) - device reference IDs aligned with the sorted candidates
    int*           d_niche_rank,        // buffer: (2 * N,) - device rank within each sorted reference niche
    int*           d_winner_gidx,       // buffer: (2 * N,) - device niche-winner merged-row indices; count determines valid prefix
    int*           d_winner_count,      // buffer: (1,) - device number of niche winners before population-capacity truncation
    int*           d_newpop_gidx,       // buffer: (N,) - device selected merged-row indices; only first N_active are valid and sorted
    float*         d_part_blkx_max,     // buffer: (ceil(N_ref / 256), 2 * N) - device partial maximum cosine by reference tile and individual
    int*           d_part_blkx_amax,    // buffer: (ceil(N_ref / 256), 2 * N) - device reference argmax for each partial cosine
    float*         d_nrps,              // update: (M, N_ref) - objective-major device normalized reference directions, adapted at scheduled triggers
    float*         d_nrps_init,         // input: (M, N_ref) - immutable device initial reference directions used for adaptation
    float*         d_zmin,              // buffer: (M,) - device ideal point from objective translation or active-prefix adaptation
    float*         d_zmax,              // buffer: (M,) - device active-prefix maximum objectives for adaptation
    int            n_iter,              // input: scalar - zero-based generation index; annealing clamps n_iter / N_iter to [0, 1]
    int            N_iter,              // input: scalar - positive total generation budget used as the annealing denominator
    float          alpha,               // input: scalar - exponent on iteration progress in the APD angular penalty
    float          fr,                  // input: scalar - reference-adaptation progress interval ratio; caller supplies a positive usable interval
    float&         next_fr_trigger,     // update: scalar - next normalized-progress adaptation threshold, advanced when adaptation executes
    int            N_ref,               // input: scalar - number of normalized reference directions
    int            D,                   // input: scalar - positive scalar decision-variable count and physical decision-row stride
    int            M,                   // input: scalar - positive objective count
    int            N,                   // input: scalar - positive even population capacity; merged arrays use N_mix = 2 * N
    int&           N_active,            // update: scalar - live parent prefix length within capacity N; selection replaces it with retained winner count
    bool           enable_h_save,
    int* reference_cells,
    PopData* next_parent,  // optional destination for double-buffered survivor decisions
    const int* d_active,  // optional device live prefix length, overrides N_active
    survivor_gather::RowMap* row_map  // optional in-place storage for sorted survivors
)
{
    cudaStream_t&  exec_stream = cuda_streams.exec_stream;
    cudaMemPool_t& exec_pool   = cuda_mempools.exec_pool;

    const int N_mix = 2 * N;

    // sync: evaluator wrote d_offfv/d_offcv on fcal_stream; merge reads them on exec_stream
    cuda_streams.wait_fcalstream_done_and_execute(exec_stream);

    if (!next_parent && !row_map) rvea::merge_pop(d_pop, d_off, d_mixpop, D, N, exec_stream);
    rvea::merge_cv(d_cv, d_offcv, d_mixcv,     N, exec_stream);
    rvea::merge_fv(d_fv, d_offfv, d_mixfv,  M, N, exec_stream);

    // translate fitness value with zmin (ideal points/vectors)
    rvea::translate_fv(d_mixfv, d_translated_mixfv, d_zmin, M, N_mix, exec_stream);

    // assign each invdividual to one subspace corresponding to one specified reference vector
    rvea::execute_partition(
        d_translated_mixfv, d_nrps,
        d_part_blkx_max, d_part_blkx_amax,
        d_theta, d_refvec_idx,
        N_ref, M, N_mix,
        N_active, N,
        exec_stream, reference_cells, d_active);

    // compute_apd(
    //     d_translated_mixfv, d_theta, d_gamma, d_refvec_idx,
    //     d_apd, d_norm,
    //     N_mix, M, N_ref,
    //     n_iter, N_iter, alpha,
    //     exec_stream);

    // compute angle-penalized distance (balance between convergence and divercity)
    rvea::compute_apd(
        d_translated_mixfv, d_theta, d_refvec_idx,
        d_apd, d_norm,
        N_mix, M, N_ref,
        n_iter, N_iter, alpha,
        exec_stream);
    // run elitism selection (active population size <= N_ref)
    const int previous_active = N_active;
    bool sorted = d_active != nullptr;
    if (d_active) {
        rvea::select_active_prefix(
            d_refvec_idx, d_mixcv, d_apd, d_sort_keys_ping, d_sort_idx_ping,
            d_newpop_gidx, d_winner_count, N, N_ref, exec_stream);
    } else {
        rvea::run_elitism_selection(
            d_refvec_idx, d_mixcv, d_apd,
            d_sort_keys_ping, d_sort_keys_pong,
            d_sort_idx_ping, d_sort_idx_pong,
            d_seg_head_idx, d_sorted_rpts_idx, d_niche_rank,
            d_winner_gidx, d_winner_count, d_newpop_gidx,
            N, N_mix, N_ref,
            N_active,
            exec_pool,
            exec_stream, &sorted
        );
    }
    // update pop, cv and fv
    rvea::update_iter_vars(
        d_mixpop, d_mixcv, d_mixfv,
        d_newpop_gidx,
        next_parent ? *next_parent : d_pop, d_cv, d_fv,
        D, M, N_active, N,
        exec_stream, next_parent ? d_pop.d_pop : nullptr, d_off.d_pop, previous_active, sorted,
        d_active, d_active ? d_winner_count : nullptr, row_map);

    if (next_parent) std::swap(d_pop.d_pop, next_parent->d_pop);
    if (row_map && n_iter + 1 == N_iter) {
        survivor_gather::materialize(*row_map, d_pop.d_pop, d_off.d_pop, N, D, exec_stream);
    }

    // update refernnce vectors adaptively
    // adapt_refvecs(d_nrps_init, d_fv, d_nrps, d_zmin, d_zmax, n_iter, N_iter, fr, next_fr_trigger, d_gamma_blkx_max, d_gamma, M, N_ref, N_active, N, exec_stream);
    const float previous_trigger = next_fr_trigger;
    rvea::adapt_refvecs(d_nrps_init, d_fv, d_nrps, d_zmin, d_zmax, n_iter, N_iter, fr, next_fr_trigger, M, N_ref, N_active, N, exec_stream,
        d_active ? d_winner_count : nullptr);
    if (reference_cells && next_fr_trigger != previous_trigger) {
        reference_index::rebuild(reference_cells, d_nrps, N_ref, M, exec_stream);
    }

    saveDeviceArrayToBin<float>("h_mixcv", d_mixcv, N_mix, enable_h_save, exec_stream);
    saveDeviceArrayToBin<float>("h_apd", d_apd, N_mix, enable_h_save, exec_stream);
    saveDeviceArrayToBin<int>("h_newpop_gidx", d_newpop_gidx, N, enable_h_save, exec_stream);
    // Save final results at last iteration
    if (n_iter == N_iter - 1) {
        saveDeviceArrayToBin<float>("h_pop_final", d_pop.d_pop, static_cast<size_t>(N) * D, enable_h_save, exec_stream);
        saveDeviceArrayToBin<float>("h_fv_final", d_fv, static_cast<size_t>(M) * N, enable_h_save, exec_stream);
        saveDeviceArrayToBin<float>("h_cv_final", d_cv, N, enable_h_save, exec_stream);
    }
}
// =============================================================================================================================================== //
// Runs active-prefix mating, offspring evaluation, and reference-vector environmental selection.
void rvea_iterator(
    IMOPEvaluator&          evaluator,            // update: object - borrowed problem evaluator; iteration state and evaluation workspace may change
    const RVEAHyperParams&  hp,                   // input: object - algorithm hyperparameters; variation and sorting read the relevant fields
    cudaStreamSync          cuda_streams,         // input: object - borrowed execution/evaluation streams and dependency events
    cudaMemPools&           cuda_mempools,        // input: object - borrowed evaluation and execution allocation pools
    ull                     rnd_seed,             // input: scalar - random seed; reproducibility also depends on offset and launch policy
    ull&                    glb_rnd_offset,       // update: scalar - host random offset advanced by each launcher under its documented policy
    PopData&                d_pop,                // update: object - parent device decisions (N, D) and borrowed bounds; metadata is unchanged
    PopData&                d_selpop,             // buffer: object - optional selected decisions (N, D); a null data pointer selects indexed SBX
    int*                    d_rand_idx,           // buffer: (N,) - device random parent indices in [0, N_active)
    float2*                 d_xover_uniform_cco,  // buffer: (N / 2, D) - device float2 random pairs in [0, 1), one vector per crossed gene
    int*                    d_xover_bool_cco,     // buffer: (N / 2, D) - device integer sign bits, each zero or one
    float2*                 d_mut_uniform,        // buffer: (N, D) - device float2 pairs for mutation decision and polynomial displacement
    PopData&                d_off,                // output: object - allocated offspring decisions (N, D); bounds and metadata unchanged
    float*                  d_cv,                 // update: (N,) - device parent raw constraint violations
    float*                  d_offcv,              // output: (N,) - device offspring raw constraint violations
    float*                  d_fv,                 // update: (M, N) - device parent objectives with physical row stride N
    float*                  d_offfv,              // output: (M, N) - device offspring objectives with physical stride N
    PopData&                d_mixpop,             // buffer: object - allocated merged decisions (2 * N, D); parent rows precede offspring
    float*                  d_mixcv,              // buffer: (2 * N,) - device merged raw constraint violations
    float*                  d_mixfv,              // buffer: (M, 2 * N) - device merged objectives with physical stride 2 * N
    float*                  d_translated_mixfv,   // buffer: (M, 2 * N) - device objective-major values after subtracting the merged ideal point
    float*                  d_apd,                // buffer: (2 * N,) - device angle-penalized distance; current path omits gamma normalization
    float*                  d_theta,              // buffer: (2 * N,) - device angle to the maximum-cosine reference direction in radians
    float*                  d_norm,               // buffer: (2 * N,) - device L2 norm of each translated objective vector
    int*                    d_refvec_idx,         // buffer: (2 * N,) - device assigned reference index; inactive parent slots are invalidated
    ull*                    d_sort_keys_ping,     // buffer: (2 * N,) - device primary constrained reference/APD radix-sort keys
    ull*                    d_sort_keys_pong,     // buffer: (2 * N,) - device alternate constrained radix-sort keys
    int*                    d_sort_idx_ping,      // buffer: (2 * N,) - device primary merged-row permutation
    int*                    d_sort_idx_pong,      // buffer: (2 * N,) - device alternate merged-row permutation
    int*                    d_seg_head_idx,       // buffer: (2 * N,) - device segment heads propagated across sorted reference niches
    int*                    d_sorted_rpts_idx,    // buffer: (2 * N,) - device reference IDs aligned with the sorted candidates
    int*                    d_niche_rank,         // buffer: (2 * N,) - device rank within each sorted reference niche
    int*                    d_winner_gidx,        // buffer: (2 * N,) - device niche-winner merged-row indices; count determines valid prefix
    int*                    d_winner_count,       // buffer: (1,) - device number of niche winners before population-capacity truncation
    int*                    d_newpop_gidx,        // buffer: (N,) - device selected merged-row indices; only first N_active are valid and sorted
    float*                  d_part_blkx_max,      // buffer: (ceil(N_ref / 256), 2 * N) - device partial maximum cosine by reference tile and individual
    int*                    d_part_blkx_amax,     // buffer: (ceil(N_ref / 256), 2 * N) - device reference argmax for each partial cosine
    float*                  d_nrps,               // update: (M, N_ref) - objective-major device normalized reference directions, adapted at scheduled triggers
    float*                  d_nrps_init,          // input: (M, N_ref) - immutable device initial reference directions used for adaptation
    float*                  d_zmin,               // buffer: (M,) - device ideal point from objective translation or active-prefix adaptation
    float*                  d_zmax,               // buffer: (M,) - device active-prefix maximum objectives for adaptation
    int                     n_iter,               // input: scalar - zero-based generation index; annealing clamps n_iter / N_iter to [0, 1]
    int                     N_iter,               // input: scalar - positive total generation budget used as the annealing denominator
    float                   alpha,                // input: scalar - exponent on iteration progress in the APD angular penalty
    float                   fr,                   // input: scalar - reference-adaptation progress interval ratio; caller supplies a positive usable interval
    float&                  next_fr_trigger,      // update: scalar - next normalized-progress adaptation threshold, advanced when adaptation executes
    int                     N_ref,                // input: scalar - number of normalized reference directions
    int                     D,                    // input: scalar - positive scalar decision-variable count and physical decision-row stride
    int                     M,                    // input: scalar - positive objective count
    int                     N,                    // input: scalar - positive even population capacity; merged arrays use N_mix = 2 * N
    int&                    N_active,             // update: scalar - live parent prefix length within capacity N; selection replaces it with retained winner count
    bool                    print_time,           // input: scalar - compatibility timing flag; this implementation prints its final timing summary regardless
    bool                    enable_h_save,
    int* reference_cells,
    PopData* next_parent,  // optional destination for double-buffered survivor decisions
    const int* d_active,  // optional device live prefix length, overrides N_active
    survivor_gather::RowMap* row_map  // optional in-place storage for sorted survivors
)
{
    rvea::run_ga_operators(
        cuda_streams,
        rnd_seed,
        glb_rnd_offset,
        hp,
        d_pop,
        d_selpop,
        d_rand_idx,
        d_xover_uniform_cco,
        d_xover_bool_cco,
        d_mut_uniform,
        d_off,
        n_iter,
        N_iter,
        D,
        N,
        N_active,
        print_time,
        enable_h_save, d_active, row_map);

    evaluator.set_iteration_context(n_iter, N_iter);
    evaluator.evaluate(cuda_streams, d_off, d_offcv, d_offfv);
    saveDeviceArrayToBin<float>("h_offfv", d_offfv, static_cast<size_t>(M) * N, enable_h_save, cuda_streams.fcal_stream);

    rvea::run_environmental_selection(
        cuda_streams,
        cuda_mempools,
        d_pop,
        d_off,
        d_cv,
        d_offcv,
        d_fv,
        d_offfv,
        d_mixpop,
        d_mixcv,
        d_mixfv,
        d_translated_mixfv,
        d_apd,
        d_theta,
        d_norm,
        d_refvec_idx,
        d_sort_keys_ping,
        d_sort_keys_pong,
        d_sort_idx_ping,
        d_sort_idx_pong,
        d_seg_head_idx,
        d_sorted_rpts_idx,
        d_niche_rank,
        d_winner_gidx,
        d_winner_count,
        d_newpop_gidx,
        d_part_blkx_max,
        d_part_blkx_amax,
        d_nrps,
        d_nrps_init,
        // d_gamma,
        d_zmin,
        d_zmax,
        n_iter,
        N_iter,
        alpha,
        fr,
        next_fr_trigger,
        N_ref,
        D,
        M,
        N,
        N_active,
        enable_h_save, reference_cells, next_parent, d_active, row_map);

}
// =============================================================================================================================================== //
// Runs RVEA on the initial population, extracts its active front zero, releases working arrays, and destroys streams.
void cuda_rvea(
    cudaStreamSync&         cuda_streams,    // update: object - caller stream/event bundle, synchronized and destroyed before return
    cudaMemPools&           cuda_mempools,   // input: object - borrowed evaluation and execution allocation pools
    RNDManager&             rnd_mgr,         // update: object - borrowed seed and host random offset manager
    PopInitData&            d_pop_init,      // input: object - initial decisions (N, D) and bounds (2 * D,); copied unless consume_initial
    IMOPEvaluator&          evaluator,       // update: object - borrowed problem evaluator; iteration state and evaluation workspace may change
    const RVEAHyperParams&  hp,              // input: object - algorithm hyperparameters; variation and sorting read the relevant fields
    int                     N,               // input: scalar - positive even population capacity; merged arrays use N_mix = 2 * N
    int                     M,               // input: scalar - positive objective count
    int                     N_iter,          // input: scalar - positive total generation budget used as the annealing denominator
    int                     N_prt,           // input: scalar - positive generation interval for progress messages
    bool                    print_time,      // input: scalar - compatibility timing flag; this implementation prints its final timing summary regardless
    bool                    enable_h_save,   // input: scalar - enables binary host snapshots at implemented capture points
    bool                    enable_snapshot, // input: scalar - compatibility snapshot flag
    bool                    consume_initial, // opt in to transferring ownership of the initial population
    bool                    low_memory  // replay selected offspring instead of storing their decision matrix
)
{
    (void)print_time;
    rvea::validate_population_shape(N, M, d_pop_init.D);
    auto* standard = typeid(evaluator) == typeid(MOEAStdTestEvaluator)
        ? &static_cast<MOEAStdTestEvaluator&>(evaluator) : nullptr;
    const bool standard_inputs = standard && !standard->enable_h_save && !standard->d_auxdata.d_fv_trans &&
        standard->N == N && standard->M == M;
    if (standard_inputs && rvea::use_large_path(N, M, enable_h_save, enable_snapshot)) {
        rvea::run_large(cuda_streams, cuda_mempools, rnd_mgr, d_pop_init, *standard, hp, N, M,
                        N_iter, N_prt, consume_initial, low_memory);
        return;
    }
    if (low_memory || size_t(N) * d_pop_init.D > (size_t{1} << 30))
        throw std::invalid_argument("wide or replay RVEA needs large standard inputs without stage dumps");

    cudaStream_t&  fcal_stream = cuda_streams.fcal_stream;
    cudaStream_t&  exec_stream = cuda_streams.exec_stream;
    cudaMemPool_t& fcal_pool   = cuda_mempools.fcal_pool;
    cudaMemPool_t& exec_pool   = cuda_mempools.exec_pool;

    cuda_streams.sync_with_all_streams(0);

    const int D = d_pop_init.D;

    PopData d_pop(N, D);
    if (consume_initial) {
        d_pop = std::move(static_cast<PopData&>(d_pop_init));
    } else {
        d_pop.mallocfrompool(exec_pool, exec_stream);
        CUDA_CHECK(cudaMemcpyAsync(d_pop.d_pop, d_pop_init.d_pop, static_cast<size_t>(N) * D * FLOAT_SIZE, cudaMemcpyDeviceToDevice, exec_stream));
        CUDA_CHECK(cudaMemcpyAsync(d_pop.d_bound, d_pop_init.d_bound, static_cast<size_t>(2) * D * FLOAT_SIZE, cudaMemcpyDeviceToDevice, exec_stream));
    }

    float* d_cv    = nullptr;
    float* d_offcv = nullptr;
    float* d_fv    = nullptr;
    float* d_offfv = nullptr;
    CUDA_CHECK(cudaMallocFromPoolAsync(&d_cv,    static_cast<size_t>(N) * FLOAT_SIZE, fcal_pool, fcal_stream));
    CUDA_CHECK(cudaMallocFromPoolAsync(&d_offcv, static_cast<size_t>(N) * FLOAT_SIZE, fcal_pool, fcal_stream));
    CUDA_CHECK(cudaMallocFromPoolAsync(&d_fv,    static_cast<size_t>(M) * N * FLOAT_SIZE, fcal_pool, fcal_stream));
    CUDA_CHECK(cudaMallocFromPoolAsync(&d_offfv, static_cast<size_t>(M) * N * FLOAT_SIZE, fcal_pool, fcal_stream));
    CUDA_CHECK(cudaMemsetAsync(d_cv, 0, static_cast<size_t>(N) * FLOAT_SIZE, fcal_stream));
    CUDA_CHECK(cudaMemsetAsync(d_offcv, 0, static_cast<size_t>(N) * FLOAT_SIZE, fcal_stream));

    evaluator.set_iteration_context(-1, N_iter);
    evaluator.evaluate(cuda_streams, d_pop, d_cv, d_fv);
    saveDeviceArrayToBin<float>("h_cv_init", d_cv, N, enable_h_save, fcal_stream);
    saveDeviceArrayToBin<float>("h_fv_init", d_fv, static_cast<size_t>(M) * N, enable_h_save, fcal_stream);

    auto [h_rps, h_nrps, N_ref] = rvea::initialize_refpts(N, M);
    std::cout << "N_ref = " << N_ref << std::endl;

    saveHostVectorToBin<float>("h_rps", h_rps, h_rps.size(), enable_h_save);
    saveHostVectorToBin<float>("h_nrps", h_nrps, h_nrps.size(), enable_h_save);

    float* d_nrps      = nullptr;
    float* d_nrps_init = nullptr;
    CUDA_CHECK(cudaMallocFromPoolAsync(&d_nrps,      static_cast<size_t>(M) * N_ref * FLOAT_SIZE, exec_pool, exec_stream));
    CUDA_CHECK(cudaMallocFromPoolAsync(&d_nrps_init, static_cast<size_t>(M) * N_ref * FLOAT_SIZE, exec_pool, exec_stream));
    CUDA_CHECK(cudaMemcpyAsync(d_nrps,      h_nrps.data(), static_cast<size_t>(M) * N_ref * FLOAT_SIZE, cudaMemcpyHostToDevice, exec_stream));
    CUDA_CHECK(cudaMemcpyAsync(d_nrps_init, h_nrps.data(), static_cast<size_t>(M) * N_ref * FLOAT_SIZE, cudaMemcpyHostToDevice, exec_stream));

    float* d_zmin           = nullptr;
    float* d_zmax           = nullptr;
    CUDA_CHECK(cudaMallocFromPoolAsync(&d_zmin,           static_cast<size_t>(M) * FLOAT_SIZE, exec_pool, exec_stream));
    CUDA_CHECK(cudaMallocFromPoolAsync(&d_zmax,           static_cast<size_t>(M) * FLOAT_SIZE, exec_pool, exec_stream));

    // constexpr int BLK_SIZE_GAMMA = 256;
    // const int N_btr_gamma = (N_ref + BLK_SIZE_GAMMA - 1) / BLK_SIZE_GAMMA;
    // float* d_gamma_blkx_max = nullptr;
    // float* d_gamma          = nullptr;
    // CUDA_CHECK(cudaMallocFromPoolAsync(&d_gamma_blkx_max, static_cast<size_t>(N_btr_gamma) * N_ref * FLOAT_SIZE, exec_pool, exec_stream));
    // CUDA_CHECK(cudaMallocFromPoolAsync(&d_gamma,          static_cast<size_t>(N_ref) * FLOAT_SIZE, exec_pool, exec_stream));
    // compute_gamma(d_nrps, d_gamma_blkx_max, d_gamma, M, N_ref, exec_stream);
    // saveDeviceArrayToBin<float>("h_gamma_init", d_gamma, N_ref, enable_h_save);

    PopData d_selpop(N, D);
    // The internal SBX path reads selected parent indices directly.

    // Survivor gathering reads the two decision matrices directly.
    const int N_mix = 2 * N;
    PopData d_mixpop(N_mix, D);
    PopData next_parent(N, D);
    // Keep the dimension-specific association kernels here, but extend
    // device-side selection to the remaining standard inputs through 64K.
    const bool regular_standard = N <= rvea::regular_capacity_limit && standard_inputs &&
        !enable_h_save && !enable_snapshot;
    const bool device_selection = N_ref > 0 && N_ref <= N && N >= 128 && (N <= 32768 || regular_standard);
    // The standard unconstrained evaluator only reads the newly generated
    // contiguous children. Keep the ordinary double buffer for evaluators
    // that may inspect parent decisions between generations.
    const bool indexed_rows = device_selection && N >= 4096 && D >= 128 && standard &&
        standard->d_auxdata.mop_type < C1_DTLZ1;
    survivor_gather::RowMap row_map;
    if (indexed_rows) survivor_gather::initialize(row_map, N, exec_pool, exec_stream);
    else next_parent.mallocfrompool_pop(exec_pool, exec_stream);
    PopData d_off(N, D);
    d_off.mallocfrompool_pop(exec_pool, exec_stream);

    int* d_rand_idx = nullptr;
    CUDA_CHECK(cudaMallocFromPoolAsync(&d_rand_idx, static_cast<size_t>(N) * INT_SIZE, exec_pool, exec_stream));

    const int tot_genes_half = (N / 2) * D;
    const int tot_genes      = N * D;
    float2* d_xover_uniform_cco = nullptr;
    int*    d_xover_bool_cco    = nullptr;
    float2* d_mut_uniform       = nullptr;
    if (D % 2 || !packed_float2_stride(tot_genes_half, 256)) {
        CUDA_CHECK(cudaMallocFromPoolAsync(&d_xover_uniform_cco, static_cast<size_t>(tot_genes_half) * FLOAT2_SIZE, exec_pool, exec_stream));
        CUDA_CHECK(cudaMallocFromPoolAsync(&d_xover_bool_cco,    static_cast<size_t>(tot_genes_half) * INT_SIZE,    exec_pool, exec_stream));
    }
    if (!packed_float2_stride(tot_genes, 128)) {
        CUDA_CHECK(cudaMallocFromPoolAsync(&d_mut_uniform, size_t(tot_genes) * sizeof(float2), exec_pool, exec_stream));
    }


    float* d_mixcv = nullptr;
    float* d_mixfv = nullptr;
    float* d_translated_mixfv = nullptr;
    CUDA_CHECK(cudaMallocFromPoolAsync(&d_mixcv,       static_cast<size_t>(N_mix) * FLOAT_SIZE, exec_pool, exec_stream));
    CUDA_CHECK(cudaMallocFromPoolAsync(&d_mixfv,       static_cast<size_t>(M) * N_mix * FLOAT_SIZE, exec_pool, exec_stream));
    // APD releases the translated planes before selection. Reserve one
    // 64-bit key per direction plus the valid flag, then a full 2N words
    // for CUB. Two objectives with N_ref == N need two extra words.
    const size_t selection_words = device_selection
        ? 2 * (size_t(N_ref) + 1) + N_mix : size_t(10) * N_mix;
    const size_t workspace_words = std::max(size_t(M) * N_mix, selection_words);
    CUDA_CHECK(cudaMallocFromPoolAsync(&d_translated_mixfv, workspace_words * FLOAT_SIZE, exec_pool, exec_stream));

    float* d_apd = nullptr;
    float* d_theta = nullptr;
    float* d_norm = nullptr;
    int*   d_refvec_idx = nullptr;
    CUDA_CHECK(cudaMallocFromPoolAsync(&d_apd,        static_cast<size_t>(N_mix) * FLOAT_SIZE, exec_pool, exec_stream));
    CUDA_CHECK(cudaMallocFromPoolAsync(&d_theta,      static_cast<size_t>(N_mix) * FLOAT_SIZE, exec_pool, exec_stream));
    CUDA_CHECK(cudaMallocFromPoolAsync(&d_refvec_idx, static_cast<size_t>(N_mix) * INT_SIZE,   exec_pool, exec_stream));

    ull* d_sort_keys_ping = reinterpret_cast<ull*>(d_translated_mixfv);
    ull* d_sort_keys_pong = device_selection ? nullptr : d_sort_keys_ping + N_mix;
    int* d_sort_idx_ping = reinterpret_cast<int*>(d_sort_keys_ping + (device_selection ? N_ref + 1 : 2 * N_mix));
    int* d_sort_idx_pong = device_selection ? nullptr : d_sort_idx_ping + N_mix;
    int* d_seg_head_idx = device_selection ? nullptr : d_sort_idx_pong + N_mix;
    int* d_sorted_rpts_idx = device_selection ? nullptr : d_seg_head_idx + N_mix;
    int* d_niche_rank = device_selection ? nullptr : d_sorted_rpts_idx + N_mix;
    int* d_winner_gidx = device_selection ? nullptr : d_niche_rank + N_mix;
    int* d_winner_count = nullptr;
    // Selection starts after APD's last read of theta. Reuse its storage
    // for the survivor IDs, then for the final front IDs.
    int* d_newpop_gidx = reinterpret_cast<int*>(d_theta);
    // Keep current and next live lengths separate until the last gather
    // using both is enqueued. The general path supports truncation as before.
    int* d_counts = nullptr;
    CUDA_CHECK(cudaMallocFromPoolAsync(&d_counts, 2 * INT_SIZE, exec_pool, exec_stream));
    d_winner_count = d_counts;
    int* d_active = device_selection ? d_counts + 1 : nullptr;
    if (d_active) CUDA_CHECK(cudaMemcpyAsync(d_active, &N, INT_SIZE, cudaMemcpyHostToDevice, exec_stream));

    constexpr int BLK_SIZE_PART = 256;
    const int N_btr_partition = (N_ref + BLK_SIZE_PART - 1) / BLK_SIZE_PART;
    float* d_part_blkx_max  = nullptr;
    int*   d_part_blkx_amax = nullptr;
    int* reference_cells = reference_index::create(d_nrps, N_ref, M, exec_pool, exec_stream);
    const size_t tile_elements = size_t(N_btr_partition) * N_mix;
    // Screening needs packed input vectors in place of per-tile integer winners.
    const size_t index_words = cosine_screen::fits(N_mix, N_ref, M)
        ? cosine_screen::packed_words(N_mix, N_ref, M) : tile_elements;
    const size_t tile_bytes = tile_elements * sizeof(float) + index_words * sizeof(int);
    const size_t mutation_bytes = d_mut_uniform ? size_t(tot_genes) * sizeof(float2) : 0;
    auto prepare_tiles = [&]() {
        if (tile_bytes <= mutation_bytes) d_part_blkx_max = reinterpret_cast<float*>(d_mut_uniform);
        else CUDA_CHECK(cudaMallocFromPoolAsync(&d_part_blkx_max, tile_bytes, exec_pool, exec_stream));
        d_part_blkx_amax = reinterpret_cast<int*>(d_part_blkx_max + tile_elements);
    };
    if (!reference_cells) prepare_tiles();
    const float alpha = hp.alpha;
    const float fr    = hp.fr;
    int* h_prefer_tiles = nullptr;
    cudaEvent_t preference_ready = nullptr;
    if (reference_cells && fr > 0.f && N_iter > 1 && reference_lattice::supports(N_ref, M)) {
        CUDA_CHECK(cudaMallocHost(&h_prefer_tiles, sizeof(int)));
        CUDA_CHECK(cudaEventCreateWithFlags(&preference_ready, cudaEventDisableTiming));
    }
    bool preference_pending = false;
    bool prefer_tiles = false;
    auto poll_preference = [&]() {
        if (!preference_pending) return;
        const cudaError_t status = cudaEventQuery(preference_ready);
        if (status == cudaErrorNotReady) return;
        CUDA_CHECK(status);
        prefer_tiles = *h_prefer_tiles != 0;
        preference_pending = false;
    };
    // Align with implementations that adapt reference vectors once at generation 0.
    // Subsequent adaptations still follow the regular fr cadence.
    float next_fr_trigger = 0.0f;

    // The entire initial population is active.
    int N_active = N;

    Timer total_timer;
    nsga_iteration_start_output("rvea");
    const ull rnd_seed = rnd_mgr.get_seed();

    // Only the standard evaluator is known to enqueue capture-safe operations.
    // Replay one linear dependency chain. Recapture scalar parameters (Philox
    // offsets, penalty and annealing) and swapped buffers on each iteration.
    const bool use_graph = d_active && !enable_h_save && !enable_snapshot && N_iter >= 16 &&
        standard && !standard->enable_h_save;
    cudaGraphExec_t replay[4] = {};
    cudaStreamSync iteration_streams = cuda_streams;
    if (use_graph) {
        cuda_streams.wait_fcalstream_done_and_execute(exec_stream);
        iteration_streams.fcal_stream = exec_stream;
    }
    runner::RunTrace trace(N_iter, exec_stream);
    for (int n_iter = 0; n_iter < N_iter; n_iter++) {
        poll_preference();
        int* iteration_cells = prefer_tiles ? nullptr : reference_cells;
        if (!iteration_cells && !d_part_blkx_max) prepare_tiles();
        const float previous_trigger = next_fr_trigger;
        const bool capture = use_graph && n_iter + 1 < N_iter;
        if (capture) CUDA_CHECK(cudaStreamBeginCapture(exec_stream, cudaStreamCaptureModeThreadLocal));
        rvea_iterator(
            evaluator,
            hp,
            iteration_streams,
            cuda_mempools,
            rnd_seed,
            rnd_mgr.get_offset_ref(),
            d_pop,
            d_selpop,
            d_rand_idx,
            d_xover_uniform_cco,
            d_xover_bool_cco,
            d_mut_uniform,
            d_off,
            d_cv,
            d_offcv,
            d_fv,
            d_offfv,
            d_mixpop,
            d_mixcv,
            d_mixfv,
            d_translated_mixfv,
            d_apd,
            d_theta,
            d_norm,
            d_refvec_idx,
            d_sort_keys_ping,
            d_sort_keys_pong,
            d_sort_idx_ping,
            d_sort_idx_pong,
            d_seg_head_idx,
            d_sorted_rpts_idx,
            d_niche_rank,
            d_winner_gidx,
            d_winner_count,
            d_newpop_gidx,
            d_part_blkx_max,
            d_part_blkx_amax,
            d_nrps,
            d_nrps_init,
            // d_gamma,
            d_zmin,
            d_zmax,
            n_iter,
            N_iter,
            alpha,
            fr,
            next_fr_trigger,
            N_ref,
            D,
            M,
            N,
            N_active,
            print_time,
            enable_h_save, iteration_cells, indexed_rows ? nullptr : &next_parent, d_active,
            indexed_rows ? &row_map : nullptr);
        if (capture) {
            cudaGraph_t graph;
            CUDA_CHECK(cudaStreamEndCapture(exec_stream, &graph));
            const int variant = int(iteration_cells != nullptr) + 2 * int(next_fr_trigger != previous_trigger);
            auto& executable = replay[variant];
            if (executable) {
                cudaGraphExecUpdateResultInfo info{};
                const cudaError_t result = cudaGraphExecUpdate(executable, graph, &info);
                if (result == cudaErrorGraphExecUpdateFailure) {
                    (void)cudaGetLastError();
                    CUDA_CHECK(cudaGraphExecDestroy(executable));
                    executable = nullptr;
                } else {
                    CUDA_CHECK(result);
                }
            }
            if (!executable) CUDA_CHECK(cudaGraphInstantiate(&executable, graph, 0));
            CUDA_CHECK(cudaGraphLaunch(executable, exec_stream));
            CUDA_CHECK(cudaGraphDestroy(graph));
        }
        if (d_active) std::swap(d_active, d_winner_count);

        if (h_prefer_tiles && next_fr_trigger != previous_trigger && n_iter + 1 < N_iter) {
            // The iterator rebuilds only the index it was passed. Refresh it
            // here when tiles handled the generation that adapted the refs.
            if (!iteration_cells) reference_index::rebuild(reference_cells, d_nrps, N_ref, M, exec_stream);
            // Consume a previous completed transfer before reusing its slot.
            // An outstanding transfer and its replacement run in stream order.
            poll_preference();
            reference_lattice::copy_tile_preference_async(reference_cells, h_prefer_tiles, exec_stream);
            CUDA_CHECK(cudaEventRecord(preference_ready, exec_stream));
            preference_pending = true;
        }

        trace.mark(n_iter + 1);
        if ((n_iter + 1) % N_prt == 0 || n_iter == N_iter - 1) {
            std::cout << "Iteration " << n_iter + 1 << " is done." << std::endl;
        }
    }

    if (d_active) {
        CUDA_CHECK(cudaMemcpyAsync(&N_active, d_active, INT_SIZE, cudaMemcpyDeviceToHost, exec_stream));
        CUDA_CHECK(cudaStreamSynchronize(exec_stream));
    }

    for (auto executable : replay) {
        if (executable) CUDA_CHECK(cudaGraphExecDestroy(executable));
    }

    // Only the final live prefix participates. Variation and mating have finished.
    int* d_dominatee = d_rand_idx;
    int* d_frontzero_idx = d_newpop_gidx;
    int h_frontzero_cnt = 0;
    rvea::extract_ndsort_frontzero(
        d_cv,
        d_fv,
        nullptr,
        d_dominatee,
        d_frontzero_idx,
        h_frontzero_cnt,
        N_active,
        M,
        N,
        exec_pool,
        exec_stream);
    std::cout << "Front-zero count: " << h_frontzero_cnt << " / " << N_active << std::endl;
    saveHostIntToBin<int>("h_frontzero_cnt", h_frontzero_cnt, enable_h_save);
    saveDeviceArrayToBin<int>("h_frontzero_idx", d_frontzero_idx, h_frontzero_cnt, enable_h_save, exec_stream);

    const double total_time_ms     = total_timer.elapsed_ms();
    trace.save(d_fv, d_cv, N, M, N_active, N_ref);
    const double avg_time_per_iter = total_time_ms / static_cast<double>(N_iter);

    std::cout << "\n=== RVEA Timing Summary ===\n";
    std::cout << "Population size: " << N << "\n";
    std::cout << "Total iterations: " << N_iter << "\n";
    std::cout << "Total time: " << std::fixed << std::setprecision(3) << (total_time_ms / 1000.0) << " s\n";
    std::cout << "Average time per iteration: " << std::fixed << std::setprecision(3) << avg_time_per_iter << " ms\n";

    CUDA_CHECK(cudaFreeAsync(d_pop.d_pop, exec_stream));
    CUDA_CHECK(cudaFreeAsync(d_pop.d_bound, exec_stream));
    if (row_map.storage) CUDA_CHECK(cudaFreeAsync(row_map.storage, exec_stream));
    if (next_parent.d_pop) CUDA_CHECK(cudaFreeAsync(next_parent.d_pop, exec_stream));
    CUDA_CHECK(cudaFreeAsync(d_off.d_pop, exec_stream));

    CUDA_CHECK(cudaFreeAsync(d_rand_idx, exec_stream));
    if (d_xover_uniform_cco) CUDA_CHECK(cudaFreeAsync(d_xover_uniform_cco, exec_stream));
    if (d_xover_bool_cco) CUDA_CHECK(cudaFreeAsync(d_xover_bool_cco, exec_stream));
    if (d_mut_uniform) CUDA_CHECK(cudaFreeAsync(d_mut_uniform, exec_stream));

    CUDA_CHECK(cudaFreeAsync(d_mixcv, exec_stream));
    CUDA_CHECK(cudaFreeAsync(d_mixfv, exec_stream));
    CUDA_CHECK(cudaFreeAsync(d_translated_mixfv, exec_stream));

    CUDA_CHECK(cudaFreeAsync(d_apd, exec_stream));
    CUDA_CHECK(cudaFreeAsync(d_theta, exec_stream));
    CUDA_CHECK(cudaFreeAsync(d_refvec_idx, exec_stream));

    CUDA_CHECK(cudaFreeAsync(d_counts, exec_stream));

    if (d_part_blkx_max && tile_bytes > mutation_bytes) CUDA_CHECK(cudaFreeAsync(d_part_blkx_max, exec_stream));

    if (reference_cells) CUDA_CHECK(cudaFreeAsync(reference_cells, exec_stream));
    CUDA_CHECK(cudaFreeAsync(d_nrps, exec_stream));
    CUDA_CHECK(cudaFreeAsync(d_nrps_init, exec_stream));
    CUDA_CHECK(cudaFreeAsync(d_zmin, exec_stream));
    CUDA_CHECK(cudaFreeAsync(d_zmax, exec_stream));
    // CUDA_CHECK(cudaFreeAsync(d_gamma_blkx_max, exec_stream));
    // CUDA_CHECK(cudaFreeAsync(d_gamma, exec_stream));

    CUDA_CHECK(cudaFreeAsync(d_fv, fcal_stream));
    CUDA_CHECK(cudaFreeAsync(d_cv, fcal_stream));
    CUDA_CHECK(cudaFreeAsync(d_offfv, fcal_stream));
    CUDA_CHECK(cudaFreeAsync(d_offcv, fcal_stream));

    if (h_prefer_tiles) {
        if (preference_pending) CUDA_CHECK(cudaEventSynchronize(preference_ready));
        CUDA_CHECK(cudaEventDestroy(preference_ready));
        CUDA_CHECK(cudaFreeHost(h_prefer_tiles));
    }

}
