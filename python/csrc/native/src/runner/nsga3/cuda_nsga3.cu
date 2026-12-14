#include "runner/run_trace.cuh"
#include <typeinfo>
#include <utility>
#include "cuda_population_shape.cuh"
#include "cuda_offspring_replay.cuh"
#include "cuda_fused_variation.cuh"
#include "cuda_paired_rows.cuh"
#include "runner/cuda_gather_survivors.cuh"
#include <stdexcept>

#include "cuda_moea/core/cuda/cuda_random.cuh"
#include "cuda_moea/core/cuda/cuda_reference_index.cuh"

#include "cuda_moea/core/cuda/time_utils.h"


#include "cuda_moea/selection/nsga3/kernels/dynamic_workspace.cuh"
#include "runner/warmup.cuh"


#include "cuda_mating_selection.cuh"
#include "cuda_xover_mut.cuh"

#include "cuda_moea/reference/nsga3_reference_generator.cuh"
#include "cuda_moea/selection/nsga3/kernels/ideal_point.cuh"
#include "cuda_moea/selection/nsga3/kernels/normalization.cuh"
#include "cuda_moea/selection/nsga3/kernels/association.cuh"
#include "cuda_moea/core/cuda/cuda_cosine_screen.cuh"
#include "cuda_moea/selection/nsga3/kernels/niching.cuh"
#include "cuda_moea/selection/nsga3/kernels/nsga3_population_update.cuh"
#include "cuda_moea/selection/nsga3/kernels/cv_quantization.cuh"
#include "runner/nsga3/cuda_nsga3.cuh"

namespace {

// The fused evaluator uses the same distance reduction and angle order as
// standard DTLZ2. Other evaluators and stage dumps retain their normal calls.
bool can_fuse_dtlz2(IMOPEvaluator& evaluator, int n, int m, int d, bool save) {
    if (n < 16384 || m != 3 || d != 500 || save ||
        typeid(evaluator) != typeid(MOEAStdTestEvaluator)) return false;
    const auto& standard = static_cast<MOEAStdTestEvaluator&>(evaluator);
    return standard.d_auxdata.mop_type == DTLZ2 && !standard.enable_h_save &&
           standard.M == m && standard.N == n && !standard.d_auxdata.d_fv_trans &&
           packed_float2_stride(size_t(n / 2) * d, 256) && packed_float2_stride(size_t(n) * d, 128);
}

// DTLZ2 is always feasible. Use the first parent on a rank tie, and
// translate its logical ID once while the tournament pair is in registers.
__global__ void select_feasible_rows(const int* fronts, const int2* pairs,
                                     const int* slots, int* winners, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int2 p = pairs[i];
    const int id = fronts[p.x] <= fronts[p.y] ? p.x : p.y;
    winners[i] = slots ? slots[id] : id;
}

__global__ void check_fronts(const int* fronts, int n, int* checks) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    int r = i < n ? fronts[i] : 0;
    const unsigned missing = __ballot_sync(0xffffffffu, r < 0);
    for (int delta = 16; delta; delta /= 2) r = max(r, __shfl_down_sync(0xffffffffu, r, delta));
    if (threadIdx.x % 32 == 0) {
        if (missing) atomicAdd(checks, __popc(missing));
        atomicMax(checks + 1, r);
    }
}

// Checks whether positive bin count and valid quantization parameters enable CV quantization for sorting.
// return: scalar - whether non-dominated sorting may use quantized CV
inline bool cv_quant_enabled_for_ndsort(
    const NSGA3HyperParams& hp  // input: object - algorithm hyperparameters; variation and sorting read the relevant fields
) {
    return (hp.cv_quant_bins > 0)
        && nsga3::validate_cv_quant_params(
            hp.cv_quant_bins,
            hp.cv_quant_clip_upper,
            hp.cv_quant_log_alpha,
            hp.cv_quant_eps_feas);
}

// Prints requested CV quantization settings or raw-CV fallback warnings.
inline void print_cv_quant_startup_status(
    const NSGA3HyperParams& hp  // input: object - algorithm hyperparameters; variation and sorting read the relevant fields
) {
    if (hp.cv_quant_bins <= 0) return;

    const bool valid = cv_quant_enabled_for_ndsort(hp);
    if (valid) {
        printf(
            "[CV-Quant] bins=%d  clip_upper=%.4f  log_alpha=%.4f  eps_feas=%.6f  space=%s\n",
            hp.cv_quant_bins,
            hp.cv_quant_clip_upper,
            hp.cv_quant_log_alpha,
            hp.cv_quant_eps_feas,
            (hp.cv_quant_log_alpha > 0.0f) ? "log" : "linear");
    } else {
        printf(
            "[CV-Quant][WARNING] Invalid params (bins=%d, clip_upper=%.4f, log_alpha=%.4f, eps_feas=%.6f). "
            "Fallback to raw CV.\n",
            hp.cv_quant_bins,
            hp.cv_quant_clip_upper,
            hp.cv_quant_log_alpha,
            hp.cv_quant_eps_feas);
    }

    if (hp.cv_quant_eps_feas != 0.0f) {
        printf("[CV-Quant][WARNING] eps_feas != 0 may conflict with FEASIBLE_CV == 0.0f semantics\n");
    }
}

} // namespace

// The implicit path borrows one row permutation and one count. Keep the
// old pair/graph allocations and propagation history confined to the
// legacy comparison, including the optional propagation diagnostics.
struct nsga3::FrontSorter {
    SortMode mode;
    float ratio;
    bool save;
    int* assigned = nullptr;
    ll* edges = nullptr;
    int* flag = nullptr;
    int* pairs = nullptr;
    uint32_t* mask = nullptr;
    ll capacity = 0;
    bool prop_free = false;
    bool filled_by_first_front = false;

    bool legacy() const { return mode == SortMode::Legacy; }

    // The previous cutoff is already on the host. A single front avoids
    // repeated mask passes, extending the useful range of the general
    // index. This hint only chooses the layout, never the new cutoff.
    FrontIndex index_for(int m, int rows, int needed) const {
        if (mode == SortMode::Owim) return FrontIndex::Owim;
        if (mode == SortMode::Unified) return FrontIndex::Adaptive;
        if (rows > needed) return nsga3::merge_front_index(m, rows, filled_by_first_front);
        return FrontIndex::Hierarchical;
    }

    // Return the bytes that can alias the expired variation workspace.
    size_t prepare(int m, int n, cudaMemPool_t pool, cudaStream_t stream) {
        if (!legacy() || use_large_fronts(n)) return 0;
        const int rows = 2 * n;
        capacity = compute_max_dompairs(rows, ratio);
        const bool layered = (m == 2 && rows >= 16384) || (m == 3 && rows >= 32768);
        const bool graph = use_front_graph(m, rows);
        if (!layered && !(m >= 8 && graph && rows % 512 == 0)) {
            const size_t words = size_t(rows) * ((rows + WS - 1) / WS);
            CUDA_CHECK(cudaMallocFromPoolAsync(&mask, words * sizeof(uint32_t), pool, stream));
        }
        return layered || graph ? 0 : size_t(capacity) * 2 * sizeof(int);
    }

    // Rank a parent set or the merged population through the last needed front.
    int rank(cudaStreamSync streams, cudaMemPool_t pool, float* cv, float* fv, int* fronts,
             int* scratch, int m, int rows, int needed, int step = -1, int steps = 0) {
        const auto stream = streams.exec_stream;
        if (!legacy()) {
            const int cutoff = rank_implicit_fronts(cv, fv, fronts, scratch, assigned, m, rows, needed,
                                                    pool, stream, index_for(m, rows, needed));
            // Parent initialization and a CV refresh invalidate the hint.
            filled_by_first_front = rows > needed && cutoff == 0;
            return cutoff;
        }
        if (rows != needed)
            return run_ndsort(cv, fv, fronts, pairs, mask, scratch, edges, assigned, flag, capacity,
                              prop_free, step, steps, m, needed, stream, pool, !save);
        const bool refresh = step >= 0;
        const ll cap = use_large_fronts(rows) ? 0 : compute_max_dompairs(rows, ratio);
        int* initial = nullptr;
        if (cap && (m != 3 || rows < 16384) &&
            (refresh || ((m != 2 || rows < 16384) && !use_front_graph(m, rows))))
            CUDA_CHECK(cudaMallocFromPoolAsync(&initial, size_t(cap) * 2 * sizeof(int), pool, stream));
        const int last = run_ndsort_init(streams, cv, fv, fronts, initial, scratch, edges, assigned,
                                         flag, cap, m, rows, pool, refresh || !save);
        if (initial) CUDA_CHECK(cudaFreeAsync(initial, stream));
        return last;
    }
};

// Initialization and CV activation rank the same parent arrays. Quantize
// into a temporary only when requested, leaving the evaluator's CV intact.
static void rank_parents(cudaStreamSync streams, cudaMemPool_t pool, const NSGA3HyperParams& hp,
                        nsga3::FrontSorter& sorter, float* cv, float* fv, int* fronts,
                        int m, int n, int step = -1) {
    const auto stream = streams.exec_stream;
    int* scratch;
    CUDA_CHECK(cudaMallocFromPoolAsync(&scratch, size_t(n) * sizeof(int), pool, stream));
    float* quantized = nullptr;
    if (cv_quant_enabled_for_ndsort(hp)) {
        CUDA_CHECK(cudaMallocFromPoolAsync(&quantized, size_t(n) * sizeof(float), pool, stream));
        nsga3::quantize_cv(cv, quantized, n, hp.cv_quant_eps_feas, hp.cv_quant_clip_upper,
                           hp.cv_quant_log_alpha, hp.cv_quant_bins, stream);
    }
    sorter.rank(streams, pool, quantized ? quantized : cv, fv, fronts, scratch, m, n, n, step);
    if (quantized) CUDA_CHECK(cudaFreeAsync(quantized, stream));
    CUDA_CHECK(cudaFreeAsync(scratch, stream));
}

// Evaluates the initial population and allocates fronts and counters for initial non-dominated sorting.
void nsga3_ndsort_init(
    cudaStreamSync   cuda_streams,   // input: object - borrowed execution/evaluation streams and dependency events
    cudaMemPools&    cuda_mempools,  // input: object - borrowed evaluation and execution allocation pools
    IMOPEvaluator&   evaluator,      // update: object - borrowed problem evaluator; iteration state and evaluation workspace may change
    PopData&         d_pop,          // input: object - parent device decisions (N, D) and borrowed bounds; metadata is unchanged
    const NSGA3HyperParams& hp,      // input: object - algorithm hyperparameters; variation and sorting read the relevant fields
    float*&          d_cv,           // output: (N,) - device parent raw constraint violations; existing allocation is written, pointer reference is not rebound
    float*&          d_fv,           // output: (M, N) - device parent objectives with physical row stride N; existing allocation is written, pointer reference is not rebound
    int*&            d_fronts,       // output: (N,) - caller pointer rebound to a new owned device allocation for front ranks; release through the execution stream
    nsga3::FrontSorter& sorter,     // update: run-local non-dominated sorting policy and counters
    const int        M,              // input: scalar - positive objective count
    const int        N,              // input: scalar - positive even population capacity; merged arrays use N_mix = 2 * N
    const bool       print_time,     // input: scalar - compatibility timing flag; this implementation prints its final timing summary regardless
    const bool       enable_h_save   // input: scalar - enables binary host snapshots at implemented capture points
)
{
    cudaStream_t&  exec_stream = cuda_streams.exec_stream;
    cudaMemPool_t& exec_pool   = cuda_mempools.exec_pool;

    // Compute fitness values and constraint violations
    evaluator.evaluate(cuda_streams, d_pop, d_cv, d_fv);
    saveDeviceArrayToBin<float>("h_cv_init", d_cv, N, enable_h_save, exec_stream);
    saveDeviceArrayToBin<float>("h_fv_init", d_fv, size_t(M) * N, enable_h_save, exec_stream);

    CUDA_CHECK(cudaMallocFromPoolAsync(&d_fronts, size_t(N) * sizeof(int), exec_pool, exec_stream));
    CUDA_CHECK(cudaMallocFromPoolAsync(&sorter.assigned, sizeof(int), exec_pool, exec_stream));
    if (sorter.legacy() || enable_h_save) {
        CUDA_CHECK(cudaMallocFromPoolAsync(&sorter.edges, sizeof(ll), exec_pool, exec_stream));
        if (!sorter.legacy()) CUDA_CHECK(cudaMemsetAsync(sorter.edges, -1, sizeof(ll), exec_stream));
    }
    if (sorter.legacy())
        CUDA_CHECK(cudaMallocFromPoolAsync(&sorter.flag, sizeof(int), exec_pool, exec_stream));

    rank_parents(cuda_streams, exec_pool, hp, sorter, d_cv, d_fv, d_fronts, M, N);
    if (enable_h_save) saveDeviceArrayToBin<ll>("h_dom_count_init", sorter.edges, 1, true, exec_stream);
    saveDeviceArrayToBin<int>("h_fronts_init", d_fronts, N, enable_h_save, exec_stream);
}
// ============================================================================================================================================== //
// Waits for evaluation, selects parents, and queues annealed SBX and polynomial mutation.
void nsga3::run_ga_operators(
    cudaStreamSync cuda_streams,         // input: object - borrowed execution/evaluation streams and dependency events
    ull            rnd_seed,             // input: scalar - random seed; reproducibility also depends on offset and launch policy
    ull&           glb_rnd_offset,       // update: scalar - host random offset advanced by each launcher under its documented policy
    const NSGA3HyperParams& hp,          // input: object - algorithm hyperparameters; variation and sorting read the relevant fields
    PopData&       d_pop,                // input: object - parent device decisions (N, D) and borrowed bounds; metadata is unchanged
    PopData&       d_selpop,             // buffer: object - optional selected decisions (N, D); a null data pointer selects indexed SBX
    int*           d_fronts,             // input: (N,) - device parent front ranks
    float*         d_cv,                 // input: (N,) - device parent raw constraint violations
    int2*          d_mpl_rint,           // buffer: (N,) - device int2 tournament pairs with components in [0, N)
    int*           d_winner,             // buffer: (N,) - device tournament-winning parent indices
    float2*        d_xover_uniform_cco,  // buffer: (N / 2, D) - device float2 random pairs in [0, 1), one vector per crossed gene
    int*           d_xover_bool_cco,     // buffer: (N / 2, D) - device integer sign bits, each zero or one
    float2*        d_mut_uniform,        // buffer: (N, D) - device float2 pairs for mutation decision and polynomial displacement
    PopData&       d_off,                // output: object - allocated offspring decisions (N, D); bounds and metadata unchanged
    int            n_iter,               // input: scalar - zero-based generation index; annealing clamps n_iter / N_iter to [0, 1]
    int            N_iter,               // input: scalar - positive total generation budget used as the annealing denominator
    int            D,                    // input: scalar - positive scalar decision-variable count and physical decision-row stride
    int            N,                    // input: scalar - positive even population capacity; merged arrays use N_mix = 2 * N
    const bool     print_time,           // input: scalar - compatibility timing flag; this implementation prints its final timing summary regardless
    const bool     enable_h_save,  // input: scalar - enables binary host snapshots at implemented capture points
    survivor_gather::RowMap* row_map  // optional in-place storage for sorted survivors
)
{
    cudaStream_t& exec_stream = cuda_streams.exec_stream;
    cuda_streams.wait_fcalstream_done_and_execute(exec_stream);

    // Step 1: Mating selection (tournament selection)
    nsga3::run_mating_selection(rnd_seed, glb_rnd_offset, d_pop, d_fronts, d_cv, d_mpl_rint, d_winner, d_selpop, D, N, enable_h_save, exec_stream);

    // Step 2: SBX crossover + polynomial mutation
    survivor_gather::resolve(row_map, d_winner, N, exec_stream);
    nsga3::run_xover_and_mut(cuda_streams, rnd_seed, glb_rnd_offset, d_selpop.d_pop ? d_selpop : d_pop, d_pop.d_bound,
                             d_xover_uniform_cco, d_xover_bool_cco, d_mut_uniform, d_off,
                             hp.xover_eta_init, hp.xover_eta_end,
                             hp.mut_eta_init, hp.mut_eta_end, hp.mut_prob,
                             n_iter, N_iter, D, N, enable_h_save, d_selpop.d_pop ? nullptr : d_winner);
}
// ============================================================================================================================================== //
// Merges parents and offspring, ranks and niches candidates, then updates the selected parents and retained ideal point.
void nsga3::run_environmental_selection(
    cudaStreamSync cuda_streams,         // input: object - borrowed execution/evaluation streams and dependency events
    cudaMemPools&  cuda_mempools,        // input: object - borrowed evaluation and execution allocation pools
    ull            rnd_seed,             // input: scalar - random seed; reproducibility also depends on offset and launch policy
    ull&           glb_rnd_offset,       // update: scalar - host random offset advanced by each launcher under its documented policy
    const NSGA3HyperParams& hp,          // input: object - algorithm hyperparameters; variation and sorting read the relevant fields
    int*           d_fronts,             // update: (N,) - device parent front ranks
    PopData&       d_pop,                // update: object - parent device decisions (N, D) and borrowed bounds; metadata is unchanged
    PopData&       d_off,                // input: object - allocated offspring decisions (N, D); bounds and metadata unchanged
    float*         d_cv,                 // update: (N,) - device parent raw constraint violations
    float*         d_offcv,              // input: (N,) - device offspring raw constraint violations
    float*         d_fv,                 // update: (M, N) - device parent objectives with physical row stride N
    float*         d_offfv,              // input: (M, N) - device offspring objectives with physical stride N
    PopData&       d_mixpop,             // buffer: object - allocated merged decisions (2 * N, D); parent rows precede offspring
    float*         d_mixcv,              // buffer: (2 * N,) - merged CV, allocated locally with mixed FV during replay
    float*         d_mixcv_quant,        // buffer: (N_mix,) - optional device quantized CV for sorting only; nullable, raw CV remains available
    float*         d_mixfv,              // buffer: (M, 2 * N) - merged objectives, null requests temporary replay storage
    nsga3::FrontSorter& sorter,          // update: run-local non-dominated sorting policy and counters
    int*           d_dominatee,          // scratch: (2 * N,) - permutation, reused for survivor metadata
    int*           d_mixfronts,          // output: (2 * N,) - merged ranks, local during replay
    int*           d_prior_mask,         // buffer: (N_mix,) - device integer mask for fronts preceding the cutoff; N_mix = 2 * N
    int*           d_last_mask,          // buffer: (N_mix,) - device integer mask for the cutoff front; N_mix = 2 * N
    int*           d_prior_gidx,         // buffer: (N_prior,) - merged-population indices for fronts before the cutoff; local pointer copy is allocated and freed here, incoming pointee unused
    int*           d_last_gidx,          // buffer: (N_last,) - merged-population indices for the cutoff front; local pointer copy is allocated and freed here, incoming pointee unused
    int*           d_nds_gidx,           // buffer: (N_nds,) - merged-population indices in prior-then-cutoff-front order; local pointer copy is allocated and freed here, incoming pointee unused
    float*         d_ndsfv,              // buffer: (M, N_nds) - objective-major candidate fitness matrix; local pointer copy is allocated and freed here, incoming pointee unused
    float*         d_idpts_last,         // update: (M,) - device historical ideal point, replaced by the componentwise minimum with offspring
    float*         d_idpts_off,          // buffer: (M,) - device offspring objective minima
    float*         d_idpts,              // buffer: (M,) - device combined ideal point retained after selection
    float*         d_expts_blk_min,      // buffer: (ceil(N_nds / 512), M) - blockwise minimum achievement scalarizing values; local pointer copy is allocated and freed here, incoming pointee unused
    int*           d_expts_blk_amin,     // buffer: (ceil(N_nds / 512), M) - candidate indices attaining blockwise minimum ASF values; local pointer copy is allocated and freed here, incoming pointee unused
    int*           d_expts_idx,          // buffer: (M,) - device extreme-point indices in selected-candidate column space
    float*         d_expts,              // buffer: (M, M) - device extreme points; row-major input overwritten by cuSOLVER SVD
    float*         d_rcp_a,              // buffer: (M,) - device reciprocal intercepts from legacy normalization
    int*           d_svdinfo,            // buffer: (1,) - device cuSOLVER convergence status
    float*         d_U,                  // buffer: (M, M) - device left singular vectors, cuSOLVER column-major storage
    float*         d_sigma,              // buffer: (M,) - device singular values
    float*         d_Vh,                 // buffer: (M, M) - device transposed right singular vectors, cuSOLVER column-major storage
    float*         d_obj_ranges,         // buffer: (M,) - unused compatibility workspace; this path calls legacy normalization
    int*           d_illcond,            // buffer: (1,) - device ill-conditioning flag from legacy normalization
    float*         d_pinv_threshold,     // buffer: (1,) - unused compatibility workspace for range-aware normalization
    float*         d_sigma_cross,        // buffer: (M,) - device thresholded reciprocal singular values
    const float*   d_ones,               // input: (M,) - device vector initialized to all ones
    float*         d_u,                  // buffer: (M,) - device U-transpose times the all-ones vector
    float*         d_s,                  // buffer: (M,) - device reciprocal-singular-value weighted intermediate vector
    float*         d_nrps,               // input: (M, N_ref) - objective-major device L2-normalized reference directions
    float*         d_assoc_blkx_min,     // buffer: (ceil(N_ref / 256), N_nds) - partial maximum fitness/reference cosines; local pointer copy is allocated and freed here, incoming pointee unused
    int*           d_assoc_blkx_amin,    // buffer: (ceil(N_ref / 256), N_nds) - reference indices attaining partial maximum cosines; local pointer copy is allocated and freed here, incoming pointee unused
    float*         d_asdist,             // buffer: (N_nds,) - candidate-to-associated-reference angles in radians; local pointer copy is allocated and freed here, incoming pointee unused
    int*           d_asrpts_idx,         // buffer: (N_nds,) - associated reference indices for candidates; local pointer copy is allocated and freed here, incoming pointee unused
    ull*           d_sorted_keys_ping,   // buffer: (N_last,) - primary radix-sort keys for cutoff-front niching; local pointer copy is allocated and freed here, incoming pointee unused
    ull*           d_sorted_keys_pong,   // buffer: (N_last,) - alternate radix-sort keys for cutoff-front niching; local pointer copy is allocated and freed here, incoming pointee unused
    int*           d_sorted_lfidx_ping,  // buffer: (N_last,) - primary sorted cutoff-front-local indices; local pointer copy is allocated and freed here, incoming pointee unused
    int*           d_sorted_lfidx_pong,  // buffer: (N_last,) - alternate sorted cutoff-front-local indices; local pointer copy is allocated and freed here, incoming pointee unused
    int*           d_seg_head_idx,       // buffer: (N_last,) - segment boundaries and propagated segment-head positions; local pointer copy is allocated and freed here, incoming pointee unused
    int*           d_sorted_rpts_idx,    // buffer: (N_last,) - reference IDs aligned with the sorted cutoff front; local pointer copy is allocated and freed here, incoming pointee unused
    int*           d_niche_lf_rank,      // buffer: (N_last,) - within-reference candidate rank used in virtual occupancy rounds; local pointer copy is allocated and freed here, incoming pointee unused
    uint*          d_uint32_niching,     // buffer: (N_last,) - random integer workspace for niching tie breaks; local pointer copy is allocated and freed here, incoming pointee unused
    int*           d_rho_prior,          // buffer: (N_ref,) - device prior-front occupancy per reference niche
    int*           d_newpop_gidx,        // buffer: (N,) - device selected merged-row indices; sorted in place before gathering
    int            n_iter,               // input: scalar - zero-based generation index; annealing clamps n_iter / N_iter to [0, 1]
    const int      N_iter,               // input: scalar - positive total generation budget used as the annealing denominator
    int            N_ref,                // input: scalar - number of normalized reference directions
    int            D,                    // input: scalar - positive scalar decision-variable count and physical decision-row stride
    int            M,                    // input: scalar - positive objective count
    int            N,                    // input: scalar - positive even population capacity; merged arrays use N_mix = 2 * N
    const bool     print_time,           // input: scalar - compatibility timing flag; this implementation prints its final timing summary regardless
    const bool     enable_h_save,        // input: scalar - enables binary host snapshots at implemented capture points
    const bool     enable_snapshot,
    int* reference_cells,
    PopData* next_parent,  // optional destination for double-buffered survivor decisions
    survivor_gather::RowMap* row_map,  // optional in-place storage for sorted survivors
    float* previous_extremes,  // optional run-local (M*M + 1) SVD input cache, last word initially 0xffffffff
    int simplex_h,  // positive only for the standard single-layer 3D lattice
    nsga3::OffspringReplay* replay  // optional bounded-memory variation and survivor gather
)
{
    cudaStream_t& exec_stream = cuda_streams.exec_stream;
    cudaMemPool_t& exec_pool  = cuda_mempools.exec_pool;

    int N_mix = 2 * N;

    // sync: evaluator wrote d_offfv/d_offcv on fcal_stream; merge reads them on exec_stream
    cuda_streams.wait_fcalstream_done_and_execute(exec_stream);

    // A replay run needs mixed metadata and its large decision slab at
    // disjoint times. Keep all three metadata planes in one temporary.
    float* mixed = nullptr;
    if (replay && !d_mixfv) {
        CUDA_CHECK(cudaMallocFromPoolAsync(&mixed, size_t(M + 2) * N_mix * sizeof(float), exec_pool, exec_stream));
        d_mixfv = mixed;
        d_mixcv = mixed + size_t(M) * N_mix;
        d_mixfronts = reinterpret_cast<int*>(d_mixcv + N_mix);
    }

    // Step 1: Merge populations, fitness values and constraint values
    if (!next_parent && !row_map && !replay) nsga3::merge_pop(d_pop, d_off, d_mixpop, D, N, exec_stream);
    nsga3::merge_cv(d_cv, d_offcv, d_mixcv, N, exec_stream);
    nsga3::merge_fv(d_fv, d_offfv, d_mixfv, M, N, exec_stream);

    float* d_cv_for_ndsort = d_mixcv;
    if (d_mixcv_quant && cv_quant_enabled_for_ndsort(hp)) {
        nsga3::quantize_cv(
            d_mixcv,
            d_mixcv_quant,
            N_mix,
            hp.cv_quant_eps_feas,
            hp.cv_quant_clip_upper,
            hp.cv_quant_log_alpha,
            hp.cv_quant_bins,
            exec_stream);
        d_cv_for_ndsort = d_mixcv_quant;
    }

    // Step 2: Non-dominated sorting on mixed population
    int max_front = sorter.rank(cuda_streams, exec_pool, d_cv_for_ndsort, d_mixfv, d_mixfronts,
                                d_dominatee, M, N_mix, N, n_iter, N_iter);

    saveDeviceArrayToBin<int>("h_mixfronts", d_mixfronts, N_mix, enable_h_save, exec_stream);

    // Step 3: Determine sizes
    const bool packed_fronts = (next_parent || row_map || replay) && N_mix >= 128;
    NumNDSData num_ndsdata = packed_fronts
        ? count_packed_fronts(d_mixfronts, d_prior_mask, d_last_mask, max_front, N, exec_stream)
        : get_nds_mask_size(d_mixfronts, d_prior_mask, d_last_mask, max_front, N, exec_stream);
    int& N_rem = num_ndsdata.N_rem;
    int& N_nds = num_ndsdata.N_nds;

    // Step 4: Allocate dynamic device memory
    const bool reuse_workspace = packed_fronts && d_nds_gidx;
    if (!reuse_workspace) {
        malloc_dynmem(cuda_streams, cuda_mempools, d_prior_gidx, d_last_gidx, d_nds_gidx,
                      d_ndsfv, d_expts_blk_min, d_expts_blk_amin, d_assoc_blkx_min, d_assoc_blkx_amin,
                      d_asdist, d_asrpts_idx,
                      d_sorted_keys_ping, d_sorted_keys_pong, d_sorted_lfidx_ping, d_sorted_lfidx_pong,
                      d_seg_head_idx, d_sorted_rpts_idx, d_niche_lf_rank, d_uint32_niching,
                      num_ndsdata, N_ref, M, !reference_cells && !simplex_h && !use_large_fronts(N), packed_fronts);
    }

    // Step 5: Extract indices and fitness values
    if (packed_fronts) {
        gather_packed_fronts(d_mixfv, d_prior_mask, d_last_mask, d_nds_gidx, d_ndsfv, N, M, num_ndsdata, exec_stream);
    } else {
        extract_ndsfit_mskidx(d_mixfv, d_prior_mask, d_last_mask, d_prior_gidx, d_last_gidx,
                              d_nds_gidx, d_ndsfv, num_ndsdata, M, N, exec_stream);
    }

    // Step 6: Compute ideal point from offspring
    get_idpts(d_offfv, d_idpts_off, M, N, exec_stream);
    update_idpts(d_idpts_last, d_idpts_off, d_idpts, M, exec_stream);

    if (N_rem > 0) {
        // Step 7a: Normalization
        const int normalization_status = execute_normalization(
            d_ndsfv, d_idpts, d_expts_blk_min, d_expts_blk_amin, d_expts_idx, d_expts, d_rcp_a,
            d_svdinfo, d_U, d_sigma, d_Vh, d_illcond, d_sigma_cross, d_ones, d_u, d_s, M, N_nds, exec_pool, exec_stream, previous_extremes);
        if (normalization_status != 0) throw std::invalid_argument("invalid NSGA-III normalization shape");

        // Step 7b: Association
        if (reference_cells) {
            reference_index::assign(reference_cells, d_nrps, d_ndsfv, d_asdist, d_asrpts_idx, N_ref, N_nds, M, exec_stream);
        } else if (simplex_h || use_large_fronts(N)) {
            execute_large_association(d_ndsfv, d_nrps, d_asdist, d_asrpts_idx,
                                      N_ref, M, N_nds, simplex_h, exec_pool, exec_stream);
        } else if (cosine_screen::fits(N_nds, N_ref, M)) {
            const auto run = M <= 16 ? cosine_screen::launch<1> :
                             M <= 32 ? cosine_screen::launch<2> : cosine_screen::launch<3>;
            run(d_ndsfv, d_nrps, d_assoc_blkx_min, d_assoc_blkx_amin, d_asdist, d_asrpts_idx,
                N_nds, N_ref, M, N_nds, N_nds, exec_stream, nullptr);
        } else {
            execute_association(d_ndsfv, d_nrps, d_assoc_blkx_min, d_assoc_blkx_amin, d_asdist, d_asrpts_idx, N_ref, M, N_nds, exec_stream);
        }

        // Step 7c: Niching
        execute_niching(rnd_seed, glb_rnd_offset, d_nds_gidx, d_asdist, d_asrpts_idx,
                        d_rho_prior, d_sorted_keys_ping, d_sorted_keys_pong, d_sorted_lfidx_ping, d_sorted_lfidx_pong,
                        d_seg_head_idx, d_sorted_rpts_idx, d_niche_lf_rank, d_uint32_niching, d_newpop_gidx,
                        num_ndsdata, N_ref, N, exec_pool, exec_stream, enable_h_save, true);

    } else {
        // The complete prefix fits exactly. Retain only its selected IDs.
        CUDA_CHECK(cudaMemcpyAsync(d_newpop_gidx, packed_fronts ? d_nds_gidx : d_prior_gidx,
                                   N * sizeof(int), cudaMemcpyDeviceToDevice, exec_stream));
    }

    // Release temporary selection buffers before rebuilding decision columns.
    if (!reuse_workspace) {
        free_dynmem(exec_stream, d_prior_gidx, d_last_gidx, d_nds_gidx,
                    d_ndsfv, d_expts_blk_min, d_expts_blk_amin, d_assoc_blkx_min, d_assoc_blkx_amin,
                    d_asdist, d_asrpts_idx,
                    d_sorted_keys_ping, d_sorted_keys_pong, d_sorted_lfidx_ping, d_sorted_lfidx_pong,
                    d_seg_head_idx, d_sorted_rpts_idx, d_niche_lf_rank, d_uint32_niching);
    }

    nsga3::update_iter_vars(d_mixpop, d_mixcv, d_mixfv, d_mixfronts, d_idpts, d_newpop_gidx,
                            next_parent ? *next_parent : d_pop, d_cv, d_fv, d_fronts, d_idpts_last,
                            D, M, N, exec_stream, next_parent ? d_pop.d_pop : nullptr, d_off.d_pop,
                            reinterpret_cast<unsigned*>(d_last_mask), row_map, replay != nullptr);
    if (mixed) CUDA_CHECK(cudaFreeAsync(mixed, exec_stream));
    if (replay) replay->gather(d_pop.d_pop, d_pop.d_bound, d_newpop_gidx, exec_stream);
    if (next_parent) std::swap(d_pop.d_pop, next_parent->d_pop);
    if (row_map && !replay && n_iter + 1 == N_iter) {
        if (row_map->paired)
            survivor_gather::materialize_paired(*row_map, d_pop.d_pop, d_off.d_pop, N, d_dominatee, exec_stream);
        else
            survivor_gather::materialize(*row_map, d_pop.d_pop, d_off.d_pop, N, D, exec_stream);
    }

    // Save final results at last iteration
    if (n_iter == N_iter - 1) {
        saveDeviceArrayToBin<float>("h_pop_final", d_pop.d_pop, size_t(N) * D, enable_h_save, exec_stream);
        saveDeviceArrayToBin<float>("h_fv_final", d_fv, size_t(M) * N, enable_h_save, exec_stream);
        saveDeviceArrayToBin<float>("h_cv_final", d_cv, N, enable_h_save, exec_stream);
        saveDeviceArrayToBin<int>("h_fronts_final", d_fronts, N, enable_h_save, exec_stream);
    }
}
// ============================================================================================================================================== //
// Runs variation, offspring evaluation, and selection, then refreshes parent fronts if CV activates for the next generation.
void nsga3_iterator(
    IMOPEvaluator& evaluator,            // update: object - borrowed problem evaluator; iteration state and evaluation workspace may change
    const NSGA3HyperParams& hp,          // input: object - algorithm hyperparameters; variation and sorting read the relevant fields
    PopData&       d_selpop,             // buffer: object - optional selected decisions (N, D); a null data pointer selects indexed SBX
    int*           d_fronts,             // update: (N,) - device parent front ranks
    int2*          d_mpl_rint,           // buffer: (N,) - device int2 tournament pairs with components in [0, N)
    int*           d_winner,             // buffer: (N,) - device tournament-winning parent indices
    float2*        d_xover_uniform_cco,  // buffer: (N / 2, D) - device float2 random pairs in [0, 1), one vector per crossed gene
    int*           d_xover_bool_cco,     // buffer: (N / 2, D) - device integer sign bits, each zero or one
    float2*        d_mut_uniform,        // buffer: (N, D) - device float2 pairs for mutation decision and polynomial displacement
    cudaStreamSync cuda_streams,         // input: object - borrowed execution/evaluation streams and dependency events
    cudaMemPools&  cuda_mempools,        // input: object - borrowed evaluation and execution allocation pools
    ull            rnd_seed,             // input: scalar - random seed; reproducibility also depends on offset and launch policy
    ull&           glb_rnd_offset,       // update: scalar - host random offset advanced by each launcher under its documented policy
    PopData&       d_pop,                // update: object - parent device decisions (N, D) and borrowed bounds; metadata is unchanged
    PopData&       d_off,                // output: object - allocated offspring decisions (N, D); bounds and metadata unchanged
    float*         d_cv,                 // update: (N,) - device parent raw constraint violations
    float*         d_offcv,              // output: (N,) - device offspring raw constraint violations
    float*         d_fv,                 // update: (M, N) - device parent objectives with physical row stride N
    float*         d_offfv,              // output: (M, N) - device offspring objectives with physical stride N
    PopData&       d_mixpop,             // buffer: object - allocated merged decisions (2 * N, D); parent rows precede offspring
    float*         d_mixcv,              // buffer: (2 * N,) - merged CV, allocated locally with mixed FV during replay
    float*         d_mixcv_quant,        // buffer: (N_mix,) - optional device quantized CV for sorting only; nullable, raw CV remains available
    float*         d_mixfv,              // buffer: (M, 2 * N) - merged objectives, null requests temporary replay storage
    nsga3::FrontSorter& sorter,          // update: run-local non-dominated sorting policy and counters
    int*           d_dominatee,          // scratch: (2 * N,) - permutation, reused for survivor metadata
    int*           d_mixfronts,          // output: (2 * N,) - merged ranks, local during replay
    int*           d_prior_mask,         // buffer: (N_mix,) - device integer mask for fronts preceding the cutoff; N_mix = 2 * N
    int*           d_last_mask,          // buffer: (N_mix,) - device integer mask for the cutoff front; N_mix = 2 * N
    int*           d_prior_gidx,         // buffer: (N_prior,) - merged-population indices for fronts before the cutoff; local pointer copy is allocated and freed here, incoming pointee unused
    int*           d_last_gidx,          // buffer: (N_last,) - merged-population indices for the cutoff front; local pointer copy is allocated and freed here, incoming pointee unused
    int*           d_nds_gidx,           // buffer: (N_nds,) - merged-population indices in prior-then-cutoff-front order; local pointer copy is allocated and freed here, incoming pointee unused
    float*         d_ndsfv,              // buffer: (M, N_nds) - objective-major candidate fitness matrix; local pointer copy is allocated and freed here, incoming pointee unused
    float*         d_idpts_last,         // update: (M,) - device historical ideal point, replaced by the componentwise minimum with offspring
    float*         d_idpts_off,          // buffer: (M,) - device offspring objective minima
    float*         d_idpts,              // buffer: (M,) - device combined ideal point retained after selection
    float*         d_expts_blk_min,      // buffer: (ceil(N_nds / 512), M) - blockwise minimum achievement scalarizing values; local pointer copy is allocated and freed here, incoming pointee unused
    int*           d_expts_blk_amin,     // buffer: (ceil(N_nds / 512), M) - candidate indices attaining blockwise minimum ASF values; local pointer copy is allocated and freed here, incoming pointee unused
    int*           d_expts_idx,          // buffer: (M,) - device extreme-point indices in selected-candidate column space
    float*         d_expts,              // buffer: (M, M) - device extreme points; row-major input overwritten by cuSOLVER SVD
    float*         d_rcp_a,              // buffer: (M,) - device reciprocal intercepts from legacy normalization
    int*           d_svdinfo,            // buffer: (1,) - device cuSOLVER convergence status
    float*         d_U,                  // buffer: (M, M) - device left singular vectors, cuSOLVER column-major storage
    float*         d_sigma,              // buffer: (M,) - device singular values
    float*         d_Vh,                 // buffer: (M, M) - device transposed right singular vectors, cuSOLVER column-major storage
    float*         d_obj_ranges,         // buffer: (M,) - unused compatibility workspace; this path calls legacy normalization
    int*           d_illcond,            // buffer: (1,) - device ill-conditioning flag from legacy normalization
    float*         d_pinv_threshold,     // buffer: (1,) - unused compatibility workspace for range-aware normalization
    float*         d_sigma_cross,        // buffer: (M,) - device thresholded reciprocal singular values
    const float*   d_ones,               // input: (M,) - device vector initialized to all ones
    float*         d_u,                  // buffer: (M,) - device U-transpose times the all-ones vector
    float*         d_s,                  // buffer: (M,) - device reciprocal-singular-value weighted intermediate vector
    float*         d_nrps,               // input: (M, N_ref) - objective-major device L2-normalized reference directions
    float*         d_assoc_blkx_min,     // buffer: (ceil(N_ref / 256), N_nds) - partial maximum fitness/reference cosines; local pointer copy is allocated and freed here, incoming pointee unused
    int*           d_assoc_blkx_amin,    // buffer: (ceil(N_ref / 256), N_nds) - reference indices attaining partial maximum cosines; local pointer copy is allocated and freed here, incoming pointee unused
    float*         d_asdist,             // buffer: (N_nds,) - candidate-to-associated-reference angles in radians; local pointer copy is allocated and freed here, incoming pointee unused
    int*           d_asrpts_idx,         // buffer: (N_nds,) - associated reference indices for candidates; local pointer copy is allocated and freed here, incoming pointee unused
    ull*           d_sorted_keys_ping,   // buffer: (N_last,) - primary radix-sort keys for cutoff-front niching; local pointer copy is allocated and freed here, incoming pointee unused
    ull*           d_sorted_keys_pong,   // buffer: (N_last,) - alternate radix-sort keys for cutoff-front niching; local pointer copy is allocated and freed here, incoming pointee unused
    int*           d_sorted_lfidx_ping,  // buffer: (N_last,) - primary sorted cutoff-front-local indices; local pointer copy is allocated and freed here, incoming pointee unused
    int*           d_sorted_lfidx_pong,  // buffer: (N_last,) - alternate sorted cutoff-front-local indices; local pointer copy is allocated and freed here, incoming pointee unused
    int*           d_seg_head_idx,       // buffer: (N_last,) - segment boundaries and propagated segment-head positions; local pointer copy is allocated and freed here, incoming pointee unused
    int*           d_sorted_rpts_idx,    // buffer: (N_last,) - reference IDs aligned with the sorted cutoff front; local pointer copy is allocated and freed here, incoming pointee unused
    int*           d_niche_lf_rank,      // buffer: (N_last,) - within-reference candidate rank used in virtual occupancy rounds; local pointer copy is allocated and freed here, incoming pointee unused
    uint*          d_uint32_niching,     // buffer: (N_last,) - random integer workspace for niching tie breaks; local pointer copy is allocated and freed here, incoming pointee unused
    int*           d_rho_prior,          // buffer: (N_ref,) - device prior-front occupancy per reference niche
    int*           d_newpop_gidx,        // buffer: (N,) - device selected merged-row indices; sorted in place before gathering
    int            n_iter,               // input: scalar - zero-based generation index; annealing clamps n_iter / N_iter to [0, 1]
    int            N_iter,               // input: scalar - positive total generation budget used as the annealing denominator
    int            N_ref,                // input: scalar - number of normalized reference directions
    int            D,                    // input: scalar - positive scalar decision-variable count and physical decision-row stride
    int            M,                    // input: scalar - positive objective count
    int            N,                    // input: scalar - positive even population capacity; merged arrays use N_mix = 2 * N
    const bool     print_time,           // input: scalar - compatibility timing flag; this implementation prints its final timing summary regardless
    const bool     enable_h_save,        // input: scalar - enables binary host snapshots at implemented capture points
    const bool     enable_snapshot,
    int* reference_cells,
    PopData* next_parent,  // optional destination for double-buffered survivor decisions
    survivor_gather::RowMap* row_map,  // optional in-place storage for sorted survivors
    float* previous_extremes,  // optional run-local (M*M + 1) SVD input cache, last word initially 0xffffffff
    int simplex_h,  // positive only for the standard single-layer 3D lattice
    nsga3::OffspringReplay* replay  // optional bounded-memory variation and survivor gather
)
{
    // Steps 1 and 2: Variation and evaluation. Both paths reserve the
    // same random subsequences and populate identical objective-major rows.
    evaluator.set_iteration_context(n_iter, N_iter);
    const bool fused = can_fuse_dtlz2(evaluator, N, M, D, enable_h_save);
    if (replay || fused) {
        cuda_streams.wait_fcalstream_done_and_execute(cuda_streams.exec_stream);
        if (replay) replay->materialize = n_iter + 1 == N_iter;
        if (fused) {
            launch_random_int2_kernel(d_mpl_rint, N, 0, N, rnd_seed, glb_rnd_offset, 256, cuda_streams.exec_stream);
            select_feasible_rows<<<(N + 255) / 256, 256, 0, cuda_streams.exec_stream>>>(
                d_fronts, d_mpl_rint, row_map ? row_map->current : nullptr, d_winner, N);
            CUDA_CHECK(cudaGetLastError());
            nsga3::OffspringReplay stored{};
            auto& plan = replay ? *replay : stored;
            plan.n = N;
            plan.d = D;
            plan.winners = d_winner;
            plan.pool = cuda_mempools.exec_pool;
            plan.slots = row_map && row_map->paired ? row_map->current : nullptr;
            plan.reserve(hp, n_iter, N_iter, rnd_seed, glb_rnd_offset);
            nsga3::launch_fused_dtlz2(plan, d_pop.d_pop, d_pop.d_bound, d_off.d_pop, d_offfv,
                                      cuda_streams.exec_stream);
            CUDA_CHECK(cudaMemsetAsync(d_offcv, 0, size_t(N) * sizeof(float), cuda_streams.exec_stream));
        } else {
            nsga3::run_mating_selection(rnd_seed, glb_rnd_offset, d_pop, d_fronts, d_cv, d_mpl_rint,
                                        d_winner, d_selpop, D, N, false, cuda_streams.exec_stream);
            replay->evaluate(cuda_streams, static_cast<MOEAStdTestEvaluator&>(evaluator), hp,
                             d_pop, d_offcv, d_offfv, n_iter, N_iter, rnd_seed, glb_rnd_offset);
        }
    } else {
        nsga3::run_ga_operators(cuda_streams, rnd_seed, glb_rnd_offset, hp, d_pop,
                                d_selpop, d_fronts, d_cv, d_mpl_rint, d_winner,
                                d_xover_uniform_cco, d_xover_bool_cco, d_mut_uniform,
                                d_off, n_iter, N_iter, D, N, print_time, enable_h_save, row_map);
        evaluator.evaluate(cuda_streams, d_off, d_offcv, d_offfv);
    }
    saveDeviceArrayToBin<float>("h_offfv", d_offfv, size_t(M) * N, enable_h_save, cuda_streams.exec_stream);

    // Step 3: Environmental selection
    nsga3::run_environmental_selection(
        cuda_streams, cuda_mempools, rnd_seed, glb_rnd_offset, hp,
        d_fronts,
        d_pop, d_off, d_cv, d_offcv, d_fv, d_offfv,
        d_mixpop, d_mixcv, d_mixcv_quant, d_mixfv,
        sorter, d_dominatee, d_mixfronts,
        d_prior_mask, d_last_mask, d_prior_gidx, d_last_gidx, d_nds_gidx, d_ndsfv,
        d_idpts_last, d_idpts_off, d_idpts,
        d_expts_blk_min, d_expts_blk_amin, d_expts_idx, d_expts, d_rcp_a, d_svdinfo, d_U, d_sigma, d_Vh, d_obj_ranges, d_illcond, d_pinv_threshold, d_sigma_cross, d_ones, d_u, d_s,
        d_nrps, d_assoc_blkx_min, d_assoc_blkx_amin, d_asdist, d_asrpts_idx,
        d_sorted_keys_ping, d_sorted_keys_pong, d_sorted_lfidx_ping, d_sorted_lfidx_pong, d_seg_head_idx, d_sorted_rpts_idx, d_niche_lf_rank, d_uint32_niching, d_rho_prior, d_newpop_gidx,
        n_iter, N_iter, N_ref, D, M, N, print_time, enable_h_save, enable_snapshot, reference_cells, next_parent, row_map, previous_extremes, simplex_h, replay);

    if (evaluator.prepare_parent_cv(cuda_streams, d_pop, d_fv, d_cv, n_iter + 1, N)) {
        rank_parents(cuda_streams, cuda_mempools.exec_pool, hp, sorter, d_cv, d_fv, d_fronts, M, N, n_iter + 1);
    }
}
// ============================================================================================================================================== //
// Runs NSGA-III with a borrowed or explicitly transferred initial population.
void cuda_nsga3(
    cudaStreamSync&  cuda_streams,   // update: object - caller stream/event bundle, synchronized and destroyed before return
    cudaMemPools&    cuda_mempools,  // input: object - borrowed evaluation and execution allocation pools
    RNDManager&      rnd_mgr,        // update: object - borrowed seed and host random offset manager
    PopInitData&     d_pop_init,     // input: object - initial decisions and bounds, borrowed unless consume_initial is set
    IMOPEvaluator&   evaluator,      // update: object - borrowed problem evaluator; iteration state and evaluation workspace may change
    const NSGA3HyperParams& hp,      // input: object - algorithm hyperparameters; variation and sorting read the relevant fields
    const int  N,                    // input: scalar - positive even population capacity; merged arrays use N_mix = 2 * N
    const int  M,                    // input: scalar - positive objective count
    const int  N_iter,               // input: scalar - positive total generation budget used as the annealing denominator
    const int  N_prt,                // input: scalar - positive generation interval for progress messages
    const bool print_time,           // input: scalar - compatibility timing flag; this implementation prints its final timing summary regardless
    const bool enable_h_save,        // input: scalar - enables binary host snapshots at implemented capture points
    const bool enable_snapshot,      // compatibility flag
    const bool consume_initial,  // transfer the initial device buffers into the parent population
    const bool low_memory,       // recompute selected child columns instead of storing all children
    nsga3::SortMode sort_mode   // exact linear-space ranking or legacy benchmark
)
{
    cudaStream_t&  fcal_stream = cuda_streams.fcal_stream;
    cudaStream_t&  exec_stream = cuda_streams.exec_stream;
    cudaMemPool_t& fcal_pool   = cuda_mempools.fcal_pool;
    cudaMemPool_t& exec_pool   = cuda_mempools.exec_pool;

    const int D = d_pop_init.D;
    nsga3::validate_population_shape(N, M, D);
    if (low_memory && (typeid(evaluator) != typeid(MOEAStdTestEvaluator) || enable_h_save ||
                       !use_large_fronts(N) || D <= nsga3::OffspringReplay::strip ||
                       !packed_float2_stride(size_t(N / 2) * D, 256) ||
                       !packed_float2_stride(size_t(N) * D, 128)))
        throw std::invalid_argument("low-memory variation requires a large standard run with packed Philox and no snapshots");

    // Initialize CUDA linear algebra libraries
    CuSolverManager::initialize();
    CuBlasManager::initialize();

    // Warmup GPU and libraries
    warmup_cuda_libraries();

    cuda_streams.sync_with_all_streams(0);
    print_cv_quant_startup_status(hp);

    // Initialize population
    PopData d_pop(N, D);
    if (consume_initial) {
        d_pop = std::move(static_cast<PopData&>(d_pop_init));
    } else {
        d_pop.mallocfrompool(exec_pool, exec_stream);
        CUDA_CHECK(cudaMemcpyAsync(d_pop.d_pop, d_pop_init.d_pop, size_t(N) * D * FLOAT_SIZE, cudaMemcpyDeviceToDevice, exec_stream));
        CUDA_CHECK(cudaMemcpyAsync(d_pop.d_bound, d_pop_init.d_bound, 2 * D * FLOAT_SIZE, cudaMemcpyDeviceToDevice, exec_stream));
    }

    // Allocate fv & cv for parent and offspring
    float* d_cv    = nullptr;
    float* d_offcv = nullptr;
    float* d_fv    = nullptr;
    float* d_offfv = nullptr;
    CUDA_CHECK(cudaMallocFromPoolAsync(&d_cv,          N  * FLOAT_SIZE, fcal_pool, fcal_stream));
    CUDA_CHECK(cudaMallocFromPoolAsync(&d_offcv,       N  * FLOAT_SIZE, fcal_pool, fcal_stream));
    CUDA_CHECK(cudaMallocFromPoolAsync(&d_fv,    size_t(M) * N * FLOAT_SIZE, fcal_pool, fcal_stream));
    CUDA_CHECK(cudaMallocFromPoolAsync(&d_offfv, size_t(M) * N * FLOAT_SIZE, fcal_pool, fcal_stream));
    CUDA_CHECK(cudaMemsetAsync(d_cv,    0, N * FLOAT_SIZE, fcal_stream));
    CUDA_CHECK(cudaMemsetAsync(d_offcv, 0, N * FLOAT_SIZE, fcal_stream));

    int*   d_fronts     = nullptr;
    nsga3::FrontSorter sorter{sort_mode, hp.sparse_ratio, enable_h_save};

    // Initial non-dominated sorting
    evaluator.set_iteration_context(-1, N_iter);
    nsga3_ndsort_init(cuda_streams, cuda_mempools, evaluator,
                      d_pop, hp, d_cv, d_fv, d_fronts, sorter,
                      M, N, print_time, enable_h_save);
    if (evaluator.prepare_parent_cv(cuda_streams, d_pop, d_fv, d_cv, 0, N)) {
        rank_parents(cuda_streams, cuda_mempools.exec_pool, hp, sorter, d_cv, d_fv, d_fronts, M, N, 0);
    }

    // Keep the front validation on the device, including for a full
    // initial population of tens of millions of rows.
    int* checks;
    CUDA_CHECK(cudaMallocFromPoolAsync(&checks, 2 * sizeof(int), exec_pool, exec_stream));
    CUDA_CHECK(cudaMemsetAsync(checks, 0, 2 * sizeof(int), exec_stream));
    check_fronts<<<(N + 255) / 256, 256, 0, exec_stream>>>(d_fronts, N, checks);
    int host_checks[2];
    CUDA_CHECK(cudaMemcpyAsync(host_checks, checks, sizeof(host_checks), cudaMemcpyDeviceToHost, exec_stream));
    CUDA_CHECK(cudaFreeAsync(checks, exec_stream));
    CUDA_CHECK(cudaStreamSynchronize(exec_stream));
    printf("[CHECK] Unassigned fronts: %d, Max front: %d\n", host_checks[0], host_checks[1]);
    if (host_checks[0]) throw std::runtime_error("incomplete initial NSGA-III ranking");

    // A complete 3D lattice can be scored directly even below the large
    // population threshold. This also avoids overflowing fixed cell lists.
    const auto [h, layer_count] = single_simplex_layer(N, M);
    const bool device_layer = h && !enable_h_save && (use_large_fronts(N) || (M == 3 && N >= 16384));
    int N_ref = layer_count;
    std::vector<float> h_rps, h_nrps;
    if (!device_layer) {
        std::tie(h_rps, h_nrps, N_ref) = initialize_refpts(N, M);
        saveHostVectorToBin<float>("h_rps", h_rps, size_t(M) * N_ref, enable_h_save);
        saveHostVectorToBin<float>("h_nrps", h_nrps, size_t(M) * N_ref, enable_h_save);
    }
    std::cout << "N_ref is " << N_ref << std::endl;
    float* d_nrps = nullptr;
    const size_t reference_bytes = size_t(M) * N_ref * FLOAT_SIZE;
    CUDA_CHECK(cudaMallocFromPoolAsync(&d_nrps, reference_bytes, exec_pool, exec_stream));
    if (device_layer) generate_simplex_directions(d_nrps, h, N_ref, M, exec_stream);
    else CUDA_CHECK(cudaMemcpyAsync(d_nrps, h_nrps.data(), reference_bytes, cudaMemcpyHostToDevice, exec_stream));

    const int simplex_h = M == 3 && (device_layer || use_large_fronts(N)) ? h : 0;
    int* reference_cells = simplex_h ? nullptr : reference_index::create(d_nrps, N_ref, M, exec_pool, exec_stream);

    // Compute initial ideal points
    float* d_idpts_last = nullptr;
    CUDA_CHECK(cudaMallocFromPoolAsync(&d_idpts_last, M * FLOAT_SIZE, exec_pool, exec_stream));
    get_idpts(d_fv, d_idpts_last, M, N, exec_stream);
    saveDeviceArrayToBin<float>("h_idpt_last_init", d_idpts_last, M, enable_h_save, exec_stream);

    // ===== Allocate memory for genetic operators =====
    // Tournament Selection
    PopData d_selpop(N, D);
    // The internal SBX path reads selected parent indices directly.
    int2*  d_mpl_rint = nullptr;
    int*   d_winner   = nullptr;
    CUDA_CHECK(cudaMallocFromPoolAsync(&d_mpl_rint, N * INT2_SIZE,  exec_pool, exec_stream));
    CUDA_CHECK(cudaMallocFromPoolAsync(&d_winner,   N * INT_SIZE,   exec_pool, exec_stream));

    // Survivor gathering reads the two decision matrices directly.
    const int N_mix = 2 * N;
    PopData d_mixpop(N_mix, D);
    PopData next_parent(N, D);
    // Keep parents contiguous for evaluators that may read their decisions.
    const bool mapped_replay = low_memory && can_fuse_dtlz2(evaluator, N, M, D, enable_h_save) &&
        N <= (1 << 25) &&
        packed_float2_stride(size_t(N) * D, 128) == gpu::models::rtx6000pro::MAX_THREADS &&
        packed_float2_stride(size_t(N / 2) * D, 256) == gpu::models::rtx6000pro::MAX_THREADS;
    const bool indexed_rows = (!low_memory || mapped_replay) && typeid(evaluator) == typeid(MOEAStdTestEvaluator) &&
        nsga3::use_indexed_parents(N, D, static_cast<MOEAStdTestEvaluator&>(evaluator).d_auxdata.mop_type);
    survivor_gather::RowMap row_map;
    row_map.paired = !low_memory && indexed_rows && can_fuse_dtlz2(evaluator, N, M, D, enable_h_save);
    if (indexed_rows) survivor_gather::initialize(row_map, row_map.paired ? N_mix : N, exec_pool, exec_stream);
    else if (!low_memory) next_parent.mallocfrompool_pop(exec_pool, exec_stream);
    PopData d_off(N, D);
    nsga3::OffspringReplay replay{};
    if (low_memory) {
        replay.n = N;
        replay.d = D;
        replay.winners = d_winner;
        replay.pool = exec_pool;
        replay.row_map = indexed_rows ? &row_map : nullptr;
        replay.workspace = reinterpret_cast<int*>(d_mpl_rint);
    } else {
        d_off.mallocfrompool_pop(exec_pool, exec_stream);
    }

    // Random arrays for SBX & polynomial mutation (CNSGA3 style: float2*)
    const size_t tot_genes_half = size_t(N / 2) * D;
    const size_t tot_genes      = size_t(N) * D;
    // Offspring arrays
    float* d_idpts_off = nullptr;
    float* d_idpts     = nullptr;
    CUDA_CHECK(cudaMallocFromPoolAsync(&d_idpts_off, M * FLOAT_SIZE, exec_pool, exec_stream));
    CUDA_CHECK(cudaMallocFromPoolAsync(&d_idpts,     M * FLOAT_SIZE, exec_pool, exec_stream));

    // Mixed population
    const bool cv_quant_enabled = cv_quant_enabled_for_ndsort(hp);

    float* d_mixcv = nullptr;
    float* d_mixcv_quant = nullptr;
    if (!low_memory) CUDA_CHECK(cudaMallocFromPoolAsync(&d_mixcv, N_mix * FLOAT_SIZE, exec_pool, exec_stream));
    if (cv_quant_enabled) {
        CUDA_CHECK(cudaMallocFromPoolAsync(&d_mixcv_quant, N_mix * FLOAT_SIZE, exec_pool, exec_stream));
    }

    float* d_mixfv = nullptr;
    if (!low_memory) CUDA_CHECK(cudaMallocFromPoolAsync(&d_mixfv, size_t(M) * N_mix * FLOAT_SIZE, exec_pool, exec_stream));

    // ===== Allocate memory for non-dominated sorting =====
    int* d_dominatee = nullptr;
    int* d_mixfronts = nullptr;
    const size_t pairs_cap_bytes = sorter.prepare(M, N, exec_pool, exec_stream);
    const size_t mutation_count = packed_float2_stride(tot_genes, 128) ? 0 : size_t(tot_genes);
    const size_t crossover_count = packed_float2_stride(tot_genes_half, 256) ? 0 : size_t(tot_genes_half);
    const size_t variation_bytes = crossover_count * (sizeof(float2) + sizeof(int))
                                 + mutation_count * sizeof(float2);
    const size_t workspace_bytes = std::max(variation_bytes, pairs_cap_bytes);
    float2* variation_workspace = nullptr;
    if (workspace_bytes) CUDA_CHECK(cudaMallocFromPoolAsync(&variation_workspace, workspace_bytes, exec_pool, exec_stream));
    if (pairs_cap_bytes) sorter.pairs = reinterpret_cast<int*>(variation_workspace);
    float2* d_xover_uniform_cco = crossover_count ? variation_workspace : nullptr;
    float2* d_mut_uniform = mutation_count ? variation_workspace + crossover_count : nullptr;
    int* d_xover_bool_cco = crossover_count ? reinterpret_cast<int*>(variation_workspace + crossover_count + mutation_count) : nullptr;
    // The same 2N integers serve tournament pairs, then the sorter's
    // permutation, then temporary survivor metadata on this stream.
    const bool share_selection = sorter.legacy() ? use_large_fronts(N) || (M == 3 && N >= 16384)
                                                 : N_mix >= 128 && N_ref <= N;
    if (share_selection) d_dominatee = reinterpret_cast<int*>(d_mpl_rint);
    else CUDA_CHECK(cudaMallocFromPoolAsync(&d_dominatee, N_mix * INT_SIZE, exec_pool, exec_stream));
    if (!low_memory) CUDA_CHECK(cudaMallocFromPoolAsync(&d_mixfronts, N_mix * INT_SIZE, exec_pool, exec_stream));

    // ===== Allocate memory for niching =====
    int* d_prior_mask = nullptr;
    int* d_last_mask  = nullptr;
    const int mask_entries = N_mix >= 128 ? 2 * ((N_mix + WS - 1) / WS) + 2 : N_mix;
    // Once the mixed sort has finished, its 2N scratch can hold N_ref
    // occupancies (N_ref <= N) and both packed masks, including prefixes.
    if (share_selection) {
        d_prior_mask = d_dominatee + N;
        d_last_mask = d_prior_mask + mask_entries;
    } else {
        CUDA_CHECK(cudaMallocFromPoolAsync(&d_prior_mask, mask_entries * INT_SIZE, exec_pool, exec_stream));
        CUDA_CHECK(cudaMallocFromPoolAsync(&d_last_mask, mask_entries * INT_SIZE, exec_pool, exec_stream));
    }

    // Normalization
    const size_t square_matrix_bytes = size_t(M) * M * FLOAT_SIZE;
    int*   d_expts_idx  = nullptr;
    float* d_expts      = nullptr;
    CUDA_CHECK(cudaMallocFromPoolAsync(&d_expts_idx,     M  *   INT_SIZE, exec_pool, exec_stream));
    const size_t cache_bytes = M <= 64 && N_iter > 1 ? square_matrix_bytes + sizeof(int) : 0;
    CUDA_CHECK(cudaMallocFromPoolAsync(&d_expts, square_matrix_bytes + cache_bytes, exec_pool, exec_stream));
    float* previous_extremes = cache_bytes ? d_expts + M * M : nullptr;
    if (cache_bytes) CUDA_CHECK(cudaMemsetAsync(previous_extremes, 0xff, cache_bytes, exec_stream));

    int*   d_svdinfo    = nullptr;
    float* d_U          = nullptr;
    float* d_sigma      = nullptr;
    float* d_Vh         = nullptr;
    CUDA_CHECK(cudaMallocFromPoolAsync(&d_svdinfo,               INT_SIZE, exec_pool, exec_stream));
    CUDA_CHECK(cudaMallocFromPoolAsync(&d_U,    square_matrix_bytes, exec_pool, exec_stream));
    CUDA_CHECK(cudaMallocFromPoolAsync(&d_sigma,         M  * FLOAT_SIZE, exec_pool, exec_stream));
    CUDA_CHECK(cudaMallocFromPoolAsync(&d_Vh,   square_matrix_bytes, exec_pool, exec_stream));

    float* d_u              = nullptr;
    float* d_s              = nullptr;
    int*   d_illcond        = nullptr;
    float* d_sigma_cross    = nullptr;
    CUDA_CHECK(cudaMallocFromPoolAsync(&d_u,             M * FLOAT_SIZE, exec_pool, exec_stream));
    CUDA_CHECK(cudaMallocFromPoolAsync(&d_s,             M * FLOAT_SIZE, exec_pool, exec_stream));
    CUDA_CHECK(cudaMallocFromPoolAsync(&d_illcond,             INT_SIZE, exec_pool, exec_stream));
    CUDA_CHECK(cudaMallocFromPoolAsync(&d_sigma_cross,   M * FLOAT_SIZE, exec_pool, exec_stream));

    std::vector<float> h_ones(M, 1.0f);
    float* d_ones = nullptr;
    CUDA_CHECK(cudaMallocFromPoolAsync(&d_ones,      M * FLOAT_SIZE, exec_pool, exec_stream));
    CUDA_CHECK(cudaMemcpyAsync(d_ones, h_ones.data(), M * FLOAT_SIZE, cudaMemcpyHostToDevice, exec_stream));

    float* d_rcp_a = nullptr;
    CUDA_CHECK(cudaMallocFromPoolAsync(&d_rcp_a, M * FLOAT_SIZE, exec_pool, exec_stream));

    // Niche count arrays
    int* d_rho_prior      = nullptr;
    int* d_newpop_gidx    = nullptr;

    if (share_selection) d_rho_prior = d_dominatee;
    else CUDA_CHECK(cudaMallocFromPoolAsync(&d_rho_prior, N_ref * INT_SIZE, exec_pool, exec_stream));
    // Replay still needs winners during the gather. With stored children
    // their last use is in variation, before niching emits selected IDs.
    if (share_selection && !low_memory) d_newpop_gidx = d_winner;
    else CUDA_CHECK(cudaMallocFromPoolAsync(&d_newpop_gidx, N * INT_SIZE, exec_pool, exec_stream));

    // Dynamic allocation pointers (allocated/freed per iteration)
    int*   d_prior_gidx        = nullptr;
    int*   d_last_gidx         = nullptr;
    int*   d_nds_gidx          = nullptr;
    float* d_ndsfv             = nullptr;
    float* d_expts_blk_min     = nullptr;
    int*   d_expts_blk_amin    = nullptr;
    float* d_assoc_blkx_min    = nullptr;
    int*   d_assoc_blkx_amin   = nullptr;
    float* d_asdist            = nullptr;
    int*   d_asrpts_idx        = nullptr;
    ull*   d_sorted_keys_ping  = nullptr;
    ull*   d_sorted_keys_pong  = nullptr;
    int*   d_sorted_lfidx_ping = nullptr;
    int*   d_sorted_lfidx_pong = nullptr;
    int*   d_seg_head_idx      = nullptr;
    int*   d_sorted_rpts_idx   = nullptr;
    int*   d_niche_lf_rank     = nullptr;
    uint*  d_uint32_niching    = nullptr;

    // ===== Main evolutionary loop =====
    // Each of these buffers is bounded by the merged population. Allocate once
    // and reuse the same addresses for indexed and tiled association.
    // At large N, rank storage, the right-sized cutoff front, and the
    // replay slab can reuse the same pages in stream order.
    const bool reuse_workspace = N_mix >= 128 && !use_large_fronts(N);
    if (reuse_workspace) {
        const NumNDSData max_counts{0, N_mix, N, N_mix};
        malloc_dynmem(cuda_streams, cuda_mempools, d_prior_gidx, d_last_gidx, d_nds_gidx,
                      d_ndsfv, d_expts_blk_min, d_expts_blk_amin, d_assoc_blkx_min, d_assoc_blkx_amin,
                      d_asdist, d_asrpts_idx,
                      d_sorted_keys_ping, d_sorted_keys_pong, d_sorted_lfidx_ping, d_sorted_lfidx_pong,
                      d_seg_head_idx, d_sorted_rpts_idx, d_niche_lf_rank, d_uint32_niching,
                      max_counts, N_ref, M, !reference_cells && !simplex_h && !use_large_fronts(N), true);
    }
    Timer total_timer;
    nsga_iteration_start_output("nsga3");
    const ull rnd_seed = rnd_mgr.get_seed();

    runner::RunTrace trace(N_iter, exec_stream);
    for (int n_iter = 0; n_iter < N_iter; n_iter++) {
        nsga3_iterator(
            evaluator, hp,
            d_selpop, d_fronts, d_mpl_rint, d_winner,
            d_xover_uniform_cco, d_xover_bool_cco, d_mut_uniform,
            cuda_streams, cuda_mempools, rnd_seed, rnd_mgr.get_offset_ref(),
            d_pop, d_off, d_cv, d_offcv, d_fv, d_offfv,
            d_mixpop, d_mixcv, d_mixcv_quant, d_mixfv,
            sorter, d_dominatee, d_mixfronts,
            d_prior_mask, d_last_mask, d_prior_gidx, d_last_gidx, d_nds_gidx, d_ndsfv,
            d_idpts_last, d_idpts_off, d_idpts,
            d_expts_blk_min, d_expts_blk_amin, d_expts_idx, d_expts, d_rcp_a, d_svdinfo, d_U, d_sigma, d_Vh, nullptr, d_illcond, nullptr, d_sigma_cross, d_ones, d_u, d_s,
            d_nrps, d_assoc_blkx_min, d_assoc_blkx_amin, d_asdist, d_asrpts_idx,
            d_sorted_keys_ping, d_sorted_keys_pong, d_sorted_lfidx_ping, d_sorted_lfidx_pong, d_seg_head_idx, d_sorted_rpts_idx, d_niche_lf_rank, d_uint32_niching, d_rho_prior, d_newpop_gidx,
            n_iter, N_iter, N_ref, D, M, N, print_time, enable_h_save, enable_snapshot, reference_cells,
            (indexed_rows || low_memory) ? nullptr : &next_parent, indexed_rows ? &row_map : nullptr,
            previous_extremes, simplex_h, low_memory ? &replay : nullptr);

        trace.mark(n_iter + 1);
        if ((n_iter + 1) % N_prt == 0 || n_iter == N_iter - 1) {
            std::cout << "Iteration " << n_iter + 1 << " is done." << std::endl;
        }
    }

    CUDA_CHECK(cudaStreamSynchronize(exec_stream));
    double total_time_ms     = total_timer.elapsed_ms();
    trace.save(d_fv, d_cv, N, M, N, N_ref);
    double avg_time_per_iter = total_time_ms / N_iter;

    std::cout << "\n=== Timing Summary ===\n";
    std::cout << "Population size: " << N << "\n";
    std::cout << "Total iterations: " << N_iter << "\n";
    std::cout << "Total time: " << std::fixed << std::setprecision(3) << (total_time_ms / 1000.0) << " s\n";
    std::cout << "Average time per iteration: " << std::fixed << std::setprecision(3) << avg_time_per_iter << " ms\n";

    if (reuse_workspace) {
        free_dynmem(exec_stream, d_prior_gidx, d_last_gidx, d_nds_gidx,
                    d_ndsfv, d_expts_blk_min, d_expts_blk_amin, d_assoc_blkx_min, d_assoc_blkx_amin,
                    d_asdist, d_asrpts_idx,
                    d_sorted_keys_ping, d_sorted_keys_pong, d_sorted_lfidx_ping, d_sorted_lfidx_pong,
                    d_seg_head_idx, d_sorted_rpts_idx, d_niche_lf_rank, d_uint32_niching);
    }
    // ===== Memory cleanup =====
    CUDA_CHECK(cudaFreeAsync(d_pop.d_pop,         exec_stream));
    CUDA_CHECK(cudaFreeAsync(d_pop.d_bound,       exec_stream));
    if (row_map.storage) CUDA_CHECK(cudaFreeAsync(row_map.storage, exec_stream));
    if (next_parent.d_pop) CUDA_CHECK(cudaFreeAsync(next_parent.d_pop, exec_stream));
    if (d_off.d_pop) CUDA_CHECK(cudaFreeAsync(d_off.d_pop, exec_stream));
    if (reference_cells) CUDA_CHECK(cudaFreeAsync(reference_cells, exec_stream));
    CUDA_CHECK(cudaFreeAsync(d_nrps,              exec_stream));
    CUDA_CHECK(cudaFreeAsync(d_idpts_last,        exec_stream));
    CUDA_CHECK(cudaFreeAsync(d_idpts,             exec_stream));
    CUDA_CHECK(cudaFreeAsync(d_ones,              exec_stream));
    CUDA_CHECK(cudaFreeAsync(d_idpts_off,         exec_stream));
    CUDA_CHECK(cudaFreeAsync(d_mpl_rint,          exec_stream));
    CUDA_CHECK(cudaFreeAsync(d_winner,            exec_stream));
    CUDA_CHECK(cudaFreeAsync(d_fronts,            exec_stream));

    if (d_mixfv) CUDA_CHECK(cudaFreeAsync(d_mixfv,           exec_stream));
    if (d_mixcv) CUDA_CHECK(cudaFreeAsync(d_mixcv,           exec_stream));
    if (d_mixcv_quant) {
        CUDA_CHECK(cudaFreeAsync(d_mixcv_quant, exec_stream));
    }

    if (d_mixfronts) CUDA_CHECK(cudaFreeAsync(d_mixfronts,       exec_stream));
    if (!share_selection) {
        CUDA_CHECK(cudaFreeAsync(d_prior_mask, exec_stream));
        CUDA_CHECK(cudaFreeAsync(d_last_mask, exec_stream));
        CUDA_CHECK(cudaFreeAsync(d_rho_prior, exec_stream));
    }

    CUDA_CHECK(cudaFreeAsync(d_expts_idx,       exec_stream));
    CUDA_CHECK(cudaFreeAsync(d_expts,           exec_stream));
    CUDA_CHECK(cudaFreeAsync(d_svdinfo,         exec_stream));
    CUDA_CHECK(cudaFreeAsync(d_U,               exec_stream));
    CUDA_CHECK(cudaFreeAsync(d_sigma,           exec_stream));
    CUDA_CHECK(cudaFreeAsync(d_Vh,              exec_stream));
    CUDA_CHECK(cudaFreeAsync(d_illcond,         exec_stream));
    CUDA_CHECK(cudaFreeAsync(d_rcp_a,           exec_stream));
    CUDA_CHECK(cudaFreeAsync(d_u,               exec_stream));
    CUDA_CHECK(cudaFreeAsync(d_s,               exec_stream));
    CUDA_CHECK(cudaFreeAsync(d_sigma_cross,     exec_stream));

    if (variation_workspace) CUDA_CHECK(cudaFreeAsync(variation_workspace, exec_stream));
    if (sorter.mask) CUDA_CHECK(cudaFreeAsync(sorter.mask, exec_stream));
    if (!share_selection) CUDA_CHECK(cudaFreeAsync(d_dominatee, exec_stream));

    if (!share_selection || low_memory) CUDA_CHECK(cudaFreeAsync(d_newpop_gidx, exec_stream));

    CUDA_CHECK(cudaFreeAsync(sorter.assigned, exec_stream));
    if (sorter.edges) CUDA_CHECK(cudaFreeAsync(sorter.edges, exec_stream));
    if (sorter.flag) CUDA_CHECK(cudaFreeAsync(sorter.flag, exec_stream));

    CUDA_CHECK(cudaFreeAsync(d_fv,    fcal_stream));
    CUDA_CHECK(cudaFreeAsync(d_cv,    fcal_stream));
    CUDA_CHECK(cudaFreeAsync(d_offfv, fcal_stream));
    CUDA_CHECK(cudaFreeAsync(d_offcv, fcal_stream));

    cleanup_normalization_handle_pool();

    // Destroy CUDA streams


    // Cleanup CUDA libraries
    CuSolverManager::cleanup();
}
