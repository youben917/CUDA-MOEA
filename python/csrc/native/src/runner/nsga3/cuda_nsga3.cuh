#pragma once

namespace survivor_gather { struct RowMap; }
namespace nsga3 {
struct OffspringReplay;
struct FrontSorter;
enum class SortMode { Unified, Tree, Legacy, Owim };
inline constexpr SortMode default_sort_mode = SortMode::Tree;
}

#include <tuple>
#include <vector>
#include <chrono>
#include <fstream>
#include <iomanip>
#include <functional>
#include <type_traits>

#include "cuda_moea/core/cuda/cuda_globals.cuh"
#include "runner/cuda_algo_hyperparams.cuh"
#include "cuda_moea/problem/dtlz/evaluator_adapter_base.cuh"

namespace cuda_moea {

// Carries the progress threshold used to delay NSGA-III constraint activation.
struct RunConfig {
    float cv_activation_ratio = 0.75f; // scalar - activation progress fraction; evaluator clamps it to [0, 1]
};

} // namespace cuda_moea
// ==================================================================================================================== //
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
);
// ==================================================================================================================== //
namespace nsga3 {

// Waits for evaluation, selects parents, and queues annealed SBX and polynomial mutation.
void run_ga_operators(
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
    survivor_gather::RowMap* row_map = nullptr  // optional in-place storage for sorted survivors
);
// ==================================================================================================================== //
// Merges parents and offspring, ranks and niches candidates, then updates the selected parents and retained ideal point.
void run_environmental_selection(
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
    int* reference_cells = nullptr,
    PopData* next_parent = nullptr,  // optional destination for double-buffered survivor decisions
    survivor_gather::RowMap* row_map = nullptr,  // optional in-place storage for sorted survivors
    float* previous_extremes = nullptr,  // optional run-local (M*M + 1) SVD input cache, last word initially 0xffffffff
    int simplex_h = 0,  // positive only for the standard single-layer 3D lattice
    nsga3::OffspringReplay* replay = nullptr  // optional bounded-memory variation and survivor gather
);

} // namespace nsga3

// ==================================================================================================================== //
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
    int* reference_cells = nullptr,
    PopData* next_parent = nullptr,  // optional destination for double-buffered survivor decisions
    survivor_gather::RowMap* row_map = nullptr,  // optional in-place storage for sorted survivors
    float* previous_extremes = nullptr,  // optional run-local (M*M + 1) SVD input cache, last word initially 0xffffffff
    int simplex_h = 0,  // positive only for the standard single-layer 3D lattice
    nsga3::OffspringReplay* replay = nullptr  // optional bounded-memory variation and survivor gather
);
// ==================================================================================================================== //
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
    const bool consume_initial = false,  // transfer the initial device buffers into the parent population
    const bool low_memory = false,       // recompute selected child columns instead of storing all children
    nsga3::SortMode sort_mode = nsga3::default_sort_mode  // hierarchical dominance queries by default
);
// ==================================================================================================================== //
