#pragma once

namespace survivor_gather { struct RowMap; }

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
#include "cuda_moea/problem/dtlz/dtlz_kernels.cuh"

namespace rvea {

// Waits for evaluation, selects parents, and queues annealed SBX and polynomial mutation.
void run_ga_operators(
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
    const int* d_active = nullptr,  // optional device live prefix length, overrides N_active
    survivor_gather::RowMap* row_map = nullptr  // optional in-place storage for sorted survivors
);

// Merges populations, partitions by reference direction, selects APD/CV winners, gathers active parents, and adapts references.
void run_environmental_selection(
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
    int* reference_cells = nullptr,
    PopData* next_parent = nullptr,  // optional destination for double-buffered survivor decisions
    const int* d_active = nullptr,  // optional device live prefix length, overrides N_active
    survivor_gather::RowMap* row_map = nullptr  // optional in-place storage for sorted survivors
);

} // namespace rvea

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
    int* reference_cells = nullptr,
    PopData* next_parent = nullptr,  // optional destination for double-buffered survivor decisions
    const int* d_active = nullptr,  // optional device live prefix length, overrides N_active
    survivor_gather::RowMap* row_map = nullptr  // optional in-place storage for sorted survivors
);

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
    bool                    consume_initial = false, // opt in to transferring ownership of the initial population
    bool                    low_memory = false  // replay selected offspring instead of storing their decision matrix
);
