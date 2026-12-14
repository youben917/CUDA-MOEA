#pragma once

#include "cuda_moea/core/cuda/cuda_globals.cuh"
#include "cuda_moea/core/cuda/cuda_manager.cuh"
// ================================================================================================================= //
// The population size here is the parent count, before merging offspring.
inline bool use_large_fronts(int n) { return n > 65536; }

// Complete graph storage has no COO capacity limit. Grouped ranks require full thread blocks.
inline bool use_front_graph(int m, int n) {
    return m >= 4 && m <= 64 && n >= 4096 && n <= 65536 && n % 128 == 0;
}

// Only the legacy implementation can report or force a propagation queue.
bool ndsort_propagation_requested();

// Hierarchical queries a live dominance index in every dimension.
// Adaptive retains the earlier 2D prefix and 3D grid for comparisons.
// Owim bypasses both low-dimensional specializations for m >= 2. Rejected
// or memory-limited mask indices still use the general exact point tree.
enum class FrontIndex { Hierarchical, Adaptive, Owim };

namespace nsga3 {
// Both the standalone runner and the composable selector use the last
// merged cutoff as a hint. The current fronts are always recomputed.
inline constexpr FrontIndex merge_front_index(int m, int rows, bool filled_by_first_front) {
    if (m == 2 && filled_by_first_front && rows <= (1 << 14)) return FrontIndex::Owim;
    if (m == 3 && rows <= (filled_by_first_front ? 1 << 17 : 1 << 16)) return FrontIndex::Owim;
    return FrontIndex::Hierarchical;
}
} // namespace nsga3

// Return the zero-based cutoff covering at least needed rows (1..n).
// Write every member of the cutoff front, -1 above it and the number of
// assigned rows. fv is objective-major. fronts and scratch are distinct
// arrays of n ints. No edge counts, pair buffers or alignment are required.
int rank_implicit_fronts(const float* cv, const float* fv, int* fronts, int* scratch,
                         int* assigned, int m, int n, int needed,
                         cudaMemPool_t pool, cudaStream_t stream, FrontIndex index = FrontIndex::Hierarchical);

// Select the first complete front without an edge list. The caller packs
// the live columns into fv[m][n]. Both row buffers and output hold n ints.
// The returned indices are ordered by their original population position.
int select_spatial_front_zero(const float* cv, const float* fv, int* fronts, int* scratch,
                              int* assigned, int* output, int m, int n,
                              cudaMemPool_t pool, cudaStream_t stream);

// Counts candidate fronts and remaining slots; N_nds = N_prior + N_last and N_rem = N - N_prior.
struct NumNDSData{
    int N_prior;     // scalar - number of individuals in fronts strictly below the cutoff
    int N_last;      // scalar - number of candidates in the cutoff front
    int N_rem;       // scalar - N - N_prior
    int N_nds;       // scalar - N_prior + N_last
};
// ================================================================================================================= //

// Computes sparse COO capacity for populations up to 131072, rejecting invalid sizes and overflow.
// return: scalar - truncated sparse pair capacity
inline long long compute_max_dompairs(
    int size,            // input: scalar - positive population size, at most 131072
    float _sparse_ratio  // input: scalar - fraction of all unordered pairs reserved as COO capacity
) {
    if (size <= 0) {
        throw std::invalid_argument("size must be positive");
    }

    long long size_ll    = static_cast<long long>(size);
    long long base_pairs = size_ll * (size_ll - 1) / 2;

    // The limit applies to the legacy COO representation only.
    if (size > 131072) throw std::out_of_range("COO population too large");
    double result_double = static_cast<double>(base_pairs) * _sparse_ratio;

    if (result_double > std::numeric_limits<long long>::max()) {
        throw std::overflow_error("Result too large for long long");
    }

    return static_cast<long long>(result_double);
}
// =========================================================================================================================== //
// Ranks the initial population by constraint dominance and initializes propagation-path history.
int run_ndsort_init(
    cudaStreamSync cuda_streams,  // input: object - CUDA stream and synchronization-event bundle; execution stream orders allocations and kernels
    float* d_cv,                  // input: (N,) - device constraint violations
    float* d_fv,                  // input: (M, N) - device objective-major fitness matrix
    int* d_fronts,                // output: (N,) - device zero-based nondomination front indices
    int* d_dompairs_init,         // buffer: (2 * PAIRS_CAP_INIT,) - COO pairs; null for grouped graphs or exact-sized three-objective workspace
    int* d_dominatee_init,        // buffer: (N,) - device incoming domination counts
    ll* d_dom_cnt,                // buffer: (1,) - edge count, or -1 for the linear-space ranker
    int* d_asgn_cnt,              // buffer: (1,) - device cumulative count of assigned individuals
    int* d_new_front,             // buffer: (1,) - device flag recording discovery of another front
    ll PAIRS_CAP_INIT,            // input: scalar - initial COO capacity measured in dominance pairs
    int M,                        // input: scalar - number of objectives
    int N,                        // input: scalar - target population size
    cudaMemPool_t exec_pool,      // input: scalar - CUDA memory pool for scratch allocations
    bool allow_spatial = false    // input: allow an edge-free 3D ranker when no COO buffer is supplied
); // return: scalar - final assigned front index
// =========================================================================================================================== //
// Ranks the merged population using the selected COO or packed dominance representation.
int run_ndsort(
    float* d_mixcv,              // input: (N_mix,) - constraint violation values
    float* d_mixfv,              // input: (M, N_mix) - fitness values for M objectives
    int* d_mixfronts,            // output: (N_mix,) - assigned front index per individual
    int* d_dompairs,             // buffer: (2 * PAIRS_CAP) - COO pairs; null on grouped graphs or three-objective lazy allocation
    uint32_t* d_dominatee_mask,  // buffer: (N_mix, ceil(N_mix / WS)) - packed incoming edges; nullable for existence-only and lazy graph paths
    int* d_dominatee,            // buffer: (N_mix,) - incoming counts, presence flags, or scratch for key sums and live sets
    ll* d_dom_cnt,               // buffer: (1,) - COO count, existence bound or -1 for the linear-space ranker
    int* d_asgn_cnt,             // buffer: (1,) - number of individuals assigned to fronts
    int* d_new_front,            // buffer: (1,) - flag indicating new front discovery
    ll PAIRS_CAP,                // input: scalar - maximum capacity for dominance pairs
    bool& switch2csr,            // update: scalar - flag to switch COO->CSR mode
    int n_iter,                  // input: scalar - current iteration index
    int N_iter,                  // input: scalar - total number of GA iterations
    int M,                       // input: scalar - number of objectives
    int N,                       // input: scalar - target selection count; merged arrays have N_mix = 2 * N columns
    cudaStream_t exec_stream,    // input: scalar - CUDA stream ordering all queued work
    cudaMemPool_t exec_pool,     // input: scalar - CUDA memory pool for scratch allocations
    bool allow_spatial = false   // input: allow an edge-free 3D ranker when no COO buffer is supplied
); // return: scalar - cutoff front index containing the selection boundary

// Builds prior/cutoff-front masks and counts candidates and remaining selection slots.
NumNDSData get_nds_mask_size(
    int* d_mixfronts,         // input: (N_mix,) - front index per individual
    int* d_prior_mask,        // output: (N_mix,) - bitmask for fronts < max_front
    int* d_last_mask,         // output: (N_mix,) - bitmask for last front
    int max_front,            // input: scalar - last front index
    int N,                    // input: scalar - target selection count; merged arrays have N_mix = 2 * N columns
    cudaStream_t exec_stream  // input: scalar - CUDA stream ordering all queued work
); // return: object - prior-front, cutoff-front, remaining-slot, and combined candidate counts

// Compacts prior/cutoff-front indices and gathers their objective columns in that order.
void extract_ndsfit_mskidx(
    float* d_mixfv,                 // input: (M, N_mix) - mixed population fitness
    int* d_prior_mask,              // input: (N_mix,) - bitmask for prior fronts
    int* d_last_mask,               // input: (N_mix,) - bitmask for last front
    int* d_prior_gidx,              // output: (N_prior,) - indices of prior front individuals
    int* d_last_gidx,               // output: (N_last,) - indices of last front individuals
    int* d_nds_gidx,                // output: (N_nds,) - combined indices [prior; last]
    float* d_ndsfv,                 // output: (M, N_nds) - fitness values after non-dominated sorting
    const NumNDSData& num_ndsdata,  // input: object - prior-front, cutoff-front, remaining-slot, and combined candidate counts
    int M,                          // input: scalar - number of objectives
    int N,                          // input: scalar - target selection count; merged arrays have N_mix = 2 * N columns
    cudaStream_t exec_stream        // input: scalar - CUDA stream ordering all queued work
);

// Write each tile's exclusive popcount prefix into mask[words + tile_start].
// The second mask is optional. Both masks must hold at least 2 * words entries.
constexpr int packed_tile_words = 128;
void prefix_packed_tiles(unsigned* prior, unsigned* last, int words, cudaStream_t stream);

// Each mask holds one word and one prefix per 32 merged rows plus two totals.
NumNDSData count_packed_fronts(const int* fronts, int* prior, int* last, int cutoff, int n, cudaStream_t stream);
void gather_packed_fronts(const float* fv, const int* prior, const int* last, int* indices, float* selected,
                          int n, int m, const NumNDSData& counts, cudaStream_t stream);
