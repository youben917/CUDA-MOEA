#include "cuda_mating_selection.cuh"

#include "cuda_moea/core/cuda/cuda_random.cuh"
// ============================================================================================================= //
// Branch-Free Modified Binary Tournament Selection (Constraint-Aware)
// ============================================================================================================= //
// Selects by feasibility, then CV or front rank; feasible rank ties choose the first candidate, equal infeasible CV yields index zero.
__global__ void winner_generation_kernel(
    const int*   __restrict__ d_fronts,    // input: (N,) - device non-dominated front rank per individual
    const float* __restrict__ d_cv,        // input: (N,) - device constraint violations; feasibility uses equality to FEASIBLE_CV
    const int2*  __restrict__ d_mpl_rint,  // input: (N,) - device int2 tournament pairs; each component indexes [0, N)
    int*         __restrict__ d_winner,    // output: (N,) - device winning parent row indices
    int N                                  // input: scalar - positive row count; merge operations allocate space for twice this count
)
{
    const int idx = blockDim.x * blockIdx.x + threadIdx.x;
    if (idx >= N) return;

    const int2 indiv_idx = d_mpl_rint[idx];
    const int  idx_p1    = indiv_idx.x;
    const int  idx_p2    = indiv_idx.y;

    const float cv_p1 = d_cv[idx_p1];
    const float cv_p2 = d_cv[idx_p2];

    const bool p1_feasible = (cv_p1 == FEASIBLE_CV);
    const bool p2_feasible = (cv_p2 == FEASIBLE_CV);

    // CASE 1: Feasibility-Based Selection
    const bool fs_p1 =  p1_feasible & !p2_feasible;
    const bool fs_p2 = !p1_feasible &  p2_feasible;

    // CASE 2: Constraint Violation Comparison (Both Infeasible)
    const bool both_infeasible = !p1_feasible & !p2_feasible;
    const bool cv_sel_p1       = both_infeasible & (cv_p1 < cv_p2);
    const bool cv_sel_p2       = both_infeasible & (cv_p1 > cv_p2);

    // CASE 3: Front Rank Comparison (Both Feasible)
    const bool need_rank = p1_feasible & p2_feasible;

    const int rank_p1 = d_fronts[idx_p1];
    const int rank_p2 = d_fronts[idx_p2];

    const bool fv_p1 = need_rank & (rank_p1 <= rank_p2);
    const bool fv_p2 = need_rank & (rank_p2 <  rank_p1);

    // Final Decision
    const bool sel_p1 = fs_p1 | cv_sel_p1 | fv_p1;
    const bool sel_p2 = fs_p2 | cv_sel_p2 | fv_p2;

    const int mask_p1 = -static_cast<int>(sel_p1);
    const int mask_p2 = -static_cast<int>(sel_p2);

    const int idx_winner = (mask_p1 & idx_p1) | (mask_p2 & idx_p2);

    d_winner[idx] = idx_winner;
}
// ====================================================================================== //
// Tournament Selection Kernel - copies float* d_pop rows
// ====================================================================================== //
// Gathers complete decision rows according to tournament winner indices.
__global__ void tournament_selection_kernel(
    const float* __restrict__ d_pop,     // input: (capacity, D) - contiguous device parent rows; every selected index must fit capacity
    const int*   __restrict__ d_winner,  // input: (N,) - device winning parent row indices
    float*       __restrict__ d_selpop,  // output: (N, D) - contiguous device selected decisions
    int N,                               // input: scalar - positive row count; merge operations allocate space for twice this count
    int D                                // input: scalar - positive scalar decision-variable count and physical decision-row stride
)
{
    const int tidx  = threadIdx.x;
    const int indiv = blockIdx.x;
    if (indiv >= N) return;

    const int selected_parent_idx = d_winner[indiv];

    const float* src_row = d_pop + size_t(selected_parent_idx) * D;
    float*       dst_row = d_selpop + size_t(indiv) * D;

    for (int d_idx = tidx; d_idx < D; d_idx += blockDim.x) {
        dst_row[d_idx] = src_row[d_idx];
    }
}
// =========================================================================================== //
// Generates N tournament pairs, selects winners, and gathers decision rows on exec_stream.
void nsga3::run_mating_selection(
    ull            rnd_seed,        // input: scalar - random seed; reproducibility also depends on offset and launch policy
    ull&           glb_rnd_offset,  // update: scalar - host random offset advanced by each launcher under its documented policy
    const PopData& d_pop,           // input: object - borrowed device decisions (N, D)
    const int*     d_fronts,        // input: (N,) - device non-dominated front rank per individual
    const float*   d_cv,            // input: (N,) - device constraint violations; feasibility uses equality to FEASIBLE_CV
    int2*          d_mpl_rint,      // buffer: (N,) - device int2 tournament pairs; each component indexes [0, N)
    int*           d_winner,        // buffer: (N,) - device winning parent row indices
    PopData&       d_selpop,        // output: object - allocated selected decisions (N, D); metadata and bounds remain unchanged
    int            D,               // input: scalar - positive scalar decision-variable count and physical decision-row stride
    int            N,               // input: scalar - positive row count; merge operations allocate space for twice this count
    const bool     enable_h_save,   // input: scalar - enables variation snapshots; mating selection currently ignores this flag
    cudaStream_t   exec_stream      // input: scalar - borrowed CUDA stream ordering all queued reads and writes
)
{
    constexpr int BLK_SIZE = 256;
    const int N_blk = (N + BLK_SIZE - 1) / BLK_SIZE;

    // Step 1: Generate random tournament pairs
    launch_random_int2_kernel(d_mpl_rint, N, 0, N, rnd_seed, glb_rnd_offset, BLK_SIZE, exec_stream);
    CUDA_CHECK(cudaGetLastError());

    // Step 2: Run constraint-aware mating selection (tournament selection)
    winner_generation_kernel<<<N_blk, BLK_SIZE, 0, exec_stream>>>(d_fronts, d_cv, d_mpl_rint, d_winner, N);
    CUDA_CHECK(cudaGetLastError());

    // Step 3: Copy selected individuals to output population
    if (!d_selpop.d_pop) return;  // Indexed SBX consumes the selected rows directly.
    tournament_selection_kernel<<<N, BLK_SIZE, 0, exec_stream>>>(d_pop.d_pop, d_winner, d_selpop.d_pop, N, D);
    CUDA_CHECK(cudaGetLastError());
}
