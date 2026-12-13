#include "cuda_moea/core/cuda/cuda_reference_index.cuh"
#include <math_constants.h>

#include "cuda_moea/selection/rvea/kernels/reference_partition.cuh"

#include "cuda_moea/core/cuda/cuda_globals.cuh"

#include "cuda_moea/core/cuda/cuda_cosine_argmax.cuh"
#include "cuda_moea/core/cuda/cuda_cosine_screen.cuh"

// Dispatches tiled partitioning for the runtime objective count.
void launch_partition_phase1_kernel(
    const float* d_translated_fv,  // input: (M, pop_size) - translated fitness
    const float* d_nrps,           // input: (M, refvec_size) - L2-normalized reference points
    float* d_part_blkx_max,        // output: (N_btr, pop_size) - partial max cosine
    int* d_part_blkx_amax,         // output: (N_btr, pop_size) - partial argmax
    int pop_size,                  // input: scalar - number of individuals
    int refvec_size,               // input: scalar - number of reference vectors
    int M,                         // input: scalar - number of objectives
    cudaStream_t exec_stream       // input: scalar - CUDA stream ordering all queued work
){
    switch (M) {
        case 1: cosine_argmax::launch<1>(d_translated_fv, d_nrps, d_part_blkx_max, d_part_blkx_amax, pop_size, refvec_size, exec_stream); break;
        case 2: cosine_argmax::launch<2>(d_translated_fv, d_nrps, d_part_blkx_max, d_part_blkx_amax, pop_size, refvec_size, exec_stream); break;
        case 3: cosine_argmax::launch<3>(d_translated_fv, d_nrps, d_part_blkx_max, d_part_blkx_amax, pop_size, refvec_size, exec_stream); break;
        case 4: cosine_argmax::launch<4>(d_translated_fv, d_nrps, d_part_blkx_max, d_part_blkx_amax, pop_size, refvec_size, exec_stream); break;
        case 5: cosine_argmax::launch<5>(d_translated_fv, d_nrps, d_part_blkx_max, d_part_blkx_amax, pop_size, refvec_size, exec_stream); break;
        case 6: cosine_argmax::launch<6>(d_translated_fv, d_nrps, d_part_blkx_max, d_part_blkx_amax, pop_size, refvec_size, exec_stream); break;
        case 7: cosine_argmax::launch<7>(d_translated_fv, d_nrps, d_part_blkx_max, d_part_blkx_amax, pop_size, refvec_size, exec_stream); break;
        case 8: cosine_argmax::launch<8>(d_translated_fv, d_nrps, d_part_blkx_max, d_part_blkx_amax, pop_size, refvec_size, exec_stream); break;
        default:
            if (M > 8) {
                cosine_argmax::launch_runtime(d_translated_fv, d_nrps, d_part_blkx_max, d_part_blkx_amax,
                                              pop_size, refvec_size, M, exec_stream);
            } else {
                fprintf(stderr, "Objective count must be positive (M = %d)\n", M);
            }
            return;
    }
}

// ======================================================================================================================= //
// KERNEL: Partition Phase 2 - Final Reduction Across Y-Blocks
// ======================================================================================================================= //
// PURPOSE:
//   Reduce partial results from Phase 1 across all Y-dimension blocks to produce
//   final partition angles and reference vector indices for each individual.
//
// ALGORITHM:
//   For each individual (fitness vector):
//     1. Sequential scan: Iterate through all N_btr partial results from Phase 1
//     2. Global maximum tracking: Maintain running maximum cosine and argmax index
//     3. Tie-breaking: Apply deterministic rule (smaller index wins)
//     4. Output conversion: Convert cos to angle via acos for downstream APD computation
//
// NOTE ON OUTPUT:
//   We output the ANGLE (in radians) rather than cosine value.
//   This is required by the APD formula: APD = (1 + M * theta * t/T) * ||f'||
//   where theta is the angle between the individual and its assigned reference vector.
//
// ======================================================================================================================= //
// Reduces tile maxima to a reference assignment and its angle in radians.
__global__ void partition_phase2_kernel(
    const float* __restrict__ d_part_blkx_max,  // input: (N_btr, pop_size) - partial max cosine
    const int* __restrict__ d_part_blkx_amax,   // input: (N_btr, pop_size) - partial argmax indices
    float* __restrict__ d_theta,                // output: (pop_size,) - device angle to the assigned reference direction, in radians
    int* __restrict__ d_refvec_idx,             // output: (pop_size,) - assigned reference vector indices
    int pop_size,                               // input: scalar - population column count
    int N_btr                                   // input: scalar - number of reference tiles in the partial reduction arrays
) {
    const int tidx = blockIdx.x * blockDim.x + threadIdx.x;
    if (tidx >= pop_size) return;

    // Initialize for maximum finding (max cosine = min angle)
    float local_max  = -CUDART_INF_F;
    int   local_amax = -1;

    // ============================================================================
    // STAGE 1: Scan all Y-blocks to find global maximum cosine
    // ============================================================================
    for (int blk_y_idx = 0; blk_y_idx < N_btr; blk_y_idx++) {
        long long offset = (long long)blk_y_idx * (long long)pop_size + (long long)tidx;

        float cos_val = d_part_blkx_max[offset];
        int   aidx    = d_part_blkx_amax[offset];

        // ========================================================================
        // Update local maximum with deterministic tie-breaking
        // Tie-breaking: equal cosine → smaller index wins
        // ========================================================================
        if (cos_val > local_max || (cos_val == local_max && aidx >= 0 && aidx < local_amax)) {
            local_max  = cos_val;
            local_amax = aidx;
        }
    }

    // ============================================================================
    // STAGE 2: Convert to angle and write final results
    // ============================================================================
    // Convert cosine to angle (radians) for downstream APD computation
    // Clamp to [0, 1] to handle numerical precision issues before acos
    if (local_max > -CUDART_INF_F) {
        float clamped_cos = fminf(fmaxf(local_max, 0.f), 1.f);
        d_theta[tidx] = acosf(clamped_cos);  // Output angle in radians
    } else {
        d_theta[tidx] = CUDART_INF_F;  // Invalid: set to infinity
    }

    d_refvec_idx[tidx] = local_amax;
}

// ================================================================================================= //
// LAUNCHER: Partition Phase 2 Kernel Launcher
// ================================================================================================= //
// Launches the final partition reduction to angles and reference indices.
void launch_partition_phase2_kernel(
    float* d_part_blkx_max,   // input: (N_btr, pop_size) - partial max cosine
    int* d_part_blkx_amax,    // input: (N_btr, pop_size) - partial argmax
    float* d_theta,           // output: (pop_size,) - device angle to the assigned reference direction, in radians
    int* d_refvec_idx,        // output: (pop_size,) - assigned ref vector indices
    int pop_size,             // input: scalar - population column count
    int refvec_size,          // input: scalar - number of reference directions
    cudaStream_t exec_stream  // input: scalar - CUDA stream ordering all queued work
){
    constexpr int WPB_PART = 8;
    constexpr int BLK_SIZE = WPB_PART * WS;
    const int N_btr        = (refvec_size + BLK_SIZE - 1) / BLK_SIZE;
    const int N_btf        = (pop_size + BLK_SIZE - 1) / BLK_SIZE;

    partition_phase2_kernel<<<N_btf, BLK_SIZE, 0, exec_stream>>>
                        (d_part_blkx_max, d_part_blkx_amax, d_theta, d_refvec_idx, pop_size, N_btr);
    CUDA_CHECK(cudaGetLastError());
}

// ================================================================================================= //
// KERNEL: Mark Dead Parent Slots with Invalid Ref-Index
// ================================================================================================= //
// PURPOSE:
//   Overwrite parent dead slots [N_active, N_parent) with invalid reference index refvec_size.
//   This quarantines dead-slot sentinels from polluting downstream niche segmentation.
// ================================================================================================= //
// Marks inactive parent slots with the invalid reference sentinel.
__global__ void refidx_deadslot_mark_kernel(
    float* angles,
    int* d_refvec_idx,  // update: (pop_size,) - assigned reference-vector indices
    int N_active,       // input: scalar - first dead parent slot index
    int N_parent,       // input: scalar - parent section end index
    int invalid_refidx,  // input: scalar - invalid reference index marker
    const int* d_active  // optional device live prefix length, overrides N_active
)
{
    if (d_active) N_active = *d_active;
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x + N_active;
         idx < N_parent;
         idx += gridDim.x * blockDim.x) {
        // Screened duplicate sentinels use the first inactive slot's exact angle.
        if (d_refvec_idx[idx] == -2) angles[idx] = angles[N_active];
        d_refvec_idx[idx] = invalid_refidx;
    }
}

// ================================================================================================= //
// LAUNCHER: Dead-Slot Ref-Index Mark Kernel (Template Specialization)
// ================================================================================================= //
// Launches inactive-parent marking with the selected block size.
template<
    int BLK_SIZE // input: scalar - threads per CUDA block
>
void launch_refidx_deadslot_mark_kernel_with_cfg(
    float* angles,
    int* d_refvec_idx,        // update: (pop_size,) - reference-vector indices to mark
    int N_active,             // input: scalar - first dead parent slot index
    int N_parent,             // input: scalar - parent section end index
    int invalid_refidx,       // input: scalar - invalid reference index marker
    cudaStream_t exec_stream,  // input: scalar - CUDA stream ordering all queued work
    const int* d_active  // optional device live prefix length, overrides N_active
)
{
    const int N_dead = d_active ? N_parent : N_parent - N_active;
    if (N_dead <= 0) return;

    const int GRID_SIZE = (N_dead + BLK_SIZE - 1) / BLK_SIZE;
    refidx_deadslot_mark_kernel<<<GRID_SIZE, BLK_SIZE, 0, exec_stream>>>(
        angles, d_refvec_idx, N_active, N_parent, invalid_refidx, d_active);
    CUDA_CHECK(cudaGetLastError());
}

// ==============================================================================================
// MAIN FUNCTION: Execute Complete Max-Cosine Partition Pipeline
// ==============================================================================================
// PURPOSE:
//   Orchestrate the complete max-cosine partition process between translated
//   fitness vectors and L2-normalized reference points. Assigns each individual to
//   the reference vector with which it has the smallest angle (largest cosine).
//
// ALGORITHM OVERVIEW:
//   Given z_min-translated fitness vectors F' (pop_size × M) and
//   L2-normalized reference points W (refvec_size × M), where ||W[j]|| = 1:
//
//   Stage 1 - Phase 1 Kernel: Parallel Cosine Computation & Partial Reduction
//     For each (i, j) pair where i ∈ [0, pop_size) and j ∈ [0, refvec_size):
//       1. Compute ||F'[i]|| for each fitness vector
//       2. Compute dot product: F'[i] · W[j]
//       3. Compute cosine: cos(θ) = dot / ||F'[i]||    (since ||W[j]|| = 1)
//       4. Perform local argmax reduction within Y-blocks
//       5. Output partial results: (max_cos, argmax_idx) per Y-block
//
//   Stage 2 - Phase 2 Kernel: Global Reduction
//     For each individual i ∈ [0, pop_size):
//       1. Collect all N_btr partial results from Phase 1
//       2. Find global maximum: argmax_j(cos(θ[i,j])) = argmin_j(θ[i,j])
//       3. Convert to angle: θ = acos(max_cos)
//       4. Output final results: (theta[i], refvec_idx[i])
//
//   Stage 3 - Dead-Slot Quarantine
//     Overwrite dead parent slots [N_active, N_parent) in d_refvec_idx with
//     invalid marker refvec_size, so sentinels do not enter valid niches.
//
// ==============================================================================================
// Assigns closest reference directions and invalidates inactive parent slots.
void rvea::execute_partition(
    const float* d_translated_fv,  // input: (M, pop_size) - z_min-translated fitness
    const float* d_nrps,           // input: (M, refvec_size) - L2-normalized reference points
    float* d_part_blkx_max,        // buffer: (N_btr, pop_size) - partial max buffer
    int* d_part_blkx_amax,         // buffer: (N_btr, pop_size) - partial argmax buffer
    float* d_theta,                // output: (pop_size,) - device angle to the assigned reference direction, in radians
    int* d_refvec_idx,             // output: (pop_size,) - assigned ref vector indices
    int refvec_size,               // input: scalar - number of reference vectors
    int M,                         // input: scalar - number of objectives
    int pop_size,                  // input: scalar - total number of individuals (N_mix)
    int N_active,                  // input: scalar - number of alive parent individuals
    int N_parent,                  // input: scalar - parent section end index [0, N_parent)
    cudaStream_t exec_stream,
    const int* reference_cells,
    const int* d_active  // optional device live prefix length, overrides N_active
)
{
    // ============================================================================
    // STAGE 1: Partition Phase 1 - Cosine Computation & Partial Reduction
    // ============================================================================
    if (reference_cells) {
        reference_index::assign(reference_cells, d_nrps, d_translated_fv, d_theta, d_refvec_idx,
                                refvec_size, pop_size, M, exec_stream);
    } else if (cosine_screen::fits(pop_size, refvec_size, M)) {
        const auto run = M <= 16 ? cosine_screen::launch<1> :
                         M <= 32 ? cosine_screen::launch<2> : cosine_screen::launch<3>;
        run(d_translated_fv, d_nrps, d_part_blkx_max, d_part_blkx_amax, d_theta, d_refvec_idx,
            pop_size, refvec_size, M, N_active, N_parent, exec_stream, d_active);
    } else {
        launch_partition_phase1_kernel(d_translated_fv, d_nrps, d_part_blkx_max, d_part_blkx_amax,
                                       pop_size, refvec_size, M, exec_stream);
        launch_partition_phase2_kernel(d_part_blkx_max, d_part_blkx_amax, d_theta, d_refvec_idx,
                                       pop_size, refvec_size, exec_stream);
    }

    // ============================================================================
    // STAGE 3: Quarantine dead parent slots with invalid reference index marker
    // ============================================================================
    launch_refidx_deadslot_mark_kernel_with_cfg<256>(
        d_theta, d_refvec_idx, N_active, N_parent, refvec_size, exec_stream, d_active);
}
