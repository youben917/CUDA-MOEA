#include <math_constants.h>
#include <algorithm>
#include <cub/device/device_scan.cuh>
#include "cuda_moea/selection/nsga3/kernels/association.cuh"

#include "cuda_moea/core/cuda/cuda_globals.cuh"

#include "cuda_moea/core/cuda/cuda_cosine_argmax.cuh"


// ================================================================================================= //
// LAUNCHER: Association Phase 1 Dynamic Dispatcher
// ================================================================================================= //
// Dispatches the objective-specialized first association reduction.
void launch_assoc_phase1_kernel(
    float* d_ndsfv,           // input: (M, N_nds) - intercept-normalized fitness
    float* d_nrps,            // input: (M, N_ref) - L2-normalized ref points
    float* d_assoc_blkx_min,  // output: (N_btr, N_nds) - device partial maximum cosine; N_btr = ceil(N_ref / 256)
    int* d_assoc_blkx_amin,   // output: (N_btr, N_nds) - device reference index attaining the partial maximum cosine; N_btr = ceil(N_ref / 256)
    int N_nds,                // input: scalar - number of non-dominated individuals
    int N_ref,                // input: scalar - number of reference points
    int M,                    // input: scalar - number of objectives
    cudaStream_t exec_stream  // input: scalar - CUDA stream ordering all queued work
){
    switch (M) {
        case 1: cosine_argmax::launch<1>(d_ndsfv, d_nrps, d_assoc_blkx_min, d_assoc_blkx_amin, N_nds, N_ref, exec_stream); break;
        case 2: cosine_argmax::launch<2>(d_ndsfv, d_nrps, d_assoc_blkx_min, d_assoc_blkx_amin, N_nds, N_ref, exec_stream); break;
        case 3: cosine_argmax::launch<3>(d_ndsfv, d_nrps, d_assoc_blkx_min, d_assoc_blkx_amin, N_nds, N_ref, exec_stream); break;
        case 4: cosine_argmax::launch<4>(d_ndsfv, d_nrps, d_assoc_blkx_min, d_assoc_blkx_amin, N_nds, N_ref, exec_stream); break;
        case 5: cosine_argmax::launch<5>(d_ndsfv, d_nrps, d_assoc_blkx_min, d_assoc_blkx_amin, N_nds, N_ref, exec_stream); break;
        case 6: cosine_argmax::launch<6>(d_ndsfv, d_nrps, d_assoc_blkx_min, d_assoc_blkx_amin, N_nds, N_ref, exec_stream); break;
        case 7: cosine_argmax::launch<7>(d_ndsfv, d_nrps, d_assoc_blkx_min, d_assoc_blkx_amin, N_nds, N_ref, exec_stream); break;
        case 8: cosine_argmax::launch<8>(d_ndsfv, d_nrps, d_assoc_blkx_min, d_assoc_blkx_amin, N_nds, N_ref, exec_stream); break;
        default:
            if (M > 8) {
                cosine_argmax::launch_runtime(d_ndsfv, d_nrps, d_assoc_blkx_min, d_assoc_blkx_amin,
                                              N_nds, N_ref, M, exec_stream);
            } else {
                fprintf(stderr, "Objective count must be positive (M = %d)\n", M);
            }
            return;
    }
}

// ======================================================================================================================= //
// KERNEL: Association Phase 2 - Final Reduction Across Y-Blocks (Angle-Based)
// ======================================================================================================================= //
// PURPOSE:
//   Reduce partial results from Phase 1 across all Y-dimension blocks to produce
//   final association cosine values and reference point indices for each individual.
//
// ALGORITHM:
//   For each individual (fitness vector):
//     1. Sequential scan: Iterate through all N_btr partial results from Phase 1
//     2. Global maximum tracking: Maintain running maximum cosine and argmax index
//     3. Tie-breaking: Apply deterministic rule (smaller index wins)
//     4. Output conversion: Convert cos to angle via acos for compatibility
//
// NOTE ON OUTPUT:
//   To maintain semantic compatibility with perpendicular distance version,
//   we output the ANGLE (in radians) rather than cosine value.
//   This ensures "smaller d_asdist = better association" semantic is preserved.
//
// ======================================================================================================================= //
// Reduces tile maxima to the closest reference and converts its cosine to an angle in radians.
__global__ void association_phase2_kernel(
    const float* __restrict__ d_assoc_blkx_min,  // input: (N_btr, N_nds) - device partial maximum cosine; N_btr = ceil(N_ref / 256)
    const int* __restrict__ d_assoc_blkx_amin,   // input: (N_btr, N_nds) - device reference index attaining the partial maximum cosine; N_btr = ceil(N_ref / 256)
    float* __restrict__ d_asdist,                // output: (N_nds,) - device angle to the associated reference direction, in radians
    int* __restrict__ d_asrpts_idx,              // output: (N_nds,) - final reference point indices
    int N_nds,                                   // input: scalar - combined prior-front and cutoff-front candidate count
    int N_btr                                    // input: scalar - number of reference tiles in the partial reduction arrays
) {
    const int tidx = blockIdx.x * blockDim.x + threadIdx.x;
    if (tidx >= N_nds) return;

    // Initialize for maximum finding (max cosine = min angle)
    float local_max  = -CUDART_INF_F;
    int   local_amax = -1;

    // ============================================================================
    // STAGE 1: Scan all Y-blocks to find global maximum cosine
    // ============================================================================
    for (int blk_y_idx = 0; blk_y_idx < N_btr; blk_y_idx++) {
        long long offset = (long long)blk_y_idx * (long long)N_nds + (long long)tidx;

        float cos_val = d_assoc_blkx_min[offset];
        int   aidx    = d_assoc_blkx_amin[offset];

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
    // Convert cosine to angle (radians) to maintain "smaller = better" semantic
    // Clamp to [0, 1] to handle numerical precision issues before acos
    if (local_max > -CUDART_INF_F) {
        // Clamp cosine to valid range [0, 1] for numerical stability
        // In non-negative orthant, cos(θ) should be in [0, 1]
        float clamped_cos = fminf(fmaxf(local_max, 0.f), 1.f);
        d_asdist[tidx] = acosf(clamped_cos);  // Output angle in radians
    } else {
        d_asdist[tidx] = CUDART_INF_F;  // Invalid: set to infinity
    }

    d_asrpts_idx[tidx] = local_amax;
}

// ================================================================================================= //
// LAUNCHER: Association Phase 2 Kernel Launcher
// ================================================================================================= //
// Launches the final cosine reduction and angular-distance conversion.
void launch_assoc_phase2_kernel(
    float* d_assoc_blkx_min,  // input: (N_btr, N_nds) - device partial maximum cosine; N_btr = ceil(N_ref / 256)
    int* d_assoc_blkx_amin,   // input: (N_btr, N_nds) - device reference index attaining the partial maximum cosine; N_btr = ceil(N_ref / 256)
    float* d_asdist,          // output: (N_nds,) - device angle to the associated reference direction, in radians
    int* d_asrpts_idx,        // output: (N_nds,) - final ref point indices
    int N_nds,                // input: scalar - combined prior-front and cutoff-front candidate count
    int N_ref,                // input: scalar - number of reference directions
    cudaStream_t exec_stream  // input: scalar - CUDA stream ordering all queued work
){
    constexpr int WPB_ASSOC = 8;
    constexpr int BLK_SIZE  = WPB_ASSOC * WS;
    const int N_btr         = (N_ref + BLK_SIZE - 1) / BLK_SIZE;
    const int N_btf         = (N_nds + BLK_SIZE - 1) / BLK_SIZE;

    association_phase2_kernel<<<N_btf, BLK_SIZE, 0, exec_stream>>>
                        (d_assoc_blkx_min, d_assoc_blkx_amin, d_asdist, d_asrpts_idx, N_nds, N_btr);
    CUDA_CHECK(cudaGetLastError());
}

// ==============================================================================================
// MAIN FUNCTION: Execute Complete Angle-Based Association Pipeline
// ==============================================================================================
// PURPOSE:
//   Orchestrate the complete angle-based association process between normalized
//   fitness vectors and L2-normalized reference points. Implements the I-NSGA-III
//   angle-based association strategy from Eq. (17) of the Wu et al. paper.
//
// ALGORITHM OVERVIEW:
//   Given intercept-normalized fitness vectors F (N_nds × M) and
//   L2-normalized reference points W (N_ref × M) where ||W[j]|| = 1:
//
//   Stage 1 - Phase 1 Kernel: Parallel Cosine Computation & Partial Reduction
//     For each (i, j) pair where i ∈ [0, N_nds) and j ∈ [0, N_ref):
//       1. Compute ||F[i]|| once per fitness vector
//       2. Compute dot product: F[i] · W[j]
//       3. Compute cosine: cos(θ) = dot / ||F[i]||  (since ||W[j]|| = 1)
//       4. Perform local argmax reduction within Y-blocks
//       5. Output partial results: (max_cos, argmax_idx) per Y-block
//
//   Stage 2 - Phase 2 Kernel: Global Reduction
//     For each individual i ∈ [0, N_nds):
//       1. Collect all N_btr partial results from Phase 1
//       2. Find global maximum: argmax_j(cos(θ[i,j])) = argmin_j(θ[i,j])
//       3. Convert to angle: θ = acos(max_cos)
//       4. Output final results: (angle[i], argmax_idx[i])
//
// OUTPUT SEMANTIC COMPATIBILITY:
//   d_asdist outputs ANGLE (radians) instead of cosine to maintain
//   "smaller value = better association" semantic, compatible with
//   perpendicular distance version for downstream niche counting.
//
// ==============================================================================================
// Associates each normalized fitness vector with the reference direction of maximum cosine.
void execute_association(
    float* d_ndsfv,           // input: (M, N_nds) - intercept-normalized fitness (transposed)
    float* d_nrps,            // input: (M, N_ref) - L2-normalized ref points (transposed)
    float* d_assoc_blkx_min,  // buffer: (N_btr, N_nds) - device partial maximum cosine; N_btr = ceil(N_ref / 256)
    int* d_assoc_blkx_amin,   // buffer: (N_btr, N_nds) - device reference index attaining the partial maximum cosine; N_btr = ceil(N_ref / 256)
    float* d_asdist,          // output: (N_nds,) - device angle to the associated reference direction, in radians
    int* d_asrpts_idx,        // output: (N_nds,) - final ref point indices
    int N_ref,                // input: scalar - number of reference points
    int M,                    // input: scalar - number of objectives
    int N_nds,                // input: scalar - number of non-dominated individuals
    cudaStream_t exec_stream  // input: scalar - CUDA stream ordering all queued work
)
{
    // ============================================================================
    // STAGE 1: Angle-Based Association Phase 1 - Cosine Computation & Partial Reduction
    // ============================================================================
    launch_assoc_phase1_kernel(d_ndsfv, d_nrps, d_assoc_blkx_min, d_assoc_blkx_amin,
                               N_nds, N_ref, M, exec_stream);

    // ============================================================================
    // STAGE 2: Association Phase 2 - Final Reduction (outputs angle in radians)
    // ============================================================================
    launch_assoc_phase2_kernel(d_assoc_blkx_min, d_assoc_blkx_amin,
                               d_asdist, d_asrpts_idx, N_nds, N_ref, exec_stream);
}

namespace {
// Nearby queries touch overlapping strips of the reference grid. Group them
// by their first two simplex coordinates before scoring large populations.
// The bins only schedule work. Neither the radius nor the score uses them.
constexpr int grid_bins = 256 * 256;

__global__ void count_grid_queries(const float* fv, int n, int* counts, int* bins, int* offsets,
                                   const int* active_parents) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || (active_parents && i < n / 2 && i >= *active_parents)) return;
    const float x = fv[i], y = fv[n + i], z = fv[size_t(2) * n + i];
    const float scale = __frcp_rn((x + y) + z);
    // Saturation maps NaNs to zero. Invalid queries still use the exhaustive
    // path below, irrespective of which bin they happen to land in.
    const int a = min(255, int(256.f * __saturatef(x * scale)));
    const int b = min(255, int(256.f * __saturatef(y * scale)));
    const int bin = 256 * a + b;
    bins[i] = bin;
    offsets[i] = atomicAdd(counts + bin, 1);
}

__global__ void scatter_grid_queries(const int* starts, const int* bins, const int* offsets,
                                     int* order, int n, const int* active_parents) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    // Dead parents have identical sentinel fitness. Appending them directly
    // avoids contending on a single histogram entry for millions of rows.
    if (active_parents && i < n / 2 && i >= *active_parents) order[n / 2 + i] = i;
    else order[starts[bins[i]] + offsets[i]] = i;
}

__global__ void invalidate_parents(float* angles, int* indices, int n, int count, const int* active) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n / 2 && i >= *active) { angles[i] = 0.f; indices[i] = count; }
}

// The near-axis and equal-score cases are sensitive to a change in FMA
// order. Recompute the same dot product as the exhaustive implementation.
template<bool Grid, bool Adapted = false>
__global__ void associate_streamed(const float* __restrict__ fv, const float* __restrict__ refs,
                                   float* angles, int* indices, int count, int m, int n, int h,
                                   const int* __restrict__ order, const float4* inverse_scale,
                                   const int* active_parents) {
    const int query = blockIdx.x * (blockDim.x / WS) + threadIdx.x / WS;
    if (query >= n) return;
    const int i = Grid && order ? order[query] : query;
    const int lane = threadIdx.x % WS;
    if constexpr (Adapted) {
        if (active_parents && i < n / 2 && i >= *active_parents) {
            if (!lane) { indices[i] = count; angles[i] = 0.f; }
            return;
        }
    }
    const int dimensions = Grid ? 3 : m;
    float norm = 0.f;
    for (int k = 0; k < dimensions; ++k) {
        float q = fv[size_t(k) * n + i];
        norm = fmaf(q, q, norm);
    }
    const float inv = rsqrtf(norm + 1.e-12f);
    float best = -CUDART_INF_F;
    int id = -1;
    auto visit = [&](int r, float dot) {
        float score = dot * inv;
        if (score > best || (score == best && r < id)) { best = score; id = r; }
    };
    bool exhaustive = true;
    if constexpr (Grid) {
        const float x = fv[i], y = fv[n + i], z = fv[size_t(2) * n + i];
        const float major = fmaxf(x, fmaxf(y, z));
        if (x == 0 && y == 0 && z == 0) {
            if (!lane) { indices[i] = 0; angles[i] = acosf(0.f); }
            return;
        }
        const float4 axis = Adapted && inverse_scale ? *inverse_scale : make_float4(1.f, 1.f, 1.f, 1.f);
        if (x >= 0 && y >= 0 && z >= 0 && major >= 1.e-12f && major <= 1.e15f &&
            axis.w >= 1.f && axis.w <= 1.e5f) {
            exhaustive = false;
            // Round h*p to the nearest vertex of its unit equilateral
            // lattice triangle (side sqrt(2)). The distance is <= sqrt(2/3).
            // Both simplex norms are >= 1/sqrt(3), so the unit directions
            // differ by <= sqrt(2)/h. Rounding coord/h perturbs a unit
            // direction by <= 1.01 eps, eps = 2^-24.
            //
            // Relative to that perturbed direction, the three rounded
            // squares/adds cost < 3.01 eps in norm^2, sqrt and its rounding
            // give <= 2.51 eps in norm. The reference divide, three FMAs
            // and score multiply give < 7.52 eps in total after factoring
            // out the common ||q||*inv. Thus a winner's chord times h is
            // <= sqrt((sqrt(2)+d)^2 + 4*7.52*eps*h^2) + d,
            // d = 1.01*eps*h. The expression below rounds this up for
            // h <= 65534 (a complete grid fits in a signed int).
            //
            // Write u=q/||q|| and v for a candidate's unit direction.
            // |p_j-v_j/sum(v)| <= ||e_j-p_j*1|| * ||u-v|| / sum(v),
            // with sum(v) >= max(1, sum(u)-sqrt(3)*||u-v||).
            // Reserve 1/16 step for FP32 interval arithmetic. Even five
            // eps of center error cost < 0.020 steps at the largest h.
            // An adapted grid scales a simplex vertex by S before unit
            // normalization. Round the inverse image p=Bq/sum(Bq), where
            // B=min(S) S^-1. Scaling increases the chord bound by at most
            // cond(S). For a winning direction v the denominator sum(Bv)
            // is at least 1/cond(S), and ||B(e_j-p_j*1)|| <= ||e_j-p_j*1||.
            // Allow 16 eps per score for both normalizations, axis scaling,
            // inverse sqrt, dot and multiply. Keep the original bound when
            // there has been no adaptation. Irregular grids scan all IDs.
            const float total = (x * axis.x + y * axis.y) + z * axis.z;
            const float inv_total = __frcp_rn(total);
            float chord_h = Adapted && inverse_scale
                ? sqrtf(2.05f * axis.w * axis.w + 4.e-6f * float(h) * float(h))
                : sqrtf(2.05f + 1.84e-6f * float(h) * float(h));
            // For a stretched grid, a global condition-number bound can
            // cover nearly every direction. Any actual lattice vertex is a
            // witness: no winner can be farther from the unit query than
            // this vertex, apart from the same FP32 score envelope used
            // above. Probe the inverse image and its immediate neighbors.
            const bool stretched = Adapted && axis.w > 2.f;
            float3 weights = make_float3(1.f, 1.f, 1.f);
            float gradient = 1.733f;
            if (stretched) {
                const int ai = __float2int_rd(float(h) * (x * axis.x * inv_total));
                const int bi = __float2int_rd(float(h) * (y * axis.y * inv_total));
                const int a = min(h, max(0, ai + (lane & 3) - 1));
                const int b = min(h - a, max(0, bi + ((lane >> 2) & 3) - 1));
                const int r = int(unsigned(a) * (2 * h + 3 - a) / 2) + b;
                const float unit = rsqrtf(norm);
                const float dx = x * unit - refs[r];
                const float dy = y * unit - refs[size_t(count) + r];
                const float dz = z * unit - refs[size_t(2) * count + r];
                float d2 = fmaf(dx, dx, fmaf(dy, dy, dz * dz));
                // Both half-warps visit the same 16 vertices.
                #pragma unroll
                for (int offset = 8; offset; offset >>= 1)
                    d2 = fminf(d2, __shfl_xor_sync(0xffffffffu, d2, offset));
                const float local = (sqrtf(d2 + 4.e-6f) + 3.e-6f) * h;
                chord_h = fminf(chord_h, local);
                weights = make_float3(axis.x * axis.x, axis.y * axis.y, axis.z * axis.z);
                gradient = sqrtf(weights.x + weights.y + weights.z) * 1.00001f;
            }
            const float lower_sum = fmaxf(__frcp_rn(axis.w), total * rsqrtf(norm) - gradient * chord_h / h);
            const float scale = chord_h / lower_sum;
            auto interval = [&](float q, float own, float others) {
                const float p = q * inv_total;
                const float center = float(h) * p;
                // Retain the diagonal entries of B in ||B(e_j - p_j 1)||
                // instead of bounding them all by one. This expression is
                // a sum of nonnegative terms even at an axis or a corner.
                const float length2 = stretched
                    ? fmaf(own, (1.f - p) * (1.f - p), others * p * p)
                    : fmaf(p, 3.f * p - 2.f, 1.f);
                const float reach = scale * sqrtf(length2) * (stretched ? 1.00002f : 1.f) + .0625f;
                // Only the adapted grid needs a cap for large inverse scales.
                const float radius = Adapted ? fminf(float(h), reach) : reach;
                return make_int2(max(0, __float2int_ru(center - radius)), min(h, __float2int_rd(center + radius)));
            };
            const int2 xr = interval(x * axis.x, weights.x, weights.y + weights.z);
            const int2 yr = interval(y * axis.y, weights.y, weights.x + weights.z);
            const int2 zr = interval(z * axis.z, weights.z, weights.x + weights.y);
            const int width = yr.y - yr.x + 1;
            const float inv_width = __frcp_rn(float(width));
            // The half-step keeps floor exact while k < 2^21. Very
            // anisotropic ranges can require a larger rectangle.
            #pragma unroll 4
            for (int k = lane; k < (xr.y - xr.x + 1) * width; k += WS) {
                const int row = Adapted && k >= (1 << 21) ? k / width : __float2int_rd((float(k) + .5f) * inv_width);
                const int a = xr.x + row, b = yr.x + k - row * width;
                if (h - a - b < zr.x || h - a - b > zr.y) continue;
                const int r = int(unsigned(a) * (2 * h + 3 - a) / 2) + b;
                float dot = fmaf(x, refs[r], 0.f);
                dot = fmaf(y, refs[size_t(count) + r], dot);
                dot = fmaf(z, refs[size_t(2) * count + r], dot);
                // Each lane visits increasing IDs, so it keeps its first tie.
                const float score = dot * inv;
                if (score > best) { best = score; id = r; }
            }
#if __CUDA_ARCH__ >= 800
            // Nonnegative FP32 scores sort as signed integers, with the
            // initial -infinity below all of them.
            const float maximum = __int_as_float(__reduce_max_sync(0xffffffffu, __float_as_int(best)));
            id = __reduce_min_sync(0xffffffffu, best == maximum ? id : INT_MAX);
            if (!lane) {
                indices[i] = id;
                angles[i] = acosf(fminf(fmaxf(maximum, 0.f), 1.f));
            }
            return;
#endif
        }
    }
    if (exhaustive) {
        for (int r = lane; r < count; r += WS) {
            float dot = 0.f;
            for (int k = 0; k < dimensions; ++k)
                dot = fmaf(fv[size_t(k) * n + i], refs[size_t(k) * count + r], dot);
            visit(r, dot);
        }
    }
    for (int delta = WS / 2; delta; delta /= 2) {
        const float other = __shfl_down_sync(0xffffffffu, best, delta);
        const int index = __shfl_down_sync(0xffffffffu, id, delta);
        if (other > best || (other == best && index >= 0 && index < id)) {
            best = other;
            id = index;
        }
    }
    if (!lane) {
        indices[i] = id;
        angles[i] = best > -CUDART_INF_F ? acosf(fminf(fmaxf(best, 0.f), 1.f)) : CUDART_INF_F;
    }
}
}  // namespace

void execute_large_association(float* fv, float* refs, float* angles, int* indices,
                               int count, int m, int n, int h, cudaMemPool_t pool, cudaStream_t stream,
                               const float4* inverse_scale, const int* active_parents, int* workspace) {
    const int tiles = (count + 255) / 256;
    if (m != 3 || h <= 0 || h >= (1 << 24) || (h + 1LL) * (h + 2LL) / 2 != count) h = 0;
    if (h || tiles > 65535) {
        int* order = nullptr;
        if (h >= 2048 && n >= (1 << 20)) {
            // Both output arrays are dead until scoring. Reuse them for
            // query placement, and the permutation buffer for scan scratch.
            int* bins = indices;
            int* offsets = reinterpret_cast<int*>(angles);
            int* counts;
            CUDA_CHECK(cudaMallocFromPoolAsync(&counts, grid_bins * sizeof(int), pool, stream));
            CUDA_CHECK(cudaMemsetAsync(counts, 0, grid_bins * sizeof(int), stream));
            count_grid_queries<<<(n + 255) / 256, 256, 0, stream>>>(fv, n, counts, bins, offsets, active_parents);
            CUDA_CHECK(cudaGetLastError());
            size_t bytes = 0;
            CUDA_CHECK(cub::DeviceScan::ExclusiveSum(nullptr, bytes, counts, counts, grid_bins, stream));
            if (workspace && bytes <= size_t(n) * sizeof(int)) order = workspace;
            else CUDA_CHECK(cudaMallocFromPoolAsync(&order, std::max(bytes, size_t(n) * sizeof(int)), pool, stream));
            CUDA_CHECK(cub::DeviceScan::ExclusiveSum(order, bytes, counts, counts, grid_bins, stream));
            scatter_grid_queries<<<(n + 255) / 256, 256, 0, stream>>>(counts, bins, offsets, order, n, active_parents);
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaFreeAsync(counts, stream));
        }
        const auto run = h ? (inverse_scale || active_parents ? associate_streamed<true, true> : associate_streamed<true>)
                           : (active_parents ? associate_streamed<false, true> : associate_streamed<false>);
        run<<<(n + 7) / 8, 256, 0, stream>>>(fv, refs, angles, indices, count, m, n, h, order, inverse_scale, active_parents);
        CUDA_CHECK(cudaGetLastError());
        if (order && order != workspace) CUDA_CHECK(cudaFreeAsync(order, stream));
        return;
    }

    // Reuse the exact tiled scorer in bounded strips of rows. Limit the
    // two partial-reduction buffers together to 32 MiB, independent of n.
    const int rows = std::min(n, std::min(4096, (1 << 22) / tiles));
    float *slab, *scores;
    int* winners;
    CUDA_CHECK(cudaMallocFromPoolAsync(&slab, size_t(m) * rows * sizeof(float), pool, stream));
    CUDA_CHECK(cudaMallocFromPoolAsync(&scores, size_t(tiles) * rows * sizeof(float), pool, stream));
    CUDA_CHECK(cudaMallocFromPoolAsync(&winners, size_t(tiles) * rows * sizeof(int), pool, stream));
    for (int first = 0; first < n; first += rows) {
        int length = std::min(rows, n - first);
        CUDA_CHECK(cudaMemcpy2DAsync(slab, length * sizeof(float), fv + first, n * sizeof(float),
                                    length * sizeof(float), m, cudaMemcpyDeviceToDevice, stream));
        execute_association(slab, refs, scores, winners, angles + first, indices + first,
                            count, m, length, stream);
    }
    if (active_parents) {
        invalidate_parents<<<(n / 2 + 255) / 256, 256, 0, stream>>>(angles, indices, n, count, active_parents);
        CUDA_CHECK(cudaGetLastError());
    }
    CUDA_CHECK(cudaFreeAsync(winners, stream));
    CUDA_CHECK(cudaFreeAsync(scores, stream));
    CUDA_CHECK(cudaFreeAsync(slab, stream));
}
