#include <cub/cub.cuh>
#include <algorithm>
#include <stdexcept>

#include <thrust/execution_policy.h>
#include <thrust/sequence.h>

#include "cuda_moea/core/cuda/cuda_globals.cuh"
#include "cuda_moea/selection/rvea/kernels/elitism_selection.cuh"
#include "cuda_moea/core/cuda/cuda_ref_segment_ops.cuh"

namespace {

constexpr float CV_EPS     = 1e-8f;   // feasibility tolerance for CV boundary
constexpr float METRIC_MAX = 1e30f;   // bounded sentinel for invalid metric values

// Expands a Boolean predicate to an all-zero or all-one integer bitmask.
// return: scalar - -1 for true and 0 for false
__device__ __forceinline__ int bool_to_mask(
    const bool pred  // input: scalar - Boolean condition to expand into an integer mask
)
{
    return -static_cast<int>(pred);
}

// Selects float bit patterns using an all-zero or all-one mask.
// return: scalar - float assembled from the selected input bit pattern
__device__ __forceinline__ float bitselect_f32(
    const int mask,         // input: scalar - all-one bits select take_true; all-zero bits select take_false
    const float take_true,  // input: scalar - float value selected by an all-one mask
    const float take_false  // input: scalar - float value selected by an all-zero mask
)
{
    const unsigned int umask = static_cast<unsigned int>(mask);
    const unsigned int a     = __float_as_uint(take_true);
    const unsigned int b     = __float_as_uint(take_false);
    return __uint_as_float((a & umask) | (b & ~umask));
}

// __device__ __forceinline__ int bitselect_i32(
//     const int mask,                     // input: 0xFFFFFFFF -> take_true, 0x00000000 -> take_false
//     const int take_true,
//     const int take_false
// )
// {
//     const unsigned int umask = static_cast<unsigned int>(mask);
//     const unsigned int a     = static_cast<unsigned int>(take_true);
//     const unsigned int b     = static_cast<unsigned int>(take_false);
//     return static_cast<int>((a & umask) | (b & ~umask));
// }

// Keeps finite nonnegative metrics and substitutes a bounded sentinel otherwise.
// return: scalar - valid nonnegative metric or METRIC_MAX
__device__ __forceinline__ float sanitize_nonneg_metric(
    const float metric  // input: scalar - APD or constraint metric requiring a finite nonnegative sort value
)
{
    const int valid_mask = bool_to_mask(isfinite(metric) && (metric >= 0.f));
    return bitselect_f32(valid_mask, metric, METRIC_MAX);
}

// Matches the low 32 bits of the stable constrained radix key.
__device__ __forceinline__ uint constrained_priority(float cv, float apd) {
    const int feasible = bool_to_mask(cv <= CV_EPS);
    const float metric = sanitize_nonneg_metric(bitselect_f32(feasible, apd, cv));
    const uint flag = 1u ^ (static_cast<uint>(feasible) & 1u);
    return (flag << 31) | (__float_as_uint(metric) & 0x7fffffffu);
}

template<bool TrackValid = false>
__global__ void reduce_niche_winners_kernel(
    const int* refs, const float* cv, const float* apd,
    ull* winners, int count, int references)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int ref = i < count ? refs[i] : -1;
    const bool valid = static_cast<unsigned>(ref) < static_cast<unsigned>(references);
    if constexpr (TrackValid) {
        // If every reference is invalid the fallback selects the first N
        // stable constrained keys, as in the full radix-sort implementation.
        const bool any = __syncthreads_or(valid);
        if (any && threadIdx.x == 0) atomicExch(winners + references, 0ull);
    }
    if (valid) {
        // Stable input-index tie breaking is identical to the original sort.
        const ull key = (static_cast<ull>(constrained_priority(cv[i], apd[i])) << 32) |
                        static_cast<unsigned>(i);
        atomicMin(&winners[ref], key);
    }
}

struct IsNicheWinner {
    const int* refs;
    const ull* winners;
    int count;
    __device__ bool operator()(int i) const {
        const unsigned ref = static_cast<unsigned>(refs[i]);
        return ref < static_cast<unsigned>(count) && static_cast<unsigned>(winners[ref]) == static_cast<unsigned>(i);
    }
};

// Rank a row only in the exceptional case where every association failed.
// Include the original row in the comparison to reproduce stable radix ties.
__device__ bool keep_unassigned(int i, const int* refs, const float* cv,
                                const float* apd, int count) {
    const auto key = [=] __device__ (int j) {
        return (static_cast<ull>(static_cast<uint>(refs[j])) << 32) |
               constrained_priority(cv[j], apd[j]);
    };
    const ull current = key(i);
    int rank = 0;
    for (int j = 0; j < count; ++j) {
        const ull other = key(j);
        rank += other < current || (other == current && j < i);
    }
    return rank < count / 2;
}

// CUB visits candidates in merged-row order. A stable select therefore
// also provides the order expected by the survivor slot allocator.
struct ActiveRow {
    const int* refs;
    const float* cv;
    const float* apd;
    const ull* winners;
    int references, count;

    __device__ bool operator()(int i) const {
        if (winners[references] == ~0ull) return keep_unassigned(i, refs, cv, apd, count);
        return IsNicheWinner{refs, winners, references}(i);
    }
};

// One bit per input row. Store per-block counts beside the masks so the
// following launch can compute offsets without an inter-block spin loop.
__global__ void mark_active_rows(
    const int* refs, const float* cv, const float* apd, const ull* winners,
    int* masks, int* counts, int count, int references) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    bool keep = false;
    if (i < count) {
        if (winners[references] == ~0ull) {
            keep = keep_unassigned(i, refs, cv, apd, count);
        } else {
            keep = IsNicheWinner{refs, winners, references}(i);
        }
    }
    const unsigned mask = __ballot_sync(~0u, keep);
    __shared__ int sizes[8];
    const int warp = threadIdx.x / 32;
    if ((threadIdx.x & 31) == 0) {
        masks[blockIdx.x * 8 + warp] = static_cast<int>(mask);
        sizes[warp] = __popc(mask);
    }
    __syncthreads();
    if (warp == 0) {
        int size = threadIdx.x < 8 ? sizes[threadIdx.x] : 0;
        for (int d = 4; d; d /= 2) size += __shfl_down_sync(~0u, size, d);
        if (threadIdx.x == 0) counts[blockIdx.x] = size;
    }
}

__global__ void compact_active_rows(
    const int* masks, const int* counts, int* selected, int* active) {
    __shared__ int offsets[8];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x / 32;
    if (warp == 0) {
        int prefix = 0;
        for (int i = lane; i < blockIdx.x; i += 32) prefix += counts[i];
        for (int d = 16; d; d /= 2) prefix += __shfl_down_sync(~0u, prefix, d);
        const int base = __shfl_sync(~0u, prefix, 0);
        const int n = lane < 8 ? __popc(masks[blockIdx.x * 8 + lane]) : 0;
        int end = n;
        for (int d = 1; d < 8; d *= 2) {
            const int prev = __shfl_up_sync(~0u, end, d);
            if (lane >= d) end += prev;
        }
        if (lane < 8) offsets[lane] = base + end - n;
        if (blockIdx.x + 1 == gridDim.x && lane == 7) *active = base + end;
    }
    __syncthreads();
    const unsigned mask = masks[blockIdx.x * 8 + warp];
    const unsigned bit = 1u << lane;
    if (mask & bit) {
        selected[offsets[warp] + __popc(mask & (bit - 1))] = blockIdx.x * blockDim.x + threadIdx.x;
    }
}

__global__ void collect_niche_winners_kernel(
    const ull* winners, int* indices, int* count, int references)
{
    const int ref = blockIdx.x * blockDim.x + threadIdx.x;
    if (ref < references && winners[ref] != ~0ull) {
        indices[atomicAdd(count, 1)] = static_cast<int>(static_cast<uint>(winners[ref]));
    }
}

} // namespace

void rvea::select_active_prefix(
    const int* refs, const float* cv, const float* apd,
    ull* winners, int* scratch, int* selected, int* active,
    int capacity, int references, cudaStream_t stream, bool include_unused) {
    const int count = 2 * capacity;
    const int blocks = (count + 255) / 256;
    int* counts = scratch + 8 * blocks;
    CUDA_CHECK(cudaMemsetAsync(winners, 0xff, (references + 1) * sizeof(ull), stream));
    reduce_niche_winners_kernel<true><<<blocks, 256, 0, stream>>>(
        refs, cv, apd, winners, count, references);
    if (include_unused || capacity > 32768) {
        // The ballot kernel only emits survivors. Paired storage also needs
        // the unused slots, even for a small population. For larger inputs
        // CUB avoids a per-CTA scan over every preceding block.
        const cub::CountingInputIterator<int> ids(0);
        const ActiveRow live{refs, cv, apd, winners, references, count};
        size_t bytes = 0;
        auto compact = [&](void* temp) {
            if (include_unused)
                return cub::DevicePartition::If(temp, bytes, ids, selected, active, count, live, stream);
            return cub::DeviceSelect::If(temp, bytes, ids, selected, active, count, live, stream);
        };
        CUDA_CHECK(compact(nullptr));
        if (bytes > size_t(count) * sizeof(int))
            throw std::overflow_error("RVEA prefix scan exceeds the selection workspace");
        CUDA_CHECK(compact(scratch));
        return;
    }
    mark_active_rows<<<blocks, 256, 0, stream>>>(
        refs, cv, apd, winners, scratch, counts, count, references);
    compact_active_rows<<<blocks, 256, 0, stream>>>(scratch, counts, selected, active);
    CUDA_CHECK(cudaGetLastError());
}


// ========================================================================================================== //
// KERNEL: Build Constrained Key
// ========================================================================================================== //
// PURPOSE:
//   Build packed constrained sorting key for each mixed-population individual:
//     key = (ref_idx << 32) | (flag << 31) | metric_bits
//
// KEY LAYOUT:
//   [63:32] ref_idx
//   [31]    feasibility flag (0 = feasible, 1 = infeasible)
//   [30:0]  metric bits (__float_as_uint(metric) & 0x7FFFFFFF)
//
// METRIC RULE:
//   feasible (CV <= CV_EPS): metric = APD
//   infeasible:              metric = CV
// ========================================================================================================== //
// Packs reference ID, feasibility, and APD-or-CV priority into sortable keys.
__global__ void build_constrained_key_kernel(
    const int* __restrict__ d_refvec_idx,  // input: (N_mix,) - assigned reference index
    const float* __restrict__ d_mixcv,     // input: (N_mix,) - merged CV
    const float* __restrict__ d_apd,       // input: (N_mix,) - APD metric
    ull* __restrict__ d_sort_keys,         // output: (N_mix,) - packed constrained sort key
    int N_mix                              // input: scalar - merged population size
)
{
    for (int tidx = blockIdx.x * blockDim.x + threadIdx.x;
         tidx < N_mix;
         tidx += gridDim.x * blockDim.x) {

        const int   ref_idx   = d_refvec_idx[tidx];
        const float cv        = d_mixcv[tidx];
        const float apd       = d_apd[tidx];
        d_sort_keys[tidx] = (static_cast<ull>(static_cast<uint>(ref_idx)) << 32) |
                            constrained_priority(cv, apd);
    }
}

// ========================================================================================================== //
// KERNEL: Extract Segment Winners
// ========================================================================================================== //
// PURPOSE:
//   Select one winner per non-empty reference-vector segment after constrained sort.
//   Segment winner is identified by local rank == 0 in sorted order.
// ========================================================================================================== //
// Appends the first ranked individual of each valid reference segment.
__global__ void extract_segment_winners_kernel(
    const int* __restrict__ d_niche_rank,       // input: (N_mix,) - local rank in segment
    const int* __restrict__ d_sorted_mix_idx,   // input: (N_mix,) - sorted original indices
    const int* __restrict__ d_sorted_rpts_idx,  // input: (N_mix,) - sorted reference-vector index
    int* __restrict__ d_winner_gidx,            // output: (N_mix,) - device winner indices; only the prefix counted by d_winner_count is written
    int* __restrict__ d_winner_count,           // update: (1,) - device append counter; initialize to zero before collecting winners
    int N_mix,                                  // input: scalar - merged population size
    int N_ref                                   // input: scalar - number of valid reference vectors
)
{
    for (int tidx = blockIdx.x * blockDim.x + threadIdx.x;
         tidx < N_mix;
         tidx += gridDim.x * blockDim.x) {

        const int ref_idx = d_sorted_rpts_idx[tidx];
        if (d_niche_rank[tidx] == 0 && ref_idx >= 0 && ref_idx < N_ref) {
            const int pos = atomicAdd(d_winner_count, 1);
            d_winner_gidx[pos] = d_sorted_mix_idx[tidx];
        }
    }
}


// ========================================================================================================== //
// KERNEL: Build Winner-Only Truncation Keys
// ========================================================================================================== //
// PURPOSE:
//   Build winner-quality sort key without ref_idx prefix:
//     trunc_key = (flag << 63) | (metric_bits << 32) | tie32
//
// Semantics:
//   flag       = 0 if feasible else 1
//   metric     = feasible ? APD : CV
//   tie32      = global index (deterministic tie-break)
// ========================================================================================================== //
// Builds reference-independent quality keys with global-index tie breaking for segment winners.
__global__ void build_winner_trunc_key_kernel(
    const int* __restrict__ d_winner_gidx,  // input: (N_winners,) - winner indices
    const float* __restrict__ d_mixcv,      // input: (N_mix,) - merged CV
    const float* __restrict__ d_apd,        // input: (N_mix,) - APD metric
    ull* __restrict__ d_trunc_keys,         // output: (N_winners,) - packed trunc keys
    int N_winners                           // input: scalar - winner count
)
{
    for (int tidx = blockIdx.x * blockDim.x + threadIdx.x;
         tidx < N_winners;
         tidx += gridDim.x * blockDim.x) {

        const int gidx      = d_winner_gidx[tidx];
        const float cv      = d_mixcv[gidx];
        const float apd     = d_apd[gidx];
        const int feas_mask = bool_to_mask(cv <= CV_EPS);

        const float metric_raw  = bitselect_f32(feas_mask, apd, cv);
        const float metric_safe = sanitize_nonneg_metric(metric_raw);

        const uint metric_bits = __float_as_uint(metric_safe) & 0x7FFFFFFFu;
        const uint flag        = 1u ^ (static_cast<uint>(feas_mask) & 1u);
        const uint tie32       = static_cast<uint>(gidx);

        const ull flag_part   = static_cast<ull>(flag) << 63;
        const ull metric_part = static_cast<ull>(metric_bits) << 32;
        const ull tie_part    = static_cast<ull>(tie32);
        d_trunc_keys[tidx] = flag_part | metric_part | tie_part;
    }
}

// ========================================================================================================== //
// KERNEL: Gather Top-N Winners After Winner-Only Sort
// ========================================================================================================== //
// Maps sorted winner-local indices to the selected merged-population indices.
__global__ void gather_topn_winners_kernel(
    const int* __restrict__ d_sorted_winner_locidx,  // input: (N_winners,) - sorted winner-local indices
    const int* __restrict__ d_winner_gidx,           // input: (N_winners,) - winner global indices
    int* __restrict__ d_newpop_gidx,                 // output: (N,) - final selected indices
    int N                                            // input: scalar - output size
)
{
    for (int tidx = blockIdx.x * blockDim.x + threadIdx.x;
         tidx < N;
         tidx += gridDim.x * blockDim.x) {

        const int wloc = d_sorted_winner_locidx[tidx];
        d_newpop_gidx[tidx] = d_winner_gidx[wloc];
    }
}


// ========================================================================================================== //
// API: Run Full RVEA Elitism Selection Pipeline
// ========================================================================================================== //
// Selects one winner per reference niche and truncates excess winners by constrained quality.
void rvea::run_elitism_selection(
    const int* d_refvec_idx,   // input: (N_mix,) - assigned reference-vector index
    const float* d_mixcv,      // input: (N_mix,) - merged constraint value
    const float* d_apd,        // input: (N_mix,) - APD metric
    ull* d_sort_keys_ping,     // buffer: (N_mix,) - radix-sort key ping buffer
    ull* d_sort_keys_pong,     // buffer: (N_mix,) - radix-sort key pong buffer
    int* d_sort_idx_ping,      // buffer: (N_mix,) - radix-sort index ping buffer
    int* d_sort_idx_pong,      // buffer: (N_mix,) - radix-sort index pong buffer
    int* d_seg_head_idx,       // buffer: (N_mix,) - segment-head workspace
    int* d_sorted_rpts_idx,    // buffer: (N_mix,) - extracted reference index in sorted order
    int* d_niche_rank,         // buffer: (N_mix,) - local rank inside each reference segment
    int* d_winner_gidx,        // buffer: (N_mix,) - winner indices in merged-population space
    int* d_winner_count,       // buffer: (1,) - number of segment winners
    int* d_newpop_gidx,        // output: (N,) - device capacity; first N_active selected indices are valid, remaining entries are untouched
    int N,                     // input: scalar - next-generation population size
    int N_mix,                 // input: scalar - merged-population size
    int N_ref,                 // input: scalar - number of valid reference vectors
    int& N_active,             // output: scalar - host selected count, min(winner_count, N), or N for the zero-winner fallback
    cudaMemPool_t& exec_pool,  // input: scalar - memory pool for temporary storage
    cudaStream_t exec_stream,
    bool* sorted  // request stable merged-row order and report whether it was produced
)
{
    if (sorted) *sorted = false;
    if (N <= 0 || N_mix <= 0) {
        N_active = 0;
        return;
    }

    // At most N_ref winners can survive. When truncation is impossible, a
    // per-reference minimum gives the same winner set without sorting N_mix keys.
    if (N_ref > 0 && N_ref <= N && N_ref <= N_mix) {
        constexpr int threads = 256;
        CUDA_CHECK(cudaMemsetAsync(d_sort_keys_ping, 0xff, N_ref * sizeof(ull), exec_stream));
        CUDA_CHECK(cudaMemsetAsync(d_winner_count, 0, sizeof(int), exec_stream));
        reduce_niche_winners_kernel<false><<<(N_mix + threads - 1) / threads, threads, 0, exec_stream>>>(
            d_refvec_idx, d_mixcv, d_apd, d_sort_keys_ping, N_mix, N_ref);
        if (sorted) {
            const cub::CountingInputIterator<int> ids(0);
            const IsNicheWinner predicate{d_refvec_idx, d_sort_keys_ping, N_ref};
            size_t bytes = 0;
            CUDA_CHECK(cub::DeviceSelect::If(nullptr, bytes, ids, d_newpop_gidx, d_winner_count, N_mix, predicate, exec_stream));
            // The alternate radix keys are idle until the general fallback.
            void* scratch = d_sort_keys_pong;
            const bool separate = !scratch || bytes > size_t(N_mix) * sizeof(ull);
            if (separate) CUDA_CHECK(cudaMallocFromPoolAsync(&scratch, bytes, exec_pool, exec_stream));
            CUDA_CHECK(cub::DeviceSelect::If(scratch, bytes, ids, d_newpop_gidx, d_winner_count, N_mix, predicate, exec_stream));
            if (separate) CUDA_CHECK(cudaFreeAsync(scratch, exec_stream));
        } else {
            collect_niche_winners_kernel<<<(N_ref + threads - 1) / threads, threads, 0, exec_stream>>>(
                d_sort_keys_ping, d_winner_gidx, d_winner_count, N_ref);
        }
        CUDA_CHECK(cudaGetLastError());
        int selected = 0;
        CUDA_CHECK(cudaMemcpyAsync(&selected, d_winner_count, sizeof(int), cudaMemcpyDeviceToHost, exec_stream));
        CUDA_CHECK(cudaStreamSynchronize(exec_stream));
        if (selected > 0) {
            if (sorted) *sorted = true;
            else CUDA_CHECK(cudaMemcpyAsync(d_newpop_gidx, d_winner_gidx, selected * sizeof(int),
                                       cudaMemcpyDeviceToDevice, exec_stream));
            N_active = selected;
            return;
        }
        // With no valid niches the caller requires the first N globally sorted candidates.
    }

    // Phase 1: build constrained key, then initialize sort indices.
    build_constrained_key(
        d_refvec_idx, d_mixcv, d_apd,
        reinterpret_cast<unsigned long long*>(d_sort_keys_ping),
        N_mix,
        exec_stream
    );
    thrust::sequence(thrust::cuda::par.on(exec_stream), d_sort_idx_ping, d_sort_idx_ping + N_mix, 0);

    // Phase 2: sort by constrained key (ref group + feasibility + metric).
    ull* d_sorted_keys = d_sort_keys_ping;
    int* d_sorted_idx  = d_sort_idx_ping;
    ref_segment_ops::run_cub_radix_sorting(
        d_sorted_keys, d_sorted_idx,
        d_sort_keys_pong, d_sort_idx_pong,
        N_mix, exec_pool, exec_stream,
        0, 64
    );

    // Phase 3: detect reference segments and compute local rank in each segment.
    ref_segment_ops::mark_boundaries_extract_ref(
        d_sorted_keys, d_seg_head_idx, d_sorted_rpts_idx, N_mix, exec_stream
    );
    ref_segment_ops::run_segment_head_scan(d_seg_head_idx, N_mix, exec_pool, exec_stream);
    ref_segment_ops::compute_niche_rank(d_seg_head_idx, d_niche_rank, N_mix, exec_stream);

    // Phase 4: keep one winner per segment and truncate only when the winner count exceeds N.
    extract_segment_winners(
        d_niche_rank, d_sorted_idx, d_sorted_rpts_idx,
        d_winner_gidx, d_winner_count,
        N_mix, N_ref,
        exec_stream
    );

    int h_winner_count = 0;
    CUDA_CHECK(cudaMemcpyAsync(&h_winner_count, d_winner_count, INT_SIZE, cudaMemcpyDeviceToHost, exec_stream));
    CUDA_CHECK(cudaStreamSynchronize(exec_stream));

    generate_newpop_gidx(
        d_winner_gidx, h_winner_count,
        reinterpret_cast<const unsigned long long*>(d_sorted_keys),
        d_sorted_idx,
        d_mixcv, d_apd,
        d_newpop_gidx,
        N, N_mix,
        exec_pool,
        exec_stream
    );

    N_active = (h_winner_count > 0) ? std::min(h_winner_count, N) : N;
}

// ========================================================================================================== //
// API: Build Constrained Key
// ========================================================================================================== //
// Launches constrained radix-sort key construction for the merged population.
void rvea::build_constrained_key(
    const int* d_refvec_idx,          // input: (N_mix,) - device reference assignment per merged-population individual
    const float* d_mixcv,             // input: (N_mix,) - device constraint violation per merged-population individual
    const float* d_apd,               // input: (N_mix,) - device angle-penalized distance per merged-population individual
    unsigned long long* d_sort_keys,  // output: (N_mix,) - device packed reference/feasibility/metric sort keys
    int N_mix,                        // input: scalar - merged-population column count
    cudaStream_t exec_stream          // input: scalar - CUDA stream ordering all queued work
)
{
    if (N_mix <= 0) return;

    constexpr int BLK_SIZE = 256;
    const int GRID_SIZE = (N_mix + BLK_SIZE - 1) / BLK_SIZE;

    build_constrained_key_kernel<<<GRID_SIZE, BLK_SIZE, 0, exec_stream>>>(
        d_refvec_idx, d_mixcv, d_apd, reinterpret_cast<ull*>(d_sort_keys), N_mix
    );
    CUDA_CHECK(cudaGetLastError());
}

// ========================================================================================================== //
// API: Extract Segment Winners
// ========================================================================================================== //
// Resets the winner counter and extracts the first individual of each valid reference segment.
void rvea::extract_segment_winners(
    const int* d_niche_rank,       // input: (N_mix,) - device rank within each reference segment; zero identifies its winner
    const int* d_sorted_mix_idx,   // input: (N_mix,) - device sorted indices in merged-population space
    const int* d_sorted_rpts_idx,  // input: (N_mix,) - device reference IDs aligned with sorted population indices
    int* d_winner_gidx,            // output: (N_mix,) - device winner indices; only the prefix counted by d_winner_count is written
    int* d_winner_count,           // output: (1,) - device number of appended reference-segment winners
    int N_mix,                     // input: scalar - merged-population column count
    int N_ref,                     // input: scalar - number of reference directions
    cudaStream_t exec_stream       // input: scalar - CUDA stream ordering all queued work
)
{
    CUDA_CHECK(cudaMemsetAsync(d_winner_count, 0, INT_SIZE, exec_stream));
    if (N_mix <= 0) return;

    constexpr int BLK_SIZE = 256;
    const int GRID_SIZE = (N_mix + BLK_SIZE - 1) / BLK_SIZE;

    extract_segment_winners_kernel<<<GRID_SIZE, BLK_SIZE, 0, exec_stream>>>(
        d_niche_rank, d_sorted_mix_idx, d_sorted_rpts_idx, d_winner_gidx, d_winner_count, N_mix, N_ref
    );
    CUDA_CHECK(cudaGetLastError());
}

// ========================================================================================================== //
// API: Generate the active prefix of d_newpop_gidx
// ========================================================================================================== //
// Copies or truncates niche winners; when none exist, takes the first N sorted candidates.
void rvea::generate_newpop_gidx(
    const int* d_winner_gidx,               // input: (N_winners,) - device live winner indices in merged-population space
    int N_winners,                          // input: scalar - number of live entries in the winner index array
    const unsigned long long* d_sort_keys,  // input: (N_mix,) - reserved for compatibility
    const int* d_sorted_idx,                // input: (N_mix,) - device sorted merged-population indices; first N supply the zero-winner fallback
    const float* d_mixcv,                   // input: (N_mix,) - device constraint violation per merged-population individual
    const float* d_apd,                     // input: (N_mix,) - device angle-penalized distance per merged-population individual
    int* d_newpop_gidx,                     // output: (N,) - device capacity; writes min(N_winners, N) entries, or N for zero-winner fallback; tail is untouched
    int N,                                  // input: scalar - number of population columns
    int N_mix,                              // input: scalar - merged-population column count
    cudaMemPool_t& exec_pool,               // input: scalar - CUDA memory pool for stream-ordered scratch allocations
    cudaStream_t exec_stream                // input: scalar - CUDA stream ordering all queued work
)
{
    (void)d_sort_keys;

    if (N <= 0 || N_mix <= 0) return;
    if (N_winners < 0) N_winners = 0;

    // ------------------------------------------------------------------------------------------------------
    // Case 1: No winner extracted (fallback) -> take first N from globally sorted list.
    // ------------------------------------------------------------------------------------------------------
    if (N_winners == 0) {
        CUDA_CHECK(cudaMemcpyAsync(
            d_newpop_gidx, d_sorted_idx, static_cast<size_t>(N) * INT_SIZE,
            cudaMemcpyDeviceToDevice, exec_stream
        ));
        return;
    }

    // ------------------------------------------------------------------------------------------------------
    // Case 2: Exactly N winners -> direct copy.
    // ------------------------------------------------------------------------------------------------------
    if (N_winners == N) {
        CUDA_CHECK(cudaMemcpyAsync(
            d_newpop_gidx, d_winner_gidx, static_cast<size_t>(N) * INT_SIZE,
            cudaMemcpyDeviceToDevice, exec_stream
        ));
        return;
    }

    // ------------------------------------------------------------------------------------------------------
    // Case 3: N_winners < N -> copy winners only (paper-faithful: |P_{t+1}| <= N)
    // ------------------------------------------------------------------------------------------------------
    if (N_winners < N) {
        CUDA_CHECK(cudaMemcpyAsync(
            d_newpop_gidx, d_winner_gidx, static_cast<size_t>(N_winners) * INT_SIZE,
            cudaMemcpyDeviceToDevice, exec_stream
        ));
        return;
    }

    // ------------------------------------------------------------------------------------------------------
    // Case 4: N_winners > N — effectively unreachable when N == N_ref under normal
    // operation (at most N_ref unique ref segments → at most N_ref winners).
    // Retained as defensive fallback for unforeseen edge cases.
    // ------------------------------------------------------------------------------------------------------
    ull* d_trunc_keys_ping = nullptr;
    ull* d_trunc_keys_pong = nullptr;
    int* d_trunc_idx_ping  = nullptr;
    int* d_trunc_idx_pong  = nullptr;

    CUDA_CHECK(cudaMallocFromPoolAsync(&d_trunc_keys_ping, static_cast<size_t>(N_winners) * ULL_SIZE, exec_pool, exec_stream));
    CUDA_CHECK(cudaMallocFromPoolAsync(&d_trunc_keys_pong, static_cast<size_t>(N_winners) * ULL_SIZE, exec_pool, exec_stream));
    CUDA_CHECK(cudaMallocFromPoolAsync(&d_trunc_idx_ping,  static_cast<size_t>(N_winners) * INT_SIZE, exec_pool, exec_stream));
    CUDA_CHECK(cudaMallocFromPoolAsync(&d_trunc_idx_pong,  static_cast<size_t>(N_winners) * INT_SIZE, exec_pool, exec_stream));

    constexpr int BLK_SIZE = 256;
    const int GRID_WIN = (N_winners + BLK_SIZE - 1) / BLK_SIZE;
    const int GRID_OUT = (N + BLK_SIZE - 1) / BLK_SIZE;

    build_winner_trunc_key_kernel<<<GRID_WIN, BLK_SIZE, 0, exec_stream>>>(
        d_winner_gidx, d_mixcv, d_apd, d_trunc_keys_ping, N_winners
    );
    CUDA_CHECK(cudaGetLastError());

    thrust::sequence(thrust::cuda::par.on(exec_stream), d_trunc_idx_ping, d_trunc_idx_ping + N_winners);

    ull* d_keys_active = d_trunc_keys_ping;
    int* d_idx_active  = d_trunc_idx_ping;
    ref_segment_ops::run_cub_radix_sorting(
        d_keys_active, d_idx_active, d_trunc_keys_pong, d_trunc_idx_pong,
        N_winners, exec_pool, exec_stream, 0, 64
    );

    gather_topn_winners_kernel<<<GRID_OUT, BLK_SIZE, 0, exec_stream>>>(
        d_idx_active, d_winner_gidx, d_newpop_gidx, N
    );
    CUDA_CHECK(cudaGetLastError());

    CUDA_CHECK(cudaFreeAsync(d_trunc_idx_pong, exec_stream));
    CUDA_CHECK(cudaFreeAsync(d_trunc_idx_ping, exec_stream));
    CUDA_CHECK(cudaFreeAsync(d_trunc_keys_pong, exec_stream));
    CUDA_CHECK(cudaFreeAsync(d_trunc_keys_ping, exec_stream));
}
