#include <math_constants.h>

#include "cuda_moea/core/cuda/time_utils.h"

#include <thrust/transform_reduce.h>
#include <thrust/device_ptr.h>
#include <thrust/execution_policy.h>
#include <thrust/iterator/counting_iterator.h>

#include <climits>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <stdexcept>

#include <cub/cub.cuh>

#include "cuda_moea/core/cuda/cuda_warpreduce.cuh"
#include "cuda_moea/selection/nsga3/kernels/non_dominated_sort.cuh"
#include "cuda_moea/core/cuda/cuda_runtime_dominance.cuh"
#include "cuda_front_zero_3d.cuh"
#include "cuda_fronts_2d.cuh"
#include "cuda_front_index.cuh"
#include "cuda_large_fronts.cuh"
// ============================================================================================================= //
namespace {

// Owns a pair of timing events; create_stage_events initializes them and destroy_stage_events releases them.
struct CudaStageEventPair {
    cudaEvent_t start = nullptr; // scalar - owned stage-start event, null before creation or after release
    cudaEvent_t stop  = nullptr; // scalar - owned stage-stop event, null before creation or after release
};

// Creates a CUDA start/stop event pair for stage timing.
inline void create_stage_events(
    CudaStageEventPair& ev  // update: object - CUDA event pair to initialize
) {
    CUDA_CHECK(cudaEventCreate(&ev.start));
    CUDA_CHECK(cudaEventCreate(&ev.stop));
}

// Destroys the owned timing events and clears both handles.
inline void destroy_stage_events(
    CudaStageEventPair& ev  // update: object - CUDA event pair to destroy/reset
) {
    if (ev.stop)  cudaEventDestroy(ev.stop);
    if (ev.start) cudaEventDestroy(ev.start);
    ev.start = nullptr;
    ev.stop  = nullptr;
}

// Records the stage start marker on the supplied CUDA stream.
inline void stage_record_start(
    const CudaStageEventPair& ev,  // input: object - CUDA event pair containing start event
    cudaStream_t stream            // input: scalar - CUDA stream ordering all queued work
) {
    CUDA_CHECK(cudaEventRecord(ev.start, stream));
}

// Records the stage stop marker on the supplied CUDA stream.
inline void stage_record_stop(
    const CudaStageEventPair& ev,  // input: object - CUDA event pair containing stop event
    cudaStream_t stream            // input: scalar - CUDA stream ordering all queued work
) {
    CUDA_CHECK(cudaEventRecord(ev.stop, stream));
}

// Measures elapsed GPU time between completed event markers.
// return: scalar - elapsed GPU milliseconds
inline float stage_elapsed_ms(
    const CudaStageEventPair& ev  // input: object - CUDA event pair with recorded timestamps
) {
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, ev.start, ev.stop));
    return ms;
}

// Reads an environment flag, treating missing, empty, and zero-prefixed values as disabled.
// return: scalar - whether the environment value enables the flag
inline bool env_flag_enabled(
    const char* name  // input: object - host null-terminated environment-variable name
) {
    const char* value = std::getenv(name);
    return (value && value[0] != '\0' && value[0] != '0');
}

// Caches the environment switch controlling front-propagation timing.
// return: scalar - cached timing-enabled flag
inline bool front_prop_timing_enabled() {
    static int enabled = -1;
    if (enabled < 0) {
        enabled = env_flag_enabled("CUDA_MOEA_NDSORT_FRONT_PROP_TIMING") ? 1 : 0;
    }
    return (enabled != 0);
}

// Use the same edge-free path at initialization, CV activation and
// selection. Infeasible rows can otherwise require all unordered pairs.
inline bool use_spatial_rank(int m, int n, bool allow_spatial) {
    return use_large_fronts(n) || (allow_spatial && m == 3 && n >= 16384 && !ndsort_propagation_requested());
}

// MODULE: Front-propagation path heuristic state.
// PURPOSE: Share the latest propagation `iter_count` between init sorting and iterative sorting.
constexpr int FRONT_PROP_COO_QUEUE_ACTIVATE_ITER = 25;
constexpr int FRONT_PROP_CSR_QUEUE_ACTIVATE_ITER = 30;
static bool g_use_csr_queue_front_prop = true;
static int  g_prev_front_prop_iter_count = -1;

// Resets propagation history and selects the CSR queue as the initial path.
inline void reset_front_prop_path_heuristic_state() {
    g_use_csr_queue_front_prop = true;
    g_prev_front_prop_iter_count = -1;
}

// Chooses a propagation path using separate low and high iteration thresholds.
inline void apply_front_prop_path_hysteresis() {
    if (g_prev_front_prop_iter_count >= FRONT_PROP_CSR_QUEUE_ACTIVATE_ITER) {
        g_use_csr_queue_front_prop = true;
    } else if (g_prev_front_prop_iter_count >= 0 &&
               g_prev_front_prop_iter_count <= FRONT_PROP_COO_QUEUE_ACTIVATE_ITER) {
        g_use_csr_queue_front_prop = false;
    }
}

// Records the last propagation iteration count and applies path hysteresis.
inline void update_front_prop_path_heuristic_from_iter_count(
    int iter_count  // input: scalar - observed front propagation iteration count
) {
    g_prev_front_prop_iter_count = iter_count;
    apply_front_prop_path_hysteresis();
}

// A lane owns one target. Each block shares 32 candidate dominators across
// all its targets, building an incoming edge mask in each lane's registers.
constexpr int dominance_threads = 128;

template<int M>
__device__ __forceinline__ unsigned pareto_dominators(
    const float (&source_fv)[M][WS], const float (&target_fv)[M])
{
    unsigned mask = 0;
    #pragma unroll
    for (int r = 0; r < WS; ++r) {
        bool no_worse = true;
        bool better = false;
        #pragma unroll
        for (int m = 0; m < M; ++m) {
            const float a = source_fv[m][r];
            no_worse &= a <= target_fv[m];
            better |= a < target_fv[m];
        }
        if (no_worse && better) mask |= 1u << r;
    }
    return mask;
}

template<int M>
__device__ __forceinline__ unsigned tiled_dominators(
    const float* cv, const float* fv, int N)
{
    constexpr unsigned full_warp = 0xffffffffu;
    __shared__ float source_fv[M][WS];
    __shared__ float source_cv[WS];
    __shared__ unsigned source_feasible;
    const int first_source = blockIdx.y * WS;
    const int tid = threadIdx.x;
    const int lane = tid % WS;
    if (tid < WS) {
        const int src = first_source + lane;
        const float c = src < N ? cv[src] : 0.0f;
        source_cv[lane] = c;
        const unsigned feasible = __ballot_sync(full_warp, c == FEASIBLE_CV);
        if (lane == 0) source_feasible = feasible;
        #pragma unroll
        for (int m = 0; m < M; ++m) {
            source_fv[m][lane] = src < N ? fv[m * N + src] : 0.0f;
        }
    }
    __syncthreads();
    const int target = blockIdx.x * blockDim.x + tid;
    if (target - lane >= N) return 0;  // only whole warps can exit before the scan
    const float target_cv = target < N ? cv[target] : 0.0f;
    float target_fv[M];
    #pragma unroll
    for (int m = 0; m < M; ++m) {
        target_fv[m] = target < N ? fv[m * N + target] : 0.0f;
    }

    unsigned mask;
    if (target_cv == FEASIBLE_CV) {
        mask = source_feasible ? pareto_dominators(source_fv, target_fv) & source_feasible : 0;
    } else {
        mask = source_feasible;
        #pragma unroll
        for (int r = 0; r < WS; ++r) {
            if (source_cv[r] < target_cv) mask |= 1u << r;
        }
    }
    const int valid_sources = min(WS, N - first_source);
    mask &= full_warp >> (WS - valid_sources);
    if (target >= N) mask = 0;

    return mask;
}

template<int M, bool EmitPairs, bool CountIncoming = false>
__global__ void constraint_dominance_kernel(
    const float* __restrict__ cv,      // (N,) constraint violations
    const float* __restrict__ fv,      // (M, N) objective-major fitness
    int2* __restrict__ pairs,          // COO (dominator, dominatee)
    ll* __restrict__ pair_count,       // total edges discovered, including overflow
    ll capacity,                       // available COO slots
    uint32_t* __restrict__ incoming,   // (N, ceil(N / WS)) packed dominators
    int N, int* incoming_counts = nullptr, int objectives = M)
{
    constexpr unsigned full_warp = 0xffffffffu;
    const int tid = threadIdx.x;
    const int lane = tid % WS;
    const int target = blockIdx.x * blockDim.x + tid;
    const int first_source = blockIdx.y * WS;
    unsigned mask;
    if constexpr (M == 0)
        mask = runtime_dominators(cv, fv, N, N, objectives, target, first_source);
    else
        mask = tiled_dominators<M>(cv, fv, N);
    if (target - lane >= N) return;

    if constexpr (EmitPairs) {
        // One reservation per nonempty warp. The scan gives each target its own range.
        if (!__any_sync(full_warp, mask != 0)) return;
        const int count = __popc(mask);
        int prefix = count;
        #pragma unroll
        for (int delta = 1; delta < WS; delta *= 2) {
            const int prev = __shfl_up_sync(full_warp, prefix, delta);
            if (lane >= delta) prefix += prev;
        }
        const int total = __shfl_sync(full_warp, prefix, WS - 1);
        ull base = 0;
        if (lane == WS - 1) base = atomicAdd(reinterpret_cast<ull*>(pair_count), static_cast<ull>(prefix));
        base = __shfl_sync(full_warp, base, WS - 1);
        if (base >= static_cast<ull>(capacity)) return;
        if constexpr (CountIncoming) {
            // The lane owns a contiguous reservation. Count exactly its edges that
            // fit, including a partially stored target at the COO capacity boundary.
            const ull start = base + prefix - count;
            if (count && start < static_cast<ull>(capacity)) {
                const int stored = static_cast<int>(min(static_cast<ull>(count),
                                                        static_cast<ull>(capacity) - start));
                atomicAdd(&incoming_counts[target], stored);
            }
        }
        // Sparse tiles can write their few edges directly.
        if (total <= WS) {
            ull pos = base + prefix - count;
            while (mask && pos < static_cast<ull>(capacity)) {
                pairs[pos++] = make_int2(first_source + __ffs(mask) - 1, target);
                mask &= mask - 1;
            }
            return;
        }
        // Compact dense tiles into warp-local scratch for contiguous global stores.
        __shared__ unsigned staged[dominance_threads / WS][WS * WS];
        unsigned* warp_pairs = staged[tid / WS];
        int idx = prefix - count;
        while (mask) {
            warp_pairs[idx++] = (__ffs(mask) - 1) * WS + lane;
            mask &= mask - 1;
        }
        __syncwarp();
        for (int i = lane; i < total && base + i < static_cast<ull>(capacity); i += WS) {
            const unsigned edge = warp_pairs[i];
            pairs[base + i] = make_int2(first_source + edge / WS, target - lane + edge % WS);
        }
    } else if (target < N) {
        incoming[static_cast<size_t>(target) * gridDim.y + blockIdx.y] = mask;
    }
}

// IEEE ordered keys are monotone on all comparable floats (including
// signed zero). Once all source coordinates are <= the target, strict
// dominance is equivalent to a smaller key sum. 64 terms fit in 38 bits.
// Reuse the rank and live-set arrays until the graph has been built.
__global__ void sum_objective_keys(const float* fv, int* low, int* high, int n, int m) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    ull sum = 0;
    for (int k = 0; k < m; ++k) sum += front_zero_3d::ordered_key(fv[k * n + i]);
    low[i] = static_cast<int>(sum);
    high[i] = static_cast<int>(sum >> 32);
}

// A group of 32 targets owns a contiguous slab of the graph. Store the
// source-word dimension between group and lane for coalesced writes and reads.
template<int Fixed>
__global__ void build_front_graph(const float* cv, const float* fv, unsigned* graph,
                                  const int* low, const int* high, int n, int m) {
    const int target = blockIdx.x * blockDim.x + threadIdx.x;
    const int word = blockIdx.y;
    const int lane = threadIdx.x % WS;
    if constexpr (Fixed) {
        graph[(target / WS) * n + word * WS + lane] = tiled_dominators<Fixed>(cv, fv, n);
        return;
    }
    constexpr int rows_count = 64;
    __shared__ float rows[rows_count][WS];
    __shared__ float violations[WS];
    __shared__ int keys_lo[WS], keys_hi[WS];
    const int source = word * WS + lane;
    if (threadIdx.x < WS) {
        violations[lane] = cv[source];
        keys_lo[lane] = low[source];
        keys_hi[lane] = high[source];
    }
    for (int k = threadIdx.x / WS; k < (m + 7) / 8 * 8; k += blockDim.x / WS) {
        const int row = (k & 1) ? m - 1 - k / 2 : k / 2;
        rows[k][lane] = k < m ? fv[row * n + source] : 0.f;
    }
    __syncthreads();
    const float c = cv[target];
    unsigned mask = 0;
    if (c != FEASIBLE_CV) {
        #pragma unroll
        for (int r = 0; r < WS; ++r)
            if (violations[r] == FEASIBLE_CV || violations[r] < c) mask |= 1u << r;
    } else {
        const int lo = low[target], hi = high[target];
        #pragma unroll
        for (int r = 0; r < WS; ++r)
            if (violations[r] == FEASIBLE_CV && (keys_lo[r] != lo || keys_hi[r] != hi)) mask |= 1u << r;
        // Check both ends early. A rejected source cannot re-enter the mask.
        for (int k = 0; k < m && mask; k += 8) {
            float x[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int a = k + j;
                const int row = (a & 1) ? m - 1 - a / 2 : a / 2;
                x[j] = a < m ? fv[row * n + target] : CUDART_INF_F;
            }
            unsigned le = 0;
            #pragma unroll
            for (int r = 0; r < WS; ++r) {
                bool ok = true;
                #pragma unroll
                for (int j = 0; j < 8; ++j) ok &= rows[k + j][r] <= x[j];
                if (ok) le |= 1u << r;
            }
            mask &= le;
        }
    }
    graph[(target / WS) * n + word * WS + lane] = mask;
}

// Intersect each incoming row with the same immutable live set. The next
// stage reads a separate bitmap, so a front cannot release its successors
// during its own launch. Rank -1 denotes a row beyond the selection cutoff.
template<bool First>
__global__ void peel_front(const unsigned* graph, const unsigned* live, unsigned* next,
                           int* fronts, int* assigned, ll* edges, int rank, int n) {
    constexpr int warps = 8;
    __shared__ unsigned partial[warps][WS];
    const int group = blockIdx.x, lane = threadIdx.x % WS, warp = threadIdx.x / WS;
    const int target = group * WS + lane;
    const unsigned active = First ? ~0u : live[group];
    if (!active) {
        if (!threadIdx.x) next[group] = 0;
        return;
    }
    unsigned incoming = 0;
    for (int w = warp; w < n / WS; w += warps) {
        unsigned bits = graph[group * n + w * WS + lane];
        if constexpr (First) incoming += __popc(bits);
        else incoming |= bits & live[w];
    }
    partial[warp][lane] = incoming;
    __syncthreads();
    if (warp) return;
    #pragma unroll
    for (int i = 1; i < warps; ++i) {
        if constexpr (First) incoming += partial[i][lane];
        else incoming |= partial[i][lane];
    }
    const unsigned released = active & __ballot_sync(0xffffffffu, !incoming);
    if constexpr (First) {
        unsigned count = incoming;
        for (int d = WS / 2; d; d /= 2) count += __shfl_down_sync(0xffffffffu, count, d);
        if (!lane) atomicAdd(reinterpret_cast<ull*>(edges), static_cast<ull>(count));
        fronts[target] = incoming ? -1 : 0;
    } else if (released & (1u << lane)) {
        fronts[target] = rank;
    }
    if (!lane) {
        next[group] = active ^ released;
        atomicAdd(assigned, __popc(released));
    }
}

static int rank_front_graph(const float* cv, const float* fv, int* fronts, unsigned* graph,
                            int* scratch, ll* edges, int* assigned, int m, int n, int needed,
                            cudaMemPool_t pool, cudaStream_t stream) {
    if (n >= 4096 && n % 512 == 0) {
        const int rank = front_index::rank(cv, fv, fronts, graph, scratch, edges, assigned, m, n, needed, pool, stream);
        if (rank >= 0) return rank;
    }
    if (m > 9) sum_objective_keys<<<n / dominance_threads, dominance_threads, 0, stream>>>(fv, fronts, scratch, n, m);
    CUDA_CHECK(cudaGetLastError());
    const dim3 grid(n / dominance_threads, n / WS);
    switch (m) {
#define BUILD_GRAPH(K) case K: build_front_graph<K><<<grid, dominance_threads, 0, stream>>>(cv, fv, graph, fronts, scratch, n, m); break
        BUILD_GRAPH(4);
        BUILD_GRAPH(5);
        BUILD_GRAPH(6);
        BUILD_GRAPH(7);
        BUILD_GRAPH(8);
        BUILD_GRAPH(9);
#undef BUILD_GRAPH
        default: build_front_graph<0><<<grid, dominance_threads, 0, stream>>>(cv, fv, graph, fronts, scratch, n, m);
    }
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemsetAsync(edges, 0, sizeof(ll), stream));
    CUDA_CHECK(cudaMemsetAsync(assigned, 0, sizeof(int), stream));
    auto* live = reinterpret_cast<unsigned*>(scratch);
    auto* next = live + n / WS;
    int count = 0;
    for (int rank = 0; rank < n; ++rank) {
        if (!rank)
            peel_front<true><<<n / WS, 256, 0, stream>>>(graph, live, next, fronts, assigned, edges, rank, n);
        else
            peel_front<false><<<n / WS, 256, 0, stream>>>(graph, live, next, fronts, assigned, edges, rank, n);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaMemcpyAsync(&count, assigned, sizeof(int), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        if (count >= needed) return rank;
        std::swap(live, next);
    }
    throw std::runtime_error("non-dominated sorting failed to release the requested population");
}

} // namespace
// ============================================================================================================= //
// MODULE: Constraint-dominance pair launcher (COO).
// PURPOSE: Reset pair counter and dispatch the template-specialized pair kernel for runtime `M`.
// NOTES: Keeps async execution; callers clamp `d_dom_cnt` by `PAIRS_CAP` if overflow occurs.
// ================================================================================================== //
// Dispatches constraint-dominance COO generation for the objective count.
void compute_dompairs(
    const float* d_mixcv,     // input: (N_mix,) - constraint violations
    const float* d_mixfv,     // input: (M, N_mix) - objective values
    int* d_dompairs,          // output: (2 * PAIRS_CAP,) - COO dominance pairs
    ll* d_dom_cnt,            // output: (1,) - total pair count (64-bit)
    int N_mix,                // input: scalar - population size
    int M,                    // input: scalar - objective count
    ll PAIRS_CAP,             // input: scalar - pair buffer capacity
    cudaStream_t exec_stream  // input: scalar - CUDA stream ordering all queued work
)
{
    // ===== Step 1: Initialize global counter =====
    CUDA_CHECK(cudaMemsetAsync(d_dom_cnt, 0, LL_SIZE, exec_stream));

    const dim3 grid((N_mix + dominance_threads - 1) / dominance_threads,
                    (N_mix + WS - 1) / WS);
    #define LAUNCH_CONSTRAINT_DOMINATION_PAIRS_KERNEL(M) \
        constraint_dominance_kernel<M, true><<<grid, dominance_threads, 0, exec_stream>>>( \
            d_mixcv, d_mixfv, reinterpret_cast<int2*>(d_dompairs), d_dom_cnt, PAIRS_CAP, nullptr, N_mix)

    switch (M) {
        case 1: LAUNCH_CONSTRAINT_DOMINATION_PAIRS_KERNEL(1); break;
        case 2: LAUNCH_CONSTRAINT_DOMINATION_PAIRS_KERNEL(2); break;
        case 3: LAUNCH_CONSTRAINT_DOMINATION_PAIRS_KERNEL(3); break;
        case 4: LAUNCH_CONSTRAINT_DOMINATION_PAIRS_KERNEL(4); break;
        case 5: LAUNCH_CONSTRAINT_DOMINATION_PAIRS_KERNEL(5); break;
        case 6: LAUNCH_CONSTRAINT_DOMINATION_PAIRS_KERNEL(6); break;
        case 7: LAUNCH_CONSTRAINT_DOMINATION_PAIRS_KERNEL(7); break;
        case 8: LAUNCH_CONSTRAINT_DOMINATION_PAIRS_KERNEL(8); break;
        default:
            if (M < 1) throw std::invalid_argument("objective count must be positive");
            constraint_dominance_kernel<0, true><<<grid, dominance_threads, 0, exec_stream>>>(
                d_mixcv, d_mixfv, reinterpret_cast<int2*>(d_dompairs), d_dom_cnt, PAIRS_CAP, nullptr, N_mix, nullptr, M);
            break;
    }
    #undef LAUNCH_CONSTRAINT_DOMINATION_PAIRS_KERNEL

    CUDA_CHECK(cudaGetLastError());
    // CUDA_CHECK(cudaDeviceSynchronize());  // Uncomment for synchronous execution
}
// ============================================================================================================= //
// MODULE: Dominance bitmask launcher.
// PURPOSE: Dispatch the bitmask kernel specialization for runtime `M` and current population size.
// NOTES: Produces `(N_mix, ceil(N_mix/32))` row-wise packed domination bitsets.
// ========================================================================================================================== //
// Dispatches packed constraint-dominance generation for the objective count.
void compute_dominatee_bitmask(
    const float* __restrict__ d_mixcv,        // input: (N_mix,) - constraint violations
    const float* __restrict__ d_mixfv,        // input: (M, N_mix) - objective values
    uint32_t* __restrict__ d_dominatee_mask,  // output: (N_mix, N_tiles) - packed domination bitmask
    int N_mix,                                // input: scalar - merged population size
    int M,                                    // input: scalar - objective count
    cudaStream_t exec_stream                  // input: scalar - CUDA stream ordering all queued work
)
{
    const dim3 grid((N_mix + dominance_threads - 1) / dominance_threads,
                    (N_mix + WS - 1) / WS);
    #define LAUNCH_CONSTRAINT_DOMINATEE_BITMASK_KERNEL(M) \
        constraint_dominance_kernel<M, false><<<grid, dominance_threads, 0, exec_stream>>>( \
            d_mixcv, d_mixfv, nullptr, nullptr, 0, d_dominatee_mask, N_mix)

    switch (M) {
        case 1: LAUNCH_CONSTRAINT_DOMINATEE_BITMASK_KERNEL(1); break;
        case 2: LAUNCH_CONSTRAINT_DOMINATEE_BITMASK_KERNEL(2); break;
        case 3: LAUNCH_CONSTRAINT_DOMINATEE_BITMASK_KERNEL(3); break;
        case 4: LAUNCH_CONSTRAINT_DOMINATEE_BITMASK_KERNEL(4); break;
        case 5: LAUNCH_CONSTRAINT_DOMINATEE_BITMASK_KERNEL(5); break;
        case 6: LAUNCH_CONSTRAINT_DOMINATEE_BITMASK_KERNEL(6); break;
        case 7: LAUNCH_CONSTRAINT_DOMINATEE_BITMASK_KERNEL(7); break;
        case 8: LAUNCH_CONSTRAINT_DOMINATEE_BITMASK_KERNEL(8); break;
        default:
            if (M < 1) throw std::invalid_argument("objective count must be positive");
            constraint_dominance_kernel<0, false><<<grid, dominance_threads, 0, exec_stream>>>(
                d_mixcv, d_mixfv, nullptr, nullptr, 0, d_dominatee_mask, N_mix, nullptr, M);
            break;
    }
    #undef LAUNCH_CONSTRAINT_DOMINATEE_BITMASK_KERNEL

    CUDA_CHECK(cudaGetLastError());
    // CUDA_CHECK(cudaDeviceSynchronize());
}
// ================================================================================================== //
// Accumulates incoming domination counts from valid COO edges.
__global__ void count_dominatee_from_dompairs_kernel(
    const int* __restrict__ d_dompairs,  // input: (2 * PAIRS_CAP,) - COO dominance pairs
    int* __restrict__ d_dominatee,       // update: (N_mix,) - device incoming-domination counters; initialize to zero before counting all edges
    ll d_dom_cnt,                        // input: scalar - valid COO pair count
    int N_mix                            // input: scalar - population size (bounds check)
)
{
    // ===== Step 1: Global thread index and range check =====
    ll tidx = (ll)blockIdx.x * blockDim.x + threadIdx.x;
    if (tidx >= d_dom_cnt) return;

    // ===== Step 2: Read COO pair and atomically accumulate =====
    const int2 pair = reinterpret_cast<const int2*>(d_dompairs)[tidx];
    const int dominatee = pair.y;   // q: dominated individual
    if (dominatee >= 0 && dominatee < N_mix) {
        atomicAdd(&d_dominatee[dominatee], 1);
    }
}
// ================================================================================================== //
// MODULE: COO dominatee-count launcher.
// PURPOSE: Launch the COO counting kernel and populate `d_dominatee` from COO pairs.
// ================================================================================================== //
// Launches accumulation of incoming domination counts from valid COO edges.
void count_dominatee_from_dompairs(
    const int* d_dompairs,    // input: (2 * PAIRS_CAP,) - COO dominance pairs
    int* d_dominatee,         // update: (N_mix,) - device incoming-domination counters; initialize to zero before counting all edges
    ll dom_count,             // input: scalar - valid COO pair count
    int N_mix,                // input: scalar - population size
    cudaStream_t exec_stream  // input: scalar - CUDA stream ordering all queued work
)
{
    if (dom_count <= 0) {
        return;
    }

    // ===== Step 1: Configure launch bounds =====
    constexpr ll BLK_SIZE = 256;
    const ll GRID_SIZE = (dom_count + BLK_SIZE - 1) / BLK_SIZE;

    // ===== Step 2: Dispatch COO counting kernel =====
    count_dominatee_from_dompairs_kernel<<<GRID_SIZE, BLK_SIZE, 0, exec_stream>>>
                                        (d_dompairs, d_dominatee, dom_count, N_mix);
    CUDA_CHECK(cudaGetLastError());
    // CUDA_CHECK(cudaDeviceSynchronize());
}
// A zero-capacity emission counts the exact graph without storing any edges.
// Only a fallback that actually needs COO pays for its allocation.
static int* allocate_coo(const float* cv, const float* fv, ll* count, int n, int m, ll capacity,
                         cudaMemPool_t pool, cudaStream_t stream) {
    compute_dompairs(cv, fv, nullptr, count, n, m, 0, stream);
    ll exact;
    CUDA_CHECK(cudaMemcpyAsync(&exact, count, sizeof(exact), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    int* pairs;
    CUDA_CHECK(cudaMallocFromPoolAsync(&pairs, size_t(max(1LL, min(exact, capacity))) * sizeof(int2), pool, stream));
    return pairs;
}

// Return the total edge count while accumulating in-degrees only for stored COO edges.
static ll build_counted_dompairs(const float* cv, const float* fv, int* pairs, ll* edge_count,
                                 int* incoming_counts, int n, int objectives, ll capacity,
                                 cudaStream_t stream) {
    if (objectives == 3) {
        CUDA_CHECK(cudaMemsetAsync(edge_count, 0, sizeof(ll), stream));
        const dim3 grid((n + dominance_threads - 1) / dominance_threads, (n + WS - 1) / WS);
        constraint_dominance_kernel<3, true, true><<<grid, dominance_threads, 0, stream>>>(
            cv, fv, reinterpret_cast<int2*>(pairs), edge_count, capacity, nullptr, n, incoming_counts);
        CUDA_CHECK(cudaGetLastError());
    } else {
        compute_dompairs(cv, fv, pairs, edge_count, n, objectives, capacity, stream);
    }
    ll total;
    CUDA_CHECK(cudaMemcpyAsync(&total, edge_count, sizeof(ll), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    if (objectives != 3) {
        count_dominatee_from_dompairs(pairs, incoming_counts, min(total, capacity), n, stream);
    }
    return total;
}

// =============================================================================================== //
// MODULE: Bitmask row popcount kernel.
// PURPOSE: Sum packed domination bits per row and output row-wise domination counts.
// NOTES: Uses an aligned `uint2` fast path when row storage permits vectorized loads.
// memory alignment version (so claimed)
// Counts incoming domination bits in each packed row.
template<
    unsigned int WPB // input: scalar - warps per CUDA block
>
__global__ void count_dominatee_from_bitmask_kernel(
    const uint32_t* __restrict__ d_dominatee_mask,  // input: (N_mix, N_tiles) - packed domination bitmask
    int* __restrict__ d_dominatee,                  // output: (N_mix,) - domination count per row
    int N_mix,                                      // input: scalar - population size
    int N_tiles                                     // input: scalar - words per row
)
{
    constexpr unsigned int BLK_SIZE = WPB * WS;

    const int row = blockIdx.x;
    if (row >= N_mix) return;

    const size_t row_offset = (size_t)row * N_tiles;
    int local_sum = 0;

    // ===== Key Fix: Check alignment before vectorized access =====
    // uint2 requires 8-byte alignment, which means row_offset must be even
    // (since each uint32_t is 4 bytes, offset*4 must be divisible by 8)
    const bool is_aligned = ((row_offset & 1) == 0);

    if (is_aligned && N_tiles >= 2) {
        // Vectorized path: row start address is 8-byte aligned
        const uint2* row_ptr_u2 = reinterpret_cast<const uint2*>(d_dominatee_mask + row_offset);
        const int u2_count = N_tiles / 2;

        for (int i = threadIdx.x; i < u2_count; i += BLK_SIZE) {
            const uint2 data = row_ptr_u2[i];
            local_sum += __popc(data.x) + __popc(data.y);
        }

        // Handle trailing element if N_tiles is odd
        if ((N_tiles & 1) && threadIdx.x == 0) {
            local_sum += __popc(d_dominatee_mask[row_offset + N_tiles - 1]);
        }
    } else {
        // Scalar fallback path: row start address is NOT 8-byte aligned
        // This occurs when N_tiles is odd AND row is odd
        for (int i = threadIdx.x; i < N_tiles; i += BLK_SIZE) {
            local_sum += __popc(d_dominatee_mask[row_offset + i]);
        }
    }

    // ===== Intra-warp reduction =====
    #pragma unroll
    for (int offset = WS >> 1; offset > 0; offset >>= 1) {
        local_sum += __shfl_down_sync(0xFFFFFFFFu, local_sum, offset);
    }

    // ===== Inter-warp reduction via shared memory =====
    __shared__ int warp_sums[WPB];

    const int warp_idx = threadIdx.x / WS;
    const int lane_idx = threadIdx.x % WS;

    if (lane_idx == 0) {
        warp_sums[warp_idx] = local_sum;
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        int final_sum = 0;
        #pragma unroll
        for (int i = 0; i < WPB; ++i) {
            final_sum += warp_sums[i];
        }
        d_dominatee[row] = final_sum;
    }
}
// ================================================================================================== //
// Launches packed-row popcounts for incoming domination counts.
void count_dominatee_from_bitmask(
    const uint32_t* d_dominatee_mask,  // input: (N_mix, N_tiles) - packed domination bitmask
    int* d_dominatee,                  // output: (N_mix,) - domination count per individual
    int N_mix,                         // input: scalar - population size
    cudaStream_t exec_stream           // input: scalar - CUDA stream ordering all queued work
)
{
    // ===== Step 1: Derive bitmask geometry =====
    const int N_tiles = (N_mix + WS - 1) / WS;
    // ===== Step 2: Configure launch parameters =====
    constexpr int WPB  = 8;            // Warps per block for counting
    constexpr int BLK_SIZE = WPB * WS;
    // ===== Step 3: Launch the row-wise bitcount kernel =====
    count_dominatee_from_bitmask_kernel<WPB><<<N_mix, BLK_SIZE, 0, exec_stream>>>
                                        (d_dominatee_mask, d_dominatee, N_mix, N_tiles);
    CUDA_CHECK(cudaGetLastError());
    // CUDA_CHECK(cudaDeviceSynchronize());
}
// ================================================================================================== //
// MODULE: Front-0 assignment kernel.
// PURPOSE: Assign individuals with zero domination count to front 0 and count assignments.
// =============================================================================================== //
// Assigns front zero to undominated individuals and counts those assignments.
__global__ void front_initialization_kernel(
    const int* __restrict__ d_dominatee,  // input: (N_mix,) - domination count per individual
    int* __restrict__ d_fronts,           // update: (N_mix,) - device front indices; -1 marks unassigned entries eligible for front zero
    int* __restrict__ d_asgn_cnt,         // update: (1,) - device cumulative assignment counter, normally initialized to zero
    int N_mix                             // input: scalar - population size
)
{
    // ===== Step 1: Global thread index and range check =====
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= N_mix) return;

    // ===== Step 2: Assign front 0 to non-dominated entries =====
    if (d_dominatee[tid] == 0) {
        const int old_front = atomicCAS(&d_fronts[tid], -1, 0);
        if (old_front == -1) {
            atomicAdd(d_asgn_cnt, 1);
        }
    }
}
// =============================================================================================== //
// MODULE: Front-0 assignment launcher.
// PURPOSE: Launch `front_initialization_kernel` to initialize the first Pareto front.
// =============================================================================================== //
// Launches initial front assignments from incoming domination counts.
void initialize_front(
    const int* d_dominatee,   // input: (N_mix,) - domination count per individual
    int* d_fronts,            // update: (N_mix,) - device front indices; -1 marks unassigned entries eligible for front zero
    int* d_asgn_cnt,          // update: (1,) - device cumulative assignment counter, normally initialized to zero
    int N_mix,                // input: scalar - population size
    cudaStream_t exec_stream  // input: scalar - CUDA stream ordering all queued work
)
{
    // ===== Step 1: Configure launch bounds =====
    constexpr int BLK_SIZE = 256;
    const int GRID_SIZE = (N_mix + BLK_SIZE - 1) / BLK_SIZE;

    // ===== Step 2: Dispatch front-0 assignment kernel =====
    front_initialization_kernel<<<GRID_SIZE, BLK_SIZE, 0, exec_stream>>>(d_dominatee, d_fronts, d_asgn_cnt, N_mix);

    CUDA_CHECK(cudaGetLastError());
    // CUDA_CHECK(cudaDeviceSynchronize());
}
// =============================================================================================== //
// MODULE: COO front propagation kernel.
// PURPOSE: Process COO pairs for one front level and enqueue newly released dominatees to the next front.
// =============================================================================================== //
// Releases dominatees of the current front and assigns newly unblocked individuals to the next front.
__global__ void fronts_propagation_kernel(
    int* __restrict__ d_dompairs,   // input: (2 * PAIRS_CAP,) - COO dominance pairs
    int* __restrict__ d_dominatee,  // update: (N_mix,) - remaining domination count
    int* __restrict__ d_fronts,     // update: (N_mix,) - front index per individual
    int* __restrict__ d_new_front,  // update: (1,) - next-front discovery flag
    int* __restrict__ d_asgn_cnt,   // update: (1,) - cumulative assignment count
    ll d_dom_cnt,                   // input: scalar - valid COO pair count
    int N_mix,                      // input: scalar - population size
    int max_front                   // input: scalar - current front index
)
{
    // ===== Step 1: Thread indexing with 64-bit support =====
    ll tidx   = (ll)blockIdx.x * blockDim.x + threadIdx.x;
    ll stride = (ll)blockDim.x * gridDim.x;
    int lane_idx = threadIdx.x % WS;

    int lane_asn = 0;
    int lane_new = 0;

    // ===== Step 2: Grid-stride loop over dominance pairs =====
    for (ll s = tidx; s < d_dom_cnt; s += stride) {
        int2 pair = reinterpret_cast<int2*>(d_dompairs)[s];
        int dominator = pair.x;
        int dominatee = pair.y;

        if (d_fronts[dominator] != max_front) continue;

        // ===== Step 3: Update dominatee count and assign if ready =====
        int prev = atomicSub(&d_dominatee[dominatee], 1);

        if (prev == 1) {
            int old = atomicMax(&d_fronts[dominatee], max_front + 1);

            if (old == -1) {
                lane_asn += 1;
                lane_new = 1;
            }
        }
    }
    // ===== Step 4: Warp-level reduction for aggregation =====
    lane_asn = warp_reduce_sum<int, WS>(lane_asn);
    lane_new = warp_reduce_or<int, WS>(lane_new);
    // constexpr uint32_t FMASK = 0xFFFFFFFFu;
    // const uint32_t bits      = __ballot_sync(FMASK, lane_new != 0);
    // lane_new = (bits != 0) ? 1 : 0;

    // ===== Step 5: Commit results to global memory =====
    if (lane_idx == 0) {
        if (lane_asn) atomicAdd(d_asgn_cnt, lane_asn);
        if (lane_new) atomicOr(d_new_front, 1);
    }
}
// ==============================================================================
// MODULE: COO front propagation loop.
// PURPOSE: Iteratively apply the COO propagation kernel until no new front appears or `N` is reached.
// =============================================================================================== //
// Propagates fronts over COO edges until enough individuals are assigned or no new front appears.
// return: object - final front index and propagation iteration count
static std::pair<int, int> propagate_fronts_coo(
    int* d_dompairs,          // input: (2 * PAIRS_CAP,) - COO dominance pairs
    int* d_dominatee,         // update: (N_mix,) - remaining domination count
    int* d_fronts,            // update: (N_mix,) - front index per individual
    int* d_new_front,         // update: (1,) - next-front discovery flag
    int* d_asgn_cnt,          // update: (1,) - cumulative assignment count
    ll dom_count,             // input: scalar - valid COO pair count
    int N_mix,                // input: scalar - population size
    int N,                    // input: scalar - target selected count
    bool use_prop_free_mode,  // input: scalar - early-exit hint for prop-free mode
    cudaStream_t exec_stream  // input: scalar - CUDA stream ordering all queued work
)
{
    // int device;
    // cudaGetDevice(&device);
    // cudaDeviceProp prop;
    // cudaGetDeviceProperties(&prop, device);
    // ===== Step 1: Configure kernel launch parameters =====
    constexpr ll BLK_SIZE = 256;
    ll GRID_SIZE_DOMCOUNT = (dom_count + BLK_SIZE - 1) / BLK_SIZE;
    const int MAX_GRID_SIZE = (SM_COUNT * MAX_THREADS_PER_SM) / BLK_SIZE;
    // const int MAX_GRID_SIZE = prop.multiProcessorCount * BLK_SIZE;
    // const int MAX_GRID_SIZE = (SM_COUNT * 8);
    int GRID_SIZE = (int)min(GRID_SIZE_DOMCOUNT, (ll)MAX_GRID_SIZE);

    // ===== Step 2: Initialize loop variables =====
    int max_front    = 0;
    int iter_count   = 0;
    int is_new_front = 1;
    int h_asgn_count = 0;

    // ===== Step 3: Front propagation loop =====
    while (true) {
        // printf("iteration ... \n");
        CUDA_CHECK(cudaStreamSynchronize(exec_stream));
        CUDA_CHECK(cudaMemcpy(&is_new_front, d_new_front, INT_SIZE, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&h_asgn_count,  d_asgn_cnt, INT_SIZE, cudaMemcpyDeviceToHost));

        if (!is_new_front || h_asgn_count >= N || use_prop_free_mode) {
            break;
        }

        CUDA_CHECK(cudaMemsetAsync(d_new_front, 0, INT_SIZE, exec_stream));
        fronts_propagation_kernel<<<GRID_SIZE, BLK_SIZE, 0, exec_stream>>>
                            (d_dompairs, d_dominatee, d_fronts, d_new_front, d_asgn_cnt, dom_count, N_mix, max_front);
        CUDA_CHECK(cudaGetLastError());
        max_front++;
        iter_count++;
    }
    // std::cout << "NDS iteration count: " << iter_count << std::endl;
    return std::make_pair(max_front, iter_count);
}
// =============================================================================================== //
// ==================== MODULE: CSR-Based Front Propagation ====================
// =============================================================================================== //

// At N_mix = 131072 the number of edges can exceed INT_MAX, even
// though individual vertex IDs and per-vertex degrees still fit in int.
// The scan accumulator, sentinel and atomic write cursors must all be wide.
// Accumulates the outgoing COO edge count for each dominator.
__global__ void histogram_dominator_outdeg_kernel(
    const int* __restrict__ d_dompairs,  // input: (2 * PAIRS_CAP,) - COO dominance pairs
    ull* __restrict__ d_out_degree,      // update: (N_mix,) - device outgoing-edge counters initialized to zero before accumulation
    ll dom_count_used,                   // input: scalar - valid COO pair count
    int N_mix                            // input: scalar - population size
)
{
    ll tidx   = (ll)blockIdx.x * blockDim.x + threadIdx.x;
    ll stride = (ll)blockDim.x * gridDim.x;
    for (ll s = tidx; s < dom_count_used; s += stride) {
        int2 pair = reinterpret_cast<const int2*>(d_dompairs)[s];
        atomicAdd(&d_out_degree[pair.x], 1ull);
    }
}

// Scatters COO dominatees into CSR adjacency using initialized row write cursors.
__global__ void scatter_dompairs_to_csr_kernel(
    const int* __restrict__ d_dompairs,  // input: (2 * PAIRS_CAP,) - COO dominance pairs
    int* __restrict__ d_col_idx,         // output: (dom_count_used,) - CSR adjacency list
    ull* __restrict__ d_write_offset,    // update: (N_mix,) - device write cursors initialized from CSR row starts; advanced atomically
    ll dom_count_used,                   // input: scalar - valid COO pair count
    int N_mix                            // input: scalar - population size
)
{
    ll tidx   = (ll)blockIdx.x * blockDim.x + threadIdx.x;
    ll stride = (ll)blockDim.x * gridDim.x;
    for (ll s = tidx; s < dom_count_used; s += stride) {
        int2 pair = reinterpret_cast<const int2*>(d_dompairs)[s];
        const ull pos = atomicAdd(&d_write_offset[pair.x], 1ull);
        d_col_idx[pos] = pair.y;
    }
}

// Writes the final CSR row offset equal to the number of stored edges.
__global__ void set_csr_sentinel_kernel(
    ull* __restrict__ d_row_ptr,  // update: (N_mix + 1,) - CSR row pointer
    int N_mix,                    // input: scalar - population size
    ull val                       // input: scalar - sentinel value (`dom_count_used`)
)
{
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        d_row_ptr[N_mix] = val;
    }
}

// Builds CSR row offsets and adjacency from COO dominance edges using pool scratch arrays.
static void build_csr_from_coo(
    const int* d_dompairs,    // input: (2 * PAIRS_CAP,) - COO dominance pairs
    ll dom_count_used,        // input: scalar - valid COO pair count
    ull* d_row_ptr,           // output: (N_mix + 1,) - CSR row pointer
    int* d_col_idx,           // output: (dom_count_used,) - CSR adjacency list
    int N_mix,                // input: scalar - population size
    cudaMemPool_t exec_pool,  // input: scalar - CUDA memory pool
    cudaStream_t exec_stream  // input: scalar - CUDA stream ordering all queued work
)
{
    constexpr int BLK = 256;
    const ll GRID_EDGE = min((dom_count_used + BLK - 1) / BLK, (ll)(SM_COUNT * 16));

    // 1. Allocate d_out_degree, memset 0
    ull* d_out_degree = nullptr;
    CUDA_CHECK(cudaMallocFromPoolAsync(&d_out_degree, (size_t)N_mix * sizeof(ull), exec_pool, exec_stream));
    CUDA_CHECK(cudaMemsetAsync(d_out_degree, 0, (size_t)N_mix * sizeof(ull), exec_stream));

    // 2. Histogram
    histogram_dominator_outdeg_kernel<<<(int)GRID_EDGE, BLK, 0, exec_stream>>>(
        d_dompairs, d_out_degree, dom_count_used, N_mix);
    CUDA_CHECK(cudaGetLastError());

    // 3. ExclusiveSum: d_out_degree → d_row_ptr[0..N_mix-1]
    void*  d_temp = nullptr;
    size_t temp_bytes = 0;
    cub::DeviceScan::ExclusiveSum(d_temp, temp_bytes, d_out_degree, d_row_ptr, N_mix, exec_stream);
    CUDA_CHECK(cudaMallocFromPoolAsync(&d_temp, temp_bytes, exec_pool, exec_stream));
    cub::DeviceScan::ExclusiveSum(d_temp, temp_bytes, d_out_degree, d_row_ptr, N_mix, exec_stream);
    CUDA_CHECK(cudaFreeAsync(d_temp, exec_stream));

    // 4. Sentinel
    set_csr_sentinel_kernel<<<1, 1, 0, exec_stream>>>(d_row_ptr, N_mix, static_cast<ull>(dom_count_used));
    CUDA_CHECK(cudaGetLastError());

    // 5. Allocate d_write_offset, copy from d_row_ptr
    ull* d_write_offset = nullptr;
    CUDA_CHECK(cudaMallocFromPoolAsync(&d_write_offset, (size_t)N_mix * sizeof(ull), exec_pool, exec_stream));
    CUDA_CHECK(cudaMemcpyAsync(d_write_offset, d_row_ptr, (size_t)N_mix * sizeof(ull), cudaMemcpyDeviceToDevice, exec_stream));

    // 6. Scatter
    scatter_dompairs_to_csr_kernel<<<(int)GRID_EDGE, BLK, 0, exec_stream>>>(
        d_dompairs, d_col_idx, d_write_offset, dom_count_used, N_mix);
    CUDA_CHECK(cudaGetLastError());

    // 7. Free scratch
    CUDA_CHECK(cudaFreeAsync(d_write_offset, exec_stream));
    CUDA_CHECK(cudaFreeAsync(d_out_degree, exec_stream));
}

// Traverses the current CSR frontier and appends newly unblocked dominatees to the next frontier.
__global__ void expand_frontier_csr_kernel(
    const ull* __restrict__ d_row_ptr,      // input: (N_mix + 1,) - CSR row pointer
    const int* __restrict__ d_col_idx,      // input: (dom_count_used,) - CSR adjacency list
    int* __restrict__ d_dominatee,          // update: (N_mix,) - remaining domination count
    int* __restrict__ d_fronts,             // update: (N_mix,) - front index per individual
    const int* __restrict__ d_frontier_in,  // input: (N_mix,) - device queue capacity; first frontier_in_size entries are current-front population indices
    int* __restrict__ d_frontier_out,       // output: (N_mix,) - device queue capacity; appended next-front indices occupy the prefix counted by d_frontier_out_size
    int* __restrict__ d_frontier_out_size,  // update: (1,) - device next-front append counter; initialize to zero for this expansion
    int warps_per_node,                     // input: parallel warp groups per frontier node
    int frontier_in_size,                   // input: scalar - current frontier size
    int current_front                       // input: scalar - current front index
)
{
    constexpr uint32_t FMASK = 0xFFFFFFFFu;
    const int lane_idx = threadIdx.x % WS;
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) / WS;
    const int f = warp / warps_per_node;
    if (f >= frontier_in_size) return;
    const int node = d_frontier_in[f];
    const ull row_begin = d_row_ptr[node];
    const ull row_end = d_row_ptr[node + 1];
    const int offset = (warp % warps_per_node) * WS;
    const int degree = static_cast<int>(row_end - row_begin);
    for (int base = offset; base < degree; base += WS * warps_per_node) {
        const int local = base + lane_idx;
        const bool valid = local < degree;
        bool should_enqueue = false;
        int dominatee_node = -1;

        if (valid) {
            dominatee_node = d_col_idx[row_begin + local];
            int prev = atomicSub(&d_dominatee[dominatee_node], 1);
            should_enqueue = (prev == 1);
            if (should_enqueue) {
                d_fronts[dominatee_node] = current_front + 1;
            }
        }

        uint32_t enq_mask = __ballot_sync(FMASK, should_enqueue);
        if (enq_mask) {
            int base_pos = 0;
            if (lane_idx == 0) {
                base_pos = atomicAdd(d_frontier_out_size, __popc(enq_mask));
            }
            base_pos = __shfl_sync(FMASK, base_pos, 0);

            if (should_enqueue) {
                uint32_t lane_mask = (1u << lane_idx);
                int prefix = __popc(enq_mask & (lane_mask - 1u));
                d_frontier_out[base_pos + prefix] = dominatee_node;
            }
        }
    }
}

// Appends zero-domination individuals to the initial frontier and assigns front zero.
__global__ void seed_frontier_kernel(
    const int* __restrict__ d_dominatee,  // input: (N_mix,) - domination count per individual
    int* __restrict__ d_fronts,           // update: (N_mix,) - front index per individual
    int* __restrict__ d_frontier,         // output: (N_mix,) - initial frontier queue
    int* __restrict__ d_frontier_size,    // update: (1,) - device append counter, initialized to zero before seeding
    int N_mix                             // input: scalar - population size
)
{
    constexpr uint32_t FMASK = 0xFFFFFFFFu;
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int lane_idx = threadIdx.x % WS;

    bool should_enqueue = (tid < N_mix) && (d_dominatee[tid] == 0);
    if (should_enqueue) {
        d_fronts[tid] = 0;
    }

    uint32_t enq_mask = __ballot_sync(FMASK, should_enqueue);
    if (enq_mask) {
        int base_pos = 0;
        if (lane_idx == 0) {
            base_pos = atomicAdd(d_frontier_size, __popc(enq_mask));
        }
        base_pos = __shfl_sync(FMASK, base_pos, 0);

        if (should_enqueue) {
            int prefix = __popc(enq_mask & ((1u << lane_idx) - 1u));
            d_frontier[base_pos + prefix] = tid;
        }
    }
}

// Propagates fronts through a host-driven CSR queue until selection is filled.
// return: object - final front index and propagation iteration count
static std::pair<int, int> propagate_fronts_csr_queue(
    int* d_dompairs,          // input: (2 * PAIRS_CAP,) - COO dominance pairs
    int* d_dominatee,         // update: (N_mix,) - remaining domination count
    int* d_fronts,            // update: (N_mix,) - front index per individual
    int* d_asgn_cnt,          // update: (1,) - cumulative assignment count
    ll dom_count_used,        // input: scalar - valid COO pair count
    int N_mix,                // input: scalar - population size
    int N,                    // input: scalar - target selected count
    cudaMemPool_t exec_pool,  // input: scalar - CUDA memory pool
    cudaStream_t exec_stream  // input: scalar - CUDA stream ordering all queued work
)
{
    // Initial sorting enters here before frontier seeding, so publish the edgeless front explicitly.
    if (dom_count_used == 0) {
        CUDA_CHECK(cudaMemsetAsync(d_fronts, 0, static_cast<size_t>(N_mix) * INT_SIZE, exec_stream));
        CUDA_CHECK(cudaMemcpyAsync(d_asgn_cnt, &N_mix, INT_SIZE, cudaMemcpyHostToDevice, exec_stream));
        return {0, 0};
    }
    const bool timing_enabled = front_prop_timing_enabled();

    // Timing breakdown (host + stream sections) to diagnose CSR front propagation regressions.
    double alloc_host_ms      = 0.0;
    double queue_loop_host_ms = 0.0;
    double copyback_host_ms   = 0.0;
    double free_host_ms       = 0.0;
    float  csr_build_gpu_ms   = 0.0f;
    float  seed_gpu_ms        = 0.0f;
    float  bfs_expand_gpu_ms  = 0.0f;
    int    bfs_kernel_launches = 0;
    int    max_frontier_seen   = 0;

    // ----- Allocate temporary buffers from exec_pool -----
    ull* d_row_ptr        = nullptr;
    int* d_col_idx        = nullptr;
    int* d_frontier_ping  = nullptr;
    int* d_frontier_pong  = nullptr;
    int* d_frontier_size  = nullptr;

    auto try_alloc = [&]() -> cudaError_t {
        cudaError_t err;
        err = cudaMallocFromPoolAsync(&d_row_ptr,       (size_t)(N_mix + 1) * sizeof(ull), exec_pool, exec_stream);
        if (err != cudaSuccess) return err;
        err = cudaMallocFromPoolAsync(&d_col_idx,       (size_t)dom_count_used * INT_SIZE, exec_pool, exec_stream);
        if (err != cudaSuccess) return err;
        err = cudaMallocFromPoolAsync(&d_frontier_ping, (size_t)N_mix * INT_SIZE, exec_pool, exec_stream);
        if (err != cudaSuccess) return err;
        err = cudaMallocFromPoolAsync(&d_frontier_pong, (size_t)N_mix * INT_SIZE, exec_pool, exec_stream);
        if (err != cudaSuccess) return err;
        err = cudaMallocFromPoolAsync(&d_frontier_size, INT_SIZE, exec_pool, exec_stream);
        if (err != cudaSuccess) return err;
        if (err != cudaSuccess) return err;
        return cudaSuccess;
    };

    auto free_all = [&]() {
        if (d_frontier_size)  cudaFreeAsync(d_frontier_size, exec_stream);
        if (d_frontier_pong)  cudaFreeAsync(d_frontier_pong, exec_stream);
        if (d_frontier_ping)  cudaFreeAsync(d_frontier_ping, exec_stream);
        if (d_col_idx)        cudaFreeAsync(d_col_idx, exec_stream);
        if (d_row_ptr)        cudaFreeAsync(d_row_ptr, exec_stream);
    };

    if (timing_enabled) {
        Timer alloc_timer;
        if (cudaError_t alloc_err = try_alloc(); alloc_err != cudaSuccess) {
            alloc_host_ms = alloc_timer.elapsed_ms();
            // No COO fallback here: fail fast on CSR queue allocation errors.
            free_all();
            CUDA_CHECK(alloc_err);
            return {0, 0};
        }
        alloc_host_ms = alloc_timer.elapsed_ms();
    } else {
        if (cudaError_t alloc_err = try_alloc(); alloc_err != cudaSuccess) {
            free_all();
            CUDA_CHECK(alloc_err);
            return {0, 0};
        }
    }

    CudaStageEventPair ev_build;
    CudaStageEventPair ev_seed;
    CudaStageEventPair ev_expand;
    if (timing_enabled) {
        create_stage_events(ev_build);
        create_stage_events(ev_seed);
        create_stage_events(ev_expand);
    }

    // ----- Build CSR -----
    if (timing_enabled) stage_record_start(ev_build, exec_stream);
    build_csr_from_coo(d_dompairs, dom_count_used, d_row_ptr, d_col_idx, N_mix, exec_pool, exec_stream);
    if (timing_enabled) stage_record_stop(ev_build, exec_stream);

    // ----- Seed frontier (front-0) -----
    CUDA_CHECK(cudaMemsetAsync(d_frontier_size, 0, INT_SIZE, exec_stream));

    constexpr int BLK = 256;
    int GRID_NODE = (N_mix + BLK - 1) / BLK;
    if (timing_enabled) stage_record_start(ev_seed, exec_stream);
    seed_frontier_kernel<<<GRID_NODE, BLK, 0, exec_stream>>>(
        d_dominatee, d_fronts, d_frontier_ping, d_frontier_size, N_mix);
    CUDA_CHECK(cudaGetLastError());
    if (timing_enabled) stage_record_stop(ev_seed, exec_stream);

    // ----- Host-loop BFS -----
    int max_front = 0;
    int h_frontier_size = 0;
    int h_total_assigned = 0;
    bool build_timed = false;
    bool seed_timed = false;
    bool expand_pending = false;
    auto queue_loop_body = [&]() {
        while (true) {
            CUDA_CHECK(cudaStreamSynchronize(exec_stream));

            if (timing_enabled) {
                if (!build_timed) {
                    csr_build_gpu_ms = stage_elapsed_ms(ev_build);
                    build_timed = true;
                }
                if (!seed_timed) {
                    seed_gpu_ms = stage_elapsed_ms(ev_seed);
                    seed_timed = true;
                }
                if (expand_pending) {
                    bfs_expand_gpu_ms += stage_elapsed_ms(ev_expand);
                    expand_pending = false;
                }
            }

            CUDA_CHECK(cudaMemcpy(&h_frontier_size, d_frontier_size, INT_SIZE, cudaMemcpyDeviceToHost));
            h_total_assigned += h_frontier_size;

            if (h_frontier_size == 0 || h_total_assigned >= N) break;
            if (timing_enabled && h_frontier_size > max_frontier_seen) max_frontier_seen = h_frontier_size;

            // Reset next frontier counter
            CUDA_CHECK(cudaMemsetAsync(d_frontier_size, 0, INT_SIZE, exec_stream));

            // Ping-pong buffers
            int* d_in  = (max_front & 1) ? d_frontier_pong : d_frontier_ping;
            int* d_out = (max_front & 1) ? d_frontier_ping : d_frontier_pong;

            constexpr int WARPS_PER_BLK = BLK / WS;
            // Deep dominance chains expose very few frontier rows at a time.
            // Stripe those rows across warps so long adjacency lists use several SMs.
            const int warps_per_node = max(1, min((N_mix + WS - 1) / WS, 2048 / h_frontier_size));
            const int GRID_FRONTIER = (h_frontier_size * warps_per_node + WARPS_PER_BLK - 1) / WARPS_PER_BLK;
            if (timing_enabled) stage_record_start(ev_expand, exec_stream);
            expand_frontier_csr_kernel<<<GRID_FRONTIER, BLK, 0, exec_stream>>>(
                d_row_ptr, d_col_idx, d_dominatee, d_fronts,
                d_in, d_out, d_frontier_size, warps_per_node,
                h_frontier_size, max_front);
            CUDA_CHECK(cudaGetLastError());
            if (timing_enabled) {
                stage_record_stop(ev_expand, exec_stream);
                expand_pending = true;
                bfs_kernel_launches++;
            }

            max_front++;
        }
    };

    if (timing_enabled) {
        Timer queue_loop_timer;
        queue_loop_body();
        queue_loop_host_ms = queue_loop_timer.elapsed_ms();
    } else {
        queue_loop_body();
    }

    // Update d_asgn_cnt on device
    if (timing_enabled) {
        Timer copyback_timer;
        CUDA_CHECK(cudaMemcpyAsync(d_asgn_cnt, &h_total_assigned, INT_SIZE, cudaMemcpyHostToDevice, exec_stream));
        copyback_host_ms = copyback_timer.elapsed_ms();
    } else {
        CUDA_CHECK(cudaMemcpyAsync(d_asgn_cnt, &h_total_assigned, INT_SIZE, cudaMemcpyHostToDevice, exec_stream));
    }

    // Free all temporaries
    if (timing_enabled) {
        Timer free_timer;
        free_all();
        free_host_ms = free_timer.elapsed_ms();
    } else {
        free_all();
    }

    if (timing_enabled) {
        destroy_stage_events(ev_expand);
        destroy_stage_events(ev_seed);
        destroy_stage_events(ev_build);

        std::cout << std::fixed << std::setprecision(3)
                  << "[TIMING][ndsort][front_prop][csr_queue] alloc_host=" << alloc_host_ms
                  << " ms, csr_build_gpu=" << csr_build_gpu_ms
                  << " ms, seed_gpu=" << seed_gpu_ms
                  << " ms, queue_loop_host=" << queue_loop_host_ms
                  << " ms, bfs_expand_gpu=" << bfs_expand_gpu_ms
                  << " ms, copyback_host=" << copyback_host_ms
                  << " ms, free_host=" << free_host_ms
                  << " ms, bfs_kernels=" << bfs_kernel_launches
                  << ", max_frontier=" << max_frontier_seen
                  << ", max_front=" << max_front
                  << std::endl;
    }

    return {max_front, max_front};
}

// MODULE: COO/CSR_QUEUE front-propagation path selector.
// PURPOSE: Select and run CSR queue or COO_QUEUE propagation directly.
// NOTES: `CUDA_MOEA_NDSORT_FORCE_COO_QUEUE=1` forces COO_QUEUE; `CUDA_MOEA_NDSORT_FORCE_CSR_QUEUE=1` forces CSR queue.
// Dispatches the CSR queue path or the COO fallback according to propagation history.
// return: object - final front index and propagation iteration count
static std::pair<int, int> propagate_fronts_csr(
    int* d_dompairs,          // input: (2 * PAIRS_CAP,) - COO dominance pairs
    int* d_dominatee,         // update: (N_mix,) - remaining domination count
    int* d_fronts,            // update: (N_mix,) - front index per individual
    int* d_new_front,         // update: (1,) - COO_QUEUE next-front discovery flag
    int* d_asgn_cnt,          // update: (1,) - cumulative assignment count
    ll dom_count_used,        // input: scalar - valid COO pair count
    int N_mix,                // input: scalar - population size
    int N,                    // input: scalar - target selected count
    bool prefer_csr_queue,    // input: scalar - heuristic preference for CSR queue propagation
    cudaMemPool_t exec_pool,  // input: scalar - CUDA memory pool
    cudaStream_t exec_stream  // input: scalar - CUDA stream ordering all queued work
)
{
    const bool force_coo_queue = env_flag_enabled("CUDA_MOEA_NDSORT_FORCE_COO_QUEUE");
    const bool force_csr_queue = env_flag_enabled("CUDA_MOEA_NDSORT_FORCE_CSR_QUEUE");
    const bool timing_enabled  = front_prop_timing_enabled();
    const bool use_csr_queue = force_csr_queue || (!force_coo_queue && prefer_csr_queue);

    if (use_csr_queue) {
        if (timing_enabled) {
            if (force_csr_queue) {
                std::cout << "[TIMING][ndsort][front_prop] forcing csr_queue path "
                          << "(CUDA_MOEA_NDSORT_FORCE_CSR_QUEUE=1)" << std::endl;
            } else {
                std::cout << "[TIMING][ndsort][front_prop] selecting csr_queue path" << std::endl;
            }
        }
        return propagate_fronts_csr_queue(d_dompairs, d_dominatee, d_fronts, d_asgn_cnt,
                                          dom_count_used, N_mix, N, exec_pool, exec_stream);
    }

    if (timing_enabled) {
        if (force_coo_queue) {
            std::cout << "[TIMING][ndsort][front_prop] forcing coo_queue path "
                      << "(CUDA_MOEA_NDSORT_FORCE_COO_QUEUE=1)" << std::endl;
        } else {
            std::cout << "[TIMING][ndsort][front_prop] heuristic selects coo_queue path" << std::endl;
        }
    }

    int is_new_front = 1;
    CUDA_CHECK(cudaMemcpyAsync(d_new_front, &is_new_front, INT_SIZE, cudaMemcpyHostToDevice, exec_stream));
    initialize_front(d_dominatee, d_fronts, d_asgn_cnt, N_mix, exec_stream);
    return propagate_fronts_coo(d_dompairs, d_dominatee, d_fronts, d_new_front, d_asgn_cnt,
                                dom_count_used, N_mix, N, false, exec_stream);
}

bool ndsort_propagation_requested() {
    return front_prop_timing_enabled() || env_flag_enabled("CUDA_MOEA_NDSORT_FORCE_COO_QUEUE") ||
           env_flag_enabled("CUDA_MOEA_NDSORT_FORCE_CSR_QUEUE");
}

// Initialization, CV refresh and environmental selection differ only in
// the number of rows required. A rejected accelerator leaves no state
// for the general index to consume. It rebuilds from the original arrays.
int rank_implicit_fronts(const float* cv, const float* fv, int* fronts, int* scratch,
                         int* assigned, int m, int n, int needed,
                         cudaMemPool_t pool, cudaStream_t stream, FrontIndex index) {
    if (m < 1 || n < 1 || n > INT_MAX - 1024 || needed < 1 || needed > n)
        throw std::invalid_argument("Invalid NSGA-III front dimensions or requested count");
    // A point leaves the index if no live point is at least as good in
    // every objective and strictly better in one. Ordered leaves index
    // one or two axes and bound the other with an exact live minimum.
    int cutoff = -1;
    if (m == 2 && index != FrontIndex::Owim) {
        if (index == FrontIndex::Hierarchical)
            cutoff = large_fronts::hierarchy_2d::rank(cv, fv, fronts, scratch, assigned, n, needed, pool, stream);
        else
            cutoff = fronts_2d::compute(cv, fv, fronts, assigned, scratch, nullptr, 0, n, needed, pool, stream);
    } else if (m == 3 && index != FrontIndex::Owim && large_fronts::ordered_3d::worth_building(n)) {
        const auto rank = index == FrontIndex::Hierarchical ? large_fronts::ordered_3d::rank<true>
                                                            : large_fronts::ordered_3d::rank<false>;
        cutoff = rank(cv, fv, fronts, scratch, assigned, n, needed, pool, stream);
    }
    if (cutoff >= 0) return cutoff;
    return large_fronts::rank_general(cv, fv, fronts, scratch, assigned, m, n, needed, pool, stream,
                                      index == FrontIndex::Owim);
}

// Select the first complete front without an edge list. The caller packs
// the live columns into fv[m][n]. Both row buffers and output hold n ints.
// The returned indices are ordered by their original population position.
int select_spatial_front_zero(const float* cv, const float* fv, int* fronts, int* scratch,
                              int* assigned, int* output, int m, int n,
                              cudaMemPool_t pool, cudaStream_t stream) {
    if (n <= 0) return 0;
    large_fronts::rank(cv, fv, fronts, scratch, assigned, m, n, 1, pool, stream);
    const cub::CountingInputIterator<int> ids(0);
    const auto first = [fronts] __device__ (int i) { return fronts[i] == 0; };
    size_t bytes = 0;
    CUDA_CHECK(cub::DeviceSelect::If(nullptr, bytes, ids, output, assigned, n, first, stream));
    void* temp = scratch;
    if (bytes > size_t(n) * sizeof(int))
        CUDA_CHECK(cudaMallocFromPoolAsync(&temp, bytes, pool, stream));
    CUDA_CHECK(cub::DeviceSelect::If(temp, bytes, ids, output, assigned, n, first, stream));
    if (temp != scratch) CUDA_CHECK(cudaFreeAsync(temp, stream));
    int count;
    CUDA_CHECK(cudaMemcpyAsync(&count, assigned, sizeof(int), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    return count;
}

// Ranks the initial population by constraint dominance and initializes propagation-path history.
// return: scalar - final assigned front index
int run_ndsort_init(
    cudaStreamSync cuda_streams,  // input: object - CUDA stream and synchronization-event bundle; execution stream orders allocations and kernels
    float* d_cv,                  // input: (N,) - device constraint violations
    float* d_fv,                  // input: (M, N) - device objective-major fitness matrix
    int* d_fronts,                // output: (N,) - device zero-based nondomination front indices
    int* d_dompairs_init,         // buffer: (2 * PAIRS_CAP_INIT,) - COO pairs; null for grouped graphs or exact-sized three-objective workspace
    int* d_dominatee_init,        // buffer: (N,) - device incoming domination counts
    ll* d_dom_cnt,                // buffer: (1,) - device total number of discovered dominance edges
    int* d_asgn_cnt,              // buffer: (1,) - device cumulative count of assigned individuals
    int* d_new_front,             // buffer: (1,) - device flag recording discovery of another front
    ll PAIRS_CAP_INIT,            // input: scalar - initial COO capacity measured in dominance pairs
    int M,                        // input: scalar - objective count
    int N,                        // input: scalar - population size
    cudaMemPool_t exec_pool,      // input: scalar - CUDA memory pool
    bool allow_spatial            // input: caller permits a -1 edge count on the linear-space path
)
{
    // Start a new front-propagation routing epoch and seed it with the init-stage observation below.
    reset_front_prop_path_heuristic_state();

    cudaStream_t& exec_stream = cuda_streams.exec_stream;
    // Initial full ranking can otherwise hold more COO edges than the
    // two decision matrices together, even when later fronts are sparse.
    if (!d_dompairs_init && use_spatial_rank(M, N, allow_spatial)) {
        CUDA_CHECK(cudaMemsetAsync(d_dom_cnt, -1, LL_SIZE, exec_stream));
        return large_fronts::rank(d_cv, d_fv, d_fronts, d_dominatee_init, d_asgn_cnt,
                                  M, N, N, exec_pool, exec_stream);
    }
    // Use async memset on exec_stream to maintain async execution
    CUDA_CHECK(cudaMemsetAsync(d_fronts,         -1,     N * INT_SIZE, exec_stream));
    CUDA_CHECK(cudaMemsetAsync(d_dominatee_init,  0,     N * INT_SIZE, exec_stream));
    CUDA_CHECK(cudaMemsetAsync(d_dom_cnt,         0,          LL_SIZE, exec_stream));
    CUDA_CHECK(cudaMemsetAsync(d_asgn_cnt,        0,         INT_SIZE, exec_stream));

    int is_new_front = 1;
    CUDA_CHECK(cudaMemcpyAsync(d_new_front, &is_new_front, INT_SIZE, cudaMemcpyHostToDevice, exec_stream));

    if (!d_dompairs_init && use_front_graph(M, N)) {
        unsigned* graph;
        CUDA_CHECK(cudaMallocFromPoolAsync(&graph, size_t(N) * (N / WS) * sizeof(unsigned), exec_pool, exec_stream));
        const int cutoff = rank_front_graph(d_cv, d_fv, d_fronts, graph, d_dominatee_init, d_dom_cnt,
                                            d_asgn_cnt, M, N, N, exec_pool, exec_stream);
        CUDA_CHECK(cudaFreeAsync(graph, exec_stream));
        update_front_prop_path_heuristic_from_iter_count(cutoff);
        return cutoff;
    }
    if (!d_dompairs_init && M == 2 && N >= 4096) {
        const int cutoff = fronts_2d::compute(d_cv, d_fv, d_fronts, d_asgn_cnt, d_dominatee_init,
                                               d_dom_cnt, PAIRS_CAP_INIT, N, N, exec_pool, exec_stream);
        CUDA_CHECK(cudaMemsetAsync(d_dominatee_init, 0, size_t(N) * sizeof(int), exec_stream));
        if (cutoff >= 0) {
            update_front_prop_path_heuristic_from_iter_count(cutoff);
            return cutoff;
        }
        CUDA_CHECK(cudaMemsetAsync(d_fronts, -1, size_t(N) * sizeof(int), exec_stream));
    }
    const bool own_pairs = !d_dompairs_init && (M == 2 || M == 3);
    if (own_pairs) d_dompairs_init = allocate_coo(d_cv, d_fv, d_dom_cnt, N, M, PAIRS_CAP_INIT, exec_pool, exec_stream);
    const ll h_dom_count_init = build_counted_dompairs(d_cv, d_fv, d_dompairs_init, d_dom_cnt,
                                                      d_dominatee_init, N, M, PAIRS_CAP_INIT, exec_stream);
    if (h_dom_count_init > PAIRS_CAP_INIT) {
        std::cout << "[WARNING] Init dominance pairs overflow: " << h_dom_count_init
                  << " > " << PAIRS_CAP_INIT << ". Results may be approximate." << std::endl;
    }
    const ll dom_count_used = min(h_dom_count_init, PAIRS_CAP_INIT);
    if (dom_count_used == 0) {
        std::cout << "[INFO][ndsort_init] dom_count_used=0 (N=" << N
                  << ", M=" << M
                  << ", h_dom_count_init=" << h_dom_count_init
                  << "); skipping COO dominatee-count kernel." << std::endl;
    }

    // ===== Step 4+5: Front-0 assignment + front propagation (CSR_QUEUE / COO_QUEUE selector) =====
    auto [max_front, iter_count] = propagate_fronts_csr(
        d_dompairs_init, d_dominatee_init, d_fronts, d_new_front, d_asgn_cnt,
        dom_count_used, N, N, true, exec_pool, exec_stream);

    update_front_prop_path_heuristic_from_iter_count(iter_count);
    std::cout << "intial NDS iter_count is " << iter_count << std::endl;
    if (own_pairs) CUDA_CHECK(cudaFreeAsync(d_dompairs_init, exec_stream));
    return max_front;
}
// ==================================================================================================================== //
// MODULE: Main non-dominated sorting routine.
// PURPOSE: Run adaptive COO/CSR non-dominated sorting for the mixed population during iterative evolution.
// ================================================================================================================================
// Ranks the merged population using the selected COO or packed dominance representation.
// return: scalar - cutoff front index containing the selection boundary
int run_ndsort(
    float* d_mixcv,              // input: (N_mix,) - constraint violations
    float* d_mixfv,              // input: (M, N_mix) - objective values
    int* d_mixfronts,            // output: (N_mix,) - front index per individual
    int* d_dompairs,             // buffer: (2 * PAIRS_CAP,) - COO pairs; null for grouped graphs or exact-sized three-objective fallback
    uint32_t* d_dominatee_mask,  // buffer: (N_mix, ceil(N_mix / WS)) - packed incoming edges; nullable for existence-only and lazy graph paths
    int* d_dominatee,            // buffer: (N_mix,) - domination count, or a presence flag on the three-objective query path
    ll* d_dom_cnt,               // buffer: (1,) - COO edge count or a conservative bound for an existence-only query
    int* d_asgn_cnt,             // buffer: (1,) - cumulative assignment count
    int* d_new_front,            // buffer: (1,) - next-front discovery flag
    ll PAIRS_CAP,                // input: scalar - pair buffer capacity
    bool& use_prop_free_mode,    // update: scalar - toggle prop-free (dominatee-bitmask) mode
    int n_iter,                  // input: scalar - current iteration index
    int N_iter,                  // input: scalar - total iteration count
    int M,                       // input: scalar - objective count
    int N,                       // input: scalar - target selection count; merged arrays have N_mix = 2 * N columns
    cudaStream_t exec_stream,    // input: scalar - CUDA stream ordering all queued work
    cudaMemPool_t exec_pool,     // input: scalar - CUDA memory pool
    bool allow_spatial           // input: caller permits a -1 edge count on the linear-space path
)
{
    const int N_mix = 2 * N;
    if (!d_dompairs && use_spatial_rank(M, N, allow_spatial)) {
        CUDA_CHECK(cudaMemsetAsync(d_dom_cnt, -1, LL_SIZE, exec_stream));
        return large_fronts::rank(d_mixcv, d_mixfv, d_mixfronts, d_dominatee, d_asgn_cnt,
                                  M, N_mix, N, exec_pool, exec_stream);
    }
    if (!d_dompairs && use_front_graph(M, N_mix)) {
        // At high dimension the first front often fills the entire parent
        // population. Only materialize the graph if the proof fails.
        unsigned* graph = d_dominatee_mask;
        if (!graph) {
            if (N_mix % 512 == 0) {
                const int cutoff = front_index::rank<true>(
                    d_mixcv, d_mixfv, d_mixfronts, nullptr, d_dominatee, d_dom_cnt, d_asgn_cnt,
                    M, N_mix, N, exec_pool, exec_stream);
                if (cutoff >= 0) return cutoff;
            }
            CUDA_CHECK(cudaMallocFromPoolAsync(&graph, size_t(N_mix) * (N_mix / WS) * sizeof(unsigned),
                                                exec_pool, exec_stream));
        }
        const int cutoff = rank_front_graph(d_mixcv, d_mixfv, d_mixfronts, graph, d_dominatee,
                                            d_dom_cnt, d_asgn_cnt, M, N_mix, N, exec_pool, exec_stream);
        if (!d_dominatee_mask) CUDA_CHECK(cudaFreeAsync(graph, exec_stream));
        return cutoff;
    }
    // ===== Step 1: Configure switching mechanism parameters =====
    constexpr int HISTORY_WINDOW       = 5;
    constexpr float PROGRESS_THRESHOLD = 5.0f;
    const int threshold_iter = max(50, static_cast<int>((N_iter * PROGRESS_THRESHOLD) / 100.0f));
    static int iter_count_window[HISTORY_WINDOW] = {0};
    if (n_iter == 0) {
        memset(iter_count_window, 0, HISTORY_WINDOW * INT_SIZE);
    }
    apply_front_prop_path_hysteresis();

    // ===== Step 2: Initialize arrays (async on exec_stream) =====
    CUDA_CHECK(cudaMemsetAsync(d_mixfronts,    -1,     N_mix * INT_SIZE, exec_stream));
    CUDA_CHECK(cudaMemsetAsync(d_dominatee,     0,     N_mix * INT_SIZE, exec_stream));
    CUDA_CHECK(cudaMemsetAsync(d_asgn_cnt,      0,             INT_SIZE, exec_stream));

    int is_new_front = 1;
    CUDA_CHECK(cudaMemcpyAsync(d_new_front, &is_new_front, INT_SIZE, cudaMemcpyHostToDevice, exec_stream));

    // ===== Step 3: Compute dominance relationships (COO or CSR mode) =====
    // A preceding generation with cutoff zero makes a first-front query worthwhile.
    // When replacing a COO pass, also certify that its edge buffer could not have overflowed.
    const bool certify_coo = !use_prop_free_mode && !d_dominatee_mask && M == 3 &&
                             n_iter > 0 && iter_count_window[0] == 0;
    const bool query_front_zero = use_prop_free_mode || certify_coo;
    ll  h_dom_count = 0;
    ll  dom_count_used = 0;
    const bool own_pairs = !d_dompairs && (M == 2 || M == 3);
    auto ensure_coo = [&]() {
        if (own_pairs && !d_dompairs)
            d_dompairs = allocate_coo(d_mixcv, d_mixfv, d_dom_cnt, N_mix, M, PAIRS_CAP, exec_pool, exec_stream);
    };
    int layered_cutoff = -1;
    if (!d_dompairs && M == 2 && N_mix >= 4096 && !ndsort_propagation_requested()) {
        // Zero capacity counts the graph without emitting edges. Preserve the
        // original fallback for overflowing COO inputs and non-feasible rows.
        layered_cutoff = fronts_2d::compute(d_mixcv, d_mixfv, d_mixfronts, d_asgn_cnt, d_dominatee,
                                            d_dom_cnt, PAIRS_CAP, N_mix, N, exec_pool, exec_stream, query_front_zero);
        CUDA_CHECK(cudaMemsetAsync(d_dominatee, 0, size_t(N_mix) * sizeof(int), exec_stream));
        if (layered_cutoff < 0) CUDA_CHECK(cudaMemsetAsync(d_mixfronts, -1, size_t(N_mix) * sizeof(int), exec_stream));
    }
    if (!query_front_zero && M == 3 && !d_dominatee_mask &&
        (n_iter == 0 || iter_count_window[0] <= 16) &&
        !ndsort_propagation_requested()) {
        layered_cutoff = front_zero_3d::compute(d_mixcv, d_mixfv, d_dominatee, N_mix, exec_pool, exec_stream,
            reinterpret_cast<ull*>(d_dom_cnt), d_mixfronts, d_asgn_cnt, PAIRS_CAP, 16);
        if (layered_cutoff < 0) {
            CUDA_CHECK(cudaMemsetAsync(d_asgn_cnt, 0, sizeof(int), exec_stream));
            CUDA_CHECK(cudaMemsetAsync(d_mixfronts, -1, size_t(N_mix) * sizeof(int), exec_stream));
            CUDA_CHECK(cudaMemsetAsync(d_dominatee, 0, size_t(N_mix) * sizeof(int), exec_stream));
        }
    }
    if (layered_cutoff < 0) {
        if (!query_front_zero) {
            ensure_coo();
            h_dom_count = build_counted_dompairs(d_mixcv, d_mixfv, d_dompairs, d_dom_cnt,
                                                 d_dominatee, N_mix, M, PAIRS_CAP, exec_stream);

            if (h_dom_count > PAIRS_CAP) {
                std::cout << "[WARNING] Dominance pairs overflow: " << h_dom_count
                          << " > " << PAIRS_CAP << ". Results may be approximate." << std::endl;
            }
            dom_count_used = min(h_dom_count, PAIRS_CAP);
        } else if (M == 3 && !d_dominatee_mask) {
            front_zero_3d::compute(d_mixcv, d_mixfv, d_dominatee, N_mix, exec_pool, exec_stream,
                                   certify_coo ? reinterpret_cast<ull*>(d_dom_cnt) : nullptr);
        } else {
            // Only the prop-free query may need a bit matrix on the 2D path.
            uint32_t* mask = d_dominatee_mask;
            if (!mask) {
                const size_t words = size_t(N_mix) * ((N_mix + WS - 1) / WS);
                CUDA_CHECK(cudaMallocFromPoolAsync(&mask, words * sizeof(uint32_t), exec_pool, exec_stream));
            }
            compute_dominatee_bitmask(d_mixcv, d_mixfv, mask, N_mix, M, exec_stream);
            count_dominatee_from_bitmask(mask, d_dominatee, N_mix, exec_stream);
            if (!d_dominatee_mask) CUDA_CHECK(cudaFreeAsync(mask, exec_stream));
        }
    }

    // ===== Step 4+5+6: Front assignment + propagation =====
    int max_front = 0;
    int iter_count = 0;
    bool ran_front_propagation = false;
    const bool prefer_csr_queue = g_use_csr_queue_front_prop;
    const bool timing_enabled = front_prop_timing_enabled();

    if (timing_enabled) {
        const char* reason = "hold";
        if (g_prev_front_prop_iter_count >= FRONT_PROP_CSR_QUEUE_ACTIVATE_ITER) {
            reason = "iter_count>=30 -> CSR_QUEUE";
        } else if (g_prev_front_prop_iter_count >= 0 &&
                   g_prev_front_prop_iter_count <= FRONT_PROP_COO_QUEUE_ACTIVATE_ITER) {
            reason = "iter_count<=25 -> COO_QUEUE";
        } else if (g_prev_front_prop_iter_count < 0) {
            reason = "init default -> CSR_QUEUE";
        }
        std::cout << "[TIMING][ndsort][front_prop] heuristic prev_iter_count="
                  << g_prev_front_prop_iter_count
                  << " choose=" << (prefer_csr_queue ? "csr_queue" : "coo_queue")
                  << " (" << reason << ")" << std::endl;
    }

    if (layered_cutoff >= 0) {
        max_front = iter_count = layered_cutoff;
        ran_front_propagation = true;
    } else if (!query_front_zero) {
        // COO pair path: choose CSR_QUEUE or COO_QUEUE propagation.
        ran_front_propagation = true;
        time_function("propagate_fronts", [&]() {
            auto res = propagate_fronts_csr(
                d_dompairs, d_dominatee, d_mixfronts, d_new_front, d_asgn_cnt,
                dom_count_used, N_mix, N, prefer_csr_queue, exec_pool, exec_stream);
            max_front  = res.first;
            iter_count = res.second;
        }, false);

    } else {
        // Bitmask path: check if front-0 covers N
        int h_asgn_count = 0;
        initialize_front(d_dominatee, d_mixfronts, d_asgn_cnt, N_mix, exec_stream);
        CUDA_CHECK(cudaMemcpyAsync(&h_asgn_count, d_asgn_cnt, INT_SIZE, cudaMemcpyDeviceToHost, exec_stream));
        ll edge_upper_bound = 0;
        if (certify_coo) {
            CUDA_CHECK(cudaMemcpyAsync(&edge_upper_bound, d_dom_cnt, LL_SIZE, cudaMemcpyDeviceToHost, exec_stream));
        }
        CUDA_CHECK(cudaStreamSynchronize(exec_stream));

        if (h_asgn_count >= N && (!certify_coo || edge_upper_bound <= PAIRS_CAP)) {
            // Prop-free fast path: front-0 covers the target population.
            max_front = 0;
            iter_count = 0;
            ran_front_propagation = certify_coo;
        } else {
            // Prop-free fallback: recompute COO pairs and run front propagation.
            if (use_prop_free_mode) {
                std::cout << "prop-free mode fallback is triggered "
                          << "(iteration round = " << n_iter << ")" << std::endl;
            }
            CUDA_CHECK(cudaMemsetAsync(d_mixfronts, -1, N_mix * INT_SIZE, exec_stream));
            CUDA_CHECK(cudaMemsetAsync(d_dominatee,  0, N_mix * INT_SIZE, exec_stream));
            CUDA_CHECK(cudaMemsetAsync(d_asgn_cnt,   0,       INT_SIZE, exec_stream));

            ensure_coo();
            h_dom_count = build_counted_dompairs(d_mixcv, d_mixfv, d_dompairs, d_dom_cnt,
                                                 d_dominatee, N_mix, M, PAIRS_CAP, exec_stream);
            if (certify_coo && h_dom_count > PAIRS_CAP) {
                std::cout << "[WARNING] Dominance pairs overflow: " << h_dom_count
                          << " > " << PAIRS_CAP << ". Results may be approximate." << std::endl;
            }
            dom_count_used = min(h_dom_count, PAIRS_CAP);

            ran_front_propagation = true;
            time_function("propagate_fronts", [&]() {
                auto res = propagate_fronts_csr(
                    d_dompairs, d_dominatee, d_mixfronts, d_new_front, d_asgn_cnt,
                    dom_count_used, N_mix, N, prefer_csr_queue, exec_pool, exec_stream);
                max_front  = res.first;
                iter_count = res.second;
            }, false);

            use_prop_free_mode = false;
        }
    }

    // ===== Step 7: Update iteration history and check for switching =====
    memmove(&iter_count_window[1], &iter_count_window[0], (HISTORY_WINDOW - 1) * INT_SIZE);
    iter_count_window[0] = iter_count;

    if (!use_prop_free_mode) {
        if (n_iter >= threshold_iter) {
            if (iter_count_window[0] == 0) {
                if (iter_count_window[HISTORY_WINDOW - 1] > 0) {
                    bool all_zeros = true;
                    #pragma unroll
                    for (int i = 1; i < HISTORY_WINDOW - 1; i++) {
                        if (iter_count_window[i] != 0) {
                            all_zeros = false;
                            break;
                        }
                    }
                    if (all_zeros) {
                        use_prop_free_mode = true;
                    }
                }
            }
        }
    }

    if (ran_front_propagation) {
        update_front_prop_path_heuristic_from_iter_count(iter_count);
    }

    if (own_pairs && d_dompairs) CUDA_CHECK(cudaFreeAsync(d_dompairs, exec_stream));
    return max_front;
}

namespace {

// Each input contributes at most one count. N_mix fits in int, so the low half cannot carry.
struct CountFrontMasks {
    const int* fronts;
    int* prior_mask;
    int* last_mask;
    int cutoff;

    __device__ ull operator()(int i) const {
        const int front = fronts[i];
        const unsigned prior = front >= 0 && front < cutoff;
        const unsigned last = front == cutoff;
        prior_mask[i] = prior;
        last_mask[i] = last;
        return (static_cast<ull>(prior) << 32) | last;
    }
};

}  // namespace

// Compacts nonzero mask positions into device population indices.
void extract_mask_idx_thrust(
    const int* d_mask,        // input: (N_mix,) - binary selection mask
    int* d_mask_idx,          // output: (N_count,) - indices with non-zero mask
    int N_mix,                // input: scalar - mask length
    int N_count,              // input: scalar - expected selected count; not read or checked by this implementation
    cudaStream_t exec_stream  // input: scalar - CUDA stream ordering all queued work
)
{
    // ===== Step 1: Wrap device pointers with Thrust iterators =====
    thrust::device_ptr<const int> bitmask_ptr(d_mask);
    thrust::device_ptr<int> out_ptr(d_mask_idx);

    // ===== Step 2: Generate sequence and copy selected indices =====
    thrust::counting_iterator<int> idx_first(0);
    thrust::counting_iterator<int> idx_last = idx_first + N_mix;

    // Execute on specified stream instead of default stream
    thrust::copy_if(
        thrust::cuda::par.on(exec_stream),  // execution policy with stream
        idx_first,
        idx_last,
        bitmask_ptr,
        out_ptr,
        cuda::std::identity{}
    );
    CUDA_CHECK(cudaGetLastError());
}

// ================================================================================== //
// Builds prior/cutoff-front masks and counts candidates and remaining selection slots.
// return: object - prior-front, cutoff-front, remaining-slot, and combined candidate counts
namespace {
constexpr int prefix_threads = packed_tile_words;

__global__ void front_words(const int* fronts, unsigned* prior, unsigned* last, int cutoff, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int f = i < n ? fronts[i] : -1;
    const unsigned p = __ballot_sync(0xffffffffu, f >= 0 && f < cutoff);
    const unsigned l = __ballot_sync(0xffffffffu, i < n && f == cutoff);
    if (i < n && threadIdx.x % WS == 0) { prior[i / WS] = p; last[i / WS] = l; }
}

// Reserve the first prefix slot in each tile for its subtotal and then
// its exclusive starting offset. No extra allocation or global atomics.
__global__ void count_word_tiles(unsigned* prior, unsigned* last, int words) {
    using Sum = cub::BlockReduce<ull, prefix_threads>;
    __shared__ typename Sum::TempStorage temp;
    const int first = blockIdx.x * prefix_threads, i = first + threadIdx.x;
    ull count = 0;
    if (i < words) {
        count = ull(__popc(prior[i])) << 32;
        if (last) count |= unsigned(__popc(last[i]));
    }
    const ull total = Sum(temp).Sum(count);
    if (!threadIdx.x) {
        prior[words + first] = total >> 32;
        if (last) last[words + first] = unsigned(total);
    }
}

__global__ void prefix_word_tiles(unsigned* prior, unsigned* last, int words) {
    using Scan = cub::BlockScan<ull, 256>;
    __shared__ typename Scan::TempStorage scan;
    const int tiles = (words + prefix_threads - 1) / prefix_threads;
    ull carry = 0;
    for (int start = 0; start < tiles; start += 256) {
        const int i = (start + threadIdx.x) * prefix_threads;
        ull total = 0, prefix, sum;
        if (i < words) {
            total = ull(prior[words + i]) << 32;
            if (last) total |= last[words + i];
        }
        Scan(scan).ExclusiveSum(total, prefix, sum);
        prefix += carry;
        carry += sum;
        if (i < words) {
            prior[words + i] = prefix >> 32;
            if (last) last[words + i] = unsigned(prefix);
        }
        __syncthreads();
    }
}

template<bool Tiled>
__global__ void scan_front_words(unsigned* prior, unsigned* last, int nwords) {
    using Sum = cub::BlockReduce<ull, prefix_threads>;
    using Scan = cub::BlockScan<ull, prefix_threads>;
    __shared__ typename Sum::TempStorage sum;
    __shared__ typename Scan::TempStorage scan;
    __shared__ ull begin;
    const int first = blockIdx.x * prefix_threads, tid = threadIdx.x;
    if constexpr (Tiled) {
        if (!tid) begin = (ull(prior[nwords + first]) << 32) | last[nwords + first];
    } else {
        ull local = 0;
        for (int j = tid; j < first; j += prefix_threads)
            local += (ull(__popc(prior[j])) << 32) | unsigned(__popc(last[j]));
        const ull total = Sum(sum).Sum(local);
        if (!tid) begin = total;
    }
    __syncthreads();
    const int word = first + tid;
    const ull count = word < nwords ? (ull(__popc(prior[word])) << 32) | unsigned(__popc(last[word])) : 0;
    ull pos;
    Scan(scan).ExclusiveSum(count, pos);
    pos += begin;
    if (word < nwords) {
        prior[nwords + word] = pos >> 32;
        last[nwords + word] = unsigned(pos);
        if (word == nwords - 1) {
            prior[2 * nwords] = (pos + count) >> 32;
            prior[2 * nwords + 1] = unsigned(pos + count);
        }
    }
}

__global__ void gather_front_words(const float* fv, const unsigned* prior, const unsigned* last,
                                   int* indices, float* selected, int n, int m, int nprior, int nselected) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int word = i / WS, nwords = (n + WS - 1) / WS;
    const unsigned bit = 1u << (i % WS);
    const unsigned p = prior[word], l = last[word];
    if (!((p | l) & bit)) return;
    const int pos = (p & bit) ? prior[nwords + word] + __popc(p & (bit - 1))
                              : nprior + last[nwords + word] + __popc(l & (bit - 1));
    indices[pos] = i;
    for (int k = 0; k < m; ++k) {
        selected[size_t(k) * nselected + pos] = fv[size_t(k) * n + i];
    }
}
}  // namespace

void prefix_packed_tiles(unsigned* prior, unsigned* last, int words, cudaStream_t stream) {
    count_word_tiles<<<(words + prefix_threads - 1) / prefix_threads, prefix_threads, 0, stream>>>(prior, last, words);
    prefix_word_tiles<<<1, 256, 0, stream>>>(prior, last, words);
    CUDA_CHECK(cudaGetLastError());
}

NumNDSData count_packed_fronts(const int* fronts, int* prior, int* last, int cutoff, int n, cudaStream_t stream) {
    const int mixed = 2 * n, words = (mixed + WS - 1) / WS;
    auto* p = reinterpret_cast<unsigned*>(prior);
    auto* l = reinterpret_cast<unsigned*>(last);
    front_words<<<(mixed + 255) / 256, 256, 0, stream>>>(fronts, p, l, cutoff, mixed);
    const int tiles = (words + prefix_threads - 1) / prefix_threads;
    if (use_large_fronts(n)) {
        prefix_packed_tiles(p, l, words, stream);
        scan_front_words<true><<<tiles, prefix_threads, 0, stream>>>(p, l, words);
    } else {
        scan_front_words<false><<<tiles, prefix_threads, 0, stream>>>(p, l, words);
    }
    CUDA_CHECK(cudaGetLastError());
    int counts[2];
    CUDA_CHECK(cudaMemcpyAsync(counts, p + 2 * words, sizeof(counts), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    return {counts[0], counts[1], n - counts[0], counts[0] + counts[1]};
}

void gather_packed_fronts(const float* fv, const int* prior, const int* last, int* indices, float* selected,
                          int n, int m, const NumNDSData& counts, cudaStream_t stream) {
    const int mixed = 2 * n;
    gather_front_words<<<(mixed + 255) / 256, 256, 0, stream>>>(fv, reinterpret_cast<const unsigned*>(prior),
        reinterpret_cast<const unsigned*>(last), indices, selected, mixed, m, counts.N_prior, counts.N_nds);
    CUDA_CHECK(cudaGetLastError());
}

NumNDSData get_nds_mask_size(
    int* d_mixfronts,         // input: (N_mix,) - front index per individual
    int* d_prior_mask,        // output: (N_mix,) - mask for fronts < max_front
    int* d_last_mask,         // output: (N_mix,) - mask for front == max_front
    int max_front,            // input: scalar - last selected front index
    int N,                    // input: scalar - target selection count; merged arrays have N_mix = 2 * N columns
    cudaStream_t exec_stream  // input: scalar - CUDA stream ordering all queued work
)
{
    const int N_mix = 2 * N;
    const thrust::counting_iterator<int> first(0);
    const ull counts = thrust::transform_reduce(
        thrust::cuda::par.on(exec_stream), first, first + N_mix,
        CountFrontMasks{d_mixfronts, d_prior_mask, d_last_mask, max_front}, 0ULL, thrust::plus<ull>());
    CUDA_CHECK(cudaGetLastError());

    NumNDSData num_ndsdata;
    num_ndsdata.N_prior = static_cast<int>(counts >> 32);
    num_ndsdata.N_last = static_cast<int>(counts & 0xffffffffu);
    num_ndsdata.N_rem = N - num_ndsdata.N_prior;
    num_ndsdata.N_nds = num_ndsdata.N_prior + num_ndsdata.N_last;

    return num_ndsdata;
}
// ========================================================================================= //
// Gathers objective columns using selected indices in merged-population space.
template<
    int M // input: scalar - compile-time objective count
>
__global__ void ndsfit_extraction_kernel(
    const float* __restrict__ d_mixfv,   // input: (M, N_mix) - source objective values
    const int* __restrict__ d_nds_gidx,  // input: (N_nds,) - selected global indices
    float* __restrict__ d_ndsfv,         // output: (M, N_nds) - gathered objective values
    int N_nds,                           // input: scalar - selected count
    int N_mix,                           // input: scalar - source population size
    int objectives = M
)
{
    const int glb_idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride  = blockDim.x * gridDim.x;

    for (int idx = glb_idx; idx < N_nds; idx += stride)
    {
        const int src_idx = d_nds_gidx[idx];

        if (src_idx >= 0 && src_idx < N_mix) {
            // Copy M objectives with loop unrolling for coalesced writes
            #pragma unroll
            for (int m = 0; m < (M ? M : objectives); ++m) {
                // Gather read (non-coalesced due to indirect indexing, this cannot be avoided)
                const float value = d_mixfv[static_cast<size_t>(m) * N_mix + src_idx];
                // Coalesced write (consecutive indices within warp)
                d_ndsfv[static_cast<size_t>(m) * N_nds + idx] = value;
            }
        }
    }
}
// ========================================================================================= //
// Compacts prior/cutoff-front indices and gathers their objective columns in that order.
void extract_ndsfit_mskidx(
    float* d_mixfv,                 // input: (M, N_mix) - mixed-population objective values
    int* d_prior_mask,              // input: (N_mix,) - mask for prior fronts
    int* d_last_mask,               // input: (N_mix,) - mask for last front
    int* d_prior_gidx,              // output: (N_prior,) - prior-front global indices
    int* d_last_gidx,               // output: (N_last,) - last-front global indices
    int* d_nds_gidx,                // output: (N_nds,) - concatenated global indices
    float* d_ndsfv,                 // output: (M, N_nds) - gathered objective values
    const NumNDSData& num_ndsdata,  // input: object - prior-front, cutoff-front, remaining-slot, and combined candidate counts
    int M,                          // input: scalar - objective count
    int N,                          // input: scalar - target selection count; merged arrays have N_mix = 2 * N columns
    cudaStream_t exec_stream        // input: scalar - CUDA stream ordering all queued work
)
{
    const int N_mix = 2 * N;
    // ===== Step 1: Extract indices for prior and last fronts =====
    extract_mask_idx_thrust(d_prior_mask, d_prior_gidx, N_mix, num_ndsdata.N_prior, exec_stream);
    extract_mask_idx_thrust(d_last_mask,  d_last_gidx,  N_mix, num_ndsdata.N_last,  exec_stream);

    // ===== Step 2: Combine indices into single array (async on exec_stream) =====
    CUDA_CHECK(cudaMemcpyAsync(
        d_nds_gidx,
        d_prior_gidx,
        num_ndsdata.N_prior * INT_SIZE,
        cudaMemcpyDeviceToDevice,
        exec_stream
    ));
    CUDA_CHECK(cudaMemcpyAsync(
        d_nds_gidx + num_ndsdata.N_prior,
        d_last_gidx,
        num_ndsdata.N_last * INT_SIZE,
        cudaMemcpyDeviceToDevice,
        exec_stream
    ));

    // ===== Step 3: Configure and launch fitness extraction kernel =====
    constexpr int BLK_SIZE = 256;
    const int GRID_SIZE = (num_ndsdata.N_nds + BLK_SIZE - 1) / BLK_SIZE;

    // Specialize the common objective counts and use a runtime loop otherwise.
    // Launches gathering of selected fitness columns for one objective-count specialization.
    // M_VAL: input: scalar - compile-time objective count passed to the kernel template
    #define LAUNCH_NDSFIT_EXTRACTION_KERNEL(M_VAL) \
        ndsfit_extraction_kernel<M_VAL><<<GRID_SIZE, BLK_SIZE, 0, exec_stream>>>( \
            d_mixfv, d_nds_gidx, d_ndsfv, num_ndsdata.N_nds, N_mix)

    switch (M) {
        case 1: LAUNCH_NDSFIT_EXTRACTION_KERNEL(1); break;
        case 2: LAUNCH_NDSFIT_EXTRACTION_KERNEL(2); break;
        case 3: LAUNCH_NDSFIT_EXTRACTION_KERNEL(3); break;
        case 4: LAUNCH_NDSFIT_EXTRACTION_KERNEL(4); break;
        case 5: LAUNCH_NDSFIT_EXTRACTION_KERNEL(5); break;
        case 6: LAUNCH_NDSFIT_EXTRACTION_KERNEL(6); break;
        case 7: LAUNCH_NDSFIT_EXTRACTION_KERNEL(7); break;
        case 8: LAUNCH_NDSFIT_EXTRACTION_KERNEL(8); break;
        default:
            if (M < 1) throw std::invalid_argument("objective count must be positive");
            ndsfit_extraction_kernel<0><<<GRID_SIZE, BLK_SIZE, 0, exec_stream>>>(
                d_mixfv, d_nds_gidx, d_ndsfv, num_ndsdata.N_nds, N_mix, M);
            break;
    }
    #undef LAUNCH_NDSFIT_EXTRACTION_KERNEL

    CUDA_CHECK(cudaGetLastError());
}
