#include "../cuda_packed_crossover.cuh"
#include "../cuda_packed_mutation.cuh"
#include "cuda_xover_mut.cuh"
#include "cuda_offspring_replay.cuh"
#include "cuda_fast_replay.cuh"

#include "cuda_moea/core/cuda/cuda_random.cuh"
#include "cuda_population_shape.cuh"

namespace nsga3 {
// ============================================================================================================== //
// ETA ANNEALING SCHEDULE COMPUTATION (HOST-SIDE INLINE FUNCTION)
// ============================================================================================================== //
// Linearly interpolates eta using progress clamped to [0, 1]; requires a positive iteration budget.
// return: scalar - interpolated distribution index
__host__ __forceinline__ float compute_annealed_eta(
    float eta_init,  // input: scalar - initial distribution index; finite and greater than -1
    float eta_end,   // input: scalar - terminal distribution index; finite and greater than -1
    int   n_iter,    // input: scalar - zero-based generation index; annealing clamps n_iter / N_iter to [0, 1]
    int   N_iter     // input: scalar - positive total generation budget used as the annealing denominator
)
{
    float progress = fminf(fmaxf(static_cast<float>(n_iter) / static_cast<float>(N_iter), 0.0f), 1.0f);
    return eta_init + (eta_end - eta_init) * progress;
}
// ============================================================================================================== //
// SIMULATED BINARY CROSSOVER WITH VECTORIZED BOUNDS
// ============================================================================================================== //
// Crosses adjacent parent pairs with signed SBX; each gene crosses when the second random component is at least 0.5.
__global__ void simulated_binary_xover_kernel(
    const float* __restrict__  d_pop,           // input: (2 * N_half, D) - device adjacent parent rows
    const float* __restrict__  d_bound,         // input: (2 * D,) - float2-aligned device lower/upper bound pairs; finite strict lower < upper for mutation
    const float2* __restrict__ rnd_uniform,     // input: (N_half, D) - device float2 values in [0, 1); x sets SBX magnitude, y gates crossover
    const int*   __restrict__  random_boolean,  // input: (N_half, D) - device integer zero/one bits controlling the SBX sign
    float* d_off,                               // output: (2 * N_half, D) - device offspring rows; copied genes may remain outside bounds
    float  xover_eta_cco,                       // input: scalar - SBX distribution index; finite and greater than -1
    int    N_half,                              // input: scalar - number of adjacent parent pairs; input and output contain 2 * N_half rows
    int D,                                      // decision-row stride
    const int* parent_rows                      // optional mating-slot-to-parent-row mapping
)
{
    int glb_idx = blockIdx.x * blockDim.x + threadIdx.x;
    int tot_genes = N_half * D;
    if (glb_idx >= tot_genes) return;

    int pair_idx = glb_idx / D;
    int dim_idx  = glb_idx % D;

    // Vectorized bounds loading
    const float2* bounds_f2 = reinterpret_cast<const float2*>(d_bound);
    const float2  bound_pair = bounds_f2[dim_idx];

    const float lb = bound_pair.x;
    const float ub = bound_pair.y;

    int parent1_idx = pair_idx * 2;
    int parent2_idx = pair_idx * 2 + 1;

    int idx1 = parent1_idx * D + dim_idx;
    int idx2 = parent2_idx * D + dim_idx;

    const int row1 = parent_rows ? parent_rows[parent1_idx] : parent1_idx;
    const int row2 = parent_rows ? parent_rows[parent2_idx] : parent2_idx;
    float gene1 = d_pop[row1 * D + dim_idx];
    float gene2 = d_pop[row2 * D + dim_idx];

    float2 rand_vals = rnd_uniform[glb_idx];
    float mu = rand_vals.x;
    float u2 = rand_vals.y;

    int signbit = random_boolean[glb_idx];

    // SBX crossover computation
    float power = __fdividef(1.0f, 1.0f + xover_eta_cco);
    float beta  = (mu < 0.5f) ? __powf(2.0f * mu, power) : __powf(__fdividef(1.0f, 2.0f - 2.0f * mu), power);
    beta *= (2 * signbit - 1);

    // Offspring generation with bounds clamping
    if (u2 >= 0.5f) {
        float midpt = 0.5f * (gene1 + gene2);
        float diff  = 0.5f * beta * (gene1 - gene2);
        d_off[idx1] = fminf(fmaxf(midpt + diff, lb), ub);
        d_off[idx2] = fminf(fmaxf(midpt - diff, lb), ub);
    } else {
        d_off[idx1] = gene1;
        d_off[idx2] = gene2;
    }
}
// ============================================================================================================== //
// POLYNOMIAL MUTATION WITH VECTORIZED BOUNDS
// ============================================================================================================== //
// Applies bounded polynomial mutation per gene with threshold mut_prob / D and warp-wide skip/write paths.
__global__ void polynomial_mutation_kernel(
    const float2* __restrict__ rnd_uniform,  // input: (N, D) - device float2 values in [0, 1); x selects mutation, y sets displacement
    float*       __restrict__  d_off,        // update: (N, D) - device offspring genes mutated in place
    const float* __restrict__  d_bound,      // input: (2 * D,) - float2-aligned device lower/upper bound pairs; finite strict lower < upper for mutation
    float                      mut_eta_cco,  // input: scalar - mutation distribution index; finite and greater than -1
    float                      mut_prob,     // input: scalar - mutation intensity; per-gene probability is mut_prob / D, expected in [0, 1]
    int                        N,            // input: scalar - positive row count; merge operations allocate space for twice this count
    int                        D             // input: scalar - positive scalar decision-variable count and physical decision-row stride
)
{
    const int glb_idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int tot_genes = N * D;
    if (glb_idx >= tot_genes) return;

    const int dim_idx = glb_idx % D;

    // Vectorized bounds loading
    const float2* bounds_f2 = reinterpret_cast<const float2*>(d_bound);
    const float2  bound_pair = bounds_f2[dim_idx];

    const float lb = bound_pair.x;
    const float ub = bound_pair.y;
    const float range = ub - lb;
    const float inv_range = __fdividef(1.0f, range);

    const float2 r             = rnd_uniform[glb_idx];
    const float  rand_decision = r.x;
    const float  mu            = r.y;
    const float  value         = d_off[glb_idx];

    // Normalize to [0, 1]
    const float norm_value = (value - lb) * inv_range;

    // Warp-level divergence optimization
    const float   threshold = mut_prob / static_cast<float>(D);
    const bool    do_mut    = (rand_decision < threshold);

    const unsigned active = __activemask();
    const unsigned vote   = __ballot_sync(active, do_mut);

    if (vote == 0u) return;  // Fast path: no lane mutates

    // Polynomial mutation delta computation
    const float mu_flag  = __int2float_rn(mu <= 0.5f);
    const float inv_mask = 1.0f - mu_flag;

    const float xy    = mu_flag * (1.0f - norm_value) + inv_mask * norm_value;
    const float coeff = mu_flag * (1.0f - 2.0f * mu) + inv_mask * (2.0f * (mu - 0.5f));
    const float base  = 2.0f * (mu_flag * mu + inv_mask * (1.0f - mu));

    const float exponent  = mut_eta_cco + 1.0f;
    const float mut_value = base + coeff * __powf(xy, exponent);
    const float power     = __fdividef(1.0f, exponent);

    const float norm_delta = mu_flag * (__powf(mut_value, power) - 1.0f)
                           + inv_mask * (1.0f - __powf(mut_value, power));

    // Scale delta and apply
    const float actual_delta = norm_delta * range;
    const float mutated_value = fminf(fmaxf(value + actual_delta, lb), ub);

    // Conditional write with warp optimization
    if (vote == active) {
        d_off[glb_idx] = mutated_value;
        return;
    }

    const float m = do_mut ? 1.0f : 0.0f;
    d_off[glb_idx] = fmaf(m, (mutated_value - value), value);
}
// ============================================================================================================== //
// HOST FUNCTION: CROSSOVER AND MUTATION WITH ETA ANNEALING
// ============================================================================================================== //
// Queues random generation, annealed SBX, and polynomial mutation; requires even positive N and positive D and N_iter.
void run_xover_and_mut(
    cudaStreamSync cuda_streams,         // input: object - borrowed stream/event bundle; variation uses exec_stream only
    ull            rnd_seed,             // input: scalar - random seed; reproducibility also depends on offset and launch policy
    ull&           glb_rnd_offset,       // update: scalar - host random offset advanced by each launcher under its documented policy
    PopData&       d_selpop,             // input: object - selected parent decisions (N, D); read without changing metadata
    const float*   d_bound,              // input: (2 * D,) - float2-aligned device lower/upper bound pairs; finite strict lower < upper for mutation
    float2*        d_xover_uniform_cco,  // buffer: (N / 2, D) - device float2 random pairs in [0, 1), one vector per crossed gene
    int*           d_xover_bool_cco,     // buffer: (N / 2, D) - device integer sign bits, each zero or one
    float2*        d_mut_uniform,        // buffer: (N, D) - device float2 pairs for mutation decision and polynomial displacement
    PopData&       d_off,                // output: object - allocated offspring decisions (N, D); metadata unchanged
    float          xover_eta_init,       // input: scalar - initial SBX distribution index; finite and greater than -1
    float          xover_eta_end,        // input: scalar - terminal SBX distribution index; finite and greater than -1
    float          mut_eta_init,         // input: scalar - initial mutation distribution index; finite and greater than -1
    float          mut_eta_end,          // input: scalar - terminal mutation distribution index; finite and greater than -1
    float          mut_prob,             // input: scalar - mutation intensity; per-gene probability is mut_prob / D, expected in [0, 1]
    int            n_iter,               // input: scalar - zero-based generation index; annealing clamps n_iter / N_iter to [0, 1]
    int            N_iter,               // input: scalar - positive total generation budget used as the annealing denominator
    int            D,                    // input: scalar - positive scalar decision-variable count and physical decision-row stride
    int            N,                    // input: scalar - positive row count; merge operations allocate space for twice this count
    bool           enable_h_save,
    const int*     parent_rows   // optional mapping from mating slots to rows in d_selpop
)
{
    cudaStream_t exec_stream = cuda_streams.exec_stream;

    const int N_half         = N / 2;
    const size_t tot_genes_half = size_t(N_half) * D;
    const size_t tot_genes      = size_t(N) * D;
    const bool wide = wide_genes(tot_genes);

    // Compute annealed eta values
    float xover_eta_cco = compute_annealed_eta(xover_eta_init, xover_eta_end, n_iter, N_iter);
    float mut_eta_cco   = compute_annealed_eta(mut_eta_init, mut_eta_end, n_iter, N_iter);

    // Generate random numbers on exec_stream
    constexpr int BLK_SIZE_RAND = 128;
    const int crossover_stride = parent_rows ? packed_float2_stride(tot_genes_half, 256) : 0;
    const int mutation_stride = parent_rows ? packed_float2_stride(tot_genes, BLK_SIZE_RAND) : 0;
    if (wide && (!crossover_stride || !mutation_stride))
        throw std::invalid_argument("wide variation needs the indexed Philox path");
    const ull crossover_offset = glb_rnd_offset;
    if (crossover_stride) glb_rnd_offset += 4ULL * ((tot_genes_half - 1) / (2 * crossover_stride) + 1);
    else launch_random_float2_kernel(d_xover_uniform_cco, int(tot_genes_half), rnd_seed, glb_rnd_offset, BLK_SIZE_RAND, exec_stream);
    const ull mutation_offset = glb_rnd_offset;
    if (mutation_stride) {
        glb_rnd_offset += 4ULL * ((tot_genes - 1) / (2 * mutation_stride) + 1);
    } else {
        launch_random_float2_kernel(d_mut_uniform, int(tot_genes), rnd_seed, glb_rnd_offset, BLK_SIZE_RAND, exec_stream);
    }
    const ull sign_offset = glb_rnd_offset;
    if (crossover_stride) glb_rnd_offset += 4ULL * ((tot_genes_half - 1) / (4 * crossover_stride) + 1);
    else launch_random_boolean_kernel(d_xover_bool_cco, int(tot_genes_half), rnd_seed, glb_rnd_offset, 256, exec_stream);

    // Simulated binary crossover
    constexpr int BLK_SIZE = 256;
    if (crossover_stride) {
        auto launch = [&](auto count) {
            const auto* parents = reinterpret_cast<const float2*>(d_selpop.d_pop);
            const auto* bounds = reinterpret_cast<const float2*>(d_bound);
            auto* children = reinterpret_cast<float2*>(d_off.d_pop);
            const int blocks = crossover_stride / BLK_SIZE_RAND;
            if (D % 2)
                packed_crossover::generate<true><<<blocks, BLK_SIZE_RAND, 0, exec_stream>>>(
                    parents, parent_rows, bounds, children, count, D, xover_eta_cco, rnd_seed, crossover_offset, sign_offset);
            else
                packed_crossover::generate<<<blocks, BLK_SIZE_RAND, 0, exec_stream>>>(
                    parents, parent_rows, bounds, children, count, D / 2, xover_eta_cco, rnd_seed, crossover_offset, sign_offset);
        };
        if (wide) launch(tot_genes_half);
        else launch(int(tot_genes_half));
    } else {
        const int GRID_SIZE_SBX = (int(tot_genes_half) + BLK_SIZE - 1) / BLK_SIZE;
        simulated_binary_xover_kernel<<<GRID_SIZE_SBX, BLK_SIZE, 0, exec_stream>>>(
            d_selpop.d_pop, d_bound, d_xover_uniform_cco, d_xover_bool_cco,
            d_off.d_pop, xover_eta_cco, N_half, D, parent_rows);
    }
    CUDA_CHECK(cudaGetLastError());

    saveDeviceArrayToBin<float>("h_off_sbx", d_off.d_pop, tot_genes, enable_h_save);

    // Polynomial mutation
    if (mutation_stride) {
        auto launch = [&](auto count) {
            packed_mutation::mutate<<<mutation_stride / BLK_SIZE_RAND, BLK_SIZE_RAND, 0, exec_stream>>>(
                d_off.d_pop, reinterpret_cast<const float2*>(d_bound), count, D, mut_eta_cco,
                mut_prob, rnd_seed, mutation_offset);
        };
        if (wide) launch(tot_genes);
        else launch(int(tot_genes));
    } else {
        const int GRID_SIZE_MUT = (int(tot_genes) + BLK_SIZE - 1) / BLK_SIZE;
        polynomial_mutation_kernel<<<GRID_SIZE_MUT, BLK_SIZE, 0, exec_stream>>>(
            d_mut_uniform, d_off.d_pop, d_bound, mut_eta_cco, mut_prob, N, D);
    }
    CUDA_CHECK(cudaGetLastError());

    saveDeviceArrayToBin<float>("h_off_mut", d_off.d_pop, tot_genes, enable_h_save);
}


namespace {
// Packed float2 streams use successive pairs within one Philox draw.
// The sign stream stores one scalar per thread in each strided plane.
__device__ float2 replay_uniform(ull seed, ull offset, int stride, size_t gene) {
    const size_t pair = gene / 2;
    curandStatePhilox4_32_10_t state;
    curand_init(seed, pair % stride, offset + 4 * (pair / stride), &state);
    const float4 v = curand_uniform4(&state);
    return gene & 1 ? make_float2(v.z, v.w) : make_float2(v.x, v.y);
}

__device__ unsigned replay_sign(const OffspringReplay& plan, size_t gene) {
    curandStatePhilox4_32_10_t state;
    curand_init(plan.seed, gene % plan.cross_stride, plan.sign_offset + gene / plan.cross_stride, &state);
    return curand(&state);
}

// Warp boundaries are the original flattened mutation groups, even for
// odd D and for strips beginning partway through a row. Only the random
// gates in adjacent columns are needed to reproduce the whole-warp branch.
__global__ void replay_rows(OffspringReplay plan, const float* parents, const float2* bounds,
                            const int* selected, int start, int width) {
    const int row = blockIdx.x * (blockDim.x / WS) + threadIdx.x / WS;
    const int lane = threadIdx.x % WS;
    if (row >= plan.n || (plan.active && row >= *plan.active)) return;
    const int source = selected[row] - plan.n;
    float* dst = plan.slab + size_t(row) * width;
    if (source < 0) {
        const float* old = parents + size_t(source + plan.n) * plan.d + start;
        for (int j = lane; j < width; j += WS) dst[j] = old[j];
        return;
    }
    const int a = plan.winners[source & ~1], b = plan.winners[source | 1];
    const float power = __fdividef(1.f, 1.f + plan.cross_eta);
    const size_t origin = size_t(source) * plan.d;
    const size_t begin = origin + start, end = begin + width;
    for (size_t base = begin & ~size_t(WS - 1); base < end; base += WS) {
        const size_t i = base + lane;
        const float2 mut = replay_uniform(plan.seed, plan.mutation_offset, plan.mutation_stride, i);
        const bool valid = i < size_t(plan.n) * plan.d;
        const bool active = valid && (mut.x == 1.f ? 0.f : mut.x) < plan.probability / float(plan.d);
        const bool any = __any_sync(0xffffffffu, active);
        const bool all = __all_sync(0xffffffffu, !valid || active);
        if (i >= begin && i < end) {
            const int col = int(i - origin);
            const size_t j = size_t(source / 2) * plan.d + col;
            const float2 r = replay_uniform(plan.seed, plan.cross_offset, plan.cross_stride, j);
            const float2 pair = packed_crossover::cross(parents[size_t(a) * plan.d + col],
                parents[size_t(b) * plan.d + col], bounds[col], r.x, r.y, replay_sign(plan, j), power);
            float value = source & 1 ? pair.y : pair.x;
            if (any) value = packed_mutation::mutate_value(value, bounds[col], mut.y == 1.f ? 0.f : mut.y,
                                                           active, all, plan.mutation_eta);
            dst[i - begin] = value;
        }
    }
}

__global__ void commit_strip(float* parents, const float* src, int n, int d, int first, int width, const int* active) {
    const int row = blockIdx.x * (blockDim.x / WS) + threadIdx.x / WS;
    const int col = threadIdx.x % WS;
    if (row < n && col < width && (!active || row < *active))
        parents[size_t(row) * d + first + col] = src[size_t(row) * width + col];
}
} // namespace

void OffspringReplay::reserve(const VariationSchedule& hp, int iteration, int iterations,
                              ull rnd_seed, ull& offset) {
    const size_t genes = size_t(n) * d;
    seed = rnd_seed;
    cross_stride = packed_float2_stride(genes / 2, 256);
    mutation_stride = packed_float2_stride(genes, 128);
    if (!cross_stride || !mutation_stride)
        throw std::invalid_argument("offspring replay requires packed Philox generation");
    cross_eta = compute_annealed_eta(hp.xover_eta_init, hp.xover_eta_end, iteration, iterations);
    mutation_eta = compute_annealed_eta(hp.mut_eta_init, hp.mut_eta_end, iteration, iterations);
    probability = hp.mut_prob;
    cross_offset = offset;
    offset += 4ULL * ((genes / 2 - 1) / (2 * cross_stride) + 1);
    mutation_offset = offset;
    offset += 4ULL * ((genes - 1) / (2 * mutation_stride) + 1);
    sign_offset = offset;
    offset += 4ULL * ((genes / 2 - 1) / (4 * cross_stride) + 1);
}

void OffspringReplay::evaluate(cudaStreamSync streams, MOEAStdTestEvaluator& evaluator,
                               const VariationSchedule& hp, const PopData& parents, float* cv, float* fv,
                               int iteration, int iterations, ull rnd_seed, ull& offset) {
    reserve(hp, iteration, iterations, rnd_seed, offset);
    const int m = evaluator.M;
    // Bound the evaluation batch separately from the gather strip. A
    // multiple of 32 rows preserves both the pairing and mutation ballots.
    const size_t target = std::min(size_t(n) * strip, size_t{1} << 27);
    const int capacity = std::max(32, int(std::min(size_t(n), target / (size_t(d) + m))) / 32 * 32);
    CUDA_CHECK(cudaMallocFromPoolAsync(&slab, size_t(capacity) * (size_t(d) + m) * sizeof(float),
                                       pool, streams.exec_stream));
    float* local_fv = slab + size_t(capacity) * d;
    const auto* parent_pairs = reinterpret_cast<const float2*>(parents.d_pop);
    const auto* bounds = reinterpret_cast<const float2*>(parents.d_bound);
    for (int first = 0; first < n; first += capacity) {
        const int rows = std::min(capacity, n - first);
        const size_t first_gene = size_t(first) * d;
        const size_t count = size_t(rows) * d;
        auto* out = reinterpret_cast<float2*>(slab);
        if (d % 2)
            packed_crossover::generate<true, true><<<cross_stride / 128, 128, 0, streams.exec_stream>>>(
                parent_pairs, winners + first, bounds, out, count / 2, d, cross_eta, seed,
                cross_offset, sign_offset, first_gene / 2);
        else
            packed_crossover::generate<false, true><<<cross_stride / 128, 128, 0, streams.exec_stream>>>(
                parent_pairs, winners + first, bounds, out, count / 2, d / 2, cross_eta, seed,
                cross_offset, sign_offset, first_gene / 2);
        packed_mutation::mutate<true><<<mutation_stride / 128, 128, 0, streams.exec_stream>>>(
            slab, bounds, count, d, mutation_eta, probability, seed, mutation_offset, first_gene);
        CUDA_CHECK(cudaGetLastError());
        PopData chunk(rows, d);
        chunk.d_pop = slab;
        MOEAStdTestEvaluator partial(evaluator.d_auxdata, m, rows, false, {evaluator.cv_activation_ratio});
        partial.set_iteration_context(iteration, iterations);
        partial.evaluate(streams, chunk, cv + first, local_fv);
        CUDA_CHECK(cudaMemcpy2DAsync(fv + first, size_t(n) * sizeof(float), local_fv, rows * sizeof(float),
                                    rows * sizeof(float), m, cudaMemcpyDeviceToDevice, streams.exec_stream));
    }
    CUDA_CHECK(cudaFreeAsync(slab, streams.exec_stream));
    slab = nullptr;
}

void OffspringReplay::gather(float* parents, const float* bounds, const int* selected, cudaStream_t stream) const {
    if (try_fast_replay(*this, parents, bounds, selected, stream)) return;
    OffspringReplay pass = *this;
    CUDA_CHECK(cudaMallocFromPoolAsync(&pass.slab, size_t(n) * strip * sizeof(float), pool, stream));
    for (int start = 0; start < d; start += strip) {
        const int width = std::min(strip, d - start);
        replay_rows<<<(n + 7) / 8, 256, 0, stream>>>(pass, parents,
            reinterpret_cast<const float2*>(bounds), selected, start, width);
        commit_strip<<<(n + 7) / 8, 256, 0, stream>>>(parents, pass.slab, n, d, start, width, pass.active);
        CUDA_CHECK(cudaGetLastError());
    }
    CUDA_CHECK(cudaFreeAsync(pass.slab, stream));
}

} // namespace nsga3
