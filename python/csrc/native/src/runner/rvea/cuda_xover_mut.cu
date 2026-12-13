#include "../cuda_packed_crossover.cuh"
#include "../cuda_packed_mutation.cuh"
#include "cuda_xover_mut.cuh"

#include "cuda_moea/core/cuda/cuda_random.cuh"

namespace rvea {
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
    const int tot_genes_half = N_half * D;
    const int tot_genes      = N * D;

    // Compute annealed eta values
    float xover_eta_cco = compute_annealed_eta(xover_eta_init, xover_eta_end, n_iter, N_iter);
    float mut_eta_cco   = compute_annealed_eta(mut_eta_init, mut_eta_end, n_iter, N_iter);

    // Generate random numbers on exec_stream
    constexpr int BLK_SIZE_RAND = 128;
    const int crossover_stride = parent_rows && D % 2 == 0 ? packed_float2_stride(tot_genes_half, 256) : 0;
    const ull crossover_offset = glb_rnd_offset;
    if (crossover_stride) glb_rnd_offset += 4ULL * ((tot_genes_half - 1) / (2 * crossover_stride) + 1);
    else launch_random_float2_kernel(d_xover_uniform_cco, tot_genes_half, rnd_seed, glb_rnd_offset, BLK_SIZE_RAND, exec_stream);
    const int mutation_stride = parent_rows ? packed_float2_stride(tot_genes, BLK_SIZE_RAND) : 0;
    const ull mutation_offset = glb_rnd_offset;
    if (mutation_stride) {
        glb_rnd_offset += 4ULL * ((tot_genes - 1) / (2 * mutation_stride) + 1);
    } else {
        launch_random_float2_kernel(d_mut_uniform, tot_genes, rnd_seed, glb_rnd_offset, BLK_SIZE_RAND, exec_stream);
    }
    const ull sign_offset = glb_rnd_offset;
    if (crossover_stride) glb_rnd_offset += 4ULL * ((tot_genes_half - 1) / (4 * crossover_stride) + 1);
    else launch_random_boolean_kernel(d_xover_bool_cco, tot_genes_half, rnd_seed, glb_rnd_offset, 256, exec_stream);

    // Simulated binary crossover
    constexpr int BLK_SIZE = 256;
    int GRID_SIZE_SBX = (tot_genes_half + BLK_SIZE - 1) / BLK_SIZE;

    if (crossover_stride) {
        packed_crossover::generate<<<crossover_stride / BLK_SIZE_RAND, BLK_SIZE_RAND, 0, exec_stream>>>(
            reinterpret_cast<const float2*>(d_selpop.d_pop), parent_rows, reinterpret_cast<const float2*>(d_bound),
            reinterpret_cast<float2*>(d_off.d_pop), tot_genes_half, D / 2, xover_eta_cco, rnd_seed,
            crossover_offset, sign_offset);
    } else {
        simulated_binary_xover_kernel<<<GRID_SIZE_SBX, BLK_SIZE, 0, exec_stream>>>(
            d_selpop.d_pop, d_bound, d_xover_uniform_cco, d_xover_bool_cco,
            d_off.d_pop, xover_eta_cco, N_half, D, parent_rows);
    }
    CUDA_CHECK(cudaGetLastError());

    saveDeviceArrayToBin<float>("h_off_sbx", d_off.d_pop, (N * D), enable_h_save);

    // Polynomial mutation
    int GRID_SIZE_MUT = (tot_genes + BLK_SIZE - 1) / BLK_SIZE;

    if (mutation_stride) {
        packed_mutation::mutate<<<mutation_stride / BLK_SIZE_RAND, BLK_SIZE_RAND, 0, exec_stream>>>(
            d_off.d_pop, reinterpret_cast<const float2*>(d_bound), tot_genes, D, mut_eta_cco,
            mut_prob, rnd_seed, mutation_offset);
    } else {
        polynomial_mutation_kernel<<<GRID_SIZE_MUT, BLK_SIZE, 0, exec_stream>>>(
            d_mut_uniform, d_off.d_pop, d_bound, mut_eta_cco, mut_prob, N, D);
    }
    CUDA_CHECK(cudaGetLastError());

    saveDeviceArrayToBin<float>("h_off_mut", d_off.d_pop, (N * D), enable_h_save);
}

} // namespace rvea
