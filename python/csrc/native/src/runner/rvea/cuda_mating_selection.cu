#include "cuda_mating_selection.cuh"

#include "cuda_moea/core/cuda/cuda_random.cuh"

namespace {

// Gathers N decision rows with replacement from the supplied parent indices.
__global__ void random_mating_gather_kernel(
    const float* __restrict__ d_pop,       // input: (capacity, D) - contiguous device parent rows; every selected index must fit capacity
    const int*   __restrict__ d_rand_idx,  // input: (N,) - device parent row indices in [0, N_active); gather caller supplies a valid prefix
    float*       __restrict__ d_selpop,    // output: (N, D) - contiguous device selected decisions
    int N,                                 // input: scalar - positive row count; merge operations allocate space for twice this count
    int D                                  // input: scalar - positive scalar decision-variable count and physical decision-row stride
)
{
    const int tidx  = threadIdx.x;
    const int indiv = blockIdx.x;
    if (indiv >= N) return;

    const int src_idx = d_rand_idx[indiv];

    const float* src_row = d_pop + src_idx * D;
    float*       dst_row = d_selpop + indiv * D;

    for (int d_idx = tidx; d_idx < D; d_idx += blockDim.x) {
        dst_row[d_idx] = src_row[d_idx];
    }
}

} // namespace

// Samples N parent indices from the active prefix and gathers decision rows with replacement.
void rvea::run_random_mating(
    ull            rnd_seed,        // input: scalar - random seed; reproducibility also depends on offset and launch policy
    ull&           glb_rnd_offset,  // update: scalar - host random offset advanced by each launcher under its documented policy
    const PopData& d_pop,           // input: object - borrowed device decisions (N, D)
    int*           d_rand_idx,      // buffer: (N,) - device parent row indices in [0, N_active); gather caller supplies a valid prefix
    PopData&       d_selpop,        // output: object - allocated selected decisions (N, D); metadata and bounds remain unchanged
    int            D,               // input: scalar - positive scalar decision-variable count and physical decision-row stride
    int            N,               // input: scalar - positive row count; merge operations allocate space for twice this count
    int            N_active,        // input: scalar - positive active prefix length, at most the allocated population capacity
    cudaStream_t   exec_stream,  // input: scalar - borrowed CUDA stream ordering all queued reads and writes
    const int* d_active  // optional device live prefix length, overrides N_active
)
{
    constexpr int BLK_SIZE = 256;

    launch_random_int_kernel(d_rand_idx, N, 0, N_active, rnd_seed, glb_rnd_offset, BLK_SIZE, exec_stream, d_active);
    CUDA_CHECK(cudaGetLastError());

    if (!d_selpop.d_pop) return;  // Indexed SBX consumes the selected rows directly.
    random_mating_gather_kernel<<<N, BLK_SIZE, 0, exec_stream>>>(d_pop.d_pop, d_rand_idx, d_selpop.d_pop, N, D);
    CUDA_CHECK(cudaGetLastError());
}
