#pragma once

namespace rvea {

// Assigns closest reference directions and invalidates inactive parent slots.
void execute_partition(
    const float* d_translated_fv,  // input: (M, pop_size) - z_min-translated fitness
    const float* d_nrps,           // input: (M, refvec_size) - L2-normalized reference points
    float* d_part_blkx_max,        // buffer: (N_btr, pop_size) - partial cosines or screening scores
    int* d_part_blkx_amax,         // buffer: (N_btr, pop_size) - partial argmax or packed screening operands
    float* d_theta,                // output: (pop_size,) - device angle to the assigned reference direction, in radians
    int* d_refvec_idx,             // output: (pop_size,) - assigned reference vector indices
    int refvec_size,               // input: scalar - number of reference vectors
    int M,                         // input: scalar - number of objectives
    int pop_size,                  // input: scalar - total population size (N_mix)
    int N_active,                  // input: scalar - number of alive parent individuals
    int N_parent,                  // input: scalar - parent section end index [0, N_parent)
    cudaStream_t exec_stream,
    const int* reference_cells = nullptr,
    const int* d_active = nullptr  // optional device live prefix length, overrides N_active
);

} // namespace rvea
