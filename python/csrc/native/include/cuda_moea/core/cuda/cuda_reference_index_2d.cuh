#pragma once

#include <cuda_runtime.h>

namespace reference_index_2d {

// Pool-owned candidate intervals for two objective-major reference coordinates.
// Rebuild on the assignment stream when the reference values change, and free
// the returned allocation with cudaFreeAsync after its last use.
int* create(const float* refs, int count, int objectives, cudaMemPool_t pool, cudaStream_t stream);
void rebuild(int* cells, const float* refs, int count, int objectives, cudaStream_t stream);
void assign(const int* cells, const float* refs, const float* fitness, float* angle, int* winner,
            int count, int population, int objectives, cudaStream_t stream);

} // namespace reference_index_2d
