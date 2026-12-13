#pragma once

#include <cuda_runtime.h>

namespace reference_index_4d {

// Persistent pooled storage for four-objective reference sets. Small sets use the
// caller's exhaustive implementation (create returns nullptr). Rebuild on the
// same stream after updating the reference matrix, using the original shape.
int* create(const float* refs, int count, int objectives, cudaMemPool_t pool, cudaStream_t stream);
void rebuild(int* cells, const float* refs, int count, int objectives, cudaStream_t stream);
void assign(const int* cells, const float* refs, const float* fitness, float* angle, int* winner,
            int count, int population, int objectives, cudaStream_t stream);

}
