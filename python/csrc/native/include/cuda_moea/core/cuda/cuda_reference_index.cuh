#pragma once

#include <cuda_runtime.h>

namespace reference_index {
// Build a pool-backed index for the supported objective and reference counts.
// A null result selects the existing exhaustive backend.
// Rebuild on the same stream after changing reference directions.
int* create(const float* refs, int count, int objectives, cudaMemPool_t pool, cudaStream_t stream);
void rebuild(int* cells, const float* refs, int count, int objectives, cudaStream_t stream);
void assign(const int* cells, const float* refs, const float* fitness, float* angle, int* winner,
            int count, int population, int objectives, cudaStream_t stream);
// Three-objective entry points.
void rebuild(int* cells, const float* refs, int count, cudaStream_t stream);
void assign(const int* cells, const float* refs, const float* fitness, float* angle, int* winner,
            int count, int population, cudaStream_t stream);
}
