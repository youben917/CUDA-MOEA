#pragma once

#include <cuda_runtime.h>

namespace reference_lattice {

// True for a single Das–Dennis layer size supported by the integer lookup table.
// The device rebuild also checks every stored direction against the fitted model.
bool supports(int count, int objectives);

// refs and fitness use objective-major storage. Rebuild on the assignment stream
// after changing refs. An unsupported shape returns nullptr from create. Release
// the single pool allocation via cudaFreeAsync after its last use.
int* create(const float* refs, int count, int objectives, cudaMemPool_t pool, cudaStream_t stream);
void rebuild(int* index, const float* refs, int count, int objectives, cudaStream_t stream);
// Queue a four-byte D2H copy after rebuild. A nonzero result recommends the
// exhaustive tiled kernel for this reference set. Read the pinned destination
// after completion on stream.
void copy_tile_preference_async(const int* index, int* pinned_preference, cudaStream_t stream);
void assign(const int* index, const float* refs, const float* fitness, float* angle, int* winner,
            int count, int population, int objectives, cudaStream_t stream);

} // namespace reference_lattice
