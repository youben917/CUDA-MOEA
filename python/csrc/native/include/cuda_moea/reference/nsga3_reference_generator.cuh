#pragma once

#include <cuda_runtime.h>
#include <tuple>
#include <utility>
#include <vector>

// Return (subdivisions, point count) for a single complete 2D or 3D layer.
// A zero pair requests the general host generator.
std::pair<int, int> single_simplex_layer(int budget, int objectives);

// Write unit directions directly in objective-major order, matching the host
// separator traversal and FP32 rounding. The layer must be complete.
void generate_simplex_directions(float* directions, int h, int count, int objectives, cudaStream_t stream);

// Generates host simplex reference points and their L2-normalized directions.
// When the budget cannot fit the first simplex layer, use the centroid direction.
std::tuple<std::vector<float>, std::vector<float>, int> initialize_refpts(
    int N,  // input: scalar - approximate host reference-point budget
    int M   // input: scalar - number of objectives
); // return: object - host (M, N_ref) raw points, unit directions, and actual point count

std::tuple<std::vector<float>, std::vector<float>, int>
initialize_refpts_by_partitions(int partitions, int objective_count);
