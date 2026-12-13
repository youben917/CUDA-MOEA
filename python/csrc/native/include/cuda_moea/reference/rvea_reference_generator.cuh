#pragma once

#include <tuple>
#include <vector>

namespace rvea {

// Generates host simplex reference points and their L2-normalized directions.
std::tuple<std::vector<float>, std::vector<float>, int> initialize_refpts(
    int N,  // input: scalar - positive approximate budget, raised to M when smaller
    int M   // input: scalar - number of objectives
); // return: object - host (M, N_ref) raw points, unit directions, and actual point count

// Floors simplex components before L2 normalization; admits at least M budgeted points.
std::tuple<std::vector<float>, std::vector<float>, int> initialize_refpts(
    int budget,             // input: scalar - approximate budget, raised to M when smaller
    int M,                  // input: scalar - positive number of objectives
    float component_floor   // input: scalar - finite nonnegative floor applied to raw components
); // return: object - host (M, N_ref) floored points, unit directions, and actual point count

// Computes an even population count using the two-layer simplex construction.
int compute_N_ref(
    int N_approx,  // input: scalar - approximate budget used to admit simplex layers
    int M          // input: scalar - number of objectives
); // return: scalar - even population count; M=1 reserves two slots for one reference

} // namespace rvea
