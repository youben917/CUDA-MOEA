#pragma once

#include <curand.h>
#include <cstddef>

// Check scalar initialization before allocating a potentially large population.
// Grid-stride launches support every valid device width.
bool supports_scalar_random_count(size_t count, int block_size);

// Number of Philox subsequences used by the packed large-count float2 path.
// Zero selects the existing materialized generator for all other policies.
int packed_float2_stride(size_t count, int block_size);

#include "cuda_moea/core/cuda/cuda_globals.cuh"
// Random range and launch contract:
// - Uniform/float aliases and each unbounded float2/float4 component use [0, 1).
//   Boolean outputs are integers 0 or 1. Bounded floats compute fma(u, ub-lb, lb)
//   with u in [0, 1); rounding can produce ub. Bounds must be finite and ordered.
// - Integer bounds require 0 < ub-lb <= INT_MAX and representable results. Modulo
//   reduction may be biased. Scalar IntRangeGenerator requires nonnegative,
//   float-exact outputs: unsigned modulo arithmetic passes through float before int.
//   For example, 0 <= lb < ub <= 2^24 meets those scalar restrictions. Int2Generator treats
//   (INT_MIN, INT_MAX) specially as raw full-range signed 32-bit output, including INT_MAX.
// - cuRAND launchers require count > 0 and a valid block size. The active
//   device sets the grid cap. Unlisted launch widths use the actual number
//   of threads in the grid for all passes and offset calculations.
// - Kernels initialize one cuRAND subsequence per global thread index. The offset
//   is a host value, not a device pointer, and must be serialized by callers.
//   With U=4 and S=launched threads, scalar launchers advance by U for one pass,
//   otherwise ceil(count/(S*U))*U. Packed float2/int2/bounded-float2 launchers
//   advance by 2*count for the simple path, otherwise ceil(count/(2*S))*4.
//   Float4 launchers advance by 4*count, otherwise ceil(count/(S*U))*U*4.
// - uint32/uint2 use SplitMix64-style counter mixing rather than cuRAND Philox.
//   Nonpositive counts do nothing. uint32 uses offset+i and advances by count;
//   uint2 uses offset+2*i, returns both words of that mix, and advances by 2*count.
// - Output allocations remain caller-owned. Launches are asynchronous on stream;
//   callers must order dependent accesses before reusing or releasing storage.

// =============================================================================================== //
// =============================================================================================== //
// Enqueues random uniform values using the documented range and offset policy.
void launch_random_uniform_kernel(
    float* d_output,      // output: (count,) - device floats in [0, 1)
    int count,            // input: scalar - number of output elements of the declared type
    ull rnd_seed,         // input: scalar - random sequence seed
    ull& glb_rnd_offset,  // update: scalar - host offset advanced by the selected launch policy; see offset contract
    const int block_size, // input: scalar - positive CUDA threads per block
    cudaStream_t stream   // input: scalar - CUDA stream ordering this operation
);
// =============================================================================================== //
// Enqueues random boolean values using the documented range and offset policy.
void launch_random_boolean_kernel(
    int* d_output,        // output: (count,) - device integer values 0 or 1
    int count,            // input: scalar - number of output elements of the declared type
    ull rnd_seed,         // input: scalar - random sequence seed
    ull& glb_rnd_offset,  // update: scalar - host offset advanced by the selected launch policy; see offset contract
    const int block_size, // input: scalar - positive CUDA threads per block
    cudaStream_t stream   // input: scalar - CUDA stream ordering this operation
);
// =============================================================================================== //
// Enqueues random int values using the documented range and offset policy.
void launch_random_int_kernel(
    int* d_output,        // output: (count,) - device modulo-reduced integers; see float-exact range precondition
    int count,            // input: scalar - number of output elements of the declared type
    int lb,               // input: scalar - lower range bound; see generator range preconditions
    int ub,               // input: scalar - upper range bound; see generator range preconditions
    ull rnd_seed,         // input: scalar - random sequence seed
    ull& glb_rnd_offset,  // update: scalar - host offset advanced by the selected launch policy; see offset contract
    const int block_size, // input: scalar - positive CUDA threads per block
    cudaStream_t stream,  // input: scalar - CUDA stream ordering this operation
    const int* d_ub = nullptr  // optional device upper bound, overrides ub
);
// =============================================================================================== //
// Enqueues random float values using the documented range and offset policy.
void launch_random_float_kernel(
    float* d_output,      // output: (count,) - device floats in [0, 1)
    int count,            // input: scalar - number of output elements of the declared type
    ull rnd_seed,         // input: scalar - random sequence seed
    ull& glb_rnd_offset,  // update: scalar - host offset advanced by the selected launch policy; see offset contract
    const int block_size, // input: scalar - positive CUDA threads per block
    cudaStream_t stream   // input: scalar - CUDA stream ordering this operation
);
// =============================================================================================== //
// Enqueues random float2 values using the documented range and offset policy.
void launch_random_float2_kernel(
    float2* d_output,     // output: (count,) - device float2 values with both components in [0, 1)
    int count,            // input: scalar - number of output elements of the declared type
    ull rnd_seed,         // input: scalar - random sequence seed
    ull& glb_rnd_offset,  // update: scalar - host offset advanced by the selected launch policy; see offset contract
    const int block_size, // input: scalar - positive CUDA threads per block
    cudaStream_t stream   // input: scalar - CUDA stream ordering this operation
);
// =============================================================================================== //
// Enqueues random float4 values using the documented range and offset policy.
void launch_random_float4_kernel(
    float4* d_output,     // output: (count,) - device float4 values with all components in [0, 1)
    int count,            // input: scalar - number of output elements of the declared type
    ull rnd_seed,         // input: scalar - random sequence seed
    ull& glb_rnd_offset,  // update: scalar - host offset advanced by the selected launch policy; see offset contract
    const int block_size, // input: scalar - positive CUDA threads per block
    cudaStream_t stream   // input: scalar - CUDA stream ordering this operation
);
// =============================================================================================== //
// Enqueues random int2 values using the documented range and offset policy.
void launch_random_int2_kernel(
    int2* d_output,       // output: (count,) - device int2 values under the integer range/sentinel contract
    int count,            // input: scalar - number of output elements of the declared type
    int lb,               // input: scalar - lower range bound; see generator range preconditions
    int ub,               // input: scalar - upper range bound; see generator range preconditions
    ull rnd_seed,         // input: scalar - random sequence seed
    ull& glb_rnd_offset,  // update: scalar - host offset advanced by the selected launch policy; see offset contract
    const int block_size, // input: scalar - positive CUDA threads per block
    cudaStream_t stream   // input: scalar - CUDA stream ordering this operation
);
// =============================================================================================== //
// Enqueues random bounded uniform values using the documented range and offset policy.
void launch_random_bounded_uniform_kernel(
    float* d_output,      // output: (count,) - device floats scaled with FMA; rounding may reach ub
    int count,            // input: scalar - number of output elements of the declared type
    float lb,             // input: scalar - lower range bound; see generator range preconditions
    float ub,             // input: scalar - upper range bound; see generator range preconditions
    ull rnd_seed,         // input: scalar - random sequence seed
    ull& glb_rnd_offset,  // update: scalar - host offset advanced by the selected launch policy; see offset contract
    const int block_size, // input: scalar - positive CUDA threads per block
    cudaStream_t stream   // input: scalar - CUDA stream ordering this operation
);
// =============================================================================================== //
// Enqueues random bounded float2 values using the documented range and offset policy.
void launch_random_bounded_float2_kernel(
    float2* d_output,     // output: (count,) - device float2 components scaled with FMA; rounding may reach ub
    int count,            // input: scalar - number of output elements of the declared type
    float lb,             // input: scalar - lower range bound; see generator range preconditions
    float ub,             // input: scalar - upper range bound; see generator range preconditions
    ull rnd_seed,         // input: scalar - random sequence seed
    ull& glb_rnd_offset,  // update: scalar - host offset advanced by the selected launch policy; see offset contract
    const int block_size, // input: scalar - positive CUDA threads per block
    cudaStream_t stream   // input: scalar - CUDA stream ordering this operation
);
// =============================================================================================== //
// Enqueues random uint32 values using the documented range and offset policy.
void launch_random_uint32_kernel(
    unsigned int* d_output, // output: (count,) - device unsigned 32-bit mixed counter words
    int count,              // input: scalar - number of output elements of the declared type
    ull rnd_seed,           // input: scalar - random sequence seed
    ull& glb_rnd_offset,    // update: scalar - host offset advanced by the selected launch policy; see offset contract
    const int block_size,   // input: scalar - positive CUDA threads per block
    cudaStream_t stream     // input: scalar - CUDA stream ordering this operation
);
// =============================================================================================== //
// Enqueues random uint2 values using the documented range and offset policy.
void launch_random_uint2_kernel(
    uint2* d_output,      // output: (count,) - device low/high word pairs from mixed counters
    int count,            // input: scalar - number of output elements of the declared type
    ull rnd_seed,         // input: scalar - random sequence seed
    ull& glb_rnd_offset,  // update: scalar - host offset advanced by the selected launch policy; see offset contract
    const int block_size, // input: scalar - positive CUDA threads per block
    cudaStream_t stream   // input: scalar - CUDA stream ordering this operation
);
