/*
 * CUDA Random Number Generation Library
 *
 * This file implements optimized random number generation kernels for CUDA GPUs.
 * It supports multiple types of random number generation including uniform floats,
 * boolean values, integers within specified ranges, packed float2 values, and
 * packed int2 values for optimized memory access.
 * Common grid widths use precompiled kernels. Other GPU configurations
 * use the same Philox layout with a runtime grid stride.
 */

#include <curand_kernel.h>    // CUDA random number generation library
#include <type_traits>
#include <tuple>
#include <algorithm>          // STL algorithms (std::min)

#include "cuda_moea/core/cuda/cuda_globals.cuh"   // Custom CUDA global definitions
#include "cuda_moea/core/cuda/cuda_utils.cuh"     // Custom CUDA utility functions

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

//////////////////////////////////////////////////////////////////////////////////////////////
#ifndef UNROLL_FACTOR_CUH
#define UNROLL_FACTOR_CUH

namespace unroll_factor{
    constexpr int UNROLL_FACTOR = 4;
}
#endif

// ================================================================================
// Common Utility Functions (Fully Reusable)
// ================================================================================
using namespace gpu::models;
using namespace unroll_factor;

namespace {
uint32_t resident_threads(int device) {
    int threads, sms;
    CUDA_CHECK(cudaDeviceGetAttribute(&threads, cudaDevAttrMaxThreadsPerMultiProcessor, device));
    CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device));
    return static_cast<uint32_t>(threads) * sms;
}

// Keep the single-device path free of per-launch CUDA API calls. With
// multiple devices, a change of the calling thread's CUDA device must also
// change the stride used by packed variation and offspring replay.
uint32_t get_max_occupied_threads() {
    static const uint32_t single_device_threads = [] {
        int count;
        CUDA_CHECK(cudaGetDeviceCount(&count));
        return count == 1 ? resident_threads(0) : 0u;
    }();
    if (single_device_threads) return single_device_threads;
    int current;
    CUDA_CHECK(cudaGetDevice(&current));
    static thread_local int last_device = -1;
    static thread_local uint32_t threads;
    if (current != last_device) {
        threads = resident_threads(current);
        last_device = current;
    }
    return threads;
}

// A stride of zero selects the general kernel. All paths launch with the
// same grid used to calculate Philox offsets, including on partitioned GPUs.
template<class Launch>
void dispatch_random_stride(int stride, Launch launch) {
    switch (stride) {
        case rtx4060::MAX_THREADS: return launch(std::integral_constant<int, rtx4060::MAX_THREADS>{});
        case rtx4090::MAX_THREADS: return launch(std::integral_constant<int, rtx4090::MAX_THREADS>{});
        case rtx5090::MAX_THREADS: return launch(std::integral_constant<int, rtx5090::MAX_THREADS>{});
        case rtx6000pro::MAX_THREADS: return launch(std::integral_constant<int, rtx6000pro::MAX_THREADS>{});
        case h800::MAX_THREADS: return launch(std::integral_constant<int, h800::MAX_THREADS>{});
        default: return launch(std::integral_constant<int, 0>{});
    }
}

template<int FixedStride>
__device__ __forceinline__ int random_grid_stride() {
    if constexpr (FixedStride != 0) return FixedStride;
    return static_cast<int>(blockDim.x * gridDim.x);
}
} // namespace

bool supports_scalar_random_count(size_t count, int block_size) {
    return count > 0 && block_size > 0 && block_size <= 1024 &&
           get_max_occupied_threads() >= static_cast<uint32_t>(block_size);
}

int packed_float2_stride(size_t count, int block_size) {
    if (block_size <= 0 || block_size > 1024) return 0;
    const int stride = (get_max_occupied_threads() / block_size) * block_size;
    return count > size_t(2 * stride) ? stride : 0;
}

// Reverses boundary conditions for uniform random numbers
//
// This function ensures that uniform random numbers are in the range [0, 1)
// instead of [0, 1] by converting any 1.0f values to 0.0f.
// Maps exactly 1.0f to zero and leaves every other value unchanged.
// return: scalar - zero for exactly one, otherwise the unchanged input
__device__ __forceinline__ float reverse_bounds(
    float value // input: scalar - cuRAND uniform sample whose upper endpoint is remapped
) {
    return (value == 1.0f) ? 0.0f : value;
}

// Calculates rounded size for memory-aligned operations
// @tparam UNROLL_FACTOR Template parameter for vectorization factor
//
// This ensures memory operations are aligned and optimized for vectorized access.
// Rounds a positive element count up to a stride times unroll-factor multiple.
// return: scalar - padded element count
template<const int UNROLL_FACTOR>
inline int cal_rounded_size(
    int count, // input: scalar - number of output elements of the declared type
    int stride // input: scalar - positive total thread count in the launch grid
) {
    return ((count - 1) / (stride * UNROLL_FACTOR) + 1) * stride * UNROLL_FACTOR;
}

// Calculates optimal execution policy for CUDA kernel launches
//
// This function determines the optimal grid and block configuration based on:
// - The number of elements to process
// - Hardware constraints (maximum blocks)
// - Whether grid-stride loops are needed for large datasets
// Computes a capped launch grid, padded extent, and per-subsequence offset increment.
// return: object - offset increment, grid, block, grid-stride flag, stride, and padded count
std::tuple<ull, dim3, dim3, bool, int, int> calc_execution_policy(
    int count,           // input: scalar - number of output elements of the declared type
    const int block_size // input: scalar - positive CUDA threads per block
) {
    // Configure block dimensions
    dim3 dim_block(block_size);

    // Calculate initial grid size based on element count
    dim3 grid((count + block_size - 1) / block_size);

    // Get hardware-specific maximum number of blocks
    uint32_t fully_occupied_num_threads = get_max_occupied_threads();
    uint32_t fully_occupied_num_blocks  = fully_occupied_num_threads / block_size;

    // Limit grid size to hardware maximum
    grid.x = std::min(fully_occupied_num_blocks, grid.x);

    // Calculate total number of threads that will be launched
    int stride = grid.x * block_size;

    // Determine if we need grid-stride loops for large datasets
    bool use_grid_stride = (count > stride);

    int rounded_size = 0;
    ull counter_offset;

    if (count > stride) {
        // For large datasets: calculate rounded size and offset for grid-stride loops
        rounded_size = cal_rounded_size<UNROLL_FACTOR>(count, stride);
        counter_offset = ((count - 1) / (stride * UNROLL_FACTOR) + 1) * UNROLL_FACTOR;
    } else {
        // For small datasets: each thread calls curand4 once
        counter_offset = UNROLL_FACTOR;
    }

    return std::make_tuple(counter_offset, grid, dim_block, use_grid_stride, stride, rounded_size);
}

// ================================================================================
// Uniform Random Number Generator
// ================================================================================

// Generator for uniform random numbers in range [0, 1)
//
// This struct encapsulates the logic for generating uniform random floating-point
// numbers using CUDA's cuRAND library with proper boundary handling.
struct UniformGenerator {
    // Generates one uniform float and advances the thread-local state.
    // return: scalar - generated value; see generator range contract
    __device__ float operator()(
        curandStatePhilox4_32_10_t& state // update: object - thread-local cuRAND state advanced by generated samples
    ) const {
        return reverse_bounds(curand_uniform(&state));
    }

    // Generate four uniform random floats simultaneously
    //
    // This vectorized version improves performance by generating 4 numbers at once.
    // Generates four component values and advances the thread-local state.
    // return: object - four packed generated components; see generator range contract
    __device__ float4 generate4(
        curandStatePhilox4_32_10_t& state // update: object - thread-local cuRAND state advanced by generated samples
    ) const {
        float4 rand = curand_uniform4(&state);
        rand.x = reverse_bounds(rand.x);
        rand.y = reverse_bounds(rand.y);
        rand.z = reverse_bounds(rand.z);
        rand.w = reverse_bounds(rand.w);
        return rand;
    }
};

// Simple uniform random kernel for small datasets
//
// This kernel is used when the dataset is small enough that each thread
// processes exactly one element without needing grid-stride loops.
// Generates random uniform values using the documented range and offset policy.
__global__ void random_uniform_kernel(
    float* rnd_output, // output: (count,) - device floats in [0, 1)
    int count,         // input: scalar - number of output elements of the declared type
    ull rnd_seed,      // input: scalar - random sequence seed
    ull glb_rnd_offset // input: scalar - starting cuRAND offset within each thread subsequence
) {

    // Calculate global thread index
    int tidxx = blockIdx.x * blockDim.x + threadIdx.x;
    if (tidxx >= count) return;  // Bounds check

    ull local_offset = glb_rnd_offset;

    // Initialize cuRAND state for this thread
    curandStatePhilox4_32_10_t state;
    curand_init(rnd_seed, tidxx, local_offset, &state);

    // Generate and store random number
    UniformGenerator generator;
    rnd_output[tidxx] = generator(state);
}

// Optimized uniform random kernel for large datasets using grid-stride loops
// @tparam STRIDE Template parameter for grid stride (total threads)
// @tparam UNROLL_FACTOR Template parameter for vectorization factor
//
// This kernel uses grid-stride loops to handle datasets larger than the number
// of available threads, with vectorized operations for improved performance.
// Generates random uniform values using the documented range and offset policy.
template<const int STRIDE, const int UNROLL_FACTOR>
__global__ void random_uniform_kernel(
    float* rnd_output, // output: (count,) - device floats in [0, 1)
    int count,         // input: scalar - number of output elements of the declared type
    int rounded_size,  // input: scalar - padded loop extent in output elements; stores remain count-bounded
    ull rnd_seed,      // input: scalar - random sequence seed
    ull glb_rnd_offset // input: scalar - starting cuRAND offset within each thread subsequence
)
{
    // Calculate global thread index
    int tidx = blockIdx.x * blockDim.x + threadIdx.x;
    ull local_offset = glb_rnd_offset;

    // Initialize cuRAND state for this thread
    curandStatePhilox4_32_10_t state;
    curand_init(rnd_seed, tidx, local_offset, &state);

    UniformGenerator generator;

    // Grid-stride loop: each thread processes multiple elements
    for (int linear_idx = tidx; linear_idx < rounded_size; linear_idx += random_grid_stride<STRIDE>() * UNROLL_FACTOR) {
        // Generate 4 random numbers at once for efficiency
        float4 rand = generator.generate4(state);

        // Unroll the loop for storing the 4 values
        #pragma unroll
        for (int ii = 0; ii < UNROLL_FACTOR; ii++) {
            int li = linear_idx + random_grid_stride<STRIDE>() * ii;
            if (li < count) {  // Bounds check
                float value = (&rand.x)[ii];  // Access float4 components as array
                rnd_output[li] = value;
            }
        }
    }
}

// ================================================================================
// Boolean Random Number Generator
// ================================================================================

// Generator for boolean random numbers (0 or 1)
//
// This struct generates random boolean values by using the least significant
// bit of random integers.
struct BooleanGenerator {
    // Generates one integer boolean and advances the thread-local state.
    // return: scalar - generated value; see generator range contract
    __device__ int operator()(
        curandStatePhilox4_32_10_t& state // update: object - thread-local cuRAND state advanced by generated samples
    ) const {
        // Use LSB of random integer to get 0 or 1
        float value = static_cast<float>(curand(&state) & 1);
        return static_cast<int>(value);
    }

    // Generates four component values and advances the thread-local state.
    // return: object - four packed generated components; see generator range contract
    __device__ uint4 generate4(
        curandStatePhilox4_32_10_t& state // update: object - thread-local cuRAND state advanced by generated samples
    ) const {
        uint4 rand4 = curand4(&state);
        uint4 result;
        // Extract LSB from each component to get boolean values
        result.x = static_cast<int>(static_cast<float>(rand4.x & 1));
        result.y = static_cast<int>(static_cast<float>(rand4.y & 1));
        result.z = static_cast<int>(static_cast<float>(rand4.z & 1));
        result.w = static_cast<int>(static_cast<float>(rand4.w & 1));
        return result;
    }
};

// Generates random boolean values using the documented range and offset policy.
__global__ void random_boolean_kernel(
    int* rnd_output,   // output: (count,) - device integer values 0 or 1
    int count,         // input: scalar - number of output elements of the declared type
    ull rnd_seed,      // input: scalar - random sequence seed
    ull glb_rnd_offset // input: scalar - starting cuRAND offset within each thread subsequence
) {
    int tidxx = blockIdx.x * blockDim.x + threadIdx.x;
    if (tidxx >= count) return;

    ull local_offset = glb_rnd_offset;
    curandStatePhilox4_32_10_t state;
    curand_init(rnd_seed, tidxx, local_offset, &state);

    BooleanGenerator generator;
    rnd_output[tidxx] = generator(state);
}

// Optimized boolean random kernel for large datasets using grid-stride loops
// @tparam STRIDE Template parameter for grid stride
// @tparam UNROLL_FACTOR Template parameter for vectorization factor
// Generates random boolean values using the documented range and offset policy.
template<const int STRIDE, const int UNROLL_FACTOR>
__global__ void random_boolean_kernel(
    int* rnd_output,   // output: (count,) - device integer values 0 or 1
    int count,         // input: scalar - number of output elements of the declared type
    int rounded_size,  // input: scalar - padded loop extent in output elements; stores remain count-bounded
    ull rnd_seed,      // input: scalar - random sequence seed
    ull glb_rnd_offset // input: scalar - starting cuRAND offset within each thread subsequence
)
{
    int tidx = blockIdx.x * blockDim.x + threadIdx.x;
    ull local_offset = glb_rnd_offset;

    curandStatePhilox4_32_10_t state;
    curand_init(rnd_seed, tidx, local_offset, &state);

    BooleanGenerator generator;

    // Grid-stride loop with vectorized operations
    for (int linear_idx = tidx; linear_idx < rounded_size; linear_idx += random_grid_stride<STRIDE>() * UNROLL_FACTOR) {
        uint4 rand4 = generator.generate4(state);

        #pragma unroll
        for (int ii = 0; ii < UNROLL_FACTOR; ii++) {
            int li = linear_idx + random_grid_stride<STRIDE>() * ii;
            if (li < count) {
                uint value = (&rand4.x)[ii];
                rnd_output[li] = static_cast<int>(value);
            }
        }
    }
}

// ================================================================================
// Integer Range Random Number Generator
// ================================================================================

// Generator for random integers within a specified range [lb, ub)
//
// This struct generates modulo-reduced random integers within the
// specified range using modulo operations; see the range preconditions above.
struct IntRangeGenerator {
    int lb, ub; // scalar - lb is the lower bound; ub is the upper bound (see range contract)

    // Stores bounds used by subsequent random draws.
    __device__ IntRangeGenerator(
        int l, // input: scalar - lower range bound; see generator range preconditions
        int u  // input: scalar - upper range bound; see generator range preconditions
    ) : lb(l), ub(u) {}

    // Generates one modulo-reduced integer through the scalar float conversion.
    // return: scalar - generated value; see generator range contract
    __device__ int operator()(
        curandStatePhilox4_32_10_t& state // update: object - thread-local cuRAND state advanced by generated samples
    ) const {
        int range   = ub - lb;
        float value = lb + (curand(&state) % range);
        return static_cast<int>(value);
    }

    // Generates four component values and advances the thread-local state.
    // return: object - four packed generated components; see generator range contract
    __device__ uint4 generate4(
        curandStatePhilox4_32_10_t& state // update: object - thread-local cuRAND state advanced by generated samples
    ) const {
        uint4 rand4 = curand4(&state);
        uint4 result;
        int range = ub - lb;
        // Apply modulo operation to each component to get values in range
        result.x = static_cast<int>(lb + (rand4.x % range));
        result.y = static_cast<int>(lb + (rand4.y % range));
        result.z = static_cast<int>(lb + (rand4.z % range));
        result.w = static_cast<int>(lb + (rand4.w % range));
        return result;
    }
};

// Generates random int values using the documented range and offset policy.
__global__ void random_int_kernel(
    int* rnd_output,   // output: (count,) - device modulo-reduced integers; see float-exact range precondition
    int count,         // input: scalar - number of output elements of the declared type
    int lb,            // input: scalar - lower range bound; see generator range preconditions
    int ub,            // input: scalar - upper range bound; see generator range preconditions
    const int* d_ub,   // optional device upper bound
    ull rnd_seed,      // input: scalar - random sequence seed
    ull glb_rnd_offset // input: scalar - starting cuRAND offset within each thread subsequence
) {
    int tidxx = blockIdx.x * blockDim.x + threadIdx.x;
    if (tidxx >= count) return;

    ull local_offset = glb_rnd_offset;
    curandStatePhilox4_32_10_t state;
    curand_init(rnd_seed, tidxx, local_offset, &state);

    IntRangeGenerator generator{lb, d_ub ? *d_ub : ub};
    rnd_output[tidxx] = generator(state);
}

// Optimized integer range random kernel for large datasets using grid-stride loops
// @tparam STRIDE Template parameter for grid stride
// @tparam UNROLL_FACTOR Template parameter for vectorization factor
// Generates random int values using the documented range and offset policy.
template<const int STRIDE, const int UNROLL_FACTOR>
__global__ void random_int_kernel(
    int* rnd_output,   // output: (count,) - device modulo-reduced integers; see float-exact range precondition
    int count,         // input: scalar - number of output elements of the declared type
    int rounded_size,  // input: scalar - padded loop extent in output elements; stores remain count-bounded
    int lb,            // input: scalar - lower range bound; see generator range preconditions
    int ub,            // input: scalar - upper range bound; see generator range preconditions
    const int* d_ub,   // optional device upper bound
    ull rnd_seed,      // input: scalar - random sequence seed
    ull glb_rnd_offset // input: scalar - starting cuRAND offset within each thread subsequence
)
{
    int tidx = blockIdx.x * blockDim.x + threadIdx.x;
    ull local_offset = glb_rnd_offset;

    curandStatePhilox4_32_10_t state;
    curand_init(rnd_seed, tidx, local_offset, &state);

    IntRangeGenerator generator{lb, d_ub ? *d_ub : ub};

    // Grid-stride loop with vectorized operations
    for (int linear_idx = tidx; linear_idx < rounded_size; linear_idx += random_grid_stride<STRIDE>() * UNROLL_FACTOR) {
        uint4 rand4 = generator.generate4(state);

        #pragma unroll
        for (int ii = 0; ii < UNROLL_FACTOR; ii++) {
            int li = linear_idx + random_grid_stride<STRIDE>() * ii;
            if (li < count) {
                uint value = (&rand4.x)[ii];
                rnd_output[li] = static_cast<int>(value);
            }
        }
    }
}

// ================================================================================
// Float2 Packed Random Number Generator
// ================================================================================

// Generator for packed float2 random numbers for optimized memory access
//
// This struct generates packed float2 values to reduce memory bandwidth by 50%
// when two random values are needed per element (e.g., mutation operations)
struct Float2Generator {
    // Generates two uniform components packed in one float2.
    // return: object - generated value; see generator range contract
    __device__ float2 operator()(
        curandStatePhilox4_32_10_t& state // update: object - thread-local cuRAND state advanced by generated samples
    ) const {
        float2 result;
        result.x = reverse_bounds(curand_uniform(&state));
        result.y = reverse_bounds(curand_uniform(&state));
        return result;
    }

    // Generate two float2 values simultaneously using curand4
    //
    // This fully utilizes curand4 by packing all 4 values into 2 float2s
    // Generates two packed pairs from one four-component cuRAND draw.
    __device__ void generate2_float2(
        curandStatePhilox4_32_10_t& state, // update: object - thread-local cuRAND state advanced by generated samples
        float2& out1,                      // output: scalar - first packed pair of random values
        float2& out2                       // output: scalar - second packed pair of random values
    ) const {
        float4 rand = curand_uniform4(&state);
        rand.x = reverse_bounds(rand.x);
        rand.y = reverse_bounds(rand.y);
        rand.z = reverse_bounds(rand.z);
        rand.w = reverse_bounds(rand.w);

        out1 = make_float2(rand.x, rand.y);
        out2 = make_float2(rand.z, rand.w);
    }
};

// Generates random float2 values using the documented range and offset policy.
__global__ void random_float2_kernel(
    float2* rnd_output, // output: (count,) - device float2 values with both components in [0, 1)
    int count,          // input: scalar - number of output elements of the declared type
    ull rnd_seed,       // input: scalar - random sequence seed
    ull glb_rnd_offset  // input: scalar - starting cuRAND offset within each thread subsequence
)
{
    int tidxx = blockIdx.x * blockDim.x + threadIdx.x;
    if (tidxx >= count) return;

    ull local_offset = glb_rnd_offset;
    curandStatePhilox4_32_10_t state;
    curand_init(rnd_seed, tidxx, local_offset, &state);

    Float2Generator generator;
    rnd_output[tidxx] = generator(state);
}

// Optimized float2 packed random kernel for large datasets using grid-stride loops
// @tparam STRIDE Template parameter for grid stride (total threads)
// @tparam UNROLL_FACTOR Template parameter for vectorization factor (should be 2 for float2)
//
// This kernel maximally utilizes curand4 by generating 4 values and packing them
// into 2 float2 structures, achieving 100% efficiency
// Generates random float2 values using the documented range and offset policy.
template<const int STRIDE, const int UNROLL_FACTOR>
__global__ void random_float2_kernel(
    float2* rnd_output, // output: (count,) - device float2 values with both components in [0, 1)
    int count,          // input: scalar - number of output elements of the declared type
    int rounded_size,   // input: scalar - padded loop extent in output elements; stores remain count-bounded
    ull rnd_seed,       // input: scalar - random sequence seed
    ull glb_rnd_offset  // input: scalar - starting cuRAND offset within each thread subsequence
)
{
    int tidx = blockIdx.x * blockDim.x + threadIdx.x;
    ull local_offset = glb_rnd_offset;

    curandStatePhilox4_32_10_t state;
    curand_init(rnd_seed, tidx, local_offset, &state);

    Float2Generator generator;

    // Grid-stride loop: each thread processes multiple float2 elements
    // We process 2 float2s at a time to fully utilize curand4
    for (int linear_idx = tidx * 2; linear_idx < rounded_size; linear_idx += random_grid_stride<STRIDE>() * 2) {
        float2 val1, val2;
        generator.generate2_float2(state, val1, val2);

        // Store the two float2 values
        if (linear_idx < count) {
            rnd_output[linear_idx] = val1;
        }
        if (linear_idx + 1 < count) {
            rnd_output[linear_idx + 1] = val2;
        }
    }
}

// ================================================================================
// Float4 Packed Random Number Generator
// ================================================================================

// Generator for packed float4 random numbers for optimized memory access
//
// This struct generates packed float4 values to maximize memory bandwidth efficiency
// when four random values are needed per element. This is particularly useful for
// operations like polynomial mutation where multiple random values are required
// per instance (e.g., decision + mu_x + mu_y + reserved).
//
// The generator directly maps to curand_uniform4, achieving 100% utilization
// of the underlying random number generation hardware.
struct Float4Generator {
    // Generate a single float4 packed random value
    //
    // This directly utilizes curand_uniform4 for maximum efficiency,
    // generating all 4 values in a single hardware operation.
    // Generates four uniform components packed in one float4.
    // return: object - generated value; see generator range contract
    __device__ float4 operator()(
        curandStatePhilox4_32_10_t& state // update: object - thread-local cuRAND state advanced by generated samples
    ) const {
        float4 rand = curand_uniform4(&state);
        rand.x = reverse_bounds(rand.x);
        rand.y = reverse_bounds(rand.y);
        rand.z = reverse_bounds(rand.z);
        rand.w = reverse_bounds(rand.w);
        return rand;
    }

    // Generate multiple float4 values for grid-stride processing
    // @tparam UNROLL_FACTOR Number of float4 values to generate
    //
    // This method generates UNROLL_FACTOR float4 values consecutively,
    // enabling efficient grid-stride loop processing with full vectorization.
    // Generates UNROLL_FACTOR packed float4 values from the thread-local cuRAND state.
    template<int UNROLL_FACTOR>
    __device__ void generate_n(
        curandStatePhilox4_32_10_t& state, // update: object - thread-local cuRAND state advanced by generated samples
        float4* out                        // output: (UNROLL_FACTOR,) - thread-local array of generated float4 values
    ) const {
        #pragma unroll
        for (int i = 0; i < UNROLL_FACTOR; ++i) {
            out[i] = (*this)(state);
        }
    }
};

// Simple float4 packed random kernel for small datasets
//
// This kernel is used when the dataset is small enough that each thread
// processes exactly one float4 element without needing grid-stride loops.
// Each thread generates 4 random values packed into a single float4.
// Generates random float4 values using the documented range and offset policy.
__global__ void random_float4_kernel(
    float4* rnd_output, // output: (count,) - device float4 values with all components in [0, 1)
    int count,          // input: scalar - number of output elements of the declared type
    ull rnd_seed,       // input: scalar - random sequence seed
    ull glb_rnd_offset  // input: scalar - starting cuRAND offset within each thread subsequence
)
{
    int tidxx = blockIdx.x * blockDim.x + threadIdx.x;
    if (tidxx >= count) return;

    ull local_offset = glb_rnd_offset;
    curandStatePhilox4_32_10_t state;
    curand_init(rnd_seed, tidxx, local_offset, &state);

    Float4Generator generator;
    rnd_output[tidxx] = generator(state);
}

// Optimized float4 packed random kernel for large datasets using grid-stride loops
// @tparam STRIDE Template parameter for grid stride (total threads)
// @tparam UNROLL_FACTOR Template parameter for vectorization factor
//
// This kernel uses grid-stride loops to handle datasets larger than the number
// of available threads. Each iteration generates UNROLL_FACTOR float4 values,
// with each float4 containing 4 random values, for a total of 4*UNROLL_FACTOR
// random values per iteration per thread.
//
// Memory access pattern is optimized for coalescing: consecutive threads
// access consecutive float4 elements in global memory.
// Generates random float4 values using the documented range and offset policy.
template<const int STRIDE, const int UNROLL_FACTOR>
__global__ void random_float4_kernel(
    float4* rnd_output, // output: (count,) - device float4 values with all components in [0, 1)
    int count,          // input: scalar - number of output elements of the declared type
    int rounded_size,   // input: scalar - padded loop extent in output elements; stores remain count-bounded
    ull rnd_seed,       // input: scalar - random sequence seed
    ull glb_rnd_offset  // input: scalar - starting cuRAND offset within each thread subsequence
)
{
    int tidx = blockIdx.x * blockDim.x + threadIdx.x;
    ull local_offset = glb_rnd_offset;

    curandStatePhilox4_32_10_t state;
    curand_init(rnd_seed, tidx, local_offset, &state);

    Float4Generator generator;

    // Grid-stride loop: each thread processes multiple float4 elements
    // Each iteration processes UNROLL_FACTOR float4 values
    for (int linear_idx = tidx; linear_idx < rounded_size; linear_idx += random_grid_stride<STRIDE>() * UNROLL_FACTOR) {
        // Generate UNROLL_FACTOR float4 values
        float4 rand_vals[UNROLL_FACTOR];
        generator.generate_n<UNROLL_FACTOR>(state, rand_vals);

        // Store the generated values with bounds checking
        #pragma unroll
        for (int ii = 0; ii < UNROLL_FACTOR; ii++) {
            int li = linear_idx + random_grid_stride<STRIDE>() * ii;
            if (li < count) {
                rnd_output[li] = rand_vals[ii];
            }
        }
    }
}

// ================================================================================
// Int2 Packed Random Number Generator
// ================================================================================

// Generator for packed int2 random numbers for optimized memory access
//
// This struct generates packed int2 values to reduce memory bandwidth by 50%
// when two random integer values are needed per element. Supports range generation.
struct Int2Generator {
    int lb, ub; // scalar - lb is the lower bound; ub is the upper bound (see range contract)

    // Stores bounds used by subsequent random draws.
    __device__ Int2Generator(
        int l = INT_MIN, // input: scalar - lower range bound; see generator range preconditions
        int u = INT_MAX  // input: scalar - upper range bound; see generator range preconditions
    ) : lb(l), ub(u) {}

    // Generates two integer components under the range or full-range sentinel policy.
    // return: object - generated value; see generator range contract
    __device__ int2 operator()(
        curandStatePhilox4_32_10_t& state // update: object - thread-local cuRAND state advanced by generated samples
    ) const {
        int2 result;
        if (lb == INT_MIN && ub == INT_MAX) {
            // Full range: use raw random values
            result.x = static_cast<int>(curand(&state));
            result.y = static_cast<int>(curand(&state));
        } else {
            // Specific range: use modulo
            int range = ub - lb;
            result.x = lb + (curand(&state) % range);
            result.y = lb + (curand(&state) % range);
        }
        return result;
    }

    // Generate two int2 values simultaneously using curand4
    //
    // This fully utilizes curand4 by packing all 4 values into 2 int2s
    // Generates two packed pairs from one four-component cuRAND draw.
    __device__ void generate2_int2(
        curandStatePhilox4_32_10_t& state, // update: object - thread-local cuRAND state advanced by generated samples
        int2& out1,                        // output: scalar - first packed pair of random values
        int2& out2                         // output: scalar - second packed pair of random values
    ) const {
        uint4 rand = curand4(&state);

        if (lb == INT_MIN && ub == INT_MAX) {
            // Full range: use raw random values
            out1 = make_int2(static_cast<int>(rand.x), static_cast<int>(rand.y));
            out2 = make_int2(static_cast<int>(rand.z), static_cast<int>(rand.w));
        } else {
            // Specific range: apply modulo to each component
            int range = ub - lb;
            out1 = make_int2(lb + (rand.x % range), lb + (rand.y % range));
            out2 = make_int2(lb + (rand.z % range), lb + (rand.w % range));
        }
    }
};

// Generates random int2 values using the documented range and offset policy.
__global__ void random_int2_kernel(
    int2* rnd_output,  // output: (count,) - device int2 values under the integer range/sentinel contract
    int count,         // input: scalar - number of output elements of the declared type
    int lb,            // input: scalar - lower range bound; see generator range preconditions
    int ub,            // input: scalar - upper range bound; see generator range preconditions
    ull rnd_seed,      // input: scalar - random sequence seed
    ull glb_rnd_offset // input: scalar - starting cuRAND offset within each thread subsequence
)
{
    int tidxx = blockIdx.x * blockDim.x + threadIdx.x;
    if (tidxx >= count) return;

    ull local_offset = glb_rnd_offset;
    curandStatePhilox4_32_10_t state;
    curand_init(rnd_seed, tidxx, local_offset, &state);

    Int2Generator generator{lb, ub};
    rnd_output[tidxx] = generator(state);
}

// Optimized int2 packed random kernel for large datasets using grid-stride loops
// @tparam STRIDE Template parameter for grid stride (total threads)
// @tparam UNROLL_FACTOR Template parameter for vectorization factor (should be 2 for int2)
//
// This kernel maximally utilizes curand4 by generating 4 values and packing them
// into 2 int2 structures, achieving 100% efficiency
// Generates random int2 values using the documented range and offset policy.
template<const int STRIDE, const int UNROLL_FACTOR>
__global__ void random_int2_kernel(
    int2* rnd_output,  // output: (count,) - device int2 values under the integer range/sentinel contract
    int count,         // input: scalar - number of output elements of the declared type
    int rounded_size,  // input: scalar - padded loop extent in output elements; stores remain count-bounded
    int lb,            // input: scalar - lower range bound; see generator range preconditions
    int ub,            // input: scalar - upper range bound; see generator range preconditions
    ull rnd_seed,      // input: scalar - random sequence seed
    ull glb_rnd_offset // input: scalar - starting cuRAND offset within each thread subsequence
)
{
    int tidx = blockIdx.x * blockDim.x + threadIdx.x;
    ull local_offset = glb_rnd_offset;

    curandStatePhilox4_32_10_t state;
    curand_init(rnd_seed, tidx, local_offset, &state);

    Int2Generator generator{lb, ub};

    // Grid-stride loop: each thread processes multiple int2 elements
    // We process 2 int2s at a time to fully utilize curand4
    for (int linear_idx = tidx * 2; linear_idx < rounded_size; linear_idx += random_grid_stride<STRIDE>() * 2) {
        int2 val1, val2;
        generator.generate2_int2(state, val1, val2);

        // Store the two int2 values
        if (linear_idx < count) {
            rnd_output[linear_idx] = val1;
        }
        if (linear_idx + 1 < count) {
            rnd_output[linear_idx + 1] = val2;
        }
    }
}


// ================================================================================
// Bounded Uniform Generator (Single Float)
// ================================================================================

// Generator for uniform random floats in arbitrary range [lb, ub)
//
// This struct extends UniformGenerator to support custom bounds through
// linear transformation: x = lb + u * (ub - lb), where u ∈ [0, 1)
struct BoundedUniformGenerator {
    float lb, ub; // scalar - lb is the lower bound; ub is the upper bound (see range contract)

    // Stores bounds used by subsequent random draws.
    __device__ BoundedUniformGenerator(
        float l, // input: scalar - lower range bound; see generator range preconditions
        float u  // input: scalar - upper range bound; see generator range preconditions
    ) : lb(l), ub(u) {}

    // Generates one uniform float scaled to the configured bounds with FMA.
    // return: scalar - generated value; see generator range contract
    __device__ float operator()(
        curandStatePhilox4_32_10_t& state // update: object - thread-local cuRAND state advanced by generated samples
    ) const {
        float u_norm = reverse_bounds(curand_uniform(&state));  // u ∈ [0, 1)
        float range = ub - lb;
        return fmaf(u_norm, range, lb);  // FMA: u_norm * range + lb
    }

    // Generates four component values and advances the thread-local state.
    // return: object - four packed generated components; see generator range contract
    __device__ float4 generate4(
        curandStatePhilox4_32_10_t& state // update: object - thread-local cuRAND state advanced by generated samples
    ) const {
        float4 rand = curand_uniform4(&state);

        // Apply boundary reversal to ensure [0, 1)
        rand.x = reverse_bounds(rand.x);
        rand.y = reverse_bounds(rand.y);
        rand.z = reverse_bounds(rand.z);
        rand.w = reverse_bounds(rand.w);

        // Scale to [lb, ub)
        float range = ub - lb;
        rand.x = fmaf(rand.x, range, lb);
        rand.y = fmaf(rand.y, range, lb);
        rand.z = fmaf(rand.z, range, lb);
        rand.w = fmaf(rand.w, range, lb);

        return rand;
    }
};

// ================================================================================
// Bounded Uniform Kernels (Simple + Grid-Stride)
// ================================================================================

// Generates random bounded uniform values using the documented range and offset policy.
__global__ void random_bounded_uniform_kernel(
    float* rnd_output, // output: (count,) - device floats scaled with FMA; rounding may reach ub
    int count,         // input: scalar - number of output elements of the declared type
    float lb,          // input: scalar - lower range bound; see generator range preconditions
    float ub,          // input: scalar - upper range bound; see generator range preconditions
    ull rnd_seed,      // input: scalar - random sequence seed
    ull glb_rnd_offset // input: scalar - starting cuRAND offset within each thread subsequence
)
{
    int tidxx = blockIdx.x * blockDim.x + threadIdx.x;
    if (tidxx >= count) return;

    ull local_offset = glb_rnd_offset;
    curandStatePhilox4_32_10_t state;
    curand_init(rnd_seed, tidxx, local_offset, &state);

    BoundedUniformGenerator generator{lb, ub};
    rnd_output[tidxx] = generator(state);
}

// Optimized bounded uniform random kernel for large datasets
// @tparam STRIDE Template parameter for grid stride (total threads)
// @tparam UNROLL_FACTOR Template parameter for vectorization factor
// Generates random bounded uniform values using the documented range and offset policy.
template<const int STRIDE, const int UNROLL_FACTOR>
__global__ void random_bounded_uniform_kernel(
    float* rnd_output, // output: (count,) - device floats scaled with FMA; rounding may reach ub
    int count,         // input: scalar - number of output elements of the declared type
    int rounded_size,  // input: scalar - padded loop extent in output elements; stores remain count-bounded
    float lb,          // input: scalar - lower range bound; see generator range preconditions
    float ub,          // input: scalar - upper range bound; see generator range preconditions
    ull rnd_seed,      // input: scalar - random sequence seed
    ull glb_rnd_offset // input: scalar - starting cuRAND offset within each thread subsequence
)
{
    int tidx = blockIdx.x * blockDim.x + threadIdx.x;
    ull local_offset = glb_rnd_offset;

    curandStatePhilox4_32_10_t state;
    curand_init(rnd_seed, tidx, local_offset, &state);

    BoundedUniformGenerator generator{lb, ub};

    // Grid-stride loop with vectorized operations
    for (int linear_idx = tidx; linear_idx < rounded_size; linear_idx += random_grid_stride<STRIDE>() * UNROLL_FACTOR) {
        float4 rand = generator.generate4(state);

        #pragma unroll
        for (int ii = 0; ii < UNROLL_FACTOR; ii++) {
            int li = linear_idx + random_grid_stride<STRIDE>() * ii;
            if (li < count) {
                float value = (&rand.x)[ii];
                rnd_output[li] = value;
            }
        }
    }
}

// ================================================================================
// Bounded Float2 Generator (Packed for 50% Memory Bandwidth Reduction)
// ================================================================================

// Generator for packed float2 random numbers in arbitrary range [lb, ub)
//
// This struct generates packed float2 values to reduce memory bandwidth by 50%
// when two random values are needed per element, now with custom bounds support
struct BoundedFloat2Generator {
    float lb, ub; // scalar - lb is the lower bound; ub is the upper bound (see range contract)

    // Stores bounds used by subsequent random draws.
    __device__ BoundedFloat2Generator(
        float l, // input: scalar - lower range bound; see generator range preconditions
        float u  // input: scalar - upper range bound; see generator range preconditions
    ) : lb(l), ub(u) {}

    // Generates two uniform float components scaled to the configured bounds with FMA.
    // return: object - generated value; see generator range contract
    __device__ float2 operator()(
        curandStatePhilox4_32_10_t& state // update: object - thread-local cuRAND state advanced by generated samples
    ) const {
        float2 result;
        float range = ub - lb;

        result.x = reverse_bounds(curand_uniform(&state));
        result.y = reverse_bounds(curand_uniform(&state));

        result.x = fmaf(result.x, range, lb);
        result.y = fmaf(result.y, range, lb);

        return result;
    }

    // Generate two float2 values simultaneously using curand4
    //
    // This fully utilizes curand4 by packing all 4 values into 2 float2s
    // Generates two packed pairs from one four-component cuRAND draw.
    __device__ void generate2_float2(
        curandStatePhilox4_32_10_t& state, // update: object - thread-local cuRAND state advanced by generated samples
        float2& out1,                      // output: scalar - first packed pair of random values
        float2& out2                       // output: scalar - second packed pair of random values
    ) const {
        float4 rand = curand_uniform4(&state);

        // Apply boundary reversal
        rand.x = reverse_bounds(rand.x);
        rand.y = reverse_bounds(rand.y);
        rand.z = reverse_bounds(rand.z);
        rand.w = reverse_bounds(rand.w);

        // Scale to [lb, ub)
        float range = ub - lb;
        rand.x = fmaf(rand.x, range, lb);
        rand.y = fmaf(rand.y, range, lb);
        rand.z = fmaf(rand.z, range, lb);
        rand.w = fmaf(rand.w, range, lb);

        out1 = make_float2(rand.x, rand.y);
        out2 = make_float2(rand.z, rand.w);
    }
};

// ================================================================================
// Bounded Float2 Kernels (Simple + Grid-Stride)
// ================================================================================

// Generates random bounded float2 values using the documented range and offset policy.
__global__ void random_bounded_float2_kernel(
    float2* rnd_output, // output: (count,) - device float2 components scaled with FMA; rounding may reach ub
    int count,          // input: scalar - number of output elements of the declared type
    float lb,           // input: scalar - lower range bound; see generator range preconditions
    float ub,           // input: scalar - upper range bound; see generator range preconditions
    ull rnd_seed,       // input: scalar - random sequence seed
    ull glb_rnd_offset  // input: scalar - starting cuRAND offset within each thread subsequence
)
{
    int tidxx = blockIdx.x * blockDim.x + threadIdx.x;
    if (tidxx >= count) return;

    ull local_offset = glb_rnd_offset;
    curandStatePhilox4_32_10_t state;
    curand_init(rnd_seed, tidxx, local_offset, &state);

    BoundedFloat2Generator generator{lb, ub};
    rnd_output[tidxx] = generator(state);
}

// Generates random bounded float2 values using the documented range and offset policy.
template<const int STRIDE, const int UNROLL_FACTOR>
__global__ void random_bounded_float2_kernel(
    float2* rnd_output, // output: (count,) - device float2 components scaled with FMA; rounding may reach ub
    int count,          // input: scalar - number of output elements of the declared type
    int rounded_size,   // input: scalar - padded loop extent in output elements; stores remain count-bounded
    float lb,           // input: scalar - lower range bound; see generator range preconditions
    float ub,           // input: scalar - upper range bound; see generator range preconditions
    ull rnd_seed,       // input: scalar - random sequence seed
    ull glb_rnd_offset  // input: scalar - starting cuRAND offset within each thread subsequence
)
{
    int tidx = blockIdx.x * blockDim.x + threadIdx.x;
    ull local_offset = glb_rnd_offset;

    curandStatePhilox4_32_10_t state;
    curand_init(rnd_seed, tidx, local_offset, &state);

    BoundedFloat2Generator generator{lb, ub};

    // Grid-stride loop: each thread processes multiple float2 elements
    for (int linear_idx = tidx * 2; linear_idx < rounded_size; linear_idx += random_grid_stride<STRIDE>() * 2) {
        float2 val1, val2;
        generator.generate2_float2(state, val1, val2);

        if (linear_idx < count) {
            rnd_output[linear_idx] = val1;
        }
        if (linear_idx + 1 < count) {
            rnd_output[linear_idx + 1] = val2;
        }
    }
}

// ================================================================================
// Unified Launch Helper Definition
// ================================================================================
// ================================================================================================================ //
// Unified helper for launching random number generation kernels
//
// This helper automatically:
// 1. Calculates optimal execution policy
// 2. Selects appropriate kernel variant (simple vs grid-stride)
// 3. Chooses GPU-optimized template parameters
// 4. Checks launch errors without waiting for GPU completion
// 5. Updates the global random offset
// ================================================================================================================ //
// Dispatches random generation according to the launch grid and advances the host offset.
// kernel_name: input: object - kernel identifier with the required simple and templated overloads
// d_output: output: (count,) - caller-owned device output values
// count: input: scalar - positive number of declared output elements
// rnd_seed: input: scalar - random sequence seed
// glb_rnd_offset: update: scalar - host offset updated according to the selected launch policy
// block_size: input: scalar - positive CUDA threads per block
// stream: input: scalar - CUDA stream ordering this operation
// ...: input: object - additional arguments forwarded to the selected kernel
#define LAUNCH_RANDOM_KERNEL(kernel_name, d_output, count, rnd_seed, glb_rnd_offset, block_size, stream, ...) \
do { \
    /* Calculate optimal execution policy for this workload */ \
    ull counter_offset; \
    dim3 grid, block; \
    bool use_grid_stride; \
    int stride, rounded_size; \
    std::tie(counter_offset, grid, block, use_grid_stride, stride, rounded_size) = \
        calc_execution_policy(count, block_size); \
    \
    if (use_grid_stride) { \
        /* Large dataset: use grid-stride kernel with GPU-specific optimizations */ \
        dispatch_random_stride(stride, [&](auto width) { \
            kernel_name<decltype(width)::value, unroll_factor::UNROLL_FACTOR><<<grid, block, 0, stream>>>( \
                d_output, count, rounded_size, ##__VA_ARGS__, rnd_seed, glb_rnd_offset); \
        }); \
        CUDA_CHECK(cudaGetLastError()); \
    } else { \
        /* Small dataset: use simple kernel without grid-stride loops */ \
        kernel_name<<<grid, block, 0, stream>>>(d_output, count, ##__VA_ARGS__, rnd_seed, glb_rnd_offset); \
        CUDA_CHECK(cudaGetLastError()); \
    } \
    /* Update global random offset to maintain reproducibility across kernel calls */ \
    glb_rnd_offset += counter_offset; \
} while(0)
// ================================================================================================================ //
// Specialized helper for launching float2 random number generation kernels
// This helper handles the special case where we process 2 float2s per thread
// Dispatches random generation according to the launch grid and advances the host offset.
// kernel_name: input: object - kernel identifier with the required simple and templated overloads
// d_output: output: (count,) - caller-owned device output values
// count: input: scalar - positive number of declared output elements
// rnd_seed: input: scalar - random sequence seed
// glb_rnd_offset: update: scalar - host offset updated according to the selected launch policy
// block_size: input: scalar - positive CUDA threads per block
// stream: input: scalar - CUDA stream ordering this operation
#define LAUNCH_RANDOM_FLOAT2_KERNEL(kernel_name, d_output, count, rnd_seed, glb_rnd_offset, block_size, stream) \
do { \
    /* For float2, we need to adjust the execution policy */ \
    /* Each thread processes 2 float2s to fully utilize curand4 */ \
    dim3 dim_block(block_size); \
    dim3 grid((count + block_size * 2 - 1) / (block_size * 2)); \
    \
    uint32_t fully_occupied_num_threads = get_max_occupied_threads(); \
    uint32_t fully_occupied_num_blocks = fully_occupied_num_threads / block_size; \
    grid.x = std::min(fully_occupied_num_blocks, grid.x); \
    \
    int stride = grid.x * block_size; \
    bool use_grid_stride = (count > stride * 2); \
    \
    if (use_grid_stride) { \
        /* Calculate rounded size for float2 alignment */ \
        int rounded_size = ((count - 1) / (stride * 2) + 1) * stride * 2; \
        ull counter_offset = ((count - 1) / (stride * 2) + 1) * 4; /* 4 values per curand4 */ \
        \
        dispatch_random_stride(stride, [&](auto width) { \
            kernel_name<decltype(width)::value, 2><<<grid, dim_block, 0, stream>>>( \
                d_output, count, rounded_size, rnd_seed, glb_rnd_offset); \
        }); \
        CUDA_CHECK(cudaGetLastError()); \
        glb_rnd_offset += counter_offset; \
    } else { \
        /* Small dataset: use simple kernel */ \
        dim3 simple_grid((count + block_size - 1) / block_size); \
        kernel_name<<<simple_grid, dim_block, 0, stream>>>( \
            d_output, count, rnd_seed, glb_rnd_offset); \
        CUDA_CHECK(cudaGetLastError()); \
        glb_rnd_offset += count * 2; /* 2 values per float2 */ \
    } \
} while(0)
// ================================================================================================================ //
// Specialized helper for launching float4 random number generation kernels
//
// This helper handles the special case where each thread generates one float4 (4 values).
// Unlike float2, float4 maps directly to curand_uniform4, achieving 100% efficiency
// without requiring special packing logic.
//
// Memory access pattern: Each thread reads/writes one float4 (16 bytes), which is
// optimal for GPU memory coalescing on modern NVIDIA architectures.
// Dispatches random generation according to the launch grid and advances the host offset.
// kernel_name: input: object - kernel identifier with the required simple and templated overloads
// d_output: output: (count,) - caller-owned device output values
// count: input: scalar - positive number of declared output elements
// rnd_seed: input: scalar - random sequence seed
// glb_rnd_offset: update: scalar - host offset updated according to the selected launch policy
// block_size: input: scalar - positive CUDA threads per block
// stream: input: scalar - CUDA stream ordering this operation
#define LAUNCH_RANDOM_FLOAT4_KERNEL(kernel_name, d_output, count, rnd_seed, glb_rnd_offset, block_size, stream) \
do { \
    /* For float4, each thread generates exactly one float4 (4 random values) */ \
    /* This maps directly to curand_uniform4 for 100% efficiency */ \
    dim3 dim_block(block_size); \
    dim3 grid((count + block_size - 1) / block_size); \
    \
    uint32_t fully_occupied_num_threads = get_max_occupied_threads(); \
    uint32_t fully_occupied_num_blocks = fully_occupied_num_threads / block_size; \
    grid.x = std::min(fully_occupied_num_blocks, grid.x); \
    \
    int stride = grid.x * block_size; \
    bool use_grid_stride = (count > stride); \
    \
    if (use_grid_stride) { \
        /* Calculate rounded size for float4 alignment */ \
        /* UNROLL_FACTOR float4s per iteration = UNROLL_FACTOR * 4 random values */ \
        int rounded_size = cal_rounded_size<unroll_factor::UNROLL_FACTOR>(count, stride); \
        ull counter_offset = ((count - 1) / (stride * unroll_factor::UNROLL_FACTOR) + 1) \
                           * unroll_factor::UNROLL_FACTOR * 4; /* 4 values per float4 */ \
        \
        dispatch_random_stride(stride, [&](auto width) { \
            kernel_name<decltype(width)::value, unroll_factor::UNROLL_FACTOR><<<grid, dim_block, 0, stream>>>( \
                d_output, count, rounded_size, rnd_seed, glb_rnd_offset); \
        }); \
        CUDA_CHECK(cudaGetLastError()); \
        glb_rnd_offset += counter_offset; \
    } else { \
        /* Small dataset: use simple kernel, each thread generates 1 float4 */ \
        kernel_name<<<grid, dim_block, 0, stream>>>( \
            d_output, count, rnd_seed, glb_rnd_offset); \
        CUDA_CHECK(cudaGetLastError()); \
        glb_rnd_offset += count * 4; /* 4 values per float4 */ \
    } \
} while(0)
// ================================================================================================================ //
// Specialized helper for launching int2 random number generation kernels
// This helper handles the special case where we process 2 int2s per thread
// Dispatches random generation according to the launch grid and advances the host offset.
// kernel_name: input: object - kernel identifier with the required simple and templated overloads
// d_output: output: (count,) - caller-owned device output values
// count: input: scalar - positive number of declared output elements
// lb: input: scalar - lower generator bound
// ub: input: scalar - upper generator bound
// rnd_seed: input: scalar - random sequence seed
// glb_rnd_offset: update: scalar - host offset updated according to the selected launch policy
// block_size: input: scalar - positive CUDA threads per block
// stream: input: scalar - CUDA stream ordering this operation
#define LAUNCH_RANDOM_INT2_KERNEL(kernel_name, d_output, count, lb, ub, rnd_seed, glb_rnd_offset, block_size, stream) \
do { \
    /* For int2, we need to adjust the execution policy */ \
    /* Each thread processes 2 int2s to fully utilize curand4 */ \
    dim3 dim_block(block_size); \
    dim3 grid((count + block_size * 2 - 1) / (block_size * 2)); \
    \
    uint32_t fully_occupied_num_threads = get_max_occupied_threads(); \
    uint32_t fully_occupied_num_blocks = fully_occupied_num_threads / block_size; \
    grid.x = std::min(fully_occupied_num_blocks, grid.x); \
    \
    int stride = grid.x * block_size; \
    bool use_grid_stride = (count > stride * 2); \
    \
    if (use_grid_stride) { \
        /* Calculate rounded size for int2 alignment */ \
        int rounded_size = ((count - 1) / (stride * 2) + 1) * stride * 2; \
        ull counter_offset = ((count - 1) / (stride * 2) + 1) * 4; /* 4 values per curand4 */ \
        \
        dispatch_random_stride(stride, [&](auto width) { \
            kernel_name<decltype(width)::value, 2><<<grid, dim_block, 0, stream>>>( \
                d_output, count, rounded_size, lb, ub, rnd_seed, glb_rnd_offset); \
        }); \
        CUDA_CHECK(cudaGetLastError()); \
        glb_rnd_offset += counter_offset; \
    } else { \
        /* Small dataset: use simple kernel */ \
        dim3 simple_grid((count + block_size - 1) / block_size); \
        kernel_name<<<simple_grid, dim_block, 0, stream>>>( \
            d_output, count, lb, ub, rnd_seed, glb_rnd_offset); \
        CUDA_CHECK(cudaGetLastError()); \
        glb_rnd_offset += count * 2; /* 2 values per int2 */ \
    } \
} while(0)

// ================================================================================================================ //
// Specialized helper for launching bounded float2 random number generation kernels
// This helper handles the special case where we process 2 float2s per thread with custom bounds
// Dispatches random generation according to the launch grid and advances the host offset.
// kernel_name: input: object - kernel identifier with the required simple and templated overloads
// d_output: output: (count,) - caller-owned device output values
// count: input: scalar - positive number of declared output elements
// lb: input: scalar - lower generator bound
// ub: input: scalar - upper generator bound
// rnd_seed: input: scalar - random sequence seed
// glb_rnd_offset: update: scalar - host offset updated according to the selected launch policy
// block_size: input: scalar - positive CUDA threads per block
// stream: input: scalar - CUDA stream ordering this operation
#define LAUNCH_RANDOM_BOUNDED_FLOAT2_KERNEL(kernel_name, d_output, count, lb, ub, rnd_seed, glb_rnd_offset, block_size, stream) \
do { \
    /* For bounded float2, we need to adjust the execution policy */ \
    /* Each thread processes 2 float2s to fully utilize curand4 */ \
    dim3 dim_block(block_size); \
    dim3 grid((count + block_size * 2 - 1) / (block_size * 2)); \
    \
    uint32_t fully_occupied_num_threads = get_max_occupied_threads(); \
    uint32_t fully_occupied_num_blocks = fully_occupied_num_threads / block_size; \
    grid.x = std::min(fully_occupied_num_blocks, grid.x); \
    \
    int stride = grid.x * block_size; \
    bool use_grid_stride = (count > stride * 2); \
    \
    if (use_grid_stride) { \
        /* Calculate rounded size for bounded float2 alignment */ \
        int rounded_size = ((count - 1) / (stride * 2) + 1) * stride * 2; \
        ull counter_offset = ((count - 1) / (stride * 2) + 1) * 4; /* 4 values per curand4 */ \
        \
        dispatch_random_stride(stride, [&](auto width) { \
            kernel_name<decltype(width)::value, 2><<<grid, dim_block, 0, stream>>>( \
                d_output, count, rounded_size, lb, ub, rnd_seed, glb_rnd_offset); \
        }); \
        CUDA_CHECK(cudaGetLastError()); \
        glb_rnd_offset += counter_offset; \
    } else { \
        /* Small dataset: use simple kernel */ \
        dim3 simple_grid((count + block_size - 1) / block_size); \
        kernel_name<<<simple_grid, dim_block, 0, stream>>>( \
            d_output, count, lb, ub, rnd_seed, glb_rnd_offset); \
        CUDA_CHECK(cudaGetLastError()); \
        glb_rnd_offset += count * 2; /* 2 values per float2 */ \
    } \
} while(0)
// ================================================================================
// Launch Function Implementations
// ================================================================================
// ================================================================================================================ //
// Launch function for uniform random number generation
//
// This function provides a high-level interface for generating uniform random
// numbers, automatically selecting the optimal kernel configuration.
// Enqueues random uniform values using the documented range and offset policy.
void launch_random_uniform_kernel(
    float* d_output,      // output: (count,) - device floats in [0, 1)
    int count,            // input: scalar - number of output elements of the declared type
    ull rnd_seed,         // input: scalar - random sequence seed
    ull& glb_rnd_offset,  // update: scalar - host offset advanced by the selected launch policy; see offset contract
    const int block_size, // input: scalar - positive CUDA threads per block
    cudaStream_t stream   // input: scalar - CUDA stream ordering this operation
)
{
    LAUNCH_RANDOM_KERNEL(random_uniform_kernel, d_output, count, rnd_seed, glb_rnd_offset, block_size, stream);
}
// ================================================================================================================ //
// Launch function for single float random number generation (alias for uniform)
//
// This function is an alias for launch_random_uniform_kernel, providing consistent
// naming convention alongside launch_random_float2_kernel.
// Generates float values in range [0, 1).
// Enqueues random float values using the documented range and offset policy.
void launch_random_float_kernel(
    float* d_output,      // output: (count,) - device floats in [0, 1)
    int count,            // input: scalar - number of output elements of the declared type
    ull rnd_seed,         // input: scalar - random sequence seed
    ull& glb_rnd_offset,  // update: scalar - host offset advanced by the selected launch policy; see offset contract
    const int block_size, // input: scalar - positive CUDA threads per block
    cudaStream_t stream   // input: scalar - CUDA stream ordering this operation
)
{
    // Delegate to uniform kernel - same underlying implementation
    LAUNCH_RANDOM_KERNEL(random_uniform_kernel, d_output, count, rnd_seed, glb_rnd_offset, block_size, stream);
}
// ================================================================================================================ //
// Enqueues random boolean values using the documented range and offset policy.
void launch_random_boolean_kernel(
    int* d_output,        // output: (count,) - device integer values 0 or 1
    int count,            // input: scalar - number of output elements of the declared type
    ull rnd_seed,         // input: scalar - random sequence seed
    ull& glb_rnd_offset,  // update: scalar - host offset advanced by the selected launch policy; see offset contract
    const int block_size, // input: scalar - positive CUDA threads per block
    cudaStream_t stream   // input: scalar - CUDA stream ordering this operation
)
{
    LAUNCH_RANDOM_KERNEL(random_boolean_kernel, d_output, count, rnd_seed, glb_rnd_offset, block_size, stream);
}
// ================================================================================================================ //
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
    const int* d_ub  // optional device upper bound, overrides ub
)
{
    LAUNCH_RANDOM_KERNEL(random_int_kernel, d_output, count, rnd_seed, glb_rnd_offset, block_size, stream, lb, ub, d_ub);
}
// ================================================================================================================ //
// Launch function for packed float2 random number generation
//
// This function provides optimal memory bandwidth usage by packing two random
// values into a single float2, reducing memory transactions by 50%
// Enqueues random float2 values using the documented range and offset policy.
void launch_random_float2_kernel(
    float2* d_output,     // output: (count,) - device float2 values with both components in [0, 1)
    int count,            // input: scalar - number of output elements of the declared type
    ull rnd_seed,         // input: scalar - random sequence seed
    ull& glb_rnd_offset,  // update: scalar - host offset advanced by the selected launch policy; see offset contract
    const int block_size, // input: scalar - positive CUDA threads per block
    cudaStream_t stream   // input: scalar - CUDA stream ordering this operation
)
{
    LAUNCH_RANDOM_FLOAT2_KERNEL(random_float2_kernel, d_output, count, rnd_seed, glb_rnd_offset, block_size, stream);
}
// ================================================================================================================ //
// Launch function for packed float4 random number generation
//
// This function provides maximum memory bandwidth efficiency by packing four random
// values into a single float4 (16 bytes). This is particularly useful for operations
// requiring multiple random values per work item, such as:
// - Polynomial mutation (decision + mu_x + mu_y + reserved)
// - Complex crossover operations
// - Monte Carlo simulations
//
// The implementation directly maps to curand_uniform4 for 100% hardware utilization.
//
// Memory layout: Each float4 contains {.x, .y, .z, .w} all in range [0, 1)
// Enqueues random float4 values using the documented range and offset policy.
void launch_random_float4_kernel(
    float4* d_output,     // output: (count,) - device float4 values with all components in [0, 1)
    int count,            // input: scalar - number of output elements of the declared type
    ull rnd_seed,         // input: scalar - random sequence seed
    ull& glb_rnd_offset,  // update: scalar - host offset advanced by the selected launch policy; see offset contract
    const int block_size, // input: scalar - positive CUDA threads per block
    cudaStream_t stream   // input: scalar - CUDA stream ordering this operation
)
{
    LAUNCH_RANDOM_FLOAT4_KERNEL(random_float4_kernel, d_output, count, rnd_seed, glb_rnd_offset, block_size, stream);
}
// ================================================================================================================ //
// Launch function for packed int2 random number generation
//
// This function provides optimal memory bandwidth usage by packing two random
// integer values into a single int2, reducing memory transactions by 50%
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
)
{
    LAUNCH_RANDOM_INT2_KERNEL(random_int2_kernel, d_output, count, lb, ub, rnd_seed, glb_rnd_offset, block_size, stream);
}

// ================================================================================================================ //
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
)
{
    LAUNCH_RANDOM_KERNEL(random_bounded_uniform_kernel, d_output, count,
                         rnd_seed, glb_rnd_offset, block_size, stream, lb, ub);
}
// ================================================================================================================ //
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
)
{
    LAUNCH_RANDOM_BOUNDED_FLOAT2_KERNEL(random_bounded_float2_kernel, d_output, count,
                                        lb, ub, rnd_seed, glb_rnd_offset, block_size, stream);
}


// ========================================================================================================================= //

// =============================================================================================== //
// SplitMix64-style counter mixing for uint32 generation
// Uses the same mixing constants as SplitMix64 for high-quality randomness
// =============================================================================================== //

// Mixes a counter and seed with SplitMix64-style operations and returns the low word.
// return: scalar - low 32 bits of the mixed counter
__device__ __forceinline__ unsigned int philox_uint32(
    ull counter, // input: scalar - counter combined with the seed
    ull rnd_seed // input: scalar - random sequence seed
) {
    // SplitMix64-style mixing - fast and statistically excellent
    ull z = counter ^ rnd_seed;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    z = z ^ (z >> 31);
    return static_cast<unsigned int>(z);
}

// Mixes a counter and seed with SplitMix64-style operations and returns both words.
// return: object - packed low and high 32-bit words
__device__ __forceinline__ uint2 philox_uint2(
    ull counter, // input: scalar - counter combined with the seed
    ull rnd_seed // input: scalar - random sequence seed
) {
    // Generate two uint32 values from one counter
    ull z = counter ^ rnd_seed;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    z = z ^ (z >> 31);

    // Split 64-bit result into two 32-bit values
    return make_uint2(
        static_cast<unsigned int>(z),
        static_cast<unsigned int>(z >> 32)
    );
}

// =============================================================================================== //
// Kernel: Generate uint32 random values
// =============================================================================================== //
// Generates random uint32 values using the documented range and offset policy.
__global__ void random_uint32_kernel(
    unsigned int* __restrict__ d_output, // output: (count,) - device unsigned 32-bit mixed counter words
    ull base_offset,                     // input: scalar - starting counter value
    ull rnd_seed,                        // input: scalar - random sequence seed
    int count                            // input: scalar - number of output elements of the declared type
)
{
    const int tidx = blockIdx.x * blockDim.x + threadIdx.x;
    if (tidx >= count) return;

    d_output[tidx] = philox_uint32(base_offset + tidx, rnd_seed);
}

// =============================================================================================== //
// Kernel: Generate uint2 random values (vectorized)
// =============================================================================================== //
// Generates random uint2 values using the documented range and offset policy.
__global__ void random_uint2_kernel(
    uint2* __restrict__ d_output, // output: (count,) - device low/high word pairs from mixed counters
    ull base_offset,              // input: scalar - starting counter value
    ull rnd_seed,                 // input: scalar - random sequence seed
    int count                     // input: scalar - number of output elements of the declared type
)
{
    const int tidx = blockIdx.x * blockDim.x + threadIdx.x;
    if (tidx >= count) return;

    // Each thread generates 2 uint32 values
    d_output[tidx] = philox_uint2(base_offset + tidx * 2ULL, rnd_seed);
}

// =============================================================================================== //
// Launcher: uint32 random values
// =============================================================================================== //
// Enqueues random uint32 values using the documented range and offset policy.
void launch_random_uint32_kernel(
    unsigned int* d_output, // output: (count,) - device unsigned 32-bit mixed counter words
    int count,              // input: scalar - number of output elements of the declared type
    ull rnd_seed,           // input: scalar - random sequence seed
    ull& glb_rnd_offset,    // update: scalar - host offset advanced by the selected launch policy; see offset contract
    const int block_size,   // input: scalar - positive CUDA threads per block
    cudaStream_t stream     // input: scalar - CUDA stream ordering this operation
)
{
    if (count <= 0) return;

    const ull base_offset = glb_rnd_offset;
    glb_rnd_offset += static_cast<ull>(count);

    const int grid_size = (count + block_size - 1) / block_size;
    random_uint32_kernel<<<grid_size, block_size, 0, stream>>>(d_output, base_offset, rnd_seed, count);
    CUDA_CHECK(cudaGetLastError());
}

// =============================================================================================== //
// Launcher: uint2 random values (vectorized)
// =============================================================================================== //
// Enqueues random uint2 values using the documented range and offset policy.
void launch_random_uint2_kernel(
    uint2* d_output,      // output: (count,) - device low/high word pairs from mixed counters
    int count,            // input: scalar - number of output elements of the declared type
    ull rnd_seed,         // input: scalar - random sequence seed
    ull& glb_rnd_offset,  // update: scalar - host offset advanced by the selected launch policy; see offset contract
    const int block_size, // input: scalar - positive CUDA threads per block
    cudaStream_t stream   // input: scalar - CUDA stream ordering this operation
)
{
    if (count <= 0) return;

    const ull base_offset = glb_rnd_offset;
    glb_rnd_offset += static_cast<ull>(count) * 2ULL;  // Each uint2 consumes 2 counters

    const int grid_size = (count + block_size - 1) / block_size;
    random_uint2_kernel<<<grid_size, block_size, 0, stream>>>(d_output, base_offset, rnd_seed, count);
    CUDA_CHECK(cudaGetLastError());
}
