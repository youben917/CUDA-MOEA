#include "cuda_moea/problem/dtlz/population_adapter.cuh"
#include "cuda_moea/core/cuda/cuda_random.cuh"

#include <algorithm>
#include <climits>
#include <stdexcept>

// ======================================================================================================================================================= //
//                                              PopData Implementation                                                                                       //
// ======================================================================================================================================================= //
// Constructs population metadata or transfers device pointers on move; allocation and release remain explicit.
__host__ PopData::PopData()
    : IPopulationData(), d_pop(nullptr), d_bound(nullptr), D(0)
{
}

// Constructs population metadata or transfers device pointers on move; allocation and release remain explicit.
__host__ PopData::PopData(
    int _N,  // input: scalar - number of individuals; nonnegative for metadata and positive for initialization
    int _D   // input: scalar - decision variables per individual; positive for initialization
)
    : IPopulationData(_N), d_pop(nullptr), d_bound(nullptr), D(_D)
{
}

// Constructs population metadata or transfers device pointers on move; allocation and release remain explicit.
__host__ PopData::PopData(
    PopData&& other  // update: object - population whose pointers are transferred and reset; destination must already be released
) noexcept
    : IPopulationData(std::move(other))
    , d_pop(other.d_pop), d_bound(other.d_bound), D(other.D)
{
    other.d_pop   = nullptr;
    other.d_bound = nullptr;
    other.D       = 0;
}

// Transfers population ownership on move; release destination storage first because assignment does not free it.
// return: object - this population after ownership transfer; copy assignment is deleted
__host__ PopData& PopData::operator=(
    PopData&& other  // update: object - population whose pointers are transferred and reset; destination must already be released
) noexcept
{
    if (this != &other) {
        IPopulationData::operator=(std::move(other));
        d_pop   = other.d_pop;
        d_bound = other.d_bound;
        D       = other.D;
        other.d_pop   = nullptr;
        other.d_bound = nullptr;
        other.D       = 0;
    }
    return *this;
}

// =========================================================================
// Memory Management - Atomic Operations
// =========================================================================
// Queues allocation of N * D device decision scalars; release any previous allocation first.
__host__ void PopData::mallocfrompool_pop(
    cudaMemPool_t mempool,  // input: scalar - borrowed CUDA allocation pool; unused by generate_pop_init, which writes existing storage
    cudaStream_t stream     // input: scalar - CUDA stream ordering allocation, copies, random generation, or release
)
{
    const size_t pop_bytes = static_cast<size_t>(N) * D * FLOAT_SIZE;
    CUDA_CHECK(cudaMallocFromPoolAsync(&d_pop, pop_bytes, mempool, stream));
}

// Queues allocation of 2 * D device bound scalars; release any previous allocation first.
__host__ void PopData::mallocfrompool_inst_attrs(
    cudaMemPool_t mempool,  // input: scalar - borrowed CUDA allocation pool; unused by generate_pop_init, which writes existing storage
    cudaStream_t stream     // input: scalar - CUDA stream ordering allocation, copies, random generation, or release
)
{
    const size_t bound_bytes = static_cast<size_t>(2) * D * FLOAT_SIZE;
    CUDA_CHECK(cudaMallocFromPoolAsync(&d_bound, bound_bytes, mempool, stream));
}

// Queues release of decision storage if present and clears its pointer.
__host__ void PopData::free_pop(
    cudaStream_t stream  // input: scalar - CUDA stream ordering allocation, copies, random generation, or release
)
{
    if (d_pop) CUDA_CHECK(cudaFreeAsync(d_pop, stream));
    reset_pop_device_pointers();
}

// Queues release of bound storage if present and clears its pointer.
__host__ void PopData::free_inst_attrs(
    cudaStream_t stream  // input: scalar - CUDA stream ordering allocation, copies, random generation, or release
)
{
    if (d_bound) CUDA_CHECK(cudaFreeAsync(d_bound, stream));
    reset_inst_attrs_device_pointers();
}

// Clears both device pointers without releasing their allocations.
__host__ void PopData::reset_device_pointers()
{
    d_pop   = nullptr;
    d_bound = nullptr;
}

// Clears the decision pointer without releasing its allocation.
__host__ void PopData::reset_pop_device_pointers()
{
    d_pop = nullptr;
}

// Clears the bound pointer without releasing its allocation.
__host__ void PopData::reset_inst_attrs_device_pointers()
{
    d_bound = nullptr;
}

// ======================================================================================================================================================= //
//                                            PopInitData Implementation                                                                                     //
// ======================================================================================================================================================= //
// Constructs initialization metadata with copied bounds, or transfers population and host bounds on move.
__host__ PopInitData::PopInitData(
    int _N,                             // input: scalar - number of individuals; nonnegative for metadata and positive for initialization
    int _D,                             // input: scalar - decision variables per individual; positive for initialization
    const std::vector<float>& _h_bound  // input: (2 * D,) - host bounds copied as [lower_0, upper_0, ...]; size is asserted
)
    : PopData(_N, _D), h_bound(_h_bound)
{
    assert(static_cast<int>(h_bound.size()) == 2 * D);
}

// Constructs initialization metadata with copied bounds, or transfers population and host bounds on move.
__host__ PopInitData::PopInitData(
    PopInitData&& other  // update: object - population whose pointers are transferred and reset; destination must already be released
) noexcept
    : PopData(std::move(other)), h_bound(std::move(other.h_bound))
{
}

// Transfers population ownership on move; release destination storage first because assignment does not free it.
// return: object - this population after ownership transfer; copy assignment is deleted
__host__ PopInitData& PopInitData::operator=(
    PopInitData&& other  // update: object - population whose pointers are transferred and reset; destination must already be released
) noexcept
{
    if (this != &other) {
        PopData::operator=(std::move(other));
        h_bound = std::move(other.h_bound);
    }
    return *this;
}

// Allocates decisions and bounds and queues the host-to-device bound copy; host bounds must survive the copy.
__host__ void PopInitData::mallocfrompool(
    cudaMemPool_t mempool,  // input: scalar - borrowed CUDA allocation pool; unused by generate_pop_init, which writes existing storage
    cudaStream_t stream     // input: scalar - CUDA stream ordering allocation, copies, random generation, or release
)
{
    mallocfrompool_pop(mempool, stream);
    mallocfrompool_inst_attrs(mempool, stream);

    // H2D transfer of bounds
    CUDA_CHECK(cudaMemcpyAsync(
        d_bound, h_bound.data(),
        static_cast<size_t>(2) * D * FLOAT_SIZE,
        cudaMemcpyHostToDevice, stream));
}

// Dispatches the base release hooks to free decision and bound allocations on the supplied stream.
__host__ void PopInitData::free(
    cudaStream_t stream  // input: scalar - CUDA stream ordering allocation, copies, random generation, or release
)
{
    IPopulationData::free(stream);
}

// =========================================================================
// Factory Method
// =========================================================================
// Allocates and initializes a move-only population; the caller must explicitly free its device storage.
// return: object - population owning queued device allocations and copied host bounds
__host__ PopInitData PopInitData::create_and_initialize(
    ull                        rnd_seed,        // input: scalar - cuRAND seed for deterministic sampling under the same launch policy
    ull&                       glb_rnd_offset,  // update: scalar - cuRAND offset advanced by the selected random-kernel launch policy
    int                        N,               // input: scalar - individuals to initialize; storage must hold N * D scalars
    int                        D,               // input: scalar - positive decision-variable count
    const std::vector<float>&  h_bound,         // input: (2 * D,) - host bounds copied into the result; ordered lower/upper pair per variable
    cudaMemPool_t              mempool,         // input: scalar - borrowed CUDA allocation pool; unused by generate_pop_init, which writes existing storage
    cudaStream_t               stream,          // input: scalar - CUDA stream ordering allocation, copies, random generation, or release
    bool                       enable_h_save    // input: scalar - whether decision and bound snapshots are copied to host and written
)
{
    PopInitData pop_init(N, D, h_bound);
    pop_init.mallocfrompool(mempool, stream);
    generate_pop_init(rnd_seed, glb_rnd_offset, pop_init, N, mempool, stream, enable_h_save);
    return pop_init;
}

// ======================================================================================================================================================= //
//                                              Population Initialization                                                                                    //
// ======================================================================================================================================================= //
// Fills existing decision storage with random samples; heterogeneous bounds currently leave samples in [0, 1).
void generate_pop_init(
    ull                       rnd_seed,        // input: scalar - cuRAND seed for deterministic sampling under the same launch policy
    ull&                      glb_rnd_offset,  // update: scalar - cuRAND offset advanced by the selected random-kernel launch policy
    PopInitData&              d_pop_init,      // update: object - allocated population; host bounds are read and device decisions overwritten
    int                       N,               // input: scalar - individuals to initialize; storage must hold N * D scalars
    cudaMemPool_t             mempool,         // input: scalar - borrowed CUDA allocation pool; unused by generate_pop_init, which writes existing storage
    cudaStream_t              stream,          // input: scalar - CUDA stream ordering allocation, copies, random generation, or release
    const bool                enable_h_save    // input: scalar - whether decision and bound snapshots are copied to host and written
)
{
    const int D = d_pop_init.D;
    const size_t tot_genes = size_t(N) * D;

    // Check whether all variables share the first finite, ordered bound pair.
    bool uniform_bounds = true;
    float lb0 = d_pop_init.h_bound[0];
    float ub0 = d_pop_init.h_bound[1];
    for (int i = 1; i < D; ++i) {
        if (d_pop_init.h_bound[2*i] != lb0 || d_pop_init.h_bound[2*i+1] != ub0) {
            uniform_bounds = false;
            break;
        }
    }

    constexpr int BLK_SIZE = 256;

    // Split only at full groups of four Philox planes. A chunk advances
    // every subsequence by exactly the draws consumed by the original loop.
    // Both the rounded length and the final increment must fit in int.
    size_t limit = size_t{1} << 30;
    if (tot_genes > limit) {
        const int stride = packed_float2_stride(INT_MAX, BLK_SIZE);
        if (!stride) throw std::invalid_argument("unsupported large-population RNG stride");
        limit -= limit % (4 * stride);
    }
    for (size_t begin = 0; begin < tot_genes; begin += limit) {
        const int count = int(std::min(limit, tot_genes - begin));
        if (uniform_bounds) {
            launch_random_bounded_uniform_kernel(d_pop_init.d_pop + begin, count, lb0, ub0,
                                                 rnd_seed, glb_rnd_offset, BLK_SIZE, stream);
        } else {
            // Heterogeneous-bound initialization retains its existing [0, 1) contract.
            launch_random_uniform_kernel(d_pop_init.d_pop + begin, count, rnd_seed, glb_rnd_offset, BLK_SIZE, stream);
        }
    }

    saveDeviceArrayToBin<float>("h_pop_init", d_pop_init.d_pop, tot_genes, enable_h_save);
    saveDeviceArrayToBin<float>("h_bound_init", d_pop_init.d_bound, 2 * D, enable_h_save);
}
