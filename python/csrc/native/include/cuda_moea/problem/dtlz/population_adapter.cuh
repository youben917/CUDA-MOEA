#pragma once

#include "cuda_moea/core/cuda/cuda_globals.cuh"
#include "cuda_moea/core/cuda/cuda_manager.cuh"
#include "cuda_moea/problem/dtlz/population_adapter_base.cuh"

// ======================================================================================================================================================= //
//                                   PopData - Standard Test Population Data Implementation                                                                 //
// ======================================================================================================================================================= //
// Owns continuous decision and bound arrays with explicit stream-ordered allocation/release.
// Copies are deleted; moves null the source. Release a destination before move assignment.
// Default destruction does not free device memory. Selected/merged views may borrow bounds.
struct PopData : public IPopulationData {
    // =========================================================================
    // Device Pointers - Population Data (N individuals x D dimensions)
    // =========================================================================
    float* d_pop;       // (N, D) - device decision scalars, contiguous by individual
    float* d_bound;     // (2 * D,) - device interleaved lower/upper bounds; borrowed views must not free them

    // =========================================================================
    // Application-Specific Parameters
    // =========================================================================
    int D;              // scalar - decision variables per individual

    // =========================================================================
    // Constructors & Destructor
    // =========================================================================
    // Constructs population metadata or transfers device pointers on move; allocation and release remain explicit.
    __host__ PopData();
    // Constructs population metadata or transfers device pointers on move; allocation and release remain explicit.
    __host__ PopData(
        int _N,  // input: scalar - number of individuals; nonnegative for metadata and positive for initialization
        int _D   // input: scalar - decision variables per individual; positive for initialization
    );
    // Destroys metadata without freeing device allocations; call free before destruction.
    virtual ~PopData() = default;

    // =========================================================================
    // Copy/Move Semantics
    // =========================================================================
    // Constructs population metadata or transfers device pointers on move; allocation and release remain explicit.
    PopData(
        const PopData&  // input: object - source population; copying is prohibited to prevent duplicate device ownership
    ) = delete;
    // Transfers population ownership on move; release destination storage first because assignment does not free it.
    PopData& operator=(
        const PopData&  // input: object - source population; copying is prohibited to prevent duplicate device ownership
    ) = delete;
    // Constructs population metadata or transfers device pointers on move; allocation and release remain explicit.
    __host__ PopData(
        PopData&& other  // update: object - population whose pointers are transferred and reset; destination must already be released
    ) noexcept;
    // Transfers population ownership on move; release destination storage first because assignment does not free it.
    // return: object - this population after ownership transfer; copy assignment is deleted
    __host__ PopData& operator=(
        PopData&& other  // update: object - population whose pointers are transferred and reset; destination must already be released
    ) noexcept;

    // =========================================================================
    // IPopulationData Interface Implementation
    // =========================================================================
    // Returns the number of scalar decision variables per individual.
    // return: scalar - D decision variables per individual
    __host__ int get_dimension() const override { return D; }
    // Returns the scalar capacity required for the decision matrix.
    // return: scalar - N * D scalar elements
    __host__ size_t get_total_elements() const override {
        return static_cast<size_t>(N) * static_cast<size_t>(D);
    }

    // =========================================================================
    // Atomic Memory Operations
    // =========================================================================
    // Queues allocation of N * D device decision scalars; release any previous allocation first.
    __host__ void mallocfrompool_pop(
        cudaMemPool_t mempool,  // input: scalar - borrowed CUDA allocation pool; unused by generate_pop_init, which writes existing storage
        cudaStream_t stream     // input: scalar - CUDA stream ordering allocation, copies, random generation, or release
    ) override;
    // Queues release of decision storage if present and clears its pointer.
    __host__ void free_pop(
        cudaStream_t stream  // input: scalar - CUDA stream ordering allocation, copies, random generation, or release
    ) override;

    // Queues allocation of 2 * D device bound scalars; release any previous allocation first.
    __host__ void mallocfrompool_inst_attrs(
        cudaMemPool_t mempool,  // input: scalar - borrowed CUDA allocation pool; unused by generate_pop_init, which writes existing storage
        cudaStream_t stream     // input: scalar - CUDA stream ordering allocation, copies, random generation, or release
    ) override;
    // Queues release of bound storage if present and clears its pointer.
    __host__ void free_inst_attrs(
        cudaStream_t stream  // input: scalar - CUDA stream ordering allocation, copies, random generation, or release
    ) override;

protected:
    // Clears both device pointers without releasing their allocations.
    __host__ void reset_device_pointers();
    // Clears the decision pointer without releasing its allocation.
    __host__ void reset_pop_device_pointers();
    // Clears the bound pointer without releasing its allocation.
    __host__ void reset_inst_attrs_device_pointers();
};

// ======================================================================================================================================================= //
//                                   PopInitData - Population Initialization Data Container                                                                 //
// ======================================================================================================================================================= //
// Owns initialization bounds on the host and explicitly managed population allocations on device.
struct PopInitData : public PopData {
    // =========================================================================
    // Host-Side Initialization Data
    // =========================================================================
    std::vector<float> h_bound;   // (2 * D,) - owned host copy of interleaved lower/upper bounds

    // =========================================================================
    // Constructors
    // =========================================================================
    // Constructs initialization metadata with copied bounds, or transfers population and host bounds on move.
    __host__ PopInitData(
        int _N,                             // input: scalar - number of individuals; nonnegative for metadata and positive for initialization
        int _D,                             // input: scalar - decision variables per individual; positive for initialization
        const std::vector<float>& _h_bound  // input: (2 * D,) - host bounds copied as [lower_0, upper_0, ...]; size is asserted
    );
    // Destroys host bounds and metadata without freeing device allocations; call free first.
    virtual ~PopInitData() = default;

    // =========================================================================
    // Copy/Move Semantics
    // =========================================================================
    // Constructs initialization metadata with copied bounds, or transfers population and host bounds on move.
    PopInitData(
        const PopInitData&  // input: object - source population; copying is prohibited to prevent duplicate device ownership
    ) = delete;
    // Transfers population ownership on move; release destination storage first because assignment does not free it.
    PopInitData& operator=(
        const PopInitData&  // input: object - source population; copying is prohibited to prevent duplicate device ownership
    ) = delete;
    // Constructs initialization metadata with copied bounds, or transfers population and host bounds on move.
    __host__ PopInitData(
        PopInitData&& other  // update: object - population whose pointers are transferred and reset; destination must already be released
    ) noexcept;
    // Transfers population ownership on move; release destination storage first because assignment does not free it.
    // return: object - this population after ownership transfer; copy assignment is deleted
    __host__ PopInitData& operator=(
        PopInitData&& other  // update: object - population whose pointers are transferred and reset; destination must already be released
    ) noexcept;

    // =========================================================================
    // Factory Method
    // =========================================================================
    // Allocates and initializes a move-only population; the caller must explicitly free its device storage.
    // return: object - population owning queued device allocations and copied host bounds
    __host__ static PopInitData create_and_initialize(
        ull                        rnd_seed,              // input: scalar - cuRAND seed for deterministic sampling under the same launch policy
        ull&                       glb_rnd_offset,        // update: scalar - cuRAND offset advanced by the selected random-kernel launch policy
        int                        N,                     // input: scalar - individuals to initialize; storage must hold N * D scalars
        int                        D,                     // input: scalar - positive decision-variable count
        const std::vector<float>&  h_bound,               // input: (2 * D,) - host bounds copied into the result; ordered lower/upper pair per variable
        cudaMemPool_t              mempool,               // input: scalar - borrowed CUDA allocation pool; unused by generate_pop_init, which writes existing storage
        cudaStream_t               stream,                // input: scalar - CUDA stream ordering allocation, copies, random generation, or release
        bool                       enable_h_save = false  // input: scalar - whether decision and bound snapshots are copied to host and written
    );

    // =========================================================================
    // Memory Management - Override with H2D Transfer
    // =========================================================================
    // Allocates decisions and bounds and queues the host-to-device bound copy; host bounds must survive the copy.
    __host__ void mallocfrompool(
        cudaMemPool_t mempool,  // input: scalar - borrowed CUDA allocation pool; unused by generate_pop_init, which writes existing storage
        cudaStream_t stream     // input: scalar - CUDA stream ordering allocation, copies, random generation, or release
    ) override;
    // Dispatches the base release hooks to free decision and bound allocations on the supplied stream.
    __host__ void free(
        cudaStream_t stream  // input: scalar - CUDA stream ordering allocation, copies, random generation, or release
    ) override;
};

// ======================================================================================================================================================= //
//                                              Population Initialization API                                                                               //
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
);
