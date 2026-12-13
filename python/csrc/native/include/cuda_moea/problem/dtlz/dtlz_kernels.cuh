#pragma once

#include <algorithm>

#include "cuda_moea/core/cuda/cuda_manager.cuh"
#include "cuda_moea/problem/dtlz/evaluation_workspace.cuh"
#include "cuda_moea/problem/dtlz/population_adapter.cuh"

// Checks DTLZ dimensions and any problem-specific objective-count constraints.
// Throws std::invalid_argument when the dimensions are unsupported.
void validate_mop_dimensions(
    MOPType problem,  // input: scalar - selected benchmark problem
    int D,            // input: scalar - decision-variable count
    int M             // input: scalar - objective count
);

// ======================================================================================================================================================= //
//                                              DTLZ Compute Functions                                                                                       //
// ======================================================================================================================================================= //

// Unconstrained DTLZ
// Queues DTLZ1 objectives and their transpose.
void compute_dtlz1(
    float* d_pop,            // input: (N, D) - contiguous device decisions by individual; never rebound or modified
    float* d_fit_trans,      // output: (N, M) - contiguous device objectives by individual; caller-owned workspace
    float* d_fit,            // output: (M, N) - contiguous objective-major device values; physical row stride N
    int N,                   // input: scalar - individual count and physical objective-row stride; positive for kernel launches
    int D,                   // input: scalar - decision-variable count; D >= M for DTLZ, D = 7 for CSDP
    int M,                   // input: scalar - objective count; CSDP requires 3
    cudaStream_t fit_stream  // input: scalar - CUDA stream ordering objective, transpose, and optional CV kernels
);
// Queues DTLZ2 objectives and their transpose.
void compute_dtlz2(
    float* d_pop,            // input: (N, D) - contiguous device decisions by individual; never rebound or modified
    float* d_fit_trans,      // output: (N, M) - contiguous device objectives by individual; caller-owned workspace
    float* d_fit,            // output: (M, N) - contiguous objective-major device values; physical row stride N
    int N,                   // input: scalar - individual count and physical objective-row stride; positive for kernel launches
    int D,                   // input: scalar - decision-variable count; D >= M for DTLZ, D = 7 for CSDP
    int M,                   // input: scalar - objective count; CSDP requires 3
    cudaStream_t fit_stream  // input: scalar - CUDA stream ordering objective, transpose, and optional CV kernels
);
// Queues DTLZ3 objectives and their transpose.
void compute_dtlz3(
    float* d_pop,            // input: (N, D) - contiguous device decisions by individual; never rebound or modified
    float* d_fit_trans,      // output: (N, M) - contiguous device objectives by individual; caller-owned workspace
    float* d_fit,            // output: (M, N) - contiguous objective-major device values; physical row stride N
    int N,                   // input: scalar - individual count and physical objective-row stride; positive for kernel launches
    int D,                   // input: scalar - decision-variable count; D >= M for DTLZ, D = 7 for CSDP
    int M,                   // input: scalar - objective count; CSDP requires 3
    cudaStream_t fit_stream  // input: scalar - CUDA stream ordering objective, transpose, and optional CV kernels
);
// Queues DTLZ4 objectives and their transpose.
void compute_dtlz4(
    float* d_pop,            // input: (N, D) - contiguous device decisions by individual; never rebound or modified
    float* d_fit_trans,      // output: (N, M) - contiguous device objectives by individual; caller-owned workspace
    float* d_fit,            // output: (M, N) - contiguous objective-major device values; physical row stride N
    int N,                   // input: scalar - individual count and physical objective-row stride; positive for kernel launches
    int D,                   // input: scalar - decision-variable count; D >= M for DTLZ, D = 7 for CSDP
    int M,                   // input: scalar - objective count; CSDP requires 3
    cudaStream_t fit_stream  // input: scalar - CUDA stream ordering objective, transpose, and optional CV kernels
);
// Queues DTLZ5 objectives and their transpose.
void compute_dtlz5(
    float* d_pop,            // input: (N, D) - contiguous device decisions by individual; never rebound or modified
    float* d_fit_trans,      // output: (N, M) - contiguous device objectives by individual; caller-owned workspace
    float* d_fit,            // output: (M, N) - contiguous objective-major device values; physical row stride N
    int N,                   // input: scalar - individual count and physical objective-row stride; positive for kernel launches
    int D,                   // input: scalar - decision-variable count; D >= M for DTLZ, D = 7 for CSDP
    int M,                   // input: scalar - objective count; CSDP requires 3
    cudaStream_t fit_stream  // input: scalar - CUDA stream ordering objective, transpose, and optional CV kernels
);
// Queues DTLZ6 objectives and their transpose.
void compute_dtlz6(
    float* d_pop,            // input: (N, D) - contiguous device decisions by individual; never rebound or modified
    float* d_fit_trans,      // output: (N, M) - contiguous device objectives by individual; caller-owned workspace
    float* d_fit,            // output: (M, N) - contiguous objective-major device values; physical row stride N
    int N,                   // input: scalar - individual count and physical objective-row stride; positive for kernel launches
    int D,                   // input: scalar - decision-variable count; D >= M for DTLZ, D = 7 for CSDP
    int M,                   // input: scalar - objective count; CSDP requires 3
    cudaStream_t fit_stream  // input: scalar - CUDA stream ordering objective, transpose, and optional CV kernels
);
// Queues DTLZ7 objectives and their transpose.
void compute_dtlz7(
    float* d_pop,            // input: (N, D) - contiguous device decisions by individual; never rebound or modified
    float* d_fit_trans,      // output: (N, M) - contiguous device objectives by individual; caller-owned workspace
    float* d_fit,            // output: (M, N) - contiguous objective-major device values; physical row stride N
    int N,                   // input: scalar - individual count and physical objective-row stride; positive for kernel launches
    int D,                   // input: scalar - decision-variable count; D >= M for DTLZ, D = 7 for CSDP
    int M,                   // input: scalar - objective count; CSDP requires 3
    cudaStream_t fit_stream  // input: scalar - CUDA stream ordering objective, transpose, and optional CV kernels
);

// Constrained DTLZ
// Queues C1-DTLZ1 objectives and their transpose followed by raw constraint violation.
void compute_c1_dtlz1(
    float* d_pop,            // input: (N, D) - contiguous device decisions by individual; never rebound or modified
    float* d_fit_trans,      // output: (N, M) - contiguous device objectives by individual; caller-owned workspace
    float* d_fit,            // output: (M, N) - contiguous objective-major device values; physical row stride N
    float* d_cv,             // output: (N,) - device nonnegative constraint violation; zero denotes feasibility
    int N,                   // input: scalar - individual count and physical objective-row stride; positive for kernel launches
    int D,                   // input: scalar - decision-variable count; D >= M for DTLZ, D = 7 for CSDP
    int M,                   // input: scalar - objective count; CSDP requires 3
    cudaStream_t fit_stream  // input: scalar - CUDA stream ordering objective, transpose, and optional CV kernels
);
// Queues C1-DTLZ3 objectives and their transpose followed by raw constraint violation.
void compute_c1_dtlz3(
    float* d_pop,            // input: (N, D) - contiguous device decisions by individual; never rebound or modified
    float* d_fit_trans,      // output: (N, M) - contiguous device objectives by individual; caller-owned workspace
    float* d_fit,            // output: (M, N) - contiguous objective-major device values; physical row stride N
    float* d_cv,             // output: (N,) - device nonnegative constraint violation; zero denotes feasibility
    int N,                   // input: scalar - individual count and physical objective-row stride; positive for kernel launches
    int D,                   // input: scalar - decision-variable count; D >= M for DTLZ, D = 7 for CSDP
    int M,                   // input: scalar - objective count; CSDP requires 3
    cudaStream_t fit_stream  // input: scalar - CUDA stream ordering objective, transpose, and optional CV kernels
);
// Queues C2-DTLZ2 objectives and their transpose followed by raw constraint violation.
void compute_c2_dtlz2(
    float* d_pop,            // input: (N, D) - contiguous device decisions by individual; never rebound or modified
    float* d_fit_trans,      // output: (N, M) - contiguous device objectives by individual; caller-owned workspace
    float* d_fit,            // output: (M, N) - contiguous objective-major device values; physical row stride N
    float* d_cv,             // output: (N,) - device nonnegative constraint violation; zero denotes feasibility
    int N,                   // input: scalar - individual count and physical objective-row stride; positive for kernel launches
    int D,                   // input: scalar - decision-variable count; D >= M for DTLZ, D = 7 for CSDP
    int M,                   // input: scalar - objective count; CSDP requires 3
    cudaStream_t fit_stream  // input: scalar - CUDA stream ordering objective, transpose, and optional CV kernels
);
// Queues C2-CONVEX-DTLZ2 objectives and their transpose followed by raw constraint violation.
void compute_c2_convex_dtlz2(
    float* d_pop,            // input: (N, D) - contiguous device decisions by individual; never rebound or modified
    float* d_fit_trans,      // output: (N, M) - contiguous device objectives by individual; caller-owned workspace
    float* d_fit,            // output: (M, N) - contiguous objective-major device values; physical row stride N
    float* d_cv,             // output: (N,) - device nonnegative constraint violation; zero denotes feasibility
    int N,                   // input: scalar - individual count and physical objective-row stride; positive for kernel launches
    int D,                   // input: scalar - decision-variable count; D >= M for DTLZ, D = 7 for CSDP
    int M,                   // input: scalar - objective count; CSDP requires 3
    cudaStream_t fit_stream  // input: scalar - CUDA stream ordering objective, transpose, and optional CV kernels
);
// Queues C3-DTLZ1 objectives and their transpose followed by raw constraint violation.
void compute_c3_dtlz1(
    float* d_pop,            // input: (N, D) - contiguous device decisions by individual; never rebound or modified
    float* d_fit_trans,      // output: (N, M) - contiguous device objectives by individual; caller-owned workspace
    float* d_fit,            // output: (M, N) - contiguous objective-major device values; physical row stride N
    float* d_cv,             // output: (N,) - device nonnegative constraint violation; zero denotes feasibility
    int N,                   // input: scalar - individual count and physical objective-row stride; positive for kernel launches
    int D,                   // input: scalar - decision-variable count; D >= M for DTLZ, D = 7 for CSDP
    int M,                   // input: scalar - objective count; CSDP requires 3
    cudaStream_t fit_stream  // input: scalar - CUDA stream ordering objective, transpose, and optional CV kernels
);
// Queues C3-DTLZ4 objectives and their transpose followed by raw constraint violation.
void compute_c3_dtlz4(
    float* d_pop,            // input: (N, D) - contiguous device decisions by individual; never rebound or modified
    float* d_fit_trans,      // output: (N, M) - contiguous device objectives by individual; caller-owned workspace
    float* d_fit,            // output: (M, N) - contiguous objective-major device values; physical row stride N
    float* d_cv,             // output: (N,) - device nonnegative constraint violation; zero denotes feasibility
    int N,                   // input: scalar - individual count and physical objective-row stride; positive for kernel launches
    int D,                   // input: scalar - decision-variable count; D >= M for DTLZ, D = 7 for CSDP
    int M,                   // input: scalar - objective count; CSDP requires 3
    cudaStream_t fit_stream  // input: scalar - CUDA stream ordering objective, transpose, and optional CV kernels
);
// Queues CSDP objectives and their transpose followed by raw constraint violation.
void compute_csdp(
    float* d_pop,            // input: (N, 7) - contiguous device CSDP decisions; physical stride is seven
    float* d_fit_trans,      // output: (N, 3) - contiguous device CSDP objectives; M must be three in the wrapper
    float* d_fit,            // output: (M, N) - contiguous objective-major device values; physical row stride N
    float* d_cv,             // output: (N,) - device nonnegative constraint violation; zero denotes feasibility
    int N,                   // input: scalar - individual count and physical objective-row stride; positive for kernel launches
    int D,                   // input: scalar - decision-variable count; D >= M for DTLZ, D = 7 for CSDP
    int M,                   // input: scalar - objective count; CSDP requires 3
    cudaStream_t fit_stream  // input: scalar - CUDA stream ordering objective, transpose, and optional CV kernels
);

// ======================================================================================================================================================= //
//                                              MOEAStdTestEvaluator                                                                                         //
// ======================================================================================================================================================= //
#include "cuda_moea/problem/dtlz/evaluator_adapter_base.cuh"

// Evaluates borrowed populations with borrowed auxiliary storage and delayed constraint activation.
// All device arrays and stream/event handles must survive queued work; dimensions must agree.
struct MOEAStdTestEvaluator : public IMOPEvaluator {
    // Configures the progress fraction at which constraint violation begins to contribute.
    struct Config {
        float cv_activation_ratio = 0.0f; // scalar - activation fraction clamped to [0, 1]; zero means immediate
    };

    MOPAuxData& d_auxdata;  // object - borrowed problem metadata and transpose workspace
    int M, N;  // scalar - objective count and evaluation population/row stride
    bool enable_h_save;  // scalar - enables host binary snapshots of evaluation outputs
    float cv_activation_ratio;  // scalar - clamped activation progress threshold
    int n_iter_ = -1;  // scalar - current zero-based evaluation index; -1 is initialization
    int N_iter_ = 0;  // scalar - generation budget used as the progress denominator
    int last_prepared_target_iter_ = -2;  // scalar - last refreshed generation, preventing duplicate preparation

    // Borrows auxiliary storage and configures objective dimensions, snapshots, and the clamped CV activation ratio.
    MOEAStdTestEvaluator(
        MOPAuxData& auxdata,  // input: object - borrowed metadata and transpose storage; must outlive this evaluator
        int _M,               // input: scalar - objective count stored by this object
        int _N,               // input: scalar - individual count stored by this object
        bool save,            // input: scalar - whether evaluation writes host snapshots
        Config cfg            // input: object - CV activation configuration; ratio is clamped to [0, 1]
    )
        : d_auxdata(auxdata)
        , M(_M)
        , N(_N)
        , enable_h_save(save)
        , cv_activation_ratio(std::clamp(cfg.cv_activation_ratio, 0.0f, 1.0f)) {}
    // Borrows auxiliary storage and configures objective dimensions, snapshots, and the clamped CV activation ratio.
    MOEAStdTestEvaluator(
        MOPAuxData& auxdata,  // input: object - borrowed metadata and transpose storage; must outlive this evaluator
        int _M,               // input: scalar - objective count stored by this object
        int _N,               // input: scalar - individual count stored by this object
        bool save             // input: scalar - whether evaluation writes host snapshots
    )
        : MOEAStdTestEvaluator(auxdata, _M, _N, save, Config{}) {}

    using IMOPEvaluator::prepare_parent_cv;

    // Evaluates objectives and raw CV on fcal_stream, masks inactive CV, and orders exec_stream after completion.
    void evaluate(
        cudaStreamSync,  // input: object - borrowed execution/evaluation streams and synchronization events
        const PopData&,  // input: object - borrowed population with contiguous device decisions (N, D)
        float*,          // output: (N,) - device CV; zero for unconstrained problems or inactive CV iterations
        float*           // output: (M, N) - objective-major device values; physical row stride N
    ) override;
    // Stores the current evaluation index and total iteration budget for delayed CV activation.
    void set_iteration_context(
        int n_iter,  // input: scalar - zero-based evaluation index; negative denotes initialization
        int N_iter   // input: scalar - total generation count; nonpositive disables positive-ratio activation
    ) override;
    // Refreshes parent CV once at an activation transition and orders execution after that refresh.
    // return: scalar - true only when a parent CV refresh was queued
    bool prepare_parent_cv(
        cudaStreamSync,   // input: object - borrowed execution/evaluation streams and synchronization events
        const PopData&,   // input: object - borrowed parent decisions; first K = min(n_active, N) individuals are read
        const float*,     // input: (M, K) - existing objective-major device values; physical row stride K = min(n_active, N)
        float*,           // update: (K,) - device CV for K = min(n_active, N); unchanged when the refresh is skipped
        int target_iter,  // input: scalar - zero-based generation whose parent CV is being prepared
        int n_active      // input: scalar - active parent count; effective count K = min(n_active, N), positive to refresh
    ) override;

    // Tests one-based progress against the ratio; nonpositive ratios activate even before iteration zero.
    // return: scalar - whether CV contributes at this evaluation index
    bool is_cv_active(
        int eval_iter  // input: scalar - zero-based evaluation index; negative denotes initialization
    ) const;
    // Detects a CV activation transition within the configured iteration range.
    // return: scalar - whether activation differs from the preceding evaluation
    bool is_cv_activation_switch_node(
        int target_iter  // input: scalar - zero-based generation whose parent CV is being prepared
    ) const;
};
