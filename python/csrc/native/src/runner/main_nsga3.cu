#include "runner/run_trace.cuh"
#include "cuda_moea/problem/dtlz/dtlz_kernels.cuh"
#include "runner/nsga3/cuda_nsga3.cuh"
#include "cuda_moea/selection/nsga3/kernels/non_dominated_sort.cuh"
#include "runner/nsga3/cuda_population_shape.cuh"
#include "runner/nsga3/cuda_offspring_replay.cuh"
#include "cuda_moea/core/cuda/cuda_random.cuh"

#include <charconv>

#include <algorithm>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

// Stores command-line benchmark settings.
struct CliConfig {
    ull rnd_seed = 2887ULL;  // scalar - deterministic benchmark random seed
    int N = 16384;  // scalar - requested NSGA-III population capacity; kernels require even N
    int M = 3;  // scalar - objective count; must satisfy the selected problem kernel constraints
    int D = 500;  // scalar - scalar decisions per individual; CSDP requires seven
    int N_iter = 4001;  // scalar - positive generation budget
    int N_prt = 1000;  // scalar - positive progress-print interval
    MOPType problem = DTLZ1;  // scalar - case-sensitive parsed benchmark selector
    bool low_memory = false;  // force evaluation in row batches and rebuild selected child columns
    bool print_time = true;  // scalar - compatibility timing flag; final summary remains unconditional
    bool enable_h_save = false;  // scalar - enables host binary snapshots; false by default
    bool enable_snapshot = false;  // scalar - compatibility snapshot option without a separate capture path
    nsga3::SortMode sort_mode = nsga3::default_sort_mode;
    cuda_moea::RunConfig run_cfg{};  // object - delayed CV activation settings
};

// Parses a case-sensitive supported problem name; throws invalid_argument for unknown names.
// return: scalar - implemented problem selector
MOPType parse_problem(
    const std::string& name  // input: object - case-sensitive benchmark problem name
) {
    if (name == "DTLZ1") return DTLZ1;
    if (name == "DTLZ2") return DTLZ2;
    if (name == "DTLZ3") return DTLZ3;
    if (name == "DTLZ4") return DTLZ4;
    if (name == "DTLZ5") return DTLZ5;
    if (name == "DTLZ6") return DTLZ6;
    if (name == "DTLZ7") return DTLZ7;
    if (name == "CONVEX_DTLZ2") return CONVEX_DTLZ2;
    if (name == "C1_DTLZ1") return C1_DTLZ1;
    if (name == "C1_DTLZ3") return C1_DTLZ3;
    if (name == "C2_DTLZ2") return C2_DTLZ2;
    if (name == "C2_CONVEX_DTLZ2") return C2_CONVEX_DTLZ2;
    if (name == "C3_DTLZ1") return C3_DTLZ1;
    if (name == "C3_DTLZ4") return C3_DTLZ4;
    if (name == "CSDP") return CSDP;
    throw std::invalid_argument("unknown --problem: " + name);
}

// Parses benchmark options and validates problem dimensions and iteration counts.
// return: object - parsed benchmark settings
CliConfig parse_cli(
    int argc,    // input: scalar - number of command-line entries including the executable name
    char** argv  // input: (argc,) - borrowed argument strings; argv[0] is the executable name
) {
    CliConfig cfg{};
    // An explicit CLI choice takes precedence over queue diagnostics.
    if (ndsort_propagation_requested()) cfg.sort_mode = nsga3::SortMode::Legacy;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        // Consumes the next argument or throws; return: borrowed argv string.
        auto require_value = [&](
            const char* opt  // input: object - option name used in a missing-value error
        ) -> const char* {
            if (i + 1 >= argc) {
                throw std::invalid_argument(std::string("missing value for ") + opt);
            }
            return argv[++i];
        };

        auto integer = [&](const char* option) {
            const std::string text = require_value(option);
            int value = 0;
            const auto end = text.data() + text.size();
            const auto parsed = std::from_chars(text.data(), end, value);
            if (parsed.ec != std::errc{} || parsed.ptr != end)
                throw std::invalid_argument(std::string("invalid integer for ") + option + ": " + text);
            return value;
        };
        if (arg == "--N") {
            cfg.N = integer("--N");
        } else if (arg == "--M") {
            cfg.M = integer("--M");
        } else if (arg == "--D") {
            cfg.D = integer("--D");
        } else if (arg == "--N_iter") {
            cfg.N_iter = integer("--N_iter");
        } else if (arg == "--N_prt") {
            cfg.N_prt = integer("--N_prt");
        } else if (arg == "--output") {
            runner::set_output(require_value("--output"));
        } else if (arg == "--seed") {
            const int seed = integer("--seed");
            if (seed < 0) throw std::invalid_argument("--seed must be nonnegative");
            cfg.rnd_seed = static_cast<ull>(seed);
        } else if (arg == "--problem") {
            cfg.problem = parse_problem(require_value("--problem"));
        } else if (arg == "--cv-activation-ratio") {
            cfg.run_cfg.cv_activation_ratio = std::clamp(
                std::strtof(require_value("--cv-activation-ratio"), nullptr),
                0.0f,
                1.0f);
        } else if (arg == "--ndsort") {
            const std::string mode = require_value("--ndsort");
            if (mode == "tree") cfg.sort_mode = nsga3::SortMode::Tree;
            else if (mode == "owim") cfg.sort_mode = nsga3::SortMode::Owim;
            else if (mode == "unified") cfg.sort_mode = nsga3::SortMode::Unified;
            else if (mode == "legacy") cfg.sort_mode = nsga3::SortMode::Legacy;
            else throw std::invalid_argument("--ndsort expects tree, owim, unified or legacy");
        } else if (arg == "--low-memory") {
            cfg.low_memory = true;
        } else if (arg == "--enable_h_save") {
            cfg.enable_h_save = true;
        } else if (arg == "--enable_snapshot") {
            cfg.enable_snapshot = true;
        } else if (arg == "--no-print-time") {
            cfg.print_time = false;
        } else {
            throw std::invalid_argument("unknown argument: " + arg);
        }
    }
    if (cfg.N <= 0 || cfg.M <= 0 || cfg.D <= 0 || cfg.N_iter <= 0 || cfg.N_prt <= 0) {
        throw std::invalid_argument("N, M, D, N_iter, and N_prt must be positive");
    }
    nsga3::validate_population_shape(cfg.N, cfg.M, cfg.D);
    validate_mop_dimensions(cfg.problem, cfg.D, cfg.M);
    return cfg;
}

} // namespace

// ==================================================================================== //
// Parses benchmark options, initializes CUDA resources, and runs the configured standard-test evolution.
// return: scalar - zero on normal completion or one on a caught command-line error
int main(
    int argc,    // input: scalar - number of command-line entries including the executable name
    char** argv  // input: (argc,) - borrowed argument strings; argv[0] is the executable name
)
{
    CliConfig cfg;
    try {
        cfg = parse_cli(argc, argv);
    } catch (const std::exception& e) {
        std::cerr << e.what() << std::endl;
        return 1;
    }

    const ull  rnd_seed = cfg.rnd_seed;
    const int  N        = cfg.N;
    const int  M        = cfg.M;
    const int  D        = cfg.D;
    const int  N_iter   = cfg.N_iter;
    const int  N_prt    = cfg.N_prt;

    const bool print_time      = cfg.print_time;
    const bool enable_h_save   = cfg.enable_h_save;
    const bool enable_snapshot = cfg.enable_snapshot;
    // =================================================================================== //
    //Setting working device
    constexpr int device_idx = 0;
    CUDA_CHECK(cudaSetDevice(device_idx));
    bool low_memory = cfg.low_memory;
    if (use_large_fronts(N) || low_memory) {
        if (!supports_scalar_random_count(size_t(N) * D, 256)) {
            std::cerr << "Invalid Philox launch configuration for this population.\n";
            return 1;
        }
        size_t available, total;
        CUDA_CHECK(cudaMemGetInfo(&available, &total));
        const bool supported = use_large_fronts(N) && !enable_h_save && D > nsga3::OffspringReplay::strip &&
            packed_float2_stride(size_t(N / 2) * D, 256) && packed_float2_stride(size_t(N) * D, 128);
        const int matrices = nsga3::use_indexed_parents(N, D, cfg.problem) ? 2 : 3;
        const size_t normal = nsga3::resident_bytes(N, M, D, matrices, 0);
        // Reserve room for the reference grid and temporary spatial/radix
        // storage when choosing the faster double-buffered path.
        if (supported && (normal > available || available - normal < size_t(N) * (200 + 12 * M)))
            low_memory = true;
        if (low_memory && !supported) {
            std::cerr << "--low-memory requires N > 65536, D > 32, packed Philox and no stage dumps.\n";
            return 1;
        }
        const size_t required = low_memory ? nsga3::resident_bytes(N, M, D, 1, nsga3::OffspringReplay::strip) : normal;
        if (required > available) {
            std::cerr << "Insufficient device memory, resident buffers alone require at least " << required
                      << " bytes, " << available << " bytes available.\n";
            return 1;
        }
        std::cout << "NSGA-III decision storage: " << (low_memory ? "single matrix with replay" :
            matrices == 2 ? "parent slots and children" : "double-buffered parents and children") << '\n';
    }

    // ===== Random Number Generator =====
    RNDManager rnd_mgr(rnd_seed, 0);

    // ===== CUDA Streams and Memory Pools =====
    cudaStreamSync cuda_streams;
    cuda_streams.create(); // create streams and events for synchronization

    cudaMemPools cuda_mempools;
    cuda_mempools.create(cuda_streams, 0.25f, 0.75f, 1, device_idx);

    // ===== MOPAuxData =====
    MOPAuxData d_auxdata;
    d_auxdata.mop_type = cfg.problem;
    d_auxdata.N = N;
    d_auxdata.D = D;
    d_auxdata.M = M;
    d_auxdata.mallocfrompool(M, N, cuda_mempools.fcal_pool, cuda_streams.fcal_stream, false);
    cuda_streams.wait_fcalstream_done_and_execute(cuda_streams.exec_stream);

    // ===== Population Bounds (DTLZ: all variables in [0, 1]) =====
    std::vector<float> h_bound(2 * D);
    for (int d = 0; d < D; d++) {
        h_bound[2 * d]     = 0.0f;  // lb
        h_bound[2 * d + 1] = 1.0f;  // ub
    }

    // ===== Population Initialization =====
    auto d_pop_init = PopInitData::create_and_initialize(
        rnd_mgr.get_seed(), rnd_mgr.get_offset_ref(), N, D,
        h_bound,
        cuda_mempools.exec_pool,
        cuda_streams.exec_stream,
        enable_h_save);

    // ===== Evaluator =====
    MOEAStdTestEvaluator::Config eval_cfg{};
    eval_cfg.cv_activation_ratio = cfg.run_cfg.cv_activation_ratio;
    MOEAStdTestEvaluator evaluator(d_auxdata, M, N, enable_h_save, eval_cfg);

    // ===== NSGA-III Hyperparameters =====
    NSGA3HyperParams nsga3_hp(
        30.0f, 30.0f, 1.0f,     // xover: eta_cco_init, eta_cco_end, prob_cco  for DTLZ problems default: 30.0f  (better than 20.0f)
        20.0f, 20.0f, 1.0f,     // mut:   eta_cco_init, eta_cco_end, prob_cco
        0.0f,                   // mut_prob_ang (unused for standard test)
        M == 2 ? 1.00f : 0.50f, // Pair capacity applies only to legacy sorting.
        0, 1.0f, 0.0f, 0.0f     // cv_quant: bins, clip_upper, log_alpha, eps_feas
    );

    const char* mode = cfg.sort_mode == nsga3::SortMode::Unified ? "unified" :
                       cfg.sort_mode == nsga3::SortMode::Owim ? "owim" :
                       cfg.sort_mode == nsga3::SortMode::Tree ? "tree" : "legacy";
    std::cout << "NSGA-III non-dominated sorting: " << mode << '\n';
    // ===== Run NSGA-III =====
    cuda_nsga3(cuda_streams, cuda_mempools, rnd_mgr,
                d_pop_init,
                evaluator, nsga3_hp,
                N, M, N_iter, N_prt,
                print_time, enable_h_save, enable_snapshot, true, low_memory, cfg.sort_mode);

    if (use_large_fronts(N)) {
        for (auto pool : {cuda_mempools.fcal_pool, cuda_mempools.exec_pool}) {
            unsigned long long used = 0, reserved = 0;
            CUDA_CHECK(cudaMemPoolGetAttribute(pool, cudaMemPoolAttrUsedMemHigh, &used));
            CUDA_CHECK(cudaMemPoolGetAttribute(pool, cudaMemPoolAttrReservedMemHigh, &reserved));
            std::cout << "[Memory] " << (pool == cuda_mempools.exec_pool ? "exec" : "evaluation")
                      << " pool high water (bytes), used=" << used << ", reserved=" << reserved << '\n';
        }
    }

    // ===== Cleanup =====
    d_auxdata.free(cuda_streams.fcal_stream);
    cuda_mempools.destroy();
    cuda_streams.destroy();

    return 0;
}
