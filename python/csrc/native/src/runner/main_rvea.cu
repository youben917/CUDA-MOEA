#include "runner/run_trace.cuh"
#include "cuda_moea/problem/dtlz/dtlz_kernels.cuh"
#include "runner/rvea/cuda_rvea.cuh"
#include "cuda_moea/reference/rvea_reference_generator.cuh"
#include "runner/rvea/cuda_large_rvea.cuh"
#include "cuda_moea/core/cuda/cuda_random.cuh"

#include <charconv>
#include <cstring>

#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

// Stores command-line benchmark settings.
struct CliConfig {
    ull rnd_seed = 2887ULL;  // scalar - deterministic benchmark random seed
    int N_approx = 16384;  // scalar - approximate RVEA population request, adjusted to generated reference count
    int M = 3;  // scalar - objective count; must satisfy the selected problem kernel constraints
    int D = 500;  // scalar - scalar decisions per individual; CSDP requires seven
    int N_iter = 4001;  // scalar - positive generation budget
    int N_prt = 1000;  // scalar - positive progress-print interval
    MOPType problem = DTLZ1;  // scalar - case-sensitive parsed benchmark selector
    bool exact_n = false;  // keep the requested even capacity independently of the reference count
    bool low_memory = false;  // request a single decision matrix and replay selected offspring
    bool print_time = true;  // scalar - compatibility timing flag; final summary remains unconditional
    bool enable_h_save = false;  // scalar - enables host binary snapshots; false by default
    bool enable_snapshot = false;  // scalar - compatibility snapshot option without a separate capture path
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
            const char* value = require_value(option);
            const char* end = value + std::strlen(value);
            int result = 0;
            const auto parsed = std::from_chars(value, end, result);
            if (parsed.ec != std::errc{} || parsed.ptr != end)
                throw std::invalid_argument(std::string("invalid integer for ") + option);
            return result;
        };
        if (arg == "--exact-N") {
            cfg.exact_n = true;
        } else if (arg == "--low-memory") {
            cfg.low_memory = true;
        } else if (arg == "--N") {
            cfg.N_approx = integer("--N");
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
    if (cfg.N_approx <= 0 || cfg.M <= 0 || cfg.D <= 0 || cfg.N_iter <= 0 || cfg.N_prt <= 0) {
        throw std::invalid_argument("N, M, D, N_iter, and N_prt must be positive");
    }
    validate_mop_dimensions(cfg.problem, cfg.D, cfg.M);
    return cfg;
}

} // namespace

// Parses benchmark options, initializes CUDA resources, and runs the configured standard-test evolution.
// return: scalar - zero on normal completion or one on a caught command-line error
int main(
    int argc,    // input: scalar - number of command-line entries including the executable name
    char** argv  // input: (argc,) - borrowed argument strings; argv[0] is the executable name
)
{
    CliConfig cfg;
    int N;
    try {
        cfg = parse_cli(argc, argv);
        N = cfg.exact_n ? cfg.N_approx : rvea::compute_N_ref(cfg.N_approx, cfg.M);
        rvea::validate_population_shape(N, cfg.M, cfg.D);
        if (cfg.exact_n && N < cfg.M)
            throw std::invalid_argument("--exact-N requires N >= M to fit the outer reference layer");
    } catch (const std::exception& e) {
        std::cerr << e.what() << std::endl;
        return 1;
    }

    const ull  rnd_seed = cfg.rnd_seed;
    const int  M        = cfg.M;
    const int  D        = cfg.D;
    const int  N_iter   = cfg.N_iter;
    const int  N_prt    = cfg.N_prt;

    const bool print_time      = cfg.print_time;
    const bool enable_h_save   = cfg.enable_h_save;
    const bool enable_snapshot = cfg.enable_snapshot;

    constexpr int device_idx = 0;
    CUDA_CHECK(cudaSetDevice(device_idx));
    bool low_memory = cfg.low_memory;
    const bool large = rvea::use_large_path(N, M, enable_h_save, enable_snapshot);
    const size_t genes = size_t(N) * D;
    if (large) {
        if (!supports_scalar_random_count(genes, 256)) {
            std::cerr << "Invalid Philox launch configuration for this RVEA population.\n";
            return 1;
        }
        const bool packed = packed_float2_stride(genes / 2, 256) && packed_float2_stride(genes, 128);
        const bool supported = D > 32 && packed;
        if (genes > (size_t{1} << 30) && !packed) {
            std::cerr << "Wide RVEA decisions require packed Philox.\n";
            return 1;
        }
        size_t available, total;
        CUDA_CHECK(cudaMemGetInfo(&available, &total));
        const size_t reserve = (size_t{512} << 20) + size_t(N) * 48;
        const size_t normal = rvea::resident_bytes(N, M, D, false);
        if (supported && (normal > available || available - normal < reserve)) low_memory = true;
        if (low_memory && !supported) {
            std::cerr << "--low-memory requires D > 32 and packed Philox.\n";
            return 1;
        }
        const size_t bytes = rvea::resident_bytes(N, M, D, low_memory);
        if (bytes > available || available - bytes < reserve) {
            std::cerr << "Insufficient RVEA device memory. Estimated " << bytes
                      << " bytes plus " << reserve << " bytes headroom, available " << available << " bytes.\n";
            return 1;
        }
        std::cout << "RVEA decision storage: " << (low_memory ? "single matrix with replay" :
            "parent slots and children") << '\n';
    } else if (low_memory || genes > (size_t{1} << 30)) {
        std::cerr << "Wide RVEA decisions and --low-memory require stage dumps disabled and either N > "
                  << rvea::regular_capacity_limit << " or M=3 with N >= " << rvea::grid_3d_min_capacity << ".\n";
        return 1;
    }
    std::cout << "Population request: " << cfg.N_approx << (cfg.exact_n ? " (exact)" : " (reference budget)") << '\n';

    RNDManager rnd_mgr(rnd_seed, 0);

    cudaStreamSync cuda_streams;
    cuda_streams.create();

    cudaMemPools cuda_mempools;
    cuda_mempools.create(cuda_streams, 0.25f, 0.75f, 1, device_idx);

    MOPAuxData d_auxdata;
    d_auxdata.mop_type = cfg.problem;
    d_auxdata.N = N;
    d_auxdata.D = D;
    d_auxdata.M = M;
    d_auxdata.mallocfrompool(M, N, cuda_mempools.fcal_pool, cuda_streams.fcal_stream, false);
    cuda_streams.wait_fcalstream_done_and_execute(cuda_streams.exec_stream);

    std::vector<float> h_bound(2 * D);
    for (int d = 0; d < D; d++) {
        h_bound[2 * d]     = 0.0f;
        h_bound[2 * d + 1] = 1.0f;
    }

    auto d_pop_init = PopInitData::create_and_initialize(
        rnd_mgr.get_seed(), rnd_mgr.get_offset_ref(), N, D,
        h_bound,
        cuda_mempools.exec_pool,
        cuda_streams.exec_stream,
        enable_h_save);

    MOEAStdTestEvaluator evaluator(d_auxdata, M, N, enable_h_save);

    RVEAHyperParams rvea_hp(
        30.0f, 30.0f, 1.0f,
        20.0f, 20.0f, 1.0f,
        0.0f,
        5.0f,
        0.01f
    );

    cuda_rvea(cuda_streams, cuda_mempools, rnd_mgr,
              d_pop_init,
              evaluator, rvea_hp,
              N, M, N_iter, N_prt,
              print_time, enable_h_save, enable_snapshot, true, low_memory);

    if (large) {
        for (auto pool : {cuda_mempools.fcal_pool, cuda_mempools.exec_pool}) {
            unsigned long long used = 0, reserved = 0;
            CUDA_CHECK(cudaMemPoolGetAttribute(pool, cudaMemPoolAttrUsedMemHigh, &used));
            CUDA_CHECK(cudaMemPoolGetAttribute(pool, cudaMemPoolAttrReservedMemHigh, &reserved));
            std::cout << "[Memory] " << (pool == cuda_mempools.exec_pool ? "exec" : "evaluation")
                      << " pool high water (bytes), used=" << used << ", reserved=" << reserved << '\n';
        }
    }

    d_auxdata.free(cuda_streams.fcal_stream);
    cuda_mempools.destroy();
    cuda_streams.destroy();

    return 0;
}
