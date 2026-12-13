#pragma once

#include <cuda_runtime.h>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <stdexcept>
#include <string>
#include <vector>

#include "cuda_moea/core/cuda/cuda_utils.cuh"

namespace runner {

// One process runs one optimizer. Recording is opt-in and adds no device
// arrays. Timed intervals exclude initialization, result extraction and I/O.
inline std::filesystem::path output_directory;

inline void set_output(const char* path) {
    if (!std::filesystem::create_directories(path))
        throw std::invalid_argument("--output requires a new directory");
    output_directory = path;
}

class RunTrace {
    std::vector<cudaEvent_t> marks_;
    cudaStream_t stream_;

public:
    RunTrace(int generations, cudaStream_t stream) : stream_(stream) {
        if (output_directory.empty()) return;
        marks_.resize(size_t(generations) + 1);
        for (auto& event : marks_) CUDA_CHECK(cudaEventCreate(&event));
        mark(0);
    }

    RunTrace(const RunTrace&) = delete;
    RunTrace& operator=(const RunTrace&) = delete;

    void mark(int completed) const {
        if (!marks_.empty()) CUDA_CHECK(cudaEventRecord(marks_[completed], stream_));
    }

    void save(const float* objectives, const float* constraints, int n, int m,
              int active, int references) const {
        if (marks_.empty()) return;
        if (active < 1 || active > n) throw std::runtime_error("Invalid active prefix");
        CUDA_CHECK(cudaEventSynchronize(marks_.back()));
        std::ofstream trace(output_directory / "generations.csv");
        trace.exceptions(std::ios::badbit | std::ios::failbit);
        trace << "generation,ms\n" << std::setprecision(9);
        for (size_t g = 1; g < marks_.size(); ++g) {
            float ms = 0;
            CUDA_CHECK(cudaEventElapsedTime(&ms, marks_[g - 1], marks_[g]));
            trace << g << ',' << ms << '\n';
        }
        trace.close();

        // Write M objective-major rows and one CV row, omitting inactive
        // RVEA slots. Stage at most one row on the host.
        std::vector<float> row(active);
        std::ofstream output(output_directory / "fitness.f32", std::ios::binary);
        output.exceptions(std::ios::badbit | std::ios::failbit);
        const size_t bytes = size_t(active) * sizeof(float);
        for (int k = 0; k <= m; ++k) {
            const float* src = k < m ? objectives + size_t(k) * n : constraints;
            CUDA_CHECK(cudaMemcpyAsync(row.data(), src, bytes, cudaMemcpyDeviceToHost, stream_));
            CUDA_CHECK(cudaStreamSynchronize(stream_));
            output.write(reinterpret_cast<const char*>(row.data()), bytes);
        }
        output.close();
        std::ofstream shape(output_directory / "shape.csv");
        shape.exceptions(std::ios::badbit | std::ios::failbit);
        shape << "capacity,objectives,active,references\n"
              << n << ',' << m << ',' << active << ',' << references << '\n';
        shape.close();
    }

    ~RunTrace() {
        for (auto event : marks_) cudaEventDestroy(event);
    }
};

} // namespace runner
