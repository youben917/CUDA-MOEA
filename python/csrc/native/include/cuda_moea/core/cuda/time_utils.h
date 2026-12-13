#pragma once

#include <chrono>
#include <iostream>
#include <iomanip>
#include <string>
#include <cctype>

#include "cuda_moea/core/cuda/cuda_utils.cuh"
// Timer class for simplified timing operations
//
// Provides high-resolution timing functionality with automatic initialization
// and easy-to-use interface for measuring elapsed time in milliseconds.
class Timer {
private:
    std::chrono::high_resolution_clock::time_point start_time_; // object - host clock timestamp recorded by the latest start()

public:
    // Starts a host clock timer.
    Timer() {
        start();
    }

    // Restarts the host clock timer.
    void start() {
        start_time_ = std::chrono::high_resolution_clock::now();
    }

    // Measures host elapsed time since the last start, in milliseconds.
    // return: scalar - elapsed host milliseconds
    double elapsed_ms() const {
        auto end_time = std::chrono::high_resolution_clock::now();
        auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end_time - start_time_);
        return duration.count() / 1000.0;
    }
};

// Template function to time the execution of any callable
//
// @tparam Func Callable type (function, lambda, etc.)
// Invokes a callable once and measures host elapsed time, optionally printing it.
// return: scalar - elapsed host milliseconds without an added GPU wait
template<typename Func>
inline double time_function(
    const std::string& func_name, // input: object - label used in optional timing output
    Func&& func,                  // input: object - callable invoked once; no CUDA synchronization is added
    bool print_immediately = true // input: scalar - whether to print elapsed milliseconds
) {
    Timer timer;
    func();
    // CUDA_CHECK(cudaDeviceSynchronize()); // Ensure all GPU operations are completed
    double elapsed = timer.elapsed_ms();

    if (print_immediately) {
        std::cout << std::left << std::setw(40) << func_name
                  << std::setw(15) << std::fixed << std::setprecision(3) << elapsed << std::endl;
    }

    return elapsed;
}

// Initialize timing output format with headers
//
// Prints a formatted header for timing statistics output.

// Prints the normalized algorithm label before iteration timing.
inline void nsga_iteration_start_output(
    const std::string& algo_type // input: object - algorithm label; unrecognized values display NSGA3
) {
    std::string algo_upper = algo_type;
    for (char& ch : algo_upper) {
        ch = static_cast<char>(std::toupper(static_cast<unsigned char>(ch)));
    }

    if (algo_upper != "NSGA3" && algo_upper != "RVEA") {
        algo_upper = "NSGA3";
    }

    std::cout << "\n=== CUDA-" << algo_upper << " Iterater Starts ===" << std::endl;
}

// Prints the timing table title and column labels.
inline void init_timing_output() {
    std::cout << "\n=== Detailed Function Execution Time Statistics ===" << std::endl;
    std::cout << std::left << std::setw(40) << "Function Name" << std::setw(15) << "Time (ms)" << std::endl;
    std::cout << std::string(50, '-') << std::endl;
}

// Prints total elapsed milliseconds beneath the timing table.
inline void print_total_time(
    double total_time_ms // input: scalar - total elapsed milliseconds to print
) {
    std::cout << std::string(50, '-') << std::endl;
    std::cout << std::left << std::setw(40) << "Total NSGA-3 Iteration Execution Time"
              << std::setw(15) << std::fixed << std::setprecision(3) << total_time_ms << std::endl;
    std::cout << std::string(50, '=') << std::endl;
}
