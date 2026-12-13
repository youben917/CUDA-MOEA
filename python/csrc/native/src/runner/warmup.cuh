#pragma once

// Runs a small cuSOLVER SVD to initialize library state while retaining the shared handle.
void warmup_cuda_libraries();

// Declares the optional histogram warmup hook; its implementation is currently disabled.
void warmup_histogram_kernel();
