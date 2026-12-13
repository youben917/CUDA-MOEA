#pragma once

#include "runner/cuda_algo_hyperparams.cuh"
#include "cuda_moea/problem/dtlz/dtlz_kernels.cuh"
#include "cuda_moea/core/cuda/cuda_globals.cuh"

namespace survivor_gather { struct RowMap; }

namespace nsga3 {

// The packed operators use the same annealing schedule in NSGA-III and
// RVEA. Copy just these parameters, leaving selection policies independent.
struct VariationSchedule {
    float xover_eta_init, xover_eta_end, mut_eta_init, mut_eta_end, mut_prob;
    template<class Parameters>
    VariationSchedule(const Parameters& hp)
        : xover_eta_init(hp.xover_eta_init), xover_eta_end(hp.xover_eta_end),
          mut_eta_init(hp.mut_eta_init), mut_eta_end(hp.mut_eta_end), mut_prob(hp.mut_prob) {}
};

// Borrow a single scratch slab and this generation's tournament winners.
// No decision matrix or RNG state is retained for individual children.
struct OffspringReplay {
    static constexpr int strip = 32;
    int n, d;
    cudaMemPool_t pool;
    float* slab;
    const int* winners;
    int cross_stride, mutation_stride;
    ull seed, cross_offset, mutation_offset, sign_offset;
    float cross_eta, mutation_eta, probability;
    // For two matrices slots[N+i] is the unused physical row for child i.
    // A single-matrix replay may instead own a logical-to-physical row map.
    const int* slots = nullptr;
    survivor_gather::RowMap* row_map = nullptr;
    int* workspace = nullptr;  // 2N tournament indices, no longer live during gather
    bool materialize = false;
    // Only RVEA may return fewer than n winners. This does not change
    // either the row stride or the generation's random-number reservation.
    const int* active = nullptr;
    // Optional n indices to keep threatened donor rows in the inactive
    // tail, avoiding extra decision strips on the final RVEA generation.
    int* spare = nullptr;

    // Reserve this generation's complete, unsliced Philox subsequences.
    void reserve(const VariationSchedule& hp, int iteration, int iterations,
                 ull rnd_seed, ull& offset);

    // Evaluate consecutive child rows at their global Philox addresses.
    // Reserve all random draws once, before environmental selection.
    void evaluate(cudaStreamSync streams, MOEAStdTestEvaluator& evaluator,
                  const VariationSchedule& hp, const PopData& parents, float* cv, float* fv,
                  int iteration, int iterations, ull rnd_seed, ull& offset);

    // All old reads of a column strip finish before the first write to it.
    void gather(float* parents, const float* bounds, const int* selected, cudaStream_t stream) const;
};

} // namespace nsga3
