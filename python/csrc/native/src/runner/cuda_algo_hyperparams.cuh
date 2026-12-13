#pragma once

#include "cuda_runtime.h"

// Shared base for NSGA-III and RVEA runner parameters.
struct AlgoHyperParams {
    // =========================================================================
    // Destructor
    // =========================================================================
    // Supports polymorphic destruction of algorithm parameter objects.
    virtual ~AlgoHyperParams() = default;
};

// ======================================================================================================================================================= //
//                         NSGA3HyperParams - NSGA-III Algorithm Hyperparameters                                                                             //
// ======================================================================================================================================================= //
// Hyperparameter container for the NSGA-III evolutionary algorithm.
//
// Encapsulates all tunable parameters for the NSGA-III pipeline:
// - Simulated Binary Crossover (SBX) distribution indices and probability
// - Polynomial Mutation distribution indices and probabilities
// - Pair capacity for the optional legacy sorter
//
// SBX and mutation distribution indices support linear annealing:
//   η(t) = η_init + (η_end - η_init) × (t / T)
// where t is the current iteration and T is the total number of iterations.
// Lower η values produce more exploratory offspring; higher values exploit nearby regions.
struct NSGA3HyperParams : public AlgoHyperParams {
    // =========================================================================
    // Simulated Binary Crossover (SBX) Parameters
    // =========================================================================
    float xover_eta_init; // scalar - initial SBX distribution index
    float xover_eta_end; // scalar - final SBX distribution index
    float xover_prob; // scalar - coordinate crossover probability

    // =========================================================================
    // Polynomial Mutation Parameters
    // =========================================================================
    float mut_eta_init; // scalar - initial polynomial mutation distribution index
    float mut_eta_end; // scalar - final polynomial mutation distribution index
    float mut_prob; // scalar - coordinate mutation probability
    float mut_prob_ang; // scalar - discrete-angle mutation probability

    // =========================================================================
    // Non-Dominated Sorting Sparse Ratio Thresholds
    // =========================================================================
    float sparse_ratio; // scalar - legacy sorter only, fraction of domination pairs

    // =========================================================================
    // CV Quantization for NDS Layer Compression
    // =========================================================================
    int   cv_quant_bins; // scalar - CV quantization bins; zero disables quantization
    float cv_quant_clip_upper; // scalar - positive manual CV clip bound; zero selects automatic clipping
    float cv_quant_log_alpha; // scalar - positive logarithmic mapping strength; zero selects linear mapping
    float cv_quant_eps_feas; // scalar - feasibility absorption tolerance
    // =========================================================================
    // Constructor
    // =========================================================================
    // Stores NSGA-III variation, sparse-pair, and CV quantization settings.
    __host__ NSGA3HyperParams(
        float _xover_eta_init,             // input: scalar - initial SBX distribution index, expected greater than one
        float _xover_eta_end,              // input: scalar - final SBX distribution index, expected greater than one
        float _xover_prob,                 // input: scalar - coordinate crossover probability in [0, 1]
        float _mut_eta_init,               // input: scalar - initial polynomial mutation index, expected greater than one
        float _mut_eta_end,                // input: scalar - final polynomial mutation index, expected greater than one
        float _mut_prob,                   // input: scalar - coordinate mutation probability in [0, 1]
        float _mut_prob_ang,               // input: scalar - discrete-angle mutation probability in [0, 1]
        float _sparse_ratio,               // input: scalar - reserved domination-pair fraction
        int _cv_quant_bins = 0,            // input: scalar - quantization bin count; zero disables quantization
        float _cv_quant_clip_upper = 0.0f, // input: scalar - positive manual CV clip bound; zero selects automatic clipping
        float _cv_quant_log_alpha = 0.0f,  // input: scalar - positive logarithmic mapping strength; zero selects linear mapping
        float _cv_quant_eps_feas = 0.0f    // input: scalar - feasibility absorption tolerance
    )
        : xover_eta_init(_xover_eta_init), xover_eta_end(_xover_eta_end)
        , xover_prob(_xover_prob)
        , mut_eta_init(_mut_eta_init), mut_eta_end(_mut_eta_end)
        , mut_prob(_mut_prob), mut_prob_ang(_mut_prob_ang)
        , sparse_ratio(_sparse_ratio)
        , cv_quant_bins(_cv_quant_bins)
        , cv_quant_clip_upper(_cv_quant_clip_upper)
        , cv_quant_log_alpha(_cv_quant_log_alpha)
        , cv_quant_eps_feas(_cv_quant_eps_feas)
    {}
};


// ======================================================================================================================================================= //
//                        RVEAHyperParams - RVEA Algorithm Hyperparameters                                                                             //
// ======================================================================================================================================================= //
// Hyperparameter container for the RVEA evolutionary algorithm.
//
// Encapsulates all tunable parameters for the current RVEA pipeline:
// - Simulated Binary Crossover (SBX) distribution indices and probability
// - Polynomial Mutation distribution indices and probabilities
// - APD (Angle-Penalized Distance) control factor alpha
// - Reference vector adaptation frequency fr
//
// SBX and mutation distribution indices support linear annealing:
//   η(t) = η_init + (η_end - η_init) × (t / T)
// where t is the current iteration and T is the total number of iterations.
// Lower η values produce more exploratory offspring; higher values exploit nearby regions.
struct RVEAHyperParams : public AlgoHyperParams {
    // =========================================================================
    // Simulated Binary Crossover (SBX) Parameters
    // =========================================================================
    float xover_eta_init; // scalar - initial SBX distribution index
    float xover_eta_end; // scalar - final SBX distribution index
    float xover_prob; // scalar - coordinate crossover probability

    // =========================================================================
    // Polynomial Mutation Parameters
    // =========================================================================
    float mut_eta_init; // scalar - initial polynomial mutation distribution index
    float mut_eta_end; // scalar - final polynomial mutation distribution index
    float mut_prob; // scalar - coordinate mutation probability
    float mut_prob_ang; // scalar - discrete-angle mutation probability

    // =========================================================================
    // APD and Reference Vector Adaptation Parameters
    // =========================================================================
    float alpha; // scalar - APD penalty exponent controlling convergence pressure
    float fr; // scalar - reference-vector adaptation frequency ratio in (0, 1]
    // =========================================================================
    // Constructor
    // =========================================================================
    // Stores RVEA variation, APD, and reference-vector adaptation settings.
    __host__ RVEAHyperParams(
        float _xover_eta_init, // input: scalar - initial SBX distribution index, expected greater than one
        float _xover_eta_end,  // input: scalar - final SBX distribution index, expected greater than one
        float _xover_prob,     // input: scalar - coordinate crossover probability in [0, 1]
        float _mut_eta_init,   // input: scalar - initial polynomial mutation index, expected greater than one
        float _mut_eta_end,    // input: scalar - final polynomial mutation index, expected greater than one
        float _mut_prob,       // input: scalar - coordinate mutation probability in [0, 1]
        float _mut_prob_ang,   // input: scalar - discrete-angle mutation probability in [0, 1]
        float _alpha,          // input: scalar - APD penalty exponent, typically at least one
        float _fr              // input: scalar - reference-vector adaptation frequency ratio in (0, 1]
    )
        : xover_eta_init(_xover_eta_init), xover_eta_end(_xover_eta_end)
        , xover_prob(_xover_prob)
        , mut_eta_init(_mut_eta_init), mut_eta_end(_mut_eta_end)
        , mut_prob(_mut_prob), mut_prob_ang(_mut_prob_ang)
        , alpha(_alpha)
        , fr(_fr)
    {}
};
