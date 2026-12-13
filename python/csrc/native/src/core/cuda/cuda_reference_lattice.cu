#include "cuda_moea/core/cuda/cuda_reference_lattice.cuh"
#include "cuda_moea/core/cuda/cuda_globals.cuh"

#include <math_constants.h>

namespace reference_lattice {
namespace {

constexpr int lanes_per_query = 4;
constexpr int block_size = 128;
constexpr int max_objectives = 6;
constexpr int max_subdivisions = 62;
constexpr float max_model_error = 1.e-3f;
static_assert(lanes_per_query >= 1 && lanes_per_query <= 32 &&
              (lanes_per_query & (lanes_per_query - 1)) == 0);

struct Index {
    // Highest table entry is C(67,5) = 9,657,648, which fits in int.
    int choose[max_subdivisions + max_objectives][max_objectives];
    float scale[max_objectives];
    unsigned int model_error_bits;
    int prefer_tiles;
};

int layer_subdivisions(int count, int objectives) {
    if (objectives < 4 || objectives > max_objectives || count < 32) return 0;
    long long size = 1;
    for (int h = 1; h <= max_subdivisions; ++h) {
        size = size * (h + objectives - 1) / h;
        if (size == count) return h;
        if (size > count) break;
    }
    return 0;
}

// The production generator enumerates k>=0, sum(k)=H in lexicographic order.
// For each prefix, count all suffix compositions skipped before the chosen k[d].
template<int M>
__device__ int reference_id(const Index* index, int remaining, const int (&k)[M]) {
    int id = 0;
    #pragma unroll
    for (int d = 0; d < M - 1; ++d) {
        const int suffix = M - 1 - d;
        id += index->choose[remaining + suffix][suffix]
            - index->choose[remaining - k[d] + suffix][suffix];
        remaining -= k[d];
    }
    return id;
}

template<int M>
__global__ void initialize_model(Index* index, const float* refs, int count, int h) {
    for (int n = 0; n < h + M; ++n) {
        index->choose[n][0] = 1;
        for (int k = 1; k < M; ++k) {
            index->choose[n][k] = k > n ? 0 : index->choose[n - 1][k - 1] + index->choose[n - 1][k];
        }
    }
    // The absolute scale cancels in model(k)=D*k/||D*k||. Infer D[d]/D[0]
    // from the direction with integer coordinates (H-1)e_0 + e_d.
    index->model_error_bits = 0;
    index->scale[0] = 1.f;
    float min_scale = 1.f, max_scale = 1.f;
    #pragma unroll
    for (int d = 1; d < M; ++d) {
        int k[M]{};
        k[0] = h - 1;
        k[d] = 1;
        const int id = reference_id(index, h, k);
        const float scale = (h - 1.f) * refs[size_t(d) * count + id] / refs[id];
        if (!(scale >= 1.e-6f && scale <= 1.e6f)) {
            index->model_error_bits = __float_as_uint(CUDART_INF_F);
        }
        index->scale[d] = scale;
        min_scale = fminf(min_scale, scale);
        max_scale = fmaxf(max_scale, scale);
    }
    // Strong anisotropy makes the certified lattice candidate ranges wide.
    constexpr float scale_limit = M == 4 ? 32.f : 4.f;
    // Both extremes were inferred from rounded unit directions. Include the
    // exact cutoff when those divisions round the measured ratio down.
    constexpr float scale_roundoff = 0x1p-19f;
    index->prefer_tiles = index->model_error_bits != 0 ||
                          max_scale >= (scale_limit * (1.f - scale_roundoff)) * min_scale;
}

template<int M>
__global__ void validate_model(Index* index, const float* refs, int count, int h) {
    const int id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= count) return;

    int remaining = h, suffix_id = id;
    double model[M], norm_sq = 0.;
    #pragma unroll
    for (int d = 0; d < M; ++d) {
        int coordinate = remaining;
        if (d < M - 1) {
            const int suffix = M - 2 - d;
            coordinate = 0;
            while (coordinate < remaining) {
                const int length = index->choose[remaining - coordinate + suffix][suffix];
                if (suffix_id < length) break;
                suffix_id -= length;
                ++coordinate;
            }
        }
        model[d] = double(coordinate) * index->scale[d];
        norm_sq += model[d] * model[d];
        remaining -= coordinate;
    }

    const double inv_norm = 1. / sqrt(norm_sq);
    double error_sq = 0.;
    #pragma unroll
    for (int d = 0; d < M; ++d) {
        const double error = refs[size_t(d) * count + id] - model[d] * inv_norm;
        error_sq += error * error;
    }
    // Positive IEEE float bits have the same order as their numerical values.
    // The FP64 allowance encloses normalization error, then round the bound up.
    const float error = __double2float_ru(sqrt(error_sq) + 1.e-12);
    atomicMax(&index->model_error_bits, __float_as_uint(isfinite(error) ? error : CUDART_INF_F));
    if (!(error <= max_model_error)) atomicExch(&index->prefer_tiles, 1);
}

struct Winner {
    float score;
    int id;
};

__device__ void update(Winner& best, float score, int id) {
    if (score > best.score || (score == best.score && id >= 0 && id < best.id)) best = {score, id};
}

// Evaluate original refs in the same FMA order and with the same rounded
// inverse norm as the exhaustive cosine kernel, including in the fallback.
template<int M>
__device__ float score_reference(const float (&q)[M], float inv_norm, const float* refs, int count, int id) {
    float dot = 0.f;
    #pragma unroll
    for (int d = 0; d < M; ++d) dot = fmaf(q[d], refs[size_t(d) * count + id], dot);
    return dot * inv_norm;
}

// Enumerate the integer box in all non-pivot coordinates, cutting off a prefix
// when its remaining sum cannot be filled by the suffix. Level is compile-time.
template<int Level, int M>
__device__ __forceinline__ void enumerate(const Index* index, int h, const int (&order)[M],
        const int (&lo)[M], const int (&hi)[M], const int (&suffix_lo)[M], const int (&suffix_hi)[M],
        int remaining, int (&k)[M], const float (&q)[M], float inv_norm, const float* refs,
        int count, Winner& best) {
    const int d = order[Level];
    if constexpr (Level == M - 2) {
        if (remaining >= lo[Level] && remaining <= hi[Level]) {
            k[d] = remaining;
            const int id = reference_id(index, h, k);
            update(best, score_reference(q, inv_norm, refs, count, id), id);
        }
    } else {
        const int first = max(lo[Level], remaining - suffix_hi[Level]);
        const int last = min(hi[Level], remaining - suffix_lo[Level]);
        for (int coordinate = first; coordinate <= last; ++coordinate) {
            k[d] = coordinate;
            enumerate<Level + 1>(index, h, order, lo, hi, suffix_lo, suffix_hi, remaining - coordinate,
                                 k, q, inv_norm, refs, count, best);
        }
    }
}

template<int M>
__device__ __forceinline__ bool search_lattice(const Index* index, int h, int lane, int pivot,
        const float (&q)[M], float norm_sq, float inv_norm, float model_error, const float* refs,
        int count, Winner& best) {
    int k[M], unassigned = h;
    float fractions[M], scaled_sum = 0.f;
    #pragma unroll
    for (int d = 0; d < M; ++d) scaled_sum += q[d] / index->scale[d];
    #pragma unroll
    for (int d = 0; d < M; ++d) {
        const float target = (q[d] / index->scale[d]) / scaled_sum * h;
        k[d] = __float2int_rd(target);
        unassigned -= k[d];
        fractions[d] = target - k[d];
    }
    if (unassigned < 0 || unassigned > M) return false;
    for (int i = 0; i < unassigned; ++i) {
        int largest = 0;
        #pragma unroll
        for (int d = 1; d < M; ++d) if (fractions[d] > fractions[largest]) largest = d;
        ++k[largest];
        fractions[largest] = -1.f;
    }

    float x[M], seed[M], seed_norm_sq = 0.f;
    #pragma unroll
    for (int d = 0; d < M; ++d) {
        x[d] = q[d] * rsqrtf(norm_sq);
        seed[d] = k[d] * index->scale[d];
        seed_norm_sq = fmaf(seed[d], seed[d], seed_norm_sq);
    }
    float distance_sq = 0.f;
    #pragma unroll
    for (int d = 0; d < M; ++d) {
        const float diff = fmaf(seed[d], rsqrtf(seed_norm_sq), -x[d]);
        distance_sq = fmaf(diff, diff, distance_sq);
    }
    // x is the unit query direction. Every stored r differs from its unit model
    // u by at most model_error. Dividing each FP32 score by the common positive
    // ||q||*inv_norm leaves an absolute error bounded by gamma*(1+model_error)
    // for M FMAs and the final multiply. Even a rounded tie thus needs
    // x·u >= x·seed - 2*(model_error + gamma*(1+model_error)).
    // The unit-sphere identity ||x-u||²=2-2*x·u gives a chord bound, which
    // also bounds sin(theta). 1e-5 covers errors in the two FP32 normalized
    // vectors and computed chord (M<=6, guarded q and scales).
    constexpr float gamma = 2.f * (M + 2) * 0x1p-24f;
    const float sine = sqrtf(distance_sq + 4.f * (model_error + gamma * (1.f + model_error))) + 1.e-5f;
    const float pivot_value = x[pivot];
    if (!(sine < 0.9f * pivot_value)) return false;
    const float denom = fmaf(pivot_value, pivot_value, -sine * sine);

    int order[M], next = 0;
    float low_ratio[M], high_ratio[M];
    #pragma unroll
    for (int d = 0; d < M; ++d) {
        if (d == pivot) continue;
        order[next] = d;
        // For t=u[d]/u[p], the candidate lies in plane u[d]-t*u[p]=0.
        // Its plane distance from x requires |x[d]-t*x[p]| <= sine*sqrt(1+t²).
        // Solve for t, then multiply by D[p]/D[d] to bound k[d]/k[p].
        const float center = x[d] * pivot_value;
        const float radius = sine * sqrtf(fmaf(x[d], x[d], denom));
        const float scale_ratio = index->scale[pivot] / index->scale[d];
        // For M<=6, x[p]>=1/sqrt(6) and denom > 0.19*x[p]^2. Widen
        // numerator and denominator before division to cover their FP32 errors.
        low_ratio[next] = fmaxf(0.f, (center - radius - 2.e-6f) / (denom + 2.e-6f)) * scale_ratio;
        high_ratio[next] = (center + radius + 2.e-6f) / (denom - 2.e-6f) * scale_ratio;
        ++next;
    }
    float low_sum = 1.f, high_sum = 1.f;
    #pragma unroll
    for (int j = 0; j < M - 1; ++j) {
        low_sum += low_ratio[j];
        high_sum += high_ratio[j];
    }
    // sum(k) = H also bounds k[p]. Expand the floating-point intervals
    // outwards before converting endpoints to integers.
    const int first = max(1, __float2int_ru(h / (high_sum * 1.00001f) - 1.e-4f));
    const int last = min(h, __float2int_rd(h / (low_sum * .99999f) + 1.e-4f));
    if (first > last) return false;
    for (int value = first + lane; value <= last; value += lanes_per_query) {
        int lo[M], hi[M], suffix_lo[M], suffix_hi[M];
        int sum_lo = 0, sum_hi = 0;
        k[pivot] = value;
        #pragma unroll
        for (int j = M - 2; j >= 0; --j) {
            const float a = value * low_ratio[j], b = value * high_ratio[j];
            lo[j] = __float2int_ru(fminf(h + 1.f, fmaxf(0.f, a - 2.e-6f * (1.f + a))));
            hi[j] = __float2int_rd(fminf(float(h), b + 2.e-6f * (1.f + b)));
            suffix_lo[j] = sum_lo;
            suffix_hi[j] = sum_hi;
            sum_lo += lo[j];
            sum_hi += hi[j];
        }
        const int remaining = h - value;
        if (remaining >= sum_lo && remaining <= sum_hi) {
            enumerate<0>(index, h, order, lo, hi, suffix_lo, suffix_hi, remaining,
                         k, q, inv_norm, refs, count, best);
        }
    }
    return true;
}

template<int M>
__global__ void assign_references(const Index* index, const float* refs, const float* fitness,
        float* angle, int* winner, int count, int population, int h) {
    const size_t i = size_t(blockIdx.x) * (block_size / lanes_per_query) + threadIdx.x / lanes_per_query;
    const int lane = threadIdx.x % lanes_per_query;
    const unsigned active = __ballot_sync(0xffffffffu, i < size_t(population));
    if (i >= size_t(population)) return;

    const float model_error = __uint_as_float(index->model_error_bits);
    bool valid = model_error <= max_model_error;
    float q[M], norm_sq = 0.f;
    int pivot = 0;
    #pragma unroll
    for (int d = 0; d < M; ++d) {
        q[d] = fitness[size_t(d) * population + i];
        valid &= isfinite(q[d]) && q[d] >= 0.f;
        if (q[d] > q[pivot]) pivot = d;
        norm_sq = fmaf(q[d], q[d], norm_sq);
    }
    const bool zero_query = valid && q[pivot] == 0.f;
    valid &= q[pivot] >= 1.e-12f && q[pivot] <= 1.e15f;
    const float inv_norm = rsqrtf(norm_sq + 1.e-12f);
    Winner best{-CUDART_INF_F, -1};
    if (zero_query) {
        // A validated reference matrix is finite, so every signed-zero query score ties.
        best = {0.f, 0};
    } else if (!valid || !search_lattice(index, h, lane, pivot, q, norm_sq, inv_norm,
                                         model_error, refs, count, best)) {
        for (int id = lane; id < count; id += lanes_per_query) {
            update(best, score_reference(q, inv_norm, refs, count, id), id);
        }
    }
    #pragma unroll
    for (int offset = lanes_per_query / 2; offset; offset /= 2) {
        const float score = __shfl_down_sync(active, best.score, offset, lanes_per_query);
        const int id = __shfl_down_sync(active, best.id, offset, lanes_per_query);
        update(best, score, id);
    }
    if (lane == 0) {
        winner[i] = best.id;
        angle[i] = best.score > -CUDART_INF_F ? acosf(fminf(fmaxf(best.score, 0.f), 1.f)) : CUDART_INF_F;
    }
}

template<int M>
void build(Index* index, const float* refs, int count, int h, cudaStream_t stream) {
    initialize_model<M><<<1, 1, 0, stream>>>(index, refs, count, h);
    CUDA_CHECK(cudaGetLastError());
    validate_model<M><<<(count - 1) / block_size + 1, block_size, 0, stream>>>(index, refs, count, h);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace

bool supports(int count, int objectives) {
    return layer_subdivisions(count, objectives) != 0;
}

int* create(const float* refs, int count, int objectives, cudaMemPool_t pool, cudaStream_t stream) {
    if (!supports(count, objectives)) return nullptr;
    int* index;
    CUDA_CHECK(cudaMallocFromPoolAsync(&index, sizeof(Index), pool, stream));
    rebuild(index, refs, count, objectives, stream);
    return index;
}

void rebuild(int* storage, const float* refs, int count, int objectives, cudaStream_t stream) {
    const int h = layer_subdivisions(count, objectives);
    if (!storage || !h) return;
    auto* index = reinterpret_cast<Index*>(storage);
    switch (objectives) {
        case 4: build<4>(index, refs, count, h, stream); break;
        case 5: build<5>(index, refs, count, h, stream); break;
        case 6: build<6>(index, refs, count, h, stream); break;
    }
}

void copy_tile_preference_async(const int* storage, int* pinned_preference, cudaStream_t stream) {
    const auto* index = reinterpret_cast<const Index*>(storage);
    CUDA_CHECK(cudaMemcpyAsync(pinned_preference, &index->prefer_tiles, sizeof(int),
                               cudaMemcpyDeviceToHost, stream));
}

void assign(const int* storage, const float* refs, const float* fitness, float* angle, int* winner,
            int count, int population, int objectives, cudaStream_t stream) {
    if (!storage || population <= 0) return;
    const int h = layer_subdivisions(count, objectives);
    if (!h) return;
    const auto* index = reinterpret_cast<const Index*>(storage);
    const int blocks = (population - 1) / (block_size / lanes_per_query) + 1;
    switch (objectives) {
        case 4: assign_references<4><<<blocks, block_size, 0, stream>>>(index, refs, fitness, angle, winner, count, population, h); break;
        case 5: assign_references<5><<<blocks, block_size, 0, stream>>>(index, refs, fitness, angle, winner, count, population, h); break;
        case 6: assign_references<6><<<blocks, block_size, 0, stream>>>(index, refs, fitness, angle, winner, count, population, h); break;
    }
    CUDA_CHECK(cudaGetLastError());
}

} // namespace reference_lattice
