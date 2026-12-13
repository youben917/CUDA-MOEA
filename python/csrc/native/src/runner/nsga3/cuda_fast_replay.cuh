#pragma once

#include <type_traits>
#include "cuda_offspring_replay.cuh"
#include "runner/cuda_gather_survivors.cuh"
#include "../cuda_packed_crossover.cuh"
#include "../cuda_packed_mutation.cuh"

namespace nsga3 {
namespace fast_replay {

constexpr int dimensions = 500;
constexpr int budget = OffspringReplay::strip - 2;  // row_map owns the other two columns
constexpr unsigned stride = gpu::models::rtx6000pro::MAX_THREADS;
constexpr int batches = 16;
constexpr unsigned full_warp = 0xffffffffu;

// Each group of 32 rows reserves one contiguous range. Only the internal
// physical addresses depend on reservation order. Logical IDs never move.
__device__ inline int reserve(bool take, int* count) {
    const int lane = threadIdx.x % WS;
    const unsigned bits = __ballot_sync(full_warp, take);
    int start = 0;
    if (lane == 0 && bits) start = atomicAdd(count, __popc(bits));
    return __shfl_sync(full_warp, start, 0) + __popc(bits & ((1u << lane) - 1u));
}

struct Counts {
    int retained;
    int saved;
    int available;
    int offsets[batches + 1];
};

// selected[] is strictly increasing. The retained prefix is followed by
// child IDs. A physical source is unused (-1), a donor only (last child
// batch that reads it), or retained (logical ID + batches).
static __global__ void mark_sources(int n, const int* selected, const int* current,
                                    const int* winners, int* source, Counts* counts, const int* active) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    const int live = active ? *active : n;
    if (row >= live) return;
    const int id = selected[row];
    if (id < n) {
        atomicMax(source + current[id], row + batches);
        if (row == live - 1 || selected[row + 1] >= n) counts->retained = row + 1;
    } else {
        const int child = id - n;
        const int batch = row / ((n + batches - 1) / batches);
        atomicMax(source + winners[child & ~1], batch);
        atomicMax(source + winners[child | 1], batch);
    }
}

// Recycle unused slots first, then holes in order of their last read.
// A hole whose final read is in a strictly earlier batch needs no copy.
static __global__ void histogram(int n, const int* source, Counts* counts) {
    const int slot = blockIdx.x * blockDim.x + threadIdx.x;
    // Padding shares the retained tag. No padding lane reserves a hole.
    const int group = slot < n ? min(source[slot] + 1, batches + 1) : batches + 1;
    const unsigned peers = __match_any_sync(full_warp, group);
    if (group <= batches && threadIdx.x % WS == __ffs(peers) - 1)
        atomicAdd(counts->offsets + group, __popc(peers));
}

static __global__ void prefix(Counts* counts) {
    int base = counts->retained;
    for (int& count : counts->offsets) {
        const int size = count;
        count = base;
        base += size;
    }
}

// On the final generation write parents in ascending batches, then
// children in ascending batches. A retained donor is read once when
// placing its parent. Later children use the newly placed parent.
// Negative IDs index the saved rows for same-batch and later reads.
static __global__ void assign_rows(int n, bool last, int* source, int* next,
                                   int* saved, Counts* counts, const int* active, int* spare) {
    const int slot = blockIdx.x * blockDim.x + threadIdx.x;
    const int tag = slot < n ? source[slot] : batches;
    const int id = tag - batches;
    const int rows = (n + batches - 1) / batches;
    bool protect;
    if (last) {
        if (spare) {
            // These slots are neither output rows nor read by any child
            // or survivor. They can safely hold entire endangered donors.
            const bool unused = slot < n && slot >= *active && tag < 0;
            const int pos = reserve(unused, &counts->available);
            if (unused) spare[pos] = slot;
        }
        protect = id >= 0 ? slot < counts->retained && id / rows >= slot / rows
                          : tag >= slot / rows;
    } else {
        const int lane = threadIdx.x % WS;
        const int group = min(tag + 1, batches + 1);
        const unsigned peers = __match_any_sync(full_warp, group);
        const int leader = __ffs(peers) - 1;
        int base = 0;
        if (id < 0 && lane == leader)
            base = atomicAdd(counts->offsets + group, __popc(peers));
        const int hole = __shfl_sync(full_warp, base, leader) + __popc(peers & ((1u << lane) - 1u));
        if (slot < n) next[id >= 0 ? id : hole] = slot;
        protect = id < 0 && tag >= hole / rows;
    }
    const int index = reserve(protect && slot < n, &counts->saved);
    if (slot >= n) return;
    if (protect) saved[index] = slot;
    const int input = protect ? ~index : slot;
    if (last && id >= 0) next[id] = input;
    source[slot] = last && id >= 0 ? id : input;
}

// Move every protected input once, before writing the output prefix.
// Negative entries in next and source previously addressed scratch rows.
static __global__ void save_to_tail(float4* parents, const int* saved, const int* spare, int count) {
    const int i = (blockIdx.x * blockDim.x + threadIdx.x) / WS;
    if (i >= count) return;
    const float4* src = parents + size_t(saved[i]) * (dimensions / 4);
    float4* dst = parents + size_t(spare[i]) * (dimensions / 4);
    for (int j = threadIdx.x % WS; j < dimensions / 4; j += WS) dst[j] = src[j];
}

static __global__ void redirect_donors(int* next, int* source, const int* spare, int retained, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    if (i < retained && next[i] < 0) next[i] = spare[~next[i]];
    if (source[i] < 0) source[i] = spare[~source[i]];
}

// Sizes are measured in scalar columns, always aligned to float4.
struct Slice {
    int width, pass;
};

template<bool Restore>
static __global__ void copy_rows(Slice slice, float4* parents, float4* scratch, const int* rows,
                                 int begin_row, int end_row) {
    const int pitch = slice.width / 4, start = slice.pass * pitch;
    const int width = min(pitch, dimensions / 4 - start);
    const int first = (blockIdx.x * blockDim.x + threadIdx.x) / WS;
    const int step = gridDim.x * blockDim.x / WS;
    for (int i = begin_row + first; i < end_row; i += step) {
        const int id = rows[i];
        const float4* src = id < 0 ? scratch + size_t(~id) * pitch
                                   : parents + size_t(id) * (dimensions / 4) + start;
        float4* dst = Restore ? parents + size_t(i) * (dimensions / 4) + start
                              : scratch + size_t(i) * pitch;
        for (int j = threadIdx.x % WS; j < width; j += WS) dst[j] = src[j];
    }
}

// Address one complete cuRAND Philox block. Offsets count 32-bit words.
// The low two bits select a word for signs. Unaligned float4 inputs use
// cuRAND's own cross-block rotation.
__device__ inline uint4 draw(ull seed, unsigned sequence, ull offset) {
    curandStatePhilox4_32_10_t state;
    curand_init(seed, sequence, offset & ~3ULL, &state);
    return curand4(&state);
}

template<bool Aligned>
__device__ inline float4 uniforms(ull seed, unsigned sequence, ull offset) {
    curandStatePhilox4_32_10_t state;
    curand_init(seed, sequence, Aligned ? offset & ~3ULL : offset, &state);
    return curand_uniform4(&state);
}

__device__ inline unsigned sign(ull seed, unsigned sequence, ull offset) {
    const uint4 bits = draw(seed, sequence, offset);
    return offset & 2 ? (offset & 1 ? bits.w : bits.z) : (offset & 1 ? bits.y : bits.x);
}

__device__ inline const float2* donor(int id, const float2* parents, const float2* scratch,
                                      int pitch, int start) {
    return id < 0 ? scratch + size_t(~id) * pitch
                  : parents + size_t(id) * (dimensions / 2) + start;
}

// A warp owns one child and handles 64 genes per pass. Align half-warps
// to the flattened mutation ballot, even when a group spans two rows or
// two slices. All lanes vote before masking off the adjacent columns.
template<bool Aligned>
static __global__ void __launch_bounds__(128, 8) replay_children(Slice slice, OffspringReplay plan, float2* parents,
                                        const float2* scratch, const float2* bounds,
                                        const int* selected, const int* source, const int* next,
                                        int begin_row, int end_row) {
    if (plan.active) end_row = min(end_row, *plan.active);
    const int pitch = slice.width / 2, start = slice.pass * pitch;
    const int width = min(pitch, dimensions / 2 - start);
    const int lane = threadIdx.x % WS;
    const unsigned half = lane < 16 ? 0xffffu : 0xffff0000u;
    const int first = (blockIdx.x * blockDim.x + threadIdx.x) / WS;
    const int step = gridDim.x * blockDim.x / WS;
    const float threshold = plan.probability / float(dimensions);
    const float power = __fdividef(1.f, 1.f + plan.cross_eta);
    for (int i = begin_row + first; i < end_row; i += step) {
        const unsigned child = selected[i] - plan.n;
        const int a = source[plan.winners[child & ~1u]];
        const int b = source[plan.winners[child | 1u]];
        const float2* p = donor(a, parents, scratch, pitch, start);
        const float2* q = donor(b, parents, scratch, pitch, start);
        const int target = plan.materialize ? i : next[i];
        float2* output = parents + size_t(target) * (dimensions / 2) + start;

        // At N <= 2^25 both the count of float4 groups in the mutation
        // stream and the count of float2 groups in SBX fit in uint32_t.
        const unsigned origin = child * (dimensions / 4) + start / 2;
        const int skip = 2 * int(origin % 8);
        for (int base = -skip; base < width; base += WS) {
            const int col = base + lane;
            const unsigned group = (origin & ~7u) + (base + skip + lane) / 2;
            const unsigned ms = 2 * (group % (stride / 2)) + (lane & 1);
            const ull mo = plan.mutation_offset + 4ULL * (group / (stride / 2));
            const float4 mut = uniforms<Aligned>(plan.seed, ms, mo);
            const bool valid = group < unsigned(plan.n) * (dimensions / 4);
            const bool mx = valid && (mut.x == 1.f ? 0.f : mut.x) < threshold;
            const bool my = valid && (mut.z == 1.f ? 0.f : mut.z) < threshold;
            const bool any = (__ballot_sync(full_warp, mx || my) & half) != 0;
            const bool all = (__ballot_sync(full_warp, !valid || (mx && my)) & half) == half;
            if (col < 0 || col >= width) continue;

            const unsigned j = (child / 2) * (dimensions / 2) + start + col;
            const unsigned seq = j % stride;
            const ull off = plan.cross_offset + 4ULL * (j / stride);
            const float4 r = uniforms<Aligned>(plan.seed, seq, off);
            const unsigned ss = (2 * seq) % stride;
            const ull so = plan.sign_offset + 2 * (j / stride) + (seq >= stride / 2);
            const unsigned sx = sign(plan.seed, ss, so);
            const unsigned sy = sign(plan.seed, ss + 1, so);
            const float2 u = p[col], v = q[col];
            const float2 bx = bounds[2 * (start + col)], by = bounds[2 * (start + col) + 1];
            const float2 x = packed_crossover::cross(u.x, v.x, bx, r.x, r.y, sx, power);
            const float2 y = packed_crossover::cross(u.y, v.y, by, r.z, r.w, sy, power);
            float2 value = child & 1 ? make_float2(x.y, y.y) : make_float2(x.x, y.x);
            if (any) {
                value.x = packed_mutation::mutate_value(value.x, bx, mut.y == 1.f ? 0.f : mut.y,
                                                         mx, all, plan.mutation_eta);
                value.y = packed_mutation::mutate_value(value.y, by, mut.w == 1.f ? 0.f : mut.w,
                                                         my, all, plan.mutation_eta);
            }
            output[col] = value;
        }
    }
}

} // namespace fast_replay

// The caller opts in at initialization so winner IDs and retained parent
// IDs always use the same physical mapping across generations.
inline bool try_fast_replay(const OffspringReplay& plan, float* parents, const float* bounds,
                            const int* selected, cudaStream_t stream) {
    using namespace fast_replay;
    if (!plan.row_map || !plan.workspace || plan.n < WS || plan.d != dimensions || plan.n > (1 << 25) || plan.n % 2 ||
        plan.cross_stride != stride || plan.mutation_stride != stride) return false;

    auto& map = *plan.row_map;
    const int n = plan.n;
    // The tournament pairs are dead and will be regenerated next time.
    // mark_sources is also the last reader of the old physical mapping.
    int* source = plan.workspace;
    auto* counts = reinterpret_cast<Counts*>(source + n);
    int* saved = map.current;
    float* scratch = nullptr;
    CUDA_CHECK(cudaMemsetAsync(source, 0xff, size_t(n) * sizeof(int), stream));
    CUDA_CHECK(cudaMemsetAsync(counts, 0, sizeof(Counts), stream));
    const int blocks = (n + 255) / 256;
    mark_sources<<<blocks, 256, 0, stream>>>(n, selected, map.current, plan.winners, source, counts, plan.active);
    if (!plan.materialize) {
        histogram<<<blocks, 256, 0, stream>>>(n, source, counts);
        prefix<<<1, 1, 0, stream>>>(counts);
    }
    assign_rows<<<blocks, 256, 0, stream>>>(n, plan.materialize, source, map.next, saved, counts,
                                               plan.active, plan.active ? plan.spare : nullptr);
    CUDA_CHECK(cudaGetLastError());

    // Read the sizes once. This bounds both the actual allocation
    // and the number of launches, including generations with no live donors.
    int3 sizes;
    CUDA_CHECK(cudaMemcpyAsync(&sizes, counts, sizeof(sizes), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const int retained = sizes.x, rows = (n + batches - 1) / batches;
    int protected_rows = sizes.y;
    if (protected_rows && sizes.z >= protected_rows) {
        save_to_tail<<<(protected_rows + 7) / 8, 256, 0, stream>>>(
            reinterpret_cast<float4*>(parents), saved, plan.spare, protected_rows);
        redirect_donors<<<blocks, 256, 0, stream>>>(map.next, source, plan.spare, retained, n);
        CUDA_CHECK(cudaGetLastError());
        protected_rows = 0;
    }
    const int capacity = (n / 4) * budget;
    const int groups = std::min(dimensions / 4, capacity / std::max(1, protected_rows));
    const int passes = (dimensions / 4 + groups - 1) / groups;
    const int width = 4 * ((dimensions / 4 + passes - 1) / passes);
    if (protected_rows)
        CUDA_CHECK(cudaMallocFromPoolAsync(&scratch, size_t(protected_rows) * width * sizeof(float), plan.pool, stream));

    constexpr int grid = gpu::models::rtx6000pro::SM_COUNT * 16;
    for (int pass = 0; pass < passes; ++pass) {
        const Slice slice{width, pass};
        auto* data = reinterpret_cast<float4*>(parents);
        auto* temp = reinterpret_cast<float4*>(scratch);
        if (protected_rows)
            copy_rows<false><<<grid, 128, 0, stream>>>(slice, data, temp, saved, 0, protected_rows);
        if (plan.materialize) {
            for (int first = 0; first < retained; first += rows)
                copy_rows<true><<<grid, 128, 0, stream>>>(
                    slice, data, temp, map.next, first, std::min(first + rows, retained));
        }
        auto launch = [&](auto aligned) {
            for (int first = retained / rows * rows; first < n; first += rows)
                replay_children<decltype(aligned)::value><<<grid, 128, 0, stream>>>(
                    slice, plan, reinterpret_cast<float2*>(parents), reinterpret_cast<const float2*>(scratch),
                    reinterpret_cast<const float2*>(bounds), selected, source, map.next,
                    std::max(first, retained), std::min(first + rows, n));
        };
        if ((plan.cross_offset | plan.mutation_offset) & 3u) launch(std::false_type{});
        else launch(std::true_type{});
        CUDA_CHECK(cudaGetLastError());
    }
    if (!plan.materialize) std::swap(map.current, map.next);
    if (scratch) CUDA_CHECK(cudaFreeAsync(scratch, stream));
    return true;
}

} // namespace nsga3
