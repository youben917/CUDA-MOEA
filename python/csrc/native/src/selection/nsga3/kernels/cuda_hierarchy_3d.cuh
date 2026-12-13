#pragma once

// Included inside large_fronts. Build a two-level, 32-way range tree
// over the first coordinate. Each node indexes minima of the remaining
// objective for every prefix of the second binned coordinate.
namespace hierarchy_3d {

__device__ float2 warp_min(float2 z) {
    const int lane = threadIdx.x % WS;
    #pragma unroll
    for (int off = 1; off < WS; off *= 2) {
        const float a = __shfl_up_sync(full, z.x, off), b = __shfl_up_sync(full, z.y, off);
        if (lane >= off) z = {fminf(z.x, a), fminf(z.y, b)};
    }
    return z;
}

// The first component caches a prefix minimum along the boundary.
// The second stores the minimum among the current node's left siblings
// and itself. Only the final lane of each group also includes earlier
// groups. The comparison grid propagates both components to all lanes.
template<bool Tree>
__device__ float2 reduce_line(float2 value) {
    __shared__ float2 totals[WS];
    const int lane = threadIdx.x % WS, warp = threadIdx.x / WS;
    float2 z = warp_min(value);
    if (lane == WS - 1) totals[warp] = z;
    __syncthreads();
    if (!warp) {
        const float2 t = lane < blockDim.x / WS ? totals[lane] : make_float2(CUDART_INF_F, CUDART_INF_F);
        totals[lane] = warp_min(t);
    }
    __syncthreads();
    if (warp) {
        const float2 prior = totals[warp - 1];
        z.x = fminf(z.x, prior.x);
        if (!Tree || lane == WS - 1) z.y = fminf(z.y, prior.y);
    }
    return z;
}

// A strict interior covers all bins before x and y. In the transposed
// directory the last complete group and the current partial group
// cover it in at most two reads. For x = 45 use [0, 32) and [32, 45).
// If x is aligned both offsets identify the same complete group.
template<int side>
__device__ float interior(int x, int y, const float* nodes) {
    if (!x || !y) return CUDART_INF_F;
    const float* line = nodes + (y - 1) * side;
    const float local = line[x - 1];
    const int complete = x / WS * WS;
    return complete ? fminf(local, line[complete - 1]) : local;
}

}  // namespace hierarchy_3d
