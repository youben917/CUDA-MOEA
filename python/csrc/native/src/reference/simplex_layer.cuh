#pragma once

#include <cstddef>
#include <numeric>
#include <vector>

namespace reference_grid {

// Enumerate the validated Das-Dennis layer in the same separator order as
// prev_permutation on a mask of (m-1) bars and h stars. Advancing only the
// bars takes O(m) work per reference, independent of the subdivision count.
inline std::vector<float> simplex_layer(int h, int m, int count) {
    std::vector<float> points(std::size_t(m) * count, 0.f);
    if (h == 1) {
        for (int k = 0; k < m; ++k) points[std::size_t(k) * count + count - 1 - k] = 1.f;
        return points;
    }
    std::vector<int> bar(m + 1);
    std::iota(bar.begin(), bar.end(), -1);
    bar[m] = h + m - 1;
    const float divisions = static_cast<float>(h);
    for (int i = 0; i < count; ++i) {
        for (int k = 0; k < m; ++k) {
            points[std::size_t(k) * count + i] = (bar[k + 1] - bar[k] - 1) / divisions;
        }
        int k = m - 1;
        while (k > 0 && bar[k] + 1 == bar[k + 1]) --k;
        if (!k) break;
        ++bar[k];
        for (int j = k + 1; j < m; ++j) bar[j] = bar[j - 1] + 1;
    }
    return points;
}

} // namespace reference_grid
