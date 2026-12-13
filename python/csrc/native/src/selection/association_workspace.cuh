#pragma once

#include <cstddef>

namespace cuda_moea::detail {

// Keep a direct exhaustive comparison fast for small problems. Switch to
// bounded slabs when the two temporary tile arrays would exceed 32 MiB.
inline bool batch_association(int rows, int references) {
    return std::size_t(rows) * ((references - 1) / 256 + 1) > (1u << 22);
}

} // namespace cuda_moea::detail
