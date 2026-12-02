#pragma once

#include <krona/linalg/indices.hpp>
#include <krona/mpi/error.hpp>

#include <cstddef>
#include <limits>

namespace krona::linalg::detail {

/// @brief Checks a local count before passing it to an int-based interface.
inline LocalOrdinal local_count(std::size_t count) {
    mpi::require(count <= static_cast<std::size_t>(std::numeric_limits<LocalOrdinal>::max()),
                 "Linalg: local count exceeds int range");
    return static_cast<LocalOrdinal>(count);
}

} // namespace krona::linalg::detail
