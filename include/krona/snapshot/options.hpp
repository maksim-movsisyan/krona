#pragma once

#include <cstddef>

namespace krona::snapshot {

/// @brief Storage limits for one reader or writer on one rank.
struct Options {
    std::size_t max_scratch_bytes = 0; ///< Zero uses the largest packed device slice. A limit must fit one row.
};

} // namespace krona::snapshot
