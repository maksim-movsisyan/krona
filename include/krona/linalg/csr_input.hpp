#pragma once

#include <krona/linalg/indices.hpp>

#include <cstddef>
#include <vector>

namespace krona::linalg {

/// @brief Host CSR input in owned-row order, with global column IDs.
/// A row or entry can represent a dense block when used to build a BSR matrix.
struct CsrInput {
    std::vector<std::size_t> row_offsets;   ///< Start of each owned row, plus the end of the last row.
    std::vector<GlobalOrdinal> column_gids; ///< Column global IDs in input order, including remote global IDs.
};

} // namespace krona::linalg
