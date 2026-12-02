#pragma once

namespace krona::linalg {

/// @brief Row or column index in a rank-local algebraic map.
using LocalOrdinal = int;
/// @brief Global ID in the algebraic graph, independent of mesh index width.
using GlobalOrdinal = long long;

} // namespace krona::linalg
