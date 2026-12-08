#pragma once

#include <krona/config.hpp>
#include <cstdint>

namespace krona::mesh { 

/// @brief Identifies a source patch independently of cell and node index widths.
using PatchId = std::int32_t;
/// @brief Marks an exterior face without a source patch label.
inline constexpr PatchId invalid_patch_id = -1;
/// @brief Marks an absent local neighbour or lookup result.
inline constexpr LocalIndex invalid_local_index = -1;

/// @brief Volume averages of displacement products about the stored cell centroid.
/// @details The symmetric tensor has six independent entries, in units of length squared.
struct CellSecondMoment {
    GeometryReal xx = 0, yy = 0, zz = 0;
    GeometryReal xy = 0, xz = 0, yz = 0;
};

} // namespace krona::mesh
