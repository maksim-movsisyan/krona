#pragma once

#include <krona/mesh/host/mesh_part.hpp>

#include <cstdint>
#include <filesystem>
#include <span>

namespace krona::io::boundary_config {

/// @brief Writes an editable TOML BC template on rank 0 using already reduced patch counts.
/// @param mesh Patch names, source types and global face counts.
/// @param output File to write. An empty path disables output.
/// @param global_patch_faces Global face count for each patch in mesh order.
void generate_bc_template_config(const mesh::host::MeshPart& mesh, const std::filesystem::path& output,
                                 std::span<const std::uint64_t> global_patch_faces);

} // namespace krona::io::boundary_config
