#pragma once

#include <krona/configuration/section.hpp>
#include <filesystem>

namespace krona::transport::config {

/// @brief Reads a restart path and rejects mixing a snapshot with initial fields.
/// @param initial Initial state section.
/// @param path Destination for the snapshot path.
/// @return True for a restart. Otherwise read the uniform fields from the same section.
[[nodiscard]] bool read_snapshot(configuration::Section& initial, std::filesystem::path& path);

} // namespace krona::transport::config
