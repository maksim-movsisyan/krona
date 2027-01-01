#pragma once

#include <filesystem>
#include <string>

namespace krona::configuration::detail {

/// @brief Reads a local file without parsing it.
/// @param file Path opened by the calling process.
/// @return File bytes, including any embedded nulls.
[[nodiscard]] std::string read_text(const std::filesystem::path& file);

} // namespace krona::configuration::detail
