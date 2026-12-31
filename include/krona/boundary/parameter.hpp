#pragma once

#include <filesystem>
#include <variant>

namespace krona::boundary {

/// @brief One finite TOML number or the path to a single-component CSV profile.
using Parameter = std::variant<double, std::filesystem::path>;

} // namespace krona::boundary
