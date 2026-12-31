#pragma once

#include <krona/configuration/components/strings.hpp>

#include <filesystem>

namespace krona::configuration {

/// @brief Reads the common snapshot schedule without touching the filesystem.
/// @param table Output settings.
/// @param directory Default and selected destination. An empty default keeps file output disabled.
/// @param every Default and selected interval in accepted steps. Zero selects final output only.
/// @param gradients Default and selected inclusion of Cartesian gradients.
inline void read_output(const Table& table, std::filesystem::path& directory, int& every, bool& gradients) {
    const auto path = read_nonempty_string(table, "directory");
    const auto interval = table.value_or("every", every);
    table.require("every", interval >= 0, "expected a nonnegative interval");
    const auto write_gradients = table.value_or("gradients", gradients);
    if (path) directory = *path;
    every = interval;
    gradients = write_gradients;
}

} // namespace krona::configuration
