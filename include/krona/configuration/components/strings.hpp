#pragma once

#include <krona/configuration/table.hpp>

namespace krona::configuration {

/// @brief Reads an optional name or path that must be usable as a C string when supplied.
/// @param table Settings that contain the string.
/// @param key Name or path parameter.
/// @return An owning value or an empty optional when the key is absent.
[[nodiscard]] inline std::optional<std::string> read_nonempty_string(const Table& table, std::string_view key) {
    auto value = table.optional<std::string>(key);
    if (value)
        table.require(key, !value->empty() && value->find('\0') == std::string::npos,
                      "expected a nonempty string without embedded NULs");
    return value;
}

} // namespace krona::configuration
