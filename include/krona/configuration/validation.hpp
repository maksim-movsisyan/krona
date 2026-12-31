#pragma once

#include <krona/configuration/table.hpp>

namespace krona::configuration {

/// @brief Checks mutually exclusive keys without consuming the selected parameter.
/// @param table Table whose components provide alternative inputs.
/// @param keys Distinct key names, for example a uniform value and a snapshot.
/// @return Selected key or an empty optional if all are absent.
[[nodiscard]] inline std::optional<std::string> at_most_one(
    const Table& table, std::initializer_list<std::string_view> keys) {
    std::optional<std::string> selected;
    for (auto key : keys) {
        if (!table.contains(key)) continue;
        if (selected) table.error(key, "mutually exclusive with '" + std::string{*selected} + "'");
        selected = key;
    }
    return selected;
}

/// @brief Requires exactly one supplied alternative. The caller reads its value.
/// @param table Table containing the alternatives.
/// @param keys Distinct key names.
/// @return Selected key from the supplied list.
[[nodiscard]] inline std::string exactly_one(
    const Table& table, std::initializer_list<std::string_view> keys) {
    if (auto key = at_most_one(table, keys)) return *key;
    std::string message = "expected one of";
    for (auto key : keys) message.append(" ").append(key);
    if (keys.size() == 0) throw Error("exactly_one requires at least one candidate");
    table.error(*keys.begin(), message);
}

} // namespace krona::configuration
