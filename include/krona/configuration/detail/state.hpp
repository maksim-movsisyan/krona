#pragma once

#include <krona/configuration/detail/toml.hpp>

#include <unordered_map>

namespace krona::configuration::detail {

/// @brief A probe can explain an unused key but cannot consume it on behalf of another reader.
enum class Access { Inspected, Read };

/// @brief Owns immutable TOML nodes and the shared record of successful reads for one document.
struct State {
    const toml::table root;                              ///< Stable node addresses are the identities of keys.
    std::unordered_map<const toml::node*, Access> access; ///< Keys seen by readers across all table handles.

    /// @brief Takes ownership before any handles are created.
    /// @param parsed Parsed document root.
    explicit State(toml::table parsed) : root(std::move(parsed)) {}

    /// @brief Checks every descendant of a selected table, including arrays of tables.
    /// @param table Root of the scope being checked.
    /// @param path Qualified name of that scope.
    /// @param delegated Open child table checked separately by its own readers.
    void finish(const toml::table& table, std::string_view path, const toml::table* delegated = nullptr) const {
        for (const auto& [key, node] : table) {
            const auto name = child_path(path, key.str());
            const auto entry = access.find(&node);
            if (entry == access.end())
                throw Error(location(key.source(), name) + ": unexpected key '" + std::string{key.str()} + "'");
            if (entry->second != Access::Read)
                throw Error(location(key.source(), name) + ": unused parameter");
            if (const auto* child = node.as_table()) {
                if (child != delegated) finish(*child, name);
            } else if (const auto* array = node.as_array(); array && array->is_array_of_tables()) {
                for (std::size_t i = 0; i < array->size(); ++i)
                    finish(*(*array)[i].as_table(), name + "[" + std::to_string(i) + "]");
            }
        }
    }
};

} // namespace krona::configuration::detail
