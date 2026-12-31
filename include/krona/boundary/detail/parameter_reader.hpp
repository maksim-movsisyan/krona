#pragma once

#include <krona/boundary/parameter.hpp>
#include <krona/configuration/value.hpp>

namespace krona::configuration::detail {

/// @brief Decodes both individual parameters and components of mixed numeric and CSV vectors.
template<>
struct Decoder<boundary::Parameter> {
    /// @brief Checks profile paths before any collective file access.
    /// @param node TOML number or string.
    /// @param path Qualified key, including the vector index when applicable.
    /// @return A finite constant or an owning path.
    [[nodiscard]] static boundary::Parameter read(const toml::node& node, std::string_view path) {
        if (!node.is_string()) return Decoder<double>::read(node, path);
        const auto& value = node.as_string()->get();
        if (value.empty() || value.find('\0') != std::string::npos)
            throw Error(location(node.source(), path) + ": expected a nonempty profile path without embedded NULs");
        return std::filesystem::path{value};
    }
};

} // namespace krona::configuration::detail
