#pragma once

#include <krona/configuration/table.hpp>

#include <filesystem>

namespace krona::configuration {

/// @brief Owns one locally parsed document. Every table handle shares its read history.
class Document {
public:
    /// @brief Parses a complete input without MPI or filesystem access.
    /// @param text TOML input. The document owns all parsed values.
    /// @param source File name or diagnostic label.
    /// @return Document ready for composition.
    [[nodiscard]] static Document parse(std::string_view text, std::string_view source = {}) {
        return Document(detail::parse_toml([&] { return toml::parse(text, source); }));
    }

    /// @brief Reads a local file on the calling process only.
    /// @param file TOML path.
    /// @return Locally parsed document.
    [[nodiscard]] static Document parse_file(const std::filesystem::path& file) {
        return Document(detail::parse_toml([&] { return toml::parse_file(file.string()); }));
    }

    /// @brief Opens the document root without copying the tree.
    /// @return Handle that remains valid after the Document leaves scope.
    [[nodiscard]] Table root() const { return Table(state_, state_->root, {}); }

private:
    /// @brief Installs a parsed tree at its final address.
    /// @param root Parsed root table.
    explicit Document(toml::table root) : state_(std::make_shared<detail::State>(std::move(root))) {}

    std::shared_ptr<detail::State> state_; ///< Shared ownership with readers of any subtree.
};

} // namespace krona::configuration
