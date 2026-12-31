#pragma once

#include <krona/configuration/error.hpp>

#if __has_include(<toml++/toml.hpp>)
#include <toml++/toml.hpp>
#elif __has_include(<toml++/toml.h>)
#include <toml++/toml.h>
#elif __has_include(<toml.hpp>)
#include <toml.hpp>
#else
#error "Configuration parsing requires toml++"
#endif

#include <string>
#include <string_view>

namespace krona::configuration::detail {

/// @brief Formats the source location and qualified key in the same way for all readers.
/// @param region Location of a value or its nearest existing parent.
/// @param path Qualified path, including array indices.
/// @return Prefix suitable for a configuration diagnostic.
[[nodiscard]] inline std::string location(const toml::source_region& region, std::string_view path) {
    std::string result = region.path && !region.path->empty() ? *region.path : "<memory>";
    if (region.begin.line != 0)
        result += ":" + std::to_string(region.begin.line) + ":" + std::to_string(region.begin.column);
    if (!path.empty()) result.append(" ").append(path);
    return result;
}

/// @brief Appends a literal TOML key, quoting names that contain dots or other special characters.
/// @param parent Path to the containing table.
/// @param key Literal key in that table.
/// @return Unambiguous child path.
[[nodiscard]] inline std::string child_path(std::string_view parent, std::string_view key) {
    std::string path{parent};
    if (!path.empty()) path += '.';
    constexpr auto bare = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-";
    if (!key.empty() && key.find_first_not_of(bare) == std::string_view::npos)
        return path.append(key);
    path += '"';
    for (char c : key) {
        if (c == '"' || c == '\\') path += '\\';
        path += c;
    }
    return path + '"';
}

/// @brief Reports a syntax or file error using the common location format.
/// @param error Diagnostic supplied by toml++.
[[noreturn]] inline void parse_failure(const toml::parse_error& error) {
    throw Error(location(error.source(), {}) + ": " + std::string{error.description()});
}

/// @brief Converts both toml++ error modes to the same local exception.
/// @tparam Parse Callable returning the configured toml++ parse result.
/// @param parse Parses text or a local file.
/// @return Parsed root table.
template<class Parse>
[[nodiscard]] toml::table parse_toml(Parse parse) {
#if TOML_EXCEPTIONS
    try {
        return parse();
    } catch (const toml::parse_error& error) {
        parse_failure(error);
    }
#else
    auto result = parse();
    if (!result) parse_failure(result.error());
    return std::move(result).table();
#endif
}

} // namespace krona::configuration::detail
