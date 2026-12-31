#pragma once

#include <krona/configuration/conversion.hpp>
#include <krona/configuration/detail/toml.hpp>

#include <array>
#include <cstddef>
#include <string>
#include <vector>

namespace krona::configuration::detail {

/// @brief Reads one scalar without implicit string, boolean or floating-to-integer conversions.
/// @tparam T Owning string, boolean, integer or floating-point type.
template<class T>
struct Decoder {
    /// @brief Checks the node kind before converting the value.
    /// @param node Supplied TOML value.
    /// @param path Qualified key for diagnostics.
    /// @return Value in the requested type.
    [[nodiscard]] static T read(const toml::node& node, std::string_view path) {
        const auto where = location(node.source(), path);
        if constexpr (std::same_as<T, std::string>) {
            if (const auto* value = node.as_string()) return value->get();
            throw Error(where + ": expected a string");
        } else if constexpr (std::same_as<T, bool>) {
            if (const auto* value = node.as_boolean()) return value->get();
            throw Error(where + ": expected a boolean");
        } else if constexpr (std::integral<T>) {
            if (const auto* value = node.as_integer()) return checked_integer<T>(value->get(), where);
            throw Error(where + ": expected an integer");
        } else {
            static_assert(std::floating_point<T>, "Unsupported configuration value type");
            if (const auto* value = node.as_integer())
                return checked_real<T>(static_cast<double>(value->get()), where);
            if (const auto* value = node.as_floating_point()) return checked_real<T>(value->get(), where);
            throw Error(where + ": expected a finite number");
        }
    }
};

/// @brief Reads a fixed or variable length array, retaining the index of any invalid component.
/// @tparam Array A std::array or std::vector of decodable values.
template<class Array>
struct ArrayDecoder {
    /// @brief Checks the entire array before returning it to the caller.
    /// @param node Array node.
    /// @param path Qualified key for diagnostics.
    /// @return Converted array in input order.
    [[nodiscard]] static Array read(const toml::node& node, std::string_view path) {
        const auto* values = node.as_array();
        if (!values) throw Error(location(node.source(), path) + ": expected an array");
        Array result{};
        if constexpr (requires { result.resize(values->size()); }) {
            result.resize(values->size());
        } else if (values->size() != result.size()) {
            throw Error(location(node.source(), path) + ": expected " + std::to_string(result.size()) + " entries");
        }
        for (std::size_t i = 0; i < result.size(); ++i)
            result[i] = Decoder<typename Array::value_type>::read(
                (*values)[i], std::string{path} + "[" + std::to_string(i) + "]");
        return result;
    }
};

/// @brief Decodes a fixed-size array.
/// @tparam T Element type.
/// @tparam N Required number of elements.
template<class T, std::size_t N>
struct Decoder<std::array<T, N>> : ArrayDecoder<std::array<T, N>> {};

/// @brief Decodes a variable-size array.
/// @tparam T Element type.
template<class T>
struct Decoder<std::vector<T>> : ArrayDecoder<std::vector<T>> {};

} // namespace krona::configuration::detail
