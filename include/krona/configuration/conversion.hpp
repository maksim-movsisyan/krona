#pragma once

#include <krona/configuration/error.hpp>

#include <cmath>
#include <concepts>
#include <cstdint>
#include <limits>
#include <string>
#include <string_view>
#include <utility>

namespace krona::configuration {

/// @brief Converts a TOML integer without wrapping or changing its sign.
/// @tparam T Destination integer type other than bool.
/// @param value Signed TOML integer.
/// @param where Source and key for diagnostics.
/// @return Integer in the destination type.
template<std::integral T> requires (!std::same_as<T, bool>)
[[nodiscard]] T checked_integer(std::int64_t value, std::string_view where) {
    if (!std::in_range<T>(value))
        throw Error(std::string{where} + ": integer outside the destination range");
    return static_cast<T>(value);
}

/// @brief Allows normal rounding but rejects nonfinite values, overflow and underflow to zero.
/// @tparam T Floating-point type used by the receiving component.
/// @param value Number read from the input.
/// @param where Source and key for diagnostics.
/// @return Finite number in the destination precision.
template<std::floating_point T>
[[nodiscard]] T checked_real(double value, std::string_view where) {
    if (!std::isfinite(value)) throw Error(std::string{where} + ": expected a finite number");
    if (std::abs(value) > std::numeric_limits<T>::max())
        throw Error(std::string{where} + ": number outside the destination range");
    const auto result = static_cast<T>(value);
    if (result == T{0} && value != 0)
        throw Error(std::string{where} + ": nonzero number rounds to zero in the destination precision");
    return result;
}

} // namespace krona::configuration
