#pragma once

#include <krona/math/static_matrix.hpp>
#include <krona/math/symmetric_tensor3.hpp>

#include <limits>
#include <type_traits>

namespace krona::snapshot::detail {

/// @brief Adapts one arithmetic value to the component interface.
/// @tparam T Scalar result type.
/// @param value Evaluated scalar.
/// @return One component.
template<class T> requires std::is_arithmetic_v<T>
KOKKOS_INLINE_FUNCTION auto components(T value) { return Kokkos::Array<T, 1>{value}; }

/// @brief Preserves the caller's component order.
/// @tparam T Scalar type.
/// @tparam N Fixed number of components.
/// @param value Evaluated components.
/// @return Borrowed array, valid for the current evaluation.
template<class T, std::size_t N>
KOKKOS_INLINE_FUNCTION const auto& components(const Kokkos::Array<T, N>& value) { return value; }

/// @brief Orders vector components along the Cartesian axes.
/// @tparam T Vector scalar type.
/// @param value Evaluated vector.
/// @return Components in x, y, z order.
template<class T>
KOKKOS_INLINE_FUNCTION auto components(const math::Vector3<T>& value) {
    return Kokkos::Array<T, 3>{value.x, value.y, value.z};
}

/// @brief Stores the six independent components in KRONA tensor order.
/// @tparam T Tensor scalar type.
/// @param value Evaluated symmetric tensor.
/// @return Components in xx, yy, zz, xy, xz, yz order.
template<class T>
KOKKOS_INLINE_FUNCTION auto components(const math::SymmetricTensor3<T>& value) {
    return Kokkos::Array<T, 6>{value.xx, value.yy, value.zz, value.xy, value.xz, value.yz};
}

/// @brief Flattens a Cartesian matrix in row-major order.
/// @tparam T Matrix scalar type.
/// @param value Evaluated matrix.
/// @return Nine components with the column index varying fastest.
template<class T>
KOKKOS_INLINE_FUNCTION auto components(const math::Matrix3<T>& value) {
    Kokkos::Array<T, 9> result;
    for (std::size_t i = 0; i < 9; ++i) result[i] = value(i / 3, i % 3);
    return result;
}

/// @brief Borrows the row-major storage of a fixed-size matrix.
/// @tparam T Matrix scalar type.
/// @tparam R,C Matrix row and column counts.
/// @param value Evaluated matrix.
/// @return Components in row-major order.
template<class T, std::size_t R, std::size_t C>
KOKKOS_INLINE_FUNCTION const auto& components(const math::StaticMatrix<T, R, C>& value) {
    return value.values;
}

/// @brief Checks the destination range before casting. Floating-point rounding is allowed.
/// @tparam To Output scalar type.
/// @tparam From Input scalar type.
/// @param value One component of a computed result.
/// @return True for finite values within the range of the output type.
template<class To, class From>
KOKKOS_INLINE_FUNCTION bool in_range(From value) {
    static_assert(std::is_arithmetic_v<From>);
    using Target = std::numeric_limits<To>;
    using Source = std::numeric_limits<From>;
    if constexpr (std::is_integral_v<To>) {
        static_assert(std::is_integral_v<From>, "Snapshot: integer output requires integer results");
        if constexpr (Source::is_signed && !Target::is_signed)
            if (value < 0) return false;
        if constexpr (Source::digits > Target::digits) {
            if (value > static_cast<From>(Kokkos::finite_max_v<To>)) return false;
            if constexpr (Source::is_signed && Target::is_signed)
                if (value < static_cast<From>(Kokkos::finite_min_v<To>)) return false;
        }
    } else if constexpr (std::is_floating_point_v<From>) {
        if (!Kokkos::isfinite(value)) return false;
        if constexpr (Source::max_exponent > Target::max_exponent)
            return Kokkos::abs(value) <= static_cast<From>(Kokkos::finite_max_v<To>);
    }
    return true;
}

} // namespace krona::snapshot::detail
