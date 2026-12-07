#pragma once

#include <krona/numerics/reconstruction_develop/geometry.hpp>

#include <type_traits>
#include <utility>

namespace krona::numerics::reconstruction_develop {
    
namespace detail {

template <class Real, class Formula, class Side, class Values, std::size_t... C>
KOKKOS_INLINE_FUNCTION auto scalar_increments(const Formula& formula, const Side& side, const Values& values,
                                              std::index_sequence<C...>) {
    return Kokkos::Array<Real, Values::components>{formula.template increment<Real>(side, values, C)...};
}

} // namespace detail

/// @brief Evaluates all corrections relative to side.cell, in field component order.
/// @details A coupled formula can implement increments<Real>(side, values) returning
/// Kokkos::Array<Real, Values::components>. Otherwise the scalar formula is evaluated per component.
template <class Real = ComputeReal, class Formula, class Side, class Values>
KOKKOS_INLINE_FUNCTION auto evaluate_increments(const Formula& formula, const Side& side, const Values& values) {
    static_assert(std::is_floating_point_v<Real> && Values::components > 0);

    if constexpr (requires { formula.template increments<Real>(side, values); }) {
        auto increments = formula.template increments<Real>(side, values);
        static_assert(std::is_same_v<decltype(increments), Kokkos::Array<Real, Values::components>>);
        return increments;
    } else {
        return detail::scalar_increments<Real>(formula, side, values, std::make_index_sequence<Values::components>{});
    }
}

/// @brief Evaluates one correction, using the scalar path when the scheme supplies it.
/// @details A scheme providing both paths must give the same correction for each component.
template <class Real = ComputeReal, class Formula, class Side, class Values>
KOKKOS_INLINE_FUNCTION Real evaluate_increment(const Formula& formula, const Side& side, const Values& values, std::size_t component) {
    static_assert(std::is_floating_point_v<Real> && Values::components > 0);
    KOKKOS_ASSERT(component < Values::components);
    if constexpr (requires { formula.template increment<Real>(side, values, component); })
        return formula.template increment<Real>(side, values, component);
    else
        return evaluate_increments<Real>(formula, side, values)[component];
}

/// @brief Evaluates a full state at the point or prepared stencil described by side.
template <class Real = ComputeReal, class Formula, class Side, class Values>
KOKKOS_INLINE_FUNCTION auto evaluate_side(const Formula& formula, const Side& side, const Values& values) {
    auto state = evaluate_increments<Real>(formula, side, values);
    for (std::size_t c = 0; c < Values::components; ++c)
        state[c] += static_cast<Real>(values(side.cell, c));
    return state;
}

/// @brief Evaluates two explicitly prepared sides using the same formula and value field.
/// @tparam Pair Any pair with left and right descriptors. Each names its own base cell.
template <class Real = ComputeReal, class Formula, class Pair, class Values>
KOKKOS_INLINE_FUNCTION auto evaluate_pair(const Formula& formula, const Pair& sides, const Values& values) {
    return SidePair{evaluate_side<Real>(formula, sides.left, values),
                    evaluate_side<Real>(formula, sides.right, values)};
}

} // namespace krona::numerics::reconstruction_develop
