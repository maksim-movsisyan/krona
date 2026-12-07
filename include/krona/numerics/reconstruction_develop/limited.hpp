#pragma once

#include <krona/numerics/reconstruction_develop/face_traces.hpp>

namespace krona::numerics::reconstruction_develop {

/// @brief Scales a scheme's complete increment by a prepared cellwise factor.
/// @tparam Formula Unlimited scheme that was checked when preparing the factors.
/// @tparam Factors Readable field with one shared factor or one factor per variable.
/// @details A factor of zero gives the constant trace. If all factors are zero the wrapped scheme is skipped.
template <class Formula, class Factors>
struct Limited {
    Formula formula;
    Factors factors;

    template <class Visitor>
    void visit_inputs(const Visitor& visit, StencilExtents extent) const {
        detail::visit_formula_inputs(formula, extent, visit);
        visit("factor", factors, extent.base_cells, InputComponents::SharedOrPerVariable);
    }

    template <class Real, class Side, class Values>
    KOKKOS_INLINE_FUNCTION Real increment(const Side& side, const Values& values, std::size_t component) const {
        static_assert(Factors::components == 1 || Factors::components == Values::components);
        const Real factor = cell_factor<Real>(side.cell, component);
        if (factor == Real{0})
            return Real{0};
        return factor * evaluate_increment<Real>(formula, side, values, component);
    }

    template <class Real, class Side, class Values>
    KOKKOS_INLINE_FUNCTION auto increments(const Side& side, const Values& values) const {
        static_assert(Factors::components == 1 || Factors::components == Values::components);
        if constexpr (requires { formula.template increments<Real>(side, values); }) {
            return coupled_increments<Real>(side, values);
        } else {
            return detail::scalar_increments<Real>(*this, side, values,
                                                   std::make_index_sequence<Values::components>{});
        }
    }

private:
    template <class Real, class Side, class Values>
    KOKKOS_INLINE_FUNCTION auto coupled_increments(const Side& side, const Values& values) const {
        Kokkos::Array<Real, Values::components> scales{};
        bool nonzero = false;
        for (std::size_t c = 0; c < Values::components; ++c) {
            scales[c] = cell_factor<Real>(side.cell, c);
            nonzero |= scales[c] != Real{0};
        }
        if (!nonzero)
            return scales;

        const auto deltas = evaluate_increments<Real>(formula, side, values);
        for (std::size_t c = 0; c < Values::components; ++c) {
            if (scales[c] != Real{0})
                scales[c] *= deltas[c];
        }
        return scales;
    }

    template <class Real>
    KOKKOS_INLINE_FUNCTION Real cell_factor(std::size_t cell, std::size_t component) const {
        const Real factor = static_cast<Real>(factors(cell, Factors::components == 1 ? 0 : component));
        KOKKOS_ASSERT(factor >= Real{0} && factor <= Real{1});
        return factor;
    }
};

/// @brief Applies prepared factors to both trace formulas while keeping their respective side providers.
template <class Inner, class Boundary, class Data, class Factors>
auto limited(const FaceTraces<Inner, Boundary, Data>& traces, Factors factors) {
    return FaceTraces{Trace{traces.inner.sides, Limited{traces.inner.formula, factors}},
                      Trace{traces.boundary.sides, Limited{traces.boundary.formula, factors}}, traces.data};
}

namespace detail {
template <class Formula>
inline constexpr bool is_limited = false;

template <class Formula, class Factors>
inline constexpr bool is_limited<Limited<Formula, Factors>> = true;
} // namespace detail

} // namespace krona::numerics::reconstruction_develop
