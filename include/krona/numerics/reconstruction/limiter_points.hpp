#pragma once

#include <krona/numerics/reconstruction/limited.hpp>

namespace krona::numerics::reconstruction {

/// @brief Selects one trace evaluation to check when limiting its base cell.
template <class Point = FacePoint<>>
struct FaceCheckPoint {
    Point point;
    bool boundary = false;
    FaceSide side = FaceSide::Owner;  ///< Ignored for boundary faces.
};

/// @brief Checks the formulas and points used for the actual face evaluations.
/// @tparam Traces FaceTraces with the unlimited schemes bound to their side providers.
template <class Traces>
struct FaceChecks {
    Traces traces;

    template <class Point, class Visitor>
    KOKKOS_INLINE_FUNCTION void visit_point(const FaceCheckPoint<Point>& check, const Visitor& visit) const {
        if (check.boundary)
            traces.visit_boundary(check.point, visit);
        else
            traces.visit_inner(check.point, check.side, visit);
    }

    template <class Exec, class Values>
    void validate(const Values& values, std::size_t owned_end) const {
        static_assert(!detail::is_limited<decltype(traces.inner.formula)> &&
                      !detail::is_limited<decltype(traces.boundary.formula)>,
                      "Prepare factors from the unlimited schemes");
        traces.template validate_owned<Exec>(values, owned_end);
    }
};

/// @brief Evaluates the face limiter at every quadrature point of each incident face.
template<class Traces, class Rule>
struct QuadratureFaceChecks {
    Traces traces;
    Rule quadrature;

    template<class Point, class Visitor>
    KOKKOS_INLINE_FUNCTION void visit_point(const FaceCheckPoint<Point>& check, const Visitor& visit) const {
        const auto face = check.point.face;
        const auto count = quadrature.point_count(face);
        const FaceChecks checks{traces};
        for (std::size_t slot = 0; slot < count; ++slot) {
            const auto q = quadrature.point(face, slot);
            checks.visit_point(FaceCheckPoint{FacePoint<>{face, q.offset, slot}, check.boundary, check.side}, visit);
        }
    }

    template<class Exec, class Values>
    void validate(const Values& values, std::size_t owned_end) const {
        detail::require_accessible<Exec, Rule>();
        FaceChecks{traces}.template validate<Exec>(values, owned_end);
    }
};

/// @brief Checks one formula at arbitrary prepared cell-relative points.
/// @tparam Formula Unlimited formula accepting the point descriptors returned by the cell stencil.
template <class Formula>
struct PointChecks {
    Formula formula;
    std::size_t value_entries = 0;  ///< Length covering all additional samples used by the point descriptors.

    template <class Side, class Visitor>
    KOKKOS_INLINE_FUNCTION void visit_point(const Side& side, const Visitor& visit) const {
        visit(formula, side);
    }

    template <class Exec, class Values>
    void validate(const Values& values, std::size_t owned_end) const {
        static_assert(!detail::is_limited<Formula>, "Prepare factors from the unlimited scheme");
        detail::validate_values<Exec>(values, Kokkos::max(owned_end, value_entries));
        detail::validate_formula<Exec, Values::components>(formula, {owned_end, value_entries});
    }
};

} // namespace krona::numerics::reconstruction
