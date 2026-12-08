#pragma once

#include <krona/numerics/reconstruction_develop/detail/validation.hpp>
#include <krona/numerics/reconstruction_develop/evaluate.hpp>

namespace krona::numerics::reconstruction_develop {

/// @brief Binds a reconstruction formula to the source of its side descriptors (e.g CellCides, PointCides, LineSides from mesh/sides.hpp)
/// @tparam Sides Provider of the descriptors consumed by Formula. Inner and boundary providers can differ.
/// @tparam Formula Reconstruction scheme type, such as FirstOrder or Linear<Gradients>.
template <class Sides, class Formula>
struct Trace {
    Sides sides;      ///< Builds the side descriptors used by the formula.
    Formula formula;  ///< Scheme instance with its inputs, if any.
};

/// @brief Reconstructs states or increments at points on inner and domain boundary faces.
/// @tparam Inner Trace whose provider implements inner_side(data, point, side) and inner_extents(data).
/// It can also supply inner_pair(data, point) to share work between the two sides.
/// @tparam Boundary Trace whose provider implements boundary_side(data, point) and boundary_extents(data).
/// @tparam Data Shared context for the two providers, such as borrowed mesh arrays, typically StencilData.
/// @details Values are passed to evaluation, so the same setup can also be used to prepare limiters.
/// The boundary trace is based in the adjacent cell. The caller applies the physical condition.
template <class Inner, class Boundary, class Data = NoStencilData>
struct FaceTraces {
    Inner inner;
    Boundary boundary;
    [[no_unique_address]] Data data{};

    /// @brief Evaluates both traces at the same point on an inner face.
    template <class Real = ComputeReal, class Values, class Point>
    KOKKOS_INLINE_FUNCTION auto inner_values(const Values& values, const Point& point) const {
        if constexpr (requires { inner.sides.inner_pair(data, point); }) {
            return evaluate_pair<Real>(inner.formula, inner.sides.inner_pair(data, point), values);
        } else {
            const auto sides = SidePair{inner.sides.inner_side(data, point, FaceSide::Owner),
                                        inner.sides.inner_side(data, point, FaceSide::Neighbour)};
            return evaluate_pair<Real>(inner.formula, sides, values);
        }
    }

    /// @brief Evaluates the adjacent cell's trace at a point on a physical face.
    template <class Real = ComputeReal, class Values, class Point>
    KOKKOS_INLINE_FUNCTION auto boundary_values(const Values& values, const Point& point) const {
        return evaluate_side<Real>(boundary.formula, boundary.sides.boundary_side(data, point), values);
    }

    /// @brief Returns one component of the increment on the requested inner side.
    template <class Real = ComputeReal, class Values, class Point>
    KOKKOS_INLINE_FUNCTION Real inner_increment(const Values& values, const Point& point, FaceSide side,
                                                std::size_t component) const {
        return evaluate_increment<Real>(inner.formula, inner.sides.inner_side(data, point, side), values,
                                        component);
    }

    /// @brief Returns one component of the increment on the adjacent side of a physical face.
    template <class Real = ComputeReal, class Values, class Point>
    KOKKOS_INLINE_FUNCTION Real boundary_increment(const Values& values, const Point& point,
                                                   std::size_t component) const {
        return evaluate_increment<Real>(boundary.formula, boundary.sides.boundary_side(data, point), values,
                                        component);
    }

    /// @brief Passes the exact formula and descriptor used by the inner-face evaluation to a device callable.
    template <class Point, class Visitor>
    KOKKOS_INLINE_FUNCTION void visit_inner(const Point& point, FaceSide side, const Visitor& visit) const {
        visit(inner.formula, inner.sides.inner_side(data, point, side));
    }

    /// @brief Passes the exact formula and descriptor used by the boundary evaluation to a device callable.
    template <class Point, class Visitor>
    KOKKOS_INLINE_FUNCTION void visit_boundary(const Point& point, const Visitor& visit) const {
        visit(boundary.formula, boundary.sides.boundary_side(data, point));
    }

    /// @brief Validates the inner trace and its value and scheme-input extents before launching work.
    template <class Exec, class Values>
    void validate_inner(const Values& values) const {
        validate_trace<Exec>(inner, values, inner.sides.inner_extents(data));
    }

    /// @brief Validates the boundary trace without requiring values read only on inner faces.
    template <class Exec, class Values>
    void validate_boundary(const Values& values) const {
        validate_trace<Exec>(boundary, values, boundary.sides.boundary_extents(data));
    }

    /// @brief Reports borrowed formula inputs and their extents on the named side of the domain.
    /// @details The host visitor receives (name, provider, extent), optionally followed by InputComponents.
    template <class Visitor>
    void visit_inputs(const Visitor& visit, bool with_boundary) const {
        detail::visit_formula_inputs(inner.formula, inner.sides.inner_extents(data), visit);
        if (with_boundary)
            detail::visit_formula_inputs(boundary.formula, boundary.sides.boundary_extents(data), visit);
    }

    /// @brief Validates the traces before a cell kernel that only evaluates bases below owned_end.
    /// @details Other value indices remain unrestricted, including distant ghosts and boundary samples.
    template <class Exec, class Values>
    void validate_owned(const Values& values, std::size_t owned_end) const {
        auto inner_extent = inner.sides.inner_extents(data);
        auto boundary_extent = boundary.sides.boundary_extents(data);
        inner_extent.base_cells = Kokkos::min(inner_extent.base_cells, owned_end);
        boundary_extent.base_cells = Kokkos::min(boundary_extent.base_cells, owned_end);
        validate_trace<Exec>(inner, values, inner_extent);
        validate_trace<Exec>(boundary, values, boundary_extent);
    }

private:
    template <class Exec, class Binding, class Values>
    static void validate_trace(const Binding& binding, const Values& values, StencilExtents extent) {
        detail::require_accessible<Exec, Data>();
        detail::require_accessible<Exec, decltype(binding.sides)>();
        detail::validate_values<Exec>(values, Kokkos::max(extent.base_cells, extent.value_entries));
        detail::validate_formula<Exec, Values::components>(binding.formula, extent);
    }
};

} // namespace krona::numerics::reconstruction_develop
