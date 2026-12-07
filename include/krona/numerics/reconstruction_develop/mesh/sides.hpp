#pragma once

#include <krona/numerics/reconstruction_develop/mesh/stencil_data.hpp>

namespace krona::numerics::reconstruction_develop {

/// @brief Supplies donor cell indices, with no geometry loads.
struct CellSides {
    template <class Data, class Point>
    KOKKOS_INLINE_FUNCTION CellSide inner_side(const Data& data, const Point& point, FaceSide side) const {
        KOKKOS_ASSERT(point.face < data.inner_face_count());
        return CellSide{side == FaceSide::Owner
                        ? data.owner(point.face)
                        : data.neighbour(point.face)};
    }

    template <class Data, class Point>
    KOKKOS_INLINE_FUNCTION CellSide boundary_side(const Data& data, const Point& point) const {
        return CellSide{data.boundary_cell(point.face)};
    }

    template <class Data>
    StencilExtents inner_extents(const Data& data) const { return data.inner_extents(); }

    template <class Data>
    StencilExtents boundary_extents(const Data& data) const { return data.boundary_extents(); }
};

/// @brief Supplies cell-relative point offsets for linear and quadratic Taylor schemes.
struct PointSides : CellSides {
    template <class Data, class Point>
    KOKKOS_INLINE_FUNCTION auto inner_side(const Data& data, const Point& point, FaceSide side) const {
        const auto base = CellSides::inner_side(data, point, side);
        return point_side(data, point, base.cell, data.face_centre(point.face));
    }

    template <class Data, class Point>
    KOKKOS_INLINE_FUNCTION auto inner_pair(const Data& data, const Point& point) const {
        const auto centre = data.face_centre(point.face);
        const auto left = CellSides::inner_side(data, point, FaceSide::Owner);
        const auto right = CellSides::inner_side(data, point, FaceSide::Neighbour);
        return SidePair{point_side(data, point, left.cell, centre), point_side(data, point, right.cell, centre)};
    }

    template <class Data, class Point>
    KOKKOS_INLINE_FUNCTION auto boundary_side(const Data& data, const Point& point) const {
        const auto base = CellSides::boundary_side(data, point);
        return point_side(data, point, base.cell, data.face_centre(point.face));
    }

private:
    template <class Data, class Point, class Real>
    KOKKOS_INLINE_FUNCTION static auto point_side(const Data& data, const Point& point, std::size_t cell,
                                                  Vector<Real> face_centre) {
        return PointSide<Real>{cell, (face_centre - data.cell_centre(cell)) + math::cast<Real>(point.offset)};
    }
};

/// @brief Supplies oriented cell-to-cell and cell-to-boundary lines for MUSCL and TVD.
struct LineSides : CellSides {
    template <class Data, class Point>
    KOKKOS_INLINE_FUNCTION auto inner_pair(const Data& data, const Point& point) const {
        using Real = typename Data::real_type;
        const auto owner = data.owner(point.face);
        const auto neighbour = data.neighbour(point.face);
        const auto origin = data.cell_centre(owner);
        const auto span = data.cell_centre(neighbour) - origin;
        const auto offset = (data.face_centre(point.face) - origin) + math::cast<Real>(point.offset);

        // Intersect the centre-to-centre line with the plane through the evaluation point.
        // Both traces use the same fraction, even when evaluated in separate calls.
        const auto normal = data.face_normal(point.face);
        const Real denominator = math::dot(span, normal);
        KOKKOS_ASSERT(denominator != Real{0});
        const Real fraction = math::dot(offset, normal) / denominator;
        KOKKOS_ASSERT(fraction >= Real{0} && fraction <= Real{1});
        return SidePair{LineSide<Real>{owner, neighbour, offset, span, fraction},
                        LineSide<Real>{neighbour, owner, offset - span, -span, Real{1} - fraction}};
    }

    template <class Data, class Point>
    KOKKOS_INLINE_FUNCTION auto inner_side(const Data& data, const Point& point, FaceSide side) const {
        const auto pair = inner_pair(data, point);
        return side == FaceSide::Owner ? pair.left : pair.right;
    }

    template <class Data, class Point>
    KOKKOS_INLINE_FUNCTION auto boundary_side(const Data& data, const Point& point) const {
        using Real = typename Data::real_type;
        const auto cell = data.boundary_cell(point.face);
        const auto span = data.face_centre(point.face) - data.cell_centre(cell);
        // The boundary value is sampled at the centroid. A skew correction moves it to the requested point.
        return LineSide<Real>{cell, data.boundary_sample(point.face), span + math::cast<Real>(point.offset),
                              span, Real{1}};
    }

    template <class Data>
    StencilExtents inner_extents(const Data& data) const {
        const auto extent = data.inner_extents();
        return {extent.base_cells, extent.base_cells};  // The opposite cell can be a ghost.
    }

    template <class Data>
    StencilExtents boundary_extents(const Data& data) const { return data.boundary_extents(true); }
};

} // namespace krona::numerics::reconstruction_develop
