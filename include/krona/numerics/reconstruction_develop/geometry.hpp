#pragma once

#include <krona/execution/types.hpp>
#include <krona/math/symmetric_tensor3.hpp>
#include <krona/math/vector3.hpp>

#include <cstddef>

namespace krona::numerics::reconstruction_develop {

template <class Real = ComputeReal> using Vector = math::Vector3<Real>;
template <class Real = ComputeReal> using SymmetricTensor = math::SymmetricTensor3<Real>;
using math::dot_as;

/// @brief Identifies the point where the caller needs a trace on a mesh face.
/// @tparam Real Precision of the displacement from the face centroid.
template <class Real = GeometryReal>
struct FacePoint {
    std::size_t face;       ///< Local mesh index of the face where the trace is evaluated.
    Vector<Real> offset{};  ///< Displacement from the face centroid. Zero selects the centroid.
    std::size_t slot = 0;   ///< Point index used by providers with data prepared per face point.
};

/// @brief Selects a side of an inner face in mesh orientation.
enum class FaceSide { Owner, Neighbour };

/// @brief Names the base cell of a constant trace.
struct CellSide { 
    std::size_t cell; 
};

/// @brief Locates an arbitrary evaluation point relative to its base cell.
template <class Real = GeometryReal>
struct PointSide {
    std::size_t cell;
    Vector<Real> offset;  ///< Displacement from the base cell centroid to the point.
};

/// @brief Describes a point and the oriented line used by MUSCL and TVD.
template <class Real = GeometryReal>
struct LineSide {
    std::size_t cell;
    std::size_t other;    ///< Value index of the opposite cell or boundary sample.
    Vector<Real> offset;  ///< Displacement from the base cell centroid to the point.
    Vector<Real> span;    ///< Displacement from the base centroid to the opposite sample.
    Real fraction = -1;   ///< Position along span. A negative marker requests orthogonal projection.
};

/// @brief Holds one object for the owner side and one for the neighbour side.
/// @details The objects may be side descriptors or reconstructed states.
template <class Left, class Right = Left>
struct SidePair {
    Left left;
    Right right;
};

/// @brief Upper bounds on the indices read by a stencil, expressed as required array lengths.
/// @details Stay conservative for the covered faces and points. A cell limiter may narrow
/// base_cells to its owned range, while value_entries continues to cover every other sample.
struct StencilExtents {
    std::size_t base_cells = 0;     ///< Covers the base cell indices used by this trace.
    std::size_t value_entries = 0;  ///< Covers other samples, including ghost and physical-face values.
};

/// @brief Specifies how an input's component count is checked against the reconstructed field.
enum class InputComponents {
    Any,                  ///< Skip the component-count check for this input.
    PerVariable,          ///< Require one input component per reconstructed variable.
    SharedOrPerVariable,  ///< Allow one shared component or one per reconstructed variable.
};

/// @brief Default context for stencils that carry their own data.
struct NoStencilData {};

} // namespace krona::numerics::reconstruction_develop
