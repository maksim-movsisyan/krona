#pragma once

#include <krona/fields/field_storage.hpp>
#include <krona/transport/turbulence/wall_units.hpp>

#include <cstdint>

namespace krona::apps::incompressible_solver::detail {

/// @brief Samples the accepted eddy viscosity and its ratio to molecular viscosity.
struct ViscosityOutput {
    fields::FieldStorage<ComputeReal, 1>::const_view_type eddy; ///< Dynamic eddy viscosity.
    ComputeReal mu;                                             ///< Molecular dynamic viscosity.

    /// @brief Fills both results from the same sample in computation precision.
    /// @tparam Output Two scalar destinations in snapshot order.
    /// @param i Owned cell or extended boundary index.
    /// @param out Results for this row.
    template<class Output>
    KOKKOS_INLINE_FUNCTION void operator()(std::size_t i, Output out) const {
        const auto value = eddy(i);
        out.template set<0>(value);
        out.template set<1>(value / mu);
    }
};

/// @brief Evaluates the three wall quantities together, leaving zeros on other patches.
struct WallOutput {
    using FaceArray = Kokkos::View<const GeometryReal*, execution::MemorySpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;

    Kokkos::View<const std::uint8_t*, execution::MemorySpace> wall; ///< Retained no-slip mask in boundary order.
    fields::FieldStorage<StorageReal, 9>::view_type du;             ///< Extended velocity derivatives.
    FaceArray nx, ny, nz;                                          ///< Outward face normals.
    FaceArray height;                                              ///< Normal owner-to-face distance.
    std::size_t cells;                                             ///< First extended boundary entry.
    std::size_t inner;                                             ///< First boundary face in mesh order.
    ComputeReal rho;                                               ///< Density.
    ComputeReal mu;                                                ///< Molecular dynamic viscosity.

    /// @brief Computes the shear, friction velocity and owner height in wall units once per face.
    /// @tparam Output One vector and two scalar destinations in snapshot order.
    /// @param b Local boundary index starting at zero.
    /// @param out Results for this face.
    template<class Output>
    KOKKOS_INLINE_FUNCTION void operator()(std::size_t b, Output out) const {
        transport::turbulence::WallUnits<ComputeReal> value{};
        if (wall(b)) {
            const auto i = cells + b;
            const auto f = inner + b;
            const math::Vector3<GeometryReal> normal{nx(f), ny(f), nz(f)};
            const numerics::viscous::VelocityGradient<ComputeReal> gradient{
                du(i, 0), du(i, 1), du(i, 2), du(i, 3), du(i, 4), du(i, 5), du(i, 6), du(i, 7), du(i, 8)};
            value = transport::turbulence::wall_units(gradient, normal, static_cast<ComputeReal>(height(f)), rho, mu);
            if (!value.valid) return out.fail();
        }
        out.template set<0>(value.shear);
        out.template set<1>(value.friction_velocity);
        out.template set<2>(value.y_plus);
    }
};

} // namespace krona::apps::incompressible_solver::detail
