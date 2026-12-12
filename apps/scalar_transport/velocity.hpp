#pragma once

#include "cli.hpp"

#include <krona/boundary/patches.hpp>
#include <krona/math/vector3.hpp>

namespace krona::apps::scalar_transport {

inline constexpr double gaussian_speed = 0.8;
inline constexpr double axial_advection_speed = 1.0;

/// @brief Identifies the channel cases initialized from exact cell averages.
KOKKOS_INLINE_FUNCTION bool is_axial_advection(Case problem) {
    return problem == Case::smooth_advection || problem == Case::discontinuous_advection ||
           problem == Case::transverse_advection;
}

/// @brief Prescribed velocity at a face centre and time. Customize the custom case here.
template<class Real>
KOKKOS_INLINE_FUNCTION math::Vector3<Real> velocity(Case problem, Real /*x*/, Real /*y*/, Real /*z*/, Real /*time*/) {
    if (problem == Case::gaussian) return {static_cast<Real>(gaussian_speed), Real{0}, Real{0}};
    if (is_axial_advection(problem)) return {static_cast<Real>(axial_advection_speed), Real{0}, Real{0}};
    return {};
}

/// @brief Converts the prescribed velocity to integrated, owner-outward face mass flux.
template<class Real>
struct MassFlux {
    Case problem;
    Real density;
    boundary::PatchRange impermeable;

    template<class Context>
    KOKKOS_INLINE_FUNCTION Real operator()(const Context& c) const {
        // Prescribe an exact zero on impermeable faces, even with rounded mesh normals.
        if constexpr (requires { c.boundary_index; })
            if (c.face >= impermeable.begin && c.face < impermeable.end) return Real{0};
        const auto u = velocity(problem, c.x, c.y, c.z, c.time);
        return density * c.area * (u.x*c.nx + u.y*c.ny + u.z*c.nz);
    }

    /// @brief Uses the same law with sampled coordinates and the point area weight.
    template<class Context>
    KOKKOS_INLINE_FUNCTION Real at_point(const Context& c, std::size_t) const { return (*this)(c); }
};

/// @brief Binds the prescribed velocity to the mesh's boundary patches.
template<class Real>
[[nodiscard]] MassFlux<Real> make_mass_flux(Case problem, Real density, const boundary::PatchCatalog& catalog) {
    if (problem != Case::gaussian && !is_axial_advection(problem)) return {problem, density, {}};
    for (const auto& patch : catalog.patches())
        if (patch.name == "walls") return {problem, density, patch.range};
    mpi::fatal("Scalar transport: advection channel requires the walls patch");
}

} // namespace krona::apps::scalar_transport
