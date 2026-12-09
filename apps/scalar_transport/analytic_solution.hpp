#pragma once

#include "velocity.hpp"

#include <Kokkos_MathematicalFunctions.hpp>

#include <algorithm>
#include <cmath>
#include <numbers>

namespace krona::apps::scalar_transport {

inline constexpr double gaussian_centre = 1.25;
inline constexpr double gaussian_width = 0.12;
inline constexpr double pulse_left = 0.25;
inline constexpr double pulse_width = 0.5;

[[nodiscard]] inline bool has_analytic_solution(Case problem) noexcept {
    return problem == Case::diffusion || problem == Case::gaussian || problem == Case::smooth_advection;
}

/// @brief Moving coordinate that maps the smooth pulse support to [0, 1].
template<class Real>
KOKKOS_INLINE_FUNCTION Real pulse_coordinate(Real x, Real time) {
    return (x - static_cast<Real>(pulse_left) - static_cast<Real>(smooth_advection_speed) * time) /
           static_cast<Real>(pulse_width);
}

/// @brief Finds the axial intervals for exact averages on the smooth-advection mesh.
inline auto smooth_advection_intervals(const mesh::host::MeshPart& host) {
    std::vector<std::array<double, 2>> intervals(static_cast<std::size_t>(host.n_own));
    for (std::size_t cell = 0; cell < intervals.size(); ++cell) {
        mpi::require(host.cell_type[cell] == mesh::CellType::HEXA,
                     "Scalar transport: smooth_advection requires axis-aligned hexahedra");
        const auto begin = host.cell_nodes_offsets[cell];
        const auto end = host.cell_nodes_offsets[cell + 1];
        const auto point = [&](std::size_t slot) {
            const auto node = static_cast<std::size_t>(host.cell_nodes[slot]);
            return std::array<double, 3>{host.node_x[node], host.node_y[node], host.node_z[node]};
        };
        auto lo = point(begin);
        auto hi = lo;
        for (auto j = begin + 1; j < end; ++j) {
            const auto p = point(j);
            for (std::size_t axis = 0; axis < 3; ++axis) {
                lo[axis] = std::min(lo[axis], p[axis]);
                hi[axis] = std::max(hi[axis], p[axis]);
            }
        }
        std::array<double, 3> tolerance;
        for (std::size_t axis = 0; axis < 3; ++axis)
            tolerance[axis] = 64 * std::numeric_limits<GeometryReal>::epsilon() *
                              std::max(std::abs(lo[axis]), std::abs(hi[axis]));
        for (auto j = begin; j < end; ++j) {
            const auto p = point(j);
            for (std::size_t axis = 0; axis < 3; ++axis)
                mpi::require(std::min(p[axis] - lo[axis], hi[axis] - p[axis]) <= tolerance[axis],
                             "Scalar transport: smooth_advection requires axis-aligned hexahedra");
        }
        intervals[cell] = {lo[0], hi[0]};
    }
    return intervals;
}

/// @brief Exact average of the moving sine-to-the-fourth pulse on an axis-aligned cell.
inline double smooth_advection_average(double left, double right, double time) {
    const auto integral = [](double s) {
        const double pi = std::numbers::pi;
        s = std::clamp(s, 0.0, 1.0);
        return 3.0 * s / 8 - std::sin(2 * pi * s) / (4 * pi) + std::sin(4 * pi * s) / (32 * pi);
    };
    return pulse_width * (integral(pulse_coordinate(right, time)) - integral(pulse_coordinate(left, time))) /
           (right - left);
}

/// @brief Exact centre-point value for the supplied example PDEs with zero source.
template<class Real>
KOKKOS_INLINE_FUNCTION Real analytic_solution(Case problem, Real x, Real, Real, Real time, Real diffusivity) {
    if (problem == Case::diffusion) {
        const Real pi = std::numbers::pi_v<Real>;
        return Kokkos::sin(pi*x) * Kokkos::exp(-pi*pi*diffusivity*time);
    }
    if (problem == Case::smooth_advection) {
        const Real s = pulse_coordinate(x, time);
        if (s <= Real{0} || s >= Real{1}) return Real{0};
        const Real sine = Kokkos::sin(std::numbers::pi_v<Real> * s);
        const Real square = sine * sine;
        return square * square;
    }
    const Real sigma = static_cast<Real>(gaussian_width);
    const Real variance = sigma*sigma + Real{2}*diffusivity*time;
    const Real offset = x - static_cast<Real>(gaussian_centre) - static_cast<Real>(gaussian_speed)*time;
    return sigma/Kokkos::sqrt(variance) * Kokkos::exp(-offset*offset/(Real{2}*variance));
}

} // namespace krona::apps::scalar_transport
