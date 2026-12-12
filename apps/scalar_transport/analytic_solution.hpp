#pragma once

#include "velocity.hpp"

#include <Kokkos_MathematicalFunctions.hpp>
#include <krona/mesh/host/mesh_part.hpp>
#include <krona/mpi/error.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numbers>
#include <vector>

namespace krona::apps::scalar_transport {

inline constexpr double gaussian_centre = 1.25;
inline constexpr double gaussian_width = 0.12;
inline constexpr double pulse_left = 0.25;
inline constexpr double pulse_width = 0.5;

[[nodiscard]] inline bool has_analytic_solution(Case problem) noexcept {
    return problem == Case::diffusion || problem == Case::gaussian || is_axial_advection(problem);
}

/// @brief Cartesian intervals needed to integrate the axial and transverse profiles.
struct AdvectionCellIntervals {
    double left, right, lower, upper;
};

/// @brief Finds the x and y bounds of each owned cell in the advection channel.
inline auto advection_cell_intervals(const mesh::host::MeshPart& host) {
    std::vector<AdvectionCellIntervals> intervals(static_cast<std::size_t>(host.n_own));
    for (std::size_t cell = 0; cell < intervals.size(); ++cell) {
        mpi::require(host.cell_type[cell] == mesh::CellType::HEXA,
                     "Scalar transport: advection pulse cases require axis-aligned hexahedra");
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
                             "Scalar transport: advection pulse cases require axis-aligned hexahedra");
        }
        intervals[cell] = {lo[0], hi[0], lo[1], hi[1]};
    }
    return intervals;
}

/// @brief Exact average of the moving pulse on an axis-aligned cell.
inline double advection_cell_average(Case problem, AdvectionCellIntervals cell, double time) {
    const double left = cell.left, right = cell.right;
    const double displacement = axial_advection_speed * time;
    if (problem == Case::discontinuous_advection) {
        // The rectangular pulse has unit height on its translated support.
        const double pulse_begin = pulse_left + displacement;
        const double pulse_end = pulse_begin + pulse_width;
        const double overlap = std::min(right, pulse_end) - std::max(left, pulse_begin);
        return std::max(0.0, overlap) / (right - left);
    }

    const auto integral = [](double s) {
        const double pi = std::numbers::pi;
        s = std::clamp(s, 0.0, 1.0);
        return 3.0 * s / 8 - std::sin(2 * pi * s) / (4 * pi) + std::sin(4 * pi * s) / (32 * pi);
    };
    const double a = (left - pulse_left - displacement) / pulse_width;
    const double b = (right - pulse_left - displacement) / pulse_width;
    const double axial = pulse_width * (integral(b) - integral(a)) / (right - left);
    if (problem != Case::transverse_advection) return axial;

    const double frequency = 8 * std::numbers::pi;
    const double phase = frequency * (cell.lower + cell.upper) * 0.5;
    const double half_span = frequency * (cell.upper - cell.lower) * 0.5;
    return axial * (1 + 0.8 * std::cos(phase) * std::sin(half_span) / half_span);
}

/// @brief Exact centre-point value for the diffusion and Gaussian examples.
template<class Real>
KOKKOS_INLINE_FUNCTION Real analytic_solution(Case problem, Real x, Real, Real, Real time, Real diffusivity) {
    if (problem == Case::diffusion) {
        const Real pi = std::numbers::pi_v<Real>;
        return Kokkos::sin(pi*x) * Kokkos::exp(-pi*pi*diffusivity*time);
    }
    const Real sigma = static_cast<Real>(gaussian_width);
    const Real variance = sigma*sigma + Real{2}*diffusivity*time;
    const Real offset = x - static_cast<Real>(gaussian_centre) - static_cast<Real>(gaussian_speed)*time;
    return sigma/Kokkos::sqrt(variance) * Kokkos::exp(-offset*offset/(Real{2}*variance));
}

} // namespace krona::apps::scalar_transport
