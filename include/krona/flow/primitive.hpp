#pragma once

#include <krona/math/vector3.hpp>

namespace krona::flow {

/// @brief Primitive flow state with optional temperature.
/// @tparam Real Floating-point type of the stored variables.
/// @tparam Thermal True if the state includes absolute temperature.
template<class Real, bool Thermal>
struct Primitive;

/// @brief Mechanical state with pressure and Cartesian velocity.
/// @tparam Real Floating-point type of the stored variables.
template<class Real>
struct Primitive<Real, false> {
    Real pressure = 0;             ///< Pressure in the flow model's convention.
    math::Vector3<Real> velocity;  ///< Cartesian velocity.
};

/// @brief Thermal state with pressure, Cartesian velocity and absolute temperature.
/// @tparam Real Floating-point type of the stored variables.
template<class Real>
struct Primitive<Real, true> {
    Real pressure = 0;             ///< Pressure in the flow model's convention.
    math::Vector3<Real> velocity;  ///< Cartesian velocity.
    Real temperature = 0;          ///< Absolute temperature.
};

} // namespace krona::flow
