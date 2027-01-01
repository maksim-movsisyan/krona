#pragma once

#include <krona/boundary/parameter.hpp>
#include <krona/boundary/physical/conditions.hpp>

#include <cmath>
#include <optional>
#include <type_traits>

namespace krona::transport::turbulence {

/// @brief A signed scalar carried by incoming fluid. Outflow needs no value.
struct Inflow {
    std::optional<boundary::Parameter<std::double_t>> value; ///< Constant or path to a scalar CSV profile.
};

/// @brief Identifies physical conditions that need a prescribed inlet or ambient value.
/// @tparam Condition Physical condition without its profile wrapper.
/// @tparam Parameter A numeric type or a parameter from the input file.
template<class Condition, class Parameter>
inline constexpr bool requires_inlet =
    std::is_same_v<Condition, boundary::physical::VelocityInlet<Parameter>> ||
    std::is_same_v<Condition, boundary::physical::TotalConditionsInlet<Parameter>> ||
    std::is_same_v<Condition, boundary::physical::SupersonicInlet<Parameter>> ||
    std::is_same_v<Condition, boundary::physical::FarField<Parameter>>;

} // namespace krona::transport::turbulence
