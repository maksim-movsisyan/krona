#pragma once

#include <krona/configuration/components/controls.hpp>
#include <krona/numerics/time/scheme.hpp>

namespace krona::configuration {

/// @brief Reads physical time controls shared by unsteady and steady runs.
/// @details The solver owns the scheme and step size. The application owns the number of steps.
///          Steady runs keep the caller's dormant step size and count.
/// @param table Physical time settings.
/// @param scheme Default and selected time discretization.
/// @param dt Default and selected step size.
/// @param steps Default and selected number of physical steps.
inline void read_time(const Table& table, numerics::time::Scheme& scheme, double& dt, int& steps) {
    using numerics::time::Scheme;
    const auto selected = table.choice("scheme", scheme, {
        {"steady", Scheme::Steady}, {"backward_euler", Scheme::BackwardEuler}, {"bdf2", Scheme::Bdf2}});
    if (selected == Scheme::Steady) {
        table.require("dt", !table.contains("dt"), "steady time integration takes no step size");
        table.require("steps", !table.contains("steps"), "steady time integration takes no step count");
    } else {
        const auto step = table.value_or("dt", dt);
        table.require("dt", step > 0, "expected a positive time step");
        steps = read_positive_integer(table, "steps", steps);
        dt = step;
    }
    scheme = selected;
}

} // namespace krona::configuration
