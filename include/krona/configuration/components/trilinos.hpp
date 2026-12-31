#pragma once

#include <krona/configuration/components/controls.hpp>
#include <krona/configuration/components/strings.hpp>
#include <krona/linalg/solver_options.hpp>

namespace krona::configuration {

/// @brief Reads explicit Belos and Ifpack2 overrides without loading a linear algebra backend.
/// @param table Trilinos settings inside a linear solver table.
/// @param options Initial defaults and destination. Omitted overrides retain their optional state.
inline void read_trilinos(const Table& table, linalg::TrilinosOptions& options) {
    auto result = options;
    if (auto name = read_nonempty_string(table, "orthogonalization"))
        result.orthogonalization = std::move(name);
    if (auto type = read_nonempty_string(table, "relaxation_type"))
        result.relaxation_type = std::move(type);
    if (const auto sweeps = table.optional<int>("relaxation_sweeps")) {
        table.require("relaxation_sweeps", *sweeps > 0, "expected a positive sweep count");
        result.relaxation_sweeps = *sweeps;
    }
    if (const auto damping = table.optional<double>("relaxation_damping")) {
        table.require("relaxation_damping", *damping > 0, "expected a positive damping factor");
        result.relaxation_damping = *damping;
    }
    if (const auto fill = table.optional<int>("rbiluk_level_of_fill")) {
        table.require("rbiluk_level_of_fill", *fill >= 0, "expected a nonnegative fill level");
        result.rbiluk_level_of_fill = *fill;
    }
    result.preconditioner_update_every =
        read_positive_integer(table, "preconditioner_update_every", options.preconditioner_update_every);
    options = std::move(result);
}

} // namespace krona::configuration
