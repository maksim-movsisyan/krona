#pragma once

#include <krona/configuration/table.hpp>

#include <cmath>
#include <concepts>
#include <optional>

namespace krona::configuration {

/// @brief Reads a positive count without converting floating-point input to an integer.
/// @param table Settings that contain the count.
/// @param key Count parameter.
/// @param fallback Default count.
/// @return A positive count.
[[nodiscard]] inline int read_positive_integer(const Table& table, std::string_view key, int fallback) {
    const int value = table.value_or(key, fallback);
    table.require(key, value > 0, "expected a positive integer");
    return value;
}

/// @brief Reads the fraction of an update applied to a field.
/// @param table Settings that contain the factor.
/// @param key Relaxation parameter for this field.
/// @param fallback Default factor.
/// @return A factor in (0, 1].
[[nodiscard]] inline double read_relaxation(const Table& table, std::string_view key, double fallback) {
    const auto value = table.value_or(key, fallback);
    table.require(key, value > 0 && value <= 1, "expected a value in (0, 1]");
    return value;
}

/// @brief Determines whether a component can disable both residual targets.
enum class TolerancePolicy { RequirePositive, AllowBothZero };

/// @brief Checks a residual target pair. An absent relative target inherits the positive backend default.
/// @param table Settings that supplied the tolerances.
/// @param relative Fraction of the reference residual, if specified.
/// @param absolute Absolute residual floor.
/// @param policy Whether two explicit zero targets are valid.
inline void check_tolerances(const Table& table, std::optional<double> relative, double absolute,
                             TolerancePolicy policy = TolerancePolicy::RequirePositive) {
    table.require("absolute_tolerance", std::isfinite(absolute) && absolute >= 0, "expected a nonnegative finite value");
    if (!relative) return;
    table.require("relative_tolerance", *relative >= 0 && *relative < 1, "expected a value in [0, 1)");
    if (policy == TolerancePolicy::RequirePositive && *relative == 0 && absolute == 0) {
        const auto key = table.contains("relative_tolerance") ? "relative_tolerance" : "absolute_tolerance";
        table.error(key, "relative and absolute tolerances require at least one nonzero value");
    }
}

/// @brief Reads both stopping criteria directly in the precision used by the residual calculation.
/// @tparam Real Floating-point type of the two residual targets.
/// @param table Settings that contain the tolerances.
/// @param relative Default and selected relative target.
/// @param absolute Default and selected absolute target.
/// @param policy Whether two explicit zero targets are valid.
template<std::floating_point Real>
inline void read_tolerances(const Table& table, Real& relative, Real& absolute,
                            TolerancePolicy policy = TolerancePolicy::RequirePositive) {
    const auto rel = table.value_or("relative_tolerance", relative);
    const auto abs = table.value_or("absolute_tolerance", absolute);
    check_tolerances(table, rel, abs, policy);
    relative = rel;
    absolute = abs;
}

} // namespace krona::configuration
