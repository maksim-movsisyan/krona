#pragma once

#include <krona/configuration/table.hpp>
#include <krona/numerics/gradient/options.hpp>

namespace krona::configuration {

/// @brief Reads a cell gradient scheme and its interpolation and factorization controls.
/// @param table Gradient settings.
/// @param options Initial defaults and destination for the validated settings.
inline void read_gradient(const Table& table, numerics::gradient::Options& options) {
    using numerics::gradient::Interpolation;
    using numerics::gradient::Scheme;

    auto result = options;
    result.scheme = table.choice("method", options.scheme, {
        {"green_gauss_cell", Scheme::GreenGaussCell}, {"green_gauss_face", Scheme::GreenGaussFace},
        {"least_squares_face", Scheme::LeastSquaresFace}});
    result.interpolation = table.choice("interpolation", options.interpolation, {
        {"arithmetic", Interpolation::Arithmetic}, {"auxiliary_weights", Interpolation::AuxiliaryWeights}});
    result.pivot_tolerance = table.value_or("pivot_tolerance", options.pivot_tolerance);
    table.require("pivot_tolerance", result.pivot_tolerance > 0 && result.pivot_tolerance < 1, "expected a value in (0, 1)");
    options = result;
}

} // namespace krona::configuration
