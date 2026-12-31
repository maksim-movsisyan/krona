#pragma once

#include <krona/configuration/table.hpp>
#include <krona/numerics/reconstruction/options.hpp>

namespace krona::configuration {

/// @brief Cell limiters available to an operator. Either set permits disabling the limiter.
enum class CellLimiterSupport { BarthJespersenOnly, BarthJespersenAndVenkatakrishnan };

/// @brief Selects a slope-ratio limiter for a TVD reconstruction.
/// @param table Reconstruction settings.
/// @param fallback Limiter supplied by the caller.
/// @return The selected limiter.
[[nodiscard]] inline numerics::reconstruction::RatioLimiter read_tvd_limiter(const Table& table, 
                                                                             numerics::reconstruction::RatioLimiter fallback) {
    using numerics::reconstruction::RatioLimiter;
    return table.choice("tvd_limiter", fallback, {
        {"minmod", RatioLimiter::Minmod}, {"superbee", RatioLimiter::Superbee},
        {"monotonized_central", RatioLimiter::MonotonizedCentral}, {"van_leer", RatioLimiter::VanLeer},
        {"van_albada", RatioLimiter::VanAlbada}, {"koren", RatioLimiter::Koren}});
}

/// @brief Selects a cell limiter and checks support for the effective choice.
/// @param table Reconstruction settings.
/// @param fallback Limiter supplied by the caller.
/// @param support Limiters available for the reconstructed field.
/// @return The selected limiter.
[[nodiscard]] inline numerics::reconstruction::CellLimiter read_cell_limiter(
    const Table& table, numerics::reconstruction::CellLimiter fallback, CellLimiterSupport support) {
    using numerics::reconstruction::CellLimiter;
    const auto selected = table.choice("cell_limiter", fallback, {
        {"none", CellLimiter::None}, {"barth_jespersen", CellLimiter::BarthJespersen},
        {"venkatakrishnan", CellLimiter::Venkatakrishnan}});
    if (support == CellLimiterSupport::BarthJespersenOnly)
        table.require("cell_limiter", selected != CellLimiter::Venkatakrishnan, "venkatakrishnan is unavailable");
    return selected;
}

/// @brief Reads face reconstruction and rejects explicit controls unused by the selected method.
/// @param table Reconstruction settings.
/// @param options Initial defaults and destination for the validated settings.
/// @param support Cell limiters implemented by the caller.
inline void read_reconstruction(const Table& table, numerics::reconstruction::Options& options,
                                CellLimiterSupport support = CellLimiterSupport::BarthJespersenAndVenkatakrishnan) {
    using numerics::reconstruction::CellLimiter;
    using numerics::reconstruction::Method;

    auto result = options;
    result.method = table.choice("method", options.method, {
        {"first_order", Method::FirstOrder}, {"linear", Method::Linear}, {"muscl_kappa", Method::MusclKappa},
        {"tvd", Method::Tvd}, {"quadratic", Method::Quadratic}});
    const bool muscl = result.method == Method::MusclKappa;
    const bool tvd = result.method == Method::Tvd;
    table.require("kappa", muscl || !table.contains("kappa"), "requires muscl_kappa");
    table.require("tvd_limiter", tvd || !table.contains("tvd_limiter"), "requires tvd");
    table.require("skew_correction", muscl || tvd || !table.contains("skew_correction"), "requires muscl_kappa or tvd");

    if (muscl) {
        result.kappa = table.value_or("kappa", options.kappa);
        table.require("kappa", result.kappa >= -1 && result.kappa <= 1, "expected a value in [-1, 1]");
    }
    if (tvd) result.tvd_limiter = read_tvd_limiter(table, options.tvd_limiter);
    if (muscl || tvd) result.skew_correction = table.value_or("skew_correction", options.skew_correction);

    result.cell_limiter = read_cell_limiter(table, options.cell_limiter, support);
    table.require("cell_limiter", result.cell_limiter == CellLimiter::None || result.reconstructs(),
                  "requires a high-order reconstruction");
    if (result.cell_limiter == CellLimiter::Venkatakrishnan) {
        result.regularization = table.value_or("regularization", options.regularization);
        table.require("regularization", result.regularization >= 0, "expected a nonnegative value");
    } else {
        table.require("regularization", !table.contains("regularization"), "requires venkatakrishnan");
    }
    options = result;
}

} // namespace krona::configuration
