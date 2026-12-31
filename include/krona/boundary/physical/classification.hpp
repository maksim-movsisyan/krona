#pragma once

#include <krona/boundary/physical/configuration.hpp>

namespace krona::boundary::physical {

/// @brief Flow roles needed by wall geometry and transported variables.
enum class Role { NoSlipWall, Inlet, FarField, PressureOutlet, Other };

/// @brief Physical properties independent of the mesh, local face count and profile values.
struct Classification {
    Role role;                                      ///< Determines the treatment of transported variables.
    BackflowMode backflow = BackflowMode::Reject;   ///< Active only on a pressure outlet.
};

/// @brief Classifies numeric and CSV-backed conditions using the same physical type.
/// @param condition Physical configuration before sampling any face values.
/// @return Flow role and physical reverse-flow policy.
[[nodiscard]] inline Classification classify(const ConfigCondition& condition) {
    const auto numeric = []<class C>(const C& data) -> Classification {
        if constexpr (is_no_slip_wall<C, double>) return {Role::NoSlipWall};
        if constexpr (std::is_same_v<C, VelocityInlet<double>> || std::is_same_v<C, TotalConditionsInlet<double>> ||
                      std::is_same_v<C, SupersonicInlet<double>>) return {Role::Inlet};
        if constexpr (std::is_same_v<C, FarField<double>>) return {Role::FarField};
        if constexpr (std::is_same_v<C, PressureOutlet<double>>) return {Role::PressureOutlet, data.backflow.mode};
        return {Role::Other};
    };
    if (const auto* profiles = std::get_if<TabulatedConditionConfig>(&condition))
        return std::visit(numeric, profiles->numeric);
    return std::visit(numeric, condition);
}

} // namespace krona::boundary::physical
