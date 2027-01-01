#include <krona/transport/turbulence/boundary/sa_config.hpp>
#include <krona/boundary/decode_conditions.hpp>

namespace krona::transport::turbulence::sa {
namespace {

namespace ph = boundary::physical;

/// @brief Reads the incoming working variable where the physical condition permits it.
/// @param patch Labelled or unlabelled patch settings.
/// @param flow Physical condition on this patch.
/// @return An empty inflow for walls, symmetry and outlets without a prescribed value.
Inflow read_inflow(configuration::Section patch, const ph::ConfigCondition& flow) {
    const bool required = std::visit([](const auto& condition) {
        return requires_inlet<std::remove_cvref_t<decltype(condition)>, ph::InputParameter>;
    }, flow);
    const auto* outlet = std::get_if<ph::PressureOutlet<ph::InputParameter>>(&flow);
    if (!patch.contains("turbulence")) {
        if (required) patch.fail("SA requires turbulence.nu_tilde on each inlet and far field");
        return {};
    }

    auto settings = patch.section("turbulence");
    const auto value = settings.get("nu_tilde");
    if (!required && !outlet)
        value.fail("nu_tilde is only prescribed at an inlet, far field or pressure outlet");
    if (outlet && outlet->backflow.mode == ph::BackflowMode::Reject)
        value.fail("the physical pressure outlet forbids backflow");
    auto parameter = boundary::read_parameter<std::double_t>(value);
    settings.require_all_read();
    return {std::move(parameter)};
}

} // namespace

Configuration decode_config(const boundary::Configuration& input, const ph::Configuration& flow) {
    return boundary::decode_conditions<Inflow>(input, flow, read_inflow);
}

} // namespace krona::transport::turbulence::sa
