#include <krona/transport/turbulence/boundary/config.hpp>
#include <krona/boundary/detail/parameter_reader.hpp>
#include <krona/boundary/patch_document.hpp>
#include <krona/boundary/physical/classification.hpp>
#include <krona/configuration/file.hpp>

namespace krona::transport::turbulence {
namespace {

namespace ph = boundary::physical;
using configuration::Table;

/// @brief Selects the only scope in which incoming turbulence data are meaningful.
/// @param patch Physical patch including its optional backflow settings.
/// @param flow Physical role and reverse-flow policy.
/// @return Required inlet data, optional reverse-flow data or no incoming fields.
[[nodiscard]] std::optional<Table> incoming(const Table& patch, ph::Classification flow) {
    if (flow.role == ph::Role::Inlet || flow.role == ph::Role::FarField)
        return patch.table("turbulence");
    patch.require("turbulence", !patch.contains("turbulence"), "only an inlet or far field accepts turbulence here");
    if (flow.role != ph::Role::PressureOutlet) return {};
    const auto reverse = patch.optional_table("backflow");
    if (!reverse) return {};
    if (flow.backflow == ph::BackflowMode::Reject) {
        reverse->require("turbulence", !reverse->contains("turbulence"), "REJECT forbids incoming turbulence data");
        return {};
    }
    return reverse->optional_table("turbulence");
}

/// @brief Reads a signed scalar owned by the selected model.
/// @param patch,values Physical patch and the selected incoming data, if prescribed.
/// @param id,field Mesh patch ID and model variable name.
/// @param result Collected constants and deferred CSV paths.
void read_field(const Table& patch, const std::optional<Table>& values, std::int64_t id,
                std::string_view field, IncomingField& result) {
    if (const auto scalar = patch.optional_table("scalar"))
        scalar->require(field, !scalar->contains(field), "field already belongs to the turbulence model");
    if (values) result.emplace(id, values->required<boundary::Parameter>(field));
}

} // namespace

sa::BoundaryConfiguration sa::parse_config(const boundary::PatchDocument& document) {
    BoundaryConfiguration result;
    result.physical = ph::parse_config(document, [&](std::int64_t id, const Table& patch, const auto& condition) {
        const auto values = incoming(patch, ph::classify(condition));
        read_field(patch, values, id, "nu_tilde", result.nu_tilde);
    });
    return result;
}

sa::BoundaryConfiguration sa::read_config(const std::filesystem::path& file, mpi::CommView comm) {
    return mpi::guarded([&] {
        return sa::parse_config(boundary::PatchDocument{configuration::read_document(file, comm).root()});
    });
}

} // namespace krona::transport::turbulence
