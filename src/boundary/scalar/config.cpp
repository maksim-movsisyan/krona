#include <krona/boundary/scalar/config.hpp>
#include <krona/boundary/detail/parameter_reader.hpp>
#include <krona/boundary/patch_document.hpp>
#include <krona/configuration/file.hpp>

namespace krona::boundary::scalar {
    
namespace {

using configuration::Table;

/// @brief Reads one condition and its constant or CSV parameter.
/// @param table Selected scalar field on one patch.
/// @return Condition ready for binding.
[[nodiscard]] ConditionConfig parse_condition(const Table& table) {
    const auto type = table.required<std::string>("type");
    Kind kind;
    std::string_view parameter;
    if (type == "FIXED_VALUE") {
        kind = Kind::FixedValue;
        parameter = "value";
    } else if (type == "NORMAL_GRADIENT") {
        kind = Kind::NormalGradient;
        parameter = "gradient";
    } else if (type == "FIXED_FLUX") {
        kind = Kind::FixedFlux;
        parameter = "flux";
    } else if (type == "ZERO_GRADIENT") {
        table.finish();
        return {Kind::NormalGradient, 0.0};
    } else {
        table.error("type", "unsupported scalar type '" + type + "'");
    }

    ConditionConfig condition;
    condition.kind = kind;
    condition.parameter = table.required<Parameter>(parameter);
    table.finish();
    return condition;
}

} // namespace

Configuration parse_config(const PatchDocument& document, std::string_view field) {
    document.root().require("boundary_condition", !field.empty(), "field name must not be empty");
    Configuration result;
    result.field = field;
    result.patches.reserve(document.patches().size());
    for (const auto& patch : document.patches()) {
        const auto scalar = patch.table.optional_table("scalar");
        if (!scalar) patch.table.error("scalar", "missing scalar condition table");
        scalar->require(field, scalar->contains(field), "missing scalar condition table");
        result.patches.push_back({patch.id, patch.name, parse_condition(scalar->table(field))});
    }

    if (const auto& faces = document.unlabelled()) {
        if (const auto scalar = faces->optional_table("scalar")) {
            if (const auto selected = scalar->optional_table(field))
                result.unlabelled = parse_condition(*selected);
        }
    }
    return result;
}

Configuration parse_config(const Table& root, std::string_view field) {
    return parse_config(PatchDocument{root}, field);
}

Configuration parse_config(std::string_view text, std::string_view field) {
    return mpi::guarded([&] {
        return parse_config(configuration::Document::parse(text).root(), field);
    });
}

Configuration read_config(const std::filesystem::path& file, std::string_view field, mpi::CommView comm) {
    return mpi::guarded([&] {
        return parse_config(configuration::read_document(file, comm).root(), field);
    });
}

} // namespace krona::boundary::scalar
