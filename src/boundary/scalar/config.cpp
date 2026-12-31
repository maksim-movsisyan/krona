#include <krona/boundary/scalar/config.hpp>
#include <krona/configuration/file.hpp>

#include <unordered_set>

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
    if (table.is_string(parameter)) {
        const auto path = table.required<std::string>(parameter);
        table.require(parameter, !path.empty() && path.find('\0') == std::string::npos,
                      "expected a nonempty profile path without embedded NULs");
        condition = {kind, std::filesystem::path{path}};
    } else {
        condition = {kind, table.required<double>(parameter)};
    }
    table.finish();
    return condition;
}

} // namespace

Configuration parse_config(const Table& root, std::string_view field) {
    root.require("boundary_condition", !field.empty(), "field name must not be empty");
    Configuration result;
    result.field = field;
    const auto entries = root.tables("boundary_condition");
    std::unordered_set<std::int64_t> seen;
    result.patches.reserve(entries.size());
    for (const auto& patch : entries) {
        const auto id = patch.required<std::int64_t>("patch_id");
        patch.require("patch_id", id >= 0, "patch_id must be a nonnegative integer");
        if (!seen.insert(id).second) patch.error("patch_id", "duplicate patch_id " + std::to_string(id));
        auto name = patch.required<std::string>("name");
        const auto scalar = patch.optional_table("scalar");
        if (!scalar) patch.error("scalar", "missing scalar condition table");
        scalar->require(field, scalar->contains(field), "missing scalar condition table");
        auto condition = parse_condition(scalar->table(field));
        result.patches.push_back({id, std::move(name), std::move(condition)});
    }

    if (const auto faces = root.optional_table("unlabelled")) {
        if (const auto scalar = faces->optional_table("scalar")) {
            if (const auto selected = scalar->optional_table(field))
                result.unlabelled = parse_condition(*selected);
        }
    }
    return result;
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
