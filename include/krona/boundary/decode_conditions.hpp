#pragma once

#include <krona/boundary/configuration.hpp>
#include <krona/boundary/patch_conditions.hpp>

#include <string>
#include <string_view>
#include <utility>

namespace krona::boundary {

/// @brief Reads one model's conditions from the shared patch list.
/// @tparam Condition Type stored for a patch.
/// @tparam Select Returns an optional settings table for the requested field or model.
/// @tparam Decode Builds a condition from the selected table.
/// @param input Patch names, IDs and settings read once for all models.
/// @param select Selects a table without reading unrelated model settings.
/// @param decode Checks the chosen table and returns its typed condition.
/// @param missing Message for a labelled patch without the selected settings.
/// @return Conditions in file order. The manager checks unlabelled coverage against the mesh.
template<class Condition, class Select, class Decode>
[[nodiscard]] PatchConditions<Condition> decode_conditions(const Configuration& input, Select select,
                                                           Decode decode, std::string_view missing) {
    PatchConditions<Condition> result;
    result.patches.reserve(input.patches().size());
    for (const auto& patch : input.patches()) {
        auto section = select(patch.table.section());
        if (!section)
            patch.table.fail(std::string{missing} + " on patch '" + patch.name + "'");
        result.patches.push_back({patch.patch_id, patch.name, decode(std::move(*section))});
    }
    if (auto patch = input.unlabelled()) {
        if (auto section = select(std::move(*patch)))
            result.unlabelled = decode(std::move(*section));
    }
    return result;
}

/// @brief Reads conditions that depend on another model's settings on the same patch.
/// @tparam Condition Type to build for each patch.
/// @tparam Source Type already decoded for the other model.
/// @tparam Decode Callable taking a patch table and its source condition.
/// @param input Shared patch settings.
/// @param source Conditions decoded from input in file order.
/// @param decode Reads the dependent fields. It may return an empty condition on a wall.
/// @return One result per source condition, including the unlabelled group when present.
template<class Condition, class Source, class Decode>
[[nodiscard]] PatchConditions<Condition> decode_conditions(const Configuration& input,
                                                           const PatchConditions<Source>& source, Decode decode) {
    const auto patches = input.patches();
    if (patches.size() != source.patches.size())
        throw configuration::Error({}, 0, 0, {}, "boundary configurations have different patch counts");

    PatchConditions<Condition> result;
    result.patches.reserve(patches.size());
    for (std::size_t i = 0; i < patches.size(); ++i) {
        const auto& patch = patches[i];
        const auto& entry = source.patches[i];
        if (patch.patch_id != entry.patch_id || patch.name != entry.name)
            patch.table.fail("expected matching source conditions in file order");
        result.patches.push_back({patch.patch_id, patch.name, decode(patch.table.section(), entry.condition)});
    }
    if (source.unlabelled) {
        auto patch = input.unlabelled();
        if (!patch) throw configuration::Error({}, 0, 0, "unlabelled", "missing source patch table");
        result.unlabelled = decode(std::move(*patch), *source.unlabelled);
    }
    return result;
}

} // namespace krona::boundary
