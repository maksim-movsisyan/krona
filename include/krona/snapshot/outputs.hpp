#pragma once

#include <array>
#include <cstddef>
#include <string>
#include <string_view>
#include <utility>

namespace krona::snapshot {

/// @brief A named result produced by a group evaluator.
/// @tparam Width Number of scalar components per row.
template<std::size_t Width>
struct Field {
    static_assert(Width > 0, "Snapshot: an output needs at least one component");
    std::string name; ///< Owned dataset name.
};

/// @brief Describes one result in a group.
/// @tparam Width Number of components, one for a scalar.
/// @param name Name within the selected file group.
/// @return An owning field description.
template<std::size_t Width = 1>
[[nodiscard]] Field<Width> field(std::string_view name) { return {std::string{name}}; }

/// @brief Describes datasets filled together by one invocation per input row.
/// @tparam Widths Component counts in the order used by set<I>().
template<std::size_t... Widths>
struct Outputs {
    static_assert(sizeof...(Widths) > 0 && ((Widths > 0) && ...));
    std::array<std::string, sizeof...(Widths)> names; ///< Stable until the writer copies the names.
};

/// @brief Groups related results in file order.
/// @tparam Widths Component counts deduced from the field descriptions.
/// @param fields Named results in set<I>() order.
/// @return Group description suitable for any writer location.
template<std::size_t... Widths>
[[nodiscard]] Outputs<Widths...> outputs(Field<Widths>... fields) {
    return {{std::move(fields.name)...}};
}

} // namespace krona::snapshot
