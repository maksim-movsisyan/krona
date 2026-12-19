#pragma once

namespace krona::diagnostics::detail {

/// @brief Stores a group's slots as an inline array with its native integer width.
/// @tparam Group Diagnostic layout that provides value_type and size.
template<class Group>
struct Slots {
    typename Group::value_type values[Group::size]{}; ///< Slots initialized to zero.
};

/// @brief Packs all diagnostic groups into one value for reset and transfer.
/// @tparam Groups Distinct layouts whose arrays occupy disjoint subobjects.
template<class... Groups>
struct Storage : Slots<Groups>... {};

} // namespace krona::diagnostics::detail
