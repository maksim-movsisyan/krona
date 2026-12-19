#pragma once

#include <Kokkos_Core.hpp>

#include <concepts>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace krona::diagnostics {

/// @brief Describes the slot indices and storage type for one group of diagnostics.
/// @tparam Count Enumerator after the last slot. The slots start at zero and are consecutive.
/// @tparam Value Integral storage type that supports the Kokkos atomics used by the group.
template<auto Count, std::integral Value = std::uint32_t>
struct Layout {
    static_assert(std::is_enum_v<decltype(Count)>, "Diagnostic slots must use an enum");
    static_assert(static_cast<std::underlying_type_t<decltype(Count)>>(Count) > 0, "A diagnostic group must contain at least one slot");
    static_assert(!std::is_same_v<std::remove_cv_t<Value>, bool> && std::is_same_v<Value, std::remove_cv_t<Value>>,
                  "Diagnostic slots require a writable integer type");

    using slot_type = decltype(Count);                                                  ///< Enumerator identifying a slot.
    using value_type = Value;                                                           ///< Integer stored in each slot.
    static constexpr auto size = static_cast<std::size_t>(Count);    ///< Number of slots in the group.
};

/// @brief Borrows a group's slots for writes from kernels in an open batch.
/// @tparam Group Diagnostic layout that defines slot_type, value_type and size.
template<class Group>
struct DeviceFlags {
    using slot_type = typename Group::slot_type;   ///< Slot selector accepted by this group.
    using value_type = typename Group::value_type; ///< Integer stored in each slot.

    value_type* values;                            ///< Device address of the first slot, borrowed until the batch is checked.

    /// @brief Atomically marks a presence or error flag.
    /// @param slot Slot to set to one.
    KOKKOS_INLINE_FUNCTION void set(slot_type slot) const noexcept {
        Kokkos::atomic_exchange(values + static_cast<std::size_t>(slot), value_type{1});
    }

    /// @brief Atomically adds to a counter.
    /// @param slot Counter slot.
    /// @param increment Amount to add, typically one per event.
    KOKKOS_INLINE_FUNCTION void add(slot_type slot, value_type increment = value_type{1}) const noexcept {
        Kokkos::atomic_add(values + static_cast<std::size_t>(slot), increment);
    }
};

} // namespace krona::diagnostics
