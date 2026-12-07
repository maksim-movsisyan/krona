#pragma once

#include <krona/mpi/error.hpp>
#include <krona/numerics/reconstruction_develop/geometry.hpp>

#include <string>
#include <type_traits>

namespace krona::numerics::reconstruction_develop::detail {

template <class Exec, class Provider>
constexpr void require_accessible() {
    if constexpr (requires { typename Provider::memory_space; }) {
        static_assert(Kokkos::SpaceAccessibility<Exec, typename Provider::memory_space>::accessible,
                      "Reconstruction develop: provider memory is inaccessible");
    }
}

template <class Formula, class Visitor>
void visit_formula_inputs(const Formula& formula, StencilExtents extent, const Visitor& visit) {
    if constexpr (requires { formula.visit_inputs(visit, extent); })
        formula.visit_inputs(visit, extent);
}

template <class Exec, std::size_t Components, class Formula>
void validate_formula(const Formula& formula, StencilExtents extent) {
    visit_formula_inputs(formula, extent,
        [](const char* name, const auto& input, std::size_t count, InputComponents layout = InputComponents::Any) {
            using Provider = std::remove_cvref_t<decltype(input)>;
            require_accessible<Exec, Provider>();
            if constexpr (requires { Provider::components; }) {
                mpi::require(layout == InputComponents::Any || Provider::components == Components ||
                                 (layout == InputComponents::SharedOrPerVariable && Provider::components == 1),
                             "Reconstruction develop: field component counts do not match");
            }
            if constexpr (requires { input.size(); }) {
                if (input.size() < count)
                    mpi::fatal(std::string("Reconstruction develop: ") + name + " extent is too short");
            }
        });
}

template <class Exec, class Values>
void validate_values(const Values& values, std::size_t count) {
    require_accessible<Exec, Values>();
    if constexpr (requires { values.size(); })
        mpi::require(values.size() >= count, "Reconstruction develop: value extent is too short");
}

} // namespace krona::numerics::reconstruction_develop::detail
