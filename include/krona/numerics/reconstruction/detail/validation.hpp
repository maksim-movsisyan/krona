#pragma once

#include <krona/mpi/error.hpp>
#include <krona/numerics/reconstruction/geometry.hpp>

#include <string>
#include <type_traits>

namespace krona::numerics::reconstruction::detail {

template <class Exec, class Provider>
constexpr void require_accessible() {
    if constexpr (requires { typename Provider::memory_space; }) {
        static_assert(Kokkos::SpaceAccessibility<Exec, typename Provider::memory_space>::accessible,
                      "Reconstruction: provider memory is inaccessible");
    }
}

template <class Formula, class Visitor>
void visit_formula_inputs(const Formula& formula, StencilExtents extent, const Visitor& visit) {
    if constexpr (requires { formula.visit_inputs(visit, extent); })
        formula.visit_inputs(visit, extent);
}

// NVCC can crash when a scheme uses a generic lambda's default layout argument.
template <class Exec, std::size_t Components>
struct ValidateInput {
    template <class Input>
    void operator()(const char* name, const Input& input, std::size_t count,
                    InputComponents layout = InputComponents::Any) const {
        using Provider = std::remove_cv_t<Input>;
        require_accessible<Exec, Provider>();
        if constexpr (requires { Provider::components; }) {
            mpi::require(layout == InputComponents::Any || Provider::components == Components ||
                             (layout == InputComponents::SharedOrPerVariable && Provider::components == 1),
                         "Reconstruction: field component counts do not match");
        }
        if constexpr (requires { input.size(); }) {
            if (input.size() < count)
                mpi::fatal(std::string("Reconstruction: ") + name + " extent is too short");
        }
    }
};

template <class Exec, std::size_t Components, class Formula>
void validate_formula(const Formula& formula, StencilExtents extent) {
    visit_formula_inputs(formula, extent, ValidateInput<Exec, Components>{});
}

template <class Exec, class Values>
void validate_values(const Values& values, std::size_t count) {
    require_accessible<Exec, Values>();
    if constexpr (requires { values.size(); })
        mpi::require(values.size() >= count, "Reconstruction: value extent is too short");
}

} // namespace krona::numerics::reconstruction::detail