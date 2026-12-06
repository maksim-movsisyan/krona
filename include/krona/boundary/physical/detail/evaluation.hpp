#pragma once

#include <krona/boundary/physical/models.hpp>
#include <krona/boundary/physical/detail/inlet_outlet_evaluation.hpp>
#include <krona/boundary/physical/detail/wall_evaluation.hpp>

namespace krona::boundary::physical::detail {

/// @brief Evaluates the physical face value for an open-boundary or application-defined condition.
/// @tparam Condition Numeric boundary condition or a custom condition with a device-callable face method.
/// @tparam Real Floating-point type of the face geometry and primitive state.
/// @tparam Model Flow model supplying the EOS, material data and any characteristic policy.
/// @tparam Law Type of the law forwarded to the custom face method.
/// @tparam Correction Policy supplying explicit corrections to the face value.
/// @tparam Errors Handler that receives failures reported by the selected closure.
/// @param condition Boundary condition with its prescribed parameters already sampled at the face.
/// @param c Geometry, local indices and evaluation time of the boundary face.
/// @param inside Interior primitive state supplied by the caller.
/// @param model Flow model selected for this face.
/// @param law Law used by the custom face method, such as a heat-flux conversion.
/// @param correction Corrections available to the open-boundary or custom closure.
/// @param errors Error handler for this face evaluation.
/// @return Physical primitive state at the face. Use it only if the handler reports success.
/// @details Uses Condition::face when the condition provides a compatible method.
/// Otherwise dispatches to the built-in open-boundary evaluation. The caller
/// validates the inputs and checks the returned state after successful evaluation.
template<class Condition, class Real, class Model, class Law, class Correction, class Errors>
KOKKOS_INLINE_FUNCTION auto evaluate_numeric(Condition condition, const FaceContext<Real>& c,
                                             flow::Primitive<Real, Model::thermal> inside, const Model& model,
                                             const Law& law, const Correction& correction,
                                             const Errors& errors) {
    if constexpr (requires { condition.face(c, inside, model, law, correction, errors); })
        return condition.face(c, inside, model, law, correction, errors);
    else
        return evaluate_open(condition, c, inside, model, correction, errors);
}

} // namespace krona::boundary::physical::detail
