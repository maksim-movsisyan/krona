#pragma once

#include <krona/solvers/flow/detail/prepare_gradients.hpp>
#include <krona/solvers/flow/detail/reconstruction.hpp>
#include <krona/solvers/flow/detail/solver_declaration.hpp>
#include <krona/solvers/flow/detail/state.hpp>

#include <type_traits>

namespace krona::solvers::flow {

template<class Exec, class Real, class Properties, class EOS, class Storage>
template<class Boundary>
void Solver<Exec, Real, Properties, EOS, Storage>::prepare_cell_fields(const Boundary& boundary, Real time) {
    mpi::require(boundary.execution_space() == exec_, "Flow: boundary uses another execution instance");
    field_halo_.exchange();
    if (gradient_) {
        detail::prepare_gradients(boundary, detail::primitive_views(field_), *gradient_, field_,
                                  *gradients_, properties_, options_.viscous_enabled, status_, time);
    } else if (factors_) {
        // The limiter uses boundary samples even when the quadratic fit uses only cell values.
        status_.begin_async();
        boundary.apply_async(detail::primitive_views(field_), status_, boundary::scalar::NoFluxLaw{},
                             ph::Corrections<>{}, time);
        status_.check();
    }
    if (quadratic_) quadratic_->fit_async(exec_, field_);
}

template<class Exec, class Real, class Properties, class EOS, class Storage>
template<class Visit>
void Solver<Exec, Real, Properties, EOS, Storage>::with_face_traces(const Visit& visit) const {
    if (!options_.reconstruction.reconstructs()) {
        const auto trace = rec::Trace{rec::CellSides{}, rec::FirstOrder{}};
        visit(trace, trace);
    } else if (quadratic_) {
        const auto trace = rec::Trace{rec::PointSides{}, quadratic_->formula()};
        visit(trace, trace);
    } else {
        detail::with_gradient_traces<Real>(options_.reconstruction, rec::gradient_pack(*gradients_), visit);
    }
}

template<class Exec, class Real, class Properties, class EOS, class Storage>
template<class Traces, class Rule>
void Solver<Exec, Real, Properties, EOS, Storage>::prepare_face_fields(const Traces& traces, const Rule& rule) {
    if constexpr (!std::is_same_v<decltype(traces.inner.formula), rec::FirstOrder>) {
        if (factors_) {
            const auto factors = fields::pack(factors_->view());
            if constexpr (std::is_same_v<Rule, eu::CentroidIntegration>)
                rec::compute_limiters_async<Real>(exec_, field_, cell_stencil_, rec::FaceChecks{traces}, factors);
            else
                rec::compute_limiters_async<Real>(exec_, field_, cell_stencil_,
                                                  rec::QuadratureFaceChecks{traces, rule}, factors);
        }
    }
    if (derivative_halo_) derivative_halo_->exchange();
}

template<class Exec, class Real, class Properties, class EOS, class Storage>
template<class Trace, class Visit>
void Solver<Exec, Real, Properties, EOS, Storage>::with_boundary_reconstruction(const Trace& trace,
                                                                                const Visit& visit) const {
    const auto traces = rec::FaceTraces{trace, trace, stencil_};
    if constexpr (!std::is_same_v<decltype(trace.formula), rec::FirstOrder>) {
        if (factors_)
            return visit(eu::Reconstruction{rec::limited(traces, fields::pack(factors_->view())), field_});
    }
    visit(eu::Reconstruction{traces, field_});
}

} // namespace krona::solvers::flow
