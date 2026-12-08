#pragma once

#include <krona/numerics/reconstruction/mesh.hpp>
#include <krona/numerics/reconstruction/reconstruction.hpp>

namespace krona::test {
namespace reconstruction = numerics::reconstruction;

/// @brief Binds standard mesh formulas to their side providers in transport fixtures.
template<class Formula>
auto mesh_trace(Formula formula) {
    using namespace reconstruction;
    return Trace{PointSides{}, formula};
}

inline auto mesh_trace(reconstruction::FirstOrder formula) {
    return reconstruction::Trace{reconstruction::CellSides{}, formula};
}

template<class... Args>
auto mesh_trace(reconstruction::MusclKappa<Args...> formula) {
    return reconstruction::Trace{reconstruction::LineSides{}, formula};
}

template<class... Args>
auto mesh_trace(reconstruction::Tvd<Args...> formula) {
    return reconstruction::Trace{reconstruction::LineSides{}, formula};
}

/// @brief Builds traces for a fixture with distinct inner and boundary formulas.
template<class Data, class Inner, class Boundary>
auto mesh_traces(Data data, Inner inner, Boundary boundary) {
    return reconstruction::FaceTraces{mesh_trace(inner), mesh_trace(boundary), data};
}

/// @brief Uses one formula on all faces of a fixture.
template<class Data, class Formula>
auto mesh_traces(Data data, Formula formula) {
    return mesh_traces(data, formula, formula);
}

} // namespace krona::test
