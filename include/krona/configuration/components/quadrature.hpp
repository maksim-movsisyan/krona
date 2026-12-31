#pragma once

#include <krona/configuration/table.hpp>
#include <krona/numerics/face_quadrature/scheme.hpp>

namespace krona::configuration {

/// @brief Integration rules supported by the calling face operator.
enum class QuadratureSupport { CentroidOnly, CentroidAndGauss };

/// @brief Reads only the quadrature key so the flux reader can share the same table.
/// @param table Convection settings.
/// @param scheme Default and selected face rule.
/// @param support Rules available to this operator.
inline void read_quadrature(const Table& table, numerics::face_quadrature::Scheme& scheme,
                            QuadratureSupport support = QuadratureSupport::CentroidAndGauss) {
    using numerics::face_quadrature::Scheme;
    const auto selected = table.choice("quadrature", scheme, {
        {"centroid", Scheme::Centroid}, {"gauss", Scheme::Gauss}});
    if (support == QuadratureSupport::CentroidOnly)
        table.require("quadrature", selected == Scheme::Centroid, "only centroid quadrature is supported");
    scheme = selected;
}

} // namespace krona::configuration
