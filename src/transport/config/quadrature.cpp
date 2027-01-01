#include <krona/transport/config/quadrature.hpp>

namespace krona::transport::config {

void read_quadrature(configuration::Section& section, numerics::face_quadrature::Scheme& scheme) {
    using numerics::face_quadrature::Scheme;
    scheme = section.choice_or("quadrature", scheme, {{"centroid", Scheme::Centroid}, 
                                                                            {"gauss", Scheme::Gauss}});
}

} // namespace krona::transport::config
