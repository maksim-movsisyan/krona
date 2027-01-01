#include <krona/transport/config/diffusion.hpp>

namespace krona::transport::config {

void read_diffusion(configuration::Section& section, bool& correction, scalar::diffusion::DiffusionOptions& geometry) {
    correction = section.read_or("nonorthogonal_correction", correction);
    geometry.require_orthogonal = section.read_or("require_orthogonal", !correction);
    geometry.orthogonality_tolerance = section.read_or("orthogonality_tolerance", geometry.orthogonality_tolerance);
    if (geometry.orthogonality_tolerance < 0 || geometry.orthogonality_tolerance >= 1)
        section.fail("orthogonality_tolerance must be in [0, 1)");
}

} // namespace krona::transport::config
