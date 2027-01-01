#include <krona/transport/config/gradient.hpp>

namespace krona::transport::config {

void read_gradient(configuration::Section& section, numerics::gradient::Options& options) {
    using numerics::gradient::Scheme;
    using numerics::gradient::Interpolation;
    options.scheme = section.choice_or("method", options.scheme, 
                                       {{"green_gauss_cell", Scheme::GreenGaussCell}, 
                                                {"green_gauss_face", Scheme::GreenGaussFace},
                                                {"least_squares_face", Scheme::LeastSquaresFace}});

    options.interpolation = section.choice_or("interpolation", options.interpolation, 
                                             {{"arithmetic", Interpolation::Arithmetic}, 
                                                      {"auxiliary_weights", Interpolation::AuxiliaryWeights}});
                                                      
    options.pivot_tolerance = section.read_or("pivot_tolerance", options.pivot_tolerance);
    if (options.pivot_tolerance <= 0 || options.pivot_tolerance >= 1)
        section.fail("pivot_tolerance must be in (0, 1)");
}

} // namespace krona::transport::config
