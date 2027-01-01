#include <krona/transport/config/reconstruction.hpp>

namespace krona::transport::config {

void read_reconstruction(configuration::Section& section, numerics::reconstruction::Options& options) {
    using numerics::reconstruction::Method;
    using numerics::reconstruction::CellLimiter;
    using numerics::reconstruction::RatioLimiter;

    options.method = section.choice_or("method", options.method, 
                                       {{"first_order", Method::FirstOrder}, 
                                                {"linear", Method::Linear}, 
                                                {"muscl_kappa", Method::MusclKappa},
                                                {"tvd", Method::Tvd}, 
                                                {"quadratic", Method::Quadratic}});

    options.cell_limiter = section.choice_or("cell_limiter", options.cell_limiter, 
                                             {{"none", CellLimiter::None}, 
                                                      {"barth_jespersen", CellLimiter::BarthJespersen},
                                                      {"venkatakrishnan", CellLimiter::Venkatakrishnan}});

    if (options.cell_limiter != CellLimiter::None && !options.reconstructs())
        section.fail("cell_limiter requires a high-order reconstruction");

    if (auto value = section.find("tvd_limiter")) {
        if (options.method != Method::Tvd) value->fail("requires tvd");
        options.tvd_limiter = value->choice<RatioLimiter>({{"minmod", RatioLimiter::Minmod}, 
                                                                   {"superbee", RatioLimiter::Superbee},
                                                                   {"monotonized_central", RatioLimiter::MonotonizedCentral}, 
                                                                   {"van_leer", RatioLimiter::VanLeer},
                                                                   {"van_albada", RatioLimiter::VanAlbada}, 
                                                                   {"koren", RatioLimiter::Koren}});
    }

    if (auto value = section.find("kappa")) {
        if (options.method != Method::MusclKappa) value->fail("requires muscl_kappa");
        options.kappa = value->as<decltype(options.kappa)>();
        if (options.kappa < -1 || options.kappa > 1) value->fail("must be in [-1, 1]");
    }

    if (auto value = section.find("skew_correction")) {
        if (options.method != Method::MusclKappa && options.method != Method::Tvd)
            value->fail("requires muscl_kappa or tvd");
        options.skew_correction = value->as<bool>();
    }
    
    if (auto value = section.find("regularization")) {
        if (options.cell_limiter != CellLimiter::Venkatakrishnan) value->fail("requires venkatakrishnan");
        options.regularization = value->as<decltype(options.regularization)>();
        if (options.regularization < 0) value->fail("must be nonnegative");
    }
}

} // namespace krona::transport::config
