#include <krona/transport/config/time.hpp>

namespace krona::transport::config {

void read_time(configuration::Section& section, numerics::time::Scheme& scheme, std::double_t& dt, std::int32_t& steps) {
    using numerics::time::Scheme;
    scheme = section.choice_or("scheme", scheme, {{"steady", Scheme::Steady}, 
                                                                        {"backward_euler", Scheme::BackwardEuler}, 
                                                                        {"bdf2", Scheme::Bdf2}});
    if (scheme == Scheme::Steady) {
        if (section.contains("dt") || section.contains("steps"))
            section.fail("steady time scheme takes neither dt nor steps");
        return;
    }
    dt = section.read_or("dt", dt);
    steps = section.read_or("steps", steps);
    if (dt <= 0 || steps <= 0) section.fail("dt and steps must be positive");
}

} // namespace krona::transport::config
