#include <krona/transport/config/output.hpp>

namespace krona::transport::config {

void read_output(configuration::Section& section, OutputOptions& options) {
    if (auto directory = section.find("directory")) {
        options.directory = directory->as<std::string>();
        if (options.directory.empty()) directory->fail("must not be empty");
    }
    options.every = section.read_or("every", options.every);
    options.gradients = section.read_or("gradients", options.gradients);
    if (options.every < 0) section.fail("every must be nonnegative");
}

} // namespace krona::transport::config
