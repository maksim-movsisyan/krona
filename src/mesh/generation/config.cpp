#include <krona/mesh/generation/config.hpp>
#include <krona/configuration/file.hpp>
#include <krona/mpi/error.hpp>
#include "config/input.hpp"

namespace krona::mesh::generation {

GeneratorConfig decode_config(const configuration::Document& document) {
    auto root = document.root();
    const bool extrude = root.contains("extrude");
    const bool revolve = root.contains("revolve");
    const bool primitives = root.contains("primitives");
    if ((extrude && revolve) || (primitives && (extrude || revolve)))
        root.fail("[extrude], [revolve] and [[primitives]] are mutually exclusive");

    GeneratorConfig result;
    if (primitives) result = input::primitives(root);
    else if (extrude || revolve) result = input::sweep(root);
    else result = input::blocks(root);
    root.require_all_read();
    validate_generator_config(result);
    return result;
}

GeneratorConfig parse_generator_config(const std::string& path, mpi::CommView comm) noexcept {
    return mpi::guarded([&] {
        return decode_config(configuration::read_file(path, comm));
    });
}

} // namespace krona::mesh::generation
