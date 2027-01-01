#include <krona/transport/config/snapshot.hpp>

namespace krona::transport::config {

bool read_snapshot(configuration::Section& initial, std::filesystem::path& path) {
    auto value = initial.find("snapshot");
    if (!value) return false;
    if (initial.keys().size() != 1)
        value->fail("snapshot is mutually exclusive with uniform initial fields");
    path = value->as<std::string>();
    if (path.empty()) value->fail("snapshot path must not be empty");
    return true;
}

} // namespace krona::transport::config
