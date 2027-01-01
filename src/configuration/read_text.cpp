#include "detail/read_text.hpp"
#include <krona/configuration/error.hpp>
#include <fstream>

namespace krona::configuration::detail {

std::string read_text(const std::filesystem::path& file) {
    std::ifstream input(file, std::ios::binary);
    if (!input) throw Error(file.string(), 0, 0, {}, "cannot open file");

    std::string text;
    char buffer[8192];
    while (input.read(buffer, sizeof(buffer)) || input.gcount() != 0)
        text.append(buffer, static_cast<std::size_t>(input.gcount()));
    if (input.bad() || !input.eof()) throw Error(file.string(), 0, 0, {}, "cannot read file");
    return text;
}

} // namespace krona::configuration::detail
