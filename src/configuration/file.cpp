#include <krona/configuration/file.hpp>
#include <krona/mpi/collectives.hpp>
#include "detail/read_text.hpp"

namespace krona::configuration {

Document read_file(const std::filesystem::path& file, mpi::CommView comm, std::int32_t root) noexcept {
    return mpi::guarded([&] {
        std::string text;
        if (comm.rank() == root) text = detail::read_text(file);
        mpi::broadcast(comm, text, root);
        return Document::parse(text, file.string());
    });
}

} // namespace krona::configuration
