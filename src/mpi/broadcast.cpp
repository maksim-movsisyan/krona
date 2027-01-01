#include <krona/mpi/collectives.hpp>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <utility>

namespace krona::mpi {

void broadcast(CommView comm, std::string& text, std::int32_t root, std::source_location where) noexcept {
    guarded([&] {
        require(!comm.is_null(), "String broadcast requires a live communicator", where);
        require(root >= 0 && root < comm.size(), "Invalid string broadcast root", where);

        std::uint64_t size = 0;
        if (comm.rank() == root) {
            require(std::in_range<std::uint64_t>(text.size()), "String is too large to broadcast", where);
            size = static_cast<std::uint64_t>(text.size());
        }
        broadcast(comm, size, root, where);
        if (comm.rank() != root) {
            require(size <= text.max_size(), "Received string is too large", where);
            text.resize(static_cast<std::size_t>(size));
        }

        // MPI 3.1 uses a signed 32-bit count for each transfer.
        constexpr auto limit = static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max());
        std::span<char> remaining{text};
        while (!remaining.empty()) {
            const auto count = std::min(remaining.size(), limit);
            broadcast(comm, remaining.first(count), root, where);
            remaining = remaining.subspan(count);
        }
    }, where);
}

} // namespace krona::mpi
