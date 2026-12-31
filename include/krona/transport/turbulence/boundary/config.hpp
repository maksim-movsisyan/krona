#pragma once

#include <krona/boundary/parameter.hpp>
#include <krona/boundary/physical/config.hpp>

#include <map>

namespace krona::transport::turbulence {

/// @brief Incoming values of one transported field by mesh patch ID, including -1 for unlabelled faces.
using IncomingField = std::map<std::int64_t, boundary::Parameter>;

namespace sa {

/// @brief Flow and SA data parsed together before binding to the mesh.
struct BoundaryConfiguration {
    boundary::physical::Configuration physical; ///< Physical conditions defining the scalar projection.
    IncomingField nu_tilde;                     ///< Signed inlet, ambient and prescribed reverse-flow values.
};

/// @brief Reads flow conditions and checks the working variable against each physical role.
/// @param document Parsed patch catalog, also accessible to independent scalar readers.
/// @return Compatible flow and SA data.
[[nodiscard]] BoundaryConfiguration parse_config(const boundary::PatchDocument& document);

/// @brief Collectively reads one file for both flow and turbulence.
/// @param file Boundary file opened on rank zero.
/// @param comm Mesh communicator.
/// @return Flow and SA conditions on every rank.
[[nodiscard]] BoundaryConfiguration read_config(const std::filesystem::path& file, mpi::CommView comm);

} // namespace sa

} // namespace krona::transport::turbulence
