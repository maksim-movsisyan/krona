#include <harness/runner.hpp>
#include <harness/snapshot.hpp>
#include <krona/boundary/context.hpp>
#include <krona/boundary/patch_document.hpp>
#include <krona/boundary/physical/classification.hpp>
#include <krona/boundary/scalar/config.hpp>
#include <krona/configuration/document.hpp>
#include <krona/io/boundary_config/writer.hpp>
#include <krona/transport/turbulence/boundary/tabulated.hpp>

#include <array>
#include <fstream>
#include <iterator>

namespace boundary_config_tests {
using namespace krona;
using test::Exec;
using test::check;
namespace ph = boundary::physical;
namespace turb = transport::turbulence;
using Real = ComputeReal;

/// @brief Shares identities, typed profile data and unused-key checks across three readers.
void shared(const Exec&) {
    const auto root = configuration::Document::parse(R"(
[[boundary_condition]]
patch_id = 0
name = "inlet"
family = "upstream"
source_type = "BCInflow"
global_face_count = 4
type = "VELOCITY_INLET"
velocity = ["speed.csv", 0, 0.25]
[boundary_condition.turbulence]
nu_tilde = -0.125
[boundary_condition.scalar.tracer]
type = "FIXED_VALUE"
value = "tracer.csv"

[unlabelled]
type = "PRESSURE_OUTLET"
pressure = "p.csv"
[unlabelled.backflow]
type = "DIRECTION_TEMPERATURE"
direction = [-1, 0, 0]
[unlabelled.backflow.turbulence]
nu_tilde = -0.5
[unlabelled.scalar.tracer]
type = "ZERO_GRADIENT"
)").root();
    const boundary::PatchDocument doc(root);
    const auto sa = turb::sa::parse_config(doc);
    const auto& inlet = sa.physical.patches.at(0).condition;
    const auto& profile = std::get<ph::TabulatedConditionConfig>(inlet);
    check(profile.profiles.at(0).path == "speed.csv" && profile.profiles.at(0).component == 0, "vector profile");
    check(ph::classify(inlet).role == ph::Role::Inlet, "tabulated inlet");
    check(ph::classify(*sa.physical.unlabelled).backflow == ph::BackflowMode::DirectionTemperature, "reverse");
    check(std::get<double>(sa.nu_tilde.at(0)) == -0.125 && std::get<double>(sa.nu_tilde.at(-1)) == -0.5, "signed");
    bool pending = false;
    try {
        root.finish();
    } catch (const configuration::Error& error) {
        pending = std::string_view{error.what()}.find("tracer") != std::string_view::npos;
    }
    check(pending, "the scalar subtree must still be checked by the document owner");
    const auto scalar = boundary::scalar::parse_config(doc, "tracer");
    check(std::get<std::filesystem::path>(scalar.patches.at(0).condition.parameter) == "tracer.csv", "scalar path");
    check(scalar.unlabelled.has_value(), "unlabelled scalar");
    root.finish();

    const boundary::PatchDocument walls(configuration::Document::parse(
        "boundary_condition=[]\n[unlabelled]\ntype='ADIABATIC_WALL'\nvelocity=[0, 'v.csv', 0]").root());
    const auto wall = turb::sa::parse_config(walls);
    check(wall.nu_tilde.empty() && ph::classify(*wall.physical.unlabelled).role == ph::Role::NoSlipWall,
          "unlabelled moving wall");
}

/// @brief Requires explicit activation for model data and leaves unused reverse flow optional.
void ownership(const Exec&) {
    const auto input = configuration::Document::parse(R"(
[[boundary_condition]]
patch_id = 0
name = "out"
type = "PRESSURE_OUTLET"
pressure = 1
[boundary_condition.backflow]
type = "DIRECTION_TEMPERATURE"
direction = [0, -1, 0]

[[boundary_condition]]
patch_id = 1
name = "in"
type = "VELOCITY_INLET"
velocity = [0, 1, 0]
[boundary_condition.turbulence]
nu_tilde = 0
)");
    const boundary::PatchDocument doc(input.root());
    bool rejected = false;
    try {
        (void)ph::parse_config(doc);
    } catch (const configuration::Error& error) {
        rejected = std::string_view{error.what()}.find("turbulence") != std::string_view::npos;
    }
    check(rejected, "laminar reader must reject unused turbulence data");
    const auto sa = turb::sa::parse_config(doc);
    check(!sa.nu_tilde.contains(0) && std::get<double>(sa.nu_tilde.at(1)) == 0, "missing versus zero");
    input.root().finish();
}

/// @brief Checks that the diagnostic identifies the offending setting before any profile I/O.
void invalid(const Exec&) {
    const auto rejects = [](std::string_view body, std::string_view expected) {
        const auto text = std::string{"[[boundary_condition]]\npatch_id=0\nname='a'\n"} + std::string{body};
        try {
            const boundary::PatchDocument doc(configuration::Document::parse(text).root());
            (void)turb::sa::parse_config(doc);
        } catch (const configuration::Error& error) {
            check(std::string_view{error.what()}.find(expected) != std::string_view::npos, error.what());
            return;
        }
        check(false, "invalid patch accepted");
    };
    rejects("type='VELOCITY_INLET'\nvelocity=[1,0,0]", "turbulence");
    rejects("type='VELOCITY_INLET'\nvelocity=[1,0,0]\nturbulence.nu_tilde=''", "nu_tilde");
    rejects("type='VELOCITY_INLET'\nvelocity=[1,0,0]\nturbulence.nu_tilde=nan", "nu_tilde");
    rejects("type='SLIP_WALL'\nturbulence.nu_tilde=1", "turbulence");
    rejects("type='SYMMETRY'\nscalar.nu_tilde.type='ZERO_GRADIENT'", "nu_tilde");
    rejects("type='PRESSURE_OUTLET'\npressure=1\nturbulence.nu_tilde=2", "turbulence");
    rejects("type='PRESSURE_OUTLET'\npressure=1\nbackflow.type='REJECT'\nbackflow.turbulence.nu_tilde=1", "REJECT");
    rejects("type='PRESSURE_OUTLET'\npressure=1\nbackflow.type='DIRECTION_TEMPERATURE'\n"
            "backflow.direction=[-1,0,0]\nbackflow.turbulence.nu_tilde=1\nbackflow.turbulence.typo=2", "typo");
    rejects("type='ADIABATIC_WALL'\n[unlabelled]\ntype='SYMMETRY'\nturbulence.nu_tilde=0", "unlabelled");
    rejects("type='INLET_TOTAL_TP'\np0=1\nT0=1\ndirection=[1,0,0]", "unsupported physical type");
    rejects("type='ISOTHERMAL_WALL'\nT_wall=300", "temperature");
    rejects("type='SYMMETRY'\n[[boundary_condition]]\npatch_id=0\nname='b'", "duplicate patch_id");
    rejects("type='SYMMETRY'\n[[boundary_condition]]\npatch_id=1\nname=''", "name");
    rejects("type='SYMMETRY'\nglobal_face_count=-1", "global_face_count");
}

/// @brief Samples a provider in the execution space to exercise device-only memory.
/// @tparam Provider Bound constant or CSV samples.
template<class Provider>
struct Sample {
    Provider data;                                      ///< Data for this local patch.
    Kokkos::View<Real*, Exec::memory_space> destination; ///< Values indexed by local face.

    /// @brief Writes the signed value on one face.
    /// @param face Local mesh index.
    KOKKOS_INLINE_FUNCTION void operator()(LocalIndex face) const {
        destination(face) = data(boundary::FaceContext<Real>{.face = face});
    }
};

/// @brief Keeps every rank in both CSV reads even when the first or second patch is empty.
/// @param exec Execution space used for profile upload and sampling.
void profiles(const Exec& exec) {
    const auto comm = mpi::CommView::world();
    const auto config = turb::sa::read_config(comm.rank() == 0 ? "data/patches.toml" : "", comm);
    mesh::host::MeshPart host;
    host.faces_grouped = true;
    host.n_faces = 3;
    host.n_bfaces_g = 3 * static_cast<std::uint64_t>(comm.size());
    host.n_labeled_bfaces_g = 2 * static_cast<std::uint64_t>(comm.size());
    host.patches = {{"left", "", ""}, {"reverse", "", ""}};
    host.face_patch = {0, 1, -1};
    if (comm.size() > 1) {
        if (comm.rank() == 0) host.face_patch = {0, 0, -1};
        else host.face_patch = {1, 1, -1};
    }
    host.face_centroid_x = {0.25, 1.5, 1};
    host.face_centroid_y = host.face_centroid_z = {0, 0, 0};
    const boundary::PatchCatalog catalog(host);
    const turb::IncomingProfiles<Real, Exec> incoming(config.nu_tilde, catalog, host, comm, exec);
    Kokkos::View<Real*, Exec::memory_space> output("sample", 3);
    const auto sample = [&](boundary::PatchRange range) {
        incoming(range, [&](const auto& data) {
            data.template validate<Exec>(range);
            using Policy = Kokkos::RangePolicy<Exec, Kokkos::IndexType<LocalIndex>>;
            Kokkos::parallel_for("sample", Policy(exec, range.begin, range.end), Sample{data, output});
        });
    };
    for (const auto& patch : catalog.patches()) sample(patch.range);
    sample(catalog.unlabelled());
    const auto result = test::host_snapshot(exec, output);
    // Distinct functions also catch ranks accidentally skipping an empty patch's collective read.
    const Real first = host.face_patch[0] == 0 ? Real{-0.75} : Real{2.75};
    const Real second = host.face_patch[1] == 0 ? Real{0.5} : Real{1.5};
    check(result(0) == first && result(1) == second && result(2) == -0.125, "signed CSV and constant");
}

/// @brief Checks that generated model examples remain comments and preserve all patch metadata.
void generated(const Exec&) {
    mesh::host::MeshPart host;
    host.rank = 0;
    host.patches = {{"inlet", "", "BCInflow"}, {"outlet", "", "BCOutflow"}};
    host.n_bfaces_g = 3;
    host.n_labeled_bfaces_g = 2;
    const std::array<std::uint64_t, 2> counts{1, 1};
    const std::filesystem::path file = "test_sa_boundary_template.toml";
    io::boundary_config::generate_bc_template_config(host, file, counts);
    std::ifstream stream(file);
    const std::string text{std::istreambuf_iterator<char>(stream), {}};
    stream.close();
    std::filesystem::remove(file);
    const boundary::PatchDocument doc(configuration::Document::parse(text).root());
    check(doc.patches().size() == 2 && doc.unlabelled().has_value(), "template metadata");
    check(text.find("[boundary_condition.turbulence]") != std::string::npos &&
          text.find("[boundary_condition.backflow.turbulence]") != std::string::npos &&
          text.find("[unlabelled.turbulence]") != std::string::npos, "template model sections");
    check(!doc.patches().front().table.contains("turbulence"), "model is opt-in");
}

} // namespace boundary_config_tests

/// @brief Runs the selected boundary configuration case.
/// @param argc,argv Test arguments.
/// @return Test runner status.
int main(int argc, char** argv) {
    using namespace boundary_config_tests;
    using test::Case;
    const std::array cases{Case{"shared", shared}, Case{"invalid", invalid}, Case{"profiles", profiles},
                           Case{"ownership", ownership}, Case{"generated", generated}};
    return test::run(argc, argv, "transport.turbulence.boundary", cases);
}
