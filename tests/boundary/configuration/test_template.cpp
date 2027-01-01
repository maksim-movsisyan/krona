#include <harness/host_runner.hpp>
#include <krona/boundary/physical/config.hpp>
#include <krona/boundary/scalar/config.hpp>
#include <krona/io/boundary_config/writer.hpp>
#include <krona/transport/turbulence/boundary/sa_config.hpp>

#include <array>
#include <filesystem>
#include <fstream>
#include <string>

namespace {
using namespace krona;
using test::host::check;
using io::boundary_config::generate_bc_template_config;
namespace ph = boundary::physical;
namespace sa = transport::turbulence::sa;

/// @brief Enables the sample tables and assignments as a user would when editing the file.
/// @param path Template written by the partitioner.
/// @return Complete input with the sample values enabled.
configuration::Document enable_examples(const std::filesystem::path& path) {
    std::ifstream file(path);
    std::string text;
    for (std::string line; std::getline(file, line);) {
        if (line.starts_with("# [") || line.starts_with("# type =") || line.starts_with("# pressure =") ||
            line.starts_with("# direction =") || line.starts_with("# temperature =") ||
            line.starts_with("# velocity =") || line.starts_with("# nu_tilde ="))
            line.erase(0, 2);
        text += line + '\n';
    }
    return configuration::Document::parse(text, path.string());
}

/// @brief Checks patch metadata and reads the edited sample with all three decoders.
void models(mpi::CommView) {
    const std::filesystem::path path{"models.toml"};
    mesh::host::MeshPart mesh;
    mesh.faces_grouped = true;
    mesh.patches = {{"far\"field", "air\\gas", "BCFarfield"}, {"out", "", "BCOutflow"},
                    {"wall", "", "BCWall"}, {"custom", "", "UserDefined"}};
    mesh.face_patch = {0, 1, 2, 3, -1};
    mesh.n_faces = 5;
    mesh.n_bfaces_g = 5;
    mesh.n_labeled_bfaces_g = 4;
    const std::array<std::uint64_t, 4> counts{1, 1, 1, 1};
    generate_bc_template_config(mesh, path, counts);
    const boundary::Configuration raw{configuration::Document::read(path)};
    raw.validate(boundary::PatchCatalog{mesh});
    auto first = raw.patches()[0].table.section();
    check(first.read<std::string>("family") == "air\\gas", "escaped family");
    check(!first.contains("type") && first.section("physical").read<std::string>("type") == "FAR_FIELD",
          "physical table");
    check(!first.contains("scalar") && !first.contains("turbulence"), "optional models stay disabled");
    check(!raw.patches()[3].table.section().contains("physical"), "no automatic type on unknown patches");
    check(!raw.unlabelled()->contains("physical"), "unlabelled type requires a choice");

    const boundary::Configuration input{enable_examples(path)};
    const auto flow = ph::decode_config(input);
    const auto scalar = boundary::scalar::decode_config(input, "tracer");
    const auto turbulence = sa::decode_config(input, flow);
    check(flow.patches.size() == 4 && flow.unlabelled, "physical coverage");
    check(scalar.patches.size() == 4 && scalar.unlabelled, "scalar coverage");
    const auto& outlet = std::get<ph::PressureOutlet<ph::InputParameter>>(flow.patches.at(1).condition);
    check(outlet.backflow.mode == ph::BackflowMode::DirectionTemperature, "nested backflow table");
    check(turbulence.patches.at(0).condition.value && turbulence.patches.at(1).condition.value,
          "SA inlet and backflow");
    check(!turbulence.patches.at(2).condition.value, "wall has no incoming SA value");
    std::filesystem::remove(path);
}

/// @brief Reads templates for meshes without named patches.
void no_labels(mpi::CommView) {
    const std::filesystem::path path{"no-labels.toml"};
    mesh::host::MeshPart mesh;
    mesh.faces_grouped = true;
    generate_bc_template_config(mesh, path, {});
    const boundary::Configuration empty{configuration::Document::read(path)};
    check(empty.patches().empty() && !empty.unlabelled(), "empty boundary list");
    mesh.n_bfaces_g = 1;
    generate_bc_template_config(mesh, path, {});
    const boundary::Configuration input{enable_examples(path)};
    input.validate(boundary::PatchCatalog{mesh});
    check(ph::decode_config(input).unlabelled.has_value(), "only unlabelled faces");
    std::filesystem::remove(path);
}

} // namespace

/// @brief Runs the boundary template tests.
/// @param argc,argv Command-line arguments.
/// @return Test runner status.
int main(int argc, char** argv) {
    using test::host::Case;
    const std::array cases{Case{"models", models}, Case{"no_labels", no_labels}};
    return test::host::run(argc, argv, "boundary.configuration.template", cases);
}
