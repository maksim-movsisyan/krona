#include <krona/io/boundary_config/writer.hpp>
#include <krona/mpi/context.hpp>
#include <krona/mpi/error.hpp>

#include <fstream>
#include <locale>
#include <ostream>
#include <string_view>

namespace krona::io::boundary_config {
namespace {

/// @brief Suggests a physical type for a CGNS label.
/// @param source Imported CGNS boundary type.
/// @return Empty string when the label does not identify a condition.
[[nodiscard]] std::string_view suggested_type(std::string_view source) noexcept {
    if (source == "BCInflowSupersonic") return "SUPERSONIC_INLET";
    if (source == "BCOutflowSupersonic") return "SUPERSONIC_OUTLET";
    if (source == "BCFarfield") return "FAR_FIELD";
    if (source == "BCInflow" || source == "BCInflowSubsonic") return "TOTAL_CONDITIONS_INLET";
    if (source == "BCOutflow" || source == "BCOutflowSubsonic") return "PRESSURE_OUTLET";
    if (source == "BCWall" || source == "BCWallViscous") return "ADIABATIC_WALL";
    if (source == "BCWallViscousIsothermal") return "ISOTHERMAL_WALL";
    if (source == "BCWallInviscid" || source == "BCSymmetryPlane") return "SYMMETRY";
    return {};
}

/// @brief Writes a TOML basic string, escaping quotes, backslashes and ASCII controls.
/// @param out Template stream.
/// @param value Patch metadata.
void quoted(std::ostream& out, std::string_view value) {
    constexpr char hex[] = "0123456789abcdef";
    out.put('"');
    for (const char byte : value) {
        const auto c = static_cast<unsigned char>(byte);
        if (c == '"' || c == '\\') { out.put('\\'); out.put(byte); }
        else if (c < 0x20 || c == 0x7f) {
            out << "\\u00"; out.put(hex[c >> 4]); out.put(hex[c & 15]);
        } else out.put(byte); // Import metadata must already contain valid UTF-8.
    }
    out.put('"');
}

/// @brief Emits only the commented parameter examples relevant to the suggested BC type.
/// @param out Template stream.
/// @param type Suggested physical condition.
void parameter_examples(std::ostream& out, std::string_view type) {
    if (type == "TOTAL_CONDITIONS_INLET")
        out << "# total_pressure = 101325.0    # Total pressure [Pa]\n"
               "# total_temperature = 300.0    # Total temperature [K]\n"
               "# direction = [1.0, 0.0, 0.0]  # Replace with a direction into the domain.\n"
               "# allow_choking = false        # Optional; default is false.\n";
    else if (type == "SUPERSONIC_INLET")
        out << "# pressure = 101325.0          # Static pressure [Pa]\n"
               "# temperature = 300.0          # Static temperature [K]\n"
               "# mach = 2.0                   # Speed / sound speed.\n"
               "# direction = [1.0, 0.0, 0.0]  # Must give supersonic inward normal velocity.\n"
               "# Alternatively, replace mach and direction with velocity = [u, v, w].\n";
    else if (type == "FAR_FIELD")
        out << "# pressure = 101325.0          # Ambient static pressure [Pa]\n"
               "# temperature = 300.0          # Ambient static temperature [K]\n"
               "# velocity = [0.0, 0.0, 0.0]   # Ambient Cartesian velocity [m/s]\n"
               "# Alternatively, replace velocity with mach and direction.\n";
    else if (type == "PRESSURE_OUTLET")
        out << "# pressure = 101325.0           # Static back pressure [Pa]\n"
               "# To allow backflow, set its direction into the domain.\n"
               "# [boundary.physical.backflow]\n"
               "# type = \"DIRECTION_TEMPERATURE\"\n"
               "# direction = [-1.0, 0.0, 0.0]\n"
               "# temperature = 300.0\n";
    else if (type == "ISOTHERMAL_WALL")
        out << "# temperature = 300.0           # Wall temperature [K]\n"
               "# velocity = [0.0, 0.0, 0.0]    # Optional wall velocity; default is zero.\n";
    else if (type == "ADIABATIC_WALL")
        out << "# velocity = [0.0, 0.0, 0.0]    # Optional wall velocity; default is zero.\n";
    else out << "# No additional parameters in this template type.\n";
}

/// @brief Writes the model tables for one labelled patch.
/// @param out Template stream.
/// @param type Physical condition suggested by the mesh.
void write_models(std::ostream& out, std::string_view type) {
    if (type.empty()) {
        out << "# Choose a physical condition for this patch.\n"
               "# [boundary.physical]\n"
               "# type = \"ADIABATIC_WALL\"\n";
    } else {
        out << "[boundary.physical]\ntype = ";
        quoted(out, type);
        out << "\n";
        parameter_examples(out, type);
    }
    if (type == "TOTAL_CONDITIONS_INLET" || type == "SUPERSONIC_INLET" || type == "FAR_FIELD" ||
        type == "PRESSURE_OUTLET") {
        if (type == "PRESSURE_OUTLET")
            out << "# For SA, set nu_tilde here only if backflow is enabled.\n";
        else
            out << "# For SA, set the incoming nu_tilde in m^2/s.\n";
        out << "# [boundary.turbulence]\n"
               "# nu_tilde = 0.0005\n";
    }
    out << "# [boundary.scalar.tracer]\n"
           "# type = \"ZERO_GRADIENT\"\n\n";
}

} // namespace

void generate_bc_template_config(const mesh::host::MeshPart& mesh, const std::filesystem::path& output,
                                 std::span<const std::uint64_t> global_patch_faces) {
    if (output.empty() || mesh.rank != 0) return;
    if (mpi::is_active()) mpi::require_main_thread();
    mpi::require(global_patch_faces.size() == mesh.patches.size(), "BC template patch-count extent mismatch");
    mpi::require(mesh.n_labeled_bfaces_g <= mesh.n_bfaces_g, "BC template labelled boundary count exceeds total");
    const auto unlabelled_faces = mesh.n_bfaces_g - mesh.n_labeled_bfaces_g;
    mpi::guarded([&] {
        std::ofstream out;
        out.exceptions(std::ios::failbit | std::ios::badbit);
        out.imbue(std::locale::classic());
        // Only the small optional configuration is written by rank 0; mesh data stays distributed.
        out.open(output, std::ios::out | std::ios::trunc);
        out << "# KRONA boundary conditions\n"
               "# Check the suggested physical types and fill in the required values.\n"
               "# For incompressible inflow use VELOCITY_INLET with velocity = [u, v, w].\n"
               "# For SA inlets and far fields, put nu_tilde under [boundary.turbulence].\n"
               "# A prescribed value can also be a CSV path, for example nu_tilde = \"inlet.csv\".\n"
               "# For each transported scalar, replace tracer with its name on every patch.\n"
               "# Use FIXED_VALUE (value), NORMAL_GRADIENT (gradient), FIXED_FLUX (flux)\n"
               "# or ZERO_GRADIENT. Positive flux points out of the domain.\n"
            << "# Patches: " << mesh.patches.size() << "\n"
            << "# Global boundary faces: " << mesh.n_bfaces_g << "\n"
            << "# Labelled faces: " << mesh.n_labeled_bfaces_g << "\n"
            << "# Unlabelled faces: " << unlabelled_faces << "\n\n";

        if (mesh.patches.empty()) out << "boundary = []\n\n";
        for (std::size_t p = 0; p < mesh.patches.size(); ++p) {
            const auto& patch = mesh.patches[p];
            out << "[[boundary]]\npatch_id = " << p << "\nname = ";
            quoted(out, patch.name);
            out << "\nfamily = ";
            quoted(out, patch.family);
            out << "\nsource_type = ";
            quoted(out, patch.source_type);
            out << "\nglobal_face_count = " << global_patch_faces[p] << "\n\n";
            write_models(out, suggested_type(patch.source_type));
        }
        if (unlabelled_faces != 0) {
            out << "[unlabelled]\nglobal_face_count = " << unlabelled_faces << "\n\n"
                   "# Choose a condition for the faces without a label.\n"
                   "# [unlabelled.physical]\n"
                   "# type = \"ADIABATIC_WALL\"\n"
                   "# [unlabelled.scalar.tracer]\n"
                   "# type = \"ZERO_GRADIENT\"\n";
        }
        // close() also exposes buffered-write failures, such as a full filesystem.
        out.close();
    });
}

} // namespace krona::io::boundary_config
