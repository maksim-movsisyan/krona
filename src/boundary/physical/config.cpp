#include <krona/boundary/physical/config.hpp>
#include <krona/boundary/detail/parameter_reader.hpp>
#include <krona/boundary/patch_document.hpp>
#include <krona/configuration/file.hpp>

#include <array>
#include <utility>

namespace krona::boundary::physical {
namespace {

using configuration::Table;

/// @brief Reads one patch's numeric condition and records parameters supplied by CSV files.
class ConditionReader {
public:
    /// @brief Keeps the plain numeric alternative for conditions without profiles.
    /// @param table One labelled or unlabelled group.
    /// @return Numeric data with any deferred CSV overrides.
    [[nodiscard]] ConfigCondition parse(const Table& table) {
        auto numeric = condition(table);
        // Keep the numeric alternative when every parameter was given inline.
        if (profiles_.empty())
            return std::visit([](auto c) -> ConfigCondition { return c; }, numeric);
        return TabulatedConditionConfig{std::move(numeric), std::move(profiles_)};
    }

private:
    std::vector<ParameterProfile> profiles_; ///< Overrides loaded later on all ranks.

    /// @brief Records a deferred CSV override or uses the inline number directly.
    /// @param input Source parameter.
    /// @param parameter,component Target field and Cartesian component.
    /// @return Constant or a placeholder for the profile binder.
    double store(const Parameter& input, ProfileParameter parameter, std::size_t component = 0) {
        if (const auto* number = std::get_if<double>(&input)) return *number;
        profiles_.push_back({parameter, component, std::get<std::filesystem::path>(input)});
        return 0;
    }

    /// @brief Reads one scalar parameter.
    /// @param table,key Source table and parameter name.
    /// @param parameter Target field.
    /// @return Numeric value or a placeholder.
    double scalar(const Table& table, std::string_view key, ProfileParameter parameter) {
        return store(table.required<Parameter>(key), parameter);
    }

    /// @brief Allows independent profiles for the three Cartesian components.
    /// @param table,key Source table and parameter name.
    /// @param parameter Target field.
    /// @param required Whether omitting the parameter is an error.
    /// @return Components with placeholders for deferred profiles.
    Vector<double> vector(const Table& table, std::string_view key, ProfileParameter parameter, bool required = true) {
        if (!required && !table.contains(key)) return {};
        const auto entries = table.required<std::array<Parameter, 3>>(key);
        Vector<double> result{};
        for (std::size_t i = 0; i < entries.size(); ++i) result[i] = store(entries[i], parameter, i);
        return result;
    }

    /// @brief Reads a reservoir at an inlet or in an outlet backflow table.
    /// @param table Reservoir settings.
    /// @return Total conditions and direction.
    TotalConditionsInlet<double> total_inlet(const Table& table) {
        return {scalar(table, "total_pressure", ProfileParameter::TotalPressure),
                scalar(table, "total_temperature", ProfileParameter::TotalTemperature),
                vector(table, "direction", ProfileParameter::Direction),
                table.value_or("allow_choking", false)};
    }

    /// @brief Reads a prescribed velocity or Mach number and direction.
    /// @tparam Condition Static inlet or far-field state.
    /// @param table,name Source table and condition label.
    /// @return Prescribed state.
    template<class Condition>
    Condition static_flow(const Table& table, std::string_view name) {
        Condition result;
        result.pressure = scalar(table, "pressure", ProfileParameter::Pressure);
        result.temperature = scalar(table, "temperature", ProfileParameter::Temperature);
        if (table.contains("velocity")) {
            if (table.contains("mach") || table.contains("direction"))
                table.error("velocity", std::string{name} + " accepts velocity OR Mach and direction");
            result.velocity = vector(table, "velocity", ProfileParameter::Velocity);
        } else {
            result.mach = scalar(table, "mach", ProfileParameter::Mach);
            if (!table.is_string("mach") && !(result.mach > 0))
                table.error("mach", "prescribed Mach number must be positive");
            result.direction = vector(table, "direction", ProfileParameter::Direction);
        }
        return result;
    }

    /// @brief Reads the flow policy without closing the scope needed by model readers.
    /// @param parent Pressure outlet settings.
    /// @return Backflow data, defaulting to rejection.
    Backflow<double> backflow(const Table& parent) {
        Backflow<double> result;
        if (!parent.contains("backflow")) return result;
        const auto table = parent.table("backflow");
        const auto type = table.required<std::string>("type");
        if (type == "REJECT") return result;
        if (type == "TOTAL_CONDITIONS_INLET") {
            result.mode = BackflowMode::TotalConditions;
            result.reservoir = total_inlet(table);
        } else if (type == "DIRECTION_TEMPERATURE") {
            result.mode = BackflowMode::DirectionTemperature;
            result.direction = vector(table, "direction", ProfileParameter::Direction);
            if (table.contains("temperature"))
                result.temperature = scalar(table, "temperature", ProfileParameter::Temperature);
        } else {
            table.error("type", "unsupported backflow type '" + type + "'");
        }
        return result;
    }

    /// @brief Decodes the physical part of one patch.
    /// @param table Patch settings.
    /// @return Numeric condition with any CSV parameters recorded separately.
    detail::ConditionVariant<double> condition(const Table& table) {
        if (const auto fields = table.optional_table("scalar"); fields && fields->contains("temperature"))
            fields->error("temperature", "scalar.temperature conflicts with the physical boundary temperature channel");
        const auto type = table.required<std::string>("type");
        if (type == "SYMMETRY") {
            return Symmetry{};
        }
        if (type == "SLIP_WALL") {
            return SlipWall<double>{vector(table, "velocity", ProfileParameter::Velocity, false)};
        }
        if (type == "ADIABATIC_WALL") {
            return AdiabaticWall<double>{vector(table, "velocity", ProfileParameter::Velocity, false)};
        }
        if (type == "ISOTHERMAL_WALL") {
            return IsothermalWall<double>{scalar(table, "temperature", ProfileParameter::Temperature),
                                          vector(table, "velocity", ProfileParameter::Velocity, false)};
        }
        if (type == "HEAT_FLUX_WALL") {
            return HeatFluxWall<double>{scalar(table, "flux", ProfileParameter::Flux),
                                        vector(table, "velocity", ProfileParameter::Velocity, false)};
        }
        if (type == "PRESSURE_OUTLET") {
            return PressureOutlet<double>{scalar(table, "pressure", ProfileParameter::Pressure),
                                          backflow(table)};
        }
        if (type == "TOTAL_CONDITIONS_INLET") {
            return total_inlet(table);
        }
        if (type == "SUPERSONIC_INLET") {
            return static_flow<SupersonicInlet<double>>(table, "supersonic inlet");
        }
        if (type == "FAR_FIELD") {
            return static_flow<FarField<double>>(table, "far field");
        }
        if (type == "SUPERSONIC_OUTLET") {
            return SupersonicOutlet{table.value_or("allow_subsonic", false)};
        }
        if (type == "VELOCITY_INLET") {
            return VelocityInlet<double>{vector(table, "velocity", ProfileParameter::Velocity),
                table.contains("temperature") ? scalar(table, "temperature", ProfileParameter::Temperature) : 0.0};
        }
        table.error("type", "unsupported physical type '" + type + "'");
    }
};

} // namespace

Configuration parse_config(const PatchDocument& document, const AdditionalReader& additional) {
    const auto read = [&](std::int64_t id, const Table& table) {
        auto condition = ConditionReader{}.parse(table);
        if (additional) additional(id, table, condition);
        table.finish_except("scalar");
        return condition;
    };

    Configuration result;
    result.patches.reserve(document.patches().size());
    for (const auto& patch : document.patches())
        result.patches.push_back({patch.id, patch.name, read(patch.id, patch.table)});
    if (const auto& faces = document.unlabelled()) {
        if (faces->contains("type")) result.unlabelled = read(-1, *faces);
        else faces->finish_except("scalar");
    }
    return result;
}

Configuration parse_config(std::string_view text) {
    return mpi::guarded([&] {
        return parse_config(PatchDocument{configuration::Document::parse(text).root()});
    });
}

Configuration read_config(const std::filesystem::path& file, mpi::CommView comm) {
    return mpi::guarded([&] {
        return parse_config(PatchDocument{configuration::read_document(file, comm).root()});
    });
}

} // namespace krona::boundary::physical
