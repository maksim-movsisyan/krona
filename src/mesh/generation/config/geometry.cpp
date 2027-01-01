#include "input.hpp"

namespace krona::mesh::generation::input {

Vec3 vector(const Value& value, Real scale, bool planar) {
    if (planar && value.size() == 2)
        return {number(value.at(0), scale), number(value.at(1), scale), 0};
    if (value.size() != 3)
        value.fail(planar ? "expected two or three numbers" : "expected three numbers");
    const auto xyz = components<3>(value, scale);
    return {xyz[0], xyz[1], xyz[2]};
}

GradingType grading(const Value& value) {
    using enum GradingType;
    const auto name = value.as<std::string>();
    for (const auto type : {UNIFORM, GEOMETRIC, TANH_START, TANH_END, TANH_BOTH, TANH_SHIFTED_START,
                            TANH_SHIFTED_END, SINH_START, SINH_END, COSINE})
        if (name == to_string(type)) return type;
    value.fail("unknown grading type '" + name + "'");
}

void metadata(Section& mesh, std::string& name, Real& scale) {
    name = mesh.read_or("name", name);
    if (auto value = mesh.find("scale")) {
        scale = number(*value);
        if (scale <= 0) value->fail("scale must be positive");
    }
}

} // namespace krona::mesh::generation::input
