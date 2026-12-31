#include <harness/assertions.hpp>
#include <krona/configuration/document.hpp>
#include <krona/configuration/validation.hpp>

#include <array>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {
using namespace krona::configuration;

/// @brief Checks an expectation even in release builds.
/// @param condition Expected invariant.
/// @param message Diagnostic on failure.
/// @param where Call site.
void check(bool condition, std::string_view message,
           std::source_location where = std::source_location::current()) {
    krona::test::detail::check_with(condition, message, where, krona::test::detail::ThrowFailure{});
}

/// @brief Requires a local configuration exception with specific diagnostic details.
/// @tparam Action Callable that reads invalid input.
/// @param action Operation expected to fail.
/// @param fragments Required pieces of the error message.
template<class Action>
void rejects(Action action, std::initializer_list<std::string_view> fragments) {
    try {
        action();
    } catch (const Error& error) {
        for (auto text : fragments)
            check(std::string_view{error.what()}.find(text) != std::string_view::npos, error.what());
        return;
    }
    throw std::runtime_error("invalid input accepted");
}

/// @brief Verifies independent component reads and the chosen validation scope.
void composition() {
    const auto document = Document::parse("[flow.initial]\np=3\nt=4\n[scalars.other]\nunused=1", "case.toml");
    const auto flow = document.root().table("flow");
    const auto initial = flow.table("initial");
    check(initial.required<int>("p") == 3, "first reader");
    rejects([&] { flow.finish(); }, {"flow.initial.t", "unexpected key"});
    check(document.root().table("flow").table("initial").required<int>("t") == 4, "second reader");
    check(initial.contains("p") && initial.required<int>("p") == 3, "repeated reads");
    flow.finish();
    rejects([&] { document.root().finish(); }, {"scalars"});
    const auto other = document.root().table("scalars").table("other");
    check(other.contains("unused"), "presence probe");
    rejects([&] { other.finish(); }, {"scalars.other.unused", "unused parameter"});
}

/// @brief Covers empty tables, optional values, wrong types and required data.
void presence() {
    const auto root = Document::parse("zero=0\nflag=false\n[empty]", "options.toml").root();
    check(!root.optional_table("missing") && root.optional_table("empty"), "absent vs empty table");
    check(!root.optional<int>("count") && root.optional<int>("zero") == 0, "optional integer");
    check(!root.value_or("flag", true) && root.value_or("count", 3) == 3, "typed fallback");
    rejects([&] { (void)root.value_or("flag", 5); }, {"flag", "integer"});
    rejects([&] { (void)root.optional_table("zero"); }, {"zero", "table"});
    rejects([&] { (void)root.table("empty").required<double>("scale"); }, {"options.toml:3:", "empty.scale"});
    root.finish();
}

/// @brief Exercises exact choices and strict primitive types.
void types() {
    enum class Mode { First, Second };
    const auto root = Document::parse("name='test'\nmode='second'\ncount=1\nother=1.0").root();
    check(root.choice("mode", Mode::First, {{"second", Mode::Second}}) == Mode::Second, "typed choice");
    check(root.choice("absent", Mode::First, {{"second", Mode::Second}}) == Mode::First, "choice fallback");
    rejects([&] { (void)root.choice<Mode>("name", {{"second", Mode::Second}}); }, {"name", "test", "second"});
    rejects([&] { (void)root.optional<bool>("count"); }, {"count", "boolean"});
    rejects([&] { (void)root.required<int>("other"); }, {"other", "integer"});
    check(root.value_or("name", "default") == "test" && root.value_or("absent", "default") == "default",
          "owned strings with literal defaults");
    check(root.required<float>("count") == 1 && root.required<double>("other") == 1, "numeric types");
    root.finish();
}

/// @brief Checks range boundaries, signedness and mixed-precision conversion failures.
void conversions() {
    const auto root = Document::parse("i=255\nj=256\nk=-1\na=inf\nb=nan\nc=1e40\nd=1e-60\nz=0.0").root();
    check(root.required<std::uint8_t>("i") == 255 && root.required<float>("z") == 0, "representable values");
    rejects([&] { (void)root.required<std::uint8_t>("j"); }, {"j", "range"});
    rejects([&] { (void)root.required<unsigned>("k"); }, {"k", "range"});
    for (auto key : {"a", "b"})
        rejects([&] { (void)root.required<double>(key); }, {"finite number"});
    rejects([&] { (void)root.required<float>("c"); }, {"c", "range"});
    rejects([&] { (void)root.required<float>("d"); }, {"d", "rounds to zero"});
    check(root.required<double>("d") > 0, "valid in double precision");
}

/// @brief Verifies that checking exclusivity does not count as consuming the value.
void alternatives() {
    const auto root = Document::parse("value=3\nsnapshot='field.h5'").root();
    check(!at_most_one(root, {"a", "b"}), "optional alternatives");
    rejects([&] { (void)exactly_one(root, {"a", "b"}); }, {"expected one", "a", "b"});
    rejects([&] { (void)at_most_one(root, {"value", "snapshot"}); }, {"value", "snapshot", "exclusive"});
    const auto key = exactly_one(root, {"value", "profile"});
    check(key == "value" && root.required<int>(key) == 3, "consume the selected key");
    rejects([&] { root.finish(); }, {"snapshot", "unused"});
}

/// @brief Checks indexed locations and literal keys that contain dots.
void diagnostics() {
    const auto root = Document::parse("[[patch]]\nname='inlet'\n[[patch]]\n[patch.\"a.b\"]\nvelocity=[1,2,true]",
                                      "bc.toml").root();
    const auto patches = root.tables("patch");
    const auto field = patches.at(1).table("a.b");
    rejects([&] { (void)field.required<std::array<double, 3>>("velocity"); },
            {"bc.toml:5:", "patch[1].\"a.b\".velocity[2]", "finite number"});
    rejects([&] { field.require("velocity", false, "out of bounds"); }, {"bc.toml:5:", "velocity", "out of bounds"});
    rejects([&] { patches.at(0).finish(); }, {"bc.toml:2:", "patch[0].name"});
}

/// @brief Checks fixed and variable arrays and recursive table-array validation.
void arrays() {
    const auto root = Document::parse("v=[[1,2],[3,4]]\nitems=[{}, {x=5}]\nbad=[{}, 3]").root();
    const auto rows = root.required<std::vector<std::array<int, 2>>>("v");
    check(rows.size() == 2 && rows[1][0] == 3, "nested arrays");
    rejects([&] { (void)root.required<std::array<int, 3>>("v"); }, {"expected 3 entries"});
    rejects([&] { (void)root.tables("bad"); }, {"bad[1]", "table"});
    const auto patches = Document::parse("items=[{}, {x=5}]").root();
    const auto items = patches.tables("items");
    rejects([&] { patches.finish(); }, {"items[1].x"});
    check(items[1].required<int>("x") == 5, "array element");
    patches.finish();
}

/// @brief Checks local file parsing and errors without an MPI runtime.
void syntax() {
    rejects([] { (void)Document::parse("a = 1\na = 2", "broken.toml"); }, {"broken.toml:2:"});
    rejects([] { (void)Document::parse_file("missing-configuration-file.toml"); }, {"missing-configuration-file.toml"});
    const auto file = Document::parse_file("patches.toml");
    check(file.root().tables("boundary_condition").size() == 2, "local file");
}
} // namespace

/// @brief Runs a single test without initializing MPI.
/// @param argc,argv Command-line arguments.
/// @return Zero for success, nonzero for a failure.
int main(int argc, char** argv) {
    try {
        check(argc == 2, "expected one case name");
        const std::string_view name = argv[1];
        if (name == "composition") composition();
        else if (name == "presence") presence();
        else if (name == "types") types();
        else if (name == "conversions") conversions();
        else if (name == "alternatives") alternatives();
        else if (name == "diagnostics") diagnostics();
        else if (name == "arrays") arrays();
        else if (name == "syntax") syntax();
        else throw std::runtime_error("unknown test name");
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
    return 0;
}
