# TOML configuration

A `configuration::Document` owns one parsed TOML tree. Each component takes a
`configuration::Table` and returns its own typed options. Defaults and physical
constraints belong to the component. The configuration module handles input,
conversion, diagnostics and tracking of consumed keys.

| CMake target | Entry point | Dependencies |
| --- | --- | --- |
| `krona::configuration` | `<krona/configuration/document.hpp>` | C++20 and toml++ |
| `krona::configuration_mpi` | `<krona/configuration/file.hpp>` | Local reader and `krona::mpi` |

Both targets work with `KRONA_LINALG_BACKEND=NONE`. The local interface can run
without initializing MPI or Kokkos.

## Reading a document

```cpp
#include <krona/configuration/document.hpp>

const auto document = krona::configuration::Document::parse(
    "[flow]\niterations = 100\n[flow.initial]\nvelocity = [1, 0, 0]", "case.toml");
const auto flow = document.root().table("flow");
const auto iterations = flow.value_or("iterations", 50);
flow.require("iterations", iterations > 0, "expected a positive iteration count");

const auto initial = flow.table("initial");
const auto velocity = initial.required<std::array<double, 3>>("velocity");
document.root().finish();
```

Use `Document::parse_file(path)` for a local file. The second argument of
`Document::parse(text, source)` is an optional diagnostic label. A copied
`Table` keeps the tree alive and shares its record of reads. Compose readers on
one thread. Return owning values to numerical code.

Each key argument names a single literal key. Use `table("flow").table("initial")`
for nested tables. Use `table("flow.initial")` for a literal key containing a dot.

## Values and checks

| Operation | Behavior |
| --- | --- |
| `required<T>(key)` | Requires the value and checks its type and range. |
| `optional<T>(key)` | Returns an empty optional only when the key is absent. |
| `value_or(key, fallback)` | Deduces the type from the default. A string literal produces an owning string. |
| `choice<Mode>(key, {{"steady", Mode::Steady}, {"transient", Mode::Transient}})` | Matches an exact string. Insert a default after the key for an optional choice. |
| `table(key)`, `optional_table(key)` | Open a child. An empty table is present. |
| `tables(key)` | Opens an array of tables in input order. |
| `contains(key)`, `is_string(key)` | Inspect presence or type without consuming a value. |
| `require(key, condition, message)`, `error(key, message)` | Report component constraints at the associated key. |

Strings and booleans require the corresponding TOML types. Integer destinations
require TOML integers within the destination range. Floating-point destinations
accept integers and finite reals. Rounding is allowed. Overflow and conversion
of a nonzero value to zero are errors. The same checks apply element by element
to `std::array<T, N>` and `std::vector<T>`, including nested arrays. Fixed sizes
must match exactly. For values obtained outside a table, `conversion.hpp`
provides `checked_integer<T>(value, where)` and `checked_real<T>(value, where)`.

Include `<krona/configuration/validation.hpp>` for `exactly_one(table, keys)` and
`at_most_one(table, keys)`. Both check presence and return the selected name.
The latter returns an empty optional when all candidates are absent. Read the
selected value with its own type.

```cpp
const auto key = krona::configuration::exactly_one(initial, {"value", "snapshot"});
if (key == "value") {
    set_uniform(initial.required<double>(key));
} else {
    load_snapshot(initial.required<std::string>(key));
}
```

## Composing readers

The owner of a scope calls `finish()` after all components have read that scope.
It checks all descendants, including entries in arrays of tables. Opening a table
consumes only the table key. A successful value read consumes that value, and
another reader may read it again. A key that nobody visited is unexpected.
A key that was only inspected is unused. Validation is explicit and repeatable.

Use `root.finish()` for a complete application schema. A reader that owns only
one field of a shared boundary file checks just that field. This lets a second
reader consume another field without reparsing the file. See
[scalar boundary conditions](../boundary/boundary-scalar.md).

Local failures throw `configuration::Error`. A diagnostic identifies the source,
line and column when available, and the qualified path. Indices start at zero,
as in `bc.toml:12:9 boundary_condition[1].scalar.dye.value`. Missing keys use the
location of their parent. The transport and physical boundary decoders that use
`toml_config::TomlReader` share the TOML parser and value conversions and retain
their own schema checks.

## Distributed input

```cpp
#include <krona/configuration/file.hpp>

const auto document = krona::configuration::read_document(path, comm);
const auto options = krona::mpi::guarded([&] {
    const auto root = document.root();
    auto result = read_options(root);
    root.finish();
    return result;
});
```

All participating ranks call `read_document(path, comm, master)` in the same
order with a common reader rank (default 0). Only that rank opens the file.
The text is broadcast and parsed once on each rank. File and syntax failures
terminate the job through the MPI error handler. Wrap subsequent component
reads and validation in `mpi::guarded` at the application boundary.

For raw text, `<krona/configuration/broadcast.hpp>` provides `read_master`
(local read on the designated rank), `broadcast` (collective string transfer)
and `read_broadcast` (both operations). They accept the communicator and an
optional reader rank after the path or string.
