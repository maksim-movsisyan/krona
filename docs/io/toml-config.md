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

Use `table.finish_except("scalar")` when a component owns the entire patch except for
a separately managed child table. The child must be a table if present. A later
`root.finish()` still checks that every entry under it has been read. The
[physical reader](../boundary/boundary-physical.md) performs this check on the patch
after the active model has consumed its own settings.

Local failures throw `configuration::Error`. A diagnostic identifies the source,
line and column when available, and the qualified path. Indices start at zero,
as in `bc.toml:12:9 boundary_condition[1].scalar.dye.value`. Missing keys use the
location of their parent.

## Transport applications

Each transport configuration target provides three ways to obtain the same
owning `Configuration`. The table overload takes a document root, checks the
selected section and throws `configuration::Error` locally. The text overload
parses on the calling process. The file reader loads a document collectively.
Both the text and file entry points use the application's MPI failure handler.

| CMake target | Namespace under `krona::transport` | Scope checked on return |
| --- | --- | --- |
| `krona::transport_scalar_config` | `scalar` | One literal name in `[scalars]` |
| `krona::transport_compressible_config` | `compressible` | `[flow]` for the compressible solver |
| `krona::transport_incompressible_config` | `incompressible` | `[flow]` including all enabled coupled equations |

To read several sections of a local file, link `krona::configuration` and the
configuration targets for the requested equations. For distributed input,
link `krona::configuration_mpi` and use `read_document(path, comm)` instead of
`Document::parse_file(path)`.

```cpp
#include <krona/configuration/document.hpp>
#include <krona/transport/scalar/config.hpp>

const auto root = krona::configuration::Document::parse_file("transport.toml").root();
const auto dye = krona::transport::scalar::parse_config(root, "dye");
const auto tracer = krona::transport::scalar::parse_config(root, "tracer");
root.finish();
```

The final check assumes that these two scalar tables cover the entire file.
A reader of one selected scalar can leave unrelated sections to other readers.
Inside a flow section, the initial conditions and linear solvers may belong to
several equations. The flow reader calls `finish()` after all enabled equations
have consumed their settings.

Pass `config.solver` to the numerical solver. The application owns
`config.initial`, the physical step count `config.steps` and
`config.output` of type `krona::transport::OutputOptions`. Its members are
`directory`, `every` and `gradients`. The command-line output directory takes
precedence over the configured path.

The scalar and compressible readers require positive linear iteration limits
and leave the preconditioning side to the solver. SIMPLE and its coupled
equations can request a zero limit or an explicit side. The pressure system
keeps its CG and AMG defaults when a table supplies only selected overrides.

## Reusable components

Link `krona::configuration_components` and include the readers you need from
`<krona/configuration/components/>`. They use the option types owned by the
numerical modules. They work with `KRONA_LINALG_BACKEND=NONE` and require no MPI
or Kokkos runtime.

Pass a table and the destination settings. Each reader starts with the caller's
defaults, updates the keys it owns and checks constraints local to that component.
The caller selects the table name, decides whether it is required, checks
relationships between components and calls `finish()` on the scope it owns.
For example, a linear system can start with its own choice of method and
preconditioner.

```cpp
#include <krona/configuration/components/linear_solver.hpp>
#include <krona/configuration/document.hpp>

const auto root = krona::configuration::Document::parse(
    "[pressure]\nrestart_length = 25\n[pressure.trilinos]\npreconditioner_update_every = 3").root();

krona::linalg::SolverOptions pressure;
pressure.method = "CG";
pressure.preconditioner = "AMG";
krona::configuration::read_linear_solver(root.table("pressure"), pressure);
root.finish();
```

This sets the restart length and preconditioner refresh interval. The method
and preconditioner stay at CG and AMG. The relative tolerance remains unset
until the backend applies the default for the linear system precision.

### Spatial discretization

| Header | Reader | Scope |
| --- | --- | --- |
| `gradient.hpp` | `read_gradient(table, options)` | Gradient method, interpolation and pivot tolerance in (0, 1). |
| `reconstruction.hpp` | `read_reconstruction(table, options, support)` | Face reconstruction, method-specific parameters and limiters. |
| `quadrature.hpp` | `read_quadrature(table, scheme, support)` | Only the `quadrature` key. Flux or convection settings can share this table. |

The default support includes all implemented choices. Pass
`CellLimiterSupport::BarthJespersenOnly` for an operator that allows
`none` and `barth_jespersen`. Pass `QuadratureSupport::CentroidOnly` for an
operator that uses one face point. These checks also apply to inherited choices.

Only `muscl_kappa` accepts `kappa` in [-1, 1]. Only `tvd` accepts `tvd_limiter`.
Both accept `skew_correction`. A cell limiter requires high-order reconstruction.
Only `venkatakrishnan` accepts a nonnegative `regularization`. Callers that need
individual limiters can use `read_cell_limiter` or `read_tvd_limiter`.

### Time, iterations and snapshots

| Header | Reader | Scope |
| --- | --- | --- |
| `time.hpp` | `read_time(table, scheme, dt, steps)` | `steady`, `backward_euler` or `bdf2`. A transient run needs a positive step size and count. Supplying either for a steady run is an error. |
| `iteration.hpp` | `read_outer_iteration(table, options)` | Positive `iterations` and `relaxation` in (0, 1]. |
| `iteration.hpp` | `read_pseudo_time(table, options)` | Positive `cfl`, `iterations`, relaxation and a residual target pair. The input key `iterations` sets the pseudo-time update limit. |
| `controls.hpp` | `read_positive_integer`, `read_relaxation` | Read individual controls by key, including component-specific relaxation names. |
| `controls.hpp` | `read_tolerances(table, relative, absolute, policy)` | Converts targets in the destination precision. The relative target belongs to [0, 1) and the absolute target must be nonnegative. |
| `output.hpp` | `read_output(table, directory, every, gradients)` | Optional nonempty path, nonnegative interval and gradient output flag. Zero selects final output only. |

The solver owns the time discretization and the application owns the step
count. Passing their members directly keeps both defaults in their respective
owners. The output reader also accepts separate members and performs no file I/O.

Residual targets require at least one positive value by default. Use
`TolerancePolicy::AllowBothZero` only for equations that support it. SIMPLE
momentum and continuity residuals have separate criteria, and pressure
compatibility has its own tolerance rules.

### Linear systems

`linear_solver.hpp` reads a single `linalg::SolverOptions` through
`read_linear_solver(table, options, capabilities)`. The backend interprets method
and preconditioner names. The reader validates nonempty names, tolerances,
iteration and restart limits, the residual verification flag and the
preconditioning side. A zero iteration limit requests an initial residual
check. An explicit relative tolerance of zero requires a positive absolute target.

`LinearCapabilities` controls which inputs the caller exposes. All three
capabilities are enabled by default. Set `.side = false` to reject an explicit
side, `.zero_iterations = false` to require a positive limit, or
`.trilinos = false` to reject the entire backend table.

`trilinos.hpp` provides `read_trilinos(table, options)` for nested overrides.
It preserves omitted optional values. Relaxation sweeps, damping and the
preconditioner update interval must be positive. The fill level may be zero.
The damping factor is independent of the outer relaxation bound.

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
