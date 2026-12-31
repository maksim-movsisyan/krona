# Turbulence boundary conditions

Use the physical patches you already set up for the flow. Each turbulence equation gets a [projected view](../../boundary/boundary.md) of those patches. It shares the mesh and the execution instance with the flow. It does not allocate face fields or copy the patch list.

Link `krona::transport_turbulence_boundary` for these adapters. The local models alone only need `krona::transport_turbulence`.

## One SA equation

```cpp
#include <krona/transport/turbulence/boundary/spalart_allmaras.hpp>

namespace turb = krona::transport::turbulence;
const auto nu_bc = turb::sa::boundary_view(flow_bc, inlet_nu_tilde, backflow_nu_tilde);
const auto step = solver.iterate_steady(nu_bc, flux, diffusion, source);
```

Here `flow_bc` is the physical boundary manager. The [scalar solver](../../solvers/solver-scalar.md#5-nonlinear-updates) uses the same view for gradients, diffusion and convection. Give it the actual signed face flux for the current iteration.

Supply the working variable $\tilde\nu$ in units of area per time. Keep its sign, including on backflow. The input has the same units when the equation transports $\rho\tilde\nu$. The face mass flux already includes density.

| Flow patch | Face value for gradients and diffusion | What incoming fluid carries |
| --- | --- | --- |
| Velocity, total conditions or supersonic inlet | Prescribed inlet value | Inlet value |
| Pressure outlet | Zero normal gradient | Backflow value if the physical outlet allows it |
| Far field | Zero normal gradient | Ambient value supplied through the inlet argument |
| Supersonic outlet | Zero normal gradient | Reverse flow raises an error |
| Stationary or moving no-slip wall | Zero for SA, for any thermal condition | The flow solver enforces no penetration |
| Slip wall or symmetry | Zero normal gradient | The flow solver enforces no penetration |

The sign of each face flux decides whether fluid enters the domain. One outlet can have both directions at once. For example, a recirculation zone can bring fluid in near the wall while the core flows out. Only the incoming part reads the backflow value. The diffusion operator still uses a zero normal gradient over the whole outlet, including its usual tangential correction on skew faces.

You can omit the backflow argument if you expect only outflow. Incoming flux then triggers the scalar convection diagnostic. Supplying a value never overrides `BackflowMode::Reject`. Both `DirectionTemperature` and `TotalConditions` allow a turbulence profile. The flow model checks its own pressure, direction and thermal data.

For a closed cavity use `turb::sa::boundary_view(flow_bc)`. An inlet or far-field patch needs an explicit value. An unsupported physical condition raises an error when the view visits that patch.

## Reading model data from a boundary file

Link `krona::transport_turbulence_config` for file input. The [SA-neg TOML examples](../../solvers/solver-turbulence.md#inlet-and-reverse-flow)
show how to set separate inlet and backflow values. The same reader also supports a prescribed
ambient value at a far field when the physical model supports that condition.

```cpp
#include <krona/transport/turbulence/boundary/config.hpp>
#include <krona/transport/turbulence/boundary/tabulated.hpp>
#include <krona/transport/turbulence/boundary/spalart_allmaras.hpp>
#include <krona/boundary/physical/tabulated_config.hpp>
#include <functional>

namespace turb = krona::transport::turbulence;
const auto bc = turb::sa::read_config(path, comm);
krona::boundary::physical::configure_tabulated(flow_bc, bc.physical, host, comm);
flow_bc.finalize();
const turb::IncomingProfiles<Real, Exec> profiles(bc.nu_tilde, layout.catalog(), host, comm, exec);
const auto values = std::cref(profiles);
const auto nu_bc = turb::sa::boundary_view(flow_bc, values, values);
```

The configuration stores one incoming value per prescribed patch ID. The physical role selects
inlet or backflow for that patch. The same selector serves both arguments. Construct the profiles
once on all ranks, including ranks with empty patch ranges. Each CSV is sampled at local face
centroids and uploaded before the solve. The view borrows the manager and selector, so keep both
alive for every solve that uses it.

To share the document with additional scalar readers, pass a `boundary::PatchDocument` to
`turb::sa::parse_config` and [select the other fields](../../boundary/boundary-scalar.md#9-toml-and-csv-configuration)
from the same document.

## Profiles and multiple patches

Pass a number, a [patch array](../../boundary/boundary-scalar.md#5-profiles) or a device function that reads the face coordinates and time. Each evaluation uses the current time, so you can keep the same view as the flow evolves.

```cpp
struct Ramp {
    using Real = krona::ComputeReal;
    Real level;
    Real rate;
    Real slope;

    KOKKOS_INLINE_FUNCTION Real operator()(const krona::boundary::FaceContext<Real>& c) const {
        return level + rate * c.time + slope * c.y;
    }
};
```

If two inlets need different data, select the provider on the host. This example reads an array at one inlet and uses the ramp at all other inlets. The callback calls `emit` exactly once per active patch. Only the selected provider goes to the device.

```cpp
const auto data = krona::boundary::profile::patch_values(range, local_values);
const auto inlet = [data, range, ramp](krona::boundary::PatchRange patch, const auto& emit) {
    if (patch.patch_id == range.patch_id) emit(data);
    else emit(ramp);
};
const auto nu_bc = turb::sa::boundary_view(flow_bc, inlet, backflow_nu_tilde);
```

Use the same approach for several outlets. A patch array needs one value per local face in patch order. The view checks the range when it visits the patch. Keep the flow manager at a fixed address and keep all borrowed arrays alive until the kernels finish. After changing physical bindings, finalize the manager again. Existing views then see the new conditions.

## Other turbulence equations

Use `turb::boundary_view(flow_bc, wall, inlet, backflow)` once per scalar. Pass a scalar condition for `wall`, or a host callback that selects the condition by patch. For example, the SA helper passes `krona::boundary::scalar::FixedValue<Real>{0}`. Each equation can supply a different wall relation and its own profiles. The adapter has no dependency on a particular flow solver.
