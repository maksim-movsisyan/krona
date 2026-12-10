# Discontinuous scalar advection

A rectangular pulse moves to the right with velocity $(1,0,0)$. At time $t$ the exact solution is
one between $x=0.25+t$ and $x=0.75+t$, and zero outside that interval. The exact average in a cell
is the fraction of its extent in $x$ covered by the pulse. Both fronts stay inside the channel
through the final time $t=0.125$.

## Run

From `examples/transport/scalar`, reuse the mesh and boundary conditions from
[smooth advection](../smooth_advection/README.md). Generate and partition the mesh as shown there
if needed. Use the same MPI size here as when partitioning the mesh.

```sh
mpirun -np 2 krona_scalar_transport smooth_advection/mesh.h5 \
    discontinuous_advection/transport.toml smooth_advection/bc.toml \
    --case discontinuous_advection --vtu=out/discontinuous_advection/quadratic -v
```

Run again with `cell_limiter = "barth_jespersen"` under `scalars.phi.numerics.reconstruction`
and use `--vtu=out/discontinuous_advection/quadratic_limited` to keep both results. For an upwind
reference, set `method = "upwind"` and `cell_limiter = "none"` in the same section. Keep the
partition, timestep and number of steps the same for all three runs. The example uses backward
Euler with an advective Courant number of 0.03 on the supplied mesh.

## Read the results

The final `pulse bounds` line gives the global minimum and maximum of the computed cell averages.
`undershoot` measures how far the minimum falls below zero, and `overshoot` how far the maximum
exceeds one. `transition_volume_percent` is the percentage of the domain occupied by cells with
$0.1 < \bar\phi < 0.9$. On this channel it measures how much of the domain the two fronts span
at those thresholds. Compare the VTU fields `phi`, `phi_exact` and `phi_error` to see the shape
of each front and any oscillations within the range $[0,1]$.
