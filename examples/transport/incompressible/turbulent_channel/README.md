# Steady channel flow with SA-neg

A uniform inlet feeds a 4 m long channel with a 1 m gap. The 40 × 32 × 1 mesh clusters cells near both no-slip walls.
The two spanwise planes use symmetry. The outlet fixes gauge pressure at zero.

## Run

From this directory, use the same number of ranks for partitioning and solving.

```sh
krona_mesh_generator mesh.toml mesh.cgns
mpirun -np 2 krona_mesh_partitioner mesh.cgns mesh.h5
mpirun -np 2 krona_incompressible_solver mesh.h5 flow.toml bc.toml -vv
```

The solver writes `out/steady/incompressible.h5`. Check the SA residual in the log and the `nu_tilde` field
in the snapshot. It should be zero on both walls and 0.0005 m²/s at the inlet.

## Change the inlet

[flow.toml](flow.toml) sets the initial field and enables SA-neg. [bc.toml](bc.toml) sets the inlet
and reverse-flow values separately. To vary the inlet across the gap, set only its
`[boundary.turbulence]` entry to `nu_tilde = "inlet.csv"` and save this file in the run directory.

```csv
y,value
0.0,0.0001
0.5,0.0005
1.0,0.0001
```

The outlet uses its own value only where the corrected mass flux points into the channel.
