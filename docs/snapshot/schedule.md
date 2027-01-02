# Snapshot schedule

Include `<krona/snapshot/schedule.hpp>` and link `krona::snapshot`. A schedule selects a path for an accepted state. The [writer](writer.md) still accepts any path, so a one-off save needs no schedule.

```cpp
namespace snap = krona::snapshot;
const auto files = snap::Schedule::prepare(comm, directory, "flow.h5", every);
snap::Writer writer(exec, block, comm);
if (files.enabled()) {
    writer.add(pressure, velocity);
    writer.finalize();
}

const auto offset = snap::restart_offset(initial, steps);
for (std::uint64_t i = 0; i < steps; ++i) {
    const auto result = advance();
    const krona::io::solver_fields::Step step{offset + i + 1, result.time, dt};
    const auto path = files.path(step, i + 1 == steps);
    if (!path.empty()) writer.write(path, step);
}
```

Call `prepare` on all mesh ranks with identical settings, including when the directory is empty. It checks agreement and creates the shared directory on rank zero. The final name is a single filename. Each call to `path` is local. Pass the same accepted step and final flag on every rank.

| Settings | Output |
| --- | --- |
| Empty directory | Disabled, even for the final state |
| Steady state (`dt == 0`) | Final filename once, with the supplied iteration count in the file |
| Transient, `every == 0` | Final filename once |
| Transient, `every > 0` | `step_N.h5` at each multiple of `every` and at the last accepted step |

A final step on an interval produces one path. Use a directory where the selected files do not already exist.

For a transient run, pass the metadata from the [reader](reader.md) as `initial`, or use a default step for a fresh start. `restart_offset` checks that adding the requested number of steps fits the index type. It ignores steady iteration counts. Numbering uses absolute accepted steps, so restarting at step 6 with an interval of 4 and advancing four steps saves steps 8 and 10. The solver supplies the physical time and last step size.
