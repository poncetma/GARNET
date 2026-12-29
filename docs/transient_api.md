# Transients through the model API

`Model`, `CylindricalModel`, and `TriReactor` share the same neutron-transient
interface and return `TransientModelResult`, for diffusion and the transport
methods (`method=`, see [transient methods](model_api.md#transient-methods-and-mesh-kinetics)).
They also support thermal feedback through `configure_thermal` and the
coupled methods, diffusion only. `MeshModel.transient` returns the same
result for diffusion and SP_N/SDP_N, without `state_at`, quasi-static marching or thermal
coupling. The underlying diffusion and time-integration solvers remain
available for specialized work. What each model runs with each method is in
the [capability tables](_generated/capabilities.md); a combination they
mark `no` raises `garnet.Unsupported`.

## A timed material change

```python
from garnet import CylindricalModel, Kinetics, PWR_TWO_GROUP, TimeControl

fuel = PWR_TWO_GROUP.replace(name="fuel")
core = (CylindricalModel(radius=60, height=120, cells=(12, 24))
        .fill(fuel).set_boundary(r="vacuum", z="vacuum")
        .set_kinetics(Kinetics([1e7, 3e5], [0.0065], [0.08])))
steady = core.steady(device="auto")
poisoned = fuel.replace(sigma_a=fuel.sigma_a * [1.0, 1.003])

run = core.transient(
    t_end=0.1, dt=0.01, time=TimeControl(scheme="bdf2"), device="auto",
    initial_steady=steady,
    materials_at=lambda t: {"fuel": poisoned} if 0.035 < t <= 0.08 else {},
    event_times=[0.035, 0.08],
)
print(run)
print(run.power_at([0.02, 0.06, 0.1]))
```

The initial eigenvalue `k0` critically adjusts the fission source, so an
unperturbed calculation stays at `P/P0 = 1` to solver accuracy.
`materials_at(t)` accepts a partial
name/index mapping or a complete ordered list; each mapping is relative to the
base model. Return cached material objects while the constants are unchanged.
The operator cache is keyed on object identity, so when the constants change,
return a new `Material` rather than mutating the arrays of one already
returned: an in-place edit to the same object is not detected and the solve
keeps the stale operator.

For moving assignments, `state_at(t)` returns a cached model with the same
grid, physical dimensions, boundaries, active cells and material count. Use
`at(t)` for the advanced problem specification: `(materials, material_map)`,
`(materials, material_map, mix_material, mix_weight)` or the same with a
fifth element, `bcf`, a field of boundary factors (diffusion only; the
transport methods take `None` there and raise `garnet.Unsupported` for a
factor field), or a `garnet.ProblemState` with those five fields. A two-array
return takes the model's volume mix (drum cores), for every method: before
2026-12-16 the S_N and 2D/1D transients ran it without the mix, silently,
and refused a five-entry return. These three callbacks are mutually
exclusive. The
[complete example](../examples/cylindrical_transient.py) includes a reflector
and accepts `--device cpu`, `--device gpu`, and `--adaptive`.

## Time steps, events and adaptive control

The time settings go in one typed argument, `time=TimeControl(...)`: the
scheme, a graded start, adaptive BDF or FTM, and quasi-static marching. They
mean the same for every method (diffusion, SP_N/SDP_N, S_N, 2D/1D); the FTM
schemes and adaptive FTM run for diffusion and SP_N/SDP_N. `dt` is a fixed width, a list
of widths (any widths under BDF, Crank-Nicolson and theta), or an adaptive
march's first width. `scheme="theta"` needs `weight`; `startup="graded"` is
for BDF3/BDF4 with a scalar `dt` and does not combine with adaptive control.
`event_times` are exact step ends where the history restarts, under every
scheme; a graded start grades again after each. At an event `t_e` the
callback still sees the pre-event state, so write `t > event` for the new
one. [Time integration](time_integration.md) covers schemes, events,
adaptive control, the FTM family, results, steppers, checkpoints and
quasi-static marching.

```python
from garnet import AdaptiveBDF

adaptive = core.transient(
    t_end=0.1, dt=0.005, device="auto",
    time=TimeControl(scheme="bdf3",
                     adaptive=AdaptiveBDF(rtol=1e-3, min_dt=1e-7, max_dt=0.01)),
    materials_at=lambda t: {"fuel": poisoned} if t > 0.035 else {},
    event_times=[0.035],
)
```

Constructor settings such as `dtype` belong in `solver_kwargs`. Common
`precond_degree`, `precond_dtype`, and `linear_solver` controls are also direct
arguments. `time=TimeControl(...)`, `tol_step`, `linsolve_kwargs`, and
`multigroup_kwargs` go to the time integrator. Mixed preconditioning is still
opt-in and is not supported by monolithic steps.

## Results and progress

The common result provides:

| Field or method | Meaning |
|---|---|
| `steady`, `k0` | Public time-zero steady report and critical-adjustment eigenvalue |
| `times`, `power` | Accepted times in seconds and normalized `P/P0`, including t=0 |
| `step_widths`, `n_steps` | Actual accepted widths and step count, for fixed or adaptive runs |
| `flux`, `flux_numpy` | Final scalar flux as NumPy; its grid axes are preserved |
| `precursors_numpy` | Final precursor fields copied to NumPy on request |
| `peak_power`, `peak_time`, `final_power` | Recorded extrema and final power |
| `power_at(times)` | Linear interpolation inside the recorded span; no extrapolation |
| `raw` | Original solver result, including device-resident flux and precursors |

Solver telemetry such as `time_orders`, `local_errors`, `rejected_steps`,
`step_iterations`, and `initial_state_reused` is forwarded from `raw` and
appears in tab completion. `dt` retains the first recorded width for
compatibility; use `step_widths` when the schedule varies. `power_at` samples
the recorded history; it is not a high-order dense-output formula.

```python
accepted = []
run = core.transient(
    t_end=0.1, dt=0.01, device="auto",
    on_step=lambda t, flux, power: accepted.append((t, float(power))),
)
```

`on_step` runs once after each accepted neutron step and never for rejected
attempts or the initial state, for every method. The flux is a private copy
on its current device, in the grid layout: a `(G, ...)` array on the batched
GPU diffusion path, otherwise a list of per-group arrays. It may be retained
across steps, and writing to it does not affect the solver. Ordinary
result reports transfer the final scalar flux to NumPy; device workflows can
use `run.raw.flux` and `run.raw.precursors`.

Public `initial_steady` results must be converged forward solutions of the
transient's own method matching the actual t=0 grid, boundary conditions,
cross sections, maps, and volume mixing. This is checked against saved
metadata, including after the original builder has been edited. A transport
method also needs the eigen solver, `steady(method, keep_solver=True)`, and
is checked to be the transient's own discretization at t = 0. `MeshModel` and
the transport quasi-static shapes solve their own initial state and refuse
one. Raw solver results retain their existing caller-owned
physical-compatibility contract. Reusing an initial eigenpair is not a
general transient restart/checkpoint facility; for that, use a
[stepper](model_api.md#coupling-hosts-steppers-precice-moose) and its
checkpoints.

Public steady results built with raw `xs_update`/`xs_update_at` field hooks are
rejected for automatic reuse: their effective spatial cross sections are not
captured by material metadata. The same restriction applies when the new
transient uses `xs_update_at`. Express the t=0 constants as model materials,
or use the low-level result with its explicit caller-owned compatibility check.

## Cylindrical r-z geometry

`CylindricalModel(radius, height, cells=(nr, nz))` represents a full body of
revolution. `add_region(material, r=(...), z=(...))` paints cell centres in an
annular axial region. `add_box` is an alias. `r="vacuum"` sets the cylinder
wall; `z=("reflective", "vacuum")` sets the lower and upper axial faces.
The r=0 face has zero area and is a natural symmetry axis. The y faces of an
r-z grid are the azimuthal seam, not a surface, so they are always reflective.
This also holds for a scalar `bc` passed to a low-level cylindrical `Grid`
solver.

`material_map` has shape `(nr, nz)` and scalar flux has shape
`(groups, nr, 1, nz)`. `radial_centers` and `axial_centers` provide coordinates.
`grid.cell_volumes` and steady `result.cell_volumes` contain full annular
volumes `π(r_outer² − r_inner²) Δz`. Thus `result.power_density(total_power=...)`
integrates to the requested full-core watts; there is no slice-power factor.
The existing scalar `Grid.cell_volume` retains its rectangular stencil meaning.

To use an existing structured benchmark definition without repainting:

```python
from garnet import Model

core = Model.from_grid(grid, materials, material_map, bc=bc, kinetics=kinetics)
run = core.transient(t_end=1.0, dt=0.01, at=problem_at, device="cpu")
```

`Model.from_grid` returns `CylindricalModel` for a cylindrical grid and copies
the material map. On Cartesian input, trailing one-cell axes are collapsed as
in a model built in 1-D or 2-D, so a single `bc` spec leaves them reflective.
An explicit per-axis or per-face `bc` that closes such an axis keeps it as a
physical one-cell slab. Before 2026-10-29 a scalar `"vacuum"` closed the
collapsed z axis of a 2-D grid too. Physical extents are preserved either way.

## Thermal coupling

The [thermal configuration](model_api.md#thermal-coupling) works for the
Cartesian, r-z and triangular models (`MeshModel` refuses it). Thermal
coupling is diffusion only: `coupled_steady(method=...)` and
`coupled_transient(method=...)` take `"diffusion"`, the default, and raise
`garnet.Unsupported` for another method. `coupled_transient` (also
quasi-static) accepts named `materials_at` as well as cached `state_at` and
the raw `problem_at` callback. Only one perturbation callback may be
supplied. Material count/order and the configured thermal/feedback indexing
stay fixed across states. It takes no `event_times`.

For coupled progress, `on_step(t, flux, power, temperature)` observes an
accepted neutron step after any due thermal exchange. Temperature is held
between those exchanges. Arrays remain on their current device and should be
treated as read-only.

The neutron march's controls enter through
`coupled_transient(time=TimeControl(scheme="bdf2", adaptive=AdaptiveBDF(rtol=1e-3)))`
(or the loose `transient_kwargs={"time_scheme": ..., "adaptive_bdf": ...}`).
Monolithic/BDF1 defaults are filled in as for neutron-only runs. Thermal exchange times are aligned by the coupled
driver without restarting BDF history. For fixed stepping, `dt_thermal` must
remain an integer multiple of `dt`.

`coupled_transient(..., time=TimeControl(quasistatic=QuasiStatic(...)))`
runs it quasi-statically (the former `quasistatic_transient`, removed
2026-12-08). The IQS predictor–corrector, its tolerances and counters are in
[quasi-static marching](time_integration.md#quasi-static-marching).

## Test evidence

Six test modules run their calculations through the public diffusion API:
cylindrical analytics (`tests/verification/test_cylindrical.py`), ANL-7416
(`tests/benchmarks/test_anl7416_8a1.py`), TWIGL/LMW
(`tests/benchmarks/test_twigl_langenbuch.py`), point-kinetics/BDF
(`test_transient_point_kinetics.py`), per-material kinetics
(`test_transient_per_material.py`), and triangular prompt-jump/inhour checks
(`test_transient_kinetics_theory.py`). Specialized solver-internal tests run
at the lower level in the same suite (`python -m pytest tests`).

The [workflow tests](../tests/verification/test_transient_model_api.py)
cover common results, callbacks, event schedules, adaptive-step rejection,
time-zero compatibility, physical annular volumes, and full/quasi-static
cylindrical coupling. Recorded results and reproduction details are in the
[V&V report](qa/check_log_2026-10.md#transient-api-and-cylindrical-check).
