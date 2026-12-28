# Model API expansion plan

Audit date: 4 December 2026, on `main`. The audit reads the high-level API
(`garnet/model.py`, `garnet/_model_support.py`) against the low-level solver
surface, all 58 top-level examples plus `examples/precice/`, the feature tests,
and the five user docs. It also accounts for the 13 commits on
`time-rollback-coupling`. Small CPU probes confirmed the behaviour reported in
§2.

The [diffusion API audit](api_audit.md) (23 October 2026) already fixed the
following, and they are not repeated here:

- `steady`/`run` parity;
- `with_materials` and `Material.replace`;
- `power_density` and `material_summary`;
- `solver_kwargs` conflict checks;
- the named thermal configuration;
- `from_grid` and `CylindricalModel`;
- event schedules and `on_step`.

Its two open items are revisited in D4 (MeshModel exposure) and P5 (checkpoint and restart).

## 0. Summary

- **The high-level API covers 1 of 3 transport families.** It covers diffusion
  and SPN/SDPN for steady solves, but only diffusion for transients. S_N,
  hybrid S_N/diffusion, SPN/SDPN/S_N transients, noise, perturbation, effective
  kinetics, pin power and the SPH/homogenization loop all require building
  solver classes from model internals.
- **Only 14 of 58 examples use the model API, and only 9 use it exclusively.**
  The main cause is that the benchmark builders (`build_hpmr2d/3d`, C5G7,
  TWIGL) return plain dataclasses with no bridge to `TriReactor` or `Model`.
  About 30 files unpack `p.grid, p.materials, p.material_map, active=…,
  mask_bc=…, mix_*=…` by hand.
- **Several low-level capabilities are complete but have no front end.** The
  mesh transient and adjoint work (`MeshDiffusionEigenSolver`,
  `test_mesh_transient.py`), but `MeshModel` stays steady-only. SPN/SDPN
  transients exist but `transient()` hard-codes diffusion.
- **Docs contradict each other on scope.** For example, user_guide says SPN is
  tri-grid only and coupling is Cartesian/tri only; both are wrong. There is no
  user-facing doc for noise, perturbation, ADF, hybrid S_N or the transport
  transients.
- **The branch widens the gap.** It adds 2D/1D, Checkpointable steppers and
  preCICE/MOOSE adapters (about 27k lines). None of it touches `model.py`, and
  `sn_2d1d`/`cart_2d1d` are not even exported.

## 1. Capability-coverage matrix

The four entries in each matrix row (`a / b / c / d`) are for **Model / CylindricalModel / MeshModel / HexLattice→TriReactor**.

- **full**: one public call on the model.
- **partial**: reachable only through `solver_kwargs`/`**solve_kw`, or a
  geometry or option subset is missing.
- **none**: only reachable by building low-level objects.
- **n/a**: the solver does not support that geometry.

### 1a. Steady solvers and geometry

| Capability | Low-level entry point | Model / Cyl / Mesh / Tri | Notes |
|---|---|---|---|
| Diffusion k-eigen | `DiffusionEigenSolver` solver.py:946; `UnstructuredDiffusionSolver` mesh.py:985; `TriDiffusionEigenSolver` tri.py:663 | full / full / full / full | model.py:952, 1197, 1422 |
| SP1–7, SDP1–3 | `_STRUCTURED`/`_TRI` model.py:58-65; `SDPNEigenSolver` solver.py:1116 | full / full / none / full | Mesh `run` has no `method` (model.py:1197). r-z has no Marshak vacuum (spn.py:481) |
| Adjoint steady | `solve(adjoint=True)` solver.py:615; `MeshDiffusionEigenSolver` mesh.py:947 | full / full / none / full | The mesh adjoint exists but is not wired |
| Cartesian S_N (2-D) | `SNTransportSolver` sn.py:423 | none / n/a / n/a / n/a | nz==1 only (sn.py:484). bc limited to vacuum/reflective |
| Triangular / prism S_N | `TriSNTransportSolver` tri_sn.py:200 | n/a / n/a / n/a / none | bc limited to vacuum/periodic (tri_sn.py:322). Has `adjoint=` in its constructor |
| Spherical 1-D S_N | `SphereSNSolver` sphere_sn.py:149 (not exported) | no builder | Used only by the Godiva tests |
| Hybrid S_N/diffusion | `HybridSNDiffusionSolver` hybrid_sn.py:59; `HybridTriSNDiffusionSolver` hybrid_tri_sn.py:92 | none / n/a / n/a / none | `sn_mask` arrays are built by hand |
| Hybrid SPN mask | `hybrid_mask=` solver.py:480 | partial / partial / n/a / partial | Only via `solver_kwargs`; hpmr_hybrid.py:39 bypasses the model |
| 2D/1D transport | branch: `TriSN2D1DSolver`, `CartSN2D1DSolver` (sn_2d1d.py, cart_2d1d.py) | none (branch only) | Not exported, even on the branch |
| Wielandt shift | `solve(wielandt_shift, wielandt_mode)` solver.py:615-621 | partial / partial / none / partial | Only via undocumented `**solve_kw` (test_wielandt.py:127-129) |
| S_N acceleration (DSA/CMFD) | `acceleration`, `outer_acceleration`, `cmfd_*` sn.py:473; tri_sn.py:294-305 | none | Only exists with S_N |
| Precision, preconditioner, linear solver | `dtype`, `precond_degree`, `linear_solver` | partial (all four) | Untyped `solver_kwargs` |
| Volume-mixed cells (drums, C5G7 pins) | `mix_material`/`mix_weight` in `Fields` | none / none / none / full | `from_grid` has no mix arguments (model.py:787). c5g7_td.py:33 and c5g7_meshconv.py:58 bypass |
| Drum-band refined mesh | `refine_drum_band` drum_mesh.py:89 | – / – / none / partial | `build_mesh` returns `TriMeshProblem`, not a `MeshModel` (model.py:1836) |
| Cartesian ADF / tri DF / bcf | `adf=` solver.py:957; `df=, bcf=` tri.py:678; `bcf` mesh.py:1033 | partial / none / partial / partial | Only via `solver_kwargs` with hand-built face arrays (`assembly_face_factors` adf.py:20) |
| Benchmark problems | `build_hpmr2d/3d` benchmarks/hpmr.py:468, 748; c5g7, twigl | partial (`from_grid`, no mix) / – / none / none | `HpmrProblem` fields equal `TriReactor.__init__` args (hpmr.py:450) |

### 1b. Transients, coupling and analysis

| Capability | Low-level entry point | Model / Cyl / Mesh / Tri | Notes |
|---|---|---|---|
| Diffusion transient | `TransientSolver` transient.py:395 | full / full / none / full | The mesh path works through `MeshGrid` (test_mesh_transient.py:69-80) |
| BDF / θ / FTM / adaptive | `solve(time_scheme, adaptive_bdf, adaptive_ftm, ftm_kwargs, …)` transient.py:628-648 | partial (all) | Untyped `**solve_kwargs`, missing from the `transient()` signature (model.py:505) |
| SPN/SDPN transient | `TransientSDP1Solver` transient.py:2321 [2026-12-16: removed; use `TransientSDPNSolver(order=1)`]; `TransientSDPNSolver`/`TransientSPNSolver` :2531/:2847 | none (all) | model.py:554 hard-codes `TransientSolver`; `_initial_steady` rejects non-diffusion (model.py:480) |
| S_N transient | `TransientSNSolver` transient.py:2859 | none / n/a / n/a / none | Global kinetics only |
| Neutron-only IQS / point kinetics | `project_effective_kinetics` quasistatic.py:241; `integrate_point_kinetics` :533 | none (all) | `quasistatic_transient` requires `configure_thermal` (model.py:680) |
| Coupled steady / transient / IQS | `CouplingContext` coupling.py:126; `coupled_transient` :474; quasistatic.py:1677 | full / full / none / full | `ConductionSolver` has no `MeshGrid` support (thermal.py:153) |
| Critical drum-angle search | `criticality_search` coupling.py:958 | – / – / – / none | Takes a `rebuild(angle) -> CouplingContext` closure |
| Drum worth curve / adiabatic PK | `adiabatic_point_kinetics` quasistatic.py:1716; `sn_effective_kinetics` tri_sn.py:3886 | – / – / – / partial | A `set_drum_angle` + `build` loop by hand (hpmr_hexlattice.py) |
| First-order perturbation | `first_order_reactivity(ref_solver, fwd, adj, pert_solver)` perturbation.py:38 | none (all) | Needs solver objects, which the model discards |
| Noise (frequency domain) | `NoiseSolver` noise.py:198; `NoiseSource` :104 | none / none / n/a / none | Supports `Grid` and `TriGrid`; eight examples bypass the model |
| External coupling (preCICE) | `neutronics_step`/`thermal_step` coupling.py:243/331; branch `PreciceAdapter`, `MooseExternalApp` | partial (via `coupling_context`) / partial / none / partial | precice/neutronics.py:64-76 uses `ctx._state, ctx._k` |
| Checkpoint / rollback | branch `Checkpointable`, `RollbackController` rollback.py; steppers | none | api_audit open item 2 |

### 1c. Outputs and data

| Capability | Low-level entry point | Model / Cyl / Mesh / Tri | Notes |
|---|---|---|---|
| Power density, balance, material summary | `ReactorResult` model.py:150-232 | full (all) | – |
| Pin-power reconstruction | `reconstruct_pin_powers` pin_power.py:125; `sample_power_shape` :90 (module not exported) | – / – / none / none | test_pin_power_3d.py:19-63 uses `core.raster`, `core.material_map` and `core.active` |
| Homogenization / SPH | `flux_weighted_homogenize` sph.py:120; `sph_correct` :619; `SphDfTable` equivalence.py:621 | partial (all) | Only the hand-off (`with_materials`) is public. The loop is hand-written (hpmr_sph_*.py, test_sph.py:495 uses `model._full_bc()`) |
| Equivalence zones | `drum_core_zones(lattice, model)` equivalence.py:425 | – / – / – / partial | – |
| XS readers (Griffin, FEMFFUSION, GenFoam) | griffin_xs.py:146/225; femffusion.py:83/164; genfoam.py:248 | full (all) | They return `Material` objects, which the models accept |
| Telemetry and profiling | `result.raw`; coupled `phase_seconds`; profiling.py | partial (all) | Examples read `hyb.sn._sweep_count` (hpmr_sn_accel_benchmark.py:70) |

## 2. Deficiencies, ranked by user impact

### D1. No bridge from benchmark problems to models (highest impact)

- `HpmrProblem` (benchmarks/hpmr.py:450) has exactly the `TriReactor.__init__`
  fields. Even so, about 30 examples and tests unpack it by hand. Examples:
  - hpmr_2d.py:34-36
  - hpmr_eigen_scaling.py:35-38
  - noise_hpmr_localization.py:68-70
  - hpmr_sph_sn_reference.py:70-87
- C5G7, TWIGL and the reflected slab are in the same position.
- `Model.from_grid` has no `mix_material`/`mix_weight`, so C5G7 cannot enter
  `Model` at all (c5g7_td.py:33-36, c5g7_meshconv.py:58, sdpn_c5g7.py:41).
- `HexLattice.build_mesh` returns a `TriMeshProblem`, not a `MeshModel`.

### D2. Missing solver families in `steady`/`transient`

- **No `method="sn"` or hybrid method:**
  - hpmr_tri_sn.py:56
  - hpmr_3d_sn.py:44
  - hybrid_tri_sn_hpmr.py:49-54
  - hybrid_sn_hpmr.py:60-65
  - sn_dsa_benchmark.py
- **`transient()` has no `method`.** Trying one fails late, as a `TypeError`
  in `solve`. SPN/SDPN/S_N transients bypass the model:
  - sdpn_brantley_larsen_transient.py:105-107
  - transient_sn_pk_benchmark.py:63
- **Neutron-only quasi-static needs a dummy thermal configuration**
  (model.py:742 → `coupling_context` raises at :680-681).

### D3. Analysis workflows need solver objects or internal arrays

- **Perturbation and effective kinetics need the solver.**
  `first_order_reactivity` and `project_effective_kinetics` take *solvers*,
  but `steady()` discards its solver. Result objects keep only `raw`.
  Examples: noise_transfer_function.py:41-43 (`ns.eig`), test_perturbation.
- **Noise.** Sources and detectors are raw `grid.shape` arrays:
  - noise_hpmr_heatpipe.py:88-102
  - noise_hpmr_localization*.py:60-100
  - the `_3d` variants call `np.repeat(rasterize_hex_sites(...))` by hand
- **Pin, assembly and axial powers are computed by hand:**
  - c5g7_2d.py:21-27
  - hpmr_3d.py:50-56
  - hpmr_sph_assembly_zones.py:75-80
  - bernal_adf_benchmark.py:119-125
- **SPH loop.** Users write `coarse_solve` closures and use
  `region = material_map` and `p.grid.cell_volume` (hpmr_sph_*.py,
  test_sph.py:463-495 via the private `model._full_bc()`).
- **Drum trajectories** are hand-built `(materials, map, mix, weight)` tuples
  (hpmr_bdf_cpu_benchmark.py:29-66, hpmr_quasistatic_benchmark.py:87-110),
  even though `set_drum_angle` + `state_at` exists. There is no drum-worth or
  critical-angle helper.

### D4. MeshModel lags its own solver

- **Missing methods.** `MeshModel` has no `set_kinetics`, `transient`,
  adjoint, `method`, `from_problem` or thermal support (model.py:1097-1219).
  Mesh transient and adjoint are verified at low level
  (test_mesh_transient.py, 2026-11-19). The premise of api_audit item 1 is
  therefore out of date for the neutronics part.
- **Signature trap.** `MeshModel.run(device, tol_k, …)` takes `device` first,
  so `mm.run("sp3")` treats `"sp3"` as a device. `Model.run` and
  `TriReactor.steady` take `method` first (model.py:952, 1197, 1422).
- **Boundary.** It accepts a single albedo only (model.py:1170). There are no
  per-tag boundary conditions.

### D5. Inconsistent signatures and naming across model classes

| Item | Model / Cyl | MeshModel | HexLattice | TriReactor |
|---|---|---|---|---|
| Steady call | `run(method, device, adjoint, tol_k, tol_source, *, solver_kwargs)` | `run(device, tol_k, tol_source, *, solver_kwargs)` | `run(method, …, samples, **solve_kw)` | `steady(method, …, solver_kwargs=None)` (not keyword-only) |
| Result back-reference | `ModelResult.model` | `ReactorResult.model` (set ad hoc, :1215) | – | `ReactorResult.reactor` (no `.model`, probe-confirmed) |
| `set_kinetics` | `(velocities, beta, decay, chi_delayed, *, kinetics)` | missing | `(kinetics=None, **components)`, no group check until `build` | `(kinetics=None, *, velocities, …)` |
| `set_boundary` | `(spec, *, x, y, z)` / `(spec, *, r, z)` | `(spec)`, validated | `(spec)`, **not validated** | none (constructor `bc`/`mask_bc`) |
| `materials`, `material_map` | read-only copies, squeezed shape | read-only copies | – | mutable public attributes, full shape |
| Boundary accessor | private `_full_bc()` (used by test_sph.py:495) | `_bc` | `_bc` | `bc`, `mask_bc` |
| Material list | index 0 = fill | index 0 = fill | void inserted at index 0 (probe: `['void', 'fuel', 'refl']`) | as given |

Other inconsistencies:

- **Result types.** Coupled results (`CoupledResult`,
  `CoupledTransientResult`, `QuasiStaticResult`) have no `summary()` or
  `power_density`, unlike `ReactorResult` and `TransientModelResult`.
- **`step_widths` type.** It is a list attribute on `CoupledTransientResult`
  but a NumPy property on `TransientModelResult`.

### D6. Settings reachable only through untyped dicts or `**kwargs`

- **Transient time control.** `time_scheme`, `adaptive_bdf`, `adaptive_ftm`,
  `ftm_kwargs`, `step_solver`, `multigroup_kwargs`, `bdf_restart_times` and
  `transient_kwargs` all go through `**kwargs` (cylindrical_transient.py:33-40,
  hpmr_adaptive_coupled_benchmark.py:51-70,
  exponential_transient_benchmark.py:66-72, hpmr_bdf_cpu_benchmark.py:78-88).
- **Steady acceleration.** `wielandt_shift`/`wielandt_mode`,
  `anderson_depth` and `multigroup_kwargs` are absent from the signatures.
- **Construction settings.** `hybrid_mask`, `adf`, `df`/`bcf`,
  `marshak_vacuum`, `dtype` and `precond_dtype` are only reachable through
  `solver_kwargs`.
- **Coupling context mutated after creation.**
  - hpmr_bulk_insertion.py:106-107 sets `ctx.dtype` and `ctx.kinetics`.
  - hpmr_adaptive_coupled_benchmark.py:41 calls
    `replace(ctx, thermal_materials=…, _thermal=None)`.
  - precice/neutronics.py:64-76 uses the private `ctx._state, ctx._k`.

### D7. Missing validation and errors

- `HexLattice.set_boundary("garbage")` is accepted. Both `set_boundary` and
  `build` succeed, and the call fails only in `steady` with
  `could not convert string to float` (probe; model.py:1711).
- `TriReactor.steady(method="sn")` gives the generic list-of-methods error. It
  does not point to `TriSNTransportSolver`.
- `transient(method=…)` (or any typo in a kwarg) only fails inside
  `TransientSolver.solve`.
- `HexLattice.run` swallows `samples`, which is documented as "ignored"
  (model.py:1721).
- A user material named `"void"` collides with the inserted void, so named
  `with_materials` raises "ambiguous".
- `HexLattice.set_kinetics` does not check the group count until `build`.

### D8. Doc drift (from a grep-verified review of 5 docs)

1. **user_guide.md:27** says SPN/SDPN run "on the tri-grid" only. `Model` and
   `CylindricalModel` accept all 8 methods.
2. **user_guide.md:32** says coupling is "Cartesian and triangular". r-z is
   supported, which transient_api.md:319 and user_guide.md:938 both state.
3. **Coupling defaults differ.** coupling.md never mentions the model-level
   `configure_thermal`/`coupled_*`. The `CouplingContext` defaults
   (`thermal_mask_bc=1e-3`, 400 K, `tol_k=1e-10`; coupling.py:145-155) differ
   silently from `configure_thermal` (`"adiabatic"`, 300 K, 1e-9;
   model.py:639-673).
4. **model_api.md:305-366** omits `event_times`, `adaptive_ftm` and direct
   `on_step`. It implies `precond_*` and `on_step` live only in
   `solver_kwargs`.
5. **Stale docstrings.** model.py:8, :957-959 and :1586 still say
   "diffusion or SP3" and omit `CylindricalModel`.
6. **"All three model types"** (model_api.md:184 and :228,
   user_guide.md:140) leaves out `CylindricalModel`.
7. **Undocumented features.** No user doc covers `NoiseSolver`,
   `first_order_reactivity`, ADF, hybrid S_N, the S_N/SPN/SDPN transients,
   `HexDiffusionEigenSolver`, Griffin `read_velocity`/`read_kinetics`, or pin
   power outside model_api's drum section. user_guide.md:36 points to
   "advanced solver interfaces" without a link.
8. **README under-reports features.** It describes S_N only as "on
   triangular/prism meshes", but Cartesian, sphere, hybrid and transient S_N
   also exist. Noise, perturbation, pin power and ADF are not listed. "More
   than 1,500 tests" is unverified: there are 1,020 `def test_` functions
   before parametrization.
9. **API listings are incomplete.** `hex_ring`/`hex_disk`,
   `TriReactor.shape/is_3d/raster` and `HexLattice.drum_specs/build_mesh` are
   missing from the API lists (user_guide.md:904-952).
10. **Two features have no example:** `Model.quasistatic_transient` and
    `Model.from_grid`. Wielandt, `build_mesh`, the mesh transient,
    `sample_power_shape`, `ConductionSolver` and the tri S_N transient have
    none either.

## 3. Expansion plan

### Design rules

- **One way to do each thing (maintainer decision, 2026-12-07).** When a
  canonical spelling lands, examples, tests and docs move to it in the same
  change; the old spelling keeps working for now but emits a
  `DeprecationWarning` naming the replacement ("X is deprecated; use Y"), and
  is removed in a later cleanup. The test suite turns these warnings into
  errors (pyproject `filterwarnings`), so no old spelling survives in the repo.
  The raw solver classes are a separate, lower level and stay.
- **New entry points wrap existing, verified solvers.** No new numerics in
  this plan. Each new entry gets an *equivalence test*: the high-level call
  equals the hand-built low-level call to round-off (k and flux).
- **Repo convention: break every new test on purpose.** Record the
  deliberately broken variant and the size of its failure in the test
  docstring before trusting it, as in test_mesh_transient.py.
- **One vocabulary across classes:**
  - `steady(method=…)` and `transient(method=…)` on every model class
    (`run()` was removed on 2026-12-08);
  - `result.model` on every result (`result.reactor` was removed);
  - typed option objects (`SN`, `TimeControl`, ...) only: plain dicts are not
    accepted where an options class exists.

### Target API sketch

```python
# P1: bridges
core = garnet.TriReactor.from_problem(build_hpmr2d(refine=4, drum_angle_deg=30))
cart = garnet.Model.from_grid(p.grid, p.materials, p.material_map,
                              mix_material=p.mix_material, mix_weight=p.mix_weight)
mesh = lattice.build_mesh(levels=1, as_model=True)          # -> MeshModel

# P2: transport methods
r = core.steady(method="sn", transport=garnet.SN(n_polar=3, n_azi=12, scheme="scb",
                                                 acceleration="dsa", outer="cmfd"))
h = core.steady(method="hybrid-sn", transport_region=["drum absorber"])  # names or a mask
a = core.steady(method="sn", adjoint=True)

# P3: analysis on results and reactors
fwd, adj = core.steady(keep_solver=True), core.steady(adjoint=True, keep_solver=True)
drho = core.reactivity_worth(rotated_core, forward=fwd, adjoint=adj)     # first order
ek = fwd.effective_kinetics(adj, core.kinetics)                          # beta_eff, Lambda
pins = fwd.pin_powers(pin_xy=pins_xy, form=form, layer=None)            # uses raster/mix
hom = fwd.homogenize(regions=zones)              # flux_weighted_homogenize -> materials
sph = coarse.sph(reference=fwd, regions=zones)   # SphResult; sph.reactor ready to run
nz = core.noise(omega=2*np.pi, source={"fuel": garnet.NoiseSource(d_sigma_a=…)},
                detectors={"det A": mask_a})
curve = lattice.drum_worth(angles=range(0, 181, 15), method="diffusion")
angle, state = core_builder.critical_angle(bracket=(0, 180))   # wraps criticality_search

# P4: transient breadth
tr = core.transient(t_end, dt, method="sdp3", materials_at=…)
tr = core.transient(t_end, dt, method="sn", transport=garnet.SN(...))
tr = core.transient(t_end, dt, time=garnet.TimeControl(scheme="bdf2", adaptive=dict(rtol=1e-4)))
qs = core.quasistatic_transient(t_end, dt, shape_dt=0.5)        # thermal no longer required
mtr = mesh.set_kinetics(kin).transient(1.0, 0.01, materials_at=…)

# P5: branch alignment
st = core.stepper(t_end, dt, method="sn")          # Checkpointable stepper
ck = st.checkpoint(); st.advance(dt); st.restore(ck)
core.precice_participant("precice-config.xml", mesh_name="neutronics")
r = core.steady(method="2d1d", transport=garnet.SN2D1D(axial="sp3"))
```

### Phases (ordered by value/effort)

| Phase | Scope | Touches | Effort |
|---|---|---|---|
| **P0 Hygiene** | Fix D7 validation and D8 drift; align D5 names; public boundary accessor | model.py docstrings, `set_boundary`, `run`; 5 docs; README | S |
| **P1 Bridges** | `TriReactor.from_problem`, `Model.from_grid(mix_*)`, `MeshModel.from_problem`, `build_mesh(as_model=True)`, optional `keep_solver` | model.py, benchmarks/hpmr.py, c5g7.py, twigl.py | S–M |
| **P2 Steady transport** | `method="sn"`, `"hybrid-sn"`; typed `SN` options; adjoint S_N; `ReactorResult` for `SNResult` | model.py (+ a new `_model_transport.py`), sn.py/tri_sn.py adapters | M |
| **P3 Analysis** | `reactivity_worth`, `effective_kinetics`, `pin_powers`, `homogenize`/`sph`, `noise`, `drum_worth`, `critical_angle` | model.py results; thin wrappers over perturbation, quasistatic, pin_power, sph, noise and coupling | M |
| **P4 Transient breadth** | `transient(method=…)` for SPN/SDPN/S_N; `TimeControl`; neutron-only IQS; MeshModel kinetics, transient and adjoint | `_CoupledModel.transient`, `_initial_steady`, quasistatic.py entry, MeshModel | M–L |
| **P5 Branch alignment** | Steppers and rollback, preCICE/MOOSE adapters, 2D/1D, checkpoint/restart | model.py and the branch modules, after merge | L |
| **PP Performance** (every phase) | Overhead of the model API against the raw solver call: time and memory, CPU and GPU; a budget each phase must meet | `tools/assess_api_overhead.py`, a Slurm job, a V&V study record | S, then per phase |
| **PE Examples** (every phase) | API examples built on benchmarks and V&V cases, each reproducing its record's number, run as tests | `examples/api/`, `tests/benchmarks/test_api_examples.py`, vv/README links | S per example |

#### P0 Hygiene (do first; no new physics)

1. **Validation and clearer errors:**
   - `HexLattice.set_boundary` validates with `normalize_bc`.
   - `HexLattice.set_kinetics` validates the group count.
   - `transient()` rejects unknown keywords before construction: whitelist
     the `TransientSolver.solve` parameters and raise a `TypeError` naming the
     bad key.
   - `steady(method="sn")` gets an error that points to the P2 route.
   - Warn or raise on a user material named `"void"` in `HexLattice`.
2. **MeshModel signature.** Add `method="diffusion"` as the first positional
   argument of `MeshModel.run`. Legacy positional `device` strings (`auto`,
   `cpu`, `gpu`, `cuda`) are still accepted with a `DeprecationWarning`.
3. **Consistent results and accessors:**
   - Every steady result gets both `.model` and `.reactor`.
   - Add a `TriReactor.set_boundary(bc=None, *, mask_bc=None)` that returns
     a copy.
   - Add a public `Model.boundary_conditions` property to replace
     `_full_bc()` in tests.
4. **Docs.** Fix D8 items 1–6 and 9. Document the `CouplingContext` vs
   `configure_thermal` defaults, or pick one canonical set (Q5). Add a
   "low-level solvers" section to user_guide with links to the examples per
   family.
5. **Tests:**
   - extend `test_model_api_audit.py` with the bad-boundary/void/kwarg cases;
   - add a MeshModel positional-device deprecation test.
   - Broken-on-purpose check: remove the validation and confirm that the
     failure surfaces only at solve time.

#### P1 Bridges

1. **`TriReactor.from_problem(problem, *, name=None)`.** Accepts any object
   with `grid`, `materials`, `material_map`, `active`, `mask_bc`, `bc`,
   `kinetics`, `mix_*` and `raster`. Keep the builders' return types
   unchanged (Q3) and add a `.to_reactor()` convenience on `HpmrProblem`.
2. **`Model.from_grid(..., mix_material=None, mix_weight=None)`.** Thread the
   mix arrays through:
   - `_coupling_geometry`
   - `ModelResult`, which already accepts them via `problem`
   - `_initial_steady`
   - `with_materials`
   - `_state_problem`
3. **`MeshModel.from_problem(TriMeshProblem)` and
   `HexLattice.build_mesh(as_model=True)`.** Keep `TriMeshProblem` as the
   default return value.
4. **`steady(..., keep_solver=False)`.** When `True`, the result holds the
   solver as `result.solver`. Default off to avoid holding GPU memory
   (Q2). P3 depends on this.
5. **Migration.** Migrate 3–4 representative examples:
   - hpmr_2d.py
   - hpmr_eigen_scaling.py
   - noise_hpmr_localization.py (after P3)
   - c5g7_meshconv.py

   Keep the raw variant only where the example compares paths deliberately,
   as reflected_slab.py does.
6. **Tests.**
   - New file `test_model_bridges.py`: `from_problem` k and flux equal the
     hand-built `TriDiffusionEigenSolver` to 1e-12 (HP-MR refine=2, 2-D and
     3-D). C5G7 `from_grid(mix)` matches `DiffusionEigenSolver(mix_*)`.
   - Broken on purpose: dropping `mix_weight` in the bridge shifts k by a
     recorded number of pcm, and the test must catch it.

#### P2 Steady transport methods

1. **`steady(method="sn", transport=SN(...))` on `Model` (2-D only) and
   `TriReactor`.** `SN` is a frozen dataclass that also accepts a dict, and it
   maps directly to the engine kwargs.
   - **Boundary mapping:** model `bc`/`mask_bc` → S_N laws. Tri S_N has only
     vacuum and periodic, Cartesian S_N only vacuum and reflective.
     Unsupported combinations raise with a clear message rather than
     silently changing physics (Q1).
   - **Results:** the `SNResult` is wrapped into `ReactorResult`, with the
     flux reshaped to `(G, *grid.shape)`. `inner_iterations` is reported as
     sweeps.
2. **`method="hybrid-sn"`** with `transport_region=` given as material names
   or a boolean mask. This builds `sn_mask` and dispatches to
   `Hybrid(Tri)SNDiffusionSolver`. Also expose `transport_region` for the
   SPN `hybrid_mask`.
3. **`adjoint=True` with `method="sn"`.** Tri S_N passes `adjoint=` to its
   constructor; Cartesian S_N raises `NotImplementedError` if it is
   unsupported.
4. **Telemetry.** Expose sweep counts publicly (`result.sweeps`) so examples
   stop reading `_sweep_count`.
5. **Tests.** New file `test_model_transport_api.py`:
   - The high-level result equals the hand-built call for S_N, hybrid and
     adjoint S_N (k and flux to 1e-10 on a small HP-MR raster).
   - The mapped `bc` produces the same k as the explicit engine `bc`.
   - Broken on purpose: map `mask_bc` "vacuum" to "periodic"; the test must
     fail by more than 100 pcm.
6. **Docs.** Add a "Transport methods" section to model_api.md, and add
   S_N/hybrid rows to the user_guide capability table.

#### P3 Analysis workflows

| New call | Wraps | Required test (equivalence + broken on purpose) |
|---|---|---|
| `reactor.reactivity_worth(perturbed, forward=, adjoint=, exact=False)` | `first_order_reactivity` perturbation.py:38 | Equals the raw call; small perturbation agrees with the k difference to O(δ²). Broken: swap forward/adjoint |
| `result.effective_kinetics(adjoint, kinetics)` | `project_effective_kinetics` / `sn_effective_kinetics` | β_eff and Λ equal the raw values. Broken: unweighted adjoint |
| `result.pin_powers(pin_xy, form, layer=None)` | `reconstruct_pin_powers` / `sample_power_shape` | Equals the raw values for 2-D and 3-D. Broken: drop the mix arrays |
| `result.homogenize(regions)` / `reactor.sph(reference, regions, **opts)` | `flux_weighted_homogenize`, `sph_correct*` | Reproduces hpmr_sph_reference_families numbers. Broken: volume weights off |
| `reactor.noise(omega, source, detectors=None, angular="diffusion")` | `NoiseSolver`, `NoiseSource` | Equals the raw values. Material-name sources are expanded correctly. Broken: source on the wrong material |
| `lattice.drum_worth(angles, method=…)` | `set_drum_angle` + `build` + `steady` loop | Monotone and equals the per-angle raw values. Broken: stale `build` cache |
| `critical_angle(rebuild_lattice, bracket, total_power=…)` | `criticality_search` coupling.py:958 | Equals the raw values within tol |

- **Prerequisite.** P3 needs `keep_solver` (P1.4), or a cheap
  `reactor._solver(method)` rebuild. Decide between them in Q2.
- **Exports.** Export `pin_power` helpers from `__init__` if
  `result.pin_powers` lands.
- **Docs.** Add analysis sections to model_api.md and user_guide.md, and
  rewrite examples: noise_hpmr_localization, hpmr_assembly_reference,
  hpmr_sph_reference_families.

#### P4 Transient breadth

1. **`transient(method=…)`.**
   - **Dispatch:**
     - `"diffusion"` → `TransientSolver` (the default; unchanged);
     - `"sdp1"` → `TransientSDP1Solver` [2026-12-16: removed; `"sdp1"` runs
       `TransientSDPNSolver(order=1)`];
     - `"sp3"`/`"spN"` → `TransientSPNSolver`;
     - `"sdp2"`/`"sdp3"` → `TransientSDPNSolver(order=…)`;
     - `"sn"` → `TransientSNSolver`.
   - **Initial steady.** Extend `_initial_steady` to accept a matching
     method instead of the diffusion-only check at model.py:480.
   - **Kinetics.** Reject per-material kinetics up front, which are
     diffusion-only (transient.py `_require_global_kinetics`).
   - **Tri grids.** Confirm SPN-transient support on `TriGrid`
     (transient.py:2620-2640 builds `SDPNGroupOperator` directly), or raise.
     Raised until 2026-12-14; since then supported (the triangular moment
     stencil; `TransientSP3Solver` for "sp3", tests in
     test_tri_spn_transient.py). [2026-12-16: `TransientSP3Solver` removed;
     "sp3" runs `TransientSPNSolver(order=1)`.]
2. **`time=TimeControl(...)`.** A typed container for `time_scheme`,
   `time_weight`, `adaptive_bdf`, `adaptive_ftm`, `ftm_kwargs`,
   `bdf_startup` and `step_solver`. The old keywords still work; supplying
   both raises.
3. **Neutron-only `quasistatic_transient`.** Build a thermal-free context
   when `configure_thermal` was not called, or add `transient(...,
   quasistatic=QS(shape_dt=…))`. Needs a maintainer decision (Q6).
4. **MeshModel kinetics, transient and adjoint.** Add `set_kinetics`,
   `transient` and `steady(adjoint=True)` through `MeshGrid` +
   `MeshDiffusionEigenSolver` + `TransientSolver(group_operator=
   MeshGroupOperator)`, as test_mesh_transient.py already does. Use GMRES
   automatically on non-orthogonal meshes.
5. **Sequencing.** Land P4 **after** `time-rollback-coupling` merges. The
   branch rewrites transient.py (1,258 lines changed) and adds
   `DiffusionTransientStepper`/`SDPNTransientStepper`, which may be the
   better dispatch target.
6. **Tests:**
   - Extend `test_transient_model_api.py`:
     - unperturbed SPN/SDPN/S_N transients hold P=1 through the model;
     - histories equal the raw solver runs to 1e-10;
     - `TimeControl` is equivalent to the kwargs path;
     - mesh transient equals the levels=0 raster transient (reuse the
       test_mesh_transient fixture).
   - Broken on purpose: pass a diffusion initial steady to an SP3 transient
     and confirm that it is rejected; feed per-material kinetics to S_N.
   - Docs: transient_api.md gets "Transport transients" and "Mesh
     transients" sections.

#### P5 Branch alignment (after merge)

1. **`reactor.stepper(t_end, dt, method=…)`.** Returns the branch's
   `Checkpointable` steppers.
2. **Public restart API.** `stepper.save(path)` / `load` via
   `StateCheckpointMixin` serialization. This closes api_audit item 2. Test
   bit-identity after save, load and advance, matching the branch invariant.
3. **`reactor.precice_participant(...)` / `reactor.moose_app(...)`.** Wrap
   `PreciceAdapter`/`MooseExternalApp` with a `CellFieldMap` built from the
   reactor.
4. **Public warm start.** Replace `ctx._state, ctx._k` in
   examples/precice/neutronics.py with a public `ctx.warm_state()` /
   `ctx.restore_warm_state()`.
5. **2D/1D.** Export `TriSN2D1DSolver`/`CartSN2D1DSolver` and add
   `steady(method="2d1d", transport=SN2D1D(axial="sp3"|"diffusion"|"nodal"))`
   on extruded `TriReactor` and 3-D `Model`. Equivalence test against the
   branch Takeda and C5G7-3D runs.
6. **Docs.** Merge the branch's coupling.md additions with the P0 model-level
   section.

#### PP Performance of the model API (added 2026-12-07; every phase)

**Goal: little to no overhead.** A model call must cost what the raw solver
call it wraps costs, apart from a fixed amount that is small next to any
real solve.

1. **Benchmark** (`tools/assess_api_overhead.py`, run as a Slurm job on x86 CPU
   and GH200, following the benchmark skill: each row pairs accuracy with
   cost). For each bridge and entry point, time the model path against the
   equivalent raw call on the same arrays, with the same tolerances:
   - steady: `Model` (C5G7 pin-resolved), `TriReactor` (HP-MR 2-D and 3-D),
     `MeshModel` (drum-band mesh), `HexLattice.steady`; diffusion and SP3;
   - transient: `TriReactor.transient` against `TransientSolver` (TWIGL or
     HP-MR drum ejection);
   - sizes from a 1 s solve to the largest that fits, so a fixed overhead
     and one that grows with the mesh can be told apart;
   - report wall time split into build, solve and result (report,
     diagnostics, host copies), peak host and device memory, and confirm
     k and flux are identical (the two paths must agree bit for bit).
2. **Budget.** Overhead at most 2 % of the solve or 50 ms, whichever is
   larger, and no extra device memory beyond what `keep_solver=True` asks
   for. A phase that adds an entry point adds its row and must meet the
   budget before it lands.
3. **Known candidates to measure first** (from reading the code):
   - every `ReactorResult` computes its diagnostics eagerly: per material,
     a pass over all cells and groups on the host (cost ~ materials x cells x
     groups; the 11-group HP-MR library with many materials is the worst
     case). Make them lazy if they show.
   - `flux_numpy` copies the whole flux to the host after every GPU solve,
     and the result copies the material map and the volume-mix arrays.
   - `HexLattice.steady` rasterizes the lattice again on every call
     (`build()`); a drum-worth loop pays it per angle. Cache the raster
     when only drum angles or materials change.
   - `ReactorResult` copies every material (`m.replace()`) to freeze the
     solved state.
   - keyword checks (`inspect.signature`) and validation: expected
     microseconds; measure once to confirm.
4. **Record.** A V&V study record (vv/studies/api-overhead/) with the table,
   indexed in vv/README.md, rerun when the model layer changes.
5. **First local measurement (2026-12-07, workstation CPU, small sizes,
   best of 3).** Model path against raw call: C5G7 pin-resolved (10k-42k
   cells) -5.2 % / +1.1 %, HP-MR 2-D (5k-21k) -1.5 % / -0.9 %, HP-MR 3-D
   (26k) -1.3 %, drum-band MeshModel (4k-14k) +1.4 % / 0.0 %: within timing
   noise; building the result 1-9 ms; k and flux bit-identical. The one real
   overhead was geometry: `HexLattice.steady` rebuilds the raster on every
   call (+0.1 s and +0.3 s, 2.5x and 1.4x the solve, at refine 4 and 8), and
   building a problem cost 0.35-1.2x the CPU solve (more on a GPU). The
   rasterizer and the drum-cell search were per-cell Python loops; vectorized
   bit-identically (104 maps and mixes compared;
   `tests/verification/test_raster_vectorized.py` keeps the former loops as
   the reference): HexLattice.build at refine 12 0.69 -> 0.27 s, HP-MR
   raster build 0.27 -> 0.06 s, HP-MR polar build 0.78 -> 0.30 s. What is
   left is the exact clipped area of the drum-band cells. Still open:
   caching the build across `HexLattice.steady` calls (a drum-worth loop
   changes the angle each call, so it gains only from the vectorization),
   the GPU rows, and the large sizes.
6. **Cluster run (2026-12-08, `--size large`, best of 3; jobs 674761 GH200,
   11977133 x86).** k and flux bit-identical in every row. GH200: C5G7
   (166k-666k cells), HP-MR 2-D and drum-band mesh within noise; HP-MR 3-D
   +12 % / +27 % (211k / 845k cells), almost all of it the eager diagnostics
   (0.13 s of a 0.5 s solve); `HexLattice.steady` +81 % / +146 % (rebuild).
   x86 (shared daily node): within +-5 % except C5G7 666k +21 % (742 s raw)
   and HP-MR 3-D 845k +17 %, which the result (0.2 s) cannot explain: drift
   on the shared node, or a layout difference the GPU hides; rerun below.
7. **Fixes (2026-12-08).**
   - Diagnostics are lazy: `ReactorResult` computes the neutron balance,
     peaking and material table on first use, from the copies it already
     keeps (81 report fields of 9 result kinds identical to the eager ones;
     `tests/verification/test_result_report_lazy.py`).
   - `HexLattice` keeps its last raster and drum mix, keyed on their exact
     inputs, and hands each `build()` copies; the drum mix skips cells that
     cannot meet the absorber arc (`_may_meet_arc`) before the exact area.
     Bit-identical over 980 configurations (2946 arrays); broken filters are
     caught (1066 / 294 arrays differ). Refine 32: build 1.66 s -> 0.58 s
     cold, 0.003 s repeated, 0.40 s after a drum-angle change
     (`tests/verification/test_hex_lattice_build_cache.py`).
   - The benchmark alternates raw and model calls (`--interleave`), can
     select rows (`--cases`), and checks that both paths give the solver the
     same inputs (dtype, shape, layout of every array and cross section) and
     take the same iterations; an `int32` material map on the model path
     alone is caught ("DIFF") with identical results. HexLattice rows: cached
     and cold build.
8. **Rerun after the fixes (2026-12-08, e6c47a9, interleaved; jobs 680682
   GH200, 11986987 x86 `--exclusive`).** Same inputs, same iterations, and
   bit-identical k and flux in every row.
   - The time budget is met. On GH200 every row is within +1.3 %
     (HP-MR 3-D 845k: +1.0 %, result 2 ms). On x86 every row is within
     noise: C5G7 666k -0.2 %, HP-MR 3-D 845k -0.1 %. The run 1 outliers were
     node drift.
   - Cold `HexLattice.steady` (after a geometry change) still pays the
     build: +0.12 s / +0.42 s on GH200 and +0.26 s / +0.95 s on x86, at
     refine 16 / 32. The raw row starts from a built reactor and does not
     pay it.
   - Record: `vv/studies/api-overhead/`.
   - Still open: the memory half of the budget. Device memory is not
     measured yet.

#### PE API examples from benchmarks and V&V cases (added 2026-12-07; every phase)

Short scripts that show the model API on cases with a known answer, so a user
can copy a pattern and see that it gives the published or verified number.

1. **One example per case**, in `examples/api/`, each under ~40 lines, using
   only the canonical spellings (`to_model()`, `steady()`, typed options):
   - reflected slab: `to_model().steady()` against the analytic k
     (vv/verification/analytic/reflected-slab);
   - C5G7 pin-resolved: SP3 and SDP3 k against Carreno et al. (2024),
     with the volume mix through `to_model()` (vv/validation/carreno2024-sdpn);
   - HP-MR 2-D: drum worth curve with `TriReactor` and the drum-band
     `MeshModel` (vv/verification/code-to-code/hpmr);
   - TWIGL: steady and ramp transient (the worked example in model_api.md,
     moved here; vv/verification/code-to-code/twigl-langenbuch);
   - SP3 semi-analytic: `Model` SP3 against the Babcsány and Kis solution
     (vv/verification/analytic/sp3-semianalytic);
   - later phases add theirs: S_N and hybrid (P2), perturbation worth and
     noise (P3), LRA or Langenbuch transient and IQS (P4), preCICE window (P5).
2. **They run as tests.** `tests/benchmarks/test_api_examples.py` runs each
   example at a small size and checks its number against the V&V record's
   value within the record's tolerance, so an example cannot drift from the
   API or from the record.
3. **Navigation.** Each example's docstring names its V&V record; the
   record's row in vv/README.md and the model_api.md section link back to
   the example.
4. **Status (2026-12-07).** First three in `examples/api/` (index in its
   README): reflected slab, SP3 semi-analytic (slab), HP-MR drum worth; each
   reproduces its record's number (k to 1e-9, worth curve to 1e-7) and its
   broken variant misses by far more (bare core, isotropic scattering,
   centroid-raster absorber: 825 pcm). TWIGL stays
   `examples/twigl_benchmark.py` (already checked by test_model_twigl.py).
   C5G7 pin-resolved against Carreno et al. needs the Marshak/Robin vacuum
   variants the record uses; it comes with P2's typed options.
5. **Status (2026-12-09).** Four more in `examples/api/`, each against its
   record, with broken variants in test_api_examples.py:
   - `c5g7_sp3_sdp3.py` (carreno2024-sdpn; Marshak through
     `solver_kwargs`, the steady SP3 default): SP3 pin-resolved at 4 cells
     per pin equals the record to 1e-15, -279 pcm from MCNP (slow-marked).
     SP3 and SDP3 homogenized at 1 cell per pin match to 1e-13. Without the
     volume mix it misses by 3,707 pcm.
   - `sn_absorber_block.py` (sn-transport physics.json): S_N, SP3 and
     diffusion on an absorber block; all six k values equal the record bit
     for bit.
   - `twigl_ramp.py` (twigl-langenbuch): within 2.2e-6 of the record.
   - `anl7416_8a1.py` (anl7416-8a1): within 4.3e-5 of the record.
   SDP3 pin-resolved (414 s on one core) runs as a GPU-only test since
   2026-12-14 (67 s on a GH200, skipped without a GPU). Still open: Takeda
   through `sn-2d1d` (`Takeda1Problem` has no `to_model()`).

#### Future: one set of time-integration schemes for every method (added 2026-12-07)

Requested by the maintainer: every time scheme should work with every
neutronics method (diffusion, SP_N/SDP_N, S_N, and later 2D/1D). Today the
schemes depend on the method's transient solver:

| Method | Schemes | Adaptive steps | Events / restarts | Fixed-step arrays |
|---|---|---|---|---|
| diffusion (`TransientSolver`) | BE, BDF1-6 (graded start), theta/CN, FTM family | BDF and FTM controllers | yes | yes |
| SP_N/SDP_N (`TransientSDPNSolver`, `TransientSPNSolver`, `TransientSDP1Solver` [2026-12-16: removed; use `TransientSDPNSolver(order=1)`]) | backward Euler only (T1: BDF1-6, theta/CN, graded start; SDP1 stays BE) | no (T3: adaptive BDF) | no (T2: yes) | no (scalar dt) (T2: yes) |
| S_N (`TransientSNSolver`) | BE and BDF; FTM refused ("diffusion only"); theta/CN refused with delayed neutrons (out of date: ThetaMethod has its own precursor form; T1: verified second order) | no (T3: adaptive BDF) | no (T2: yes) | no (scalar dt) (T2: yes) |

Starting point: the time-rollback refactor already split the marching into
per-method steppers (`diffusion_stepper`, `spn_stepper`, `sn_stepper`) and
holds the schemes in `timescheme.py` (`make_time_scheme`). The work is to
make the scheme, the history, the precursor update, the error estimator and
the step controller method-independent, so that each stepper supplies only
its within-step solve (the operator, the source and the amplitude balance).
Then `transient(method=..., time=TimeControl(...))` accepts any pair, and
the restrictions in the table above disappear. Verification per pair: the
point-kinetics references (test_kinetics_reference.py,
test_transient_point_kinetics.py) and the observed order of each scheme,
with every method; the quasi-static driver should take the same schemes.

**Decisions (maintainer, 2026-12-09).** One method-independent driver on the
stepper protocol (`advance(dt)`, `save_state`/`restore_state`); SP_N/SDP_N
and S_N move onto it. (Superseded 2026-12-09: diffusion moved too, see the
round plan.) Diffusion keeps its own loop for now and serves as the
independent reference the driver must reproduce (SP1 through the moment
machinery is diffusion kinetics, so SP1 on the driver against diffusion on
its loop compares the two drivers on the same physics). Moving diffusion onto
the driver is a later, separate step. In scope: fixed-step schemes, adaptive
BDF and 2D/1D + IQS (the FTM family was dropped the same day).

**Phases.** Each phase lands with its tests; backward Euler stays bit-identical
to today's steppers (snapshot before/after on the same machine).

- **T1. Schemes inside the steppers.**
  - The SDP_N/SP_N stepper takes the shared `TimeScheme`: the collision shift
    `a0/(v dt)`, the carried moment state `Psi` in the time source, and the
    scheme's precursor formulas (today backward Euler is hard-coded).
  - S_N: theta/CN with delayed neutrons (`ThetaMethod` now has its own
    precursor form, so the refusal in sn_stepper.py is out of date).
  - Variable widths for BDF (`prepare_step`) and theta (carry scaled by the
    width ratio) in both steppers.
  - A `restart()` at a discontinuity: BDF back to order one, and theta
    re-seeded with the increment at the post-event state.
- **T2. The driver, fixed schedules** (`garnet/time_march.py`): scalar `dt`,
  width arrays, `event_times` (split and restart), and the graded BDF3/BDF4
  start. `transient(method="sp3"|"sdp3"|"sn", time=TimeControl(...),
  event_times=...)` then lifts the restrictions in the table.
- **T3. Adaptive BDF in the driver.** The cycle is save, advance, compare the
  predictor with the corrector, then accept or restore and retry. Each
  stepper supplies an error state (scalar flux and precursors). It includes
  order selection and the rejection strategies, and the diffusion loop's
  algorithm is ported, not re-invented.
- **T4. The FTM family: skipped (maintainer, 2026-12-09).** FTM, FTM2,
  FTM-BDF2 and AdaptiveFTM stay diffusion only; the transport methods refuse
  them with a clear error.
- **T5. IQS.** `transient(quasistatic=True, time=TimeControl(...))`: the
  corrector march and the shape take the chosen method and scheme.
- **T6. 2D/1D transient.** No 2D/1D transient solver exists yet (docs/coupling.md
  section 8 lists the stepper as open), so this phase writes one on the
  driver rather than porting schemes.

**Status (2026-12-09).** T1, T2 and T3 landed
(tests/verification/test_transport_time_schemes.py; snapshots
results/time-unify/). T4 skipped. T5 and T6 next.

**Decisions (maintainer, 2026-12-09, later).** T5 in full: TimeControl
schemes for the IQS corrector, and IQS with SP_N/SDP_N and S_N shapes (the
corrector on the transport steppers, the reactivity / generation-time
projection with transport adjoints). T6: write the 2D/1D transient stepper
in this round.

- **T5 status and design (2026-12-09).**
  - T5a, schemes: done. `time=TimeControl(BDF)` with `quasistatic=True` sets
    the IQS corrector march and a BDF amplitude march (`_AmplitudeMarch`),
    both restarted at each shape interval; backward Euler unchanged. The
    gain is capped by IQS itself (2.5e-3 -> 1.7e-3 at 4 dt, against 2.0e-3
    -> 2.2e-4 for the full transient; history carried across shape
    corrections: 1.6e-3). Kept with that limit documented (maintainer).
  - T5b, transport shapes, next (maintainer: before T6). Every quasi-static
    helper takes a diffusion solver today (projection, time importance,
    shape normalization, projected residual, the corrector). The plan is a
    per-method "shape" object with the same operations:
    1. **SP_N/SDP_N first.** Forward and adjoint shapes are SDPN eigen
       solves (the adjoint exists); the projection inner products run in
       the moment form with the step operators' `apply` (the loss L U is
       available); the corrector is `SDPNTransientStepper` over the
       interval. Identity test: `shape_dt == dt` reproduces the SP_N full
       transient (as diffusion does to 7e-9); SP1 IQS equals diffusion IQS.
    2. **S_N second.** Angular forward and adjoint shapes (memory: two
       angular fluxes). The loss needs no streaming apply: an anchor
       eigenshape gives <psi*, L psi> = <psi*, F psi>/k; a corrector end
       state satisfies its step equation, L psi = Q + a0 theta (Psi - psi);
       and between shape solves the materials change only local terms.
       Same identity test against the S_N full transient.
    Projections stay exact (no scalar-flux approximation of the angular
    weighting), so the shape_dt == dt identities hold.

- **Round plan (maintainer, 2026-12-09, after ddf4523).** The goal is that
  diffusion, SP_N/SDP_N and S_N share one time-integration driver instead
  of each implementing its own. Before the next commit and push, in order:
  1. GPU verification of T1-T3 (the new scheme paths ran on CPU only).
     DONE: GH200 job 718477, test_transport_time_schemes.py 29/29 with
     GARNET_TEST_DEVICE=gpu; the SDP_N and S_N snapshots of the code before
     T1 (3895202) and after are bit-identical on the device (100/100 and
     77/77 arrays; the tri LU engine is CPU-only);
  2. T5b (IQS with SP_N/SDP_N and S_N shapes). DONE on CPU
     (garnet/_qs_shapes.py, tests/verification/test_qs_shapes.py):
     `transient(method=..., quasistatic=True)` for the SP_N/SDP_N methods
     (sdp1 excepted) and sn. With shape_dt == dt IQS reproduces the method's
     own full transient (SP3 2.7e-9, SDP3 1.2e-8, S_N tri 5.7e-11, Cartesian
     4.7e-10, moving blend 9.5e-11). The S_N weight was the scalar adjoint
     until 2026-12-28, the angular one since
     (exact first order for isotropic perturbations: ratio 3.94/3.97); the
     transport shapes have no thermal feedback yet. GPU: passes in the full
     GH200 regressions (2026-12-11, results/time-unify-gpu23 and -gpu30);
  3. T6 extended: GPU, the nodal axial solvers, Cartesian and triangular
     grids, checked against a proper reference. DONE on CPU
     (garnet/sn2d1d_stepper.py, tests/verification/test_sn2d1d_transient.py,
     `transient(method="sn-2d1d")`): implicit axial coupling by FGMRES with
     3-D DSA on the array backend; FD and nodal closures (nodal drift refit
     per step); tri and Cartesian planes. Reference: the 3-D prism S_N
     transient on the same mesh, max |dP/P| 3.7e-4 (FD, 60 layers). Open: a
     transient 3-D CMFD (the step iteration is slow near criticality),
     anisotropic scattering, a 3-D Cartesian reference. GPU: passes in the
     full GH200 regressions (2026-12-11, results/time-unify-gpu23 and -gpu30);
  4. the smaller per-method differences (sdp1 schemes, the theta restart
     convention, on_step / initial_steady for the transport methods, the
     fixed-march result fields). Decided 2026-12-09: the theta restart is
     unified on diffusion's re-seed for every method (SP_N/SDP_N from the
     operator applied to the moment state, S_N from per-ordinate rates);
     initial_steady added for the transport methods this round. DONE so far:
     sdp1 on the shared SDP_N stepper (every scheme; agrees with its former
     loop to the step tolerance), on_step for every method, time_orders /
     step_widths on fixed marches;
  5. diffusion moved onto the shared driver (decided for this round,
     replacing the earlier "later, separate step").
     FTM requests (the FTM schemes, adaptive FTM) are then routed to the
     frozen loop, unchanged and without a warning (decided 2026-12-09).
     DONE (results/time-unify/STEP5_NOTES.md): fixed steps and adaptive BDF
     of TransientSolver run on garnet.time_march over the loop's step body,
     bit-identical to the frozen loop on 20 fixed and 3 adaptive cases; FTM
     runs the frozen loop; step_alignment_times and adaptive runs with
     per-material kinetics still use the loop's own controller.
     The old loop is kept, frozen, as `garnet/reference/diffusion_loop.py`
     (transient.py at ddf4523; it holds the FTM family, which the shared
     driver does not): the reference the move is checked against.
     tests/verification/test_reference_diffusion_loop.py keeps it runnable.
  6. Self-contained cross-instance checkpoints (added 2026-12-10, from an
     external MOOSE-GARNET coupling testing disk restart of a diffusion
     transient). Found by reading the code, not reproduced yet: a checkpoint
     restores correctly only onto a stepper initialized with the ORIGINAL t = 0
     inputs. `k0` (the t = 0 eigenvalue every step divides the fission
     source by) is computed in `initialize()` and is not in the march state:
     not in the diffusion `capture()` (transient.py), nor in `_MARCH_KEYS`
     of `SNTransientStepper` / `SDPNTransientStepper`, nor `_k0` of the 2D/1D
     stepper. A replacement initialized with other feedback inputs gets k0'
     and continues with a spurious reactivity of about (k0 - k0')/k0^2.
     Other values that come from `initialize()`: the monolithic coarse-correction
     adjoint (convergence only), the adaptive controller's default
     `min_dt` / `max_dt` (from the dt given to `initialize`), and `last_upd`
     (a function object in the checkpoint: it pickles only if module-level).
     Work:
     - put k0 (and the coarse adjoint where used) in the checkpoint of every
       stepper with checkpoints (diffusion, SP_N/SDP_N, S_N, 2D/1D); restore
       sets it; checkpoint the resolved `min_dt` / `max_dt`;
     - a header on `state_to_bytes`: format version plus a fingerprint
       (method, grid shape, groups, precursor families, scheme, the step
       options); `state_from_bytes` refuses a mismatch with a message naming
       the field. Same code version, mesh, materials, kinetics data, options
       and backend stay required. Cross-backend restore (GPU checkpoint on
       CPU or the reverse) is tested or refused;
     - regression for every stepper: checkpoint mid-transient with feedback,
       serialize, build a fresh solver, initialize it with DIFFERENT feedback
       inputs (and a different dt for adaptive), restore and continue; the
       continuation must equal the uninterrupted run (bit-identical on the
       same backend). Broken on purpose first: without k0 in the state the
       test must fail;
     - docs (transient_api.md / coupling.md): what a checkpoint promises.
     Done after the step-5 regression (results/time-unify-reg2) is green, as
     its own commit.
  **Status at the round's commit (2026-12-10).**
  - GPU: T5b and T6 pass on the GH200 (array job 751664: 155 tests); T6
    benchmark done (request 0095, results/time-unify/T6_NOTES.md; the 3-D
    prism reference with rebalance confirmed).
  - Regression 0096 (the tree before the fixes below) found, now fixed:
    on_step was called for rejected trials on the adaptive driver (every
    method; held until acceptance now); adaptive diffusion with the coupled
    hooks (adaptive_error_state, ...) lost them on the driver (routed to
    the loop's controller again); the driver's startup prediction rounded
    differently from the loop's (now the stepper's own: bit for bit);
    adaptive BDF without step_solver="monolithic" was no longer refused.
    Test fixes: test_examples_current (submodule imports),
    test_quickstart (docs/quickstart.md), the SP3 event test's tolerance
    (1e-12 held on one node type only).
  - Reflective Cartesian S_N, steady and transient: the within-group
    solve is GMRES on (scalar flux, incoming boundary fluxes), DSA as its
    preconditioner (garnet/sn.py; T_REFLECTIVE_SOLVE = "nested" keeps the
    former solve as the reference). On thick, strongly scattering cells
    the source iteration's DSA is unstable and switched itself off, and the
    boundary fixed point multiplied the cost: 70,311 -> ~900 sweeps per
    step; test_model_transient_methods 55 min (timed out) -> 3.9 min on
    the GH200. Tests and broken-on-purpose checks in test_transient_sn.py
    and test_sn_dsa.py. Triangular S_N on such cells (measured 2026-12-11,
    results/time-unify/experiment_tri_sn_thick.py, one transient step):
    DSA 69 sweeps per group solve against 125 for plain source iteration
    on ~6 cm triangles (7.6 against 39 on ~0.6 cm ones) -- degraded, likely
    switching itself off in part of the solves, but with no boundary loop
    multiplying it a thick-core step takes 1.4 s; no fix needed. If thick
    triangular cores matter: a Krylov inner solve with DSA as
    preconditioner, as the Cartesian one (low priority).
  - stepper(method="sn-2d1d") built an SP_N stepper; it is now the 2D/1D
    transient's own (SN2D1DTransientStepper), its fields in the grid
    layout the coupling maps index.
  - **Open: the MOOSE / preCICE coupling tests.** Two outliers, both on
    node cn020: test_precice_sn_transient ran out of its 40 min (job
    12041793, no output) and
    test_sn_rollback::test_moose_loop_reaches_the_precice_solution took
    932 s (job 12048106) against 86-101 s elsewhere -- the same work (41,874
    transient sweeps), so not a hang and not the S_N solve (no GMRES call in
    that module; the former solve is as fast). Instrumented reruns, both
    solves, pass the module in 9.6 min (results/time-unify-check19). To
    find: why the coupling tests slow down 11x on that node (contention on
    a shared node, threads, the partner processes or sockets of the
    adapters), and whether test_precice_sn_transient finishes elsewhere.
    Double-check (2026-12-10, jobs 12049515 on cn020 and 12049516 on cn015,
    results/time-unify-coupling21): every MOOSE / preCICE module passes on
    both nodes, test_precice_sn_transient in 4.0 / 5.4 min. Both nodes are
    shared and loaded (load average 170-240 on 128 cores, > 3,400 processes
    of other users), which explains the earlier slowdowns; timings of our
    jobs on the daily partition vary that much. On cn020
    test_transient_coupling_windows[diffusion-adaptive] (a legitimately
    long test, > 10 min on both nodes) ended in a segmentation fault in
    stencil._apply. Closed (2026-12-14): not GARNET's. The fault is
    CPython's faulthandler dumping the running thread's stack from its
    watchdog (pytest's faulthandler_timeout=600 of coupling_check.sh fired
    in the 17 min test; the log stops inside the second frame of the dump).
    Reproduced on Python 3.12 with repeated dumps: a GARNET transient
    crashes 3 of 3 and runs clean without them; without GARNET, a NumPy
    solve loop and a thread start/join loop crash under the dumps too,
    while plain Python recursion survives. check22 passed the
    module 16/16; the test is slow-marked and CPU-only since 2026-12-11 and
    the GPU regression scripts set no faulthandler_timeout.
  - Full GH200 regression of 325b854, pinned with git archive (array
    786995, results/time-unify-gpu23): 149 of 151 modules pass, none fails
    (the first attempt, array 758713, copied the working tree during edits
    and was cancelled).
  T7 (the API reshape) comes after that commit.

  **After the commit (2026-12-10/11), awaiting results/time-unify-check22.**
  - Round item 6 done: every stepper's checkpoint holds k0 and the other
    initialize()-derived state its march uses (diffusion: k0, the coarse
    adjoint, the adaptive width limits; SP_N/SDP_N, S_N, 2D/1D: k0, the
    2D/1D solver's copy following a restore; the adaptive march: min_dt /
    max_dt). state_to_bytes writes a header (garnet.rollback
    CHECKPOINT_FORMAT 1, a fingerprint: stepper, solver and order, grid,
    groups, families, scheme, adaptive, backend); state_from_bytes refuses
    another format or problem, naming the field, and CPU <-> GPU.
    test_model_coupling_api: restore onto a stepper initialized at another
    temperature (and first width) equals the uninterrupted march bit for
    bit (diffusion fixed / adaptive, SP3 fixed / adaptive, tri S_N); broken
    on purpose without k0 it parts. 47 passed on x86 and GH200.
  - stepper() parity (the scope chosen for the T7 work, 2026-12-10): every
    method has a stepper with adaptive BDF windows
    (garnet.time_march.AdaptiveMarch, resumable and checkpointable, and
    AdaptiveWindowStepper: one coupling window per advance, the history
    restarted at window starts; equal to transient() with events at the
    window ends, bit for bit), sdp1 included, and initial_steady (checked
    as for transient()). stepper() also takes transient()'s adaptive
    defaults for diffusion (step_solver="monolithic"): TimeControl(adaptive)
    failed there before.

- **T7. Reshape the API to the unified time integration (requested by the
  maintainer, 2026-12-09; after T1-T6).** Once every method marches on the
  same schemes and driver, the public surface should say so rather than
  carry per-method exceptions. To decide with the maintainer before work
  starts; candidates:
  - `transient(method=..., time=TimeControl(...))` with method and time
    control orthogonal: the per-method refusal tables in `model.py` shrink to
    what a method genuinely lacks (e.g. FTM), and the method table in
    model_api.md loses its time-stepping column;
  - the same result fields for every method (`time_orders`, `step_widths`,
    the adaptive diagnostics), `on_step` and `initial_steady` for the
    transport methods, `stepper()` for every method (2D/1D included) with
    `restart()` documented as the event hook;
  - the low-level `solve()` keywords (`time_scheme`, `time_weight`,
    `bdf_startup`, `bdf_restart_times`, `adaptive_bdf`) of
    `TransientSDPNSolver`/`TransientSNSolver` either typed (`time=`) or
    documented as the internal layer under the model API;
  - quasi-static as a property of the march (`TimeControl` or a sibling
    option) rather than a separate code path in `transient()`;
  - diffusion moved onto `garnet.time_march` (the separate step decided
    above), after which the diffusion loop's own schedule/controller code is
    retired;
  - docs: one time-integration page (schemes, events, adaptive control,
    restarts) for all methods, replacing the diffusion-only sections of
    transient_api.md.
  Deprecate, then remove, as for the earlier API changes.

  **Status 2026-12-11: done** (the four items the maintainer approved; method
  and time control were already orthogonal, and `stepper()` parity was done
  on 2026-12-10).
  - Item 2, diffusion: every adaptive BDF run is on `garnet.time_march`. The
    per-material start-up prediction comes from the step body. The
    coupled-driver hooks are stepper attributes read by `AdaptiveMarch`.
    `align_times` are stops without a restart, also checked on a fixed
    schedule. The diffusion stepper's adaptive BDF windows use
    `AdaptiveWindowStepper`, and its checkpoint fingerprint names
    `controller="time_march"`, so a checkpoint from the retired controller
    is refused by name. The loop's BDF controller, its schedule (graded
    start, alignment) and its full run are deleted; `_loop_solve` now only
    builds the march for a stepper, and keeps the FTM controller.
    The start-up rate cache is captured with the march. Before that, a
    coupling host's retry of a window at the same time with other inputs
    reused the discarded rates (6.5e-4 off a plain march, check 27).
    Bit for bit against the frozen loop: per-material kinetics, the coupled
    hooks (steps, rejections, order callbacks), and fixed and adaptive
    alignment (test_reference_diffusion_loop.py), plus step5_compare 20/20
    and step5_adaptive 3/3.
  - Item 1: one per-step record for every method's result and stepper:
    `time_scheme`, `time_orders`, `step_widths` and `step_iterations`
    (`KineticsStepper._march_record`). `time=TimeControl(...)` is accepted on
    every transient `solve()` (`transient._time_typed`). The transport
    solvers' loose keywords warn; the diffusion `TransientSolver` keeps them
    as its internal layer. `TimeControl.from_solve_options` converts the
    loose keywords.
  - Item 4: `TimeControl(quasistatic=QuasiStatic(shape_dt, method))` on
    `transient()` and `coupled_transient()`; the latter also takes `time=`
    for a full run. The old `quasistatic=True, shape_dt=, shape_method=`
    keywords warn. `stepper()` and `MeshModel` refuse the option.
  - Item 3: docs/time_integration.md, with a method/capability table;
    transient_api.md points to it.
  - Checks: x86 checks 27/28; GH200 CPU array 28; seven broken-on-purpose
    runs, each failing as it should; full GH200 regression of the working
    tree (151 modules, 2285 tests, 0 failures, results/time-unify-gpu30).
  - Found along the way, not T7's: on Grace CPUs
    (`GARNET_TEST_DEVICE=cpu` on GH200) the triangular 2D/1D path is not
    deterministic. Two bit-equality tests in test_model_coupling_api.py
    (`test_tri_2d1d_is_the_hand_built_solver`,
    `test_2d1d_stepper_is_the_transient_in_the_grid_layout[tri]`) differ
    by 8e-16 to 9e-10 from run to run, single-threaded too, on ef4b804 as
    on the T7 tree (check 29). They are bit-equal on x86 and on the GH200
    GPU path. Follow-up: find the order-dependent reduction (a threaded
    library call that ignores the thread settings, or an iteration count
    that varies), or compare with a tolerance on aarch64 only.
    - 2026-12-14 (issue #6, jin-li): also not deterministic on an AMD Zen 5
      x86 (two builds in one process: 4e-12 in power, 1.1e-14 in k). Both
      tests now compare the triangular case to rtol 1e-9 on every platform
      (`_same_tri`). Not reproduced on an Intel i5-1145G7 (NumPy 1.26,
      SciPy 1.13: three builds bit-equal). Excluded there: NumPy's SIMD
      dispatch (bit-equal with NPY_DISABLE_CPU_FEATURES off to the
      baseline), uninitialized buffers (bit-equal with every np.empty
      filled with NaN), process-wide caches (none on the path). The source
      is still open.
  - Removal of the deprecated spellings: a later round.

Verification for every method/scheme pair:
- point kinetics (test_kinetics_reference.py, test_transient_point_kinetics.py);
- the observed order of each scheme;
- SP1 on the driver against diffusion on its loop;
- broken-on-purpose variants (wrong history weight, missing precursor term,
  no restart at an event).

#### Contributor PRs 1-4: integration (added 2026-12-11)

Four GitHub PRs (jin-li), reviewed 2026-12-11, are integrated on the staging
branch `integrate/prs-2026-12`. Each is merged with a merge commit, so GitHub
shows it as merged. The fixes are separate commits, and `main` is
fast-forwarded once the staging branch passes.
- PR 2, `region_side_traces` without masked faces: merged as is.
- PR 1, AMD GPUs via CuPy's ROCm build: merged as is. Not testable on our
  NVIDIA clusters; the contributor validated it on a Radeon 8060S. We check
  that CUDA still works.
- PR 3, Serpent 2 `_res.m` reader. Required fixes:
  - validate a record when it is used, not at read time (one bad universe
    blocked the whole file);
  - accept negative `INF_RABSXS` (`Material` and `net_absorption` allow it;
    Be and HP-MR need it);
  - check the scattering orientation against Serpent's own `INF_SCATT0`
    row sums;
  - add a burnup/step selector for depletion files.
  To do later:
  - transport-corrected moments (`INF_SP1..`) or a diffusion-only flag;
  - kappa units (MeV/cm against FEMFFUSION's J);
  - unknown-field strictness;
  - `estimate()` for kinetics fields;
  - six-face ADF ambiguity;
  - parser speed;
  - exports in `garnet/__init__`.
- PR 4, mesh face DFs and mesh SP_N/SDP_N. Required fixes:
  - a bare `Mesh` keeps main's non-orthogonal correction (the PR's default
    was plain TPFA: -1813 pcm on a skewed mesh);
  - guard the frozen `reference/diffusion_loop.py` `bc` on mesh grids;
  - face DFs in transients: carry them through or refuse them, and fix the
    doc;
  - mesh SP_N/SDP_N default to Marshak vacuum as the Cartesian solvers do;
  - per-face `inf`;
  - `boundary_df` allowed wherever `bcf` is;
  - GMRES for nonsymmetric operators.
  To do later: the docs on flux normalization and the V&V row wording.

**Future: SPH/DF integration of PRs 3 and 4** (maintainer, 2026-12-11:
recorded, not part of the merge). By value:
1. A mesh `region_side_traces` (face traces/currents on `MeshGroupOperator`)
   and a generator of `face_df`/`boundary_df` from a fine or S_N reference.
   Today the factors must be supplied by hand. The review's equivalence check
   is the template: a 2-group, 5-region slab reproduces k to 1.5e-8 pcm with
   DFs, 1544 pcm off without (scratch c4.py, to be turned into a test).
2. Serpent `DF_*` into GARNET's ADF path: map Serpent's native face order to
   x-/x+/y-/y+/z-/z+ for `expand_region_side_factors`/`assembly_face_factors`.
   Fed in natively, asymmetric assemblies would get swapped faces. Verify on
   a two-assembly colorset.
3. Serpent per-universe constants straight into `sph_correct` (already flux
   weighted; `INF_FLX` divided by the volume), and `DF_SURF_OUT_CURR` as the
   reference outgoing current for `sph_bcf_correct` (Serpent's net current
   is inward minus outward).
4. Unify `bcf` and `boundary_df` (`bcf` is the per-owner-cell special case),
   and one side order and array layout for the nodal mesh and `adf.py`.
5. Interior face DFs in the SPH-DF drum workflow: `SphDfNode`, `SphDfTable`
   and `problem_at` carry only `bcf`. Needs face DFs with the non-orthogonal
   correction (gradients from the corrected traces).
6. Serpent kinetics (`INF_INVV`, beta/lambda, `INF_CHID`), `INF_SP1..` into
   `sigma_s_moments`, and pin power form factors.

#### Future: moving precursors for liquid-fuelled reactors (added 2026-12-10)

Requested by the maintainer; outside the time-unification work (start after
T7). Delayed-neutron precursors carried by a fixed velocity field:
dC_i/dt + u . grad C_i = beta_i S - lambda_i C_i, with an external loop.
Design reasoned from the step structure in transient.py, not prototyped.

- **Keep the group operator SPD.** Today the precursors are eliminated per
  cell (C^{n+1} = (C^n + dt beta S^{n+1}) / (1 + lambda dt) for BE) and enter
  through the fission emission (`removed_delayed_fractions`), never the
  diffusion matrix. With advection that elimination becomes
  (I + dt (U + lambda))^-1: non-local and non-symmetric. Plan: solve the
  precursors inside the outer (fission-source) iteration and put
  lambda chi_d C into the right-hand side, keeping the local lambda part
  implicit as now and lagging only the transport along the flow. The group
  solves keep CG, the batched GPU kernels and the preconditioners. The
  monolithic FGMRES step can instead carry flux and precursors in one
  non-symmetric system, with the diffusion blocks as preconditioner.
- **Precursor solve.** Upwind finite volumes on face flows (an M-matrix).
  With a fixed field, a flow-graph ordering computed once makes each family
  one sweep (the structure of a one-direction S_N sweep); recirculation and
  the loop make cycles and need iteration or a block solve. External loop:
  a delay line (outlet decayed by exp(-lambda tau_loop) returned at the inlet),
  with its own checkpointed state. Characteristics along streamlines as the
  low-diffusion alternative. Face flows on the Cartesian, triangular and
  unstructured meshes; a discretely divergence-free field.
- **Steady state.** The local equilibrium C = beta S / lambda at t = 0 is
  wrong with flow: the eigenproblem takes the delayed emission
  chi_d lambda (U + lambda)^-1 beta nuSigma_f phi (reactivity loss from drift,
  about 200 pcm in the MSRE). Power iteration with an SPD left-hand side.
- **Everything that assumes a local precursor ODE:** `precursor_bcoef` and the
  precursor recursions of BDF, theta and FTM (FTM's analytic precursor
  integration does not carry over); `chi_d` kept separate wherever it is
  folded into chi; the SP_N/SDP_N and S_N steppers (coupled only through the
  scalar fission source); the adjoint (precursor flow reversed, -u . grad),
  beta_eff and the IQS projections; per-material kinetics.
- **Verification.** 1-D uniform flow with a delay-line loop: the analytic
  steady drift k-loss and the precursor profile; zero velocity reproduces
  today's results bit for bit; the observed order of each scheme with flow;
  the MSRE pump start / coast-down as a validation case. Broken on purpose:
  the flow direction reversed, the loop decay dropped, the drift left out of
  the initial steady state.

**Status (2026-12-11, branch `feature/precursor-drift`): first increment.**
User page: [precursor_drift.md](precursor_drift.md).
- **Done: the module.** `garnet/precursor_drift.py`:
  - `PrecursorFlow`, upwind finite volumes on face flows (Cartesian and r-z);
  - a cycle-free field solved by one sweep over dependency levels computed
    once; recirculation by sparse LU;
  - `ExternalLoop` (transit time, or loop volume following the flow) and
    `DelayLine`, checkpointed. The loop closes exactly by superposition,
    with no iteration;
  - `coupled_flow` for MOOSE input fields.
- **Done: steady state.** The diffusion eigenproblem carries the drift
  through the power iteration's emission. Its group solves stay symmetric
  positive definite.
- **Done: transient.** Diffusion `TransientSolver`, backward Euler and BDF,
  fixed-point steps:
  - D(S) = lambda C(S) - (beta - bcoef) S is solved at every sweep, with the
    local part implicit as before (the plan's splitting);
  - the rebalance carries the drift's linear part (an adjoint solve) and is on
    by default for steps that move (`rebalance=None`).
- **Done: API.** `TransientSolver(precursor_flow=)`, `Model.stepper(precursor_flow=)`.
- **Done: bit for bit at rest.** Zero velocity takes today's path, so a pump
  start from rest matches the solver without flow until the pump starts.
- **Done: verification.** Every item in the list above except the MSRE case:
  - the analytic profile and k-loss (204.8 pcm, 1e-3);
  - a dense block model (k 1e-12, power 1e-9);
  - BE 0.96 and BDF2 1.97 with flow;
  - the plan's three breaks, each failing.
- **Second increment (2026-12-11, same branch):** items 1-3 of the list
  below are done.
  - Monolithic steps keep the precursors eliminated: the FGMRES operator
    subtracts the drift's emission linear in S, and the diffusion blocks
    precondition. This brings adaptive BDF (windows too) and implicit
    feedback.
  - The theta-method form.
  - The SP_N/SDP_N and Cartesian S_N steppers through `DriftCoupling`. The
    S_N t = 0 eigenproblem runs as power iteration with a moving field, and
    the step CMFD is off on moving steps.
  - The start-up predictors carry the drift (`time_march`'s
    `precursor_transport_rates` hook).
  - **Review fixes (independent review, 2026-12-11):**
    - the theta-method's old field is stored, so a rollback under coupled
      inputs is exact;
    - pump stop and restart in volume loops;
    - the loop return is scaled for unbalanced fields;
    - a theta step on which the flow stops keeps its old transport.
    Each fix has a test, broken on purpose.
- **Next, in order:**
  1. ~~Monolithic steps with drift~~ (done).
  2. ~~The theta-method form~~ (done).
  3. ~~The SP_N/SDP_N and S_N steppers~~ (done; 2D/1D and triangular S_N:
     the third increment below).
  4. Face flows on triangular and hex-lattice grids, and 2D/1D (done, third
     increment); unstructured meshes (`MeshModel`) remain, worth it for
     curved fuel volumes (the MSFR torus) or a CFD field on the same mesh.
  5. The adjoint (flow reversed), beta_eff and IQS with drift; CMFD (S_N
     eigen and step) with the drift in its coarse problem.
  6. A device-resident level sweep (today the solve runs on the host).
  7. The MSRE pump start / coast-down validation; a limited higher-order
     upwind.

  FTM stays refused, since its analytic precursor integration assumes the
  local ODE.
- **Third increment (2026-12-14, branch `feature/drift-tri-2d1d`):**
  triangular lattices and 2D/1D (maintainer, 2026-12-14: item 6 not needed
  for now; item 7's MSRE case parked -- the published comparisons use a
  fixed flow shape scaled by the measured pump flow rate, which
  `PrecursorFlow` supports on r-z, but the MSRE cross sections are a
  modelling project).
  - `TriPrecursorFlow` (`PrecursorFlow(tri_grid, ...)`): the upwind operator
    on the lattice's three in-plane face families and the axial faces, from
    cell or face velocities in the rasterizer's frame. The Cartesian
    assembly now goes through the same face list, bit for bit (15 random
    fields, walls and r-z).
  - Triangular diffusion (the generic transient with `TriGroupOperator`) and
    the triangular S_N engine (2-D and prisms; t = 0 by power iteration, as
    the Cartesian engine).
  - 2D/1D: the t = 0 eigenproblem keeps its CMFD; the drift rides in a
    per-cell fission spectrum chi_eff = chi + D(F)/F refreshed every outer
    (sweeps, CMFD, nodal closure), and the nodal refit takes the t = 0
    chi_eff. `DriftCoupling.set_layout` maps the stacked planes to the grid.
  - `Model.stepper(precursor_flow=)` for `sn-2d1d` and on `TriReactor`.
  - Verification: test_precursor_drift_tri_2d1d.py (docs/precursor_drift.md,
    "Verification"), five breaks each caught.
  - SP_N/SDP_N transients on triangular lattices (maintainer, 2026-12-14),
    drift included: `TransientSPNSolver`/`TransientSDPNSolver`/
    `TransientSDP1Solver` take the triangular moment stencil
    (TriGroupOperator, as the steady TriSP*/TriSDP* solvers), and so does
    the march's t = 0 eigen solver and the quasi-static shapes'. A
    TriReactor's `transient()`/`stepper()` of every SP_N/SDP_N method is
    the hand-built solver bit for bit and starts from `steady(method)`
    exactly. "sp3" on triangles is the new `TransientSP3Solver` (the
    two-moment block of the steady TriSP3EigenSolver): the U-form of order
    1 carries another per-moment vacuum term there (2.1e-5 in k on the
    test core), while where no vacuum term enters, or both carry Marshak
    (Cartesian), block and U-form agree as SDP1's do (4e-11 in k, 1.4e-8
    in power, at any tolerance). IQS on triangles: sdp2/sdp3/sp1/sp5/sp7
    (the shape_dt == dt identity 2.1e-8 and 1.7e-9), not "sp3" (the
    block, as sdp1). Tests: test_tri_spn_transient.py; four breaks each
    caught. [2026-12-16: `TransientSDP1Solver`, `TransientSP3Solver` and the
    `TriSP3EigenSolver`/`TriSDP1EigenSolver` blocks are removed: "sp3" and
    "sdp1" run `TransientSPNSolver(order=1)` / `TransientSDPNSolver(order=1)`
    with the coupled Marshak vacuum on triangles, and their quasi-static
    shapes run there too.]

### Backwards compatibility

- **Deprecate, then remove.** An old spelling (`run()`, `result.reactor`,
  `MeshModel.steady(device)` with the device first, `build(samples=...)`,
  later the plain-dict and loose-keyword forms that typed options replace)
  warns with its replacement and is removed in a later cleanup.
- **Stricter validation (P0) can break scripts that passed invalid input**
  (bad lattice boundaries, misspelled solve keywords, a material named
  "void"). These failed later anyway.
- **Default numerical behaviour is unchanged.** `transient()` defaults to
  `method="diffusion"`, and `steady(method=…)` keeps its existing strings.
- **`keep_solver` defaults to `False`,** so result memory is unchanged.

## 4. Maintainer decisions (2026-12-07)

1. **S_N entry point:** `steady(method="sn")`. Unsupported boundary
   combinations raise; they are never remapped silently.
2. **Solver handle:** results do not keep the solver by default;
   `keep_solver=True` opts in.
3. **Benchmark builders:** keep the dataclasses and add `.to_reactor()`.
4. **MeshModel:** stays neutronics-only.
5. **Coupling defaults:** one canonical set (which of the two is still to be
   chosen with the test impact in view; until then coupling.md lists both).
6. **Neutron-only IQS:** `transient(method=..., quasistatic=True)`; the shape
   uses the chosen method's steady-state solve. No separate entry point.
7. **Transient dispatch target:** skipped.
8. **Option style:** typed option dataclasses only, no dicts.
9. **Out of scope:** per-tag MeshModel boundaries and a `SphericalModel`.
10. **2D/1D:** exposed through the model API as a method string
    (`steady(method="sn-2d1d", transport=SN2D1D(...))`, proposed; no objection).
11. **Old spellings:** deprecated, then removed (see the design rules).
12. **Steady entry name:** `steady()` on every model class.

13. **Problem → model bridge (2026-12-07):** one spelling, `problem.to_model()`
    on the problem dataclasses. This replaces the plan's
    `TriReactor.from_problem`, `MeshModel.from_problem` and
    `build_mesh(as_model=True)` (two spellings each) and generalises item 3's
    `.to_reactor()`.

P0 landed on 2026-12-07 (`tests/verification/test_model_api_consistency.py`).

P1 landed on 2026-12-07 (`tests/verification/test_model_bridges.py`):
- `to_model()` on `HpmrProblem` (2-D and 3-D), `Vver440Problem` (t = 0),
  `C5G7Problem`, `C5G73DProblem`, `ReflectedSlabProblem` and `TriMeshProblem`.
  Each equals the hand-built solver call, k to 1e-12 and flux to 1e-10 of
  its maximum. The broken bridges miss by 2430 pcm (HP-MR mix dropped), 2794 pcm
  (drum-mesh mix dropped), 10.8 pcm (HP-MR 3-D axial law lost), and a
  zero fission source (pin-resolved C5G7 without its mix).
- `Model.from_grid(mix_material=, mix_weight=)` threaded through steady, the
  report, `with_materials`, `state_at` and the transient; `add_box` makes the
  cells it paints pure. A transient that dropped the mix (worth 9801 pcm on
  the test slab) is refused by `initial_steady`.
- `MeshModel` carries a volume mix (blended per cell at solve time; the
  report keeps the base materials).
- `steady(keep_solver=False)` on every model class; `result.solver`.
- Migrated: hpmr_2d.py and c5g7_meshconv.py (identical output).
  hpmr_eigen_scaling.py keeps the raw solver: it times the solver itself,
  warm-up included, on one solver object.
- Not bridged: problems that leave a boundary law to the caller (HP-MR
  assembly, Takeda) and Cartesian problems with inactive cells (Biblis,
  IAEA; `Model` has no `active`). Transient-only problems (TWIGL, LRA,
  Langenbuch, ANL, C5G7-TD) wait for P4's `materials_at`. (Out of date,
  checked 2026-12-10: they need no `materials_at`; see the follow-up below.)

**P1 follow-up (added 2026-12-10, after a check of the bridges).**
State: the transient-only problems carry `problem_at(t)` and no materials
list, and `transient(at=...)` (model.py `_transient_problem`) passes such a
callback through unchanged, so
`Model.from_grid(p.grid, *p.problem_at(0.0), bc=p.bc, kinetics=p.kinetics)`
then `transient(..., at=p.problem_at)` already works: ANL 8-A1
(examples/api/anl7416_8a1.py, test_anl7416_8a1.py) and Langenbuch
(test_twigl_langenbuch.py) run that way. TWIGL's API example rebuilds the
core by hand with `materials_at`; C5G7-TD is not exercised; LRA's Doppler
feedback is a cross-section hook on a temperature state (lra.py
`LRAAdiabaticState.hook`), outside `problem_at`. Work:
1. **`to_model()` on the transient problems** (TWIGL, LRA, Langenbuch, ANL
   8-A1, C5G7-TD): the two lines above in one call, the returned model
   remembering `problem_at` so that `transient()` uses it without `at=`.
   Test per problem: equal to the hand-built `TransientSolver` (power trace
   to 1e-12); broken on purpose: a model that keeps the t = 0 materials
   (no `problem_at`) must miss.
2. **`active` on `Model.from_grid`**, threaded like the mix arrays (steady,
   report, `with_materials`, `state_at`, transient, `initial_steady`
   check). Bridges Biblis and IAEA (`to_model()`) and Langenbuch with
   `excise_corners=True`. Test: k and flux equal to the hand-built solver
   with `active`; broken on purpose: dropping `active` must shift k by a
   recorded margin.
3. **`to_model(bc=...)` with a required boundary law** on Takeda (prism
   and Cartesian) and the HP-MR assembly, the law the caller would
   otherwise pass to the solver; no default, so a study cannot pick one
   silently. Unblocks the Takeda `sn-2d1d` API example (PE). Test: equal to
   the hand-built solver for each law; a wrong law misses by the recorded
   margin.
4. **LRA feedback through the model.** Check whether the model route
   reaches the Doppler hook (`xs_update_at` through `solver_kwargs` or a
   typed option); if not, add it. Then an LRA API example against the
   benchmark record, broken on purpose without feedback.
Independent of the time-integration round (model API only): after T7 or
alongside it.

P2 landed on 2026-12-07 (`tests/verification/test_model_transport_api.py`):
- `steady(method="sn" | "hybrid-sn", transport=SN(...), transport_region=...)`
  on `TriReactor` (2-D and prismatic S_N, forward and adjoint; 2-D hybrid)
  and `Model` (2-D S_N and hybrid). `SN` is a frozen dataclass in
  `garnet/options.py`; a dict raises (decision 8 overrides this plan's "also
  accepts a dict").
- Laws the engine cannot represent raise: a non-vacuum triangular core edge
  or axial face, a zero-flux/albedo Cartesian face, a mix, adjoint, scheme or
  scattering order on the Cartesian engine, a 3-D `Model`.
- Bit-identical to the hand-built engines. Broken: tri S_N without the mix
  3096 pcm; hybrid region moved to the reflector 374 pcm; Cartesian symmetry
  faces to vacuum 33567 pcm. A drum absorber that exists only in the volume
  mix can no longer name a (silently empty) transport region.
- `result.sweeps` (pure S_N only; the hybrid engines do not count per solve).
- `transport_region` for the SPN `hybrid_mask`: landed 2026-12-08 (below).

P3 landed on 2026-12-07 (`tests/verification/test_model_analysis_api.py`):
- `reactivity_worth`, `effective_kinetics` (diffusion; triangular S_N with
  `keep_solver=True`), `pin_powers`/`power_at`, `homogenize`/`region_flux`,
  `sph` (flux-volume), `noise` (sources by material name), `drum_worth`,
  `critical_angle` (neutronics-only Brent search; the coupled search stays
  `criticality_search`). Solvers are rebuilt from the model, not kept, except
  for S_N effective kinetics (decision 2 kept).
- Equal to the raw calls. Margins: first-order worth error falls 91x per
  decade of the perturbation; forward flux as importance -104 vs -622 pcm;
  generation time 33.5 us weighted vs 8.5 us unweighted; r-z unit volumes
  2.7x off; SPH coarse k +756 -> -35 pcm.
- Noise detectors, `sph_bcf_correct` and the coupled `critical_angle`: landed
  2026-12-08 (below).

P4, first part, landed on 2026-12-07 (`test_model_transient_methods.py`,
`test_model_mesh_kinetics.py`):
- `transient(method=...)`: SP_N/SDP_N on Cartesian and r-z models (backward
  Euler, fixed dt; the SDPN transient has no triangular operator -- added
  2026-12-14, below) and S_N on
  TriReactor and 2-D Model (`transport=SN(...)`, BE or BDF). Bit-identical
  to the hand-built solvers; k0 equals `steady(method)`; settings a solver
  lacks raise.
- `MeshModel.set_kinetics`, `MeshModel.transient`, `MeshModel.steady(adjoint=
  True)` on the mesh transient framework (adjoint k = forward k to 1.2e-10;
  broken transpose 397 pcm).
- `transient(time=TimeControl(scheme, weight, startup, adaptive=AdaptiveBDF |
  AdaptiveFTM, ftm=FTM))` (approved 2026-12-08): the loose keywords
  (`time_scheme=`, `time_weight=`, `bdf_startup=`, `adaptive_bdf=`,
  `adaptive_ftm=`, `ftm_kwargs=`) are deprecated; 45 calls in 10 test modules
  and the user guide migrated; bit-identical to the loose keywords.
- `coupled_transient(..., quasistatic=True, shape_dt, shape_method)`;
  `quasistatic_transient()` deprecated (maintainer, 2026-12-08). Neutron-only
  `transient(quasistatic=True)` defaults to `shape_dt = 4 * dt`.
- `set_kinetics(Kinetics(...))` is the one spelling on Model, TriReactor,
  HexLattice and MeshModel; the component keywords are deprecated.
- Neutron-only quasi-static (maintainer, 2026-12-07: it "has to change"):
  the existing driver runs without thermal physics when its context has none
  (one IQS/adiabatic implementation; the coupled path is bit-identical, 48
  arrays compared). `transient(quasistatic=True, shape_dt=..., shape_method=)`.
  IQS at shape_dt = dt equals the full transient to 7e-9; second-order ladder
  (ratio 4.06 per halving; broken corrector 2.44). Diffusion shapes only.

Removal of the deprecated spellings (2026-12-08, "deprecate, then remove"):
`run()` on every model class, `result.reactor`, `MeshModel.steady(device)`
with the device first, `HexLattice.build(samples=...)` / `run(samples=...)`,
the `set_kinetics` component keywords, `quasistatic_transient()` and the
loose time keywords of `transient()` are gone. Where a spelling could still
be typed it raises and names the replacement (the time keywords:
`time=TimeControl(...)`; `steady("cpu")` on a MeshModel: the method first);
`build()` takes its `name` by keyword only. The TimeControl test now records
the keywords that reach `TransientSolver.solve` (a dropped `bdf_startup`
fails it).

The P2/P3 leftovers landed on 2026-12-08
(`tests/verification/test_model_analysis_extras.py`):
- `transport_region` on the SP_N/SDP_N methods (`hybrid_mask`), Cartesian
  and triangular; bit-identical to the raw solver.
- Noise detectors: `noise(..., detectors={name: Detector(where, response)})`
  -> `result.detectors[name]` (value, static, relative). Against an adjoint
  importance solve (reciprocity) to 1e-6; a detector on the wrong material
  misses by 38 %.
- SPH-DF: `coarse.sph(reference, regions, boundary_regions=[...])` wraps
  `sph_bcf_correct` (2-D TriReactor; diffusion or kept-solver S_N
  reference). Reproduces the reference k to 3e-6 pcm on HP-MR refine 4;
  plain SPH 228 pcm, the SPH-DF materials without their boundary factors
  4.8 pcm; equal to the raw call to 1e-9.
- Coupled critical angle: `HexLattice.configure_thermal(...)` (applied by
  every `build()`) and `critical_angle(coupled=True)`; agrees with
  `criticality_search` to 2e-3 deg (75.29 deg; neutronics-only 26.76 deg).

P5 landed on 2026-12-08 (`tests/verification/test_model_coupling_api.py`):
1. `stepper(t_end, dt, ...)` on Model/TriReactor: the
   Diffusion/SDPN/SN transient steppers, initialized at t = 0; stepping
   equals `transient()` bit for bit (diffusion BE and BDF2, SP3, SDP3, tri
   S_N; a stepper that drops `time=` misses by 2e-2). `with_inputs=True`
   gives `materials_at(t, inputs)` the coupled fields.
2. Restart: `save_state`/`restore_state` and `state_to_bytes` into a fresh
   stepper reproduce the discarded step bit for bit (diffusion BDF2, SDP3,
   S_N). No new code: the branch's `StateCheckpointMixin` serialization.
3. `precice_participant(participant, stepper, mesh=, reads=, writes=)` and
   `moose_app(stepper, fields_in=, fields_out=)` on `field_map()`. An
   implicit coupling that repeats every window ends on the plain march;
   an adapter that ignores the read-checkpoint marches to 2x the time.
4. `CouplingContext.warm_state()` / `restore_warm_state()`;
   examples/precice/neutronics.py no longer touches `ctx._state`.
5. `steady(method="sn-2d1d", transport=SN2D1D(...))` on extruded
   TriReactors and 3-D Models; `TriSN2D1DSolver`, `CartSN2D1DSolver` and
   `TriSN2D1DResult` exported. Equal to the hand-built solvers; reflective
   axial faces move k by > 1000 pcm; unsupported laws raise.
6. coupling.md: the model-level entry points list the stepper, adapters,
   warm state and the coupled critical angle; its "not done" list updated.
The S_N model tests (P2 transport, P4 S_N transients, P3 S_N kinetics, the
P5 S_N and 2D/1D cases) run on GARNET_TEST_DEVICE, so a GH200 job checks
them on the GPU: to 1e-9 for S_N (atomic-add round-off between two GPU runs),
to the source tolerance for the 2D/1D flux (the outer iteration carries the
round-off up to it: 4.4e-9 measured, job 688058).

## Original open questions (answered above)

1. **S_N entry point.** Should S_N be a `steady(method="sn")` string, or a
   separate `transport()` call? Its boundary laws differ: tri S_N has no
   reflective law, and Cartesian S_N is 2-D only. Should unsupported `bc`
   combinations raise, or be mapped (e.g. a reflective outer rectangle under
   an active mask)?
2. **Solver handle on results.** Should results keep the solver
   (`keep_solver`, which holds GPU memory), or should P3 helpers rebuild
   solvers on demand from the result's frozen materials and maps?
3. **Benchmark builders.** Should they keep returning dataclasses plus
   `.to_reactor()`, or return a `TriReactor` subclass directly? The
   attribute names already match except `drum_angle_deg`.
4. **MeshModel thermal.** Extending `ConductionSolver` to `MeshGrid` is new
   numerics. Should `MeshModel` stay neutronics-only?
5. **Canonical coupling defaults.** Which defaults are canonical, the
   `CouplingContext` ones (1e-3 mask sink, 400 K, `tol_k=1e-10`) or the
   `configure_thermal` ones ("adiabatic", 300 K, `tol_k=1e-9`)?
6. **Neutron-only IQS.** Should it be a `quasistatic_transient` without
   thermal, or a `transient(..., quasistatic=…)` option?
7. **Merge timing.** When will `time-rollback-coupling` merge? P4 and P5
   should follow it. Should the transient dispatch target the new steppers
   rather than the legacy solvers?
8. **Option style.** Typed option dataclasses (`SN`, `TimeControl`) or plain
   dicts, which the codebase uses today?
9. **Out of scope?** Are per-tag boundary conditions for `MeshModel` and a
   `SphericalModel` for `SphereSNSolver` (Godiva) wanted, or out of scope?
10. **2D/1D export.** Should 2D/1D be exported from `garnet` on merge? It is
    not exported even on the branch.
