# Changelog

User-visible changes: what a script or a coupling host may need to change.
The work plan and its rationale are in
[docs/model_api_expansion_plan.md](docs/model_api_expansion_plan.md).

## Unreleased

### Added

- **Moving precursors (liquid fuel):** `PrecursorFlow` and `ExternalLoop`
  carry delayed-neutron precursors with a velocity field and return them
  through a delay-line loop, in the diffusion steady state and transient
  (`TransientSolver(precursor_flow=)`, `Model.stepper(precursor_flow=)`).
  `coupled_flow` builds the field from MOOSE input fields.
  - Methods: diffusion, SP_N/SDP_N, S_N (2-D Cartesian, triangular 2-D and
    prisms) and 2D/1D (FD, SP3 and nodal axial closures) transients and their
    steppers; `Model.stepper(precursor_flow=)` on `TriReactor` and for
    `method="sn-2d1d"`.
  - Time schemes: backward Euler, BDF and the theta-method; fixed-point and
    monolithic steps, adaptive BDF, implicit feedback.
  - Grids: Cartesian, r-z and triangular lattices (`PrecursorFlow(tri_grid,
    ...)` builds a `TriPrecursorFlow` on the lattice's faces).
  - Needs `kinetics.chi_delayed`. Zero velocity is today's solver bit for bit
    ([docs/precursor_drift.md](docs/precursor_drift.md)).
- **SP_N/SDP_N transients on triangular lattices:** `TransientSPNSolver`,
  `TransientSDPNSolver` and `TransientSDP1Solver` take a `TriGrid` (2-D,
  prisms, periodic lattices) with the triangular moment stencil of the steady
  `TriSP*`/`TriSDP*` solvers; `TriReactor.transient(method="sp3", ...)` /
  `stepper(...)` for every SP_N/SDP_N method, moving precursors and
  quasi-static shapes included. `TransientSP3Solver`: SP3 on the
  two-moment block of `SP3EigenSolver`.
- `SP3UEigenSolver` / `TriSP3UEigenSolver` and `SDP1UEigenSolver` /
  `TriSDP1UEigenSolver`: SP3 and SDP1 in the U-form of the SP_N/SDP_N
  families (order 1), now a model's `"sp3"` and `"sdp1"`;
  `TransientSDP1Solver` and `TransientSP3Solver` take `marshak_vacuum`.
- `garnet.time_march`'s start-up predictor subtracts a stepper's
  `precursor_transport_rates()` when it has one (moving fuel); the base
  `KineticsStepper` returns None without a moving field.
- Transient results carry `precursor_inlet` and `precursor_outlet` (empty
  without flow).
- `garnet.benchmarks.msfr_cavity`: the CNRS MSFR cavity benchmark (Tiberga et al.
  2020), steady static and circulating fuel, with a calibrated stream-function copy
  of the lid-driven flow and the benchmark's raw centerlines
  ([report](vv/verification/code-to-code/msfr-cavity-drift/msfr-cavity-drift.pdf)).
- **Periodic triangular lattices for diffusion, SP_N and SDP_N:**
  `TriReactor(bc="periodic")` (and the low-level `TriDiffusionEigenSolver`,
  `TriSP*`/`TriSDP*` solvers) wrap the lattice into a torus, rows, columns and
  prism layers each on its own; diffusion transients too. A homogeneous torus
  gives k_inf exactly. Hybrid, 2D/1D, quasi-static and the SPH-DF
  partial-current helpers refuse it ([docs/model_api.md](docs/model_api.md)).

### Changed

- **The coupled Marshak vacuum on triangular lattices, and `"sp3"` is the
  U-form SP3:** every triangular SP_N/SDP_N eigen, transient and noise solve
  applies the moment-coupled Marshak condition on its vacuum faces by default
  (`garnet.tri.tri_marshak_faces`), as Cartesian grids do since 2026-10-30.
  Triangular SP3/SP5/SP7/SDP2/SDP3 eigenvalues move (+173 to +176 pcm on a
  small leaky hex core), and SDP2/SDP3 there lose the symmetrized CG path
  (GMRES). `marshak_vacuum=False` restores the per-moment Robin term. A
  Cartesian or triangular model's `steady("sp3")`, `transient(method="sp3")`
  and quasi-static `"sp3"` shapes run `SP3UEigenSolver`/`TriSP3UEigenSolver`
  and `TransientSPNSolver(order=1)`, which equal the dedicated two-moment block
  with the same boundary to the solver tolerance, on r-z models too.
- **r-z SP_N/SDP_N take the coupled Marshak vacuum by default** (outer radius
  and z ends; a vacuum active mask keeps the per-moment term): r-z SP3 moves
  +163 pcm on a small test cylinder. `marshak_vacuum=False` restores the
  per-moment term.
- **A model's `"sdp1"` is the U-form SDP1** (`SDP1UEigenSolver` /
  `TriSDP1UEigenSolver`, `TransientSDPNSolver(order=1)`), steady, transient
  and quasi-static shapes (now available for `"sdp1"`). It carries the
  coupled Marshak vacuum, which the dedicated block cannot (+270 pcm on a
  small leaky hex core); that block is non-symmetric, so the solve runs GMRES
  (about 4x the CG time of the per-moment block there; `spn_precondition=1`
  halves it). With reflective, zero-flux or periodic boundaries the two agree
  to the solver tolerance.
- **Quasi-static adjoint shapes take a Wielandt shift by default** (0.05,
  adaptive) wherever the shape solver accepts one: the adjoint power
  iteration runs without Anderson and converged at the dominance ratio
  (about 1700 outers on the VVER-440 at t = 0; past `max_outer` at the
  Ramp_hex shape updates, so SP3/SDP3 quasi-static runs failed). Now 45-51
  outers there and 22 on the 11-group HP-MR, the same eigenpair, 2-6x faster.
  `adjoint_kwargs={"wielandt_shift": None}` keeps the plain iteration.
  On the VVER-440 Ramp_hex (r2) the SP3 and SDP3 quasi-static runs now
  finish; with 0.1 s between shapes their power peak is 7% above the full
  transient's, as diffusion's is 9%, and 0.6% (0.25% diffusion) with a shape
  every 0.02 s step: the shape interval, not the method.

- `TransientSolver.solve(rebalance=)` defaults to `None`: off as before,
  except for the steps of a moving precursor field.
- **The SP_N/SDP_N transient step takes the diffusion step's settings for
  upscattering libraries:** `scatter_subsweeps` (Gauss-Seidel passes over
  the groups per sweep; default 6 with upscatter, else 1, as diffusion) and
  `rebalance` (whole-core rebalance; default with moving precursors only),
  on `TransientSPNSolver`/`TransientSDPNSolver`/`TransientSDP1Solver.solve`,
  their steppers and `transient(method=...)`. With one pass per sweep an
  11-group HP-MR SP1 step did not converge in 4000 sweeps; with the HP-MR
  settings of the diffusion step (`rebalance=True, anderson_depth=1`) SP1
  takes the diffusion step's sweeps. Results with upscatter change within
  the step tolerance. The quasi-static SP_N/SDP_N corrector takes the
  diffusion corrector's settings beyond two groups, and `iqs_kwargs` passes
  `scatter_subsweeps` and `rebalance` to it.

### Deprecated

- The dedicated two-moment blocks `SP3EigenSolver`, `TriSP3EigenSolver`,
  `TransientSP3Solver`, `SDP1EigenSolver`, `TriSDP1EigenSolver` and
  `TransientSDP1Solver`: use `SP3UEigenSolver`, `TriSP3UEigenSolver`,
  `TransientSPNSolver(order=1)`, `SDP1UEigenSolver`, `TriSDP1UEigenSolver` and
  `TransientSDPNSolver(order=1)` (equivalence:
  `tests/verification/test_sp3_u_form.py`).

### Fixed

- The coupled Marshak vacuum no longer slows the GPU SP_N/SDP_N solves: the
  term is folded into the block's fused coupling stack instead of a gather,
  batched M x M product and scatter per apply (HP-MR r2 z30, GH200, 8 BDF2
  steps: SP3 57.7 -> 19.6 s, SDP3 132 -> 45 s; Marshak off: 20.1 s).
- `transient(method="sp3", at=...)` (every SP_N/SDP_N method) takes an
  `at(t)` returning two arrays, as diffusion does; it required four.
- **Periodic triangular S_N through the Model API:** `TriReactor(bc="periodic")`
  wraps the lattice to a torus for `method="sn"` (steady and transient, CPU LU
  engine), as `TriSNTransportSolver(bc="periodic")` does. On prisms the two
  directions are independent: `bc=("periodic", "periodic", "vacuum")` wraps
  in-plane only, `set_boundary(z="periodic")` axially only. It was refused
  ("vacuum core edge only"). Diffusion, SP_N, hybrid and 2D/1D refuse a
  periodic lattice with a message naming `method="sn"`.
- `TriReactor.set_boundary(z=(bottom, top))` takes the pair its docstring
  promises; it raised.
- Inputs a transient cannot honour are refused where they are given:
  - the 2D/1D transient refuses per-material kinetics and a per-family
    `chi_delayed`, as `TransientSNSolver` does (it failed with a NumPy
    conversion error);
  - `transient(on_step=...)` given both directly and in `solver_kwargs` raises
    on every path (the transport and mesh paths dropped the second one), and
    a non-callable `on_step` raises before anything is solved;
  - quasi-static SP_N/SDP_N/S_N shapes refuse `TimeControl(startup="graded")`
    (it ran with the uniform start-up) and an unknown start-up name.
- A per-face mesh boundary entry that is not a boundary law is named in a
  `ValueError` again (`None` raised a NumPy `TypeError`), and a
  `fractions.Fraction` coefficient is accepted again.
- A 2D/1D stepper with a nodal axial closure continues the saved march
  after a restore: its checkpoint now holds the closure's drift, source
  moments and flux copy. A rollback over discarded steps, or a restore onto
  a fresh stepper, used to refit the drift from the other march's closure
  (power off by up to 9e-3 on the following steps).
- An adaptive-BDF diffusion stepper no longer restarts its history on the
  wrong step after a rollback: the steps marked for a restart (window
  starts, events) are part of the checkpoint. A mark left by a discarded
  iteration made BDF2 and higher raise "insufficient accepted step-width
  history" when a host sub-cycled an iterated coupling window.
- Both change the checkpoint content: the format is 2; regenerate stored
  checkpoints.
- An adaptive-BDF diffusion result reports the feedback iterations of
  rejected steps again (`rejected_feedback_iterations` had stayed empty
  since the adaptive march moved to `garnet.time_march`).
- A quasi-static S_N transient with time-dependent materials no longer keeps
  an engine for every fine step until it returns: the shape family holds the
  four most recently used forward and adjoint engines.

## 2026-12-11

### Added

- **AMD GPUs** through CuPy's ROCm build: `device="rocm"` (or `"hip"`), and the
  `rocm` install extra. `"gpu"` accepts either family; an explicitly requested
  GPU never falls back to the CPU ([docs/amd_rocm.md](docs/amd_rocm.md); PR #1).
- **Serpent 2 reader:** `garnet.read_serpent_xs` and `read_serpent_results`
  read fixed-state `_res.m` group constants without executing the file.
  `burn_step=` selects a depletion step, `to_diffusion_material(energy_unit=)`
  gives `kappa_fission` in MeV/cm or J/cm, and the ADF tallies are returned
  in Serpent's face order ([docs/serpent_xs.md](docs/serpent_xs.md); PR #3).
- **Mesh discontinuity factors and mesh SP_N/SDP_N:** `face_df` and
  `boundary_df` on mesh diffusion; `MeshSP1/SP3/SDP1/SPN/SDPNEigenSolver`; and
  `garnet.nodal_mesh.build_rectilinear_mesh_3d` for masked rectilinear meshes
  ([docs/mesh_solvers.md](docs/mesh_solvers.md); PR #4).
- **Time integration:**
  - one page for every method,
    [docs/time_integration.md](docs/time_integration.md);
  - `time=TimeControl(...)` on every transient `solve()`;
  - quasi-static marching as `TimeControl(quasistatic=QuasiStatic(shape_dt=,
    method=))` on `transient()` and `coupled_transient()`;
  - `stepper()` for every transient method, with adaptive BDF coupling
    windows.
- **Self-contained checkpoints:** `state_to_bytes()` writes a format number
  and a problem fingerprint, and carries `k0` and the rest of the t = 0
  state, so a checkpoint restores onto a fresh stepper of the same problem.

### Changed

- **Mesh flux normalization:** `MeshDiffusionEigenSolver` now normalizes the
  flux to a **volume-mean** fission source of 1, where it used a cell mean;
  structured grids keep the cell mean. `k` is unchanged, but scripts that
  compare raw mesh flux magnitudes see a different scale; normalize before
  comparing.
- **Mesh solver defaults:**
  - A bare `Mesh` given to `MeshDiffusionEigenSolver` gets the non-orthogonal
    correction, as `UnstructuredDiffusionSolver` does.
  - The default linear solver is GMRES for any nonsymmetric mesh operator: a
    non-orthogonal mesh now builds without `linear_solver="gmres"`.
  - The mesh SP_N/SDP_N solvers default to the coupled Marshak vacuum, as the
    Cartesian ones do.
- **Nodal mesh convention:** `build_rectilinear_mesh_3d` takes `(nx, ny, nz)`
  masks and tags, and numbers sides x−, x+, y−, y+, z−, z+, as `garnet.adf`
  and `Grid` do. PR #4's version used `(nz, ny, nx)` and x−, y−, x+, y+.
- **`region_side_traces`** no longer counts faces next to inactive cells as
  region interfaces (PR #2).
- **One result record for every method:** every transient result, and every
  stepper's `result()`, carries `time_scheme`, `time_orders`, `step_widths`
  and `step_iterations`. Transport results used to report `"backward-euler"`
  for any scheme.
- **Checkpoints:** bytes written before 2026-12-10 are refused, as are
  adaptive diffusion checkpoints written before the time-integration rework,
  with the field named. Regenerate stored checkpoints.

### Deprecated (warn now, removed in a later release)

- The transport solvers' loose time keywords: `TransientSNSolver.solve(time_scheme=...,
  adaptive_bdf=...)` and the same on the SP_N, SDP_N, SDP1 and 2D/1D solvers.
  Use `time=TimeControl(...)`.
- `transient(quasistatic=True, shape_dt=, shape_method=)` and the same on
  `coupled_transient`. Use `time=TimeControl(quasistatic=QuasiStatic(...))`.

### Fixed

- The Serpent reader:
  - checks a record's values when the record is used, so one bad universe no
    longer makes the whole file unreadable;
  - converts negative reduced absorption (Be, D2O);
  - refuses a transposed scattering layout, checked against Serpent's
    out-scatter sums.
- A transient refuses a mesh eigen solver with discontinuity factors, which
  the time steps would not carry.
