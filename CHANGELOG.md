# Changelog

User-visible changes: what a script or a coupling host may need to change.
The work plan and its rationale are in
[docs/model_api_expansion_plan.md](docs/model_api_expansion_plan.md).

## Unreleased

### Added

- **Unstructured meshes run what the other models run:** `MeshModel` (a core meshed along its drums, a refined drum band,
  a Gmsh mesh) now has quasi-static marching with diffusion, SP_N and SDP_N shapes, `coupled_steady` and
  `coupled_transient` with conduction on the same mesh, `stepper()` for every transient method, `effective_kinetics` and
  `reactivity_worth` (diffusion). `build_hpmr_coupling` takes the HP-MR meshes, with drums that turn. Still refused:
  S_N quasi-static runs and noise.
- **SPH on unstructured meshes:** `MeshModel.sph()`, plain in 2-D and 3-D, and SPH-DF; the factors go into steady,
  transient, quasi-static and coupled runs. `MeshModel.with_zones(regions, reference)` makes the coarse model and
  `garnet.arc_drum_zones` the zones of a core meshed along its drums. `sph_bcf_correct` has `follow=` and `streaming=`
  for air gaps.
- **Layers of different heights:** `hpmr_problem(layers=heights)` and `hpmr_core(layers=heights)` on a mesh, and the
  streaming channel (`set_cavity`) on any extruded mesh. Thin layers at the fuel's ends are what 3-D diffusion needs.
- **SPH factors against the drum angle on the arc mesh:** `garnet.ArcSphTable` (add fits, save, load, `model(angle, ...)`,
  `at(angle, ...)` for the frames of a drum transient) and `garnet.arc_layer_zones`, the 3-D zones of SPH-DF.
  `SphResult.diffusion_factors` holds the factors of D, which differ in a streaming gap.
- **Plain SPH at a fixed k settles:** the response of k to the factors is measured once instead of at every iteration,
  where it was noise; `depth` is 12 by default for `normalization="none"`, and `fallback=False` returns the best factors
  instead of going on with Newton-Krylov. Factors agree with the former ones within the tolerance.
- **`garnet.EigenControl`,** the eigenvalue iteration's settings as `steady(eigen=EigenControl(shift=,
  shift_mode=, anderson_depth=, cmfd=, dtype=))` on every model class.
- **Every steady result has the same attributes,** whatever the method and geometry: `active`, `materials`,
  `material_map`, `mix_material`, `mix_weight`, `geometry`, `precision`, `k_history`, `source_error_history`,
  `timings`, `wielandt_shift` (the one that ran), `absorber_fraction()`, `moments()` and `angular_moments()`; before,
  most were in `garnet.steady_view` only. S_N, 2D/1D and mesh results keep the error of the fission source, and
  `device` names the device that ran, no longer "auto". `boundary_conditions` is there on meshes too.
- **The model classes share more members:** `n_groups`, `mix_material`, `mix_weight` and `boundary_conditions` on
  `MeshModel`, `boundary_conditions` on `TriReactor`; the coupling members a mesh lacks raise `garnet.Unsupported`;
  `HexLattice.transient` and the like name `lattice.build()`.
- **`SN` and `SN2D1D` have `scb_form`, `sweep` and `cmfd_coarsening`,** `SN2D1D` also `inner`; before, they
  went through `solver_kwargs`, which still takes them.
- **An empty channel without a mesh, in 3-D diffusion, SP_N and SDP_N:** `TriReactor.set_cavity(...)`,
  `HexLattice.set_cavity(site)`, `MeshModel.set_cavity(...)` and `hpmr_core(central="streaming")` leave the
  channel's cells out and let its walls exchange neutrons by free flight (view factors; `garnet.cavity`).
  Steady, adjoint, transient, stepper, quasi-static and (diffusion) coupled runs, on prisms and extruded
  meshes. Diffusion on the HP-MR: as close to S_N as the meshed air, a quarter of the inner iterations, 1.8 to
  2.7 times faster on a GPU (1.4 to 2.4 on the arc mesh); SP_N and SDP_N 1.7 to 6 times.
- **Less memory for 3-D S_N on prisms on a GPU:** the tables of the levels sweep
  are no longer built for the fused one (about 12 times fewer bytes per direction
  and prism), cross sections are kept per prism and the outer mixing holds fewer
  copies; same k. The Wielandt CMFD, also that of 2D/1D, keeps its Krylov
  vectors on the active cells only, and the large space only after a stall. `del solver` frees its arrays at once. A host LU of the CMFD on
  more than 200,000 prisms warns (SuperLU's 32-bit counts). See `docs/fused_sweep.md`.
- **HP-MR drums meshed along the arc, at any angle, in 2-D and 3-D:** `hpmr_core(mesh="conforming")`
  mixes only the cells at the two ends of the arc, takes `layers=` (so does `mesh="local"`) and uses
  the corrected absorber materials of `garnet.drum_mesh.correct_absorber`, which serves any core with
  `conform_drums`. With 96 sectors k stays within 16 pcm (diffusion) and 21 pcm (S_N) of a smooth
  curve between mesh lines; on the standard mesh small rotations are up to 470 pcm off in diffusion
  and 54 pcm in S_N (11 groups). `problem.turned(angle)`, `hpmr_drum_ramp` and
  `hpmr_drum_worth(core=)` turn the drums on the same mesh, for transients.
- **`garnet.benchmarks.hpmr_core`:** one function for every HP-MR core (2-D or 3-D, homogenized or
  pin-resolved, uniform, locally refined or arc-conforming mesh, 11-group library or
  placeholder data), which returns a model with matching kinetics and, in 3-D, the axial
  diffusion limits. `hpmr_problem` takes the same arguments and returns the parts.
  Defaults: exact drum arcs, ENDF/B-VIII, published geometry.
- **Warning when single precision limits an eigenvalue solve:** on fine meshes
  with near-void the inner solves stop at the rounding of the operator, and k is
  off although the outer iteration converged (3-D HP-MR, float32 at refine 12:
  -133 pcm). Diffusion, SP_N and SDP_N; their transients warn when the rounding
  limits the power of a step, and a failed step says so.
- **SP_N and SDP_N transients in float32** run with the monolithic steps: every
  step had asked for a residual below its rounding and failed. The steady state
  they start from is solved to 1e-7 / 1e-6 in float32 (diffusion too): 1e-8 / 1e-7
  could run through all 2000 outers and fail.
- **Postprocessing of steady states:** `garnet.steady_view`,
  `result.basic_results()` (dictionary, JSON, CSV), `result.to_vtk()` (`.vtu`
  files of every geometry for ParaView and PyVista, no new dependency) and
  `result.to_pyvista()` (extra `viz`). Even Legendre moments of SP_N and SDP_N
  on request. See docs/postprocessing.md.
- **Postprocessing of transients:** `garnet.FieldWriter` as `on_step` saves
  fields in time (`.vtu` files and a `.pvd` index), with the materials, drums and
  temperature of each time and without changing the march.
  `garnet.transient_view` gives the history, the initial and final states, JSON,
  CSV and VTK.
- **Current and angular moments of S_N and 2D/1D:**
  `garnet.steady_view(result).angular_moments()` and the VTK field `"angular"`:
  net current and second-order moments by one more sweep of a solve with
  `keep_solver=True`. They are not the `phi2` of SP_N. See docs/postprocessing.md.
- **`garnet.FieldWriter` in quasi-static runs** (diffusion, SP_N/SDP_N, S_N,
  coupled): one file per shape update. It raised before.
- `examples/paraview_example.py`: a steady core and a transient with turning
  drums to open in ParaView.
- **`HexLattice.set_drum(..., outside=material)`:** the material between a
  drum's circle and its hexagon, at its exact area, on the raster and on the
  refined drum band. For zones and homogenization take
  `garnet.drum_mesh.pure_absorber(model)`.

- **FTM schemes and adaptive FTM for SP_N and SDP_N transients:** `"ftm"`,
  `"ftm2"`, `"ftm-bdf2"` with `FTM(...)` settings and
  `TimeControl(adaptive=AdaptiveFTM(...))`, in `transient()` and in coupling
  windows, with either `step_solver`. S_N and 2D/1D still refuse them, and so
  does moving fuel (tests/verification/test_spn_ftm.py).
- **`step_solver="monolithic"` for SP_N and SDP_N transients:** the time step
  solved as one linear system by GMRES, as diffusion has it, with
  `multigroup_kwargs` for its settings (now the default, see Changed). 8-13
  iterations a step instead of 11-24 sweeps on small
  3-group cores.

- **SPH-DF with factors between zones:** `sph_bcf_correct(...,
  reference_interface_current=)` adds discontinuity factors on surfaces
  between zones to the boundary ones, and `SphDfNode.raster(...,
  interfaces=)`, `zone_interfaces` and `reference_interface_currents`
  (`garnet.equivalence`) supply the node solve and the reference
  ([docs](docs/model_api.md), tests/verification/test_sph_df_interfaces.py).
- **Reference currents from corner SCB and mesh S_N:**
  `region_partial_currents` works with `scb_form="corner"` and on
  `MeshSNTransportSolver`.

- **`extrude_mesh(mesh, z, tags=)`:** a 2-D mesh made into whole 3-D layers
  between the heights `z`, with polygons of any number of sides and hanging
  nodes, so drums meshed along their arc can be solved in 3-D
  ([docs](docs/mesh_solvers.md#assembly-and-gmsh-input),
  tests/verification/test_extrude_mesh.py).

- **`Model.refine(where=, levels=, axial=)`:** a 2-D or 3-D Cartesian model
  with the selected cells (a mask, a callable on the cell centre, material
  names) split 2**levels times per edge, as a `MeshModel` with hanging nodes;
  neighbours differ by one level at most. Materials, volume mix, kinetics and
  each side's boundary law carry over
  ([docs](docs/model_api.md#refining-part-of-a-cartesian-model-modelrefine),
  tests/verification/test_model_refine.py).
  `UnstructuredDiffusionSolver(alpha_boundary=)` also takes one law per
  boundary face. `TriReactor.refine(...)` does the same on triangles and
  prisms, and `HexLattice.refine_mesh(where="drums", levels=, axial=)` with
  the drums and axial regions resolved at the finer cells
  (tests/verification/test_lattice_refine_mesh.py).

- **SP_N/SDP_N on unstructured meshes:** `MeshModel.steady` (`adjoint=True`
  too) and `.transient` take `method="sp1"`..`"sp7"`, `"sdp1"`..`"sdp3"`,
  also on refined models and skewed meshes: `MeshSPNEigenSolver` and
  `MeshSDPNEigenSolver` carry the non-orthogonal correction, coupled Marshak
  vacuum included, where they refused a skewed mesh. Mesh moment adjoints and
  `TransientSPNSolver`/`TransientSDPNSolver` on a `MeshGrid` are new
  ([docs](docs/mesh_solvers.md#mesh-spn-and-sdpn),
  tests/verification/test_mesh_moment_correction.py).

- **Mesh S_N transients, and mesh S_N in 3-D:** `MeshModel.transient(method="sn")`,
  and steady and transient S_N on 3-D meshes of whole layers
  ([docs](docs/mesh_solvers.md#mesh-s_n), tests/verification/test_mesh_sn_transient.py,
  test_mesh_sn_3d.py).

- **Fixed: a converged S_N or 2D/1D time step could run to `max_sweeps` and raise
  `StepNotConverged`** when its step CMFD was rejected after a large accepted
  correction.

- **Mesh S_N on the GPU, and its CMFD on blocks of cells:** `engine="levels"`
  (the GPU's sweep, also on NumPy) and `cmfd_cells` (default: at most 5000
  blocks). Same k as before ([docs](docs/mesh_solvers.md#mesh-s_n),
  tests/verification/test_mesh_sn.py).

- **`TriSNTransportSolver(scb_form="corner")`:** a more accurate simple corner
  balance on triangles and prisms, with the source by corner and the mean of the
  triangle's corners on its internal faces: second order, where the default
  form ("cell", unchanged) is first order on fine meshes and thousands of pcm
  low on coarse ones. Steady, forward and adjoint, LU and level engines, CPU and
  GPU, P_L included; also in triangular 2D/1D (`TriSN2D1DSolver(scb_form=)`) and in
  the transients of both; not in the hybrid or the fused sweep.
  From a model: `solver_kwargs={"scb_form": "corner"}`
  ([docs](docs/mesh_solvers.md#mesh-s_n),
  tests/verification/test_tri_sn_corner_form.py, test_tri_2d1d_corner_form.py,
  test_corner_form_transient.py).

- **2D/1D on refined planes:** `MeshModel.steady` and `.transient` take
  `method="sn-2d1d"` on 3-D meshes of whole layers, hanging nodes included
  (`MeshSN2D1DSolver`): step or SCB planes, every axial closure of the
  triangular solver; the transient with finite-difference axial diffusion only
  ([docs](docs/mesh_solvers.md#2d1d-on-refined-planes),
  tests/verification/test_mesh_2d1d.py).

- **Drums meshed along the absorber arc:** `garnet.drum_mesh.conform_drums` replaces every
  drum hexagon of a raster by a polar mesh of pure absorber and pure body cells, for
  mesh S_N; `garnet.benchmarks.hpmr.hpmr_conforming_problem` is the HP-MR,
  homogenized or pin-resolved (tests/verification/test_conforming_drums.py).

- **Mesh S_N, fixed:** one cell whose SCB flux undershoots zero (deep in a black absorber, by
  1e-8 of the peak) no longer discards the whole CMFD correction. HP-MR with meshed drums turned
  out: about 20 outers instead of 200. Steady and transient; k is unchanged.

- **Mesh S_N, cost:** large 3-D meshes use a multigrid preconditioner
  (`dsa_solver`, needs `pyamg`), the level sweep stores its corner blocks once per cell
  shape, and the outers no longer converge at the rate of the upscatter or of the
  flux shape inside SCB cells: 8 outers for 18 on a coarse 11-group HP-MR (step), 21 for
  65 on a small two-group box (SCB). k is unchanged. Results now carry `sweeps`.

- **S_N on 2-D unstructured meshes:** `MeshModel.steady(method="sn",
  transport=SN(scheme="step" | "scb"))`, forward and adjoint, on the CPU
  (`MeshSNTransportSolver`), so refined and skewed meshes solve S_N too;
  vacuum and reflective faces, isotropic scattering, no transient yet. Its SCB
  takes the source by corner and is second order on triangles, unlike the
  triangular engine's (`tri_engine_scb=True` reproduces that one)
  ([docs](docs/mesh_solvers.md#mesh-s_n), tests/verification/test_mesh_sn.py).
  `TriMeshProblem.to_model()` now sets `"vacuum"` instead of the coefficient
  0.5: the same k for diffusion and SP_N/SDP_N, and S_N accepts it.

- **2D/1D step CMFD:** `TransientSN2D1DSolver(step_acceleration=)`, "auto"
  (default: on, except on steps with moving fuel), "cmfd" or "none", on
  triangles (`lu` and `levels`, step and SCB) and Cartesian planes, with every
  axial closure; `cmfd_two_level` picks its coarse solver. The same step
  within 10 `tol_step`, in a fifth to a third of the sweeps
  ([2D/1D](docs/sn_2d1d_solver.md#the-within-step-fixed-point),
  tests/verification/test_sn2d1d_step_cmfd.py).

- **`cmfd_two_level` on prisms:** the GMRES + two-grid solve of the
  triangular S_N step CMFD (`TriSNTransportSolver(cmfd_two_level=b)`,
  `levels` engine), 2-D only until now, takes extruded prisms: b x b rhombus
  blocks of each layer (the plane is coarsened, the layers are not), no
  per-group 3-D LU. Same steps and sweeps as the default. Off by default; see
  [time integration](docs/time_integration.md) for when it pays
  (tests/verification/test_tri_sn_prism_levels_transient.py).

- **`PrecursorFlow(symmetry=...)` / `coupled_flow(symmetry=...)`:** domain
  faces (`"x_lo"` ... `"z_hi"`) that are mirror planes of the field. A
  cell-centred velocity is mirrored there (zero normal flow, the full core's
  face mean), and a face input must carry none (refused beyond
  `SYMMETRY_RTOL`, 1e-9 of its largest face value). With it, a symmetry
  part of a mirror-symmetric field marches the full model's transient,
  2D/1D and diffusion (tests/verification/test_precursor_flow_input_checks.py).
  Structured grids only: a triangular lattice raises `Unsupported`.

- **Cartesian 2D/1D with reflective radial sides; Takeda quarter core:**
  `CartSN2D1DSolver(radial_bc=)` takes garnet.sn's per-side form
  ((x_lo, x_hi), (y_lo, y_hi)) of "vacuum" / "reflective", at most one
  reflective side per axis (default "vacuum", unchanged). The plane sweep
  reflects exactly, in stages (no boundary-flux iteration), on the batched
  and the fused GPU sweep; the atomic GPU kernel (`GARNET_FUSED=0`) falls
  back to the batched sweep there, and the 2D/1D transient takes them too
  (model API entry below). `build_takeda1_cartesian(quarter=True)` builds the
  benchmark's own domain, x, y, z in (0, 25) with reflective x = 0, y = 0,
  z = 0 (1/8 of the full core's volume; the quarter core MPACT ran) and
  carries the `radial_bc` / `axial_bc` to pass to the solver; it gives the
  full core's k and flux to round-off
  (tests/verification/test_takeda_quarter_core.py).
  `garnet._cmfd_2d1d.cartesian_families(reflective=)` leaves the faces of
  reflective sides out of the CMFD.

- **Model API: reflective x/y faces for Cartesian 2D/1D, steady and
  transient:** on a 3-D `Model`, `set_boundary(x=..., y=...)` with
  reflective faces now runs with `steady("sn-2d1d")` and
  `transient(method="sn-2d1d")` (and `stepper`): the faces map one to one
  onto `CartSN2D1DSolver(radial_bc=((x_lo, x_hi), (y_lo, y_hi)))`, the z
  faces onto `axial_bc` as before. At most one reflective face per axis (a
  symmetry half or quarter); two facing reflective faces, and zero-flux or
  albedo x/y faces, raise `Unsupported` (they raised for any non-vacuum
  radial face before). `radial_bc` is a model setting: `solver_kwargs`
  cannot override it. The 2D/1D transient now sweeps with the planes'
  staged reflective sweep (`CartesianPlanes._sweep_batched_ang`; the fused
  kernel's stages take the per-ordinate time source, sliced per stage), so
  its reflective-side refusal is lifted. A quarter of a mirror-symmetric
  model gives the full model's k (|dk| <= 9e-12) and flux shape (<= 4e-10)
  and, in a transient, its power trace (1.2e-9, the iterations' level)
  (tests/verification/test_model_cart2d1d_radial_bc.py). Capability
  registry: `Model-3d / sn-2d1d / per_face_boundaries` stays "partial"
  with the new reason (docs/_generated/capabilities.md regenerated).

- **Coupled velocity input on an identical mesh:** a flow code on GARNET's
  own mesh hands over its velocity or face flux by index, without
  interpolation, and a discretely divergence-free field stays so
  ([docs/precursor_drift.md](docs/precursor_drift.md#coupled-to-a-flow-code-on-the-same-mesh)).
  - `coupled_flow(..., location="face", quantity="velocity"|"flux"|"mass_flux",
    density=)` builds the flow from one flat face-vector input;
    `location="cell"` (the default) is unchanged.
  - `PrecursorFlow(face_flow=)` / `TriPrecursorFlow(face_flow=)` take signed
    face flows in cm^3/s as they are.
  - `garnet.coupling.face_geometry` (and `Model.face_geometry()`) lists
    GARNET's faces with centroids, normals, areas and sides.
    `match_faces` / `match_cells` match a host's face or cell centres within
    a tolerance and return a `FaceFieldMap` (new, in
    `garnet.coupling_backends`) or a `CellFieldMap` in the host's order,
    with the per-face sign. They refuse meshes that do not match.
  - `PreciceAdapter` / `Model.precice_participant(face_reads=, face_mesh=,
    host_face_mesh=, ...)` read face data on a provided face mesh and check
    the flow code's coordinates; `MooseExternalApp` / `Model.moose_app(maps=,
    unsigned=)` take variables on other vertex sets.
  - Grids: Cartesian, r-z, triangular 2-D and prisms, with every method that
    takes `precursor_flow`; unstructured meshes are refused
    (`garnet.Unsupported`).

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
- **SP_N/SDP_N transients on triangular lattices:** `TransientSPNSolver` and
  `TransientSDPNSolver` take a `TriGrid` (2-D, prisms, periodic lattices)
  with the triangular moment stencil of the steady `TriSP*`/`TriSDP*`
  solvers; `TriReactor.transient(method="sp3", ...)` / `stepper(...)` for
  every SP_N/SDP_N method, moving precursors and quasi-static shapes
  included.
- `SP3UEigenSolver` / `TriSP3UEigenSolver` and `SDP1UEigenSolver` /
  `TriSDP1UEigenSolver`: SP3 and SDP1 in the U-form of the SP_N/SDP_N
  families (order 1), now a model's `"sp3"` and `"sdp1"`; their transients
  are `TransientSPNSolver(order=1)` and `TransientSDPNSolver(order=1)`.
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
- **Capability registry:** `garnet.capabilities` records, for every model
  kind (1-D/2-D and 3-D `Model`, `CylindricalModel`, 2-D and prism
  `TriReactor`/`HexLattice`, `MeshModel`), method (diffusion, SP_N, SDP_N,
  `"sn"`, `"sn-2d1d"`, `"hybrid-sn"`) and feature (steady and adjoint solves,
  boundaries, transient time controls, steppers, quasi-static, coupling,
  analysis, GPU) whether the combination runs: `"yes"`, `"no"` with the
  reason, or `"partial"`. `garnet.capability(model, method, feature)`
  returns the cell (`.status`, `.reason`, `.supported`), for a model or a
  kind name; `garnet.capabilities.require()` raises `garnet.Unsupported` on a
  `"no"` cell. The tables in
  [docs/_generated/capabilities.md](docs/_generated/capabilities.md) are
  generated from it (`python tools/capability_tables.py`; `--check` fails
  when the file is out of date), and
  `tests/verification/test_capability_matrix.py` runs a small case of every
  CPU cell. The GPU cells record what the code claims, to be confirmed on the
  GPU.
- **Stepper and eigen-engine contracts:** `garnet.protocols` writes down what
  a coupling host relies on as `typing.Protocol` classes, exported from
  `garnet`: `TransientStepper`, `CheckpointableStepper`,
  `ExactTargetStepper` (`advance(dt, *, to=)` ends the step at `to`
  exactly), `CoupledStepper`, `MarchDriver`, `OnStep`, `EigenSolver`,
  `EigenPair`, `EigenReport`, `TransientResultLike`, and
  `takes_exact_target(stepper)`. `protocols.TransientSolver` is not
  re-exported: the name is `garnet.transient.TransientSolver`'s.
  `tests/verification/test_stepper_protocols.py` checks every stepper
  against them.
- **Gmsh input:** `read_gmsh(path, scale=)` and `MeshModel(path, scale=)`
  multiply the node coordinates (lengths are cm: a mesh drawn in mm needs
  `scale=0.1`; an assembled `Mesh` refuses a scale other than 1). The
  `$PhysicalNames` section is read into `Mesh.physical_names`
  (`{name: (dim, tag)}`), and `MeshModel.assign(material, tag="name")` takes
  a name. An element listed once per physical group, as MSH 2.2 writes it,
  is one cell, with every group's cells in `Mesh.cell_groups` (it failed
  with "edge shared by 3 cells"). `Mesh.plane_frame` maps a planar mesh back
  to 3-D.
- **Mesh assembly check:** assembly (`read_gmsh`, `refine_drum_band`,
  `assemble_mesh`, `assemble_mesh_3d`) raises `ValueError`, with the count
  and the first face centres, when a boundary face lies inside the mesh (an
  interface left unpaired, or overlapping cells), which a solve took as an
  internal vacuum surface; a closed cavity, which can be intended, gives a
  `UserWarning`.
- `ReactorResult.solver_kwargs`: a read-only copy of the options the result
  was solved with, on every steady path, forward and adjoint.
  `noise(solver_kwargs=)` takes `dtype`, `precond_degree` and
  `marshak_vacuum`; `bcf`, `df`, `adf` or `xs_update` raise, since the noise
  operators cannot carry them.
- **Transport-corrected zone constants:**
  `ReactorResult.homogenize(regions, transport_correction=)` and
  `garnet.sph.flux_weighted_homogenize(..., transport_correction=)`:
  `"outscatter"` or `"diagonal"` give Sigma_tr, D = 1/(3 Sigma_tr) and no
  moments (refused when no material carries P1). The default, `None`, keeps
  the true total and now also the P1+ moments (`sigma_s_moments`, collapsed
  like P0), so only anisotropic S_N on homogenized materials moves.
- **Library data preparation:** `garnet.griffin_xs.prepare_material(material,
  transport_correction="outscatter", absorption="net")` turns raw library
  data (a material carrying P1+ moments, whose `sigma_t` is the true total)
  into data for diffusion, SP_N and isotropic S_N: net absorption (total
  minus the P0 out-scatter sum, which keeps the Be (n,2n) gain), then the
  transport correction (`"outscatter"`, `"diagonal"` or `None`). Other
  materials are returned unchanged. `transport_correction=` and
  `absorption=` are also options of `volume_homogenize`,
  `hpmr_materials_builtin`, `hpmr_endfb8_materials` and
  `hpmr_sn_homogenization` (whose defaults changed, below).
- `garnet.femffusion.read_kinetics_xml(path)`: the kinetics blocks of a
  FEMFFUSION material XML (`nprecursors`, `Beta`, `Lambda`, `ChiD`,
  `Velocities`) as a `Kinetics`, or None without any. Per-mix data GARNET
  cannot hold (different `Lambda` between fissile mixes, different `ChiD`
  that are not the mixes' own `Chi`) raise.
- `QuasiStaticResult` carries `time_scheme`, `time_orders`,
  `step_iterations` and `step_widths` for every method, neutron-only and
  coupled, as the other transient results do.
- `garnet.timescheme.BDF.width_history`, `BDF.prepare_uniform(step, dt)`
  and `BDF.prepare_step(..., exact_uniform=False)`, for steppers that
  choose between the exact constant-width table and the variable-width
  formula.
- **`garnet.ProblemState`:** the problem at one time of a transient as a
  named tuple, `(materials, material_map, mix_material, mix_weight, bcf)`
  (the last three default to None). A `problem_at` / `at=` callback may
  return one instead of a 2-, 4- or 5-entry tuple; being a tuple, it unpacks
  as the 5-entry form wherever one is taken. One rule set
  (`garnet.problem_state.normalize_problem`) now reads every transient's
  `problem_at`: two entries take the model's or solver's volume mix, four
  get `bcf=None`; `mix_material` and `mix_weight` must come together; the
  transport methods refuse a non-None `bcf` with `garnet.Unsupported`.
- The transport steppers count `anderson_restarts` (sweeps whose growing
  source change dropped the Anderson history), next to `cycle_switches` and
  `rebalance_relaxations`, which the SP_N/SDP_N stepper now has too.
- **Prism S_N transients on the GPU:** the level-scheduled triangular S_N
  engine (`engine="levels"`, the GPU default) marches extruded prisms, so a
  3-D `TriReactor` / `HexLattice` runs `transient(method="sn")` and
  `stepper(method="sn")` on the GPU: step and SCB with three or six corners
  (`axial_corners`), P_L scattering (`SN(scattering_order=)`), the
  drift-corrected step CMFD (`step_acceleration="auto"`/`"cmfd"`, on the
  steady prism CMFD's faces) and in-place material updates (moving blends,
  checkpoints). On the CPU, `SN(engine="levels")` takes the same path; it
  equals the `lu` engine's transient to the step tolerance (one group solve
  to 1e-15). The two-grid preconditioner `cmfd_two_level` stays 2-D only and
  refuses on prisms; the coarse step CMFD (`cmfd_coarsening`, formerly
  `cmfd_aggregate`) runs on prisms too (below).
- **CMFD coarsening on the Cartesian S_N engine, steady and transient:**
  `SNTransportSolver(cmfd_coarsening=b)` (also through `TransientSNSolver`
  and the model API's `solver_kwargs`) runs the CMFD on blocks of b x b
  cells, partial at the lattice edge, as the triangular engine's option of
  the same name: the steady outers through
  `garnet._coarse_cmfd.CoarseMeshCMFD` (its Wielandt eigensolve; with
  `cmfd_coarse_backend`, `cmfd_shift`, `cmfd_precond`, `cmfd_options`), the
  transient step through `CoarseMeshCMFD.transient_step`, now shared with
  the triangular engine (flux-weighted restriction, area-averaged face
  currents with a fitted drift, one coupled multigroup LU, flux-ratio
  prolongation). Same converged k and power trace as b = 1. The blocks
  average out the negative diamond-difference fluxes that leave the
  per-cell drift undefined: C5G7-TD at one cell per pin (S2x4), whose 50 ms
  step did not converge in 400 sweeps, takes 11 sweeps a step with b = 4
  (b = 2 is not enough there). The coarse step CMFD of the triangular
  engine also runs on prisms now (b x b rhombi x `cmfd_coarsening_z`
  layers); it was refused there before.

### Changed

- **The S_N sweep of unstructured meshes on a GPU is one kernel** (`LevelSweep.MODE`), without work arrays: about 200 bytes of GPU
  memory an (ordinate, cell) pair instead of 1,350. Its CMFD is solved as far as the outer iteration needs.
  Group solves, DSA (multigrid), outer iterations and the sweep's tables are on the GPU as well. 2-D HP-MR along its pins, 12 rays,
  127,176 cells, GH200: 85 s before, 15 s now.
- **2D/1D on meshes:** faces with a one-sided axial drift mixed two forms of it under relaxation, which ended at a slightly
  different k or did not end. Not in any release.
- **A mesh along the pins and heat pipes of the HP-MR:** `hpmr_problem(pins=True, mesh="conforming", pin_sectors=6)` (or 12, 24;
  `pin_rings`), 2-D and in layers (`garnet.pin_mesh`). No cell is blended, all areas are exact. One assembly: 65 pcm from the
  converged k with 2,106 cells, 10 pcm with 3,996; the raster of triangles takes 6,144 cells for 65.
- **Recorded S_N sweeps on a GPU keep their scratch memory** (`_mesh_sweep.py`, `tri_sn.py`): it could be freed where memory ran short.
- **Steady diffusion on meshes with upscatter takes the Wielandt-shifted solver** by default, and so do SPH and SPH-DF fits: 6 s
  instead of 55 s on the 3-D HP-MR (269,040 cells, 11 groups, GH200). The same discrete solution (k to 1e-10).
- **2D/1D on meshes no longer overflows** where the nodal axial solver gives no positive flux, and keeps the coupling's sign
  where the axial drift exceeds the face's conductance, as the structured version does since 2026-12-28.
- **SPH-DF fitted to a reference on another mesh, such as one with every pin resolved:** `garnet.ZoneReference` (zone-wise constants,
  fluxes and leakage of an S_N or 2D/1D result; `refined()` adds the mesh refinement of 2-D solutions), `garnet.zones_at`, and
  `ArcSphTable.add(constants=)`. `hpmr_problem(pins=True, mesh="conforming")` also takes `layers`.
- **Faster eigenvalue and adjoint solves on skewed meshes.** With the non-orthogonal correction, `linear_solver="gmres"`
  (the default there) is now GMRES preconditioned by CG on the symmetric part (`garnet.linalg.split_solve`), for diffusion and 3-D
  SP_N; pass `garnet.linalg.gmres` itself for the plain one. HP-MR on the arc mesh: 2.5 to 5 times faster.
- **Every adjoint takes the automatic Wielandt shift, with Anderson mixing.** An adjoint source that changes sign (a higher
  mode) is solved again without mixing. Quasi-static runs use the same: 354 s to 75 s on the 3-D arc mesh, same power.
- **S_N time steps on meshes take half the sweeps**: mixed like the steady outers, with group solves that follow the error.
- **Less memory for 2D/1D and 3-D S_N**: the nodal axial solver keeps the responses of one group at a time, not of all, and
  builds them in chunks; the corner currents of prism S_N use a fifth of the temporaries. Same results.
- **Large 3-D S_N and 2D/1D cores always get CMFD blocks** (`cmfd_coarsening="auto"`). Above 500,000 cells the rule gave
  up, and ran the CMFD on every cell, just where its memory hurts. HP-MR with its pins, 2D/1D at refine 8 with 40 layers:
  170 s and 25 GB instead of 336 s and 39 GB. The coarse solve stays on the host up to 10,000 blocks (5,000 before). Same fixed point.
- **Axial diffusion in heat pipes is limited** in the pin-resolved 3-D HP-MR (2D/1D, diffusion, SP_N, SDP_N): 3 cm,
  fitted to 3-D S_N, never below the D of the graphite around it, for the pipe's share of a cell's area
  (`hpmr_axial_diffusion_limit(pipe=)`; `np.inf` for none). Without it the leakage grew with every refinement: 2D/1D
  lost 1,657 pcm from refine 8 to 16, S_N 918, and now 2D/1D 1,001. **Results of these cores change**; S_N has no D.
- **A streaming channel beside SPH-corrected cells** exchanges what the true flux sends, not flux / factor
  (`StreamingCavity.with_wall_factors`, set by `sph()`).
- **S_N and 2D/1D on a CPU take much less memory, same answers:** (1) the DSA's 3-D diffusion solves use CG with a
  multigrid preconditioner above 20,000 cells, and elsewhere an LU in a symmetric ordering with half the fill: ``dsa_solver="auto"``, ``"lu"`` or
  ``"amg"`` on ``TriSNTransportSolver`` and ``TriSN2D1DSolver`` (without pyamg: LU). Those factors were most of the memory of a fine 3-D mesh,
  and reading them most of 2D/1D's time there. (2) The level sweep stores each distinct corner block once (cells of one
  material and orientation share it; the sweep is the same to the last bit), and its levels share one scratch.
- **Less memory in transients and after every solve, same results:** the Krylov vectors of the implicit diffusion, SP_N
  and SDP_N steps hold the cells of the core only (37 % of the array on the 3-D HP-MR); a transient frees its steady solver before the
  first step; and no solver outlives its solve until a garbage collection (a reference loop in the shared eigenvalue
  driver, every method). Peak of a BDF2 transient on the 3-D HP-MR: diffusion -41 %, SP3 -43 %.
- **The Wielandt shift is automatic in diffusion, SP_N and SDP_N:** `solve(wielandt_shift="auto")`, the
  default, takes 0.3 where the cross sections have upscatter and the plain power iteration elsewhere, with
  moving fuel, with `cmfd=` and where its vectors do not fit on the GPU. Same eigenpair: on the 11-group HP-MR
  k moves by at most 0.1 pcm at the default tolerances, with about 10 outers for 100 to 300 and 2 to 4 times
  fewer inner iterations. `wielandt_shift=None` is the former iteration. SPH-DF fits keep it.
  A shifted solve keeps its vectors on the cells of the core only (37 % of the array on the 3-D HP-MR), 24 copies of
  the flux for 44 with the automatic shift, and frees them when it ends.
- **`steady()` of every model solves to the solvers' tolerances,** `tol_k=1e-7` and `tol_source=1e-6`; 1e-6 and 1e-5
  before, which left k up to 1.1 pcm off (SDP1 on the 3-D HP-MR).
- **The 3-D HP-MR of the published geometry leaves its central cell out** in diffusion, SP_N and SDP_N
  (`hpmr_core`, `hpmr_problem`, `hpmr_drum_worth`, `examples/hpmr_coupled_transient.py`): `central="streaming"` is
  the default, and k rises by 150 to 260 pcm at refine 8. `central="air"` gives the former results;
  the records in `vv/` are pinned to it. Solvers built from the parts need `cavity=problem.cavity`, else they mesh
  the cell.
- **SP_N and SDP_N on a GPU are faster, same k.** On 2-D unstructured meshes they take the sparse LU
  preconditioner that the CPU has (HP-MR drums along the arc: SP3 169 s to 19 s, SDP1 198 s to 17 s); GMRES
  projects on its whole basis at once instead of reading every dot product (SDP1 and SDP2 on the
  3-D HP-MR: 137 s to 77 s and 128 s to 55 s). CPU runs are unchanged.
- **A tight `tol_k` is enough for a tight k** in diffusion, SP_N, SDP_N and mesh
  diffusion: `inner_rtol_floor` now follows `tol_k` (`tol_k / 1000`, at most the
  former value). At `tol_k=1e-10` and plain outers k was 66 times the tolerance
  off, now 1.1 times, for 30 % more outers. Solves at the default tolerances do
  not change.
  S_N too, but not 2D/1D: 8.8 times off before without a CMFD, now 1.0.
- **2D/1D `inner="sweep"` that diverges says so** and names `inner="krylov"`;
  before, the solve ended in NaN and "field must be finite".
- **The HP-MR benchmark is now the published core.** Its central cell is air
  with 1 % steel over the full height, not graphite; the same air lies between
  the drums and their hexagons, not beryllium; in 3-D the heat pipes go on
  through the upper reflector. Every HP-MR k, drum worth and table changes: with
  pins in 3-D the worth is 10,322 pcm at refine 8 instead of 8,513 (Griffin
  10,658; 10,460 at refine 12), and k falls by 3,000 to 4,200 pcm.
  - `geometry="former"` in the builders and material functions gives the
    earlier core. Tables and SPH factors made before 2026-12-30 need it.
  - The 3-D material list has an eighth entry, the upper reflector.
  - With `absorber="polar"` the cells on a drum's rim have materials of their
    own after the listed ones. A list by slot (thermal, feedback) must follow
    them: `hpmr_thermal_materials(problem=problem)`, or `problem.material_slot`.
  - Zone averages and homogenization need `garnet.drum_mesh.pure_absorber(problem)`,
    or `hpmr_material_regions(problem)` for one region per listed material.
  - The pin-power references (`hpmr_pin_power_reference`) are new solves of this core.
  ([docs](docs/qa/hpmr_modelling_review_2026-12.md), section 8;
  tests/verification/test_hpmr_published_geometry.py).
- **Mesh S_N keeps its CMFD where the flux undershoots zero.** Cells below zero
  enter it with the sign of their flux instead of making the outer iteration
  drop it. HP-MR with drums out: 24 outers, not converged after 30 before.

- **Triangular S_N and 2D/1D use the fused sweep on GPUs by default**
  (`sweep="auto"`): same results, 1.4 to 5.5 times faster on whole corner-form
  cases and less memory on most. The fused sweep now has the corner form of
  SCB. `sweep="levels"` keeps the former one; the CPU is unchanged
  ([docs](docs/fused_sweep.md)).
- **Fixed-k SPH fits with few unknowns converge reliably** (`sph_correct`,
  `normalization="none"`, up to 64 unknowns; new default `method="newton"`):
  Newton along a path from the starting factors' rates to the reference. On the
  2-D HP-MR 16-18 coarse solves; the former search ("hybr") took 48 to 700 and
  stalled up to 92 pcm off in cases that differed from machine to machine. It
  remains as the fallback.
- **Slow group solves of the corner form go over to GMRES** (triangular S_N,
  steady and transient, isotropic and P_L): when the DSA iteration keeps more
  than half of the change, as on thick prisms, where it did not contract. A
  group solve on 20 cm layers takes 41-45 sweeps instead of 207-269.
  Checkpoints hold which groups have gone over (format 3), so a restored march
  is still bit-identical.
- **So do those of the cell form and the step scheme**, when DSA keeps more than
  70 %; until now a slow DSA was dropped and plain iteration finished. On 8 cm
  triangles with 20 cm layers a k solve takes 64-93 sweeps instead of 285-743,
  a transient 291-381 instead of 1055-2487. Isotropic group solves
  also save one sweep each (two with `engine="levels"`). k, flux and power agree
  to the tolerance of the solve.

- **One outer iteration for every steady k solve** (`garnet._eigen_driver`):
  diffusion, SP_N, SDP_N, S_N on every grid and 2D/1D. The former loop of each
  solver is gone. k agrees to the tolerance of the solve; at default tolerances
  the last digits and the number of outers change.
  - **The solves stop when the error left is below the tolerance**, estimated
    from the dominance ratio, not when the last change is. Without a CMFD the
    flux error at the stop was up to 54 times `tol_source`; it is now about 1,
    for 10-40 % more outers (more where the former stop was far too early).
    With an accepted CMFD the outers barely change.
  - A CMFD that stops making progress is switched off in every S_N solver and
    2D/1D (`cmfd_switched_off`; not with nodal axial solvers or
    `inner="sweep"`, which need it), and 2D/1D mixes the outers whose CMFD is
    rejected (not with `inner="sweep"`).
  - `solve(initial_flux=...)` starts every solver from a flux of any size;
    `state0` stays for the full moment state of the finite-difference and SP_N
    solvers.

- **Diffusion time steps are solved monolithically by default**
  (`step_solver=None`), as SP_N/SDP_N below. The fixed point stays the default
  when one of its settings is given (`max_sweeps`, `anderson_depth`,
  `scatter_subsweeps`, `rebalance`, `linsolve_kwargs`,
  `reuse_krylov_workspaces`, `step_driver`), with `precond_dtype` or
  `symmetric_operator=False`, and in single precision; coupled transients
  follow the same rule. On 133 short runs (TWIGL, C5G7-TD, HP-MR, random
  cores; steps of 1e-5 to 10 s) every monolithic step converged, the former
  default failed in 22 runs, and in 6 with 2000 sweeps. Powers agree to the
  step tolerance; `step_iterations` counts GMRES iterations, and the solve
  keeps up to 2 `restart` multigroup fluxes in memory. HP-MR on a GH200: 25 s
  against 44 s in 2-D, 20 s against 29 s in 3-D (tuned fixed point).
- **SP_N/SDP_N time steps are solved monolithically by default**
  (`step_solver=None`: one GMRES solve per step). The fixed point on the
  fission source stays the default as soon as one of its settings is given
  (`max_sweeps`, `anderson_depth`, `scatter_subsweeps`, `rebalance`), or with
  `step_solver="fixed-point"`. Powers agree to the step tolerance;
  `step_iterations` counts GMRES iterations, and the solve keeps up to
  2 `restart` moment states in memory. On the 11-group HP-MR drum ramp the
  fixed point with default settings did not converge in 1000 sweeps; the
  monolithic step takes 20-21 iterations.

- **SPH-DF drum zones have 4 ring sectors per drum by default, 8 before**
  (`drum_core_zones`, `drum_equivalence_zones`, `drum_ring_sectors`,
  `hpmr_drum_sector_zones`, `hpmr_sphdf_geometry`), and 5° tables are
  recommended. **Existing 8-sector tables need `n_sectors=8`** in the geometry
  they are read with; otherwise `SphDfTable` now refuses them, also when they
  hold no zone names. `tools/assess_sph_df_tables.py` uses 4 aligned sectors
  and evaluates 5° tables unless told otherwise; `SPH_DRUM_SECTORS=0` gives the
  former separate arc zones, `SPH_TEST_STEPS=7.5` the former angles
  ([review](docs/qa/hpmr_modelling_review_2026-12.md)).

- **Diffusion time steps use the shared step driver** of the other methods:
  same results; a step that cycled or overshot under `rebalance` now switches
  to Anderson mixing or relaxes instead of failing. Adaptive FTM uses the
  shared step-doubling controller, also with the same steps.
  `step_driver="own"` keeps the former iteration for one release (it refuses
  `"ftm2"` with events).

- **Corner SCB is the default S_N scheme on triangles and unstructured meshes**
  (`method="sn"` and `"sn-2d1d"`, steady and transient; the step scheme
  before): k, drum worths and P(t) of runs that did not name a scheme change,
  by hundreds to thousands of pcm on coarse meshes. For the former results pass
  `SN(scheme="step")`. `scheme="scb"` on triangles now means the corner form;
  `solver_kwargs={"scb_form": "cell"}` gives the former one, and
  `sweep="fused"` needs it or `scheme="step"`. Cartesian S_N is unchanged
  ([docs](docs/mesh_solvers.md#mesh-s_n)).
- **Corner SCB: fewer outer iterations.** The corner fluxes are mixed from outer
  to outer (Anderson), in 2D/1D too: HP-MR (refine 4) 8 instead of 12 outers,
  triangles 9 mean free paths across 36 instead of 133; same k. Accelerated time
  steps mix them from sweep to sweep: 15 sweeps instead of 41 on a small 2D/1D
  core.
- **2D/1D `inner="sweep"` with `inner_sweeps > 1` refuses the corner form:** it
  diverges on thin, leaky layers. Use the default `inner="krylov"`, one sweep, or
  `solver_kwargs={"scb_form": "cell"}`.
- **S_N kinetics parameters with the corner SCB** (`sn_effective_kinetics` and
  the quasi-static S_N projection) weight fission, delayed emission and
  scattering corner by corner, so a projected reactivity is second-order
  accurate again. The one-group adjoint flux of the corner form is not
  the forward flux (its k is): the adjoint is the exact transpose of a scheme
  that is not symmetric.

- **CMFD block sizes are chosen automatically:** `cmfd_coarsening="auto"` is
  the default on triangles, prisms and in 2D/1D (steady solve only), and
  `cmfd_two_level="auto"` on prisms (transient step). Meshes up to 5000 cells
  run as before; larger ones take blocks where that fits the direct coarse
  solve. k and P(t) stay within the solver tolerances, the outer counts
  change; 2 to 4 times faster on the HP-MR and Takeda cores measured, 32 times
  for a 52,800-prism HP-MR transient on the GPU
  ([table](docs/time_integration.md#methods-and-capabilities)).
  `cmfd_coarsening=1, cmfd_two_level=0` restores the former solves
  (tests/verification/test_cmfd_auto_blocks.py).

- **Quasi-static S_N uses the angular adjoint.** `transient(method="sn",
  time=TimeControl(quasistatic=...))` weights ρ, Λ and β_eff with ψ†(Ω)
  instead of the scalar adjoint. **Results change, isotropic scattering
  included**, wherever `shape_dt > dt`: on a two-group fission step the power
  error at `shape_dt = 2 dt` falls by a factor of 1.7 to 2.4 (triangles,
  prisms, Cartesian). With `shape_dt = dt` it still equals the full
  transient. It keeps the adjoint angular flux and one per-ordinate time
  derivative in memory, and refuses a user ordinate set that lacks the
  reverse of a direction (tests/verification/test_qs_shapes.py).
- **`effective_kinetics` of S_N results takes Λ from the angular fluxes.**
  `result.effective_kinetics` and `sn_effective_kinetics` integrate ψ†ψ/v over
  the ordinates, the same product as the quasi-static march, instead of using
  the P_L flux moments. **Λ changes, most for isotropic scattering**, where
  the moments reduced it to the scalar product (2 to 3 % high on the test
  cores). It now matches the 1/v insertion to 1e-8 (steps, SCB, prisms, P0
  and P2). It costs one more sweep of each solve; `angular=False` keeps the
  scalar product (tests/verification/test_tri_sn_adjoint.py).
- **`refine=` in every benchmark builder.** `build_twigl` (was
  `cells_per_8cm`), `build_takeda1` (`n_per_5cm`), `build_takeda1_cartesian`
  (`cells_per_5cm`), `build_c5g7_2d`, `build_c5g7_3d` and `build_c5g7_td`
  (`cells_per_pin`), `build_biblis` (`cells_per_assembly`) and `build_iaea`
  (`cells_per_node`). The former names still work, with a
  `DeprecationWarning`. Meaning, defaults and positions are unchanged, and
  so is the `cells_per_pin` attribute of the C5G7 problems. Layer heights
  and counts (`dz`, `nz`) keep their names
  (tests/verification/test_benchmark_refine_argument.py).

- **`n_polar` counts polar levels per hemisphere on prisms too.** For S_N on
  extruded prisms (`SN(n_polar=)`, `TriSNTransportSolver`,
  `garnet.sn.quadrature_3d`) it counted the full sphere, so a prism had half
  the polar resolution of the 2-D solver at the same setting. **There is no
  warning: halve an existing prism `n_polar`** (4 becomes 2) to keep the same
  ordinates and the same numbers; left as it is, a run has twice the
  directions, about twice the sweep time and angular-flux memory. The default
  on prisms is 2 (48 directions with `n_azi=12`; it was 3 over the full
  sphere, 36, one level of them in the horizontal plane); in 2-D it stays 3,
  and `SN().n_polar` is now `None`, "the geometry's default". 2-D S_N, 2D/1D
  and Cartesian S_N are unchanged. `tools/godiva_3d.py quad=8x16` is now
  `quad=4x16` (tests/verification/test_prism_quadrature.py).

- **The S_N engines default to `device="auto"`**, as every other solver does:
  `SNTransportSolver`, `TriSNTransportSolver`, `TriSN2D1DSolver`,
  `CartSN2D1DSolver`, `HybridSNDiffusionSolver`, `HybridTriSNDiffusionSolver`,
  `TransientSNSolver` and `TransientSN2D1DSolver` used the CPU unless told
  otherwise. On a machine with a GPU, a script that builds them directly now
  runs there; pass `device="cpu"` to keep the CPU. Results are still NumPy
  arrays. With an option that exists only on the CPU (`engine="lu"`,
  `sweep="rows"`, a periodic boundary, Schwarz coupling) "auto" means the CPU.
  Model methods are unchanged (tests/verification/test_device_default.py).

- **The noise solver is marked "not a core solver"** in the docs and the
  capability tables: important features are missing (listed in
  `garnet/noise.py`). `NoiseSolver.generation_time()` now warns: it weights
  every neutron by 1, not by the adjoint as its docstring said (34 % low in a
  leaking two-group test core). Its value is unchanged and
  `NoiseSolver.solve` does not use it. Use
  `result.effective_kinetics(adjoint).generation_time`.

- **Fewer steady S_N outers with `cmfd_coarsening` > 1:** the outers
  accepted from the coarse CMFD are Anderson-mixed on the group fluxes, in
  both the Cartesian and the triangular/prism engine. Same converged k and
  flux; HP-MR 2-D (refine 4) takes 13 outers instead of 19 at b = 2 and 16
  instead of 29 at b = 4, and 10 x 10 cells of tau = 10, c = 0.9 at b = 4,
  not converged in 300 outers before, take 74. Outer counts and results move
  within the convergence tolerance; the per-cell CMFD (b = 1, the default)
  and the 2D/1D solvers are unchanged
  (tests/verification/test_coarse_outer_mixing.py).

- **`coupled_flow(location="cell")` checks the shape of its inputs:** each
  velocity input must be a cell field of exactly the grid's shape (what
  `CellFieldMap.scatter` gives) or the flat vector of its cells in C order
  (the order of `garnet.coupling.cell_centroids`), as the face path takes
  exactly the flat face vector. Any other array of the grid's size, a
  transposed `(ny, nx, nz)` field included, was reshaped silently and is now
  a `ValueError` naming both accepted shapes. The preCICE and MOOSE adapters
  pass the grid's shape and are unaffected.

- **No precursor flow through a symmetry plane:** a Cartesian `Model`'s
  reflective x/y faces are symmetry planes for moving fuel, for every method
  (`transient`, `stepper`, a fixed flow, a callable's or `coupled_flow`'s
  flows). So are the Cartesian 2D/1D solver's reflective radial sides
  (`radial_bc`), also when the solver is called directly. A
  `precursor_flow` with a normal flow through one (more than 1e-9 of its
  largest face flow) is refused with a `ValueError` naming the face.
  Before, the plane silently became an inlet or outlet. With a loop, a
  symmetric half model came out 152 pcm off the full model. Still open to
  the flow: reflective z faces, `CylindricalModel` and `TriReactor` faces,
  and the solver classes called directly with `bc=` (`TransientSolver`,
  `TransientSPNSolver`, `TransientSNSolver`), whose reflective face is a
  neutron mirror with the fuel passing through, as in the analytic
  reflective-slab tests.

- **Performance: the Cartesian S_N sweep is one GPU kernel per sweep.** On
  CuPy, `SNTransportSolver` (`Model` S_N on Cartesian grids, steady and
  transient) runs the wavefront sweep as one CUDA kernel, one block per
  ordinate walking the anti-diagonals, plus a fixed-order sum over the
  ordinates for phi and the CMFD face currents. Before, every
  anti-diagonal took ~74 small kernel launches (~30,000 per sweep on a
  200 x 200 grid), so the sweep was launch-bound: 78 % of the
  cart-sn-transient profile, and the GPU slower than the CPU (77.7 s against
  55.6 s). Model 1-D S_N transients took 136-300+ s on the GPU against 3-16 s
  on the CPU. Each sweep now copies the incoming edges to the device once and
  the outgoing ones back once. The angular flux and the edges are
  bit-identical to the per-diagonal sweep (the same operations, no FMA
  contraction), and phi and the currents differ only in summation order.
  The CPU (NumPy) path is unchanged. `GARNET_FUSED=0`, or
  `SNTransportSolver.WAVEFRONT_ENGINE = "batched"`, restores the old GPU
  sweep. GH200 timings are pending.
- **Performance: the Cartesian 2D/1D plane sweep uses the same kernel, and
  the 2D/1D transient sweep is now one GPU launch too.** On CuPy,
  `CartesianPlanes` (`CartSN2D1DSolver`, `TransientSN2D1DSolver` on a
  Cartesian grid) sweeps all planes with the S_N kernel above, given a plane
  dimension: one launch with a block per ordinate and plane, then the
  fixed-order ordinate sums. The steady sweeps were already one launch (an
  atomic-add kernel, no longer the default). The transient sweep, with the
  per-ordinate time source and the angular flux, ran the per-diagonal
  wavefront on the GPU before: ~30-40 launches per anti-diagonal. Nothing
  crosses the host link during a sweep. The angular flux is bit-identical to
  the per-diagonal sweep, and phi and the currents differ only in summation
  order, so they are now deterministic (the atomic kernel's sums were not).
  The CPU (NumPy) path is unchanged. `GARNET_FUSED=0`, or
  `CartesianPlanes.WAVEFRONT_ENGINE = "atomic"`, restores the old GPU paths
  (the atomic kernel for steady sweeps, the per-diagonal sweep for transient
  ones). GH200 timings are pending.
- **One CMFD coarsening option on the S_N engines, Wielandt whenever
  coarsened.** `cmfd_coarsening = b` drives both the steady coarse CMFD and
  the transient coarse step CMFD on the triangular engine (and now on the
  Cartesian one). `TriSNTransportSolver(cmfd_aggregate=b)`, which set the
  transient step's blocks alone, is deprecated: it warns and still sets the
  transient step's blocks alone (the steady CMFD stays per triangle,
  `cmfd_steady_coarse` False), so old scripts keep their steady cost
  (`cmfd_coarsening = 2` instead: same k; HP-MR 2-D assembly: 28 steady
  outers against 10 per cell). With
  `cmfd_coarsening > 1` the coarse CMFD takes its own Wielandt-shifted
  eigensolve whatever `cmfd_eigen` says; `cmfd_eigen="power"` (the
  triangular default) with coarsening raised a ValueError before, on
  `TriSNTransportSolver` and the 2D/1D solvers. Coarsening still needs
  `outer_acceleration="cmfd"` and stays forward-only. The triangular
  transient coarse step now assembles its operator through the shared
  `CoarseMeshCMFD` (face coupling over d = (V_A + V_B) / (2 S_AB) instead of
  the aggregate-centroid distance): same fixed point, the same sweeps per
  step on the HP-MR 2-D assembly (b = 2 and 4).
- **The S_N step finishes on the transport flux once the coarse flux stops
  helping.** When the change test passes and the amplitude error has stopped
  falling, the step CMFD hands back the fission source alone. The coarse
  flux reproduces the transport balance only to the round-off of the drift
  fit, and as the iterate that bias reached the amplitude test magnified by
  W / Fx: a 2-group Cartesian step at `tol_step=1e-10` (W / Fx = 129) sat at
  an amplitude error of 8e-10 for 200 sweeps. The GMRES coarse solution is
  also rescaled to the coarse whole-core balance (a round-off-sized factor),
  as the former fission-source fixed point enforced with its own amplitude
  test: bl20 at `tol_step=1e-11` stopped at 1.9e-11 against 1e-11 without it.

- **SP_N/SDP_N transients rebalance every step by default** (`rebalance=None`),
  with or without moving fuel; `rebalance=False` turns the rebalance off.
  Before, the default rebalanced a moving precursor field only, as diffusion
  does, and the 11-group HP-MR SP3/SDP3 drum transients and the coupled SP3
  stepper stopped at 200 sweeps a step (dt 10 ms, amplitude error 5e-5 and
  2e-4 against about 3.8e-7). Rebalanced, they converge in 25-54 sweeps a
  step. On small 2- and 3-group absorption steps the default takes 1.5-4.5
  times fewer sweeps, at a smaller error; a 2-layer prism core takes about
  as many. Sometimes the rebalance does not apply: after a sweep with
  Fx - W(delta) <= 0 (a prompt-supercritical step), or with the factor at its
  clamp three sweeps in a row (`FALLBACK_CLAMPS`). With `anderson_depth > 1`
  (the default 5), the step then falls back to the plain Anderson step for
  the rest of that step, whether the rebalance is on by default or by
  `rebalance=True`. Anderson over the clamped iterates had stalled there
  (+1.3 $ at backward Euler 10 ms: amplitude error 0.16 after 400 sweeps).
  With the fallback the step converges to the plain step's answer (60 sweeps
  over four steps, against 81). `rebalance_fallbacks` counts these steps.
  With `anderson_depth=1` (plain Picard), the rebalance stays on and the
  step issues one `RuntimeWarning` naming the step time, the trigger and the
  remedy (a smaller dt, or `anderson_depth > 1`). The S_N and 2D/1D steppers
  have no fallback.

- Capability registry: `TriReactor-3d` / `sn` / `gpu` is `yes` (was
  `partial`: prism S_N transients raised on the GPU), and the
  `anisotropic_transient` reason of triangular S_N names the CPU route
  (`SN(engine="levels")`) instead of calling the levels engine 2-D only.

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
  (since removed, below) with the same boundary to the solver tolerance, on
  r-z models too.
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
  on `TransientSPNSolver`/`TransientSDPNSolver.solve`, their steppers and
  `transient(method=...)`. With one pass per sweep an 11-group HP-MR SP1
  step did not converge in 4000 sweeps; with the HP-MR settings of the
  diffusion step (`rebalance=True, anderson_depth=1`) SP1 takes the
  diffusion step's sweeps. Results with upscatter change within
  the step tolerance. The quasi-static SP_N/SDP_N corrector takes the
  diffusion corrector's settings beyond two groups, and `iqs_kwargs` passes
  `scatter_subsweeps` and `rebalance` to it.
- **One exception class for every refusal, `garnet.Unsupported`:** a
  combination the code does not run (a registry `"no"` cell, or an option
  combination outside the registry) raises `garnet.Unsupported`, a
  `NotImplementedError` that also subclasses `ValueError` and `TypeError`;
  `.cell` is the registry cell (None outside the registry). Refusals that
  raised `ValueError` or `TypeError` before (an unaccepted `method=`,
  `state_at=` or `transport=` keyword, a boundary law a transport method
  does not take, a non-diffusion solve of an SPH-corrected model, for
  instance) still match
  `except ValueError` / `except TypeError`, and `except garnet.Unsupported`
  (or `NotImplementedError`) now catches all of them. Invalid input values
  still raise a plain `ValueError` or `TypeError`
  ([docs/model_api.md](docs/model_api.md#refusals-garnetunsupported)).
- **Refusal messages are the registry's reasons,** followed by the docs
  section to read (`(see docs/...)`). Some no longer repeat the caller's
  values (the method name passed, the per-face laws given). Tests and
  scripts that match the old text (`pytest.raises(..., match=...)`) must
  match the new one.
- **`MeshModel` refuses through methods:** `stepper`, `configure_thermal`,
  `coupled_steady`, `coupled_transient`, `reactivity_worth`, `sph` and
  `noise` exist on `MeshModel` and raise `Unsupported` (they raised
  `AttributeError`), so `hasattr(mesh_model, "stepper")` is now True: ask
  `garnet.capability(model, "diffusion", "stepper").supported`, or test
  `isinstance(model, garnet.MeshModel)`. `steady(transport=)` and
  `transient(method=, transport=, state_at=)` take the other models'
  keywords: a method other than `"diffusion"`, `transport` settings and
  `state_at` raise `Unsupported` (the keywords themselves were a `TypeError`
  "unexpected keyword"), as does a per-face `set_boundary`.
- `coupled_steady(method=)` and `coupled_transient(method=)` take
  `method="diffusion"`; another method raises `Unsupported` (thermal
  coupling is diffusion only).
- **The theta-method, Crank-Nicolson included, takes any step widths for
  every method:** width lists, host cut-backs and off-grid `event_times` run
  (diffusion refused them: `ValueError` "carries F^n of its width",
  `NotImplementedError` "BDF and FTM only", and `TransientSolver.solve`
  refused the theta-method with events). The carried half step is rescaled;
  Crank-Nicolson stays second order on alternating widths. Events on the
  `k*dt` grid keep a scalar `dt`.
- **S_N and 2D/1D steppers take a width change under every scheme** (only
  backward Euler did): host cut-backs, rollback retries and preCICE
  remainder sub-steps run under BDF2 and Crank-Nicolson. A constant-width
  march is bit-identical (the exact BDF table while the widths are equal,
  the variable-width formula after a change); `variable_dt=True` only
  forces the formula on every step. A checkpoint saved before this change
  restores, but refuses a later width change (`ValueError`). Crank-Nicolson
  states, checkpoints included, hold one more angular-flux-sized field.
- **`on_step` sees accepted steps only:** S_N, 2D/1D and SP_N/SDP_N
  transients and steppers no longer call it at t = 0 (diffusion never did);
  a host that took the initial state from that call reads it from
  `result()` or from the stepper after `initialize()`. S_N and 2D/1D pass
  private copies of the scalar flux (they passed the march's own arrays,
  its BDF history: a callback editing them made the next Cartesian step
  diverge), in the grid layout: (nx, ny, 1) per group on 2-D Cartesian S_N,
  which passed (nx, ny).
- **A graded start is for BDF3 and BDF4 only:** `startup="graded"` with
  BDF1 or BDF2 raises (it was ignored), and `"sn-2d1d"` refuses a graded
  start under adaptive control, as the other methods do (it ignored it).
- **`TriReactor` boundaries:** `bc` defaults to None (reflective z faces,
  in-plane faces following `mask_bc`). A non-periodic in-plane `bc` entry
  that differs from `mask_bc` raises: it was ignored, since `mask_bc`
  applies to every exposed in-plane face; unknown boundary names raise.
  A script passing `bc="reflective"` with `mask_bc="vacuum"` (as
  `HpmrProblem.bc` with `mask_bc`) gives `bc=(mask_bc, mask_bc, z)`, or
  omits `bc` and sets the z faces with `set_boundary(z=...)`.
  `set_boundary(spec)` updates `bc`'s in-plane entries with `mask_bc`;
  `HexLattice` validates its axial boundary; `HpmrProblem.to_model()`
  passes `bc=(mask_bc, mask_bc, z)`.
- **`SDPNEigenSolver(symmetrize=True)` and
  `TransientSDPNSolver(symmetrize=True)`** where the coupled Marshak vacuum
  applies raise unless `marshak_vacuum=False` is also given (they switched
  silently to the per-moment Robin term: -315 pcm on a 24 cm two-group SDP2
  core). Pass `marshak_vacuum=False` to keep the old result.
- **Hybrid S_N/diffusion:** a transport region on a reflective or albedo
  domain face (Cartesian `bc`, triangular `mask_bc`) raises `Unsupported`
  (a `ValueError`); it
  turned that face into vacuum (k 1.1065 Cartesian, 0.8098 triangular,
  instead of 1.2000 on reflective symmetry models). Keep the transport
  region off such faces, or use `"sn"`.
- **Coupled thermal inputs:** coupled transients (full and quasi-static)
  refuse a power-producing cell whose `ThermalMaterial` has
  `heat_capacity=0` (the default, which marched conduction as quasi-steady),
  and every `CouplingContext` refuses `sink_coeff > 0` with
  `sink_temperature <= 0` (the default 0 K). Set both. `ConductionSolver`
  refuses grids other than `Grid`/`TriGrid` (a `MeshGrid` squared the cell
  volume) and an `op_cls` that is not the grid's operator.
- **Analysis helpers refuse what gave wrong numbers:** the flux edits
  (`pin_powers`, `power_at`, `homogenize`, `region_flux`, the SPH
  reference) refuse adjoint results; `reactivity_worth` and
  `effective_kinetics` refuse an unconverged forward or adjoint (an
  unconverged forward gave a worth of the wrong sign) and a pair solved
  with different `solver_kwargs`; `reactivity_worth(exact=True)`,
  `drum_worth`, `critical_angle` and `sph` refuse unconverged solves;
  `drum_worth([])` raises `ValueError`. `sph()` refuses a coarse method
  other than diffusion and a coarse model that blends materials
  (`mix_material`, drum arcs: the absorber would be counted twice).
- **Model-level SPH default:** `sph()` with neither `boundary_regions` nor
  `normalization` runs SPH-DF on a 2-D `TriReactor` whose edge leaks (vacuum
  or albedo; the boundary regions are those owning an exposed face) and
  plain SPH with `normalization="none"` and `k_ref` the reference k
  elsewhere. It was flux-volume SPH: on a two-ring hex lattice with a vacuum
  edge, no correction is -103.0 pcm off, flux-volume SPH +237.3 pcm, the new
  default 0.0000 pcm; on a vacuum-bounded Cartesian quarter core (10x10
  nodes) -136.5 / -74.3 / 0.0000 pcm. `normalization="flux-volume"` keeps
  the old result; `boundary_regions` with `normalization=` or `k_ref=`
  raises. `garnet.sph.sph_correct` keeps flux-volume as its own default.
- **An SPH-corrected model carries its correction:** after SPH-DF,
  `out.model` applies the boundary factors in every diffusion solve
  (steady, transient, stepper, quasi-static, coupled) unless given its own
  `bcf` (`solver_kwargs={"bcf": None}` solves without), so
  `out.model.steady()` reproduces k alone (it was 48 pcm off on the hex
  case above without `solver_kwargs=out.solver_kwargs`, which still works).
  The transients carry the factors as the fifth element of `problem_at`,
  which quasi-static diffusion shapes now take too. A non-diffusion solve
  of a corrected model raises, as do `noise()` after SPH-DF and `sph()` on
  an already corrected model.
- **Unconverged SPH factors:** `SphResult.model` raises `RuntimeError` when
  the factors did not converge (a `RuntimeWarning` is also given);
  `SphResult.best_model` returns the model from the best factors found, for
  diagnosis. The unconverged model was returned without a word.
- **HP-MR data are prepared for diffusion by default:**
  `hpmr_materials_builtin`, `hpmr_endfb8_materials`, `hpmr_endfb8_builtin`,
  `garnet.griffin_xs.volume_homogenize` and `hpmr_sn_homogenization` pass
  every material that carries P1+ moments through `prepare_material` (net
  absorption, then the out-scatter transport correction); the raw library
  data had neither (the library absorption loses the Be (n,2n) gain, and
  D = 1/(3 Sigma_t) with the true total). On the refine-3 2-D core (polar
  absorber, diffusion) k moves from 1.088620 to 1.066088 with the drums in
  and from 1.150950 to 1.145856 out,
  and the worth from 4975 to 6530 pcm (pin-resolved anisotropic S_N P2
  reference: 1.0159931, 1.1126178, 8548 pcm). Pin powers with the drums in
  got worse at refine 4 (the raw data had compensating errors), better with
  them out. The raw data stay available with
  `transport_correction=None, absorption="library"`.
  `volume_homogenize` also blends the moments, takes chi weighted by
  fission production (`chi_from` overrides it) and D harmonically.
  `hpmr_sn_homogenization` runs isotropic S_N on the prepared pins; an
  isotropic solve on true totals with P1 moments is refused
  (`scattering_order >= 1` runs anisotropic S_N on them).
  `hpmr_transient_bench.scale_absorption` keeps the total cross section;
  its `SIGMA_A_SCALE` step is worth +285.6 pcm on the prepared data
  (+324.9 before).
- **HP-MR feedback constants on the prepared data:**
  `FUEL_DENSITY_WORTH_PCM["11-group"]` is 7596 pcm (7500 on the raw data;
  HP-MR coupled runs with expansion feedback on the 11-group data move),
  and `hpmr_tabulated_feedback` quotes a tabulated Doppler coefficient of
  -3.6 pcm/K over 600-1200 K (-4.03 across 600-700 K, -3.37 across
  1000-1200 K; -3.5 on the raw data).
- **`TabulatedFeedback` extrapolates past its table** from the end interval
  (`garnet.feedback.EXTRAPOLATION`): `sigma_a`, `nu_sigma_f`, `sigma_t` and
  1/D linear in sqrt(T), the group transfers linear in T and floored at
  zero; any other sign change raises. It clamped without a word, so on the
  HP-MR Doppler stopped growing above 1200 K, which is non-conservative.
  One `RuntimeWarning` per feedback object says the table was left;
  in-table values are bit-identical. `reference` is checked at construction
  (a 2-node table failed with an `IndexError` at the first hook call); a
  `chi` table is accepted and never read.
- **IAEA-3D rod position:** `build_iaea()` puts the top-reflector rod at
  (4,12), as the benchmark specifies; it sat at (4,11), as in FEMFFUSION's
  input, which `build_iaea(cells_per_node, layout="femffusion")` keeps. k
  moves by at most 0.02 pcm and the power of node (z = 17, (4,11)) by 2-7 %
  (radial powers by at most 0.09 %). Comparisons with FEMFFUSION results
  pass `layout="femffusion"`; the official reference k = 1.02903 (ANL-7416
  Suppl. 2, problem 11-A2) is now in the IAEA V&V record.
- **Planar meshes in a coordinate plane keep their coordinates:** a 2-D
  mesh drawn in the x-z or y-z plane is no longer rotated and recentred (so
  `add_box` selected the wrong cells); its axes are (x, z) or (y, z), and
  `Mesh.plane_frame` records them. An oblique plane keeps the fitted frame;
  x-y and 3-D meshes are unchanged.
- **Install:** SciPy 1.12 or later (`gmres(rtol=)`; with 1.10-1.11 the
  hybrid and several S_N paths failed). The `test` extra also installs
  sympy, for the symbolic re-derivation of the SDP_N coefficient tables;
  their numeric checks, and a tight SDP2 eigenvalue pin, run without it.

### Deprecated (warn now, removed in a later release)

- **`steady(wielandt_shift=, wielandt_mode=, anderson_depth=, cmfd=)`:** pass `eigen=garnet.EigenControl(...)`.
  The solvers' own `solve()` keeps these keywords.
- `build_hpmr2d`, `build_hpmr3d`, `build_hpmr2d_pins`, `build_hpmr3d_pins`,
  `hpmr_locally_refined_problem`, `hpmr_locally_refined_mesh` and
  `hpmr_conforming_problem`: use `garnet.benchmarks.hpmr_core` or `hpmr_problem`, whose
  problems are the same bit for bit. Note the other defaults: the former ones are
  `data="placeholder"` and `absorber="raster"`.
- `phi0=` (S_N solvers) and `flux0=` (Gmsh-mesh diffusion) in `solve()`: use
  `initial_flux=`.
- **The hybrid S_N/diffusion solvers** (`HybridSNDiffusionSolver`,
  `HybridTriSNDiffusionSolver`, `method="hybrid-sn"`): use `method="sn"`. They
  are 2-D and steady only, have no CMFD, and on the HP-MR (refine 6, 2x12, CPU)
  took as long as full S_N (17-19 s against 18 s a solve) with a drum worth of
  2318 pcm against 2656 (diffusion: 2705, below 1 s). `hybrid_mask=` of the
  SP_N/SDP_N solvers is not affected.

### Removed

- **`garnet.sn_2d1d.SN2D1DSolver`** (the CPU 2D/1D prototype, with
  `SN2D1DResult` / `SN2D1DEigenResult`, `garnet._sn_plane`,
  `examples/sn_2d1d_fixed_source.py` and its guide). Use `TriSN2D1DSolver`,
  same equations. Two things go with it: prescribed-source 2D/1D solves and
  periodic radial boundaries. The SCB fixed point is now checked against a
  dense eigenproblem over plane responses
  (tests/verification/test_tri_sn_2d1d.py).

- **`garnet.HexDiffusionEigenSolver`** and `garnet.hex.HexGroupOperator` (one
  cell per hexagon; no model used them). Use a `HexLattice` or a `TriGrid`.
  `HexGrid` and `offset_to_axial` stay.

- **The dedicated two-moment SP3/SDP1 blocks** (deprecated earlier in this
  cycle): `SP3EigenSolver`, `TriSP3EigenSolver`, `TransientSP3Solver`,
  `SDP1EigenSolver`, `TriSDP1EigenSolver` and `TransientSDP1Solver`. Use
  `SP3UEigenSolver`, `TriSP3UEigenSolver`, `TransientSPNSolver(order=1)`,
  `SDP1UEigenSolver`, `TriSDP1UEigenSolver` and
  `TransientSDPNSolver(order=1)`, which a model's `"sp3"` and `"sdp1"`
  already run. They apply the coupled Marshak vacuum by default
  (`marshak_vacuum=False` gives the per-moment Robin term).
- `SP3GroupOperator` (the module `garnet.sp3`), its re-export from
  `garnet.operator`, and `garnet.kernels.sp3_couple`: the order-1
  `garnet.spn.SDPNGroupOperator` is the SP3/SDP1 block.
- `garnet.sph.sph_df_correct`, the shelved joint SPH/discontinuity-factor/
  boundary-coefficient fit, and the fields it set, `SphResult.df` and
  `SphResult.cost`. SPH-DF stays: `garnet.sph.sph_bcf_correct` (which sets
  `SphResult.bcf`) and the model-level `sph(boundary_regions=...)`.
- `garnet.harmonics` (no caller).
- The hybrid S_N/diffusion transient adapter (`HybridSNDiffusionSolver`'s
  `t_*` methods and the attributes only they used, `ss_self` and `st`):
  `TransientSNSolver(engine_cls=HybridSNDiffusionSolver)` now raises
  `Unsupported` at construction, as the model API refused hybrid transients
  already.
- `tests/legacy` and the pytest option `--run-legacy` (`tests/conftest.py`):
  each legacy module had a same-named module in the main suite.

### Fixed

- **Fixed-point SP_N/SDP_N steps with a vacuum boundary converge reliably:** they solve their groups with GMRES by
  default, no longer BiCGStab, whose irregular error spoiled the Anderson mixing. SDP3 on the coarse HP-MR, drums turning, stalled
  from three of four starting states that differ at 1e-9; now 78 to 86 sweeps from each, in less time. An explicit
  `linear_solver="bicgstab"` solves a decade tighter from the first sweep. The default monolithic steps are unchanged.
- **Diffusion, SP_N and SDP_N solves leave nothing outside the core:** the iteration started with ones in every cell
  of the array.
- **`with_materials({"drum_absorber": ...})` on a core with drums** reaches the blended cells on the drums'
  rims, for the drum body, the absorber and the material around the drum, on `TriReactor` and `MeshModel`. They kept the
  former material: 50 % more absorption in the HP-MR's absorber changed k by 0.0 pcm at refine 2. A full list is
  taken as it is, and so is a blend named in the mapping.
- **`refine()` of an SPH-corrected model is refused.** It dropped the boundary factors and kept the corrected
  materials, without a word.
- **`TriReactor.with_materials` keeps the drum rims** (`drum_rims`, `material_slot`), `refine` the lattice pitch.
- **SP_N and SDP_N on a `MeshModel` with vacuum boundaries** took the Robin condition of each moment
  instead of the coupled Marshak one that the guide names and the other models use: k was 0.7 pcm
  low on the 2-D HP-MR at refine 2 and 7 to 10 pcm in 3-D.
- **Diffusion on `conform_drums` meshes** gave far too low a drum worth (HP-MR 5287 pcm, S_N 8779): the
  air around the drums was a short circuit, and thick B4C cells hid their absorber. Corrected
  8620 to 8720 pcm, from 2 absorber rings on.
- **HP-MR against FEMFFUSION in both geometries:** `tools/export_femffusion.py` and
  `tools/assess_garnet_vs_femffusion.py` take `--geometry published` (default) or
  `former` (the report of November 2026), and `export_femffusion.hpmr_core` builds
  GARNET's side for every script. Since 30 December they had mixed the published core
  with the former materials, which failed.
- **HP-MR examples on the published geometry:** `hpmr_bdf_cpu_benchmark.py`,
  `hpmr_adaptive_coupled_benchmark.py` and `hpmr_bulk_insertion.py` raised a
  ValueError about the number of materials. `hpmr_3d.py`, `hpmr_3d_sn.py`,
  `hpmr_bulk_insertion.py` and the 3-D cases of
  `garnet.benchmarks.hpmr_transient_bench` now solve diffusion with the core's
  axial diffusion limits, as the model does, and so does `tools/assess_api_overhead.py`.
- `HexLattice.refine_mesh` with drums that have another material around them
  (`set_drum(outside=)`) took the material numbers of the finer lattice, whose
  drum rims have their own blends: an IndexError, or wrong materials.
- **Wielandt-shifted solves in float32** stop at the rounding level of their
  residual, as the unshifted group solves do. Before, every late outer ran to
  the 200-iteration limit: SP3 on the 3-D HP-MR (845,000 cells, GH200) took
  647 s against 26 s in float64.

- **preCICE examples of the HP-MR:** the power limit is 1e-8 (was 1e-10, below
  what the eigenvalue solve repeats): on the published geometry the coupling ran
  on to its 200 iterations and the test hung on an unread pipe. The
  temperature limit (1e-10) still decides when to stop.

- **S_N on optically very thick cells:** where the CMFD stalls and is switched
  off, or without a CMFD on triangles and meshes, the mixing of the outers no
  longer ends for good after a few overshoots. 6 x 6 cells of tau = 20,
  c = 0.3: 213 outers (259 with `cmfd_coarsening=4`) instead of more than
  4000; tau = 100, c = 0.5: 501. Where the mixing of several outers asks for
  excessive coefficients (two slow modes) it uses the oldest and the latest
  one instead of none.
- Triangular S_N on large prism meshes with few cells per layer: when
  `cmfd_coarsening="auto"` finds no block size, the CMFD per cell is solved with
  the Wielandt shift (`cmfd_wielandt`) instead of one host factorization per
  group and outer. HP-MR at refine 4 with 40 layers had not finished its first
  outer after 16 minutes on a GH200.
- `axial_diffusion_limit` (cm) of the 2D/1D solvers, off by default: the largest
  axial diffusion coefficient, for columns of near-void, where diffusion along z
  leaks far too much. Free streaming in a channel of width d has about d / 3. On
  a small core with a 10 cm air channel 2D/1D is 4225 pcm below 3-D S_N without
  it and 917 pcm above with d / 3. A value per
  cell and group is allowed; `hpmr_axial_diffusion_limit(problem)` gives the
  published HP-MR's (every `absorber`), 8.9 cm in the central cell and 0.7 cm in the gaps around the drums
  (there not below the drum body's own coefficient). `to_model()` of the
  published 3-D HP-MR sets it: 2D/1D on that core uses it unless
  `solver_kwargs` gives another `axial_diffusion_limit` (None: no limit).
- `axial_diffusion_limit` of diffusion, SP_N and SDP_N, steady, transient,
  quasi-static and coupled, on triangular prisms and 3-D meshes; the default on
  the published 3-D HP-MR, as for 2D/1D. There k of these methods changes by
  about +2500 pcm and now approaches 3-D S_N under refinement (diffusion at
  refine 20: -50 pcm, without the limit -3400 pcm). The noise solver refuses a
  core with a limit. Solves that did not need it take the same outers; HP-MR 2-D without
  the CMFD 39 instead of 74 (tests/verification/test_eigen_driver.py).

- **Long SP_N/SDP_N fixed-point steps with BiCGStab** (SDP_N with a vacuum
  boundary) no longer stall just above the step tolerance: after 50 sweeps
  the group solves are a decade tighter. SDP3 on the coarse HP-MR, drums
  turning: 102 and 61 sweeps, where the second step did not converge. Shorter
  steps are unchanged. An SP_N/SDP_N step that runs out of sweeps now names
  `step_solver="monolithic"` in its error.

- **2D/1D `axial_coupling="lagged"` on triangles:** with the corner form of SCB
  (the default) it diverged on thin layers (2.5 cm on a small leaky core); with
  `inner="krylov"`, in either form, the axial leakage was counted twice and a
  wrong k was returned as converged (0.275 for 0.367). Both now give the k of
  the implicit coupling, the default, which was never affected. With the
  corner form `inner="si"` is refused
  (tests/verification/test_tri_2d1d_corner_form.py).

- **Monolithic diffusion steps that run out of GMRES iterations** raise
  `StepNotConverged` like every other step, so an adaptive march retries them
  narrower. They raised a plain `RuntimeError`, which ended the run.
- **Adaptive FTM on triangular cores with SP_N and SDP_N** stopped with
  "adaptive FTM error ... exceeds one at min_dt": the round-off flux outside
  the core counted in the error (tests/verification/test_spn_ftm.py).
- **Corner SCB time steps without a step CMFD** (the LU engine, moving fuel)
  iterate on the fission source per triangle corner: half the sweeps, the same
  result. Steps could stop at `max_sweeps`.
- **S_N and 2D/1D steps with moving fuel** give up the whole-core rebalance for a
  step it does not apply to, as SP_N does (26 sweeps instead of 52 after a
  strong insertion with the step scheme), unless `rebalance=True` asks for it.

- **FTM2 was first order after an event:** its derivative and precursor
  production were taken from the cross sections before the jump. They are now
  taken just after it (diffusion and SP_N/SDP_N). Results of `"ftm2"` with
  `event_times` or `bdf_restart_times` at a jump change; a restart on a smooth
  path does not matter.

- **Cartesian S_N with a few negative fluxes lost its CMFD:** one undefined
  per-cell drift (diamond difference on coarse reflector cells) rejected every
  CMFD step. The solve or time step now goes on with blocks of 3 x 3 cells,
  doubled if needed: C5G7 2-D with 1 or 3 cells per pin takes 11 and 8 outers
  instead of 51 and 44, and a 50 ms C5G7-TD step at 1 cell per pin converges in
  8 sweeps where it did not in 100. Same converged answer
  (tests/verification/test_cartesian_cmfd_coarsening.py).
- **Cartesian S_N, CMFD blocks at the edge:** where a negative flux makes the
  CMFD go on with blocks of 3 x 3 cells or more, a narrow strip left at the
  edge of the core now joins its neighbours. C5G7 cut to 49 x 49 pins: 14
  outers instead of 72, same k
  (tests/verification/test_cartesian_cmfd_coarsening.py).
- **Mesh SP_N/SDP_N did not converge with very thin cells** (SP5 and SDP_N on
  the HP-MR with 48 rings in the B4C arc: "GMRES failed to converge"). 2-D
  meshes now use a sparse LU as preconditioner, `block_preconditioner="auto"`
  ("jacobi" restores the former one): SP3 with 6 rings and 2 groups takes 44 inner
  iterations instead of 1146, 5 s instead of 40 s, same k
  ([docs](docs/mesh_solvers.md#limits), tests/verification/test_mesh_block_lu.py).
- **2D/1D with the nodal axial solver could stop with "Singular matrix"**
  (C5G7-3D, 2 cells per pin, 8 azimuths): a negative flux made the axial drift
  about 1e295. Such a face now keeps the two-point current. The CMFD, rejected
  on every outer there, goes on with blocks of cells, enlarged until they
  average the negative fluxes out (`cmfd_coarsening` "auto" or 1). GMRES names
  non-finite input instead of a singular matrix
  (tests/verification/test_axial_nodal.py).
- **2-D mesh assembly far from the origin:** areas and centroids lost digits
  (relative 2e-8 at 1e4 cm). `assemble_mesh` and `assemble_mesh_3d` also work on
  arrays now, 6 to 18 times faster, with the same faces in the same order
  (tests/verification/test_mesh_assembly.py).

- **Per-face discontinuity factors on triangles:** `TriDiffusionEigenSolver(df=)`
  with the output of `face_df_from_pairs` stopped with a shape error.

- **S_N steps with the step CMFD could stop early:** up to 13 `tol_step` off
  in power on a small prism core. A step now also waits for its coarse
  correction to fall below 5 `tol_step` (2.1 `tol_step` off there), up to
  three more sweeps on a step
  (tests/verification/test_step_cmfd_acceptance.py).

- **2D/1D nodal transients depended on the iteration path:** the whole-core
  rebalance of every sweep also multiplied the lagged source moments of the
  axial nodal closure, so the power moved by up to 7e-4 between runs with and
  without the rebalance (cores with a 9 % and an 11 % power rise), at any
  `tol_step`. The moments now keep the amplitude of their last refit and are
  rescaled at the next one. The default runs moved by 5e-6 there.

- **Takeda 2D/1D report and docs: recorded timings, corrected MPACT
  comparison.**
  - The GARNET times set against MPACT are now recorded quarter-core
    Cartesian nodal runs: GH200 job 1397684, the median of 3 warm solves,
    stored in `vv/validation/takeda-2d1d-mpact/data/cartesian_2d1d/`. On
    MPACT's domain they give −749.5 pcm in 1.93 s (1.25 cm) and −733.2 pcm
    in 6.44 s (0.625 cm), SP3.
  - They replace the unrecorded 7.3 / 8.8 s, which were single cold
    full-core runs on uncommitted code.
  - The report now says that the times are context, not a speedup claim:
    the hardware differs, and MPACT's timing scope and tolerances are not
    stated.
  - Removed the "46 processor-minutes", the "number of layers separates
    the codes" conclusion and the outer-iteration comparison.
  - Corrected the mesh-converged comparison: the computed Cartesian limit
    is −727.7 / −1228.8 pcm, 8–9 pcm above MPACT, and the triangle
    extrapolation was 21 / 29 pcm low.
  - Updated the triangular n = 10 times to 21–24 s (case 2) and 36–39 s
    with 12 outers (case 1), warm.

- **The Cartesian S_N step CMFD accelerates cores with upscatter.** Its
  `t_cmfd_factor` returned a bare LU back-solve, so the step took the fixed
  point on the fission source, which stalls near criticality: on a 7-group
  core with upscatter every coarse step stalled and the step ran as with
  `step_acceleration="none"` (C5G7 UO2 in water, a 2 ms step: 103 sweeps,
  352 without CMFD). It now returns a `CoarseGroupFactor` (back-solve and
  matrix, moved to `garnet._coarse_cmfd`; `garnet.tri_sn.CoarseGroupFactor`
  still imports) as the triangular engine does: one GMRES solve of the
  coupled multigroup coarse step, the coarse flux taken as the iterate, 6
  sweeps, the same power. An undefined drift now returns None (an
  "undefined" event) instead of a NaN back-solve (a "negative" event). On
  C5G7-TD at one cell per pin the per-cell step CMFD stays rejected: the
  reflector's fast-group fluxes are negative (S2x4), see
  `cmfd_coarsening` above.
- **`TransientSDP3Solver` refuses a conflicting `order=`.** The class is
  fixed at order 3, but it dropped an `order` argument silently, so
  `TransientSDP3Solver(..., order=1)` ran SDP3 where SDP1 was asked for. Any
  order other than 3 now raises ValueError (pointing to
  `TransientSDPNSolver(order=...)`); `order=3` is accepted. `Model.transient`
  builds `TransientSDPNSolver` with the method's order and was not affected.
  The other fixed-order classes (the steady SP_N/SDP_N subclasses, Cartesian,
  tri and mesh) already raised TypeError on `order=`.
- **Cartesian 2D/1D keeps a negative self-scatter on a mixed cell only by the
  tri S_N rule** (`CartSN2D1DSolver`). The within-group scatter (total minus
  removal) is kept below zero only where the cell material has an explicit
  total and so does its mix partner (or the cell has no partner, or weight
  0); elsewhere it is clipped at 0, as in `TriSNSolver`. Before, only the
  cell's own material was checked, so a cell with an explicit total mixed
  with a partner whose total is 1/(3D) kept a negative value that tri S_N
  clips. Sigma_t and the removal were already the volume blend. Only data
  that mix explicit and 1/(3D) totals with a negative blended self-scatter
  change; the Cartesian benchmarks (C5G7, C5G7-TD, Takeda, Langenbuch) give
  every material an explicit total and do not move.
- **Tri S_N treats a no-partner cell as pure whatever its mix weight**
  (`TriSNTransportSolver`). The self-scatter keep rule clipped the sentinel
  `mix_material = -1` to material 0 and checked material 0's total unless
  the weight was 0. So a pure cell with a nonzero weight next to the
  sentinel had its negative self-scatter clipped when material 0's total is
  1/(3D), although the volume blend ignores the sentinel. A negative index
  now counts as no partner, as in the blend and in Cartesian 2D/1D. Mix
  arrays built by the benchmarks give the sentinel weight 0, so they do not
  move.
- **`garnet.blend.blend_materials` documents the mixed-cell rule it cannot
  carry.** A per-cell blend always has an explicit total, so in a transport
  solver it keeps a negative self-scatter that the mixed cell clips when one
  constituent's total is 1/(3D). Either way out of that (dropping the total,
  or raising sigma_a) would change Sigma_t or the diffusion removal, so the
  blend is unchanged. Its consumers (`per_cell_blended_materials`,
  `UnstructuredDiffusionSolver`) are diffusion solvers and agree with the
  mix exactly; a test pins both facts.
- **AMG hierarchies are reproducible and leave the global RNG alone.** pyamg
  draws from NumPy's global generator while it builds a smoothed-aggregation
  hierarchy (the start vector of its spectral-radius estimate), so the
  2D/1D `cmfd_precond="amg"` V-cycle (`garnet._cmfd_2d1d.StackedCMFD`) and
  the tri S_N / Cartesian-plane `cmfd_solver="mg"` CMFD solve changed in
  the last bits with whatever the caller drew before, and moved the
  caller's random stream. Both now build through
  `garnet.linalg.seeded_sa_solver`, which seeds the generator to a fixed
  value for the build and restores the caller's state afterwards (also
  when the build raises). Results on these paths move in the last bits once,
  to the seeded hierarchy.
- **A transport step with no positive solution is refused** (SP_N/SDP_N, S_N
  and 2D/1D: `garnet._step_kernel.FixedPointDriver`). Such a step's fixed
  point converges to a non-positive total fission source, and the step now
  raises `StepNotConverged` (the adaptive march retries it narrower). Before,
  the stepper returned it: +2.55 $ on an 8x8 2-group core at backward Euler
  10 ms gave P = -2.70, 1.90, -3.79, 3.25. That is the solution of the step
  equations: it is the same to 1e-6 at `tol_step` 1e-11. Backward Euler
  amplifies a prompt-supercritical step by 1 / (1 - alpha dt), which is
  negative once alpha dt > 1. At 5 ms the same march gives 16.8, 182 and
  1906.

- **A diffusion step with no positive solution is refused** too
  (`TransientSolver`'s march, so `Model.transient` and the diffusion
  stepper): with the fixed point and with `step_solver="monolithic"`, a step
  whose end-of-step fission source is not positive or not finite raises
  `StepNotConverged`, with the transport steppers' message. Adaptive BDF
  retries it narrower; adaptive FTM already rejected such a trial. Before,
  the same 10 ms backward-Euler step returned P = -2.714, 1.93, -3.84, 3.33.
  The monolithic solve gives the same to 1e-6, so this is the linear BE
  system's own solution. theta 0.75 (-5.36) and BDF2's first step are
  refused too. Crank-Nicolson stays positive (16.4, 332, ...).

- **S_N and 2D/1D `at=` returning two arrays on a mixed core** run with the
  model's volume mix (drum absorbers, `Model.from_grid(mix_material=)`), as
  diffusion and SP_N/SDP_N do; they ran the core without it, silently (on a
  small drum lattice k0 0.51800 instead of 0.51152 for S_N, 0.38364 instead
  of 0.37964 for 2D/1D). The model's initial-state checks and the result's
  `steady_problem` take the mix too.
- **S_N and 2D/1D take a five-entry `at=` with `bcf=None`** (the
  four-entry problem; it raised `ValueError`); a boundary-factor field there
  raises `garnet.Unsupported` ("the S_N transients have no
  boundary-condition factors"), as SP_N/SDP_N.
- **The SP_N/SDP_N within-step fixed point has the S_N steppers'
  safeguards:** the SP_N, S_N and 2D/1D steps run one shared fixed point
  (`garnet._step_kernel.FixedPointDriver`), with S_N's constants. Anderson's
  history restarts when a sweep's source change exceeds 1.5 times the
  previous one; with `anderson_depth=1` a Picard 2-cycle switches the step
  to Anderson over two pairs and an overshooting rebalance is relaxed
  (`CYCLE_SWEEPS`, `REFLECT_RATIO`, now on every transport stepper). With
  the upscattering-library settings `rebalance=True, anderson_depth=1`, SP3
  on a small leaky prism core at backward Euler 1.25 ms converges in 9-13
  sweeps a step, where it raised `StepNotConverged`; SP1 there at 2.5 ms
  takes 89 sweeps over 8 steps instead of 322, SP3 on the 2-D lattice 179
  instead of 640 over 16 steps (power within 5e-7). Marches with growing
  sweeps take another path to the same fixed point: on a super-prompt-critical
  +2 % step (8x8 core, dt 10 ms) SP3 and SDP3 restart 4 times and take 37 %
  and 41 % more sweeps, the power within each run's own error against a
  tight reference. Every other Anderson (depth 5) march is bit-identical.
  Each method keeps its rebalance default with moving fuel (SP_N/SDP_N: on
  only when `rebalance` is None; S_N and 2D/1D: always) and its BDF width
  preparation.
- **Per-family delayed spectra in the S_N and 2D/1D transients:** a
  `Kinetics` with one `chi_delayed` per precursor family runs in
  `TransientSNSolver`, `TransientSN2D1DSolver`, their steppers and
  `transient(method="sn" / "sn-2d1d")` (it was refused); the elimination
  weights, the delayed source, the start-up rates, the theta-method
  re-seed and the S_N quasi-static corrector project each family with its
  own spectrum. Shared-spectrum and no-spectrum runs are bit-identical.
  Five capability cells move to "yes".
- **float32 transients with per-family delayed spectra** keep the projected
  delayed sources in float32: the per-family projection weighed each family
  by a NumPy float64 scalar, which promotes float32 arrays under NumPy 2 (the
  shared-spectrum branch already took a float). A float32 SP_N/SDP_N march
  now forms its elimination weights in float32 (power moves at the float32
  noise level, 9e-6 on a small core); float64 runs and the float32
  diffusion march are unchanged.
- **S_N and 2D/1D transients refuse float32** with `garnet.Unsupported`:
  `TransientSNSolver(dtype=np.float32)` (also reached through the model's
  `solver_kwargs={"dtype": ...}`) stored the dtype and marched in float64,
  since the S_N engines take no dtype; the 2D/1D transient handed it to its
  engine. An explicit float64 is still accepted by both.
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
  ("vacuum core edge only"). Hybrid and 2D/1D refuse a periodic lattice with
  a message naming the methods that take one (`"sn"`, diffusion, SP_N/SDP_N).
- `TriReactor.set_boundary(z=(bottom, top))` takes the pair its docstring
  promises; it raised.
- Inputs a transient cannot honour are refused where they are given:
  - the 2D/1D transient refuses per-material kinetics, as
    `TransientSNSolver` does (it failed with a NumPy conversion error; a
    per-family `chi_delayed` runs since, below);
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
- **Fixed-step marches end their steps exactly on events:** the step end
  that matches an `event_times`, `bdf_restart_times` or step-alignment time
  is set to it exactly, and an explicit or graded schedule ends exactly on
  `t_end` (a scalar `dt` keeps its multiples of `dt`), for every method; the
  S_N, 2D/1D and SP_N/SDP_N steppers take the exact end
  (`exact_targets`, `advance(dt, to=)`), as the diffusion march did. Sums
  of widths missed an event by the last bit (3 x 0.1 > 0.3), so the step
  meant to end on it read the state after the event: BDF2 fell to first
  order (error 1.1e-2 against 4.5e-5). The widths are unchanged; runs whose
  `problem_at` changes at an overshot event move. A custom stepper without
  `to=` that misses an event raises `RuntimeError`.
- **A graded start with `event_times`** runs for every method, regraded
  after each event; it raised "needs a scalar dt".
- **Adaptive BDF retries a step that does not converge:** a trial whose
  within-step fixed point or implicit feedback loop runs out of iterations
  raises `garnet.transient.StepNotConverged` (a `RuntimeError`), which the
  adaptive march catches: it restores the stepper, records the trial as a
  rejection with error inf and retries at half the width (the following
  widths capped, the cap growing by 2^(1/8) per accepted step), raising at
  `min_dt` or `max_rejections`. It aborted the whole run. The `rejected_*`
  counts include such trials.
- Adaptive BDF with automatic order runs for S_N and 2D/1D on every
  geometry; it crashed (the order selection was enabled before
  `initialize()`).
- `TimeControl(scheme="theta")` without a weight raises an error naming
  `TimeControl(scheme="theta", weight=w)`, and with weight 1 is backward
  Euler; both raised "unknown time_scheme". The transport steppers accept
  `startup="uniform"`, the default, which they refused.
- Quasi-static results and their steady state carry the method solved
  (SP_N/SDP_N and S_N runs reported `"diffusion"`); a list of widths raises
  `Unsupported` before the march instead of failing on `float(dt)`.
- **2D/1D and S_N steps that did not converge:** on small leaky prism cores
  the within-step Picard iteration fell into a 2-cycle (dt <= 1.25 ms) or
  into a slowly contracting oscillation of the whole-core rebalance, and
  steps ended in `StepNotConverged` after 200 sweeps (backward Euler at
  `tol_step` 1e-7 to 1e-9, Crank-Nicolson, BDF3 at the default tolerance)
  or took 86-183 sweeps. A step now switches to Anderson mixing after
  `CYCLE_SWEEPS = 3` sweeps that reverse without contracting (counted in
  `cycle_switches`), and relaxes the rebalance when its correction
  overshoots (`REFLECT_RATIO = -0.5`, counted in `rebalance_relaxations`):
  those steps take 10-17 sweeps. Marches that need neither are
  bit-identical.
- `garnet.time_march.AdaptiveWindowStepper.exact_targets` is False: it
  forwarded the inner stepper's True, so `march()` would have called
  `advance(dt, to=)` on a window, which takes no `to` (a `TypeError`).
- **float32 GMRES/FGMRES:** within-group solves ask for no less than their
  rounding level (eps x ||diag(A) x0|| / ||b||) instead of a fixed 1e-10,
  which GMRES then failed on its true residual: every float32 SDP_N solve
  with the default coupled Marshak vacuum, r-z `"sdp1"`, Cartesian ADF and
  non-orthogonal meshes. float32 k is within 0.1-0.3 pcm of float64; float64,
  CG and BiCGStab are unchanged.
- **Plain power iteration:** before its fourth outer it takes the dominance
  ratio at its cap (0.999) rather than 0, so a warm start no longer stops on
  its first small steps (one-group slab: 2 outers and 23x `tol_source`
  before, 255 outers and 1x now). Outer counts of warm-started solves (the
  IQS adjoint refresh, transient eigen restarts) move.
- **S_N within-group scattering:** Cartesian S_N keeps a negative
  within-group scatter when the material gives an explicit total, as
  triangular S_N and 2D/1D do (it clipped it at 0: transport-corrected data
  gave k = 1.8 against 1.5 analytic); sphere S_N takes the within-group term
  as `sigma_t` minus removal, not the `sigma_s` diagonal (diffusion-convention
  materials gave k 10x too low). k on such data moves.
- **Cartesian S_N CMFD on optically thick cells:** an undefined drift, a
  non-finite matrix or a failed factorization skips the CMFD update for that
  outer (counted in `cmfd_undefined_drift`), and CMFD is switched off after
  `CMFD_STALL = 5` accelerated outers without a new smallest change
  (`cmfd_switched_off`); those outers use Anderson mixing, unless the outer
  iteration is plain `"power"`. It failed with "Factor is exactly singular"
  or did not converge (3x3 cells at tau 20, c 0.3: now 39 outers; 10x10 at
  tau 10, c 0.9: 70). A 6x6 case at tau 100, c 0.5 still does not converge
  in 300 outers.
- **SP_N/SDP_N transients, quasi-static runs and steppers on drum cores:** a
  volume-mixed model (every `HexLattice` with drums, a `Model.from_grid`
  with `mix_material`) runs them; they refused the mix. A two-array `at(t)`
  on a mixed model gets the model's mix, as diffusion does, and a `bcf` in
  an SP_N/SDP_N `problem_at` raises (it was dropped).
- `CylindricalModel.add_box` clears the volume mix of the cells it paints,
  as `Model.add_box` does. Kinetics set before `fill()` are checked against
  the materials' group count there.
- `MeshModel`'s `nonorthogonal_correction` (in `solver_kwargs`) reaches the
  adjoint and the transient, which raised `TypeError`; the adjoint runs GMRES
  where the corrected operator is nonsymmetric.
- `TransientSolver` refuses the steady-only options `bcf`, `face_df` and
  `boundary_df` at construction (`Unsupported`; for `bcf` the message names
  the fifth element of `problem_at`; unit factors pass), where it raised
  `TypeError` "unexpected keyword".
- **Worth, kinetics, SPH-DF and noise use the solve's options:**
  `reactivity_worth` (reference, perturbed, omitted-adjoint and exact
  solves), `effective_kinetics`, the SPH-DF reference currents and `noise`
  rebuild their operators with the result's `solver_kwargs` (`bcf`, `df`,
  `adf`, `xs_update`, ...). They dropped them: a null perturbation read
  -1479.6 pcm on a hex lattice with `bcf` and +9103.3 pcm on a Cartesian
  core with ADF (now 2e-6 pcm), and the SPH-DF reference currents under
  `bcf` were 1.28-1.50x too large.
- `sph()` runs on `HexLattice` and `TriReactor` models (it failed on the
  void outside the lattice: "regions [0] have no active cell");
  `reactivity_worth` works on periodic lattices; `drum_worth` takes any
  iterable of angles (a generator gave `angles=[]`).
- **Coupled power edits follow the feedback:** the quasi-static coupled
  power shape applies the feedback's nu-Sigma_f ratio to kappa-Sigma_f (a
  null transient drifted by 0.63 % in power and 3.6 K), and a full coupled
  transient rebuilds kappa-Sigma_f when `problem_at(t)` returns different
  materials, map or mix, so heat deposition follows the controlled state.
  Quasi-static coupled runs with density or tabulated feedback (the HP-MR
  default) move.
- `criticality_search` keeps a sign-changing bracket and bisects where the
  secant would leave it, so a kinked worth curve converges to the root the
  bracket holds; its failure message gives the best k and the bracket.
- `scale_to` and `calibrate` keep every field of the feedback,
  `sph_factors` included (they dropped it).
- **FEMFFUSION reader:** `read_material_xml` refuses a fissile mix without a
  positive `Chi` (every fission neutron was born in group 1) and reads
  `SigF` into `kappa_fission` (`energy_per_fission=`, J by default; it was
  dropped, so power edits were nu-weighted).
- **Non-conforming mesh faces pair within a tolerance:** faces of different
  cells pair when their normals oppose and every vertex lies within 1e-3 of
  the smaller face's size from the other face; they paired only on
  coordinates equal to 7 decimals, and a miss became an internal vacuum face
  (nodes rounded to 1e-4 cm: 1:3 squares rotated by 30 degrees -33,241 pcm,
  now +0.07 pcm; HP-MR drum band at refine 3 -840 pcm, now +0.003 pcm).
  Conforming meshes are bit-identical.
- **`reactivity_worth` with a CPU forward on a GPU machine:** an omitted
  adjoint is solved on the forward's device (it took `device`, "auto" by
  default, so a CPU forward got a GPU adjoint and the worth raised CuPy's
  "Implicit conversion to a NumPy array is not allowed"), and
  `garnet.perturbation.first_order_reactivity` copies results held on
  another device than its solvers explicitly.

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
