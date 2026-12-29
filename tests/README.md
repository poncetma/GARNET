# Test suite layout

The suite has three parts: `verification/` (exact references),
`benchmarks/` (code-to-code and analytic benchmark verification) and
`validation/` (Monte Carlo or experimental references). Every module of the
three directories is listed below, grouped by area, with what it pins down.
The former `legacy/` directory (byte-for-byte copies of pre-API tests, run
only with `--run-legacy`) and that option were removed on 2026-12-16: each
legacy module duplicated a main-suite module of the same name.

Terminology: any comparison with a numerical benchmark (another code, a
published deterministic solution, a closed-form solution, or self-convergence)
is *verification*. *Validation* is reserved for comparison with experimental
data or with extremely high-quality references such as Monte Carlo.

The stored studies behind these tests (data, scripts and PDF reports) are
indexed in [vv/README.md](../vv/README.md).

## Running the tests

```bash
python -m pip install -e '.[test]'      # pytest and sympy
python -m pytest tests -ra              # default selection: slow tests deselected
python -m pytest tests -m slow -ra      # slow tests only
python -m pytest tests -o addopts= -ra  # everything, slow tests included
GARNET_TEST_DEVICE=gpu python -m pytest tests -o addopts= -ra   # on a GPU node
```

- **`slow` marker.** `pyproject.toml` registers `slow` (expensive full-core
  solves) and deselects it by default (`addopts = "-m 'not slow'"`). In the
  tables, `slow` marks a module whose tests are all slow and `slow (part)` one
  with some slow tests.
- **`GARNET_TEST_DEVICE`** (`cpu` by default, or `gpu`). The modules marked
  `device` run their S_N, SP_N/SDP_N, quasi-static and coupled solves on that
  device; the GH200 jobs set `gpu`. The GPU cells of the capability matrix and
  the periodic-lattice GPU checks run only with `gpu`.
- **CUDA tests.** Modules marked `gpu` hold tests that need CuPy and a CUDA
  device and skip without them, whatever `GARNET_TEST_DEVICE` says.
  `test_diffusion_analytic.py` has the converse: one check for CUDA-less
  machines skips when CuPy is installed.
- **sympy** is in the `test` extra (since 2026-12-16). Only the symbolic
  re-derivation of the SDP_N coefficient tables in
  `verification/test_sdpn_derivation.py` needs it, and it is a slow test;
  the module's numpy-only checks (the signature entries of the corrected
  tables, the exact SDP2 tables and a tight SDP2 `k` pin) run in every
  install.
- **Deprecated spellings fail.** `pyproject.toml` turns a DeprecationWarning
  worded "X is deprecated; use Y" into an error, so tests use the canonical
  API; a test that checks an old spelling on purpose uses `pytest.warns`.
- **External inputs** (marked `ext`). These tests skip, naming what is
  missing (`-ra` shows it): a FEMFFUSION checkout (`$FEMFFUSION_DIR`, a
  sibling `FEMFFUSION`, then `~/FEMFFUSION`, located by `_femffusion.py`);
  `pyprecice` (run those in the preCICE environment of
  [docs/coupling.md](../docs/coupling.md#running-it)); `pyamg` (one AMG
  option each in two triangular S_N modules); `GARNET_GENFOAM_NUCLEARDATA`
  (GeN-Foam's Godiva data); `GARNET_SERPENT_ADF_CORE_PROBE` and
  `GARNET_SERPENT_ADF_INVALID_CORE_PROBE` (optional local Serpent results).

## Capability matrix tiers

`verification/test_capability_matrix.py` checks the capability registry
(`garnet/capabilities.py`, whose tables are
[docs/_generated/capabilities.md](../docs/_generated/capabilities.md))
against the code, cell by cell, on the tiny cases of
`verification/_capability_cases.py`: a `yes` cell runs and passes its probe's
sanity checks, a `partial` cell runs its restricted form, and a `no` cell
raises `garnet.Unsupported` carrying the registry's reason, from inside the
package.

| Tier | How to run | What runs |
|---|---|---|
| default | `python -m pytest tests/verification/test_capability_matrix.py` | registry structure; `garnet.capabilities.require`, `refuse`, `capability`, `model_kind`; the generated tables equal `tools/capability_tables.py`'s output; 104 representative cells (one `yes`, one `partial` and one `no` cell per feature, plus the model kinds and methods that choice misses) |
| slow | add `-m slow` | every CPU cell (3,168 of the 3,234) |
| GPU | `-m slow` with `GARNET_TEST_DEVICE=gpu` | the 66 cells of feature `gpu` (skipped otherwise) |

Together with `verification/test_stepper_protocols.py` the default tier gave
182 passed and 7 strict xfails (the known stepper non-conformances) in
3 min 41 s on 2026-12-16; the slow tier gave 3,168 passed in 11 min 20 s.
After a registry change, regenerate the tables with
`python tools/capability_tables.py` (`--check` exits 1 when they are stale).

## `verification/` — is the *mathematics* solved correctly?

Checks against **exact references**: analytic eigenvalues (bare-box buckling,
infinite-medium k∞, the 1D slab limit), discretization *order* (error must
fall 4× per mesh doubling), exact invariants (symmetry planes, reflective ⇒
k = k∞, extruded-2D ⇒ 3D equality), cross-solver equivalence on identical
meshes, spec parsing, and exact file transcription (FEMFFUSION readers).
These tests would fail if the numerics were wrong, regardless of any physics
data. No external data is needed except where marked `ext`.

### Diffusion operators, geometry and boundaries

| File | Pins down | Marks |
|---|---|---|
| `test_diffusion_analytic.py` | Cartesian FV vs exact bare-reactor solutions, 2nd-order convergence | |
| `test_cylindrical.py` | cylindrical (r-z) FV vs the exact bare-cylinder (Bessel-mode) eigenvalue, 2nd-order convergence, inert axis bc | |
| `test_boundary_conditions.py` | bc spec forms; symmetry-plane invariant | |
| `test_neutron_balance.py` | production/k = absorption + leakage for the converged eigenpair, leakage read from the operator | |
| `test_mixing.py` | two-material volume mixing: linear cross-section blend, harmonic diffusion-coefficient blend, degenerate weights | |
| `test_device_default.py` | the S_N engines' `device="auto"` default; CPU-only options keep the CPU | |
| `test_benchmark_refine_argument.py` | `refine=` in the benchmark builders, the former names as warning aliases | |
| `test_prism_quadrature.py` | `n_polar` per hemisphere in 2-D and on prisms: same levels, same k on a z-uniform core, defaults | |
| `test_hex_lattice.py` | `offset_to_axial`: a 7-hex cluster keeps its six neighbours | |
| `test_tri_boundaries.py` | unmasked triangular outer edges take `bc`; axial active/inactive faces are mask boundaries; discontinuity-factor adjoint = dense left eigenvector | |
| `test_tri_periodic.py` | periodic triangular lattices (diffusion, SP_N, SDP_N): the wrap faces are interior faces; GPU fused stencil | device |
| `test_tri_prisms.py` | tri-z extrusion: slab limit, order, extruded-2D = 3D | |
| `test_axial_diffusion.py` | independent column matrices, diffusion-operator equivalence, Robin slab convergence, mixed boundaries, conservative axial currents | |
| `test_axial_nodal.py` | the axial nodal (NEM) solver against exact polynomials, the analytic bare slab and Richardson-extrapolated FD diffusion and SP3 columns | |
| `test_drum_absorber.py` | drum absorber area fractions = exact annular-sector areas (lattice and HP-MR builders) | |
| `test_raster_vectorized.py` | the vectorized rasterizer and drum-mix search equal the former scalar loops | |
| `test_hex_lattice_build_cache.py` | `HexLattice.build()` drum-mix pre-filter and raster/mix cache change no array | |
| `test_pin_power_3d.py` | pin powers from 3-D prismatic fluxes: per layer, one layer or axially integrated; bad shapes rejected | |
| `test_cartesian_adf.py` | Cartesian ADF face law vs independently assembled matrices (masks, transpose, currents, traces, factor scaling, invalid input); dense two-group forward/adjoint eigenpairs; ADF kernel-source edits; on a GPU, fused vs unfused vs CPU stencils | gpu |
| `test_adf_slab_reference.py`, `test_dallosso_adf_reference.py` | reference-factor equivalence against analytical heterogeneous one- and two-group slabs | |
| `test_colorset_adf.py` | C5G7 colorset ADF workflow: homogenized isolated assemblies keep k∞; symmetric library factors; node-level reference XS + DF reproduce the fine reference exactly, and inadmissible (negative-trace) nodes are reported | |
| `test_c5g7_3d.py` | the C5G7 3-D extension builder (OpenMOC geometry and configurations; Stimpson et al. 2017 eigenvalues) | |

### SP_N and SDP_N

| File | Pins down | Marks |
|---|---|---|
| `test_sp3_analytic.py` | SP3 vs the exact analytic SP3 eigenvalue | |
| `test_sp3_semianalytic.py` | SP3 and SP_N with P0-P3 scattering anisotropy vs semi-analytic slab, cylinder and sphere solutions (Babcsány & Kis 2020); coupled Marshak vacuum, r-z face weight | |
| `test_sp3_u_form.py` | the U-form SP3 is the models' `"sp3"` (and SDP1 the U-form `"sdp1"`) on Cartesian, r-z and triangular grids; the triangular coupled Marshak face term (SP1 = triangular diffusion, prism column = Cartesian column, periodic band = slab) | |
| `test_tri_sp3.py` | triangular U-form SP3 (`TriSP3UEigenSolver`): k = k∞ on a reflective medium, composition of the angular block and the triangular stencil | |
| `test_sdp1.py` | SDP1 (Carreño et al. 2024) in the U-form: k∞, distinct from SP3 and closer to transport | |
| `test_sdpn_derivation.py` | the SDP_N coefficient tables: numpy-only signature checks, the exact SDP2 tables and an SDP2 `k` pin (every install); a symbolic re-derivation from the slab P_N system | slow (part), sympy |
| `test_sdpn_symmetric.py` | symmetrized SDPN blocks are self-adjoint and leave k unchanged; CG/GMRES/BiCGStab auto-selection, steady and transient; a transient `linear_solver` swap leaves the power history unchanged | |
| `test_sdpn_adjoint.py` | SP3/SPN/SDPN adjoint k and importance vs an independently assembled dense transpose, Cartesian and r-z | |
| `test_spn_marshak.py` | the U-form SP3's coupled Marshak vacuum keeps its block SPD (CG path); Marshak on active-mask faces (embedded box = bare box) | |
| `test_hybrid.py` | hybrid SP_N/diffusion (transport moments only in a masked region): its exact invariants | |

### S_N, 2D/1D and hybrid S_N/diffusion

| File | Pins down | Marks |
|---|---|---|
| `test_sn.py` | 2-D Cartesian S_N: quadrature moments, reflective k∞, the diffusion limit, transport correction bracketed by SP3 | |
| `test_sn_dsa.py` | diffusion synthetic acceleration and the vectorized wavefront sweep leave the solution unchanged | |
| `test_sphere_sn.py` | 1-D spherical S_N against the LA-13511 sphere problems (Sood et al. 1999) | |
| `test_tri_sn.py` | triangular S_N, 2-D and prisms: periodic k∞, step vs SCB, DSA and CMFD acceleration, the levels engine = the LU engine | ext (pyamg, one test) |
| `test_tri_sn_anisotropic.py` | P_L scattering and transport correction in triangular S_N | |
| `test_tri_sn_sood.py` | triangular S_N against the LA-13511 analytic criticality set, isotropic and anisotropic | |
| `test_tri_sn_3d_anisotropic.py` | P_L scattering and user ordinate sets on extruded prisms | |
| `test_tri_sn_prism_scb.py` | six-corner prism SCB (`axial_corners=2`): second order in z | |
| `test_tri_sn_adjoint.py` | triangular S_N adjoint: k equal to the forward, transposed transfers, perturbation estimates | slow (part) |
| `test_fused_sweep.py` | the fused level sweep reproduces the levels engine; Wielandt CMFD option | gpu |
| `test_tri_sn_2d1d.py` | CMFD 2D/1D on stacked planes: dense isotropic and P2 angular eigenproblems, 2D limit, dense plane-response reference (step, SCB), blended cells, conservative plane currents, axial-D rules, thin-layer outer counts, GPU = CPU | gpu, ext (pyamg, one test) |
| `test_cart_2d1d.py` | 2D/1D on Cartesian planes against the single-plane S_N and the z-invariant limit | gpu |
| `test_takeda_quarter_core.py` | Cartesian 2D/1D with reflective radial sides: the staged reflective sweep against the unfolded vacuum sweep (batched and fused), and Takeda's quarter-core domain against the full core (cases 1 and 2, nodal diffusion / SP3, coarse CMFD): k and octant flux to round-off; refusals; a vacuum symmetry face moves k | gpu (one test) |
| `test_takeda_tri_2d1d_case1.py` | Takeda model 1 case 1 (void channel), triangular 2D/1D with nodal SP3: a coarse CPU record (k, outers, drift-relaxation switch; LU engine and fused sweep agree), void error > rodded error, and the documented n = 10 value (−1823.3 pcm, ≤ 13 outers) on the GPU | slow (part), device (the slow test runs only with `gpu`) |
| `test_cmfd_auto_blocks.py` | the "auto" block sizes of the coarse and two-grid CMFD: the rule, same k and P(t) | device |
| `test_coarse_cmfd.py` | the coarse-mesh CMFD of the 2D/1D solvers keeps the fine-mesh CMFD fixed point | |
| `test_hybrid_sn.py` | Cartesian hybrid S_N/diffusion (transport in a masked drum region, interface net current) | |
| `test_hybrid_tri_sn.py` | triangular hybrid S_N/diffusion | |

### Unstructured meshes

| File | Pins down | Marks |
|---|---|---|
| `test_unstructured_mesh.py` | unstructured FV ≡ structured FV on the same mesh | |
| `test_mesh_skewed.py` | second-order convergence on skewed and jittered triangulations with the non-orthogonal correction; uncorrected two-point flux is inconsistent | |
| `test_mesh_df.py`, `test_mesh_df_correction.py` | mesh face/boundary discontinuity factors vs literal matrices, direct trace elimination and a dense eigenpencil; exact transpose and adjoint `k`; unit factors = plain operator; refusal with the non-orthogonal correction | |
| `test_mesh_assembly.py` | mesh geometry against exact areas, volumes and distances (also 1e4 cm from the origin), closed cells, cell order, mixed elements | |
| `test_mesh_moments.py` | mesh diffusion/SP3/SDP1 vs dense FV pencils on unequal 2-D and 3-D cells with every boundary class; mesh SPN/SDPN = Cartesian SPN/SDPN on uniform rectangles; Marshak trace elimination; refused capabilities | |
| `test_mesh_solver_contracts.py` | contracts of the mesh discontinuity factors and mesh SP_N/SDP_N solvers, each with the failure it guards against | |
| `test_nodal_mesh.py` | masked rectilinear meshes without vertices vs the hexahedral assembler; face closure, exact half-width distances, conservative current | |
| `test_mesh_gmsh.py` | Gmsh 2.x reader: any tag count, non-contiguous node ids, planar meshes outside xy; MSH 4, binary and higher-order files refused | |
| `test_mesh_transient.py` | mesh diffusion transients and time-dependent boundary coefficients (`bcf`) against the triangular raster | |
| `test_mesh_gpu.py` | the mesh solvers on the GPU equal their CPU runs | gpu |

### Eigenvalue iteration, linear algebra and GPU kernels

| File | Pins down | Marks |
|---|---|---|
| `test_solver_convergence.py` | SDP3 outer iterations on vacuum (BIBLIS) and albedo (IAEA-3D, FEMFFUSION layout) cores; power iteration stops on an error bound; excised cells carry no source | |
| `test_wielandt.py` | Wielandt-shifted outer iteration (fixed and adaptive) leaves the eigenpair unchanged: diffusion, SP3/SP5/SDP3, triangular prisms, r-z, forward and adjoint; converges on an upscatter core where plain power iteration stops early | |
| `test_eigen_driver.py` | the shared outer iteration (`garnet._eigen_driver`) against each solver's own loop on the cases of `tools/eigen_reference.py`: diffusion, SP_N and SDP_N bit for bit, Gmsh-mesh diffusion, Cartesian and mesh S_N to rounding, triangular S_N and 2D/1D bit for bit while every CMFD is accepted; its parts alone (Anderson safeguard, Wielandt shift, stopping test, stall guard) | gpu |
| `test_diffusion_cmfd.py` | coarse-mesh CMFD on the Cartesian diffusion eigen solver keeps the fine eigenpair | gpu |
| `test_linalg_krylov.py` | GMRES/BiCGStab options: match CG on SPD systems through every solver entry point; solve a convection-dominated non-symmetric system where CG provably diverges; the non-symmetric cylindrical stencil equals the SPD-weighted one | |
| `test_preconditioner.py` | the Neumann-polynomial preconditioner changes the CG path, not the solution | |
| `test_fused_kernels.py` | the fused CUDA kernels' index arithmetic, re-implemented in NumPy and checked without a GPU; one test on a device | gpu |
| `test_gpu_paths.py` | GPU-only paths against CPU or uncaptured counterparts: fused SDPN block and SDP3 forward/adjoint solves, per-material β transient start, PCG CUDA-graph capture, GMRES CGS2 | gpu |
| `test_backend.py` | an explicitly requested GPU that fails is reported, not replaced by the CPU | |
| `test_batched_group_source.py` | the batched multigroup source assembly equals the sparse loop (scattering transpose) | |

### Adjoint and perturbation theory

| File | Pins down | Marks |
|---|---|---|
| `test_adjoint.py` | diffusion adjoint: k equal to the forward, importance shape, adjoint-weighted perturbation, r-z transpose; noise adjoint reciprocity | |
| `test_perturbation.py` | first-order perturbation reactivity against direct re-solves (second-order error), r-z volume weighting, triangular grids; SP_N solvers refused | |

### Cross-section data, homogenization, SPH and drum equivalence

| File | Pins down | Marks |
|---|---|---|
| `test_griffin_xs.py` | Griffin/YakXs reader on an inline fixture (scattering profile transpose, upscatter) | |
| `test_femffusion_io.py` | .xsec/XML readers vs the files' exact contents | ext (FEMFFUSION) |
| `test_serpent_xs.py`, `test_serpent_xs_contract.py` | Serpent `*_res.m` literal parsing (expressions never executed), record selection, field validation, reduced-absorption/production-scattering mapping, non-fissile and power fields; reflective one-cell k and spectrum vs an independent dense eigenproblem | |
| `test_serpent_adf_reader.py` | Serpent four- and six-face ADF tallies: face-major shapes, signed net current, native geometry, invalid lengths and statistics; CMM/TRC diffusion choice; micro-group fields | ext (optional probes) |
| `test_genfoam.py` | GeN-Foam nuclearData reader against hand conversions | ext (Godiva data, one test) |
| `test_kappa_consistency.py` | κΣf in the power edit, SPH homogenization and mixed cells; fissile materials with and without κΣf rejected | |
| `test_sph.py` | SPH pipeline: reaction-rate preserving homogenization, fixed-`k` and flux-volume formulations on reflective and vacuum colorsets, `v / mu` kinetics, r-z volumes | |
| `test_sph_df.py` | SPH with boundary discontinuity factors (SPH-DF) reproduces k where flux-volume SPH cannot | |
| `test_sph_df_interfaces.py` | SPH-DF with discontinuity factors between zones: k, every zone rate and every current of an S_N reference; a drum smeared over its hexagon has no solution |
| `test_equivalence.py` | drum-band meshes, equivalence zones and SPH-DF node models on a six-drum `HexLattice` | |
| `test_sphdf_table.py` | tabulated SPH-DF in drum angle (`SphDfTable`) | |
| `test_hpmr_zones.py` | HP-MR assembly zones: same numbering and volumes on every raster | |
| `test_form_functions.py` | per-group form functions (Kumar et al. 2026) and the pin-resolved HP-MR core | |
| `test_hpmr_assembly_pin_power.py` | pin-resolved HP-MR assembly: deck pin counts and packing; exact per-cell constituent areas; mixed fractions converge; pin-power reconstruction | slow (part) |
| `test_hpmr_sn_homogenization.py` | transport-weighted homogenization of the HP-MR assembly (one tri-S_N solve, two collapses) | slow |

### Diffusion transients and time integration

| File | Pins down | Marks |
|---|---|---|
| `test_transient_point_kinetics.py` | transient stack vs the exact point-kinetics ODE | |
| `test_timescheme.py` | BDF/θ coefficients and history predictors; the published Eq. (44) error norm and its blockwise variant; variable-step error constants; step-controller bounds and order choice at a capped width | |
| `test_theta_method.py` | the θ-method with w ≠ 1/2: order and error constant against point-kinetics references | |
| `test_kinetics_reference.py` | homogeneous transients vs independent `expm`/Radau multigroup kinetics; temporal orders, event and Crank–Nicolson restarts, adaptive startup, BDF3 order cap and graded startup, automatic order against the best fixed order, S_N with BDF3, slow-step convergence of the diffusion, SDP1, SP3, SDP3 and S_N steps | |
| `test_transient_events.py` | events end a step exactly; restarts on the step leaving an event; `on_step` receives retainable copies | |
| `test_delayed_spectra.py` | shared and family-specific delayed spectra vs independently assembled two-group neutron/precursor equations, with BDF1/BDF2 and both diffusion step solvers | |
| `test_transient_per_material.py` | per-material kinetics and per-family delayed spectra in `TransientSolver` | |
| `test_transient_kinetics_theory.py` | the transient against point-kinetics theory on the HP-MR triangular mesh (reactivity from static solves) | |
| `test_transient_input_checks.py` | inputs a transient cannot honour are refused where given, with the message of the path that supports them | |
| `test_multigroup_step.py` | CPU gates of the experimental monolithic transient block solve | |
| `test_reference_diffusion_loop.py` | the frozen diffusion loop (`garnet.reference.diffusion_loop`) against the live `TransientSolver` on the shared driver, bit for bit | |

### Exponential (FTM) transients

| File | Pins down | Marks |
|---|---|---|
| `test_exponential_coefficients.py` | independent scalar gates, runnable without NumPy or the package | |
| `test_exponential_transient.py` | diffusion FTM against analytic modes, BE and conservative thermal coupling | |
| `test_exponential_theta.py` | second-order neutron FTM against independent transient solutions | |
| `test_exponential_damping.py` | damped transformed BDF2, independent kinetics/stiff-mode references, six precursor families, unequal widths, event/fallback guards and coupled API regression | |
| `test_exponential_adaptive.py` | physical-state FTM error control, complete trial rollback, volume/mask norms, events, six-family Radau and localized multigroup matrix-exponential references | |
| `test_exponential_output.py` | physical midpoint/chord width control, rapid-growth power/integral refinement, constant-power spectral redistribution, changing-fission power output and accepted-half-step replay on three geometries | |
| `test_exponential_estimator.py` | unequal-width physical-history prediction, unchanged audit trajectories, two-solve work, event/rejection replay, guarded alignment and discarded BE-fallback work | |
| `test_exponential_estimator_ramp.py` | state-driven history rejection on a smooth insertion, same-trial oracle failures, independent Radau error and accepted-half-step replay | |
| `test_exponential_precursor_production.py` | FTM2 linear-transformed, linear-physical and PARCS-style quadratic-physical precursor production | |
| `test_exponential_twigl.py` | independent spatial generator vs kernel actions, augmented-exponential state/integral reference, ramp-corner continuity, conservative mesh restriction and all physical gates for six transient methods | |

### Transport transients (SP_N/SDP_N, S_N, 2D/1D)

| File | Pins down | Marks |
|---|---|---|
| `test_transient_spn_equilibrium.py` | unperturbed diffusion/SPN/SDPN transients hold power, Cartesian and r-z, shared and distinct delayed spectra | |
| `test_transport_time_schemes.py` | SP_N/SDP_N and S_N under BDF, Crank-Nicolson and θ, variable widths, event restarts and the graded BDF start, against exact kinetics, the diffusion loop and self-convergence | device |
| `test_tri_spn_transient.py` | triangular SP_N/SDP_N transients: k0 = steady k, equal to the hand-built solver, periodic k∞, moving precursors | |
| `test_spn_transient_step.py` | the SP_N/SDP_N step on upscattering cores; `at=` with two arrays | |
| `test_transient_step_tolerance.py` | the within-step stopping test of the transport/SPN transients at small dt | slow (part) |
| `test_transient_sn.py` | Cartesian S_N transients: exact fixed point and point kinetics | |
| `test_transient_tri_sn_levels.py` | triangular S_N transients on the levels engine: P_L scattering, moving volume mix, in-place updates, rebalance | |
| `test_sn2d1d_transient.py` | the 2D/1D transient: null transient, 2-D limit, implicit axial leakage; model API | slow (part), device |

### Steppers, rollback and coupling hosts

| File | Pins down | Marks |
|---|---|---|
| `test_stepper_protocols.py` | the stepper contract (`garnet.protocols`) on every stepper class, through `Model.stepper`; known gaps as strict xfails | |
| `test_diffusion_rollback.py` | diffusion stepper checkpoints: stepper = `solve` bit for bit, every scheme and both step solvers | |
| `test_diffusion_adaptive_stepper.py` | adaptive BDF and adaptive FTM coupling windows on the diffusion stepper | |
| `test_spn_rollback.py` | SP_N-family stepper checkpoints: SP1, SP3, SDP3, Cartesian and r-z | |
| `test_sn_rollback.py` | S_N stepper checkpoints, `RollbackController`, the preCICE and MOOSE adapters; GPU checkpoints | gpu |
| `test_steady_coupling_rollback.py` | steady neutronics/conduction coupling, tight vs loose windows, preCICE adapter and MOOSE loop, for S_N, diffusion and SP3 | device |
| `test_transient_coupling_windows.py` | coupled transient, implicit vs explicit windows, for S_N, diffusion and SP3 (the adaptive-diffusion variant is slow and CPU only) | slow (part), device |

### Quasi-static transients

| File | Pins down | Marks |
|---|---|---|
| `test_quasistatic.py` | quasi-static projection and amplitude equations against exact limits | |
| `test_quasistatic_accuracy.py` | predictor–corrector IQS vs a full spatial transient: faster than first order in `shape_dt`, exact when `shape_dt = dt` (x-z and r-z) | |
| `test_qs_shapes.py` | the SP_N/SDP_N and S_N shape families of the quasi-static driver; the angular S_N weight | device |
| `test_model_quasistatic_neutron.py` | standalone neutron quasi-static transients (`TimeControl(quasistatic=...)`) against the full transient | |

### Moving precursors

| File | Pins down | Marks |
|---|---|---|
| `test_precursor_drift.py` | the upwind precursor operator and the diffusion steady state and transient that carry it | gpu |
| `test_precursor_drift_tri_2d1d.py` | moving precursors on triangular lattices and in the 2D/1D transient | gpu |

### Thermal physics, feedback and coupling

| File | Pins down | Marks |
|---|---|---|
| `test_conduction.py` | conduction vs the exact sinked-slab `cosh` solution (2nd order, Dirichlet and Robin, Cartesian and tri-prism); the discrete energy balance as an exact identity | |
| `test_power_density.py` | power normalizes to the rated watts; independent of the eigenvalue flux's arbitrary scale; kappa- vs nu-weighting; mixing | |
| `test_feedback.py` | temperature feedback: negative sign, linearity in the coefficient, Doppler/expansion separability, a zeroed feedback bit-identical to no hook; tabulated feedback extrapolated outside its table | |
| `test_feedback_mixed_cells.py` | Doppler/expansion in volume-mixed cells evaluated per material, then blended; tabulated reference temperatures | |
| `test_thermal_mixed_cells.py` | heat-pipe sink in mixed cells: blended h·T_sink, h-weighted equilibrium, energy balance | |
| `test_coupling.py` | the coupled fixed point: exact limits (zero feedback, zero power), contraction, conservation, accelerator-independence | |
| `test_coupling_convergence.py` | steady coupling stops on the fixed-point residual and returns one state; `uncoupled_k`, `criticality_search`, `coupling_vertices` | |

### Model API

| File | Pins down | Marks |
|---|---|---|
| `test_model_api.py` | `Model` equals the low-level call; painting, dimensions, report | |
| `test_model_api_audit.py` | `Model.from_grid` on 2-D grids, `add_box` width warning, axial region over a drum clears the absorber blend | |
| `test_model_api_consistency.py` | one spelling per operation; removed spellings raise | |
| `test_model_bridges.py` | `problem.to_model()` bridges and `Model.from_grid(mix_material=...)` | |
| `test_tri_reactor_api.py` | the triangular reactor API end to end on a non-HP-MR core | |
| `test_diffusion_workflow_api.py` | public diffusion workflows: named edits, power, results | |
| `test_model_time_control.py` | `transient(time=TimeControl(...))`; the loose time keywords raise | |
| `test_transient_model_api.py` | shared Cartesian/r-z/triangular histories, event schedules, accepted-step callbacks, initial-state compatibility and cylindrical coupling | |
| `test_model_transient_methods.py` | `transient(method=...)` for SP_N/SDP_N and S_N equals the low-level solvers; k0 = steady k | device |
| `test_model_transport_api.py` | `steady(method="sn")` and `"hybrid-sn"` equal the hand-built engines; boundary mapping | device |
| `test_model_coupling_api.py` | `stepper()` = `transient()`; `precice_participant`, `moose_app`; `steady(method="sn-2d1d")` | device |
| `test_model_cart2d1d_radial_bc.py` | `Model.set_boundary` reflective x/y faces through `steady`/`transient(method="sn-2d1d")`: symmetry halves and quarters (low and high faces) against the full model, k and flux to round-off (FD diffusion and nodal SP3 axial), the transient's reflective sweeps (batched and fused, per-ordinate source) against the unfolded vacuum sweep, the quarter's transient against the full one; the model route = the direct `CartSN2D1DSolver(radial_bc=)` call; refusals | gpu (one test) |
| `test_model_refine.py` | `Model.refine`: structured solves under no and uniform splitting, order and balance across hanging nodes, what carries over | |
| `test_lattice_refine_mesh.py` | `TriReactor.refine`, `HexLattice.refine_mesh`: the finer lattice under uniform splitting, convergence of a refined drum band | |
| `test_mesh_moment_correction.py` | SP_N/SDP_N with the non-orthogonal correction and the coupled Marshak vacuum: linear exactness, exact transpose, order on triangles and hanging nodes, `MeshModel` steady and transient against the structured solvers | |
| `test_tri_sn_corner_form.py` | `scb_form="corner"` of the triangular S_N engine: the mesh solver cell for cell, engines, prisms, P2, adjoint, refusals | device |
| `test_mesh_sn_transient.py` | mesh S_N transients: one dense step, triangular engine, mirrors, step CMFD | device |
| `test_mesh_sn_3d.py` | mesh S_N in 3-D: triangular prisms, plane, balance, broken links | device |
| `test_conforming_drums.py` | drum hexagons meshed along the absorber arc: exact areas at any angle, symmetry of a turned drum, the volume-mixed raster converging to the same k | |
| `test_extrude_mesh.py` | 2-D meshes made into 3-D layers: the faces of the assembled prisms, and k and fluxes of the plane between mirrors, with polygons and hanging nodes |
| `test_mesh_2d1d.py` | 2D/1D on 3-D meshes of whole layers: the triangular 2D/1D solver cell for cell with every axial closure, steady and transient; a dense solve on a plane with hanging nodes; the plane between axial mirrors | |
| `test_mesh_sn.py` | S_N on 2-D unstructured meshes, step and SCB: the triangular engine cell for cell, k-infinity, balance, order and corner volumes at hanging nodes, reflective faces, distorted triangles | |
| `test_model_mesh_kinetics.py` | `MeshModel` adjoint and transient through the model | |
| `test_model_analysis_api.py` | analysis wrappers (worth, effective kinetics, homogenization, SPH) equal the low-level calls | device |
| `test_model_analysis_extras.py` | noise detectors, SPH-DF, coupled `critical_angle`, SP_N `transport_region` | |
| `test_result_report_lazy.py` | `ReactorResult` diagnostics computed on first use equal the solve-time values | |
| `test_quickstart.py` | `examples/quickstart.py` matches docs/quickstart.md and its quoted output | |
| `test_examples_current.py` | runnable examples use the current checkout and public API | |

### Capability registry

| File | Pins down | Marks |
|---|---|---|
| `test_capability_matrix.py` | the registry against the code, cell by cell (tiers above); `_capability_cases.py` holds its probes | slow (part), device |

### Regression tests of the 2026-12-15 code review

One module per fix group of the 2026-12-15 code review (fixed 15 and 16
December 2026), each test broken on purpose before it was trusted: the
module and test docstrings record the reproduction, the break and the
numbers measured, and [CHANGELOG.md](../CHANGELOG.md) the changes.

| File | Pins down | Marks |
|---|---|---|
| `test_review_time_quick.py` | adaptive automatic order for S_N and 2D/1D; `scheme="theta"` parsing; graded start refused for BDF1/BDF2 and with 2D/1D adaptive | |
| `test_review_solver_quick.py` | float32 inner-tolerance floor; power-iteration error bound from the first outer; `symmetrize=True` refused with the coupled Marshak vacuum | |
| `test_review_sn_quick.py` | Cartesian S_N keeps negative self-scatter; sphere S_N removal; hybrid transport region refused on non-vacuum domain faces; low-level hybrid transient refused | |
| `test_review_model_quick.py` | quasi-static method label and width-list refusal; `CylindricalModel.add_box` mix; `TriReactor` bc validation; `startup="uniform"` on transport steppers; kinetics checked at `fill()`; rocm/hip device names | |
| `test_review_analysis_quick.py` | `drum_worth` angles; flux edits refuse adjoints; periodic-lattice worth; unconverged pairs refused; `sph()` on `HexLattice` builds | |
| `test_review_data_quick.py` | `scale_to`/`calibrate` keep SPH factors; tabulated feedback extrapolates and warns once; FEMFFUSION fissile mix without χ refused | |
| `test_review_mesh_quick.py` | Gmsh `scale`, `$PhysicalNames`, planar meshes off the xy plane | |
| `test_review_coupling_quick.py` | quasi-static and full coupled power edits follow feedback and `problem_at`; heat-capacity and sink-temperature refusals; bracketing `criticality_search`; `ConductionSolver` refuses a `MeshGrid` | |
| `test_review_time_contracts.py` | step ends snapped to events; graded start with events; θ widths; adaptive retry after a non-converged step | |
| `test_review_cn_widths.py` | Crank-Nicolson on non-uniform widths in the diffusion steppers (second order) | |
| `test_review_sn_steppers.py` | transport steppers: exact step ends, variable widths, `on_step` copies and no t = 0 call, Cartesian S_N CMFD guard, 2D/1D two-cycle switch | |
| `test_review_bdf_interface.py` | the BDF exact-table interface (`width_history`, `prepare_uniform`, `prepare_step(exact_uniform=)`) | |
| `test_review_model_options.py` | results keep their `solver_kwargs` for worth, kinetics, SPH-DF and noise; `MeshModel` non-orthogonal correction in adjoint and transient; `MeshModel(scale=)`, physical names | |
| `test_review_mesh_pairing.py` | tolerant non-conforming face pairing; internal-boundary check | |
| `test_review_hpmr_data.py` | HP-MR data prepared for diffusion by default (net absorption, transport correction), raw data on request | |
| `test_review_sph_feedback.py` | SPH defaults (SPH-DF on leaking 2-D `TriReactor`, otherwise `"none"`); transport-corrected homogenization; unconverged SPH `.model` raises; tabulated-feedback extrapolation laws | |
| `test_review_leftovers.py` | `MeshModel` transients refuse `bcf`/`face_df`/`boundary_df`; FEMFFUSION XML `SigF` and kinetics; IAEA-3D rod layouts | |
| `test_review_spn_drums.py` | SP_N/SDP_N transients, steppers and quasi-static runs on drum cores (volume mix) | |
| `test_review_followup_api.py` | `homogenize(transport_correction=)`; SPH-corrected models carry their boundary factors and refuse other methods; quasi-static record fields; schedules end on `t_end` | |
| `test_review_evidence_tri_spn_transient.py` | triangular SP_N/SDP_N transients beyond BE: CN, BDF2, graded BDF3, events, adaptive BDF, checkpoints | |
| `test_review_evidence_cylindrical_spn.py` | `CylindricalModel` SP_N/SDP_N transients: null transient, inhour period, prompt jump | |
| `test_review_evidence_tri_spn_vacuum.py` | triangular SP5/SP7 vs slab P_N and SDP2/SDP3 vs Cartesian SDP_N, vacuum boundaries | |
| `test_review_evidence_2d1d_time.py` | 2D/1D adaptive BDF, graded start and adaptive windows on a prism core; fixed steps at tight tolerances | |
| `test_step_cmfd_acceptance.py` | S_N steps with the step CMFD end within 5 tol_step; without the correction test they do not | |
| `test_sn2d1d_step_cmfd.py` | the 2D/1D step CMFD: same power, fewer sweeps, broken operators; nodal moments independent of the iteration path | device |
| `test_review_2d1d_stall.py` | the 2D/1D step stall: rebalance overshoot and the relaxed rebalance | |

## `benchmarks/` — code-to-code and analytic benchmark verification

Community benchmark cores and reactor models solved end-to-end and compared
with published deterministic solutions (PANIC, the ANL-7416 book codes,
Hageman & Yasinsky, Cherezov et al., Carreño et al. 2024, Tiberga et al.
2020), with other codes (FEMFFUSION, the internal coupling driver), with
closed-form solutions, or with their own mesh limit (self-convergence). None
of these references is a measurement or a Monte Carlo result, so this is
verification, not validation. The problem definitions **and their reference
values** live together in `garnet/benchmarks/` (e.g.
`garnet.benchmarks.twigl.P_REFERENCE`); tests import them from there, so there
is a single source of truth for every published number. Stored studies are in
`vv/`.

| File | Benchmark | Reference | Marks |
|---|---|---|---|
| `test_reflected_slab.py` | one-group reflected slab (Lamarsh Ch. 7), low-level and Model API | closed-form eigenvalue; 2nd-order convergence | |
| `test_brantley_larsen_2d.py` | Brantley–Larsen 2D, SPN/SDPN | Carreño et al. 2024 Table 6 (deterministic) | slow (part) |
| `test_biblis_iaea.py` | BIBLIS 2D, IAEA 3D (FEMFFUSION's rod layout) | published PANIC k and assembly powers; FEMFFUSION FE3 k and node powers | |
| `test_vver440.py` | VVER-440 2D (tri + Gmsh mesh) | FEMFFUSION converged k = 1.003441 | slow (part), ext (FEMFFUSION, mesh cases) |
| `test_femffusion_equivalence.py` | IAEA-3D and Langenbuch builders as FEMFFUSION's example inputs | node-by-node material map, cross sections, boundary conditions | ext (FEMFFUSION) |
| `test_twigl_langenbuch.py` | TWIGL 2D, Langenbuch/LMW 3D kinetics | published power histories | |
| `test_model_twigl.py` | TWIGL through the Model API | Hageman & Yasinsky (1969) static k and power at 0.1 s / 0.5 s | |
| `test_lra2d.py` | LRA-2D (ANL-7416) with adiabatic feedback | ANL specification and static `k`'s; adiabatic/Doppler laws; coupled adaptive run with the thermal startup predictor | |
| `test_anl7416_8a1.py` | ANL-7416 Problem 8-A1 (r-z kinetics) | book k's + Exhibit A power trace | |
| `test_c5g7_td.py` | OECD/NEA C5G7-TD diffusion kinetics | no stored code trace: inverse-kinetics reactivity vs the static worth of the perturbed state, spec-mandated worth ordering | |
| `test_msfr_cavity.py` | CNRS MSFR cavity, static and circulating fuel (moving precursors) | Tiberga et al. 2020 codes' results; β_eff identity | slow (part) |
| `test_noise_point_kinetics.py` | frequency-domain noise, homogeneous reflected core | exact zero-power reactor transfer function | |
| `test_noise_femffusion.py` | 1D two-group noise slab, diffusion and SP3 | FEMFFUSION noise output (embedded); mesh-matched joint convergence | |
| `test_hpmr.py` | HP-MR microreactor 2D/3D | behavioural (placeholder XS): symmetry, drum worth, mesh stability | slow (part) |
| `test_hpmr_3d_mesh.py` | HP-MR 3D unstructured wedges | the structured tri-prism solver on the same mesh | slow |
| `test_hpmr_sph.py` | SPH on the 2D HP-MR | TriSP3 reaction rates; uncorrected-reflector rates; gauge-invariant factor ratios | slow |
| `test_hpmr_sph_reference_families.py` | SPH with SP3/SDP1/SDP2 references | each transport family's rates; cross-family absorber-factor agreement | slow |
| `test_local_refine.py` | locally refined HP-MR drum band | k = k∞ on a homogeneous medium; exact absorber area; drum worth | |
| `test_api_examples.py` | the model-API examples in `examples/api/` | their V&V records | slow (part), gpu |
| `test_coupled_precice.py` | HP-MR neutronics/thermal coupled through preCICE | the internal `CoupledSolver`: exact mapping, lockstep iterates, shared fixed point | slow (part), ext (pyprecice) |
| `test_precice_sn_steady.py` | steady S_N/conduction coupling through real preCICE, tight vs loose | the in-process coupling of `test_steady_coupling_rollback.py` | ext (pyprecice) |
| `test_precice_sn_transient.py` | coupled S_N/conduction transient through real preCICE, implicit vs explicit windows | the in-process coupling of `test_transient_coupling_windows.py` | ext (pyprecice) |

## `validation/` — comparison with Monte Carlo or experiment

Only tests whose reference is a measurement or a Monte Carlo solution. The
validation evidence that lives in stored studies rather than tests is listed
in [`validation/README.md`](validation/README.md).

| File | Benchmark | Reference | Marks |
|---|---|---|---|
| `test_c5g7.py` | OECD/NEA C5G7 MOX 2D | OpenMC/MCNP transport k = 1.18655; pin-resolved: NEA MCNP pin powers and Carreño et al. 2024 Table 7 | slow (part), ext (FEMFFUSION, pin powers) |

Related directories: `garnet/benchmarks/` holds the benchmark *problem
builders + reference constants* (importable library code);
`examples/` holds runnable demo scripts (`speed_benchmark.py` is the
CPU-vs-GPU performance harness, not a physics benchmark); `dev-refs/` holds
third-party reference inputs used to derive data, never imported.
