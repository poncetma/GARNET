---
name: control-drums
description: Default modelling approach for any reactor with rotating control drums in GARNET (HP-MR, heat-pipe and gas microreactors, SIMBA/Empire-like cores, any HexLattice with set_drum). Use it whenever building, meshing, homogenizing, SPH-correcting, tabulating or running worth curves and transients for a core that has control drums, including drum-angle sweeps, drum worth, assembly-level SPH, pin-power reconstruction and cross-section tables in drum angle, even when the user does not mention the drums explicitly.
---

# Control drums in GARNET

A control drum puts a thin absorber arc (HP-MR: 1 cm of B4C on a 13.25 cm
drum) into a mesh whose cells are several centimetres across, and then rotates
it. Three things go wrong when that is treated casually, and all are silent:

- the absorber is lost or misplaced when it is thinner than a cell;
- absorber smeared linearly into the cells it cuts absorbs too much, so the
  worth comes out too high (HP-MR, 1.9 cm cells: 8075 pcm against 7558);
- the error changes irregularly with the drum angle, because the arc cuts the
  cells differently at every angle. Worth curves, tables and drum transients
  inherit that ripple, and no table spacing removes it.

Measurements: `docs/qa/hpmr_modelling_review_2026-12.md` ("the review", 2-D
HP-MR unless noted) and `docs/qa/sph_audit_2026-11-13.md` §10. The numbers
below are for the HP-MR; repeat the checks of §4 on another core.

## 1. Which drum model for which job

| Job | Drum model | Solver |
|---|---|---|
| Reference `k` and drum worth | conforming drums (§2) | mesh S_N, or diffusion/SP_N with 48 rings |
| References for SPH-DF tables | pin-resolved raster, volume-mixed, as fine as affordable (§5) | triangular S_N |
| Worth curve, critical angle through the lattice API | volume-mixed, refine >= 12 | any |
| Assembly-level model, tables, drum transients | volume-mixed node, drum band refined once, SPH-DF | diffusion |
| 3-D | volume-mixed raster, or `extrude_mesh` of a conforming mesh | S_N, 2D/1D, diffusion |

Always state the drum model next to a worth. Never quote one from linearly
mixed cells above 1 cm as converged: it is high by up to several hundred pcm.

## 2. Conforming drums: the reference

Every cell is pure absorber or pure drum body, so there is no mixing error.

```python
from garnet import SN
from garnet.benchmarks.hpmr import hpmr_conforming_problem

q = hpmr_conforming_problem(refine=8, drum_angle_deg=90.0, materials=mats,
                            sectors=48, absorber_rings=3)
r = q.to_model().steady("sn", transport=SN(n_polar=4, n_azi=16))
```

`core=` takes a `build_hpmr2d_pins` problem for pin-resolved assemblies. For
any hex core with `set_drum`:

```python
from garnet.drum_mesh import conform_drums
core = lattice.build()
q = conform_drums(core.raster, core.materials, lattice.drum_specs(), lattice.pitch,
                  sectors=48, absorber_rings=3)
```

- **Sectors: 48 are converged, but the arc's ends must lie on sector lines**
  (else `ValueError`). On the HP-MR 48 allow multiples of 7.5 degrees, 72 of
  5 degrees, 144 of 2.5 degrees.
- **Absorber rings: 3 for S_N, 48 for diffusion, SP_N and SDP_N.** S_N moves by
  5 pcm or less up to 12 rings. SP3 at refine 4 gives 7410 pcm with 12 rings,
  7569 with 24, 7592 with 48. The defaults (96 sectors, 6 rings) suit S_N only.
- **S_N scheme:** corner-form SCB, the default on triangles and meshes since
  2026-12-29. Older S_N results that named no scheme used the step scheme:
  do not mix them with new ones.
- **Angles:** 4 polar x 16 azimuthal are converged below 1 pcm; 2 x 12 cost
  3-7 pcm.
- **Mesh S_N scatters isotropically.** Use out-scatter-corrected data
  (+19 to +27 pcm against P2). P2 needs the triangular raster.

| Method (homogenized core) | Worth at refine 4 / 8, pcm |
|---|---|
| S_N (refine 12: 7585) | 7612 / 7558 |
| diffusion | 7887 / 7958 |
| SP3 | 7592 / 7662 |
| SP5 | 7567 / 7637 |
| SDP1 | 7576 / 7646 |
| SDP2 | 7559 / 7629 |

SP_N and SDP_N are about 1 % off S_N at refine 8, diffusion 5 %.
`method="hybrid-sn"` is deprecated: as slow as full S_N here, worth 13 % low.

## 3. Volume-mixed drums: the working model

Each cell the arc crosses is blended with the drum body at the exact area
fraction of the annular sector. The absorber area is exact on any mesh, and the
blend changes continuously as the drum turns.

| Core | Call |
|---|---|
| any hex core | `HexLattice.set_drum(rc, body, absorber, inner_radius, outer_radius, arc_deg, angle_deg)` |
| any hex core, drum band refined | `HexLattice.build_mesh(levels)` or `refine_mesh("drums", levels=)` |
| HP-MR raster | `build_hpmr2d(..., absorber="polar")`, `build_hpmr3d(..., absorber="polar")` |
| HP-MR, drum band refined | `hpmr_locally_refined_problem(refine=4, levels=1, absorber="polar")` |

**The HP-MR builders default to `absorber="raster"`: always pass `"polar"`.**
Centroid painting (`"raster"`, `"centroid"`) moves the arc in steps and left
39-55 pcm and 2 % assembly power at every table spacing; below refine 4 the arc
disappears. The hex-homogenized drum (`"smeared"`) hides the rotation from the
mesh.

**What mixing costs.** Two separate errors:

- *Bias.* Homogenized core, refine 8 (1.9 cm), S_N, conforming value 7558 pcm:

  | Mix in cut cells | Uniform | Drum band split once |
  |---|---|---|
  | linear (what GARNET does) | 8075 | 7849 |
  | flux-weighted (study only) | 7848 | 7748 |
  | transmission-preserving (study only) | 7738 | 7705 |

  On the pin-resolved core, raster refine 16 is about 210 pcm high in `k` with
  the drums in and 400 out, and 100-140 pcm high in worth.
- *Ripple in angle.* In diffusion, rms / max: 25 / 57 pcm at refine 4, 18 / 50
  at refine 6, 12 / 32 at refine 8, 1.8 / 4.7 at refine 12. In a transient it
  acts as a spurious reactivity oscillation.

**So use drum cells of refine >= 12 for worth curves and for transients on
uncorrected models:** everywhere, or `refine * 2**levels >= 12` in the band
(ripple not measured separately for that variant). This cures the ripple; check
the bias against a conforming solve. `drum_worth`, `critical_angle` and
`transient` of a lattice run on the uniform raster, so there refine >= 12
applies to the whole core.

**For an SPH-DF node, refine 4 with the band split once is enough.** The factors
absorb the mesh error at the table angles, and a finer band changed results by
5 pcm. For pin powers the fuel cells count too: about 2 cm or less when pin RMS
below 0.5 % matters.

`TriMeshProblem.solver_materials()` or `garnet.blend.per_cell_blended_materials`
give the blend to solvers that take one material per cell.

## 4. Checks before quoting anything

Break each check on purpose once (verification-tests skill).

1. **Absorber area:** the sum of `mix_weight * cell area` equals
   `n_drums * (arc_deg/2 in radians) * (R_out**2 - R_in**2)` to round-off.
2. **Angle convention:** 0 degrees points the arc at the core centre (inserted),
   180 away (withdrawn). Confirm k(0) < k(180).
3. **Smoothness in angle:** sweep in steps of 7.5 degrees or less against a
   reference that is *finer* near the drums. Errors that alternate in sign mean
   the arc is not resolved. A reference on the same mesh hides this, because
   identical drum errors cancel.
4. **Worth convergence:** quote a worth only with its mesh sequence.
5. **Material balance:** `Σa + ΣP0 = Σt` for every material. Be counts (n,2n)
   twice in P0; use `net_absorption`. On the HP-MR this moves the worth by about
   430 pcm at refine 4.
6. **3-D:** converge the layers too. The 3-D worth is about 139 pcm above the
   2-D one on the same plane mesh.

## 5. Assembly-level SPH-DF

Method of Kumar et al. 2026 with the boundary factors of Labouré et al. 2019.

**Reference.** Full core, vacuum boundary, pin-resolved for pin powers.

- Scatter anisotropically (`scattering_order=2`) or use transport-corrected
  data. The Griffin ISOXML `Total` is the true total, so isotropic S_N on it is
  +2400 pcm off P2. P3 differs from P2 by 1-2 pcm.
- The tools use a triangular raster, because node cells must nest in it. Its
  mixing error (§3) enters the tables: state it, or compare one or two angles
  with a conforming solve. Refine 16 is not enough for absolute accuracy;
  `SPH_REF_REFINE=32` sets a finer one. Conforming references are not wired
  into the table tool.

**Zones: 4 ring sectors per drum**, the default since 2026-12-29 (8 before).

- Any hex core: `drum_core_zones(lattice, model)`. HP-MR:
  `hpmr_drum_sector_zones(problem)`, `hpmr_sphdf_geometry()`.
- One zone per fuel and reflector hex; every hex on the vacuum boundary split
  into an inner and an outer zone; each drum a core and 4 sectors fixed in
  space, with boundaries on the drum's outward line and every 90 degrees.
- **No zone with a vacuum face may hold B4C**, or SPH-DF has no solution at some
  angles. The zone functions move the absorber of the drums' outer layer into
  the ring sectors.
- **One sector has no solution with the drums in** (0 and 15 degrees). Use it
  only for tables that stay at 45 degrees or above; at 30 the boundary factor is
  already 66.
- **A table must be read with the sectors it was made with.** Older tables need
  `n_sectors=8`; `SphDfTable` raises an error otherwise.
- Zones reach a nested raster reference through `inherit_zones`, exact when it
  refines the node by an integer factor.
- Regenerate tables made before 2026-12-07 on another CPU type: cells on
  sector boundaries were assigned by round-off (up to 14 pcm).

**Factors.** `sph_bcf_correct` with the node `SphDfNode.raster` or
`SphDfNode.mesh`.

- Reference currents come from `region_partial_currents`
  (`reference_boundary_currents`) of the same S_N solve that gives the fluxes.
- Check feasibility first (`tools/probe_sph_bcf_feasibility.py`). Factors at
  their upper cap mean that no solution exists. Very small boundary factors
  (1e-6) behind an arc are legitimate.
- Do not use flux-volume SPH alone with a vacuum boundary (488 pcm off at the
  table angles), nor fixed-k SPH (`normalization="none"`).
- Factors on the drum hexagon sides too (the SPH-DF hybrid, `interfaces=`) add
  nothing between table angles. Do not use them for drum tables.
- **2-D factors in a 3-D core are not exact:** `k` 548, 318 and 293 pcm low at
  0, 90 and 180 degrees, assemblies within 1.0 %.

Pin powers: `garnet.pin_power` (`pin_footprints` or `mesh_pin_footprints`,
`group_form_functions`, `reconstruct_group_form_functions`).

At every table angle the model must reproduce the reference `k`, zone rates and
pin rates to the solver tolerance; anything else is a bug.

## 6. Tables in drum angle: 5 degrees

Interpolate zone cross sections, SPH factors, boundary factors and per-group
form functions linearly. **Use 5 degree steps wherever a transient moves.**
Errors halfway between table angles, against the table's own reference:

| Sectors | Step | `k` rms / max, pcm | Worst assembly | Pin rms / worst |
|---|---|---|---|---|
| 4 | 5 (75-90 only) | 46 / 57 | 0.32 % | 0.48 / 5.0 % |
| 8 | 5 (75-90 only) | 51 / 68 | 0.33 % | 0.48 / 5.0 % |
| 4 | 15 | 82 / 124 | 0.76 % | 0.64 / 9.3 % |
| 8 | 15 | 120 / 158 | 1.29 % | 0.90 / 7.8 % |
| 8 | 30 | 415 / 680 | 4.67 % | 2.92 / 25.8 % |

At 5 degrees most of what is left is the reference's own ripple (-59, +8 and
+37 pcm at three midpoints), so a finer table needs a smoother reference first.
Measure that with `tools/reference_angle_ripple.py`. The interpolation error
sits in the drum sectors' cross sections; interpolating mu*Sigma or rebuilding
the self-shielding did not help.

```bash
# defaults: 4 aligned sectors, absorber-free outer layers; add references at midpoints
python tools/assess_sph_df_tables.py generate 75,80,85,90 local:4:1:polar gpu CACHE TABLES
python tools/assess_sph_df_tables.py evaluate local:4:1:polar gpu CACHE TABLES 5
```

`SPH_DRUM_SECTORS`, `SPH_REF_REFINE` and `SPH_TEST_STEPS` change the sectors, the
reference mesh and the test angles. `attribute` shows which quantity carries the
error. Validate the spacing at midpoints for every new core.

## 7. Drum transients

```python
from garnet import (MeshDiffusionEigenSolver, MeshGrid, MeshGroupOperator, SphDfTable,
                    TransientSolver)
from garnet.benchmarks.hpmr import hpmr_sphdf_geometry
from garnet.benchmarks.hpmr_thermal import hpmr_kinetics_11g

geometry_at = hpmr_sphdf_geometry(refine=4, levels=1)      # n_sectors=8 for older tables
table = SphDfTable.load(TABLES, geometry_at)
q = geometry_at.problem(90.0)
solver = TransientSolver(MeshGrid(q.mesh, q.alpha_boundary), table.problem_at(theta_of_t),
                         table.kinetics(hpmr_kinetics_11g(), 90.0),     # speeds v/mu
                         group_operator=MeshGroupOperator,
                         eig_solver=MeshDiffusionEigenSolver, linear_solver="gmres")
result = solver.solve(t_end=10.0, dt=0.05, tol_step=1e-7, step_solver="monolithic")
```

- **Check rho(angle) between table angles before any transient.** This, not the
  kinetics, sets the power error. All drums from 90 to 82.5 degrees in 1 s,
  -577 pcm in the reference:

  | Table | Reactivity, pcm | Power error at 1 s / 10 s |
  |---|---|---|
  | 4 sectors, 5 degrees | -594 | -2.7 / -3.2 % |
  | 8 sectors, 5 degrees | -595 | -2.9 / -3.3 % |
  | 4 sectors, 15 degrees | -659 | -8.1 / -11.3 % |
  | 8 sectors, 15 degrees | -689 | -10.4 / -14.6 % |
  | 8 sectors, 30 degrees | -1128 | -34.9 / -45.6 % |

- **Use `step_solver="monolithic"`** near criticality; the default fixed-point
  step stalls. If you must use it: `rebalance=True, anderson_depth=1,
  max_sweeps=4000, scatter_subsweeps=6`. On the drum-band mesh use GMRES: hanging nodes make the operator
  non-symmetric, so CG is rejected.
- **Always use `table.kinetics`** (or `sph_kinetics`). The uncorrected 1/v biased
  the generation time by +20.7 %. With it, the generation time is 1.3-2.6 % low
  and beta_eff within 0.35 %.
- **Reference:** point kinetics with the S_N `k(angle)`, and `sn_effective_kinetics`
  with a fixed initial adjoint weight. Good for moves of $0.2-0.3 and
  insertions down to about -$1.6. Near prompt critical, or once precursors drive
  the flux, use a full S_N transient. Tool: `tools/hpmr_drum_transient.py`
  (`run`, `compare`); it reads 8-sector tables unless `SPH_DRUM_SECTORS` and
  `SPH_TABLES` say otherwise.

## 8. Running on the cluster

Pin-resolved references, table generation and angle sweeps are Slurm jobs, one
array task per angle; the login node kills long processes. On the GH200 nodes,
stage the checkout into its own directory under `/data/scratch/shared/poncet_m/`,
then

```bash
GARNET_REPO=<stage>/repo \
GARNET_PYTHON_BIN=/data/scratch/shared/poncet_m/garnet-gh-py313-v1/bin/python \
GARNET_EXAMPLE=<stage>/repo/tools/assess_sph_df_tables.py \
GARNET_ARGS="generate 80 local:4:1:polar gpu CACHE TABLES" \
sbatch --partition=gh-hourly --time=00:59:00 <stage>/repo/slurm/run_garnet_gh.sh
```

Use `gh-daily` for more than an hour. Node models: `raster:R`,
`local:R:L:polar|centroid`, `smeared:R` (`tools/sph_hpmr_nodes.py`).
