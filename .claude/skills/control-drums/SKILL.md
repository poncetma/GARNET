---
name: control-drums
description: Default modelling approach for any reactor with rotating control drums in GARNET (HP-MR, heat-pipe and gas microreactors, SIMBA/Empire-like cores, any HexLattice with set_drum). Use it whenever building, meshing, homogenizing, SPH-correcting, tabulating or running worth curves and transients for a core that has control drums, including drum-angle sweeps, drum worth, assembly-level SPH, pin-power reconstruction and cross-section tables in drum angle, even when the user does not mention the drums explicitly.
---

# Control drums in GARNET

A control drum puts a thin absorber arc (HP-MR: 1 cm of B4C on a 13.25 cm
drum) into a mesh whose cells are several centimetres across, and then rotates
it. Three things go wrong when that is treated casually, and all are silent:

- a cell with a little absorber absorbs too much, because the absorber mixed
  into it no longer shields itself;
- in diffusion, SP_N and SDP_N a cell full of absorber absorbs too little: its
  D of about 0.001 cm closes the cell, and the drums are worth too little
  (3-D HP-MR, refine 4: 8441 pcm against 10064 in 2D/1D);
- both errors change as the arc moves through the cells, so `k` ripples with
  the angle. One degree of rotation inserted 467 pcm instead of 72 on the
  HP-MR at refine 8, and a slow drum transient went prompt critical.

**So mesh the drums along the arc wherever the drums matter (§2).** Refining the
standard mesh does not cure it.

Numbers without another date are of 2026-12-31, for the HP-MR in its published
geometry with 11 groups; those marked (former) are for its geometry until
2026-12-30. Repeat the checks of §4 on another core. Background:
`docs/theory/garnet-theory.pdf` section 8, `docs/user_guide.md`,
`docs/qa/hpmr_modelling_review_2026-12.md` (former),
`docs/qa/sph_audit_2026-11-13.md` §10 (former).

## 1. Which drum model for which job

| Job | Drum model | Solver |
|---|---|---|
| Drum worth, critical angle, worth curve | along the arc (§2), 2-D or 3-D | diffusion; S_N or 2D/1D as reference |
| Small rotations, drum transients | along the arc (§2, §7) | diffusion, S_N, 2D/1D |
| Assembly powers to better than 5 % with the drums in | along the arc | S_N, 2D/1D |
| Assembly-level model, tables | volume-mixed node, drum band refined once, SPH-DF (§5) | diffusion |
| References for SPH-DF tables | pin-resolved raster, volume-mixed, as fine as affordable (§5) | triangular S_N |
| Comparing methods, time steps or devices on one mesh | standard mesh (§3), drums at rest | any |

Always state the drum model next to a worth.

## 2. Drums meshed along the arc: the default

The rings follow the faces of the absorber. Only the cells at the two ends of
the arc are mixed, and none when the ends lie on sector lines.

```python
from garnet import SN, SN2D1D
from garnet.benchmarks import hpmr_core

core = hpmr_core(4, drums=90.0, mesh="conforming", sectors=96, absorber_rings=3)       # 2-D
core = hpmr_core(4, layers=20, drums=90.0, mesh="conforming", sectors=96, absorber_rings=2)   # 3-D
k = core.steady("diffusion").k_eff
k = core.steady("sn-2d1d", transport=SN2D1D(n_polar=2, n_azi=12)).k_eff                # 3-D
```

For any other hex core with `set_drum` (2-D; `garnet.mesh.extrude_mesh` adds layers):

```python
from garnet.drum_mesh import conform_drums, correct_absorber
built = lattice.build()
q = conform_drums(built.raster, built.materials, lattice.drum_specs(), lattice.pitch,
                  sectors=96, absorber_rings=3)
model = correct_absorber(q).to_model()        # gap_limit=0.7 with air around the drums
```

- **Always use the materials of `correct_absorber`**; `hpmr_core` does by itself.
  They shield the absorber at the arc's ends, give absorber cells the
  exponential flux shape, and limit D in the air around the drums. Without them
  the diffusion worth was 5287 pcm instead of 8629.
- **Sectors: 96.** Between sector lines `k` is then within 16 pcm (diffusion)
  and 21 pcm (S_N) of the angles that need no mixing; 48 sectors leave up to
  73 pcm. Angles on sector lines have no such error (96: multiples of 3.75
  degrees).
- **Absorber rings: 2 or 3 for every method.** From 2 to 8 rings the diffusion
  worth moves by 13 pcm. The former advice of 48 rings for diffusion is
  obsolete.
- **The limit of 0.7 cm in the air gap is a model.** Values from 0.3 to 6 cm moved
  the diffusion worth by about 4 %. S_N does not need it.
- **Pins:** `pins=True` works in 2-D only.
- **S_N:** corner-form SCB, the default since 2026-12-29. 2 polar x 12 azimuthal
  angles; 4 x 16 differ by 3 to 7 pcm (former). Mesh S_N scatters isotropically:
  use out-scatter-corrected data.

| Drum worth, pcm | Standard mesh | Along the arc |
|---|---|---|
| 2-D S_N | 8935 (refine 8), 8911 (12) | 8796 (refine 4), 8748 (8) |
| 2-D diffusion | 7493, 7964, 7993, 7761 (refine 4, 8, 16, 32) | 8629 (refine 4), 8722 (8) |
| 3-D 2D/1D, refine 4, 20 layers | 10064 | 9993 |
| 3-D diffusion, refine 4, 20 layers | 8441 | 9813 |
| 3-D SP3, refine 4, 20 layers | 8106 | 9459 (48 sectors) |

| Largest error of an assembly power, 3-D, drums in / at 90 degrees | |
|---|---|
| diffusion, standard mesh, refine 4 | 15 % / 11 % |
| diffusion, standard mesh, refine 8 | 13 % / 10 % |
| diffusion, along the arc | 4 % / 1.5 % |
| 2D/1D, standard mesh, refine 4 | 6 % / 4 % |

(against 2D/1D along the arc). Solve times on a GH200, 3-D along the arc:
diffusion 45 s, 2D/1D 280 s.

## 3. Volume-mixed drums on the standard mesh

Each cell the arc crosses is blended with the drum body at the exact area
fraction. The absorber area is exact on any mesh; its effect is not.

| Core | Call |
|---|---|
| any hex core | `HexLattice.set_drum(rc, body, absorber, inner_radius, outer_radius, arc_deg, angle_deg)` |
| any hex core, drum band refined | `HexLattice.build_mesh(levels)` or `refine_mesh("drums", levels=)` |
| HP-MR | `hpmr_core(refine, layers, drums)` |
| HP-MR, drum band refined | `hpmr_core(4, drums=..., mesh="local", levels=1)` |

`build_hpmr2d` and its relatives are deprecated names of `hpmr_core` and
`hpmr_problem`, with worse defaults (stepped arc, 2-group placeholder data).
Centroid painting (`absorber="raster"`, `"centroid"`) moves the arc in steps, and
the hex-homogenized drum (`"smeared"`) hides the rotation: avoid both.

Largest deviation of `k` from a smooth curve between 88 and 95 degrees, pcm:

| Mesh | Diffusion | S_N |
|---|---|---|
| refine 4 / 6 / 8 / 12 | 467 / 228 / 272 / 201 | - / - / 54 / 40 |
| refine 4, band split once / twice / three times | 262 / 117 / 41 | 62 / - / - |

- **Good for:** methods, time steps or devices compared on one mesh, which share the
  error; S_N and 2D/1D worths to about 2 %.
- **Not for:** drum worths in diffusion, SP_N or SDP_N; small rotations; critical
  angles; any transient with moving drums.
- The former rule "refine >= 12 cures the ripple" came from two groups and
  15-degree steps. It does not hold with 11 groups.
- `drum_worth`, `critical_angle` and `transient(state_at=)` of a `HexLattice` run on
  this mesh and carry its ripple.

## 4. Checks before quoting anything

Break each check on purpose once (verification-tests skill).

1. **Absorber area:** pure plus mixed absorber cells sum to
   `n_drums * (arc_deg/2 in radians) * (R_out**2 - R_in**2)`, to round-off.
2. **Angle convention:** 0 degrees points the arc at the core centre (inserted),
   180 away (withdrawn). Confirm k(0) < k(180).
3. **Smoothness in small steps:** solve at half or whole degrees around the working
   angle. The slope must be steady (HP-MR at 90 degrees: about 70 pcm per degree in
   2-D diffusion, 85 in 2-D S_N, 100 in 3-D). Steps of 7.5 degrees or more
   hide the ripple.
4. **Worth convergence:** quote a worth only with its mesh sequence, and one other
   method on the arc mesh.
5. **Material balance:** `Σa + ΣP0 = Σt` for every material. Be counts (n,2n)
   twice in P0; use `net_absorption` (430 pcm of worth at refine 4, former).
6. **3-D:** converge the layers too. The 3-D worth is about 1200 pcm above the 2-D
   one. A 3-D core with air needs axial diffusion limits; `hpmr_core` has them.

## 5. Assembly-level SPH-DF

Method of Kumar et al. 2026 with the boundary factors of Labouré et al. 2019. The
numbers of this section and the next are for the former geometry.

**Reference.** Full core, vacuum boundary, pin-resolved for pin powers.

- Scatter anisotropically (`scattering_order=2`) or use transport-corrected
  data. The Griffin ISOXML `Total` is the true total, so isotropic S_N on it is
  +2400 pcm off P2. P3 differs from P2 by 1-2 pcm.
- The tools use a triangular raster, because node cells must nest in it. Its
  mixing error (§3) enters the tables: state it, and compare one or two angles
  with a solve along the arc. Refine 16 is not enough for absolute accuracy;
  `SPH_REF_REFINE=32` sets a finer one. References along the arc are not wired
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
  sector boundaries were assigned by round-off (up to 14 pcm). Tables of the former
  geometry do not fit the published core.

**Node:** refine 4 with the drum band split once (`local:4:1:polar`). The factors
absorb the mesh error at the table angles, and a finer band changed results by
5 pcm. For pin powers the fuel cells count too: about 2 cm or less when pin RMS
below 0.5 % matters.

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

**Explicit drums: along the arc.** The mesh stays, materials and map change with the
angle.

```python
from garnet.benchmarks import hpmr_problem
from garnet.benchmarks.hpmr_thermal import hpmr_drum_ramp, hpmr_drum_worth

core = hpmr_problem(4, layers=20, drums=90.0, mesh="conforming", sectors=96, absorber_rings=2)
ramp = hpmr_drum_ramp(core, angle_from=90.0, angle_to=92.0, t_start=1.0, t_ramp=4.0, n_angles=41)
result = core.to_model().transient(20.0, 0.05, at=ramp, method="diffusion")
worth = hpmr_drum_worth(90.0, [90.5, 91.0, 92.0], core=core)
```

- Take `n_angles` so that one step inserts a few pcm (0.05 degrees: 5 pcm in 3-D).
- **Compare with point kinetics** on the static worth and beta_eff: this transient
  agreed within 0.6 % over 20 s, in 2-D (diffusion and S_N) and in 3-D. Take beta_eff
  of the same core (2-D 701 pcm, 3-D 709): the 2-D value in 3-D costs 2 %, the
  library's own beta (680 pcm) in 2-D 6 %. `effective_kinetics` needs the standard
  mesh, drums at rest.
- **On the standard mesh do not run it.** The same rotation inserted 467 pcm by 91
  degrees and the power rose a million-fold in 2-D; in 3-D the run stopped at 2.45 s.
- 3-D diffusion takes about 10 to 12 s per step on a GH200.

**Assembly-level model:** tables of §6.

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
result = solver.solve(t_end=10.0, dt=0.05, tol_step=1e-7)
```

- **Check rho(angle) between table angles before any transient.** This, not the
  kinetics, sets the power error. All drums from 90 to 82.5 degrees in 1 s,
  -577 pcm in the reference (former):

  | Table | Reactivity, pcm | Power error at 1 s / 10 s |
  |---|---|---|
  | 4 sectors, 5 degrees | -594 | -2.7 / -3.2 % |
  | 8 sectors, 5 degrees | -595 | -2.9 / -3.3 % |
  | 4 sectors, 15 degrees | -659 | -8.1 / -11.3 % |
  | 8 sectors, 15 degrees | -689 | -10.4 / -14.6 % |
  | 8 sectors, 30 degrees | -1128 | -34.9 / -45.6 % |

- Monolithic steps are the default for diffusion, SP_N and SDP_N since 2026-12-29.
  On meshes use GMRES: hanging nodes make the operator non-symmetric, so CG is
  rejected.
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

Pin-resolved references, 3-D cores, table generation and angle sweeps are Slurm
jobs, one array task per angle; the login node kills long processes. Set the time
limit from a measured time per solve or step, and save results angle by angle. On the
GH200 nodes, stage the checkout into its own directory under
`/data/scratch/shared/poncet_m/`, then

```bash
GARNET_REPO=<stage>/repo \
GARNET_PYTHON_BIN=/data/scratch/shared/poncet_m/garnet-gh-py313-v1/bin/python \
GARNET_EXAMPLE=<stage>/repo/tools/assess_sph_df_tables.py \
GARNET_ARGS="generate 80 local:4:1:polar gpu CACHE TABLES" \
sbatch --partition=gh-hourly --time=00:59:00 <stage>/repo/slurm/run_garnet_gh.sh
```

Use `gh-daily` for more than an hour. Node models: `raster:R`,
`local:R:L:polar|centroid`, `smeared:R` (`tools/sph_hpmr_nodes.py`).
