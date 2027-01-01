# Fused S_N sweep and Wielandt CMFD for the triangular / prism solver

Date: 28 November 2026 (Takeda setup and current folds added the same day; corner form
of SCB and GPU default, 30 December 2026). Status: **implemented and verified (CPU and GH200);
refine-32 references reproduced; 3D demo done**.

Follows the [MOC assessment](sn_2d1d_moc_assessment.md), which measured the
levels engine at ~1 ns per cell-direction update (step) and ~4 ns (SCB) on
GH200, 40–150 times an MOC segment update, and recommended giving the S_N
sweep MOC's kernel shape before comparing the methods.

## What changed

**Fused sweep** (`TriSNTransportSolver(..., engine="levels", sweep="fused")`,
module `garnet._fused_sweep`):

- One CUDA thread block per (direction, independent region) walks that
  direction's dependency levels with a block barrier between levels. The
  levels engine instead launched a chain of gather, multiply, reduce, matvec
  and scatter kernels per level over all directions.
- Each thread updates whole cells. It builds the step denominator, or the SCB
  corner block (3 x 3 in 2-D, 6 x 6 on prisms with axial corner balance,
  3 x 3 with axial caps), in registers from the triangle type, the direction
  and Sigma_t, gathers its upwind values and solves the block in place
  (Gaussian elimination with partial pivoting). The face normals of the
  structured lattice depend only on the triangle type, so there are no
  per-(direction, cell) tables: the per-cell data are neighbour indices.
- The levels engine stored, per group, the inverted SCB corner block of every
  (direction, cell): 72 bytes each in 2-D, 288 on prisms with six corners.
  These are gone; the first sweep of a group drops from 10.4 s to 0.5 s at
  refine 32.
- Independent regions (connected components of the active cells, e.g. the
  stacked planes of the 2D/1D solver) get separate blocks.
- The angular flux keeps the levels engine's layout, so moments, currents,
  DSA and CMFD are unchanged. Sources: the shared cell source or the
  per-direction one (P_L scattering, transients), and one per corner (corner
  form of SCB, the hybrid's interface source).
- **Default on GPUs** since 30 December 2026: `sweep="auto"` is the fused sweep
  on a GPU and the levels engine on the CPU, where the fused sweep is a NumPy
  reference form.

**Wielandt CMFD** for the triangular / prism solver
(`cmfd_eigen="wielandt"`, default `"power"`): the device-assembled,
Wielandt-shifted multigroup CMFD of the 2D/1D solver
([solver document](sn_2d1d_solver.md#the-cmfd-eigensolve)), generalized to
face families: the six triangle edge types in 2-D (`_cmfd_matrix`), the
lateral and axial prism faces in 3-D (`_cmfd_matrix_3d`). Shift 0.03, one AMG
V-cycle per group, one Gauss-Seidel sweep, CMFD tolerance tied to the outer
residual, a failed solve retried with a 10 times larger shift.

## Verification

`tests/verification/test_fused_sweep.py`:

| Check | Result |
|---|---|
| Fused sweep (NumPy form) against the levels engine: 2-D step/SCB, prisms step / SCB 3 corners / SCB 6 corners, P0 and P2, full eigensolves | k within 2e-17, flux within 3e-15 |
| Same, CUDA kernel on GH200, all ten cases | k within 1e-12, flux within 1e-10 (pass) |
| One sweep, prisms SCB 6 corners, P2 angular source, CUDA vs levels | angular flux and moments within 1e-12 (pass) |
| Device CMFD assembly against `_cmfd_matrix` and `_cmfd_matrix_3d` | identical (difference 0.0) |
| Wielandt CMFD against power CMFD, 2-D and prisms, SCB P2 | k within 4e-13 |
| Negative controls | internal SCB coupling zeroed in the fused tables: k off > 50 pcm; axial neighbours dropped in the fused step tables: k off > 1000 pcm |

The 2D/1D tests also pass with `sweep="fused"` and its stacked planes split
into their independent regions.

## Corner form of SCB (30 December 2026)

The corner form holds the source on every corner and puts the mean of the
triangle's three corners on the internal faces. Forward and adjoint, 2-D and
prisms, P0 and P_L agree with the levels engine to round-off; three broken
variants miss by 0.095 to 0.83 against a limit of 1e-12. GH200, job of request
0243 (`tools/fused_sweep_bench.py form=corner`):

| Corner form | levels | fused | ratio |
|---|---|---|---|
| one sweep, 2D/1D planes | 38.0 ms | 1.63 ms | 23 |
| one sweep, 3-D, six corners, P2 | 150 ms | 19.4 ms | 7.7 |
| Takeda model 1 case 1, 2D/1D SP3, 10 rows | 98 s | 18 s | 5.5 |
| HP-MR prisms, transient | 430 s | 283 s | 1.5 |
| HP-MR 2D/1D, steady | 118 s | 78 s | 1.5 |
| HP-MR 2-D, transient | 115 s | 83 s | 1.4 |

The eigenvalues of each pair are the same.

## Sweep cost (GH200, one group, mean of 10 sweeps)

`tools/fused_sweep_bench.py` (jobs 330426, 331172, 331743); each run checks
the fused angular flux against the levels one first (≤ 1.3e-15).

| Case | levels | fused, block per direction | fused, final | speedup |
|---|---|---|---|---|
| 20 stacked 2D/1D planes, refine 8, step, 32 directions | 15.6 ms (1.16 ns/update) | 3.3 ms | **0.61 ms (0.045 ns)** | **25.7** |
| same, SCB | 50.9 ms (3.77 ns) | 20.8 ms | 13.6 ms (1.00 ns) | 3.8 |
| 2-D refine 32 (drum-rotation references), SCB, P2, 64 directions | 88.9 ms (4.11 ns) | 28.4 ms | 26.5 ms (1.23 ns) | 3.4 |
| 3-D refine 8, nz = 20, SCB six corners, P2, 64 directions | 173 ms (6.41 ns) | 54.0 ms | **42.4 ms (1.57 ns)** | **4.1** |

"Final" adds one block per (direction, independent region) -- the planes get
640 blocks instead of 32 -- and keeps the corner block in registers: the
internal faces are ordered so that every block index is a compile-time
constant, and partial pivoting is done by unrolled compare-and-swap steps.

- The fused **step** update now costs 0.045 ns, within a factor of two of the
  MOC segment update measured on the same GPU (0.025 ns).
- An **SCB** update still costs ~20 times a step update. Keeping the block in
  registers gained only 7–22 %. Two limits remain. On the planes, register
  use admits ~2 SCB blocks per SM, so the 640 long-running blocks run in
  ~2.4 waves. With one region (refine 32, 3-D) there are only 64 blocks, one
  per direction, each walking its levels as a chain of dependent global loads
  and barriers. Next steps would be prefetching the next level's indices, or
  Hopper thread-block clusters to spread one direction over several SMs.
- Block size: 256 threads (default) is best on the planes (512: 0.90 ms step,
  14.6 ms SCB). 512 gains 8 % at refine 32 (24.4 ms), and the register-
  resident six-corner kernel does not launch with 512; the launch caps the
  block at the kernel's limit.
- The first sweep of a group drops from 10.6 s to 0.6 s at refine 32 (no
  corner-block tables).

## Refine-32 drum-rotation references, rerun

The 2-D pin-resolved HP-MR references of the drum-rotation study
(`hpmr_problem(32, pins=True)`, 337,920 active triangles, S_N P2 (4,16),
SCB, tol_k 1e-7, tol_source 1e-6; cache
`garnet-sph-ref-net/sn-p2416_r32_a<angle>.npz`) rerun with the fused sweep
and the Wielandt CMFD (`tools/hpmr_r32_fused_check.py`, GH200, jobs
332957/8). Fission rate: per-cell nu Sigma_f phi summed over groups, unit
total, cells above 1e-3 of the peak.

| Angle | Configuration | k | Δk (pcm) | fission rate RMS / max | outers | transport (s) | CMFD phase (s) | solve (s) |
|---|---|---|---|---|---|---|---|---|
| 0° | reference (levels, power CMFD) | 1.01776898 | — | — | 7 | — | — | 770 |
| 0° | **fused + Wielandt** | 1.01776898 | −7e-6 | 6e-7 % / 2e-6 % | 7 | 16 | 104 | **121** |
| 180° | reference | 1.11274165 | — | — | 7 | — | — | 899 |
| 180° | fused + power CMFD (control) | 1.11274165 | +2e-5 | 2e-7 % / 5e-7 % | 7 | 15 | 669 | 684 |
| 180° | **fused + Wielandt** | 1.11274165 | −1e-4 | 2e-7 % / 7e-7 % | 7 | 16 | 110 | **127** |

(GH200, jobs 334898/9 and 334214; the 0° run took 111 s in an earlier job
with the same iteration counts.) Same k, same pin-level fission rates to
~1e-9, same outer counts: **6.4–7.1 times faster**. The control separates the
two parts: with the fused sweep alone the transport is 15 s of 684 s, and the
Wielandt CMFD replaces 448 s of power iteration by 41 s of eigensolve. Of the
CMFD phase that remains (~110 s), ~70 s are the current sweeps, P_L moment
sources and host current folds, the next target.

Getting the drums-out case to 7 outers took two corrections of the Wielandt
CMFD, each with a test that the earlier code fails:

1. **Shift anchoring.** The solve starts at k = 1 while the drums-out CMFD
   eigenvalue is 1.11. A 3 % shift then lies below the eigenvalue, where the
   shifted iteration need not find the fundamental mode, and a wrong but
   positive eigenpair came back (outer 2: k = 0.55; 17 outers). The shift is
   now anchored on the larger of the Wielandt k and the flux's own
   production/loss ratio (an overestimate is safe, an underestimate is not),
   escalated (x4, at most five times) when a shifted step breaks down, and a
   result whose own ratio disagrees with its k is rejected
   (`test_wielandt_cmfd_finds_the_fundamental_mode_from_a_low_k`; old code:
   k off by 15–40 %).
2. **Solver-error negatives.** Inexact shifted solves leave negatives of
   -2e-10..-2e-7 where the flux is near zero (the B4C arc). Rejecting them as
   a negative flux sent the outer iteration to its unaccelerated fallback
   (k fell to 0.82; 23 outers). Negatives below 1e-5 of the group maximum are
   now zeroed (`test_wielandt_cmfd_zeroes_solver_error_negatives_only`; fails
   without the zeroing).

## Full 3D pin-resolved HP-MR

`hpmr_problem(8, layers=20, pins=True)`: 422,400 prisms, 11 groups, SCB with
six corners (corner balance in z), P2, n_polar 2, n_azi 16 (64 directions),
tol_k 1e-7, tol_source 1e-6, GH200 (jobs 331177/9, 332960/1).

| Drums | Configuration | k | outers | transport (s) | CMFD eigensolve (s) | solve (s) | peak GB |
|---|---|---|---|---|---|---|---|
| in (0°) | levels + power CMFD (multigrid) | 0.914857655 | 8 | 121 | 488 | 773 | 46.1 |
| in (0°) | **fused + Wielandt** | 0.914857655 | 8 | 28 | 40 | **95.5** | **26.1** |
| out (180°) | levels + power CMFD | 1.001674204 | 8 | 131 | 674 | 967 | 46.1 |
| out (180°) | **fused + Wielandt** | 1.001674204 | 8 | 32 | 50 | **110** | **26.1** |

Rerun with the final CMFD (shift anchoring and negative zeroing, job
335021): 97.2 s and 110.4 s, same k, no retries. Same k (to 7e-10), **8.0–8.8
times faster, 43 % less device memory**:
transport 4.3 times faster, CMFD eigensolve 12–13 times. Drum worth in 3D
at this mesh: 9,474 pcm (2D/1D, step, same mesh: 9,896 pcm).

What remains in the new 3-D solve: within-group transport 28 s, CMFD
current sweeps 15 s, anisotropic moment sources 10 s, host current folding
8 s, CMFD eigensolve 40 s. Moving the moment-source and current folds to the
device and the SCB kernel's per-level latency (above) are the next items.

## Setup and current folds on large stacked meshes (Takeda)

The first Takeda model 1 runs (2D/1D, n = 10 triangle rows per 5 cm,
dz = 5 to 1.25 cm, 4 × 64 directions, SCB, `sweep="fused"`; [solver
document](sn_2d1d_solver.md#takeda-model-1-equal-terms-with-mpact)) spent
44–109 s in setup, peaked at 25–63 GB on the GPU and up to 193 s in the
CMFD current sweeps, more than the solve itself. Four changes in
`garnet/tri_sn.py`, none of which changes a result:

- **Kahn levels cached per sign pattern.** A direction's dependency DAG
  depends only on the signs of Ω·n on each face orientation (three in 2-D,
  plus the axial sign on prisms). Directions with the same sign key reuse
  one level list (`_topological_sweep_levels(..., keys=)`); the three edge normals
  are 120° apart, so any planar quadrature has 6 keys (more only for
  directions parallel to an edge).
- **Lazy levels-engine tables.** Under `sweep="fused"` the per-level gather
  tables (`_levels`, `_lv_oe`, `_lv_out`, the `IF` and `work` buffers) are
  built only if a path that needs them runs (the hybrid interface source);
  they are properties backed by a deferred builder.
- **Vectorised corner build.** `_build_corners` loops over the triangle
  types instead of the cells (identical on all 16 arrays, vacuum and
  periodic, with inactive cells).
- **SCB current fold on the device.** `_scb_currents_dev` folds the angular
  flux into face currents per (triangle type, corner, face) family,
  `J[cells, corner, face] = a_out ψ_own + a_in ψ_nbr`, in chunks of
  131,072 cells, instead of moving ψ to the host. It applies when the face
  normals are uniform per family (the structured lattice), else the host
  fold runs.

After: setup 1.6–3 s, peak GPU memory 2.6–10 GB on the same runs, CMFD
current sweeps 4 s where they took 193 s. Every run converges in the same
outers with the same k.

**Corner sums past 2³¹ values.** At 3.5 M prisms (Takeda n = 10,
dz = 0.25 cm, or n = 20, dz = 1 cm) with 256 directions, the SCB angular
flux has 2.66e9 entries, and both runs died in the first sweep with
`CUDA_ERROR_ILLEGAL_ADDRESS`. The fused kernel indexes with 64-bit offsets;
the fault is CuPy 13.6's CUB segmented reduction behind
`xp.sum(psi.reshape(M, K, 3), axis=2)`, which uses 32-bit offsets. Isolated
on GH200 (job 358485): 1.33e9 entries sum correctly, 2.66e9 fault, the same
sum in direction chunks is correct. `tri_sn._corner_sum` now reduces in
direction chunks of at most `_REDUCE_LIMIT = 2**31 − 1` input entries (one
call below it), in both the levels and the fused paths.
`test_chunked_corner_sum_reproduces_the_single_reduction` lowers the limit
to 5 directions per chunk (M = 32, so a remainder chunk) and requires the
same k and flux; skipping the last or the remainder chunk breaks the
eigensolve.

Verification: `test_gpu_scb_current_fold_on_device_equals_host_fold`
(`tests/verification/test_fused_sweep.py`) compares the device fold with
the host fold on a random flat ψ, also with `chunk=5`. With the inflow
term dropped from the device fold it fails (GH200, job 349751). The full
tri-S_N, 2D/1D, axial and transient test files on GH200 with these changes,
including the chunked corner-sum test: 326 passed, 2 deselected, 6.5 min
(job 353221).

## Memory on large prism meshes

The pin-resolved HP-MR ran out of 96 GB at refine 16 (2,059,680 prisms, 48
directions) and at refine 8 with 3 x 24 angles (515,640 prisms, 144 directions,
second solver of a script). Bytes on the GPU, six corners, corner form, P0,
11 groups, 95 cross-section fields:

| Array | Before | Now |
|---|---|---|
| per direction and prism | | |
| gather indices and weights of the levels sweep | 248 | 0 |
| its work buffers | 296 | 0 |
| source per corner, for time steps only | 48 | 0 |
| angular flux | 48 | 48 |
| cell means and order of the fused sweep | 14 | 6 |
| per prism | | |
| cross sections kept for the corners | 4560 | 760 |
| DSA matrices of all groups | 1350 | 1350 |
| one set of corner fluxes, all groups | 528 | 528 |
| sets of corner fluxes at the peak of the mixing (history of six) | 28 | 18 |

Refine 16: about 96 GB at the third or fourth mixing before (the log: 96.2 GB
allocated). Measured since, on a GH200 (memory of the device in use, 2026-12-31):

| Pin-resolved core | Prisms | Memory (GB) | Solve (s) |
|---|---|---|---|
| refine 8, 20 layers, before / now, same k | 515,640 | 35.5 / 15.7 | 163 / 130 |
| refine 8, 20 layers, 3 x 24 angles | 515,640 | 18.3 | 177 |
| refine 16, 20 layers | 2,059,680 | 40.9 | 359 |
| refine 16, 20 layers, 3 x 24 angles | 2,059,680 | 51.2 | 518 |
| refine 16, 40 layers, `cmfd_coarsening=16`, `cmfd_coarsening_z=2` | 4,119,360 | 76.3 | 588 |

With 40 layers or more and no such block size, the per-cell Wielandt CMFD adds its
Krylov vectors, 2 x 60 fields of G values per active cell after a stall: the
homogenized core at refine 12 with 60 layers (2,851,200 prisms) takes 89.6 GiB of 95.6, the
largest that fits. It did not fit while the vectors covered the whole raster.

- The prism level tables, work buffers and the source per corner are deferred,
  as in 2-D: `sweep="fused"` never builds them. The levels sweep refuses more
  than 2^31 - 1 angular flux values, which its 32-bit indices cannot address.
- `_cfield` keeps one value per prism and repeats it at every use.
- `mix_source_history` forms the residual differences two at a time.
- The solver is in no reference cycle: `del solver` frees its arrays at once. A
  script that rebinds the name (`solver = TriSNTransportSolver(...)`) still holds
  both while the second is built: delete the first before.

What scales with directions is now the angular flux itself. The next step would
be to reduce it direction by direction inside the kernel (flux, moments and
currents), which leaves a few directions in memory; the mixing history could
move to the host.

**Tall meshes and the host LU.** HP-MR with 40 layers ended in a segmentation
fault after 48 minutes: no CMFD block size fitted, so every group's CMFD was
factorized on the host. Since then such meshes take the Wielandt CMFD
(`cmfd_wielandt`). SciPy's SuperLU counts the entries of the factors with 32
bits; measured with 40 layers, L + U has 6.2e6, 7.6e7 and 2.3e8 entries at
refine 1, 2 and 3 (13,200, 52,800 and 118,800 prisms, 65 s for the last), which
extrapolates to 2e9 to 4e9 at refine 8. A CMFD that still factorizes more than
200,000 prisms (adjoint, `cmfd_solver="lu"` with stated blocks of one cell) warns.
