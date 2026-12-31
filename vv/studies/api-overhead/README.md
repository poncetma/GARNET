# Model API overhead against the raw solver call (plan PP)

> **HP-MR geometry:** the HP-MR runs here used the geometry before 30 December 2026 (graphite and beryllium where the published core has air). They compare variants on the same problem and were not repeated; absolute k values are not those of today's core.

Status 2026-12-08: **verdict: the model API adds no cost to a solve.** On
GH200 and on an exclusive x86 node every row is within ±1.3 % (GH200) or
noise (x86) of the raw solver call. The model gives the solver the same
inputs, takes the same iterations and returns bit-identical k and flux. The
one remaining extra is `HexLattice.steady()` after a geometry change (row
"cold"): that is the raster and drum-mix build, which the raw path gets for
free because it starts from a built reactor. Two real costs found on the
first run were removed in 3bf0b25 (below).

## Question

`docs/model_api_expansion_plan.md` (item PP): does `problem.to_model().steady()`
cost more than calling the solver class on the same arrays? The model layer
validates inputs, builds the solver, wraps the result and computes the report.
None of that may be a measurable part of a production solve, and none of it
may change a number.

## What `tools/assess_api_overhead.py` measures

For each case, the **model path** (`Model` / `TriReactor` / `MeshModel` /
`HexLattice` `.steady(...)`) and the **raw path** (the eigen solver class on
the same arrays: `DiffusionEigenSolver`, `TriDiffusionEigenSolver`,
`UnstructuredDiffusionSolver`) run with the same tolerances: tol_k 1e-8 and
tol_source 1e-7.

- **cost:** best of 3 wall times, synchronized on GPU, and the overhead
  `model - raw`. The "result s" column is the time to rebuild the result
  object alone, from the raw solver result.
- **accuracy:** the reference is the raw call itself. `dk` is |k_model - k_raw|,
  `flux` is the max relative flux difference. Both must be exactly 0.
- **inputs:** "same" when every solver construction on the two paths saw
  identical arguments. The comparison covers dtype, shape and C/F layout of
  every array and of every material cross section, with arguments bound to
  parameter names. It is recorded by wrapping `_PowerIterationSolver.__init__`
  and `UnstructuredDiffusionSolver.__init__`.
- **its:** "same" when both paths take the same outer and inner iterations.
- `--interleave` alternates the raw and model calls in each repeat, and swaps
  which one goes first each repeat, so drift on a shared node lands on both
  sides.

Breaking it on purpose (2026-12-08): an int32 `material_map` given on the
model path only shows "DIFF" in the inputs column, while k and flux stay
identical. The input check therefore catches a conversion that the result
check misses.

Cases (`--size large`):

| case | sizes | what the model adds |
|---|---|---|
| C5G7 2-D pin-resolved, `Model` | 8, 16 cells/pin | Cartesian path, volume mix |
| HP-MR 2-D, `TriReactor` | refine 16, 32 | triangular path, polar drum absorber |
| HP-MR 3-D, `TriReactor` | refine 4 and 8, nz 40 | 3-D prism path |
| drum-band mesh, `MeshModel` | refine 16, 32, levels 1 | unstructured path |
| `HexLattice.steady`, cached | refine 16, 32, 6 drums | repeated steady on one lattice |
| `HexLattice.steady`, cold | refine 16, 32, 6 drums | cache cleared first: full raster and drum-mix build |

## Results

### Run 2: 3bf0b25 (fixes) at e6c47a9, interleaved

GH200: job 680682 (gmerlin7 gh-hourly, gpu003, NVIDIA GH200 120GB).
x86: job 11986987 (merlin7 daily, cn044, `--exclusive`). Both runs are
interleaved, best of 3. Inputs and iterations are "same" in every row, and dk
and flux are 0 in every row.

| case | size | cells | GH200 raw s | GH200 model s | GH200 overhead | x86 raw s | x86 model s | x86 overhead |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| C5G7, Model | 8 cells/pin | 166,464 | 5.996 | 5.989 | -0.007 s (-0.1 %) | 44.805 | 42.201 | -2.604 s (-5.8 %) |
| C5G7, Model | 16 cells/pin | 665,856 | 12.699 | 12.743 | +0.044 s (+0.3 %) | 774.353 | 772.440 | -1.913 s (-0.2 %) |
| HP-MR 2-D | refine 16 | 84,480 | 0.475 | 0.479 | +0.004 s (+0.7 %) | 3.429 | 3.409 | -0.020 s (-0.6 %) |
| HP-MR 2-D | refine 32 | 337,920 | 0.962 | 0.970 | +0.008 s (+0.9 %) | 45.479 | 45.502 | +0.023 s (+0.1 %) |
| HP-MR 3-D | r4, nz 40 | 211,200 | 0.242 | 0.242 | +0.000 s (+0.1 %) | 7.492 | 7.439 | -0.053 s (-0.7 %) |
| HP-MR 3-D | r8, nz 40 | 844,800 | 0.471 | 0.475 | +0.005 s (+1.0 %) | 97.401 | 97.330 | -0.071 s (-0.1 %) |
| drum-band mesh | r16, levels 1 | 56,994 | 1.254 | 1.254 | -0.001 s (-0.1 %) | 4.243 | 4.270 | +0.027 s (+0.6 %) |
| drum-band mesh | r32, levels 1 | 227,868 | 3.930 | 3.916 | -0.014 s (-0.3 %) | 39.094 | 38.840 | -0.254 s (-0.6 %) |
| HexLattice, cached | refine 16 | 29,184 | 0.359 | 0.363 | +0.005 s (+1.3 %) | 1.128 | 1.148 | +0.020 s (+1.8 %) |
| HexLattice, cold | refine 16 | 29,184 | 0.356 | 0.472 | +0.116 s (+32.6 %) | 1.139 | 1.397 | +0.259 s (+22.7 %) |
| HexLattice, cached | refine 32 | 116,736 | 0.735 | 0.742 | +0.007 s (+1.0 %) | 11.815 | 11.844 | +0.029 s (+0.2 %) |
| HexLattice, cold | refine 32 | 116,736 | 0.738 | 1.154 | +0.416 s (+56.4 %) | 11.879 | 12.833 | +0.954 s (+8.0 %) |

The result build ("result s") is at most 0.0032 s on GH200 (C5G7 16
cells/pin) and 0.0045 s on x86 (HP-MR 3-D r8). Before the fix it was 0.13 s.

The x86 rows with negative overhead (C5G7 8 cells/pin, -5.8 %) are timing
noise of the best-of-3. The iterations are the same, so the work is the same.

k per case (GH200 / x86; the two devices agree to ~1e-12):
C5G7 1.18328970 (8) and 1.18326006 (16); HP-MR 2-D 1.00438568 and 1.00449469;
HP-MR 3-D 0.99649665 and 0.99652827; drum-band mesh 0.83914857 and 0.83916633;
HexLattice 0.83912189 and 0.83916127.

### Run 1: c4ca54f (before the fixes), not interleaved

GH200: job 674761. x86: job 11977133, shared node. Best of 3, raw and model
timed in separate blocks. dk and flux were 0 in every row. The
inputs/iterations columns did not exist yet.

| case | size | GH200 overhead | result s | x86 overhead |
|---|---|---:|---:|---:|
| C5G7, Model | 8 cells/pin | -0.553 s (-7.4 %) | 0.027 | +0.534 s (+1.2 %) |
| C5G7, Model | 16 cells/pin | +0.002 s (+0.0 %) | 0.112 | **+155.2 s (+20.9 %)** |
| HP-MR 2-D | refine 16 | +0.003 s (+0.5 %) | 0.010 | +0.052 s (+1.1 %) |
| HP-MR 2-D | refine 32 | +0.045 s (+4.1 %) | 0.043 | -2.532 s (-4.8 %) |
| HP-MR 3-D | r4, nz 40 | +0.033 s (+12.1 %) | 0.030 | +0.056 s (+0.7 %) |
| HP-MR 3-D | r8, nz 40 | **+0.134 s (+26.8 %)** | 0.132 | **+16.7 s (+16.7 %)** |
| drum-band mesh | r16 | -0.015 s (-1.2 %) | 0.003 | +0.105 s (+2.4 %) |
| drum-band mesh | r32 | -0.021 s (-0.5 %) | 0.011 | -1.123 s (-2.8 %) |
| HexLattice (rebuilds) | refine 16 | **+0.308 s (+80.6 %)** | 0.004 | **+0.748 s (+64.7 %)** |
| HexLattice (rebuilds) | refine 32 | **+1.147 s (+145.8 %)** | 0.015 | **+2.624 s (+20.5 %)** |

The run had three findings:

1. **Result build on GH200 (HP-MR 3-D).** The eager neutron balance, peaking
   and material table cost 0.13 s of a 0.5 s solve. Fix: `ReactorResult`
   computes them on first use, from the copies it already keeps.
   - 81 report fields of 9 result kinds are identical to the eager ones.
   - Editing the model before the report is read does not change it
     (`tests/verification/test_result_report_lazy.py`).
   - Breaking it on purpose: sharing the arrays instead of copying them
     gives an absorbed fraction of 0.903 instead of 0.993, and the test
     catches it.
   - Result: +26.8 % becomes +1.0 %.
2. **HexLattice rebuild.** `HexLattice.steady()` rasterized the sites and
   recomputed the drum mix on every call. Most of that time was the exact
   arc-area loop over every cell. Two fixes:
   - The lattice keeps its last raster and drum mix, keyed on their exact
     inputs. Every `build()` gets its own copies.
   - The drum mix skips cells that cannot meet the absorber arc
     (`garnet.model._may_meet_arc`).

   Checks:
   - Bit-identical over 980 configurations (2946 arrays).
   - Breaking it on purpose: a mirrored wedge in the filter changes 1066
     arrays, and an inner circle 2 % wider changes 294
     (`tests/verification/test_hex_lattice_build_cache.py`).
   - Build at refine 32: 1.66 s becomes 0.58 s cold, 0.003 s repeated, and
     0.40 s after a drum-angle change.
   - The rows are now split into "cached" (+1 %) and "cold" (the build
     itself).
3. **x86 outliers.** These were C5G7 16 cells/pin at +20.9 % and HP-MR 3-D
   r8 at +16.7 %. The input check later showed the same inputs and
   iterations on both paths. On an exclusive node with interleaving they
   are -0.2 % and -0.1 %. They were most likely drift of the shared node,
   which landed on the model block because it ran second.

## Remaining cost

`HexLattice.steady()` after a geometry change pays the build:

- refine 16: 0.12 s on GH200, 0.26 s on x86;
- refine 32: 0.42 s on GH200, 0.95 s on x86.

The raw row does not include this because it reuses a reactor that is
already built. On GH200 the build is large compared with a 0.7 s solve. On
x86 it is 8 % of the solve. A drum sweep changes only the angle: it reuses
the raster and recomputes only the mix (0.40 s at refine 32, CPU). Any
further gain would have to come from the exact arc area. It is not needed
for the API.

Not measured yet: memory. The plan's budget also asks for no extra device
memory beyond what `keep_solver=True` asks for.

## Files

- `data/overhead-{gpu,cpu}-{674761,11977133}.log`: run 1, at c4ca54f
  (`data/PROVENANCE-c4ca54f.txt`).
- `data/overhead-{gpu,cpu}-{680682,11986987}.log`: run 2, at e6c47a9, which
  contains 3bf0b25 (`data/PROVENANCE-e6c47a9.txt`).
- Each log has one JSON `ROW` line per case. Run 2 rows also carry
  same_inputs, same_iterations, interleaved and repeat.

## How to run

```bash
# One case locally (CPU):
PYTHONPATH=. python tools/assess_api_overhead.py --size small --device cpu --interleave --cases HexLattice
# Cluster (stages the tree; tests, full suite, overhead on GH200 and an exclusive x86 node):
bash results/merge-prep/submit_api_checks.sh <name>
```
