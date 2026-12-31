# HP-MR microreactor: behavioural verification

The primary artifact is [hpmr.pdf](hpmr.pdf) (14 pages): absorber-area
exactness (centroid raster vs polar volume mixing), 2-D mesh ladders of k and
all-drum worth, worth curves against drum angle, single-drum symmetry, 3-D
extrusion and the unstructured-wedge cross-check, 3-D flux and power
distributions (S_N, with 2D/1D and diffusion against it), hanging-node local
refinement, pin-resolved assembly geometry, cell / pin power maps, and the
11-group reconstructed pin powers against the committed pin-resolved S_N
reference (`garnet/benchmarks/data/hpmr_pin_power_sn_r16.npz`), their
orientation on a drum state without symmetry (`asym1`, against its own S_N
reference since 2026-12-07; the earlier pin-resolved diffusion reference is
kept as a comparison column), and the per-group form functions with fixed-k
fuel-zone SPH (Kumar et al. 2026) against the net-absorption S_N reference
(`hpmr_pin_power_sn_r16_net.npz`), with what in that workflow is circular,
including the footprint orientation on `asym1`. SPH-DF and interpolation
between drum angles are not in this report yet: see "Open investigations" in
`../../../OPEN.md`. Placeholder 2-group data (behaviour
only); the pin maps and the 3-D distributions use the vendored 11-group library.
Published geometry (air in the central cell and around the drums) since
2026-12-30; numbers the report marks "former geometry" were not recomputed.

```bash
make PYTHON=python                        # figures, tables and PDF from data/
make data PYTHON=python                   # rerun every section (~30 min, one thread)
python run_cases.py ladder2d worth        # or a subset of sections
```

Sections of `run_cases.py` -> `data/<section>.json`: absorber, ladder2d,
worth, symmetry, threed, unstructured3d, localrefine, assembly, powermap, pinref (~1 min),
orient (~1 min), kumar (~20 s), kumarasym (~20 s). All were
rerun on 2026-12-30 for the published geometry.

`threed` and `unstructured3d` were rerun on 2026-12-31 with the axial
diffusion limits.

## Flux and power distributions

**Provisional (31 December 2026): homogenized assemblies, 2.6 cm cells, axial
diffusion limits as of this date; to be redone if these change.**

```bash
python make_fields.py DIR              # check, reduce, render (~1 min, needs garnet[viz])
python make_fields.py DIR --selftest   # each check must fail on a broken input
make PYTHON=python                     # figures fields_* and the PDF, from data/ alone
```

DIR holds the solutions, which are not in the repository (365 MB): for METHOD
`sn`, `sn-2d1d`, `diffusion` and ANGLE 0, 180 (`sn` also 90) the files
METHOD-ANGLE.vtu, METHOD-ANGLE.json and, for `sn`, METHOD-ANGLE-angular.vtu.
To redo them: `build_hpmr3d(6, 40, ANGLE, hpmr_endfb8_builtin(True),
absorber="polar")`, `.to_model().steady(METHOD, tol_k=1e-7, tol_source=1e-6)` on
a GPU (S_N and 2D/1D with `n_polar=2` and the azimuths of the run; diffusion
takes the core's axial limits by itself), then `steady_view(result).to_vtk(...,
fields=["flux", "power", "material", "absorber"], total_power=2e6)`,
`.to_vtk(..., fields=["flux", "angular"], groups=[0, 5, 10])` and
`.to_json(path, 2e6)`. If the solutions change, so do the reference k values
`K_REF` in `make_fields.py`.

Tests covered: `tests/benchmarks/test_hpmr.py`, `test_hpmr_3d_mesh.py`,
`test_local_refine.py`, `tests/verification/test_drum_absorber.py`,
`test_hpmr_assembly_pin_power.py`, `test_hpmr_zones.py`.
