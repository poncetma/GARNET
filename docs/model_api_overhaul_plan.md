# Plan addition: final check and overhaul of the model API

Status 2027-01-01: written ("Findings" below); the full suite with all of it is still to run.

**Goal:** everything added to the solvers since about 2026-12-22 is reachable
from the model API with a typed setting, has the intended default there, and is
documented. `docs/model_api_expansion_plan.md` set the design rules; they hold.

## Gaps already seen

- `SN` has no field for `scb_form`, the sweep (`fused` or `levels`) or the CMFD
  block size. Its text on the GPU's default engine predates the fused sweep.
- `SN2D1D` has no field for `axial_diffusion_limit` (only `solver_kwargs`).
- The Wielandt shift and float32 are untyped keywords, although on the 3-D HP-MR
  the shift decides whether the moment methods converge in reasonable time.
- `docs/model_api.md` and the user guide do not mention these settings.

## Steps

1. **Inventory.** From the changelog and the solver constructors, list every
   option, default and method added or changed since 2026-12-22, and whether each
   model class reaches it: `Model`, `CylindricalModel`, `TriReactor`,
   `HexLattice`, `MeshModel`; steady, transient, stepper, coupled, SPH, noise.
2. **Defaults.** Solve the same small case through the model API and through the
   solver; both must use the same settings and give the same k. Any deliberate
   difference is written down.
3. **Typed settings.** Fields for the gaps above in `SN` and `SN2D1D`, and one
   small option set for the eigenvalue iteration (shift, precision, acceleration).
   Rarely used options stay in `solver_kwargs`.
4. **Consistency.** Same names, order and error messages in every model class;
   former names become deprecated aliases. A setting an engine lacks raises.
5. **Carry-over.** Model data (axial limits, drum rims, SPH factors, boundary
   laws) survives `with_materials`, `refine`, `to_model` and transients.
6. **Results.** `ReactorResult` takes the common fields of the postprocessing
   module (`docs/postprocessing_plan.md`).
7. **Tests.** One case per method and model class, each option seen to reach the
   solver, each test broken on purpose first. Capability sweep and tables renewed.
8. **Documentation.** Model API page, user guide, examples and changelog.

## Findings of steps 1 and 2 (2027-01-01)

HP-MR, 11 groups, drums in; 2-D refine 2 and 3-D refine 1 with 10 layers; CPU.

- **At equal tolerances the model API and the solver give the same k, bit for bit** (diffusion, SP3,
  SP5, SDP1, SDP2, S_N in 2-D; diffusion, SP3, SDP1 in 3-D), axial limits and streaming channel included.
- **The default tolerances differ.** `steady()` takes `tol_k=1e-6`, `tol_source=1e-5`, the solvers 1e-7 and
  1e-6. Error in k at the defaults, model / solver, pcm: 2-D at most 0.14 / 0.06, 3-D diffusion 0.42 / 0.02,
  3-D SDP1 1.10 / 0.09; iterations about 1.5 times as many.
- **The Wielandt shift pays on this core.** At the model's default tolerances, plain / shift 0.05 /
  shift 0.3, inner iterations: 2-D diffusion 15,228 / 6,390 / 5,754, SP3 14,513 / 8,360 / 7,315,
  SP5 22,371 / 11,259 / 8,396, SDP1 16,292 / 8,906 / 5,916, 3-D diffusion 5,217 / 1,683 / 1,352; outers
  98 to 182 against 6 to 10; the error in k at most 0.06 pcm, 0.42 without. On two-group cores without
  upscatter it costs time (1.4 to 1.6 times on a GPU, FEMFFUSION record).
- **Untyped transport options in use** (files of examples, tools, studies and docs that set them): `inner` 15,
  `sweep` 12, `scb_form` 10, `cmfd_solver` 10, `cmfd_coarsening` 9, `cmfd_eigen` 6, `cmfd_cells` (the mesh
  engine's name for the block size) 6; of the moment methods `dtype`, `wielandt_shift`.
- **GPU** (GH200, plain / automatic shift, s): HP-MR refine 4: diffusion 14.0 / 2.7, SP3 18.1 / 3.9, SDP1 19.2 / 5.5; refine 8:
  41.5 / 6.7, 48.5 / 9.2, 73.7 / 15.0. C5G7 2-D refine 8: 5.8 / 5.2, SP3 8.6 / 6.1; C5G7 3-D refine 2: 1.3 / 1.2, SP3 1.6 / 2.0.
  IAEA-3D, no upscatter: unchanged.
- **Memory of the shift:** its solves take 3 to 8 iterations, so restart 10 repeats restart 20 (24 copies of the flux for
  44); the vectors hold the core's cells only; they are freed when the solve ends.
- `cmfd_coarsening` defaults to 1 in Cartesian S_N and to "auto" on triangles and in 2D/1D.
- `SN.n_polar=None` is the geometry's default, `SN2D1D.n_polar=None` raises.
- `MeshModel` has no `n_groups`, `mix_material`, `mix_weight`, `field_map`, `boundary_conditions`; `TriReactor`
  has no `boundary_conditions`. `HexLattice` solves only through `steady` and `drum_worth`; transients,
  steppers, coupled runs and SPH go through `build()`.
- `docs/model_api.md` covers the shift, float32 and the S_N block size; `sweep` and `scb_form` are missing there.

Decided by the maintainer (2027-01-01): the shift is automatic (0.3 with upscatter), `steady()` takes the solvers'
tolerances, former names stay for one release. Found in step 5: refining an SPH-corrected model lost its boundary
factors, and replacing a drum material missed the blended rim cells (both corrected, see the changelog).

**Order:** after the solver commits, the 2D/1D default for the HP-MR and the
postprocessing module, since all three change what the API must expose.

## One HP-MR builder (done, 2026-12-31)

`garnet.benchmarks.hpmr_core` returns the core as a model and `hpmr_problem` its parts, in
place of seven builders; these are deprecated names now, to be removed in a later release.
Every problem is bit for bit that of the former builder (118 cores compared), so no stored
result had to be computed again. Notebooks and the control-drums skill still use the
former names.

## Risks

- Changed defaults move results: each one is listed with its effect on k.
- Too many fields: only options a user has a reason to set become typed.

## Open decisions

- Wielandt shift for diffusion, SP_N and SDP_N by default on large multigroup
  cores (recommended if the inventory cases confirm it), or only on request.
- Deprecated aliases: one release (recommended), or removed at once.
