# Plan addition: final check and overhaul of the model API

Status 2026-12-30: proposed, not started. Last step before the work of
mid-to-late December is closed.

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
