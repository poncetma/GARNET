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

## One HP-MR builder (raised by the user, 2026-12-31)

Seven functions build the HP-MR core today: `build_hpmr2d`, `build_hpmr3d`,
`build_hpmr2d_pins`, `build_hpmr3d_pins`, `hpmr_locally_refined_problem`,
`hpmr_locally_refined_mesh` and `hpmr_conforming_problem`. They agree on geometry and
limits, but not on defaults (`absorber="raster"` against the recommended "polar"), arguments or
return values (a problem, a pair, a tuple of four). Six scripts that took a core apart by
hand broke or lost the axial limits when the geometry changed.

Proposal: one `hpmr_core(refine, layers=None, drums=0.0, pins=False, mesh="uniform" | "local" |
"conforming", data="endfb8" | "placeholder", geometry="published")` that returns a model
(`.steady`, `.transient`), exact drum arcs always. The present functions become its inner
parts or thin aliases with a deprecation warning; about 70 scripts and tests move to it in
steps.

Acceptance: for every combination in use, material map, blends, cross sections, limits and k are
identical to the present builders, bit for bit. Then no stored result has to be computed again.
A changed default is chosen explicitly where a script relies on the former one.

## Risks

- Changed defaults move results: each one is listed with its effect on k.
- Too many fields: only options a user has a reason to set become typed.

## Open decisions

- Wielandt shift for diffusion, SP_N and SDP_N by default on large multigroup
  cores (recommended if the inventory cases confirm it), or only on request.
- Deprecated aliases: one release (recommended), or removed at once.
