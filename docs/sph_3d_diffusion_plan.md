# Plan: 3-D SPH-corrected diffusion with axial diffusion limits, HP-MR

Status 2026-12-31: decisions made, **low priority**: starts only when the rest of the code development is
in, matured and tested, and on the maintainer's word.

**Question:** does SPH-corrected 3-D diffusion with the axial limit recover S_N's integral and
differential drum worth, power distribution, and global and local transients on the HP-MR?

**Today:** SPH-DF, drum-angle tables and drum transients are 2-D only, with all drums at one angle.
3-D has plain SPH without blended drums. SPH is refused for SP_N.

## Steps

1. **Limit in the fit.** Fit, table and every later solve share one limit, stored with the factors;
   loading factors with another limit raises (mixing them cost 5,500 pcm on a small core).
2. **Zones.** The 2-D zones (fuel hexes, 4 drum sectors, inner/outer split) times axial zones: each
   reflector, thin fuel zones next to it, thicker ones between. No B4C in a zone with a vacuum face,
   which the drums' top and bottom ends need checking for.
3. **Boundary terms.** Reference currents and coarse leakage through the ends as well as the sides;
   boundary factors on both, on the raster and on the refined drum mesh.
4. **Feasibility first.** Drums in, 90 degrees and out at refine 4: does a solution exist, how large are
   the factors, how many solves does it take? **Stop and report here** if a zone has no solution.
5. **References.** Pin-resolved 3-D S_N on the GPU (`build_hpmr3d_pins`), 11 groups, homogenized on the
   zones. Known limits: refine 8 and 12 with 20 layers fit in 96 GB, refine 16 does not with the drums
   out, and 40 layers crashed. So first fix the 40-layer crash and check 20 layers against 40, as the
   axial power near the reflectors needed 80 layers on the homogenized core.
6. **Tables.** Every 5 degrees from 0 to 180, linear in angle; also a synthesis of 2-D factors with
   axial ones, which would be far cheaper. Pin form functions from the same references.
7. **Tests of the four points,** each with and without the limit, and against 2D/1D:
   - integral worth, and differential worth between table angles;
   - zone and assembly power, axial shape, pin power;
   - global transients: all drums turning, and a uniform temperature or density change;
   - local transients: one drum turning, one heated assembly. The table assumes equal angles, so this
     needs factors per drum and its neighbours; it is the most uncertain part.
8. **SP_N, optional.** SPH for SP3 once diffusion works, only if diffusion misses a target.
9. **Record.** Tests broken on purpose first, a V&V report with field figures, drum skill text, user guide.

## Targets against S_N (accepted for the time being)

- k within 50 pcm at table angles and 100 pcm between; integral worth 1 %, differential worth 3 %.
- Assembly power 1 %, zone power 2 %; transient peak power 3 % after equal reactivity is checked.

## Risks

- No SPH solution in some axial or drum-end zones; many more unknowns than in 2-D.
- Pin-resolved 3-D references limit the mesh and the number of angles; S_N transients are expensive: short local cases at refine 4, quasi-static S_N for the rest.

## Decisions (maintainer, 2026-12-31)

- Targets as above for the time being.
- Reference: pin-resolved S_N, not the homogenized core.
- One turning drum is part of the first round.
- Low priority, after the other developments are in and tested.
