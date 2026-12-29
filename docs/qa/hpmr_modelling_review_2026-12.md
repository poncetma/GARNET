# HP-MR modelling in GARNET: review (Part C)

**DRAFT, 2026-12-29.** Numbers marked PENDING wait for running jobs. Scripts, logs and results: `results/code-review-2026-12-15/`
(`c1/` to `c5/`, not in git).

Unless stated otherwise: 2-D HP-MR core, 11 groups, vacuum outside, out-scatter-corrected P0 data, net absorption, corner-form SCB,
4 polar x 16 azimuthal angles. Drums at 0 degrees are in, at 180 degrees out. Worth = 1/k(0) - 1/k(180). "Conforming" means drums meshed
along the B4C arc (`conform_drums`), so that no cell mixes B4C and Be.

## 1. Summary

1. **The mesh and the B4C in cut cells are the largest S_N errors.** The pin-resolved reference used so far for tables (raster refine 16) is
   about 200 pcm high with the drums in and 400 pcm high with them out, and its worth is 100-140 pcm high.
2. **Linear volume mixing of the B4C overestimates the worth** by about 520 pcm with 1.9 cm cells (homogenized core). A transmission-preserving
   mix brings that to about 180 pcm, and to 150 with the drum band split once. Conforming drums avoid the error altogether.
3. **Diffusion and SP_N need the B4C resolved very finely** (48 rings across 1 cm); S_N does not (3 rings are enough).
4. **SPH-DF reproduces k and all zone rates at the table angles. What is left is the interpolation in angle**, and it dominates transients.
5. **Fewer drum sectors interpolate better:** 4 instead of 8 cut the k error by a third and the worst assembly error by 40 %. One sector is
   better still, but has no solution with the drums in (0 and 15 degrees). With 5 degree tables 4 and 8 do equally well.
6. **The hybrid** (discontinuity factors on the sides of the drum hexagons too) **adds nothing** to SPH-DF between table angles.

## 2. Errors by source

| Source | Effect on k, in / out (pcm) | Effect on worth (pcm) | Against |
|---|---|---|---|
| Azimuthal and polar angles, 4x16 to 6x24 or 4x48 | below 1 | below 1 | conforming, homogenized |
| Quadrature 2x12 instead of 4x16 | -6 / +3 (in / out) | +7 | the same |
| Scattering order, P2 to P3 | -2 / -1 | 1 | sph_audit 10.6, raster refine 16 |
| Out-scatter-corrected P0 instead of P2 | +27 / +19 | -8 | the same |
| Be (n,2n) balance not made net | 116 / 686 (size) | about 430 at refine 4 | the same, refine 8 |
| Mesh, pins, conforming, refine 32 | about +200 / +160 | -40 to -80 | extrapolated limit, order 1.55 |
| Mesh and blended B4C, pins, raster refine 16 | about +210 / +400 | +100 to +140 | the same limit |
| Assemblies homogenized without SPH | +3100 / +2900 | -600 | pins, both conforming at refine 32 |
| Linear mix of B4C, cells of 1.9 cm | -422 (75 to 105 degrees) | +517 | conforming, homogenized |
| Drum angle ripple from the mix, 1.9 cm | 39 rms | | the same |
| 3-D (20 cm Be, 16+4 layers) instead of 2-D | | +139 | same plane mesh, 2x12 (7759 against 7620) |

Effects on k are given with the drums in / out. The limits of the pin-resolved core are extrapolated, not computed: 1.0183-1.0184 with the drums in, 1.1118-1.1122 out, worth 8247-8287.

## 3. Drums on the mesh

Worth of the homogenized core, refine 8 (cells of 1.9 cm), conforming value 7558 pcm:

| B4C in cut cells | Uniform | Drum band split once |
|---|---|---|
| linear (default) | 8075 | 7849 |
| flux-weighted | 7848 | 7748 |
| transmission-preserving | 7738 | 7705 |

- Conforming drums are converged with 48 sectors and 3 absorber rings (5 pcm or less to 192 and 12).
- The transmission-preserving mix leaves a ripple of 22 pcm rms in angle, against 39 for the linear one, both at refine 8.

## 4. Drum worth by method

Homogenized core, conforming drums, 2-D:

| Method | Mesh | Rings | Worth (pcm) | Difference to S_N, same mesh |
|---|---|---|---|---|
| S_N | refine 4 / 8 / 12 | 6 | 7612 / 7558 / 7585 | |
| diffusion | refine 4 / 8 | 48 | 7887 / 7958 | +275 / +400 |
| SP3 | refine 4 | 12 / 24 | 7410 / 7569 | not converged in rings |
| SP3 | refine 4 / 8 | 48 | 7592 / 7662 | -20 / +104 |
| SP5 | refine 4 / 8 | 48 | 7567 / 7637 | -45 / +79 |
| SDP1 | refine 4 / 8 | 48 | 7576 / 7646 | -36 / +89 |
| SDP2 | refine 4 / 8 | 48 | 7559 / 7629 | -53 / +71 |

- SP_N and SDP_N remove most of the diffusion error in the worth: about 1 % off S_N on refine 8, against 5 %. From 48 to 96 rings
  the worth changes by 2 pcm. The S_N worth itself still moves by up to 54 pcm between refine 4, 8 and 12.
- Steepest slope: 67 pcm per degree between 67.5 and 75 degrees.
- One inner drum in, all others out: 680 pcm; one outer drum: 392. Inner ring 5460, outer ring 2836.
- **No comparison with published worths:** the reports found could not be read here.

## 5. SPH-corrected diffusion

Refine-8 raster node, against the reference the tables were made from, so the reference's own error (section 2) comes on top. Between table
angles (midpoints):

| Correction | Drum sectors | Table step | k rms / max (pcm) | Worst assembly | Pin rms / worst pin |
|---|---|---|---|---|---|
| none | 8 | 15 | 309 / 496 | 1.18 % | 0.84 / 7.5 % |
| flux-volume SPH | 8 | 15 | 266 / 533 | 1.30 % | 0.90 / 7.8 % |
| SPH-DF | 8 | 15 | 120 / 158 | 1.29 % | 0.90 / 7.8 % |
| SPH-DF | 4 | 15 | 82 / 124 | 0.76 % | 0.64 / 9.3 % |
| SPH-DF | 1 | 15 | 31 / 56 | 0.48 % | 0.56 / 11.5 % |
| hybrid | 8 | 15 | 127 / 165 | 1.39 % | 0.97 / 8.1 % |
| hybrid | 4 | 15 | 84 / 117 | 0.83 % | 0.66 / 8.0 % |
| SPH-DF | 8 | 30 | 415 / 680 | 4.67 % | 2.92 / 25.8 % |
| SPH-DF | 1 | 30 | 150 / 247 | 1.46 % | 1.46 / 20.4 % |
| SPH-DF | 4 | 5 (75-90 only) | 46 / 57 | 0.32 % | 0.48 / 5.0 % |
| SPH-DF | 8 | 5 (75-90 only) | 51 / 68 | 0.33 % | 0.48 / 5.0 % |

- At the table angles SPH-DF is exact. Without correction k is 432 pcm and the assembly powers 4.5 % off there; with flux-volume SPH k is
  488 pcm off, because the leakage is not preserved.
- **At 5 degrees most of the remaining k error is the reference's own mesh ripple:** its midpoints lie -59, +8 and +37 pcm off the line between
  their neighbours, the tables only -8 to -22 pcm.
- **One sector fails with the drums in.** The factor of the Be layer behind the drum is 11 at 45 degrees, 66 at 30 and at its cap at 15 and 0:
  B4C spread over the whole ring keeps thermal neutrons from a layer that the real drum leaves open. The one-sector rows above contain
  these two unconverged entries (the midpoints at 7.5 and 22.5 degrees).
- Generation time 1.3-2.6 % low, effective delayed fraction within 0.35 %.
- **2-D factors in the 3-D core:** k is 548, 318 and 293 pcm low at 0, 90 and 180 degrees (uncorrected: +214, -1153, -1123), worst assembly
  1.0 %. The S_N reference (8+2 layers) is not converged in height.

### Drum transients

All drums from 90 to 82.5 degrees in 1 s, then held to 10 s. 82.5 degrees lies halfway between table angles, the worst case. Reference: point
kinetics with the S_N k(angle), -577 pcm. "Table" is the part of the error that the tables cause.

| Table | Reactivity (pcm) | Power error at 1 s / 10 s | Table | Space-time |
|---|---|---|---|---|
| 4 sectors, 15 degrees | -659 | -8.1 / -11.3 % | -7.2 / -10.6 % | -0.9 / -0.9 % |
| 8 sectors, 15 degrees | -689 | -10.4 / -14.6 % | -9.6 / -13.9 % | -0.9 / -0.9 % |
| 8 sectors, 30 degrees | -1128 | -34.9 / -45.6 % | -33.9 / -44.8 % | -1.5 / -1.4 % |
| 1 sector, 15 degrees | -596 | -2.6 / -3.3 % | -1.7 / -2.6 % | -0.8 / -0.8 % |
| 4 sectors, 5 degrees | -594 | -2.7 / -3.2 % | -1.9 / -2.4 % | -0.8 / -0.8 % |
| 8 sectors, 5 degrees | -595 | -2.9 / -3.3 % | -2.1 / -2.6 % | -0.8 / -0.8 % |

With 5 degree tables 16-18 pcm of 577 remain, about what the reference's own ripple is worth, and the number of sectors no longer matters.

## 6. Bugs found and fixed

| Commit | Problem | Effect |
|---|---|---|
| d649f9e | One negative SCB value in the B4C discarded the whole CMFD correction of mesh S_N | 180-230 outers instead of about 20; k unaffected |
| 7efd151 | Per-face discontinuity factors on the triangular diffusion operator stopped with a shape error | feature unusable |
| 6f2b175 | Anderson depth 20 too small with factors between zones | slow or no convergence |
| 355c2eb | Mesh areas computed from absolute coordinates | round-off far from the origin |
| 5ba046f, ea6439b | CMFD given up where negative fluxes leave a drift undefined (Cartesian S_N, 2D/1D) | no convergence |
| 0a7bd7f | 2D/1D nodal drift divided by a flux sum that was not positive | "Singular matrix" in C5G7-3D |
| 5a983d8 | Mesh SP_N/SDP_N preconditioned with the diagonal only | GMRES failed on thin B4C rings |

## 7. Records to regenerate

- **SPH-DF tables of the HP-MR:** their references are blended rasters at refine 16. Use conforming drums, or state the error of section 2.
- **SP_N/SDP_N and diffusion worths on conforming meshes with 6 rings:** withdrawn, replaced by section 4.
- **Quoted drum worths from linearly mixed cells above 1 cm:** too high by up to several hundred pcm.

## 8. Proposed changes to the control-drums guidance

1. References for worths and tables: conforming drums, S_N with corner-form SCB, 3 rings or more. For diffusion and SP_N 48 rings.
2. Drum sectors: 4 instead of 8 (the default in GARNET since 2026-12-29; older tables need `n_sectors=8`). One sector only for tables that stay above 30 degrees.
3. Table step: 5 degrees where a transient moves: -2.7 % in power after 1 s and -3.2 % after 10 s with 4 sectors, against -8.1 and -11.3 % at
   15 degrees.
4. Check rho(angle) between table angles before any transient: this, not the kinetics, sets the power error.
5. Do not extend the hybrid to `SphDfTable` and `TransientSolver`.

## 9. Not covered

- Other cross-section libraries; the outer boundary law; P2 on the conforming mesh (mesh S_N is isotropic).
- Comparison with published worths.
- A space-time S_N transient as reference: the "space-time" column above contains the error of point kinetics too.
- Error of the hanging nodes on their own.
