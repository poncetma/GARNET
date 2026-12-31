"""SPH on the 2D HP-MR, TriSP3 as the transport reference (slow, full-core).

The HP-MR cross sections are already assembly-homogenized, so on this mesh SPH
is not correcting a spatial homogenization -- it is folding the SP3-vs-diffusion
*angular* difference into the diffusion constants. That difference lives almost
entirely in the near-black B4C drum arc, whose self-shielding plain diffusion
misses (it over-counts the absorption). SPH generates a per-material factor that
makes coarse TriDiffusion reproduce the TriSP3 eigenvalue and region rates.

The arc is the exact-area polar absorber (volume-mixed into the drum cells), as
in the drum-worth tests of test_hpmr.py. The mix is passed consistently to both
solvers, to the homogenization and to the region averages. Dropping the mix from
the reference or the coarse solve makes the factor solve diverge; dropping it
from the homogenization or the region average raises.

The core has a vacuum boundary, so the factors are solved with the eigenvalue
fixed at the reference and no normalization (Laboure et al. 2019, Sec. 3.2), as
Griffin does. The outer Be reflector, which carries the vacuum face, is not
corrected: correcting it lets a common rescaling of every factor of a group act
as a boundary coefficient, and the fit then moves all fast factors to ~0.26 to
absorb a 10 pcm mismatch (SPH audit 2026-11-13, Sec. 10.2 part G).

PUBLISHED GEOMETRY (since 2026-12-30; everything below was measured on the
former one, whose limits test_hpmr_sph_reference_families.py still uses).
Measured with SP3, refine 4 in / out and refine 8 in / out: gap to diffusion
-104.4 / +30.1 / -125.9 / +27.0 pcm; absorber thermal factor 0.7575 / 0.5242 /
0.6952 / 0.5567, its ratio to fuel 0.858 / 0.551 / 0.838 / 0.626; |level - 1|
0.117 / 0.048 / 0.170 / 0.111; non-absorber ratio off 1 by 0.106 / 0.061 / 0.142 /
0.053; Be reflector flux off by 5.8 / 4.8 / 8.8 / 7.7 %.
The fit takes 16 (in) and 18 (out) coarse solves by continuation, at most 30 here.
The former search (method="hybr") took 48 at best, or stalled 15 to 92 pcm off
after 300 to 700, in other cases on another machine.
The limits are wider than before, so they were broken again (refine 4, drums in):
no factor on Sigma_a: rates 7.6 % off (rtol 1e-6); zero-flux boundary: reflector
9.8 % off (6.5 %), non-absorber 0.160 (0.12); reflector corrected and D / mu: the
fit does not converge; raster arc: absorber factor 0.7724 (0.7575 +- 0.005).

What is asserted, and why (V&V review 2026-12-04, items M9/M10):

* k is an INPUT of fixed-k SPH, so "corrected k = reference k" only checks the
  factor solve. The test instead re-solves the coarse problem with the returned
  corrected materials and checks what SPH has to reproduce: every corrected
  region's absorption and production rate, per group, against the reference
  (rtol 1e-6), and the rates of the region it does NOT correct (the Be
  reflector), which no condition of the fit imposes.
* The factors split into a per-group LEVEL and gauge-invariant RATIOS. Under
  D~ = mu D, multiplying every corrected factor of group g by c (flux / c) leaves
  every corrected cell's equation unchanged; only the interface with the
  uncorrected reflector sees it. That level is therefore a near-gauge: resetting
  it so the fuel factors are 1, ratios kept, moves k by +1.1 pcm drums in and
  +18.7 pcm drums out (refine 4). It is what the fit spends on the last pcm of
  k, so |mu_fuel - 1| measures the level, not the fuel. The physics is in the
  ratios mu_i / mu_fuel: flux-volume SPH over the same regions (a different
  formulation, fuel factors 0.98-1.00, k off by +9 / +30 pcm) gives central /
  fuel ratios within 0.006 and drum-Be / fuel within 0.04 of the fixed-k ones
  (absorber thermal 0.799 vs 0.801 drums in, 0.751 vs 0.817 out).
  The former bound |mu - 1| < 0.1 on fuel, central and drum Be mixed the two:
  drums in it held (0.082), drums out it failed (0.103-0.109 at refine 4-12)
  only through the level (fuel thermal 0.897), while the ratios stayed within
  0.076. It is replaced by
    - ratios of central and drum Be to fuel within 0.1 of 1 (both states,
      refine 4-12, SP3/SDP1/SDP2: 0.059-0.083). These are weakly absorbing,
      diffusive materials: the ratio is, to first order, the inverse of the
      uncorrected-diffusion rate error between them and the fuel (up to 6.5 %,
      central fast group), not a correction of the arc;
    - the level |mu_fuel - 1| < 0.15 (measured 0.055-0.109), a guard against
      the fit using the vacuum face as a lever (reflector corrected: fast
      level 0.257 drums in, 0.271 out);
    - the absorber's thermal ratio below 0.85 (0.69-0.83): diffusion
      over-absorbs in the near-black arc;
    - the absorber's thermal factor at its measured value +-0.005. The value is
      NOT mesh-converged (drums in 0.735 / 0.728 / 0.695 / 0.670 at refine
      4 / 6 / 8 / 12, drums out 0.733 / 0.695 / 0.652 / 0.622): the finer
      mesh resolves the 1 cm arc and the SP3-diffusion gap grows (43 -> 75
      pcm drums in). The tolerance pins the value to this mesh and arc model:
      the centroid-raster arc moves it by +0.024 (in) / -0.015 (out) and one
      mesh step by 0.007 or more; the factor-solve residual is 1e-14.
    The numbers in this docstring are those of the dedicated SP3 block with
    the per-moment vacuum term. Since 2026-12-16 the reference is
    TriSP3UEigenSolver with its default coupled Marshak vacuum: absorber
    thermal factor 0.7413 / 0.7001 drums in, 0.7590 / 0.6795 out at refine
    4 / 8; thermal ratio to fuel 0.801 / 0.752 in, 0.839 / 0.752 out (bound
    0.85); diffusion gap -43.9 / -65.2 pcm in, +52.3 / +50.4 out.
* Uncorrected Be reflector rates within 4 % of the reference (measured: fast
  0.2 %, thermal 1.0-1.2 % drums in, 2.1-2.7 % drums out, refine 4-12). They
  follow from the corrected interior; uncorrected diffusion is off by up to
  4.9 % there.

Broken on purpose (refine 4, drums in / out, monkeypatched in a scratch
script; every case fails, first failing assertion and margin):
  * SPH factor not applied to Sigma_a in the corrected materials (the fit
    still converges, on other factors): corrected-region rate 8.1 % / 7.2 %
    off against rtol 1e-6;
  * coarse model with a zero-flux instead of a vacuum boundary: reflector
    thermal flux 12.1 % / 8.2 % off (bound 4 %); absorber factor 0.836 / 1.034;
  * Be reflector corrected too: reflector flux 315 % / 293 % off, fuel fast
    level 0.257 / 0.271 (bound |mu - 1| < 0.15);
  * D~ = D / mu (the pre-audit convention): non-absorber ratio 0.103 / 0.172
    (bound 0.1); absorber factor 0.481 / 0.620;
  * centroid-raster arc: absorber factor 0.760 / 0.718 (0.735 / 0.733 +- 0.005).

Marked slow: a full-core SP3 solve plus a Newton-iterated sequence of
diffusion solves; refine 4 takes ~6 s per state, refine 8 ~40 s on one CPU
thread. Run with `pytest -m slow` (or unmarked in the nightly suite).
"""
from types import SimpleNamespace

import numpy as np
import pytest

from garnet import (TriDiffusionEigenSolver, TriSP3UEigenSolver, flux_weighted_homogenize,
                    region_average, sph_correct)
from garnet.benchmarks import hpmr_problem
from garnet.benchmarks.hpmr import (BE_REFLECTOR, CENTRAL, DRUM_ABSORBER, DRUM_BE, FUEL,
                                    hpmr_material_regions)

# corrected regions: everything but the void and the vacuum-facing Be reflector
INTERIOR = (FUEL, CENTRAL, DRUM_BE, DRUM_ABSORBER)
NON_ABSORBER = (CENTRAL, DRUM_BE)
THERMAL = -1

TIGHT = dict(tol_k=1e-9, tol_source=1e-8)


def run_sph(p, reference_cls=TriSP3UEigenSolver):
    """Fixed-k SPH of coarse TriDiffusion against ``reference_cls`` on ``p``.

    One region per material type (the air around a drum counts as its body); the mixed arc fraction goes to the
    DRUM_ABSORBER region (mix_region_map defaults to mix_material).
    """
    p, region = hpmr_material_regions(p)
    dV = p.grid.cell_volume
    common = dict(active=p.active, mask_bc=p.mask_bc)
    mix = dict(mix_material=p.mix_material, mix_weight=p.mix_weight)

    ref = reference_cls(p.grid, p.materials, p.material_map, **common,
                        **mix).solve(**TIGHT)
    dif = TriDiffusionEigenSolver(p.grid, p.materials, p.material_map, **common,
                                  **mix).solve(**TIGHT)
    assert ref.converged and dif.converged

    hmats, rflux, _ = flux_weighted_homogenize(
        ref.flux_numpy, p.materials, p.material_map, region, cell_volume=dV, **mix)

    def coarse_solve(materials):
        r = TriDiffusionEigenSolver(p.grid, materials, region, **common,
                                    **mix).solve(**TIGHT)
        return region_average(r.flux_numpy, region, cell_volume=dV, **mix), r.k_eff

    corrected = np.isin(np.arange(len(hmats)), INTERIOR)
    out = sph_correct(hmats, region, rflux, coarse_solve, normalization="none",
                      k_ref=ref.k_eff, sph_regions=corrected, tol=1e-7)
    return SimpleNamespace(k_ref=ref.k_eff, k_dif=dif.k_eff, out=out, hmats=hmats,
                           rflux=rflux, corrected=corrected, coarse_solve=coarse_solve)


#: limits of the former geometry: reflector flux, |level - 1|, |non-absorber
#: ratio - 1|, absorber thermal ratio
FORMER = dict(reflector=0.04, level=0.15, non_absorber=0.1, absorber=0.85)
#: of the published one, where the fit moves more (see the docstring)
PUBLISHED = {4: dict(reflector=0.065, level=0.13, non_absorber=0.12, absorber=0.87),
             8: dict(reflector=0.095, level=0.19, non_absorber=0.155, absorber=0.85)}


def check_sph(run, absorber_thermal, limits=FORMER):
    """The assertions shared with test_hpmr_sph_reference_families.py (see the
    module docstring for the measured values and the broken-on-purpose margins)."""
    out, ref_phi, hm = run.out, run.rflux, run.hmats
    assert out.converged
    # uncorrected diffusion misses the arc self-shielding (-104 to -126 pcm
    # drums in, +30 out; former geometry -44 to -75 and +48 to +59)
    assert abs(run.k_dif - run.k_ref) * 1e5 > 25.0

    # Re-solve with the RETURNED corrected materials. k is the input of the fit,
    # so its check is a consistency check of the returned materials only.
    phi, k = run.coarse_solve(out.corrected_materials)
    assert abs(k - run.k_ref) * 1e5 < 1e-3
    lvl = out.flux_scale
    # What SPH has to reproduce: each corrected region's reaction rates, per
    # group, against the reference's (corrected Sigma x coarse flux = reference
    # Sigma x reference flux), and its flux-volume product mu * Phi.
    for i in INTERIOR:
        c = out.corrected_materials[i]
        np.testing.assert_allclose(np.asarray(c.sigma_a) * phi[i] * lvl,
                                   np.asarray(hm[i].sigma_a) * ref_phi[i], rtol=1e-6)
        np.testing.assert_allclose(np.asarray(c.nu_sigma_f) * phi[i] * lvl,
                                   np.asarray(hm[i].nu_sigma_f) * ref_phi[i], rtol=1e-6)
        np.testing.assert_allclose(out.factors[i] * phi[i] * lvl, ref_phi[i], rtol=1e-6)
    # Not imposed by the fit: the uncorrected Be reflector's flux (and so its
    # rates) follows from the corrected interior.
    np.testing.assert_allclose(phi[BE_REFLECTOR] * lvl, ref_phi[BE_REFLECTOR],
                               rtol=limits["reflector"])

    mu = out.factors
    np.testing.assert_array_equal(mu[~run.corrected], 1.0)
    level = mu[FUEL]                                   # per-group near-gauge
    ratio = mu / level                                 # gauge-invariant
    assert np.abs(level - 1.0).max() < limits["level"]
    assert np.abs(ratio[list(NON_ABSORBER)] - 1.0).max() < limits["non_absorber"]
    # the correction is carried by the absorber's thermal factor
    assert ratio[DRUM_ABSORBER, THERMAL] < limits["absorber"]
    assert mu[DRUM_ABSORBER, THERMAL] == pytest.approx(absorber_thermal, abs=0.005)


@pytest.mark.slow
@pytest.mark.parametrize("refine, angle, absorber_thermal", [
    (4, 0.0, 0.7575), (4, 180.0, 0.5242),
    (8, 0.0, 0.6952), (8, 180.0, 0.5567),
], ids=["r4-in", "r4-out", "r8-in", "r8-out"])
def test_sph_folds_sp3_self_shielding_into_hpmr_diffusion(refine, angle, absorber_thermal):
    # angle 0: drums inserted, the arc faces the core (maximal self-shielding);
    # angle 180: drums withdrawn, the arc faces the reflector's vacuum boundary.
    p = hpmr_problem(refine, drums=angle, data="placeholder")
    run = run_sph(p)
    check_sph(run, absorber_thermal, PUBLISHED[refine])
    assert run.out.iterations <= 30
