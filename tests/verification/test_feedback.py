"""Temperature feedback: the hook is inert when off, and the physics has the
right sign, magnitude and structure when on.

The single most likely way to get a feedback law wrong is a sign, and the
second is to scale ``removal`` instead of adding to absorption -- which is
invisible in k but wrong in the spectrum. Both are pinned here.

The k-eigenvalue problem is a 50 x 50 cm 2D core (fuel 37.5 cm square in a
6.25 cm reflector) with vacuum x/y faces and reflective z faces, k = 1.00237.
Near criticality the pcm/K values are those of a real core: Doppler
-1.833 pcm/K at c_D = 1e-3 K^-1/2, expansion -3.039 pcm/K at beta = 1e-4 1/K
(2026-12-04). The earlier 120 x 120 x 1 cm slab with vacuum on the 1 cm z
faces had k = 0.0175, which inflated every pcm/K value ~57x.
"""

import numpy as np
import pytest

from garnet import DiffusionEigenSolver, Grid, Material
from garnet.feedback import (ThermalFeedback, calibrate, measure_pcm_per_K,
                            scale_to, uniform)
from garnet.solver import Fields
from garnet.backend import get_backend

T_REF = 800.0
# x, y vacuum; z reflective: the 1 cm thickness is a 2D slice, not a slab.
BC = ("vacuum", "vacuum", "reflective")


def _materials():
    fuel = Material(name="fuel", diffusion=[1.26, 0.354], sigma_a=[0.0121, 0.121],
                    nu_sigma_f=[0.0085, 0.185], sigma_s=[[0.0, 0.0262], [0.0, 0.0]],
                    chi=[1.0, 0.0])
    refl = Material(name="refl", diffusion=[1.15, 0.90], sigma_a=[2e-4, 5e-3],
                    nu_sigma_f=[0.0, 0.0], sigma_s=[[0.0, 0.045], [0.0, 0.0]])
    return [refl, fuel]


def _problem(n=16):
    grid = Grid(shape=(n, n, 1), size=(50.0, 50.0, 1.0))
    mmap = np.zeros(grid.shape, dtype=int)
    mmap[2:-2, 2:-2] = 1
    return grid, mmap


def _feedback(doppler=1e-3, expansion=None):
    """Fuel-only response: material 0 is the reflector and must not react."""
    return ThermalFeedback(t_ref=[T_REF, T_REF],
                           doppler=[0.0, doppler],
                           expansion=None if expansion is None else [0.0, expansion])


def _factory(grid, mmap):
    def build(xs_update):
        return DiffusionEigenSolver(grid, _materials(), mmap, bc=BC,
                                    device="cpu", xs_update=xs_update)
    return build


def _solve(grid, mmap, xs_update=None):
    return _factory(grid, mmap)(xs_update).solve(tol_k=1e-10, tol_source=1e-9)


# -- the hook is inert when it should be ---------------------------------------

def test_no_hook_and_zero_feedback_are_bit_identical():
    grid, mmap = _problem()
    xp = get_backend("cpu")
    plain = Fields(xp, grid, _materials(), mmap, np.float64)
    zero = Fields(xp, grid, _materials(), mmap, np.float64,
                  xs_update=uniform(_feedback(doppler=0.0), grid.shape, T_REF))
    for name in ("sigma_a", "removal", "sigma_t", "diffusion", "nu_sigma_f", "chi"):
        for a, b in zip(getattr(plain, name), getattr(zero, name)):
            assert np.array_equal(a, b), name


def test_temperature_at_the_reference_is_a_no_op():
    """sqrt(T) - sqrt(T_ref) vanishes at T_ref, so even a large coefficient
    must leave k exactly where it was."""
    grid, mmap = _problem()
    base = _solve(grid, mmap)
    at_ref = _solve(grid, mmap, uniform(_feedback(doppler=5e-2), grid.shape, T_REF))
    assert at_ref.k_eff == pytest.approx(base.k_eff, abs=2e-8)


def test_sigma_a_plus_out_scatter_equals_removal_before_and_after():
    """The invariant that makes additive Doppler correct: feedback must move
    absorption and removal by the SAME amount, leaving out-scatter alone."""
    grid, mmap = _problem(n=8)
    xp = get_backend("cpu")
    mats = _materials()
    out_scatter = np.array([m.sigma_s.sum(axis=1) - np.diag(m.sigma_s) for m in mats])

    for T in (T_REF, 1200.0):
        f = Fields(xp, grid, mats, mmap, np.float64,
                   xs_update=uniform(_feedback(doppler=2e-3), grid.shape, T))
        for g in range(2):
            expected = f.sigma_a[g] + out_scatter[:, g][mmap]
            np.testing.assert_allclose(f.removal[g], expected, rtol=0, atol=1e-15)


def test_only_the_named_materials_respond():
    grid, mmap = _problem(n=8)
    xp = get_backend("cpu")
    plain = Fields(xp, grid, _materials(), mmap, np.float64)
    hot = Fields(xp, grid, _materials(), mmap, np.float64,
                 xs_update=uniform(_feedback(doppler=2e-3), grid.shape, 1200.0))
    reflector = mmap == 0
    for g in range(2):
        np.testing.assert_array_equal(hot.sigma_a[g][reflector],
                                      plain.sigma_a[g][reflector])
        assert np.all(hot.sigma_a[g][~reflector] > plain.sigma_a[g][~reflector])


# -- the physics ---------------------------------------------------------------

def test_problem_is_near_critical():
    """pcm/K is d(1 - 1/k)/dT = (dk/dT)/k^2: far from k = 1 every coefficient
    below is scaled by 1/k^2 and means nothing. Vacuum z faces give 0.017."""
    grid, mmap = _problem()
    k = _solve(grid, mmap).k_eff
    assert 0.99 < k < 1.02, k


def test_doppler_coefficient_matches_first_order_perturbation_theory():
    """The direct central difference must equal the importance-weighted
    absorption change of the documented law,

        alpha = -1e5 c_D (sqrt(T+dT) - sqrt(T-dT)) / (2 dT)
                * <phi*, Sigma_a,fuel phi> / <phi*, F phi>,

    computed from the unperturbed forward and adjoint fluxes and the bare
    material data, not from the hook. The D update (1/D += 3 dSigma_a) is
    switched off so the estimate is complete; the residual is then the
    third-order flux-perturbation term: measured 1.6e-6 relative (2026-12-04),
    tolerance 1e-4. Scaling removal instead of adding to absorption misses by
    +51%; a law linear in T instead of sqrt(T) by a factor ~56."""
    from garnet.quasistatic import _fission_apply

    grid, mmap = _problem()
    solver = _factory(grid, mmap)(None)
    forward = solver.solve(tol_k=1e-10, tol_source=1e-9)
    adjoint = solver.solve(adjoint=True, tol_k=1e-10, tol_source=1e-9)
    phi = [np.asarray(f) for f in forward.flux]
    star = [np.asarray(f) for f in adjoint.flux]
    fuel = mmap == 1
    sigma_a = _materials()[1].sigma_a
    absorption = sum(np.sum(star[g][fuel] * sigma_a[g] * phi[g][fuel]) for g in range(2))
    production = sum(np.sum(s * p) for s, p in zip(star, _fission_apply(solver, phi)))

    c_d, dT = 1e-3, 50.0
    law = (np.sqrt(T_REF + dT) - np.sqrt(T_REF - dT)) / (2.0 * dT)
    expected = -1e5 * c_d * law * absorption / production

    no_d_update = ThermalFeedback(t_ref=[T_REF, T_REF], doppler=[0.0, c_d],
                                  doppler_updates_diffusion=False)
    kw = dict(t_cal=T_REF, dT=dT, tol_k=1e-10, tol_source=1e-9)
    alpha = measure_pcm_per_K(_factory(grid, mmap), grid.shape, no_d_update, **kw)
    assert alpha == pytest.approx(expected, rel=1e-4)

    # With the D update the extra absorption also shortens the diffusion
    # length, cutting leakage: |alpha| drops slightly (measured 0.40%).
    with_d = measure_pcm_per_K(_factory(grid, mmap), grid.shape,
                               _feedback(doppler=c_d), **kw)
    assert 0.0 < 1.0 - with_d / expected < 0.01, with_d / expected

def test_doppler_coefficient_is_negative():
    grid, mmap = _problem()
    alpha = measure_pcm_per_K(_factory(grid, mmap), grid.shape, _feedback(),
                              t_cal=T_REF, dT=50.0, tol_k=1e-10, tol_source=1e-9)
    assert alpha < 0.0, f"hotter fuel must lose reactivity, got {alpha:+.3f} pcm/K"


def test_reactivity_is_linear_in_the_coefficient_amplitude():
    """What justifies fitting the amplitude from a single probe. The genuine
    nonlinearity is second order: a2/a1 - 2 = -3.3e-6 (2026-12-04); the
    tolerance 2e-4 on the ratio sits 60x above it. A response with a part that
    does not scale with the amplitude (an offset of 0.2% of c_D) misses by
    2e-3 (it passed the former 2% tolerance)."""
    grid, mmap = _problem()
    fac, shape = _factory(grid, mmap), grid.shape
    kw = dict(t_cal=T_REF, dT=50.0, tol_k=1e-10, tol_source=1e-9)
    a1 = measure_pcm_per_K(fac, shape, _feedback(doppler=1e-3), **kw)
    a2 = measure_pcm_per_K(fac, shape, _feedback(doppler=2e-3), **kw)
    assert a2 / a1 == pytest.approx(2.0, rel=1e-4)


def test_calibration_hits_the_requested_coefficient():
    grid, mmap = _problem()
    target = -2.5
    cal, measured = calibrate(_factory(grid, mmap), grid.shape, _feedback(),
                              target_pcm_per_K=target, t_cal=T_REF, dT=50.0,
                              tol_k=1e-10, tol_source=1e-9)
    # One linear rescale: the miss is the amplitude nonlinearity, measured
    # 6e-7 relative (2026-12-04); the 0.2%-offset defect of the linearity
    # test misses by 5.3e-4.
    assert measured == pytest.approx(target, rel=1e-4)
    assert cal.doppler[1, 0] > 0.0            # a positive c_D on the fuel...
    assert cal.doppler[0, 0] == 0.0           # ...and still nothing on the reflector


def test_positive_target_is_refused():
    grid, mmap = _problem(n=8)
    with pytest.raises(ValueError, match="must be negative"):
        calibrate(_factory(grid, mmap), grid.shape, _feedback(),
                  target_pcm_per_K=+1.0)


def test_doppler_and_expansion_are_separable_and_additive():
    """Each mechanism alone, then both: the total must be the sum to within the
    genuine second-order cross term, not to machine precision. Measured
    a_both / (a_dop + a_exp) - 1 = -3.6e-6 (2026-12-04), tolerance 1e-4.
    Dropping the Doppler D update only when expansion is also on misses by
    1.5e-3 (it passed the former 5% tolerance); dropping Doppler altogether
    by 38%."""
    grid, mmap = _problem()
    fac, shape = _factory(grid, mmap), grid.shape
    kw = dict(t_cal=T_REF, dT=50.0, tol_k=1e-10, tol_source=1e-9)
    a_dop = measure_pcm_per_K(fac, shape, _feedback(doppler=1e-3), **kw)
    a_exp = measure_pcm_per_K(fac, shape, _feedback(doppler=0.0, expansion=1e-4), **kw)
    a_both = measure_pcm_per_K(fac, shape, _feedback(doppler=1e-3, expansion=1e-4), **kw)
    assert a_exp < 0.0
    assert a_both == pytest.approx(a_dop + a_exp, rel=1e-4)


def test_expansion_scales_every_cross_section_and_inverts_the_diffusion_coefficient():
    grid, mmap = _problem(n=8)
    xp = get_backend("cpu")
    beta, dT = 1e-4, 200.0
    f_expect = 1.0 - beta * dT
    plain = Fields(xp, grid, _materials(), mmap, np.float64)
    hot = Fields(xp, grid, _materials(), mmap, np.float64,
                 xs_update=uniform(_feedback(doppler=0.0, expansion=beta),
                                   grid.shape, T_REF + dT))
    fuel = mmap == 1
    for g in range(2):
        np.testing.assert_allclose(hot.nu_sigma_f[g][fuel],
                                   plain.nu_sigma_f[g][fuel] * f_expect, rtol=1e-13)
        np.testing.assert_allclose(hot.diffusion[g][fuel],
                                   plain.diffusion[g][fuel] / f_expect, rtol=1e-13)
        np.testing.assert_allclose(hot.chi[g][fuel], plain.chi[g][fuel], rtol=0)
    np.testing.assert_allclose(hot.sigma_s[0][1][fuel],
                               plain.sigma_s[0][1][fuel] * f_expect, rtol=1e-13)


def test_per_group_doppler_is_honoured_and_a_wrong_width_is_refused():
    """A (M, G) coefficient lets the resonance range carry the effect while the
    thermal groups do not. A width that is neither 1 nor G would otherwise be
    clamped to the last column, silently mis-weighting every group past it."""
    grid, mmap = _problem(n=8)
    xp = get_backend("cpu")
    fast_only = ThermalFeedback(t_ref=[T_REF, T_REF],
                                doppler=[[0.0, 0.0], [2e-3, 0.0]])
    f = Fields(xp, grid, _materials(), mmap, np.float64,
               xs_update=uniform(fast_only, grid.shape, 1400.0))
    plain = Fields(xp, grid, _materials(), mmap, np.float64)
    fuel = mmap == 1
    assert np.all(f.sigma_a[0][fuel] > plain.sigma_a[0][fuel])       # fast group
    np.testing.assert_array_equal(f.sigma_a[1][fuel], plain.sigma_a[1][fuel])

    wrong = ThermalFeedback(t_ref=[T_REF, T_REF],
                            doppler=[[0.0, 0.0, 0.0], [1e-3, 1e-3, 1e-3]])
    with pytest.raises(ValueError, match="one per group"):
        Fields(xp, grid, _materials(), mmap, np.float64,
               xs_update=uniform(wrong, grid.shape, 1000.0))


def test_runaway_expansion_is_refused():
    grid, mmap = _problem(n=8)
    xp = get_backend("cpu")
    with pytest.raises(ValueError, match="linearization"):
        Fields(xp, grid, _materials(), mmap, np.float64,
               xs_update=uniform(_feedback(doppler=0.0, expansion=1e-2),
                                 grid.shape, T_REF + 500.0))


# -- the hook reaches the other geometries and angular approximations ----------

def test_tabulated_feedback_reproduces_the_library_at_its_nodes():
    """Interpolating the library's branches must return the library's own
    numbers at the tabulation points -- if it does not, the interpolation is
    reading the wrong axis or the wrong node."""
    from garnet import TriDiffusionEigenSolver
    from garnet.benchmarks.hpmr import (_ASSEMBLY_VOLUME_FRACTIONS,
                                       _XS_FUEL_COMPACT, build_hpmr2d,
                                       hpmr_materials_builtin)
    from garnet.benchmarks.hpmr_assembly import PIN_XS_IDS, pin_materials_builtin
    from garnet.benchmarks.hpmr_thermal import (hpmr_endfb8_builtin,
                                               hpmr_tabulated_feedback)
    from garnet.griffin_xs import volume_homogenize

    fb = hpmr_tabulated_feedback()
    p = build_hpmr2d(refine=2, drum_angle_deg=180.0, absorber="polar",
                     materials=hpmr_endfb8_builtin())
    common = dict(bc=p.bc, active=p.active, mask_bc=p.mask_bc,
                  mix_material=p.mix_material, mix_weight=p.mix_weight,
                  device="cpu")

    # The 800 K node is what the unfed materials already are, so the hook must
    # be a no-op there -- the sharpest single check available without the XML.
    t_ref = 800.0
    plain = TriDiffusionEigenSolver(p.grid, p.materials, p.material_map,
                                    **common).solve(tol_k=1e-9, tol_source=1e-8)
    at_node = TriDiffusionEigenSolver(
        p.grid, p.materials, p.material_map,
        xs_update=fb.hook(np.full(p.grid.shape, t_ref)),
        **common).solve(tol_k=1e-9, tol_source=1e-8)
    assert at_node.k_eff == pytest.approx(plain.k_eff, abs=1e-7)


def test_tabulated_feedback_is_monotonic_and_negative():
    from garnet import TriDiffusionEigenSolver
    from garnet.benchmarks.hpmr import build_hpmr2d
    from garnet.benchmarks.hpmr_thermal import (hpmr_endfb8_builtin,
                                               hpmr_tabulated_feedback)

    fb = hpmr_tabulated_feedback()
    p = build_hpmr2d(refine=2, drum_angle_deg=180.0, absorber="polar",
                     materials=hpmr_endfb8_builtin())
    ks = []
    for T in fb.temperatures:
        r = TriDiffusionEigenSolver(
            p.grid, p.materials, p.material_map, bc=p.bc, active=p.active,
            mask_bc=p.mask_bc, mix_material=p.mix_material,
            mix_weight=p.mix_weight, device="cpu",
            xs_update=fb.hook(np.full(p.grid.shape, float(T)))
        ).solve(tol_k=1e-9, tol_source=1e-8)
        ks.append(r.k_eff)
    ks = np.array(ks)
    assert np.all(np.diff(ks) < 0), ks           # hotter is always less reactive
    alpha = 1e5 * (1 / ks[0] - 1 / ks[-1]) / (fb.temperatures[-1] - fb.temperatures[0])
    assert -6.0 < alpha < -1.5, f"{alpha:+.2f} pcm/K is outside the plausible band"


def test_tabulated_feedback_clamps_outside_the_evaluated_range():
    """Extrapolating a resonance-broadening curve past the evaluated range is
    not supported by the data, and a coupling iterate can transiently overshoot,
    so values outside the nodes must clamp rather than run away."""
    from garnet.backend import get_backend
    from garnet.benchmarks.hpmr import build_hpmr2d
    from garnet.benchmarks.hpmr_thermal import (hpmr_endfb8_builtin,
                                               hpmr_tabulated_feedback)
    from garnet.solver import Fields

    fb = hpmr_tabulated_feedback()
    p = build_hpmr2d(refine=2, drum_angle_deg=180.0, absorber="polar",
                     materials=hpmr_endfb8_builtin())
    xp = get_backend("cpu")
    lo, hi = float(fb.temperatures[0]), float(fb.temperatures[-1])
    common = dict(mix_material=p.mix_material, mix_weight=p.mix_weight)

    def build(T):
        return Fields(xp, p.grid, p.materials, p.material_map, np.float64,
                      xs_update=fb.hook(np.full(p.grid.shape, T)), **common)

    for inside, outside in ((lo, lo - 500.0), (hi, hi + 500.0)):
        a, b = build(inside), build(outside)
        for g in range(a.n_groups):
            np.testing.assert_allclose(a.sigma_a[g], b.sigma_a[g], rtol=1e-13)


def test_hook_is_inherited_by_the_triangular_and_sp3_solvers():
    from garnet.benchmarks.hpmr import build_hpmr2d
    from garnet import TriDiffusionEigenSolver, TriSP3UEigenSolver

    p = build_hpmr2d(refine=2, drum_angle_deg=180.0, absorber="polar")
    fb = ThermalFeedback(t_ref=[T_REF] * len(p.materials),
                         doppler=[0.0, 5e-3] + [0.0] * (len(p.materials) - 2))
    hook = uniform(fb, p.grid.shape, 1400.0)
    common = dict(active=p.active, mask_bc=p.mask_bc,
                  mix_material=p.mix_material, mix_weight=p.mix_weight,
                  device="cpu")
    for cls in (TriDiffusionEigenSolver, TriSP3UEigenSolver):
        cold = cls(p.grid, p.materials, p.material_map, **common).solve(
            tol_k=1e-9, tol_source=1e-8)
        hot = cls(p.grid, p.materials, p.material_map, xs_update=hook,
                  **common).solve(tol_k=1e-9, tol_source=1e-8)
        assert hot.k_eff < cold.k_eff, cls.__name__


# -- the HP-MR expansion coefficient is a value, not a flag --------------------

def test_hpmr_expansion_coefficient_is_converted_through_the_density_worth():
    from garnet.benchmarks.hpmr import FUEL
    from garnet.benchmarks.hpmr_thermal import hpmr_feedback

    # beta = -alpha / W: -1 pcm/K on a 2000 pcm density worth is 5e-4 1/K.
    fb = hpmr_feedback(7, expansion_pcm_per_K=-1.0, fuel_density_worth_pcm=2000.0)
    assert fb.expansion[FUEL] == pytest.approx(5e-4, rel=1e-15)
    assert np.count_nonzero(fb.expansion) == 1
    fb2 = hpmr_feedback(7, expansion_pcm_per_K=-3.0, fuel_density_worth_pcm=2000.0)
    assert fb2.expansion[FUEL] == pytest.approx(3.0 * fb.expansion[FUEL], rel=1e-15)
    with pytest.raises(ValueError, match="fuel_density_worth_pcm"):
        hpmr_feedback(7, expansion_pcm_per_K=-1.0)
    with pytest.raises(ValueError, match="LOWER"):
        hpmr_feedback(7, expansion_pcm_per_K=+1.0, fuel_density_worth_pcm=2000.0)


def test_hpmr_expansion_coefficient_reproduces_the_requested_pcm_per_K():
    """The conversion is first order, so on the core whose worth it quotes the
    measured coefficient must land on the request."""
    from garnet import TriDiffusionEigenSolver
    from garnet.benchmarks.hpmr import build_hpmr2d
    from garnet.benchmarks.hpmr_thermal import (FUEL_DENSITY_WORTH_PCM,
                                               hpmr_feedback)

    p = build_hpmr2d(refine=3, drum_angle_deg=180.0, absorber="polar")
    fb = hpmr_feedback(len(p.materials), doppler_amplitude=0.0,
                       expansion_pcm_per_K=-1.5,
                       fuel_density_worth_pcm=FUEL_DENSITY_WORTH_PCM["2-group"])

    def factory(xs_update):
        return TriDiffusionEigenSolver(
            p.grid, p.materials, p.material_map, bc=p.bc, active=p.active,
            mask_bc=p.mask_bc, mix_material=p.mix_material,
            mix_weight=p.mix_weight, device="cpu", xs_update=xs_update)

    alpha = measure_pcm_per_K(factory, p.grid.shape, fb, t_cal=800.0, dT=20.0,
                              tol_k=1e-11, tol_source=1e-10)
    assert alpha == pytest.approx(-1.5, rel=0.02)


# -- SPH-corrected materials ---------------------------------------------------

def test_doppler_on_sph_corrected_materials_is_the_transform_of_the_plain_update():
    """With D~ = mu D and Sigma~ = mu Sigma the corrected fields after feedback
    must be mu times the plain fields after feedback, cell by cell. The Doppler
    update of D needs the factors for that (1/D~ += 3 dSigma~_a / mu^2);
    without them D is off to first order in dSigma_a."""
    from garnet.sph import _scale_material

    grid, mmap = _problem(n=8)
    xp = get_backend("cpu")
    mu = np.array([[0.9, 1.2], [1.1, 0.76]])
    corrected = [_scale_material(m, mu[i]) for i, m in enumerate(_materials())]
    fb = _feedback(doppler=2e-3)
    fb_sph = ThermalFeedback(t_ref=fb.t_ref, doppler=fb.doppler, sph_factors=mu)
    hot = Fields(xp, grid, _materials(), mmap, np.float64,
                 xs_update=uniform(fb, grid.shape, 1400.0))
    hot_sph = Fields(xp, grid, corrected, mmap, np.float64,
                     xs_update=uniform(fb_sph, grid.shape, 1400.0))
    hot_unaware = Fields(xp, grid, corrected, mmap, np.float64,
                         xs_update=uniform(fb, grid.shape, 1400.0))
    for g in range(2):
        cell_mu = mu[:, g][mmap]
        for name in ("sigma_a", "removal", "sigma_t", "nu_sigma_f", "diffusion"):
            np.testing.assert_allclose(getattr(hot_sph, name)[g],
                                       cell_mu * getattr(hot, name)[g], rtol=1e-13)
    fuel = mmap == 1
    plain_change = 1.0 - hot.diffusion[1][fuel] / (_materials()[1].diffusion[1])
    unaware = 1.0 - hot_unaware.diffusion[1][fuel] / corrected[1].diffusion[1]
    np.testing.assert_allclose(unaware / plain_change, 0.76 ** 2, rtol=1e-3)


def test_sph_factors_must_match_the_materials():
    with pytest.raises(ValueError, match="sph_factors"):
        ThermalFeedback(t_ref=[T_REF, T_REF], doppler=[0.0, 1e-3],
                        sph_factors=np.ones((3, 2)))
    with pytest.raises(ValueError, match="sph_factors"):
        ThermalFeedback(t_ref=[T_REF, T_REF], doppler=[0.0, 1e-3],
                        sph_factors=[[1.0, 0.0], [1.0, 1.0]])
