"""HP-MR 11-group ENDF/B-8 data prepared for diffusion, SP_N and isotropic S_N
(code review 2026-12-15, finding 2.4 and section 4; Wave 3 group A, 2026-12-16).

The VTB library carries the TRUE total and P0-P5 scattering moments, and its
P0 matrix counts Be (n,2n) with its multiplicity while Total counts it once.
Since 2026-12-16 the HP-MR builders prepare the data by default from the
library's own numbers (no transport solve): net absorption
Sigma_t - sum_g' P0(g -> g') and the out-scatter transport correction
c_g = sum_g' P1(g -> g'), applied to the total, the within-group P0 and D.
The raw data stay available with ``transport_correction=None,
absorption="library"``.

Every expected value below is computed here from the vendored ``.npz``
arrays, not through the functions under test.
"""

import os

import numpy as np
import pytest

import garnet.benchmarks.hpmr as hpmr
from garnet import Material
from garnet.blend import blend_materials
from garnet.benchmarks.hpmr_assembly import PIN_XS_IDS, pin_materials_builtin
from garnet.griffin_xs import prepare_material, volume_homogenize

_CORE_IDS = {"central": 820, "be_reflector": 805, "drum_be": 810, "drum_absorber": 811}


def _npz():
    return np.load(os.path.join(os.path.dirname(hpmr.__file__), "data",
                                "hpmr_core_xs_g11.npz"), allow_pickle=False)


def _expected(total, p0, p1):
    """Prepared data from raw arrays: (total, sigma_a, D, removal)."""
    c = p1.sum(axis=1)                            # out-scatter P1
    tr = total - c
    sigma_a = total - p0.sum(axis=1)              # net absorption
    removal = total - np.diag(p0)                 # what a transport code removes
    return tr, sigma_a, 1.0 / (3.0 * tr), removal


def _raw_fuel():
    pins = pin_materials_builtin()
    f = np.array([hpmr._ASSEMBLY_VOLUME_FRACTIONS[i] for i in PIN_XS_IDS])
    return blend_materials(pins, f / f.sum(), name="raw-fuel")


def test_builtin_core_data_are_prepared_by_default():
    """Each structural material and the fuel: transport-corrected total, net
    absorption, D = 1/(3 Sigma_tr), no moments, and the removal a transport
    code given Total and P0 solves (Total - P0(g -> g)), which the transport
    correction leaves unchanged.

    Broken on purpose (2026-12-16, monkeypatching ``net_absorption`` and
    ``transport_corrected`` in garnet.griffin_xs to the identity): without the
    net absorption the check fails on every material (Be's fastest-group
    sigma_a +0.0060 against -0.0086 /cm; tolerance 1e-10 relative); without
    the transport correction the totals miss by up to 41 % (Be,
    whose P1 out-scatter is 29 % of its total).
    """
    d = _npz()
    mats = hpmr.hpmr_materials_builtin(_raw_fuel())
    by_name = {m.name: m for m in mats}
    for name, mid in _CORE_IDS.items():
        n = str(mid)
        tr, sa, D, removal = _expected(d[f"{n}.total"], d[f"{n}.ss"], d[f"{n}.ssL"][1])
        m = by_name[name]
        assert m.sigma_s_moments is None, name
        np.testing.assert_allclose(m.sigma_t, tr, rtol=1e-12, err_msg=name)
        np.testing.assert_allclose(m.sigma_a, sa, rtol=1e-10, atol=1e-15, err_msg=name)
        np.testing.assert_allclose(m.diffusion, D, rtol=1e-12, err_msg=name)
        np.testing.assert_allclose(m.removal, removal, rtol=1e-12, err_msg=name)
        off = ~np.eye(11, dtype=bool)
        np.testing.assert_array_equal(m.sigma_s[off], d[f"{n}.ss"][off])
    # net absorption: the (n,2n) gain exceeds capture in Be's fastest group
    be = by_name["be_reflector"]
    assert be.sigma_a[0] < 0.0 < be.removal.min()
    assert d["805.sa"][0] > 0.0
    # the fuel: a raw blend (with moments) is prepared the same way
    raw = _raw_fuel()
    tr, sa, D, removal = _expected(raw.sigma_t, raw.sigma_s, raw.sigma_s_moments[1])
    fuel = mats[hpmr.FUEL]
    assert fuel.sigma_s_moments is None
    np.testing.assert_allclose(fuel.sigma_t, tr, rtol=1e-12)
    np.testing.assert_allclose(fuel.sigma_a, sa, rtol=1e-10)
    np.testing.assert_allclose(fuel.diffusion, D, rtol=1e-12)


def test_raw_option_returns_the_library_as_stored():
    d = _npz()
    raw = hpmr.hpmr_materials_builtin(_raw_fuel(), three_d=True,
                                      transport_correction=None, absorption="library")
    assert [m.name for m in raw] == list(hpmr.MATERIAL_NAMES_3D[:1]) + [
        "raw-fuel", "central", "be_reflector", "drum_be", "drum_absorber",
        "axial_reflector", "upper_reflector"]
    former = hpmr.hpmr_materials_builtin(_raw_fuel(), transport_correction=None,
                                         absorption="library", geometry="former")
    np.testing.assert_array_equal(former[hpmr.CENTRAL].sigma_a, d["803.sa"])      # graphite
    for m in raw[2:-1]:
        n = str(_CORE_IDS.get(m.name, 805))
        np.testing.assert_array_equal(m.sigma_a, d[f"{n}.sa"])
        np.testing.assert_array_equal(m.diffusion, d[f"{n}.D"])
        np.testing.assert_array_equal(m.sigma_s_moments, d[f"{n}.ssL"])
    # library balance: Be's P0 counts (n,2n) twice, Total once (5.7 % of Total)
    be = raw[hpmr.BE_REFLECTOR]
    excess = (be.sigma_a + be.sigma_s.sum(1) - be.sigma_t) / be.sigma_t
    assert 0.05 < excess[0] < 0.06
    with pytest.raises(ValueError, match="absorption"):
        hpmr.hpmr_materials_builtin(_raw_fuel(), absorption="nett")
    with pytest.raises(ValueError, match="transport_correction"):
        hpmr.hpmr_materials_builtin(_raw_fuel(), transport_correction="inscatter")


def _three_parts():
    """Two fissile constituents with different spectra and one moderator,
    all raw library data with moments."""
    _, compact, moderator, *_ = pin_materials_builtin()
    chi2 = np.roll(compact.chi, 1)
    other = compact.replace(name="other-fuel", chi=chi2 / chi2.sum(),
                            nu_sigma_f=0.5 * compact.nu_sigma_f)
    return {1: compact, 2: other, 3: moderator}, {1: 0.2, 2: 0.3, 3: 0.5}


def test_volume_homogenize_prepares_keeps_moments_and_blends_chi():
    """Default: each raw constituent prepared, then volume-averaged, with
    D = 1/(3 <Sigma_tr>) and chi weighted by fission production. Raw option:
    true total and the moments blended.

    Broken on purpose (2026-12-16): the pre-fix function (scratch copy,
    monkeypatched in) fails on the total first; its chi, taken from the first
    fissile constituent, misses the production-weighted one by 0.25 in one
    group (tolerance 1e-12), and its D, from the raw totals, is 16-45 % below
    1/(3 <Sigma_tr>). Without the net absorption (``net_absorption`` patched
    to the identity) sigma_a misses by 2 % and more; without the transport
    correction the total fails.
    """
    mats, frac = _three_parts()
    w = np.array([frac[i] for i in (1, 2, 3)])
    w = w / w.sum()
    parts = [mats[i] for i in (1, 2, 3)]

    hom = volume_homogenize(mats, frac, name="h")
    tr = sum(wi * (m.sigma_t - m.sigma_s_moments[1].sum(1)) for wi, m in zip(w, parts))
    sa = sum(wi * (m.sigma_t - m.sigma_s.sum(1)) for wi, m in zip(w, parts))
    prod = np.array([wi * m.nu_sigma_f.sum() for wi, m in zip(w, parts)])
    chi = sum(p * m.chi for p, m in zip(prod, parts)) / prod.sum()
    assert hom.sigma_s_moments is None
    np.testing.assert_allclose(hom.sigma_t, tr, rtol=1e-12)
    np.testing.assert_allclose(hom.diffusion, 1.0 / (3.0 * tr), rtol=1e-12)
    np.testing.assert_allclose(hom.sigma_a, sa, rtol=1e-10)
    np.testing.assert_allclose(hom.chi, chi, rtol=1e-12, atol=1e-15)
    assert np.abs(chi - parts[0].chi).max() > 0.1     # the case exercises chi

    raw = volume_homogenize(mats, frac, name="r", transport_correction=None,
                            absorption="library")
    np.testing.assert_allclose(raw.sigma_t, sum(wi * m.sigma_t for wi, m in zip(w, parts)),
                               rtol=1e-12)
    np.testing.assert_allclose(raw.sigma_s_moments,
                               sum(wi * m.sigma_s_moments for wi, m in zip(w, parts)),
                               rtol=1e-12)
    np.testing.assert_allclose(raw.sigma_a, sum(wi * m.sigma_a for wi, m in zip(w, parts)),
                               rtol=1e-12)
    # preparing the raw blend gives the prepared blend (the preparation is
    # linear) apart from the within-group diagonal clipped in YH group 8
    again = prepare_material(raw)
    for key in ("sigma_t", "sigma_a", "diffusion", "removal"):
        np.testing.assert_allclose(getattr(again, key), getattr(hom, key), rtol=1e-11,
                                   err_msg=key)
    # SPH factors scale the moments too
    mu = np.linspace(0.8, 1.2, 11)
    s = volume_homogenize(mats, frac, sph_factors=mu, transport_correction=None)
    np.testing.assert_allclose(s.sigma_s_moments,
                               mu[None, :, None] * volume_homogenize(
                                   mats, frac, transport_correction=None).sigma_s_moments)


def test_prepared_data_pass_through_unchanged():
    """Materials without moments (prepared, or isotropic data) are taken as
    given: preparing twice changes nothing, and smearing the drum keeps the
    convention of the list it is given.

    Broken on purpose (2026-12-16): smearing with the default preparation
    transport-corrects the raw list, and its total misses the area blend by
    up to 28 % (tolerance 1e-13)."""
    mats = hpmr.hpmr_materials_builtin(_raw_fuel())
    for m in mats:
        assert prepare_material(m) is m
    raw = hpmr.hpmr_materials_builtin(_raw_fuel(), transport_correction=None,
                                      absorption="library")
    f = hpmr.DRUM_ARC_AREA_FRACTION
    for lst in (mats, raw):
        sm = hpmr.smeared_drum_material(lst)
        np.testing.assert_allclose(
            sm.sigma_t, (1 - f) * lst[hpmr.DRUM_BE].sigma_t + f * lst[hpmr.DRUM_ABSORBER].sigma_t,
            rtol=1e-13)
        np.testing.assert_allclose(
            sm.sigma_a, (1 - f) * lst[hpmr.DRUM_BE].sigma_a + f * lst[hpmr.DRUM_ABSORBER].sigma_a,
            rtol=1e-13, atol=1e-16)
    assert hpmr.smeared_drum_material(raw).scattering_order == 5


def test_scale_absorption_keeps_every_other_field():
    """Broken on purpose (2026-12-16): the former rebuild without ``total``
    returns 1/(3D) for it, 9 % off here."""
    from garnet.benchmarks.hpmr_transient_bench import scale_absorption

    mats = hpmr.hpmr_materials_builtin(_raw_fuel())
    tc = [m.replace(total=m.sigma_t * 1.1) for m in mats]  # total != 1/(3D)
    for a, b in zip(tc, scale_absorption(tc, 0.9)):
        np.testing.assert_array_equal(b.sigma_a, 0.9 * a.sigma_a)
        np.testing.assert_array_equal(b.sigma_t, a.sigma_t)
        np.testing.assert_array_equal(b.diffusion, a.diffusion)
        assert (b.kappa_fission is None) == (a.kappa_fission is None)


def test_isotropic_sn_homogenization_refuses_raw_totals():
    """Broken on purpose (2026-12-16): with the check removed (scratch copy
    of the function) the solve runs and the test fails (DID NOT RAISE)."""
    with pytest.raises(ValueError, match="isotropic S_N"):
        hpmr.hpmr_sn_homogenization(refine=1, device="cpu", transport_correction=None)


@pytest.mark.parametrize("order", [0, 1])
def test_sn_homogenization_runs_on_prepared_or_anisotropic_data(order):
    """The S_N assembly solve runs on prepared data (order 0) or on the true
    totals with anisotropic scattering (order 1), never isotropic on true
    totals; the constants are the prepared tables in both cases, and the
    flux-weighted assembly reproduces the lattice k_inf (zero leakage, and the
    transport correction leaves the removal unchanged).

    Broken on purpose (2026-12-16): with ``prepare_material`` monkeypatched to
    the identity, the order-0 solve's materials carry moments and true totals
    (the check on ``problem.materials`` fails) and the assembly total is the
    raw one, 10-25 % above the prepared one (refine 1).
    """
    from garnet.analytic import k_infinite

    r = hpmr.hpmr_sn_homogenization(refine=1, device="cpu", scattering_order=order,
                                    tol_k=1e-9, tol_source=1e-8)
    raw = pin_materials_builtin()
    for m, given in zip(r["problem"].materials, raw):
        c = given.sigma_s_moments[1].sum(1)
        if order == 0:
            assert m.sigma_s_moments is None
            np.testing.assert_allclose(m.sigma_t, given.sigma_t - c, rtol=1e-12)
        else:
            assert m.scattering_order == 5
            np.testing.assert_allclose(m.sigma_t, given.sigma_t, rtol=1e-12)
    a = r["assembly"]
    assert a.sigma_s_moments is None
    np.testing.assert_allclose(a.sigma_t, 1.0 / (3.0 * a.diffusion), rtol=1e-12)
    assert k_infinite(a) == pytest.approx(r["k_inf"], abs=2e-7)
