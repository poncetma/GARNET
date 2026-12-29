"""Adjoint k-eigenproblem of the triangular S_N solver (``adjoint=True``).

The adjoint angular flux is the forward-type solution with every group-to-group
transfer transposed (all Legendre orders) and the fission spectrum and
production swapped, at reversed direction. Checks:

* one group: the problem is self-adjoint, so the adjoint scalar flux equals the
  forward one to round-off (both schemes, both engines, P0 and P2, non-convex
  vacuum boundary);
* several groups with upscatter, P2 transfer moments, a volume-mixed absorber:
  the adjoint k equals the forward k to the solver tolerance, while the
  adjoint flux differs from the forward flux;
* negative controls: an adjoint without the transposition, or with only P0
  transposed, misses k by -10 986 and +277 pcm, so the k test can fail. An
  adjoint without the fission swap has exactly the k of the one without the
  transposition (the two broken operators are transposes of each other; both
  -10 986 pcm), so that control checks the importance instead: used in the
  first-order perturbation estimate below it misses by 99 %;
* perturbation reciprocity: for perturbations of down- and upscatter
  transfer, within-group scattering and nu*Sigma_f, the first-order estimate
  -<phi+, (dS + dF/k) phi> / <phi+, F phi> matches the direct change of 1/k
  with an error that falls 10x when the perturbation falls 10x (second
  order), on both schemes. Broken on purpose (the forward flux as the
  weight), the transfer cases miss by 65-92 % and the nu*Sigma_f case by
  2.1e-3 with a first-order error ratio of 5: both criteria are needed.
* point-kinetics parameters (``sn_effective_kinetics``): beta_eff against a
  shift of the fission spectrum toward the delayed spectra (second order,
  ratio 10.000); Lambda from the angular fluxes against the 1/v insertion
  (Sigma_t + eps/v, central difference: the exact first-order Lambda) on
  both engines and schemes, P0 and P2, triangles and prisms; the scalar-flux
  Lambda misses by 4 %. Broken on purpose: psi+ not reversed.
* cost: the adjoint sweeps the groups thermal to fast (its transfers are
  transposed), in the outer loop and in the CMFD power iteration, so it
  needs about the forward's CMFD passes per outer (7.3 against 6.3). Broken on
  purpose (the CMFD power in the forward order) it takes 50 passes per outer
  (84 with the outer loop also in the forward order); at HP-MR refine 32 those
  host LU solves ran for hours.
"""

import functools
import os

import numpy as np
import pytest

from garnet import Kinetics, Material
from garnet.tri import TriGrid
from garnet.tri_sn import TriSNTransportSolver, sn_effective_kinetics

TIGHT = dict(tol_k=1e-12, tol_source=1e-11)
N = 10


def _mat3(name, st, s0, s1, s2, nsf, chi=(0.8, 0.2, 0.0), sa_shift=(0.0, 0.0, 0.0)):
    s0, st = np.array(s0, float), np.array(st, float)
    sa = st - s0.sum(axis=1) - np.array(sa_shift)
    return Material(name=name, diffusion=1.0 / (3.0 * st), sigma_a=sa, nu_sigma_f=nsf,
                    sigma_s=s0, chi=list(chi), total=st,
                    sigma_s_moments=np.array([s0, s1, s2]))


FUEL = dict(st=[0.30, 0.55, 0.90],
            s0=[[0.20, 0.06, 0.010], [0.0, 0.40, 0.09], [0.0, 0.02, 0.70]],
            s1=[[0.06, 0.010, 0.001], [0.0, 0.10, 0.015], [0.0, 0.004, 0.12]],
            s2=[[0.01, 0.002, 0.0], [0.0, 0.02, 0.003], [0.0, 0.001, 0.02]],
            nsf=[0.008, 0.02, 0.15])
REFL = _mat3("refl", [0.35, 0.60, 0.95],
             [[0.24, 0.10, 0.004], [0.0, 0.48, 0.11], [0.0, 0.05, 0.89]],
             [[0.12, 0.03, 0.001], [0.0, 0.20, 0.03], [0.0, 0.02, 0.30]],
             [[0.03, 0.005, 0.0], [0.0, 0.05, 0.006], [0.0, 0.004, 0.06]],
             [0.0, 0.0, 0.0], chi=(0.0, 0.0, 0.0))
ABS = _mat3("abs", [0.40, 0.90, 3.0],
            [[0.25, 0.05, 0.002], [0.0, 0.40, 0.05], [0.0, 0.01, 0.5]],
            [[0.05, 0.005, 0.0], [0.0, 0.05, 0.005], [0.0, 0.0, 0.05]],
            np.zeros((3, 3)), [0.0, 0.0, 0.0], chi=(0.0, 0.0, 0.0))


def _fuel(**perturb):
    d = {k: np.array(v, float).copy() for k, v in FUEL.items()}
    shift = np.zeros(3)
    for (gf, gt), eps in perturb.get("transfer", {}).items():
        d["s0"][gf, gt] += eps
    for g, eps in perturb.get("self", {}).items():
        shift[g] += eps                 # lower absorption: self-scatter = total - removal rises
    for g, eps in perturb.get("nsf", {}).items():
        d["nsf"][g] += eps
    return _mat3("fuel", d["st"], d["s0"], d["s1"], d["s2"], d["nsf"], sa_shift=shift)


def _geometry():
    grid = TriGrid(shape=(N, N, 2), side=1.5)
    mmap = np.ones((N, N, 2), int)
    mmap[2:7, 2:7] = 0
    mmap[0:2, 4:7] = 2
    mix_m = np.full((N, N, 2), -1)
    mix_w = np.zeros((N, N, 2))
    mix_m[8, 2:5], mix_w[8, 2:5] = 2, 0.35          # a volume-mixed absorber strip
    active = np.ones((N, N, 2), bool)
    active[N - 1, :4] = False                       # a non-convex boundary
    return grid, mmap, mix_m, mix_w, active


@functools.lru_cache(maxsize=None)
def _base(scheme, adjoint):
    return _solve([_fuel(), REFL, ABS], adjoint, scheme)


def _solve(mats, adjoint, scheme="step", order=2, engine="lu"):
    grid, mmap, mix_m, mix_w, active = _geometry()
    s = TriSNTransportSolver(grid, mats, mmap, active=active, n_polar=2, n_azi=8,
                             scheme=scheme, engine=engine, scattering_order=order,
                             mix_material=mix_m, mix_weight=mix_w, adjoint=adjoint)
    return s, s.solve(**TIGHT)


def _one_group(name, st, s0, s1, s2, nsf):
    return Material(name=name, diffusion=[1 / (3 * st)], sigma_a=[st - s0], nu_sigma_f=[nsf],
                    sigma_s=[[s0]], total=[st],
                    sigma_s_moments=np.array([[[s0]], [[s1]], [[s2]]]))


@pytest.mark.parametrize("scheme,engine,order", [("step", "lu", 0), ("step", "levels", 2),
                                                 ("scb", "lu", 2), ("scb", "levels", 0)])
def test_one_group_is_self_adjoint(scheme, engine, order):
    mats = [_one_group("f", 0.6, 0.45, 0.15, 0.03, 0.18), _one_group("r", 0.8, 0.77, 0.4, 0.1, 0.0)]
    grid, mmap, _, _, active = _geometry()
    # of SCB only the cell form: the mean of three corners on the faces of the
    # corner form is not symmetric (test_corner_adjoint_is_the_transpose)
    kw = dict(n_polar=2, n_azi=8, scheme=scheme, engine=engine, scattering_order=order,
              active=active, scb_form="cell")
    rf = TriSNTransportSolver(grid, mats, np.minimum(mmap, 1), **kw).solve(**TIGHT)
    ra = TriSNTransportSolver(grid, mats, np.minimum(mmap, 1), adjoint=True, **kw).solve(**TIGHT)
    f, a = np.asarray(rf.flux)[0][active], np.asarray(ra.flux)[0][active]
    assert ra.k_eff == pytest.approx(rf.k_eff, abs=1e-12)
    np.testing.assert_allclose(a / a.sum(), f / f.sum(), rtol=1e-11)


@pytest.mark.parametrize("scheme", ["step", "scb"])
@pytest.mark.parametrize("order", [0, 2])
def test_multigroup_adjoint_has_the_forward_k_and_its_own_flux(scheme, order):
    mats = [_fuel(), REFL, ABS]
    _, rf = _solve(mats, False, scheme, order)
    _, ra = _solve(mats, True, scheme, order)
    assert ra.k_eff == pytest.approx(rf.k_eff, abs=1e-11)
    f, a = np.asarray(rf.flux), np.asarray(ra.flux)
    assert np.abs(a / a.max() - f / f.max()).max() > 0.3      # not the forward flux


def _broken(kind):
    def make(self):
        G = self.G
        if kind != "no transposition":
            self.scatter = [[self.scatter[gt][gf] for gt in range(G)] for gf in range(G)]
        if kind == "fission not swapped":
            self._scat_l = [[[sl[gt][gf] for gt in range(G)] for gf in range(G)]
                            for sl in self._scat_l]
            return
        fissile = np.any(self.nsf > 0.0, axis=0)
        self.nsf, self.chi = np.where(fissile[None], self.chi, 0.0), self.nsf.copy()
    return make


@pytest.mark.parametrize("kind,margin", [("no transposition", 1e-2), ("P0 transposed only", 1e-3)])
def test_broken_adjoints_miss_k(kind, margin, monkeypatch):
    """Negative controls: each ingredient of the transform matters, so the k
    test above can fail (P0 only: +277 pcm; no transposition: -10 986 pcm)."""
    mats = [_fuel(), REFL, ABS]
    _, rf = _solve(mats, False)
    monkeypatch.setattr(TriSNTransportSolver, "_make_adjoint", _broken(kind))
    _, ra = _solve(mats, True)
    assert abs(ra.k_eff - rf.k_eff) > margin


def test_adjoint_without_fission_swap_has_the_wrong_importance(monkeypatch):
    """Negative control on the importance, not on k: without the chi/nu*Sigma_f
    swap the adjoint k equals that of the untransposed one to 6e-16 (both
    -10 986 pcm; the two broken operators are transposes of each other), so a
    k control would duplicate the one above. Its flux is a wrong importance:
    as the weight of the first-order estimate of a down-transfer perturbation
    (eps = 1e-4) it misses the direct change of 1/k by 99.3 %, against
    9.8e-4 with the correct adjoint (2026-12-04)."""
    sf, rf = _base("step", False)
    monkeypatch.setattr(TriSNTransportSolver, "_make_adjoint", _broken("fission not swapped"))
    _, rb = _solve([_fuel(), REFL, ABS], True)
    error, = _first_order_errors("step", PERTURBATIONS["down-transfer"], sf, rf, rb,
                                 epsilons=(1e-4,))
    assert error > 0.5


PERTURBATIONS = {"down-transfer": dict(transfer={(0, 2): 1.0}),
                 "upscatter": dict(transfer={(2, 1): 1.0}),
                 "within-group": dict(self={1: 1.0}), "nu-fission": dict(nsf={1: 1.0})}


@pytest.mark.parametrize("scheme,case", [("step", c) for c in PERTURBATIONS]
                         + [pytest.param("scb", c, marks=pytest.mark.slow)
                            for c in ("upscatter", "nu-fission")])
def test_first_order_perturbation_with_the_adjoint_is_second_order_accurate(scheme, case):
    sf, rf = _base(scheme, False)
    sa, ra = _base(scheme, True)
    errors = _first_order_errors(scheme, PERTURBATIONS[case], sf, rf, ra, sa=sa)
    assert errors[1] < 1.2e-3
    assert errors[0] / errors[1] == pytest.approx(10.0, rel=0.05)      # second order


def test_corner_form_needs_the_corner_products():
    """The products of the cell means miss the shape inside the triangles:
    the estimate keeps an error of 0.2 % or more whatever the perturbation."""
    sf, rf = _base("scb", False)
    sa, ra = _base("scb", True)
    cells = _first_order_errors("scb", PERTURBATIONS["upscatter"], sf, rf, ra)
    assert cells[0] / cells[1] < 3.0


def _first_order_errors(scheme, perturbation, sf, rf, ra, epsilons=(1e-3, 1e-4), sa=None):
    """Relative error of -<phi+, (dS + dF/k) phi> / <phi+, F phi> against the
    direct change of 1/k, for the perturbation scaled by each epsilon. ``sa``:
    the adjoint solver, for the products per corner of the corner form."""
    G = sf.G
    if sa is not None and sf._corner:
        phi, adj = sf._cphi, sa._cphi

        def cells(x):
            return sf._cfield(np.asarray(x).reshape(-1))
    else:
        phi = [np.asarray(rf.flux[g]).reshape(-1) for g in range(G)]
        adj = [np.asarray(ra.flux[g]).reshape(-1) for g in range(G)]

        def cells(x):
            return np.asarray(x).reshape(-1)
    lam = 1.0 / rf.k_eff
    fission = sum(cells(sf.nsf[g]) * phi[g] for g in range(G))
    denom = sum((adj[g] * cells(sf.chi[g]) * fission).sum() for g in range(G))
    errors = []
    for eps in epsilons:
        scaled = {k: {i: eps * v for i, v in d.items()} for k, d in perturbation.items()}
        sp, rp = _solve([_fuel(**scaled), REFL, ABS], False, scheme)
        assert np.allclose(sp.st, sf.st)                  # only isotropic terms change
        dS = 0.0
        for gt in range(G):
            acc = cells(sp.ss_self[gt] - sf.ss_self[gt]) * phi[gt]
            for gf in range(G):
                if gf != gt:
                    new = 0.0 if sp.scatter[gf][gt] is None else sp.scatter[gf][gt]
                    old = 0.0 if sf.scatter[gf][gt] is None else sf.scatter[gf][gt]
                    acc = acc + cells(np.broadcast_to(new - old, sf.nsf[0].shape)) * phi[gf]
            dS += (adj[gt] * acc).sum()
        dfission = sum(cells(sp.nsf[g] - sf.nsf[g]) * phi[g] for g in range(G))
        dF = sum((adj[g] * cells(sf.chi[g]) * dfission).sum() for g in range(G))
        predicted = -(dS + lam * dF) / denom
        direct = 1.0 / rp.k_eff - lam
        errors.append(abs(predicted - direct) / abs(direct))
    return errors


V_KIN = np.array([2.0e9, 4.0e7, 3.0e5])
BETA = np.array([0.0025, 0.004])
CHI_D = np.array([[0.5, 0.5, 0.0], [0.3, 0.7, 0.0]])
KIN = Kinetics(velocities=V_KIN, beta=BETA, decay=[0.08, 1.2], chi_delayed=CHI_D)


def _with(m, chi=None, eps_v=0.0):
    return Material(name=m.name, diffusion=m.diffusion,
                    sigma_a=np.asarray(m.sigma_a) + eps_v / V_KIN, nu_sigma_f=m.nu_sigma_f,
                    sigma_s=m.sigma_s, chi=m.chi if chi is None else chi,
                    total=np.asarray(m.total) + eps_v / V_KIN,
                    sigma_s_moments=m.sigma_s_moments)


def test_beta_eff_matches_a_delayed_spectrum_perturbation():
    sf, rf = _base("step", False)
    sa, ra = _base("step", True)
    p = sn_effective_kinetics(sf, rf, sa, ra, KIN)
    assert p.beta_total > BETA.sum() * 1.1          # softer delayed spectra matter here
    fuel = _fuel()
    shift = (BETA[:, None] * (CHI_D - np.asarray(fuel.chi)[None])).sum(axis=0)
    lam = 1.0 / rf.k_eff
    errors = []
    for eps in (1e-1, 1e-2):
        k = _solve([_with(fuel, chi=np.asarray(fuel.chi) + eps * shift), REFL, ABS],
                   False)[1].k_eff
        predicted = -lam * eps * (p.beta_total - BETA.sum())
        errors.append(abs(predicted - (1.0 / k - lam)) / abs(1.0 / k - lam))
    assert errors[1] < 1e-4
    assert errors[0] / errors[1] == pytest.approx(10.0, rel=0.05)


#: the Lambda cases of the levels engine run on GARNET_TEST_DEVICE ("gpu" in a GH200 job)
DEVICE = os.environ.get("GARNET_TEST_DEVICE", "cpu")


@pytest.mark.parametrize("engine", ["lu", "levels"])
def test_corner_adjoint_is_the_transpose(engine):
    """Corner SCB: <p, T q> = <q, T+ p> for random corner sources, ordinate by
    ordinate against the reversed one (4e-16). Broken (the forward sweep as
    the adjoint): 4e-3 to 7e-3. The one-group adjoint flux is therefore not the
    forward flux, though k is the same: 5e-3 apart on 1.5 cm rhombi, 2.4e-4 on
    the same rhombi at refine 8."""
    from garnet._qs_shapes import reversed_ordinates
    mats = [_one_group("f", 0.6, 0.45, 0.15, 0.03, 0.18), _one_group("r", 0.8, 0.77, 0.4, 0.1, 0.0)]
    grid, mmap, _, _, active = _geometry()
    forward, adjoint = (TriSNTransportSolver(
        grid, mats, np.minimum(mmap, 1), adjoint=a, n_polar=2, n_azi=8, scheme="scb",
        scb_form="corner", engine=engine, active=active, device="cpu") for a in (False, True))
    p, q = np.random.default_rng(1).random((2, forward._scb["K"] * forward._nco))
    reverse = reversed_ordinates(forward)

    def error(other):
        mine = forward._corner_sweep(0, q)[2].copy() @ p
        return np.abs(mine / (other._corner_sweep(0, p)[2].copy() @ q)[reverse] - 1.0).max()
    assert error(adjoint) < 1e-13
    assert error(forward) > 1e-3


def _insertion_case(engine, scheme, order, nz):
    """(forward, adjoint) solves and the exact Lambda from the central
    difference of 1/k under Sigma_t +- eps/v (error of second order in eps)."""
    grid, mmap, mix_m, mix_w, active = _geometry()
    if nz:                                         # the same plane, nz layers
        grid = TriGrid(tuple(grid.shape) + (nz,), grid.side, 4.0 * nz)
        mmap, active = (np.repeat(a[..., None], nz, axis=-1) for a in (mmap, active))
        mix_m, mix_w = (None if a is None else np.repeat(a[..., None], nz, axis=-1)
                        for a in (mix_m, mix_w))

    def solve(materials, adjoint=False):
        s = TriSNTransportSolver(grid, materials, mmap, active=active, n_polar=2, n_azi=8,
                                 scheme=scheme, engine=engine, scattering_order=order,
                                 mix_material=mix_m, mix_weight=mix_w, adjoint=adjoint,
                                 device=DEVICE if engine == "levels" else "cpu")
        return s, s.solve(**TIGHT)
    materials, eps = (_fuel(), REFL, ABS), 10.0
    sf, rf = solve(list(materials))
    k_up, k_down = (solve([_with(m, eps_v=sign * eps) for m in materials])[1].k_eff
                    for sign in (1.0, -1.0))
    exact = rf.k_eff * (1.0 / k_up - 1.0 / k_down) / (2.0 * eps)
    return (sf, rf) + solve(list(materials), adjoint=True), exact


@pytest.mark.parametrize("engine, scheme, order, nz", [
    ("levels", "step", 2, 0), ("levels", "scb", 2, 0), ("lu", "step", 2, 0), ("lu", "scb", 2, 0),
    ("levels", "step", 0, 0), ("lu", "scb", 0, 0), ("levels", "scb", 0, 2),
    ("levels", "scb", 2, 2)])
def test_generation_time_matches_the_inverse_velocity_insertion(engine, scheme, order, nz,
                                                                monkeypatch):
    """The exact ordinate product, isotropic scattering included. Broken: the
    scalar fluxes (angular=False), and psi+ read at O instead of -O."""
    from garnet import _qs_shapes
    solves, exact = _insertion_case(engine, scheme, order, nz)

    def error(**kw):
        return sn_effective_kinetics(*solves, KIN, **kw).generation_time / exact - 1.0
    good, scalar = error(), error(angular=False)
    monkeypatch.setattr(_qs_shapes, "reversed_ordinates", lambda eng: np.arange(len(eng.w)))
    unreversed = error()
    print("Lambda", engine, scheme, order, nz, good, scalar, unreversed)
    assert abs(good) < 1e-5
    # 9.9e-3 to 4e-2 for the corner form and the step scheme
    assert abs(scalar) > 5e-3 and abs(unreversed) > 1e-2


def _cmfd_passes(adjoint, monkeypatch=None):
    """(k, CMFD power passes per outer) on the three-group core."""
    grid, mmap, mix_m, mix_w, active = _geometry()
    s = TriSNTransportSolver(grid, [_fuel(), REFL, ABS], mmap, active=active, n_polar=2,
                             n_azi=8, scheme="scb", scattering_order=2, mix_material=mix_m,
                             mix_weight=mix_w, adjoint=adjoint)
    calls = [0]
    make = s._make_cmfd_solver

    def counted(A):
        f = make(A)

        def solve(b):
            calls[0] += 1
            return f(b)
        return solve

    s._make_cmfd_solver = counted
    r = s.solve(**TIGHT)
    return r.k_eff, calls[0] / (r.outer_iterations * s.G)


def test_adjoint_cmfd_power_sweeps_groups_thermal_to_fast(monkeypatch):
    kf, fwd = _cmfd_passes(False)
    ka, adj = _cmfd_passes(True)
    assert ka == pytest.approx(kf, abs=1e-11)
    assert adj < 1.5 * fwd                                  # 7.3 against 6.3
    import garnet.tri_sn as tri_sn
    power = tri_sn._cmfd_power
    monkeypatch.setattr(tri_sn, "_cmfd_power",
                        lambda *a, group_order=None, **kw: power(*a, **kw))
    kb, broken = _cmfd_passes(True)
    assert kb == pytest.approx(kf, abs=1e-10)               # same answer, ...
    assert broken > 5 * fwd                                 # ... 50 passes per outer
