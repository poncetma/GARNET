"""The 2D/1D transient (plan T6, garnet.sn2d1d_stepper): planar S_N with the
time term, axial diffusion leakage implicit in each group solve, marched by
the S_N stepper and garnet.time_march.

Measured (CPU, 2026-12-09; results/time-unify/t6_first.py), a 3 x 4 x 2
triangle footprint with 4 layers of 1.5 cm, two groups, 5 steps of 1 ms:

* no perturbation, axial vacuum: P = 1 to 2e-11;
* reflective ends, identical layers, a uniform perturbation: equals the 2-D
  triangular S_N transient (k0 to all digits, power to 8.6e-9 at tol_step
  1e-9);
* an insertion in the top half: P(T) 1.0897; broken, the axial leakage
  frozen at its first value: 0.9974 (8.5 % off), or the step's fixed point
  stalls (the frozen leakage breaks its balance). Lagging the leakage by one
  sweep instead diverges on these thin layers (Jacobi on the axial coupling),
  hence the implicit coupling.
"""

import os

import numpy as np
import pytest

import test_tri_sn_2d1d as T2
from garnet import Kinetics, TransientSNSolver, TriGrid
from garnet.sn2d1d_stepper import TransientSN2D1DSolver, _Engine2D1D
from garnet.sn_2d1d import TriSN2D1DSolver
from garnet.tri_sn import TriSNTransportSolver


def _typed(**options):
    """The loose time keywords (time_scheme=, adaptive_bdf=, ...) as the
    typed time=TimeControl(...) the transport solvers take (their loose ones
    are deprecated, T7 2026-12-11); the other keywords as given."""
    from garnet.options import LOOSE_TIME_KEYWORDS, TimeControl
    loose = {k: options.pop(k) for k in LOOSE_TIME_KEYWORDS if k in options}
    return dict(options, time=TimeControl.from_solve_options(loose)) if loose else options

KIN = Kinetics(velocities=[1e7, 3e5], beta=[0.0065], decay=[0.08])
FUEL, ABSORBER = T2.isotropic_materials()
HOT = FUEL.replace(name="hot", sigma_a=FUEL.sigma_a * np.array([1.0, 0.99]))
NR, NC, NZ = 3, 4, 4
RADIAL = np.zeros((NR, NC, 2), int)
RADIAL[1, 2] = 1
ACTIVE = np.ones((NR, NC, 2), bool)
ACTIVE[2, 0] = False
LAYERS = np.repeat(RADIAL[..., None], NZ, axis=3)
DEVICE = os.environ.get("GARNET_TEST_DEVICE", "cpu")
SN = dict(n_polar=2, n_azi=8, device=DEVICE)
STEADY = dict(tol_k=1e-11, tol_source=1e-9)
DT, N = 1e-3, 5


def _run(axial_bc, problem, tol_step=1e-9, steady=STEADY, **kw):
    grid = TriGrid((NR, NC, 2, NZ), 1.7, height=6.0)
    return TransientSN2D1DSolver(grid, problem, KIN, active=ACTIVE, axial_bc=axial_bc,
                                 **SN).solve(N * DT, DT, **_typed(tol_step=tol_step,
                                             steady_kwargs=steady, **kw))


def test_unperturbed_core_stays_critical():
    # a start at STEADY is itself 4e-9 off with engine="levels" (5.1e-9 on a GPU)
    result = _run("vacuum", lambda t: ([FUEL, ABSORBER], LAYERS),
                  steady=dict(tol_k=1e-12, tol_source=1e-10))
    # 7e-10 with either engine; an inconsistent seed or closure drifts by 1e-3
    np.testing.assert_allclose(result.power, 1.0, rtol=0, atol=5e-9)
    # the result's flux is in the grid layout (gap rows of the stacking
    # dropped): proportional to the steady 2D/1D solver's own flux
    from garnet.backend import asnumpy
    flux = np.asarray(asnumpy(result.flux))
    steady = np.asarray(asnumpy(result.steady.raw.flux))
    assert flux.shape == steady.shape == (2, NR, NC, 2, NZ)
    np.testing.assert_allclose(flux / flux.sum(), steady / steady.sum(), rtol=1e-6, atol=1e-12)


def test_reflective_identical_layers_are_the_2d_transient():
    uniform = _run("reflective", lambda t: ([FUEL if t <= 0 else HOT, ABSORBER], LAYERS))
    planar = TransientSNSolver(
        TriGrid((NR, NC, 2), 1.7), lambda t: ([FUEL if t <= 0 else HOT, ABSORBER], RADIAL),
        KIN, engine_cls=TriSNTransportSolver, active=ACTIVE, **SN).solve(
        N * DT, DT, **_typed(tol_step=1e-9, steady_kwargs=STEADY))
    assert uniform.k0 == pytest.approx(planar.k0, rel=1e-9)
    np.testing.assert_allclose(uniform.power, planar.power, rtol=1e-7)
    assert uniform.power[-1] > 1.2


def test_axial_leakage_follows_the_flux(monkeypatch):
    top = np.where((np.arange(NZ) >= NZ // 2)[None, None, None, :] & (LAYERS == 0), 2, LAYERS)
    insert = lambda t: ([FUEL, ABSORBER, HOT], LAYERS if t <= 0 else top)   # noqa: E731
    good = _run("vacuum", insert).power[-1]
    assert good > 1.05

    real = TriSN2D1DSolver._neighbour_coupling
    steady_flux, frozen = [], {}

    def coupling(self, g, xp):                  # broken: -L_z phi frozen at the steady flux
        if not steady_flux:                     # (the steady solve itself is left intact)
            return real(self, g, xp)
        if g not in frozen:
            frozen[g] = real(self, g, xp)(xp.asarray(steady_flux[g]))
        return lambda x: frozen[g]

    real_solve = _Engine2D1D.solve

    def solve(self, **kw):
        out = real_solve(self, **kw)
        steady_flux[:] = [f.copy() for f in self._phi_now]
        return out

    monkeypatch.setattr(_Engine2D1D, "solve", solve)
    monkeypatch.setattr(TriSN2D1DSolver, "_neighbour_coupling", coupling)
    # A frozen leakage breaks the step's whole-core balance: the fixed point
    # stalls (amplitude error 2.5e-7 against a 7.4e-8 target at tol_step 1e-7),
    # or, where it ends, it misses by 8.5 %. Either is the failure.
    try:
        broken = _run("vacuum", insert, tol_step=1e-7, max_sweeps=40).power[-1]
    except RuntimeError as error:
        assert "did not converge" in str(error)
    except np.linalg.LinAlgError:
        # the frozen coupling makes the group operator affine, and FGMRES
        # can break down on it (seen on the GPU): the same failure
        pass
    else:
        assert abs(broken / good - 1.0) > 0.03


# ------------------------------------------------------------- Cartesian, nodal
CART_NZ = 4
CART_RADIAL = np.zeros((5, 4), int)
CART_RADIAL[2, 1] = 1


def _cart(axial_bc, pert, **kw):
    from garnet import Grid
    grid = Grid(shape=(5, 4, CART_NZ), size=(7.5, 6.0, CART_NZ * 1.5))
    layers = np.repeat(CART_RADIAL[..., None], CART_NZ, axis=2)
    return TransientSN2D1DSolver(
        grid, lambda t: ([FUEL if t <= 0 or not pert else HOT, ABSORBER], layers), KIN,
        axial_bc=axial_bc, **SN, **kw).solve(N * DT, DT, **_typed(tol_step=1e-9, steady_kwargs=STEADY))


@pytest.mark.parametrize("axial", ["fd", "nodal"])
def test_cartesian_planes(axial):
    """Cartesian 2D/1D (diamond-difference planes with the transient sweep of
    garnet.sn2d1d_stepper): an unperturbed core stays at P = 1 (3e-11); with
    reflective ends and identical layers it is the 2-D Cartesian S_N
    transient of one layer (8e-9, same k0), FD and nodal axial closures."""
    from garnet import Grid
    kw = {} if axial == "fd" else dict(axial_discretization="nodal")
    np.testing.assert_allclose(_cart("vacuum", False, **kw).power, 1.0, rtol=0, atol=5e-9)
    uniform = _cart("reflective", True, **kw)
    planar = TransientSNSolver(
        Grid(shape=(5, 4, 1), size=(7.5, 6.0, 1.0)),
        lambda t: ([FUEL if t <= 0 else HOT, ABSORBER], CART_RADIAL[..., None]), KIN,
        bc="vacuum", n_polar=2, n_azi=8, acceleration="dsa", device=DEVICE).solve(
        N * DT, DT, **_typed(tol_step=1e-9, steady_kwargs=STEADY))
    assert uniform.k0 == pytest.approx(planar.k0, rel=1e-9)
    np.testing.assert_allclose(uniform.power, planar.power, rtol=1e-7)
    assert uniform.power[-1] > 1.2


def test_tri_nodal_planes():
    """The nodal axial closure on the tri planes: equilibrium (8e-10; 1.5e-8
    from the looser steady state of the other tests) and the reflective
    identical-layers identity (7e-9)."""
    kw = dict(axial_discretization="nodal")
    steady = _run_kw("vacuum", lambda t: ([FUEL, ABSORBER], LAYERS),
                     steady=dict(tol_k=1e-11, tol_source=1e-10), **kw)
    np.testing.assert_allclose(steady.power, 1.0, rtol=0, atol=5e-9)
    uniform = _run_kw("reflective", lambda t: ([FUEL if t <= 0 else HOT, ABSORBER], LAYERS), **kw)
    planar = TransientSNSolver(
        TriGrid((NR, NC, 2), 1.7), lambda t: ([FUEL if t <= 0 else HOT, ABSORBER], RADIAL),
        KIN, engine_cls=TriSNTransportSolver, active=ACTIVE, **SN).solve(
        N * DT, DT, **_typed(tol_step=1e-9, steady_kwargs=STEADY))
    np.testing.assert_allclose(uniform.power, planar.power, rtol=1e-7)


def _run_kw(axial_bc, problem, tol_step=1e-9, steady=STEADY, **kw):
    grid = TriGrid((NR, NC, 2, NZ), 1.7, height=6.0)
    return TransientSN2D1DSolver(grid, problem, KIN, active=ACTIVE, axial_bc=axial_bc, **SN,
                                 **kw).solve(N * DT, DT, **_typed(tol_step=tol_step, steady_kwargs=steady))


# --------------------------------------------- a near-critical 60 cm core (3-D)
def _tall(nz, rod=False):
    """The core of results/time-unify/t6_reference.py: 6 x 6 x 2 triangles of
    4 cm, nz layers over 60 cm, vacuum all round, k0 ~ 1.00 (nu Sigma_f x 6);
    at t = 0+ the fuel's thermal absorption changes in the top third only:
    -1 % (HOT) or, ``rod``, +30 %."""
    fuel = FUEL.replace(nu_sigma_f=FUEL.nu_sigma_f * 6.0)
    pert = (fuel.replace(name="rod", sigma_a=fuel.sigma_a * np.array([1.0, 1.3])) if rod
            else HOT.replace(nu_sigma_f=HOT.nu_sigma_f * 6.0))
    radial = np.zeros((6, 6, 2), int)
    radial[2:4, 2:4] = 1
    base = np.repeat(radial[..., None], nz, axis=3)
    top = (np.arange(nz) + 0.5) * 60.0 / nz >= 40.0
    pert_map = np.where(top[None, None, None, :] & (base == 0), 2, base)
    return (TriGrid((6, 6, 2, nz), 4.0, height=60.0),
            lambda t: ([fuel, ABSORBER, pert], pert_map if t > 0 else base))


TALL_STEADY = dict(tol_k=1e-10, tol_source=1e-8)


def _tall_2d1d(nz, rod=False, **kw):
    grid, problem = _tall(nz, rod)
    return TransientSN2D1DSolver(grid, problem, KIN, axial_bc="vacuum", **SN, **kw).solve(
        6 * DT, DT, **_typed(tol_step=1e-6, steady_kwargs=TALL_STEADY))


def test_nodal_refit_reproduces_the_steady_drift():
    """The transient refit of the nodal drift (effective transverse leakage =
    the steady-form residual of the flux) applied to a steady 2D/1D nodal
    solution of the perturbed core gives back that solve's own drift
    (measured 5e-11 to 7e-10 relative, 12 and 60 layers)."""
    grid, problem = _tall(12)
    transient = TransientSN2D1DSolver(grid, problem, KIN, axial_bc="vacuum",
                                      axial_discretization="nodal", **SN)
    engine = transient._engine(transient._problem(problem(1.0)))
    engine.solve(tol_k=1e-11, tol_source=1e-10)
    before = [tuple(np.array(a) for a in d) for d in engine.s2d._drift_cur]
    engine._refit_nodal_drift()
    for g, drift in enumerate(engine.s2d._drift_cur):
        scale = max(float(np.max(np.abs(b))) for b in before[g])
        assert max(float(np.max(np.abs(a - b))) for a, b in zip(drift, before[g])) < 1e-8 * scale


def test_nodal_refit_follows_a_strong_axial_insertion(monkeypatch):
    """A rod in the top third (thermal absorption +30 %): the nodal closure on
    12 x 5 cm layers is within 2.7e-3 of FD on 60 layers (the converged
    diffusion-closure solution; FD on the 5 cm layers: 2.4e-2). Broken: the
    drift frozen at its steady value (no per-step refit): 2.2e-2."""
    fine = _tall_2d1d(60, rod=True).power
    good = _tall_2d1d(12, rod=True, axial_discretization="nodal").power
    assert np.max(np.abs(good / fine - 1)) < 5e-3
    monkeypatch.setattr(_Engine2D1D, "_refit_nodal_drift", lambda self: None)
    frozen = _tall_2d1d(12, rod=True, axial_discretization="nodal").power
    assert np.max(np.abs(frozen / fine - 1)) > 1.5e-2


@pytest.mark.slow
def test_matches_the_3d_prism_transient():
    """The proper reference: the 3-D prism S_N transient on the same extruded
    triangles and layers (the 3-D product set whose upper hemisphere is the
    planar set: quadrature_3d(2, 8) for quadrature_2d(2, 8)), 30 layers.
    2D/1D FD diffusion: max |dP/P| 1.0e-3 (60 layers: 3.7e-4; the 3-D
    reference itself moves 7e-4 from 30 to 60 layers, first order in z).
    The frozen-leakage control is test_axial_leakage_follows_the_flux.
    engine="levels" for its step CMFD: 9 sweeps a step on 10 layers, 183 with
    "lu" (200 allowed)."""
    grid, problem = _tall(30)
    reference = TransientSNSolver(grid, problem, KIN, bc="vacuum",
                                  engine_cls=TriSNTransportSolver, engine="levels", n_polar=2,
                                  n_azi=8).solve(6 * DT, DT, **_typed(tol_step=1e-5,
                                                 steady_kwargs=TALL_STEADY))
    result = _tall_2d1d(30)
    assert reference.power[-1] > 1.1
    assert np.max(np.abs(result.power / reference.power - 1)) < 2e-3


@pytest.mark.parametrize("axial", ["fd", "nodal"])
def test_model_api_sn_2d1d_transient(axial):
    """transient(method="sn-2d1d", transport=SN2D1D(...)) on a 3-D Cartesian
    Model is the TransientSN2D1DSolver march (the steady 2D/1D options, the
    materials from materials_at), on_step included."""
    from garnet import SN2D1D, Grid, Model
    grid = Grid(shape=(5, 4, CART_NZ), size=(7.5, 6.0, CART_NZ * 1.5))
    layers = np.repeat(CART_RADIAL[..., None], CART_NZ, axis=2)
    layers[..., CART_NZ // 2:] = np.where(layers[..., CART_NZ // 2:] == 0, 2, 1)
    fuel, absorber = FUEL.replace(name="fuel"), ABSORBER.replace(name="absorber")
    top = fuel.replace(name="top")
    model = Model.from_grid(grid, [fuel, absorber, top], layers, bc="vacuum", kinetics=KIN)
    kw = {} if axial == "fd" else dict(axial_discretization="nodal")
    seen = []
    result = model.transient(
        N * DT, DT, method="sn-2d1d", transport=SN2D1D(n_polar=2, n_azi=8, **kw),
        materials_at=lambda t: {"top": HOT} if t > 0 else {}, device=DEVICE,
        tol_step=1e-9, steady_kwargs=STEADY, on_step=lambda t, flux, p: seen.append(p))
    direct = TransientSN2D1DSolver(
        grid, lambda t: ([fuel, absorber, HOT if t > 0 else top], layers), KIN,
        axial_bc=("vacuum", "vacuum"), n_polar=2, n_azi=8, device=DEVICE, **kw).solve(
        N * DT, DT, **_typed(tol_step=1e-9, steady_kwargs=STEADY))
    assert result.power[-1] > 1.02
    np.testing.assert_allclose(result.power, direct.power, rtol=1e-12)
    # no on_step call at t = 0 (since 2026-12-16, as every other method)
    np.testing.assert_allclose(seen, result.power[1:], rtol=1e-12)
    # grid layout (nx, ny, nz): the top layers carry the perturbed fuel
    from garnet.backend import asnumpy
    flux = np.asarray(asnumpy(direct.flux))
    assert flux.shape == (2,) + grid.shape
    assert result.steady.k_eff == pytest.approx(direct.k0, rel=1e-12)


def _reseed_power(n, scheme, **options):
    """Tri 2D/1D, FD axial diffusion: fuel nu Sigma_f ramping up from t = 0;
    at T/2 the top-half fuel's Sigma_t (so its axial D) up 1 % (an event:
    restart there). Slow neutrons (2e4, 1e3 cm/s): with the default speeds CN
    is stiff on this core's prompt modes and rings."""
    t_end, t_event = 5e-3, 2.5e-3
    kinetics = Kinetics(velocities=[2e4, 1e3], beta=[0.0065], decay=[0.08])
    top = np.where((np.arange(NZ) >= NZ // 2)[None, None, None, :] & (LAYERS == 0), 2, LAYERS)
    cache = {}

    def problem(t):
        key = round(max(float(t), 0.0), 14)
        if key not in cache:
            fuel = FUEL.replace(name=f"f{key}",
                                nu_sigma_f=FUEL.nu_sigma_f * (1 + 0.004 * key / t_end))
            dense = fuel.replace(name=f"d{key}", total=np.asarray(FUEL.total) * 1.01,
                                 sigma_a=np.asarray(FUEL.sigma_a) + 0.01 * np.asarray(FUEL.total))
            cache[key] = ([fuel, ABSORBER, dense], LAYERS if key <= t_event + 1e-12 else top)
        return cache[key]
    grid = TriGrid((NR, NC, 2, NZ), 1.7, height=6.0)
    return TransientSN2D1DSolver(grid, problem, kinetics, active=ACTIVE, axial_bc="vacuum",
                                 **SN, **options).solve(t_end, t_end / n, **_typed(tol_step=1e-10,
                                             steady_kwargs=STEADY, time_scheme=scheme,
                                             bdf_restart_times=[t_event])).power[-1]


def test_theta_reseed_takes_the_axial_leakage_jump(monkeypatch):
    """CN re-seeded at an event that changes the axial D: 8.86e-5, 2.27e-5,
    4.84e-6 at T/10, T/20, T/40 (orders 1.97, 2.23; reference BDF2 at T/160).
    Broken: the jump of -L_z phi left out of the local terms (the S_N
    stepper's startup rates and re-seed): -3.6, 0.42."""
    reference = _reseed_power(160, "bdf2")
    errors = [abs(_reseed_power(n, "crank-nicolson") / reference - 1.0) for n in (10, 20, 40)]
    assert np.log2(errors[1] / errors[2]) > 1.8, errors
    real = _Engine2D1D.t_local_source
    monkeypatch.setattr(_Engine2D1D, "t_local_source",
                        lambda self, g, phi: 0.0 * real(self, g, phi))
    # (the plain iteration: the step CMFD needs the leakage it now misses)
    broken = [abs(_reseed_power(n, "crank-nicolson", step_acceleration="none") / reference - 1.0)
              for n in (10, 20, 40)]
    assert np.log2(broken[1] / broken[2]) < 1.0, broken


def test_model_api_sn_2d1d_initial_steady():
    """initial_steady for the 2D/1D transient: the steady 2D/1D solve (kept
    solver) is adopted -- planar engine, nodal drift and moments -- and the
    march equals the one that solves its own steady state; another axial
    closure is refused."""
    from garnet import SN2D1D, Grid, Model
    grid = Grid(shape=(5, 4, CART_NZ), size=(7.5, 6.0, CART_NZ * 1.5))
    layers = np.repeat(CART_RADIAL[..., None], CART_NZ, axis=2)
    layers[..., CART_NZ // 2:] = np.where(layers[..., CART_NZ // 2:] == 0, 2, 1)
    fuel, absorber = FUEL.replace(name="fuel"), ABSORBER.replace(name="absorber")
    model = Model.from_grid(grid, [fuel, absorber, fuel.replace(name="top")], layers,
                            bc="vacuum", kinetics=KIN)
    nodal = SN2D1D(n_polar=2, n_azi=8, axial_discretization="nodal")
    run = dict(method="sn-2d1d", transport=nodal, device=DEVICE, tol_step=1e-9,
               materials_at=lambda t: {"top": HOT} if t > 0 else {})
    steady = model.steady("sn-2d1d", transport=nodal, device=DEVICE, keep_solver=True,
                          **STEADY)
    own = model.transient(N * DT, DT, steady_kwargs=STEADY, **run)
    given = model.transient(N * DT, DT, initial_steady=steady, **run)
    assert given.k0 == pytest.approx(own.k0, rel=1e-12)
    np.testing.assert_allclose(given.power, own.power, rtol=1e-9)
    fd = model.steady("sn-2d1d", transport=SN2D1D(n_polar=2, n_azi=8), device=DEVICE,
                      keep_solver=True, **STEADY)
    with pytest.raises(ValueError, match="axial operator"):
        model.transient(N * DT, DT, initial_steady=fd, **run)
