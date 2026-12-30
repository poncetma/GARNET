"""The step CMFD of the 2D/1D transient (2026-12-28).

An accelerator: P(t) equals the plain iteration's within 10 x tol_step at
tol_step 1e-9 (the maintainer's rule), in under half the sweeps, for every
planar engine and axial closure. The case is an insertion in the top half of
a small leaky core (P 1.09-1.11 after five 1 ms steps, W / Fx about 110).
Measured sweeps per step, plain -> CMFD: triangles 53..29 -> 11..7, SCB
49..27 -> 10..6, Cartesian 30..18 -> 9..6.

With the corner SCB, the triangles' default since 2026-12-29: 15..10 with the
corner fluxes mixed (test_the_shape_inside_a_triangle_is_mixed).

Broken on purpose, one ingredient at a time: the coarse operator without the
time shift, without the axial operator, or fitted to currents of a sweep
without the time source fails or needs at least twice the sweeps; without the
wait for small corrections the SCB step ends more than 10 x tol_step off.

The nodal closure's source moments: until 2026-12-28 every sweep's rebalance
factor multiplied them, so the power depended on the iteration path (7e-4
between runs with and without the rebalance).
"""

import numpy as np
import pytest

import test_sn2d1d_transient as T
from garnet import Grid, TimeControl, TriGrid, _coarse_cmfd
from garnet.sn2d1d_stepper import TransientSN2D1DSolver, _Engine2D1D

TOL = 1e-9
STEADY = dict(tol_k=1e-11, tol_source=1e-10)


def _tri(**kw):
    top = np.where((np.arange(T.NZ) >= T.NZ // 2)[None, None, None, :] & (T.LAYERS == 0), 2,
                   T.LAYERS)
    grid = TriGrid((T.NR, T.NC, 2, T.NZ), 1.7, height=6.0)
    return TransientSN2D1DSolver(
        grid, lambda t: ([T.FUEL, T.ABSORBER, T.HOT], T.LAYERS if t <= 0 else top), T.KIN,
        active=T.ACTIVE, axial_bc="vacuum", **dict(T.SN, **kw))


def _cart(**kw):
    layers = np.repeat(T.CART_RADIAL[..., None], 4, axis=2)
    top = np.where((np.arange(4) >= 2)[None, None, :] & (layers == 0), 2, layers)
    return TransientSN2D1DSolver(
        Grid(shape=(5, 4, 4), size=(7.5, 6.0, 6.0)),
        lambda t: ([T.FUEL, T.ABSORBER, T.HOT], layers if t <= 0 else top), T.KIN,
        axial_bc="vacuum", **dict(T.SN, **kw))


def _march(build, n=5, tol_step=TOL, time_scheme="backward-euler", rebalance=True, **kw):
    return build(**kw).solve(n * 1e-3, 1e-3, tol_step=tol_step, steady_kwargs=STEADY,
                             rebalance=rebalance, time=TimeControl(scheme=time_scheme))


NODAL = dict(axial_discretization="nodal")
CASES = {
    "tri-lu": (_tri, dict(engine="lu", device="cpu")),
    "tri-levels": (_tri, dict(engine="levels")),
    "tri-scb": (_tri, dict(engine="levels", scheme="scb")),
    "tri-lu-scb": (_tri, dict(engine="lu", scheme="scb", device="cpu")),
    "tri-sp3": (_tri, dict(axial_solver="sp3")),
    "tri-nodal": (_tri, NODAL),
    "tri-bdf2": (_tri, dict(scheme_t="bdf2")),
    "cart": (_cart, {}),
    "cart-nodal": (_cart, NODAL),
    "cart-reflective": (_cart, dict(radial_bc=(("reflective", "vacuum"), ("reflective", "vacuum")))),
}


def _case(name):
    build, kw = CASES[name]
    kw = dict(kw)
    return build, kw.pop("scheme_t", "backward-euler"), kw


@pytest.mark.parametrize("name", CASES)
def test_power_is_the_plain_iterations_in_fewer_sweeps(name):
    build, scheme, kw = _case(name)
    # the plain iteration at 0.1 TOL: at TOL it ends up to 8 x TOL off itself
    # (corner SCB; the accelerated step 3.4 x)
    plain = _march(build, tol_step=0.1 * TOL, time_scheme=scheme, step_acceleration="none",
                   **kw)
    solver = build(**kw)
    cmfd = solver.solve(5e-3, 1e-3, tol_step=TOL, steady_kwargs=STEADY,
                        time=TimeControl(scheme=scheme))
    print(name, plain.step_iterations, cmfd.step_iterations,
          np.max(np.abs(cmfd.power / plain.power - 1)))
    assert plain.power[-1] > 1.05
    np.testing.assert_allclose(cmfd.power, plain.power, rtol=10 * TOL)
    assert sum(cmfd.step_iterations) < 0.4 * sum(plain.step_iterations)
    assert solver._cmfd_events and {e[0] for e in solver._cmfd_events} == {"ok"}


def test_the_shape_inside_a_triangle_is_mixed(monkeypatch):
    """Corner SCB (the default since 2026-12-29): the CMFD corrects cell means
    only. With the corner fluxes mixed from sweep to sweep a step takes 10-15
    sweeps and ends 3.4 x tol_step off a run at tol_step 1e-10. Without
    (the engine's hook hidden): 21-41 sweeps, and 17-23 x tol_step off."""
    kw = dict(engine="lu", device="cpu", scheme="scb", scb_form="corner")
    fine, mixed = _march(_tri, tol_step=1e-10, **kw), _march(_tri, **kw)
    assert max(mixed.step_iterations) <= 18
    np.testing.assert_allclose(mixed.power, fine.power, rtol=6 * TOL)
    monkeypatch.delattr(_Engine2D1D, "t_corner_mix")
    plain = _march(_tri, **kw)
    assert sum(plain.step_iterations) > 1.8 * sum(mixed.step_iterations)
    assert np.max(np.abs(plain.power / fine.power - 1)) > 10 * TOL


@pytest.mark.parametrize("build", [_tri, _cart])
def test_two_grid_solve_is_the_group_lus(build):
    """The coarse solver chosen above 5000 cells solves the same system. It
    only steers the sweeps, so the power agrees to TOL (1e-12 on the CPU).
    On a GPU one solver repeated is up to 4.8e-9 off itself (four runs on a
    GH200, 2026-12-30: within what tol_step leaves, all 3e-9 to 5e-9 off a run
    at tol_step 1e-11), so the limit there is the module's 10 x TOL. Broken:
    with an error of 1e-6 across its solution the steps do not converge."""
    lu, two = (_march(build, n=3, cmfd_two_level=b) for b in (0, 2))
    np.testing.assert_allclose(two.power, lu.power,
                               rtol=TOL if T.DEVICE == "cpu" else 10 * TOL)
    assert list(two.step_iterations) == list(lu.step_iterations)


def test_the_auto_choice(monkeypatch):
    s = _tri()
    problem = s._problem(s.problem_at(0.0))
    assert s.step_acceleration == "auto" and s._engine(problem).cmfd_two_level == 0
    monkeypatch.setattr(_coarse_cmfd, "HOST_MAX_CELLS", 30)
    assert s._engine(problem).cmfd_two_level > 1
    with pytest.raises(ValueError, match="step_acceleration"):
        _tri(step_acceleration="dsa")


def _sweeps_or_failure(build, **kw):
    try:
        return sum(_march(build, n=1, **kw).step_iterations)
    except (RuntimeError, np.linalg.LinAlgError):
        return np.inf


@pytest.mark.parametrize("part", ["time shift", "axial operator", "time source"])
@pytest.mark.parametrize("build", [_tri, _cart])
def test_broken_operator_loses_the_acceleration(build, part, monkeypatch):
    good = _sweeps_or_failure(build)
    factor = _Engine2D1D.t_cmfd_factor
    if part == "time shift":
        def broken(self, g, *args):
            f = factor(self, g, *args)
            from scipy.sparse import diags
            from scipy.sparse.linalg import factorized
            A = f.matrix - diags(np.where(self._act_flat, self.sigma_t_shift[g], 0.0))
            return _coarse_cmfd.CoarseGroupFactor(factorized(A.tocsc()), A.tocsr())
    elif part == "axial operator":
        def broken(self, g, *args):
            f = factor(self, g, *args)
            from scipy.sparse.linalg import factorized
            A = (f.matrix - self.s2d._axial_matrix(g)).tocsr()
            return _coarse_cmfd.CoarseGroupFactor(factorized(A.tocsc()), A)
    else:
        def broken(self, g, src, psi_old, state):
            return factor(self, g, src, 0.0 * psi_old, state)
    monkeypatch.setattr(_Engine2D1D, "t_cmfd_factor", broken)
    bad = _sweeps_or_failure(build)
    print(part, good, bad)
    assert bad >= 2 * good


def test_the_step_waits_for_small_corrections(monkeypatch):
    """W / Fx = 110: at the first sweep whose change passes, the SCB step is
    still ten times tol_step off."""
    # the cell form: with corner sources the change of the corners decides
    kw = dict(engine="levels", scheme="scb", scb_form="cell")
    exact = _march(_tri, tol_step=1e-11, **kw).power
    good = _march(_tri, **kw).power
    monkeypatch.setattr(_Engine2D1D, "T_CMFD_CORRECTION", None)
    early = _march(_tri, **kw).power
    errors = [float(np.max(np.abs(p / exact - 1))) for p in (good, early)]
    print("errors", errors)
    assert errors[0] < 5 * TOL and errors[1] > 10 * TOL


@pytest.mark.parametrize("build", [_tri, _cart])
def test_nodal_power_does_not_depend_on_the_iteration_path(build, monkeypatch):
    exact = _march(build, rebalance=False, **NODAL).power
    good = _march(build, step_acceleration="none", **NODAL).power
    np.testing.assert_allclose(good, exact, rtol=30 * TOL)     # 1.1e-8 on a GPU

    def scaled(self, state, factor):                     # the former scaling
        if self._phi_now is not None:
            self._phi_now = [None if f is None else f * factor for f in self._phi_now]
        self.s2d.axial_nodal.moments *= factor
        self._save_nodal()

    refit = _Engine2D1D._refit_nodal_drift

    def unscaled_refit(self):
        self._moment_norm = None
        refit(self)
    monkeypatch.setattr(_Engine2D1D, "t_scale", scaled)
    monkeypatch.setattr(_Engine2D1D, "_refit_nodal_drift", unscaled_refit)
    on, off = (_march(build, rebalance=r, **NODAL).power for r in (True, False))
    print("former scaling: path dependence", np.max(np.abs(on / off - 1)))
    assert np.max(np.abs(on / off - 1)) > 1e-4
