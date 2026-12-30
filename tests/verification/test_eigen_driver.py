"""The outer iteration of the steady k solves (garnet._eigen_driver).

* Every case of tools/eigen_reference.py (each reaches one branch of an outer
  loop) gives the k of the six loops the driver replaced, which were
  converged to 1e-11 before they were deleted (eigen_reference_k.json,
  2026-12-29). The iterates themselves were compared then, bit for bit or to
  rounding, with 62 deliberate breaks (commits uni-37 and uni-39).
* Where a solve stops, the error left is what was asked for, on cores with a
  high dominance ratio.
* A warm start of any size; its former keyword names.
* The parts on their own: Anderson safeguard, slowest mode, Wielandt shift,
  stopping test, stalled coarse correction.
"""

import json
import os
import sys
import warnings
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from garnet import _eigen_driver as driver
from garnet.backend import asnumpy
from garnet.grid import Grid
from garnet.sn_2d1d import _LayeredEngine

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
import eigen_reference  # noqa: E402

DEVICE = os.environ.get("GARNET_TEST_DEVICE", "cpu")     # on a GPU: the batched groups too
FORMER = json.loads((Path(__file__).parent / "eigen_reference_k.json").read_text())
LIMIT = {"diffusion_float32": 1e-6, "sdp2_float32": 1e-6, "sdp1_float32_defaults": 1e-5,
         "sn_dominance_power": 1e-6}                        # tol_k 1e-6; the others 1e-9


@pytest.mark.parametrize("name", list(eigen_reference.CASES))
def test_the_k_of_the_former_loops(name):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        _, r = eigen_reference.CASES[name](DEVICE)
    if name not in FORMER:                       # stopped by max_outer on purpose
        assert not r.converged
        return
    assert r.converged or name == "diffusion_noisy_inner"
    assert float(r.k_eff) == pytest.approx(FORMER[name], abs=LIMIT.get(name, 2e-9))


# --------------------------------------------------------- where the solves stop
QUAD, POWER = dict(device=DEVICE, **eigen_reference.QUAD), dict(outer_acceleration="power")


def _thick(method):
    """One group, bare, 80 cm = 80 mean free paths, without a CMFD."""
    fuel = eigen_reference._one_group()
    if method == "sn":
        return eigen_reference.SNTransportSolver(
            Grid(shape=(40, 1, 1), size=(80.0, 1.0, 1.0)), fuel, bc=eigen_reference.SLAB,
            **QUAD, **POWER)
    if method == "tri_sn":
        shape = (10, 10, 2)
        return eigen_reference.TriSNTransportSolver(
            eigen_reference.TriGrid(shape=shape, side=8.0, height=1.0), fuel,
            np.zeros(shape, int), bc="vacuum", **QUAD, **POWER)
    if method == "diffusion":
        return eigen_reference._slab(device=DEVICE)
    mesh, _ = eigen_reference._mesh(8, 80.0)
    cells = np.zeros(mesh.n_cells, int)
    if method == "mesh_sn":
        return eigen_reference.MeshSNTransportSolver(mesh, fuel, cells, bc="vacuum",
                                                     **QUAD, **POWER)
    return eigen_reference.UnstructuredDiffusionSolver(mesh, [fuel], cells, device=DEVICE)


@pytest.mark.parametrize("method", ["sn", "tri_sn", "mesh_sn", "gmsh", "diffusion"])
def test_the_error_left_is_the_tolerance(method):
    """Until 2026-12-29 the outers stopped on their last change, whatever the
    dominance ratio: flux errors of 4.8, 23, 8, 14 and 4 tol_source here."""
    exact = _thick(method).solve(tol_k=1e-10, tol_source=1e-9, max_outer=3000)
    r = _thick(method).solve(tol_k=1e-6, tol_source=1e-5, max_outer=3000)
    assert exact.converged and r.converged
    a, b = asnumpy(r.flux), asnumpy(exact.flux)
    assert abs(r.k_eff - exact.k_eff) < 1.5e-6
    assert np.abs(a - b).max() < 1.5e-5 * np.abs(b).max()    # both have mean source 1


# ------------------------------------------------------------------- warm starts
STARTS = ("diffusion_2d", "sp3", "sdp2", "tri_diffusion", "gmsh", "sn", "mesh_sn_step",
          "tri_sn_cell", "prism_cell")


@pytest.mark.parametrize("name", STARTS)
def test_a_start_from_the_solution_of_any_size(name):
    s, r = eigen_reference.CASES[name](DEVICE)
    flux = asnumpy(r.flux)
    same = s.solve(initial_flux=flux, **eigen_reference.TIGHT)
    large = s.solve(initial_flux=1e6 * flux, **eigen_reference.TIGHT)
    assert same.converged and same.k_eff == pytest.approx(r.k_eff, abs=2e-9)
    assert large.outer_iterations == same.outer_iterations
    np.testing.assert_allclose(asnumpy(large.flux), asnumpy(same.flux), rtol=1e-9,
                               atol=1e-9 * flux.max())


@pytest.mark.parametrize("name", ["diffusion_2d", "sp3", "tri_diffusion", "gmsh"])
def test_a_restart_after_a_small_change(name, monkeypatch):
    """From the flux and k before a change of 1e-4 in the absorption, far
    fewer outers than a cold start, and the same answer. Without the limit on
    the inner tolerance the Gmsh solver stopped at its first outer, on the old
    flux (54000 tol_source off, 2026-12-29)."""
    _, before = eigen_reference.CASES[name](DEVICE)
    fuel, water = eigen_reference.MATERIALS
    changed = fuel.replace(sigma_a=np.asarray(fuel.sigma_a) * [1.0, 1.0001, 1.0002])
    monkeypatch.setattr(eigen_reference, "MATERIALS", [changed, water])
    s, cold = eigen_reference.CASES[name](DEVICE)
    # (SP3: the higher moments start from zero with a flux alone)
    warm = s.solve(initial_flux=before.flux, k_guess=before.k_eff, tol_k=1e-7, tol_source=1e-6)
    a, b = asnumpy(warm.flux), asnumpy(cold.flux)
    assert warm.converged and abs(cold.k_eff - before.k_eff) > 1e-6
    assert warm.k_eff == pytest.approx(cold.k_eff, abs=2e-7)
    assert np.abs(a - b).max() < 3e-6 * b.max()
    assert warm.outer_iterations < cold.outer_iterations


@pytest.mark.parametrize("name, old", [("gmsh", "flux0"), ("sn", "phi0"), ("mesh_sn_step", "phi0"),
                                       ("tri_sn_cell", "phi0")])
def test_the_former_names_of_the_start(name, old):
    s, r = eigen_reference.CASES[name](DEVICE)
    with pytest.warns(DeprecationWarning, match="initial_flux"):
        again = s.solve(**{old: asnumpy(r.flux)}, **eigen_reference.TIGHT)
    direct = s.solve(initial_flux=asnumpy(r.flux), **eigen_reference.TIGHT)
    assert again.k_history == direct.k_history
    with pytest.raises(TypeError, match="both"):
        s.solve(**{old: r.flux, "initial_flux": r.flux})


def test_one_start_only():
    s, r = eigen_reference.CASES["diffusion_2d"](DEVICE)
    with pytest.raises(ValueError, match="not both"):
        s.solve(initial_flux=r.flux, state0=s.state)
    with pytest.raises(ValueError, match="shape"):
        s.solve(initial_flux=r.flux[:1])


# --------------------------------------------------------------------- the parts
def test_axial_drift_is_relaxed_from_the_second_alternation():
    """Counted on the k of the outers: the start's k takes no part."""
    def steer(ks):
        s = SimpleNamespace(drift_relaxation_switches=0)
        e = SimpleNamespace(solver=s, auto=True, drift_weight=1.0, alternations=0, k_history=[])
        weights = []
        for k in ks:
            _LayeredEngine._steer_drift(e, k)
            weights.append(e.drift_weight)
        assert s.drift_relaxation_switches == (weights[-1] < 1.0)
        return weights
    assert steer([0.9, 1.0, 1.1, 1.0, 1.1, 1.0]) == [1.0] * 4 + [0.65] * 2
    assert steer([1.1, 1.0, 1.1, 1.0, 1.1]) == [1.0] * 4 + [0.65]
    assert steer([0.9, 1.0, 1.1, 1.08, 1.085, 1.084]) == [1.0] * 6        # it settles


def test_safeguard_tightens_once_and_then_stops_mixing():
    """Errors that never halve: four restarts tighten, four more switch off."""
    tightened = []
    mixing = driver.SourceAnderson(5, np, tighten=lambda: tightened.append(1))
    x, error, depth = np.ones(3), 1.0, []
    for _ in range(9):
        error *= 1.2                               # every call is a restart
        mixing(x, x, error)
        depth.append((len(tightened), mixing.depth))
    assert depth == [(0, 5)] * 3 + [(1, 5)] * 4 + [(1, 1)] * 2


def test_safeguard_leaves_a_converging_map_alone():
    mixing = driver.SourceAnderson(5, np, tighten=lambda: pytest.fail("tightened"))
    x, error = np.ones(3), 1.0
    for i in range(20):
        error *= 1.2 if i % 3 == 0 else 0.5         # overshoots, but gains
        mixing(x, x, error)
    assert mixing.depth == 5


def test_a_stalled_coarse_correction_is_given_up():
    stall = driver.StallGuard(3)
    assert [stall(e) for e in (1.0, 0.5, 0.49, 0.2, 0.2, 0.3, 0.2)] == [False] * 6 + [True]


def test_five_percent_is_the_least_progress():
    stall = driver.StallGuard(3)
    assert [stall(e) for e in (1.0, 0.99, 0.98, 0.97)] == [False] * 3 + [True]


def test_inner_tolerance():
    tol = driver.InnerTolerance(share=0.1, floor=1e-8)
    assert [tol(e, 1.0) for e in (1.0, 1e-4, 1e-9)] == [1e-3, 0.1 * 1e-4, 1e-8]
    assert tol(1.0, 1.0, cap=0.05) == 0.05
    tol.scale, tol.with_k = 0.1, True                  # the larger of error and dk
    assert tol(1e-6, 1e-4) == pytest.approx(1e-6)


def test_fixed_shift_is_held_until_k_climbs():
    shift = driver.WielandtShift(0.1)
    assert shift.next(1.0, 1.0) == 1.1
    assert shift.next(1.04, 0.04) == 1.1            # below half the offset
    assert shift.next(1.06, 0.02) == 1.06 + 0.1


def test_the_slowest_mode_of_the_history():
    """A linear map with the modes 0.97, 0.5 and -0.3."""
    rng = np.random.default_rng(3)
    basis = np.linalg.qr(rng.normal(size=(12, 12)))[0]
    values = np.array([0.97, 0.5, -0.3] + [0.0] * 9)
    solution, x = rng.normal(size=12), rng.normal(size=12)
    mixing = driver.SourceAnderson(6, np)
    assert mixing.slowest() is None
    for _ in range(5):
        out = solution + basis @ (values * (basis.T @ (x - solution)))
        mixing.history.append((x, out))
        x = out
    assert mixing.slowest() == pytest.approx(0.97, abs=1e-6)
    # a solve restarted from its own answer repeats it exactly: no estimate
    still = driver.SourceAnderson(6, np)
    still.history += [(solution, solution)] * 3
    assert still.slowest() is None


def _stops(test, errors, mixing=None, corrected=False):
    """The outer (1, 2, ...) at which a sequence of errors stops."""
    for n in range(1, len(errors) + 1):
        if test(0.0, errors[:n], 1e-9, mixing, corrected):
            return n
    return None


def test_stopping_test_allows_for_the_dominance_ratio():
    """Errors falling by 0.99 per outer have 99 times the last change left."""
    errors = [1e-2 * 0.99 ** i for i in range(1500)]
    def test(**kw):
        return driver.StoppingTest(1.0, 1e-4, resolvable=1e-12, inner_limit=1.0, **kw)
    n = _stops(test(), errors)
    assert errors[n - 1] * 99 == pytest.approx(1e-4, rel=0.02)
    # corrected by a CMFD: the same once four outers show the rate
    assert _stops(test(), errors, corrected=True) == n
    assert not test()(0.0, errors[-1:], 2.0)                  # loose inner solves
    assert not test()(0.0, [9e-6], 1e-9)                      # a warm start's first step
    assert test()(0.0, [9e-6], 1e-9, corrected=True)


def test_mixed_outers_are_judged_by_the_history():
    """Mixing gives errors that fall by 0.3 per outer, on a map whose slowest
    mode is 0.98; the safeguard then ends the mixing. The rate of the errors
    alone stopped mesh S_N 35 times too early (2026-12-29)."""
    mixing = SimpleNamespace(active=True, slowest=lambda: 0.98)
    test = driver.StoppingTest(1.0, 1e-4, resolvable=1e-12, inner_limit=1.0)
    errors = [0.3 ** i for i in range(30)]
    stop = _stops(test, errors, mixing)
    assert errors[stop - 1] < 1e-4 / 49 < errors[stop - 2]
    test = driver.StoppingTest(1.0, 1e-4, resolvable=1e-12, inner_limit=1.0)
    for n in range(1, 7):
        assert not test(0.0, errors[:n], 1e-9, mixing)
    mixing.active = False
    assert errors[8] < 1e-4 and not any(test(0.0, errors[:n], 1e-9, mixing) for n in range(7, 12))
    assert test(0.0, errors[:13], 1e-9, mixing)


def test_a_stalled_cmfd_is_switched_off_in_every_engine():
    """Every accepted CMFD hands back the same wrong flux: no progress."""
    class Engine(driver.EigenEngine):
        has_coarse, measure, off = True, 2.0, None

        def integral(self, x):
            return x.sum()

        def sweep(self, source, k, tol):
            return np.array([[1.0, 0.2], [0.2, 1.0]]) @ source / k

        def coarse(self, k, error):
            self.flip = -getattr(self, "flip", 1.0)
            return np.array([1.0 + 0.1 * self.flip, 1.0 - 0.1 * self.flip]), k

        def scale(self, factor):
            pass

        def coarse_switched_off(self, outer):
            self.off = outer
    engine = Engine()
    out = driver.EigenDriver(engine, np, tolerance=driver.InnerTolerance(),
                             stopping=driver.StoppingTest(1e-8, 1e-7, inner_limit=1e-7),
                             mixing=driver.SourceAnderson(4, np)).solve(np.array([1.0, 0.5]), 1.0)
    assert engine.off == 7 and out.converged
    assert out.k == pytest.approx(1.2, abs=1e-7)
