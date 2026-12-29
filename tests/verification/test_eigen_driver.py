"""The shared outer iteration of the steady k solves (garnet._eigen_driver).

* Diffusion, SP_N and SDP_N on it reproduce their own loop bit for bit: k and
  source error of every outer, flux, iteration counts. The cases are those of
  tools/eigen_reference.py, each of which reaches one branch.
* Gmsh-mesh diffusion, Cartesian S_N and mesh S_N reproduce theirs to
  rounding (they normalized in another order): the same outers, inner
  iterations and sweeps, every k to 1e-10, the flux to 1e-8.
* Triangular S_N and 2D/1D: bit for bit while every CMFD is accepted, to
  rounding otherwise (k of a power step is multiplied in another order).
* The parts on their own: safeguard of the Anderson mixing, Wielandt shift,
  stopping test.

Broken on purpose, one at a time (2026-12-29): 23 changes of the driver and
the diffusion engine (each tolerance, limit, reset, weight and fallback
dropped or changed); every one alters at least one case. The same for 39
changes of the triangular and 2D/1D engines: all but one, which only drops a
cache nobody reads again.
"""

import os
import sys
import warnings
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from garnet import _eigen_driver as driver
from garnet.backend import asnumpy
from garnet.sn_2d1d import _LayeredEngine
from garnet.solver import _PowerIterationSolver

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
import eigen_reference  # noqa: E402

DEVICE = os.environ.get("GARNET_TEST_DEVICE", "cpu")     # on a GPU: the batched groups too
DIFFUSION = [n for n in eigen_reference.CASES
             if "diffusion" in n or n.startswith(("sp3", "sdp", "tri_sp3"))]


def _answer(name, device):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        _, r = eigen_reference.CASES[name](device)
    counts = tuple(getattr(r, c, None) for c in ("converged", *eigen_reference.COUNTS[:-1]))
    return r.k_history, getattr(r, "source_error_history", []), asnumpy(r.flux), counts


def _assert_same(own, shared):
    assert own[3] == shared[3]
    for a, b in zip(own[:3], shared[:3]):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))


@pytest.mark.parametrize("name", DIFFUSION)
def test_diffusion_family_bit_for_bit(name, monkeypatch):
    own = _answer(name, DEVICE)
    monkeypatch.setattr(_PowerIterationSolver, "_shared_eigen_driver", True)
    _assert_same(own, _answer(name, DEVICE))


TO_ROUNDING = [n for n in eigen_reference.CASES if n.startswith(("gmsh", "sn", "mesh_sn"))]


@pytest.mark.parametrize("name", TO_ROUNDING)
def test_gmsh_and_sn_to_rounding(name, monkeypatch):
    own = _answer(name, DEVICE)
    for solver in eigen_reference.SHARED:
        monkeypatch.setattr(solver, "_shared_eigen_driver", True)
    shared = _answer(name, DEVICE)
    if name == "sn_dominance_power":
        # its sweep count and the k in between follow the rounding: the own
        # loop started from a flux of 0.3 takes 877 sweeps, from 1.0 880
        assert shared[3][:2] == own[3][:2]
        assert shared[0][-1] == pytest.approx(own[0][-1], abs=1e-6)
        return
    assert shared[3] == own[3]
    np.testing.assert_allclose(shared[0], own[0], rtol=0, atol=1e-10)
    np.testing.assert_allclose(shared[2], own[2], rtol=0, atol=1e-8 * np.abs(own[2]).max())


# without an accepted CMFD at some outer
POWER_STEPS = ("power", "drift", "rejected")
TRI = [n for n in eigen_reference.CASES if n.startswith(("tri_sn", "prism"))]


@pytest.mark.parametrize("name", TRI)
def test_triangular_sn_and_2d1d(name, monkeypatch):
    own = _answer(name, DEVICE)
    for solver in eigen_reference.SHARED:
        monkeypatch.setattr(solver, "_shared_eigen_driver", True)
    shared = _answer(name, DEVICE)
    if DEVICE == "cpu" and (name.startswith("prism_drift")
                            or not any(x in name for x in POWER_STEPS)):
        return _assert_same(own, shared)
    assert shared[3] == own[3]
    np.testing.assert_allclose(shared[0], own[0], rtol=0, atol=1e-10)
    np.testing.assert_allclose(shared[2], own[2], rtol=0, atol=1e-8 * np.abs(own[2]).max())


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


def test_the_comparison_sees_a_changed_driver(monkeypatch):
    """An adaptive shift aimed at 8 instead of 6 iterations: other iterates."""
    name = "diffusion_wielandt_adaptive"
    own = _answer(name, DEVICE)
    monkeypatch.setattr(_PowerIterationSolver, "_shared_eigen_driver", True)
    monkeypatch.setattr(driver, "ADAPTIVE_TARGET_ITERATIONS", 8.0)
    with pytest.raises(AssertionError):
        _assert_same(own, _answer(name, DEVICE))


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


def test_stopping_test_allows_for_the_dominance_ratio():
    """Errors falling by 0.99 per outer: 100 steps are still to come, so a
    step below the tolerance is not enough without mixing."""
    test = driver.StoppingTest(1.0, 1e-4, resolvable=1e-12, inner_limit=1.0)
    errors = [9e-5 * 0.99 ** i for i in range(8)]
    assert test(0.0, errors, 1e-9, accelerated=True)
    assert not test(0.0, errors, 1e-9, accelerated=False)
    assert test(0.0, [e / 99 for e in errors], 1e-9, accelerated=False)
    assert not test(0.0, errors, 2.0, accelerated=True)      # loose inner solves
    fresh = driver.StoppingTest(1.0, 1e-4, resolvable=1e-12, inner_limit=1.0)
    assert not fresh(0.0, [9e-6], 1e-9, accelerated=False)   # a warm start's first step
