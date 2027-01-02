"""Peak memory of the nodal axial solver and of the prism corner currents (2027-01-02): work arrays must not grow with
the number of groups or ordinates, and working in parts must not change a result."""

import tracemalloc

import numpy as np
import pytest

from garnet import axial_nodal, tri_sn
from garnet.axial_nodal import AxialNodalSolver


def _solver(groups, columns=400, planes=20):
    rng = np.random.default_rng(1)
    shape = (groups, columns, planes)
    scatter = [[rng.uniform(0.01, 0.02, shape[1:]) if to == at + 1 else None for to in range(groups)] for at in range(groups)]
    s = AxialNodalSolver(rng.uniform(0.5, 1.5, shape), rng.uniform(0.02, 0.1, shape), 5.0, nsf=rng.uniform(0.01, 0.05, shape),
                         chi=np.full(shape, 1.0 / groups), scatter=scatter, closure="sp3",
                         sigma_l={2: rng.uniform(0.3, 0.6, shape), 3: rng.uniform(0.3, 0.6, shape)})
    return s, rng.uniform(0.5, 1.5, shape), rng.uniform(-0.01, 0.02, shape)


def _peak(run):
    tracemalloc.start()
    try:
        run()
        return tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()


def test_the_axial_work_arrays_do_not_grow_with_the_groups():
    """Responses are 0.5 kB a node and group; kept for all groups (the former code) the peak grows by 0.8 kB a node with
    each one (with their factors), now by the currents and fluxes alone."""
    peaks = {}
    for groups in (2, 10):
        s, phi, leak = _solver(groups)
        peaks[groups] = _peak(lambda: s.currents(phi, 1.0, leak))
    per_node = (peaks[10] - peaks[2]) / (8 * 400 * 20)
    print(f"peak {peaks[2] / 1e6:.1f} MB with 2 groups, {peaks[10] / 1e6:.1f} with 10: {per_node:.0f} bytes a node and group")
    assert per_node < 150


@pytest.mark.parametrize("sweeps", [1, 2])
def test_parts_of_the_columns_give_the_same_currents(monkeypatch, sweeps):
    s, phi, leak = _solver(3)
    whole = s.currents(phi, 1.0, leak, sweeps=sweeps).copy()
    average = s.average.copy()
    monkeypatch.setattr(axial_nodal, "RESPONSE_NODES", 7 * 20)               # 7 columns, the last part incomplete
    s.reset()
    np.testing.assert_allclose(s.currents(phi, 1.0, leak, sweeps=sweeps), whole, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(s.average, average, rtol=1e-12)


def test_responses_built_again_give_the_same_currents(monkeypatch):
    """Where the responses of all groups do not fit, every sweep builds them again."""
    s, phi, leak = _solver(3)
    kept = s.currents(phi, 1.0, leak, sweeps=3).copy()
    built, group = [], s._group
    monkeypatch.setattr(s, "_group", lambda *a: built.append(a[0]) or group(*a))
    monkeypatch.setattr(s, "_keeps", lambda factors: False)
    s.reset()
    np.testing.assert_allclose(s.currents(phi, 1.0, leak, sweeps=3), kept, rtol=1e-12, atol=1e-14)
    assert built == [0, 1, 2] * 3


def test_parts_of_the_ordinates_give_the_same_corner_currents(monkeypatch):
    from garnet.benchmarks import hpmr_problem
    from garnet import SN
    m = hpmr_problem(1, 10, 90.0, data="placeholder", central="air").to_model()
    s = m.steady("sn", device="cpu", transport=SN(n_polar=1, n_azi=4), tol_k=1e-3, tol_source=1e-2, keep_solver=True).solver
    d = s._scb
    psi = np.random.default_rng(2).uniform(0.0, 1.0, (s.M, d["K"], d["nc"]))
    peaks, out = [], []
    for values in (1e12, 2.0 * d["K"] * d["nc"]):                            # all ordinates at once, one at a time
        monkeypatch.setattr(tri_sn, "CURRENT_VALUES", values)
        peaks.append(_peak(lambda: out.append(s._scb3d_corner_currents(psi, np))))
    for a, b in zip(*out):
        np.testing.assert_allclose(a, b, rtol=1e-12, atol=1e-14)
    assert peaks[1] < 0.5 * peaks[0]
