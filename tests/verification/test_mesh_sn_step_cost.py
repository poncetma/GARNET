"""S_N time steps on a mesh (2027-01-02): the CMFD-corrected sweeps are mixed and the group solves follow the error, as in
the steady outers, and a step ends confirmed. Same power as a tight step, and fewer sweeps than the former iteration."""

import numpy as np
import pytest

from garnet import SN
from garnet.benchmarks import hpmr_problem
from garnet.mesh_sn import MeshSNTransportSolver
from garnet import mesh_sn_transient

ENGINE = next(c for c in vars(mesh_sn_transient).values() if isinstance(c, type) and "T_INNER_ACCURACY" in vars(c))


@pytest.fixture(scope="module")
def core():
    p = hpmr_problem(1, drums=90.0, data="placeholder", mesh="conforming", sectors=24, absorber_rings=1, size=8.0)
    q = p.turned(95.0)
    return p.to_model(), [(x.materials, x.cell_material, x.mix_material, x.mix_weight) for x in (p, q)]


def _run(core, monkeypatch, **options):
    """Powers and sweeps of two steps, those of the steady solve taken off."""
    model, (old, new) = core
    count, plain = [0], MeshSNTransportSolver._sweep

    def counted(self, *a, **k):
        count[0] += 1
        return plain(self, *a, **k)
    monkeypatch.setattr(MeshSNTransportSolver, "_sweep", counted)
    at = []

    def problem(t):
        if t > 1e-9 and not at:
            at.append(count[0])
        return new if t > 1e-9 else old
    power = model.transient(0.2, 0.1, at=problem, method="sn", device="cpu", transport=SN(n_polar=1, n_azi=4), **options).power
    monkeypatch.undo()
    return np.asarray(power), count[0] - at[0]


def test_steps_are_as_accurate_for_fewer_sweeps(core, monkeypatch):
    tight, _ = _run(core, monkeypatch, tol_step=1e-9)
    now, few = _run(core, monkeypatch)
    monkeypatch.delattr(ENGINE, "T_INNER_ACCURACY")
    monkeypatch.delattr(ENGINE, "t_mix_weights")
    former, many = _run(core, monkeypatch)
    print("power", tight, "errors", now - tight, former - tight, "sweeps", few, "formerly", many)
    assert tight[-1] > 1.01
    assert np.abs(now - tight).max() < 1e-5 and np.abs(former - tight).max() < 1e-5
    assert few < 0.8 * many


def test_the_last_iterations_of_a_step_keep_source_and_fluxes_together():
    """HP-MR, 2-D, 11 groups with upscatter, drums turning: 14 sweeps for the first step; 33 with the CMFD's fission
    source taken without its fluxes once the step is nearly converged (until 2027-01-02)."""
    core = hpmr_problem(1, drums=90.0, data="endfb8", mesh="conforming", sectors=24, absorber_rings=1, size=6.0)

    def at(t):
        p = core.turned(90.0 + 3.0 * t)
        return p.materials, p.cell_material, p.mix_material, p.mix_weight
    out = core.to_model().transient(0.1, 0.1, at=at, method="sn", device="cpu", transport=SN(n_polar=1, n_azi=4))
    print("sweeps", out.step_iterations)
    assert int(np.sum(out.step_iterations)) <= 20
