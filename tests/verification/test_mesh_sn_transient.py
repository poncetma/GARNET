"""S_N transients on 2-D unstructured meshes (garnet.mesh_sn_transient).

Against one backward-Euler step solved as a single dense system over all groups,
ordinates and corners, against the triangular engine, a quarter core with mirrors
against the whole one, and the engines and the step CMFD against each other. The
meshes have hanging nodes, so cells of different volumes.
"""

import numpy as np
import pytest

from garnet import SN, Kinetics, TimeControl
from garnet.mesh_sn_transient import MeshSNEngine
from test_lattice_refine_mesh import _lattice
from test_mesh_moment_correction import _model
from test_model_refine import FUEL, WATER

KINETICS = Kinetics(velocities=[1e7, 2e5], beta=[0.004, 0.0025], decay=[0.08, 1.2],
                    chi_delayed=[1.0, 0.0])
STEADY = dict(tol_k=1e-11, tol_source=1e-10)
HOT = FUEL.replace(nu_sigma_f=np.asarray(FUEL.nu_sigma_f) * 1.004)
SCHEMES = ("step", "scb")


def _corner(n=6, levels=2):
    half = 0.5 * n
    return _model(n).set_kinetics(KINETICS).refine(
        lambda c: c[0] > 6 and c[1] > 6, levels=levels)


def _run(model, scheme="scb", t_end=0.03, dt=0.01, hot=True, engine=None, n_polar=1, n_azi=8,
         tol_step=1e-9, time_scheme="backward-euler", **kw):
    change = (lambda t: {FUEL.name: HOT} if t > 0 else {}) if hot else None
    return model.transient(t_end, dt, materials_at=change, method="sn", tol_step=tol_step,
                           steady_kwargs=STEADY, time=TimeControl(scheme=time_scheme),
                           transport=SN(scheme=scheme, n_polar=n_polar, n_azi=n_azi, engine=engine),
                           **dict(dict(device="cpu"), **kw))


def _dense_step(model, scheme, dt, isotropic_memory=False):
    """P(dt) of one step after the change of materials, from the steady solver's
    streaming matrices and one dense solve for the angular flux."""
    steady = model.steady("sn", device="cpu", transport=SN(scheme=scheme, n_polar=1, n_azi=8),
                          keep_solver=True, **STEADY)
    s, k = steady.solver, steady.k_eff
    G, M, n, home, V = s.G, s.M, s.cell.size, s.cell, s.volume
    streaming = [s._streaming(m).toarray() for m in range(M)]

    def system(solver, theta, prompt):
        """The matrix over (group, ordinate, unknown)."""
        A = np.zeros((G, M, n, G, M, n))
        u = np.arange(n)
        for g in range(G):
            for m in range(M):
                A[g, m, :, g, m] += streaming[m]
                A[g, m, u, g, m, u] += (solver.st[g].ravel()[home] + theta[g]) * V
            for f in range(G):
                rate = prompt[g] * solver.nsf[f].ravel()[home] / k
                if f == g:
                    rate = rate + solver.ss_self[g].ravel()[home]
                elif solver.scatter[f][g] is not None:
                    rate = rate + solver.scatter[f][g].ravel()[home]
                for m in range(M):
                    for j in range(M):
                        A[g, m, u, f, j, u] -= s.w[j] * rate * V
        return A.reshape(G * M * n, -1)
    chi = np.asarray(FUEL.chi)
    # the steady angular flux: the null vector of the critical system
    psi = np.linalg.svd(system(s, [0, 0], chi))[2][-1].reshape(G, M, n)
    hot = s.with_materials([HOT if m.name == FUEL.name else m for m in model.materials],
                           model.material_map)
    fission = lambda solver, psi: sum(solver.nsf[g].ravel()[home] * (s.w @ psi[g])
                                      for g in range(G)) / k
    F0 = fission(s, psi)
    theta = 1.0 / (KINETICS.velocities * dt)
    beta, lam = np.asarray(KINETICS.beta), np.asarray(KINETICS.decay)
    gain = lam * dt / (1.0 + lam * dt)
    delayed_chi = np.array([1.0, 0.0])
    prompt = chi - delayed_chi * beta.sum() + delayed_chi * (beta * gain).sum()
    memory = np.stack([np.tile(s.w @ p, (M, 1)) for p in psi]) if isotropic_memory else psi
    rhs = np.stack([theta[g] * memory[g] + delayed_chi[g] * F0 * (beta / (1 + lam * dt)).sum()
                    for g in range(G)]) * V
    new = np.linalg.solve(system(hot, theta, prompt), rhs.ravel()).reshape(G, M, n)
    return float((fission(hot, new) @ V) / (F0 @ V))


@pytest.mark.parametrize("scheme", SCHEMES)
def test_one_step_is_the_dense_solution(scheme):
    model = _model(4).set_boundary("vacuum").set_kinetics(KINETICS).refine(
        lambda c: c[0] > 6 and c[1] > 6)
    dt = 1e-4                                       # the time source per ordinate counts
    exact = _dense_step(model, scheme, dt)
    assert exact > 1.003
    power = _run(model, scheme, t_end=dt, dt=dt, tol_step=1e-11).power[-1]
    assert power == pytest.approx(exact, rel=1e-8)
    # broken: the ordinates share the old scalar flux
    assert abs(_dense_step(model, scheme, dt, isotropic_memory=True) / exact - 1) > 1e-6


def test_the_triangular_engine_gives_the_same_transient():
    """Step scheme on a hex lattice with a drum (volume-mixed cells)."""
    lattice = _lattice(3).set_kinetics(KINETICS)
    reactor, mesh = lattice.build(), lattice.refine_mesh(levels=0).set_kinetics(KINETICS)
    name = max(reactor.materials, key=lambda m: np.max(m.nu_sigma_f)).name
    fuel = next(m for m in reactor.materials if m.name == name)
    hot = fuel.replace(nu_sigma_f=np.asarray(fuel.nu_sigma_f) * 1.004)
    for scheme in ("backward-euler", "bdf2", "crank-nicolson"):
        a, b = (m.transient(0.03, 0.01, materials_at=lambda t: {name: hot} if t > 0 else {},
                            method="sn", device="cpu", tol_step=1e-9, steady_kwargs=STEADY,
                            transport=SN(scheme="step", n_polar=1, n_azi=12),
                            time=TimeControl(scheme=scheme)).power for m in (mesh, reactor))
        assert b[-1] > 1.05
        np.testing.assert_allclose(a, b, rtol=1e-7)


@pytest.mark.parametrize("scheme", SCHEMES)
def test_unperturbed_core_stays_and_power_is_the_volume_integral(scheme):
    model = _corner()
    np.testing.assert_allclose(_run(model, scheme, hot=False).power, 1.0, atol=1e-8)
    seen = []
    r = _run(model, scheme, on_step=lambda t, flux, power: seen.append((flux, power)))
    nsf = np.stack([m.nu_sigma_f for m in [HOT if m.name == FUEL.name else m
                                           for m in model.materials]])[model.material_map].T
    volume = model.mesh.area
    rates = [float((nsf * np.stack(flux)).sum(0) @ volume) / power for flux, power in seen]
    np.testing.assert_allclose(rates, rates[0], rtol=1e-10)
    # broken: a plain cell sum is not the power on cells of different volumes
    plain = [float((nsf * np.stack(flux)).sum()) / power for flux, power in seen]
    assert abs(plain[0] / rates[0] * volume.mean() - 1) > 0.01
    np.testing.assert_allclose(r.raw.flux, np.stack(seen[-1][0]), rtol=1e-12)
    assert r.power[-1] > 1.1


@pytest.mark.parametrize("scheme", SCHEMES)
def test_engines_and_step_cmfd_agree(scheme):
    model = _corner()
    runs = [_run(model, scheme, engine=e, solver_kwargs=kw) for e, kw in (
        ("lu", None), ("levels", None), ("lu", dict(step_acceleration="none")),
        ("levels", dict(cmfd_cells=20)))]
    for r in runs[1:]:
        np.testing.assert_allclose(r.power, runs[0].power, rtol=2e-8)


def _drum_run(**kw):
    """The hex core with a drum near prompt criticality."""
    mesh = _lattice(3).refine_mesh(levels=0).set_kinetics(KINETICS)
    fuel = max(mesh.materials, key=lambda m: np.max(m.nu_sigma_f))
    hot = fuel.replace(nu_sigma_f=np.asarray(fuel.nu_sigma_f) * 1.004)
    return mesh.transient(0.02, 0.01, materials_at=lambda t: {fuel.name: hot} if t > 0 else {},
                          method="sn", device="cpu", tol_step=1e-9, steady_kwargs=STEADY,
                          transport=SN(scheme="step", n_polar=1, n_azi=12), **kw)


def test_step_cmfd_saves_sweeps():
    a, b = _drum_run(), _drum_run(solver_kwargs=dict(step_acceleration="none"))
    np.testing.assert_allclose(a.power, b.power, rtol=2e-8)
    assert 1.5 * sum(a.raw.step_iterations) < sum(b.raw.step_iterations)


def test_a_rejected_coarse_step_does_not_keep_a_converged_step_going(monkeypatch):
    """The coarse step refused from the second sweep on, after a large first
    correction: until 2026-12-28 the step ran to max_sweeps and raised."""
    good, coarse, calls = _drum_run(), MeshSNEngine.t_cmfd_coarse, []

    def once(self, S, phi, ctx):
        calls.append(id(ctx))
        return coarse(self, S, phi, ctx) if calls.count(id(ctx)) == 1 else None
    monkeypatch.setattr(MeshSNEngine, "t_cmfd_coarse", once)
    r = _drum_run(max_sweeps=60)
    np.testing.assert_allclose(r.power, good.power, rtol=2e-8)


def test_mirrors():
    """A quarter core with reflective faces against the whole core."""
    from garnet import Model

    def core(whole):
        size = 48.0 if whole else 24.0
        n = 12 if whole else 6
        model = Model(size=(size, size), cells=(n, n)).fill(WATER)
        low = 12.0 if whole else 0.0
        model.add_box(FUEL, x=(low, low + 24.0 if whole else 12.0),
                      y=(low, low + 24.0 if whole else 12.0))
        side = "vacuum" if whole else ("reflective", "vacuum")
        model.set_boundary(x=side, y=side).set_kinetics(KINETICS)
        middle = 24.0 if whole else 0.0
        return model.refine(lambda c: max(abs(c[0] - middle), abs(c[1] - middle)) < 5.0)
    quarter, whole = (_run(core(w)).power for w in (False, True))
    assert whole[-1] > 1.05
    np.testing.assert_allclose(quarter, whole, rtol=2e-8)


def test_a_wrong_state_misses(monkeypatch):
    """Broken: cell volumes ignored in the stepper's sums; the step CMFD's
    currents off (costs sweeps, never the answer)."""
    model = _corner()
    good = _run(model)
    init = MeshSNEngine.__init__

    def flat(self, steady):
        init(self, steady)
        self.part = np.ones_like(self.part)
    monkeypatch.setattr(MeshSNEngine, "__init__", flat)
    try:
        bad = _run(model, max_sweeps=60).power
    except RuntimeError:
        return
    assert np.max(np.abs(bad / good.power - 1)) > 1e-4


@pytest.mark.parametrize("scheme", SCHEMES)
def test_gpu(scheme):
    cp = pytest.importorskip("cupy")
    if not cp.cuda.is_available():
        pytest.skip("no GPU")
    model = _corner()
    a, b = (_run(model, scheme, device=d) for d in ("gpu", "cpu"))
    np.testing.assert_allclose(a.power, b.power, rtol=2e-8)


def test_a_recorded_sweep_survives_an_emptied_memory_pool():
    """A group's sweep is replayed as a CUDA graph. Its temporaries must not go back to the pool: a transient that ran
    short of memory emptied it, and the next sweep was an illegal access. In a process of its own, which that kills."""
    cp = pytest.importorskip("cupy")
    if not cp.cuda.is_available():
        pytest.skip("no GPU")
    import subprocess
    import sys
    code = """
import cupy as cp, numpy as np
from garnet import SN
from garnet.benchmarks import hpmr_problem
from garnet._mesh_sweep import LevelSweep
LevelSweep.MODE = "launches"
m = hpmr_problem(1, 10, drums=90.0, data="placeholder", mesh="conforming", sectors=24, absorber_rings=1, size=8.0).to_model()
s = m.steady("sn", device="gpu", transport=SN(n_polar=1, n_azi=4), keep_solver=True, tol_k=1e-4, tol_source=1e-3).solver
q = np.ones(s.home.size)
first = s._sweep(0, q, s._incoming[0])[0]
assert s._levels.graphs, s._levels.graph_error
cp.get_default_memory_pool().free_all_blocks()
hold = [cp.full(1000, 7.0) for _ in range(20000)]          # over the addresses that were freed
again = s._sweep(0, q, s._incoming[0])[0]
assert np.allclose(first, again, rtol=1e-13, atol=0.0)
print("same")
"""
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=600)
    assert out.stdout.strip().endswith("same"), out.stderr[-2000:]
