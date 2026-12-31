"""The SP_N/SDP_N step solved as one linear system (``step_solver=
"monolithic"``, garnet._moment_step, added 2026-12-29), against the fixed
point on the fission source and, for SP1, against diffusion's own monolithic
step (another operator and another preconditioner).

Broken on purpose (2026-12-29), the relative power error against RTOL 3e-8:
the emission weight 0.1 % low, 0.2; the carried time source left out, 0.99;
upscatter left out of the operator, 0.6; the r-z source weight left out,
0.99994; the moving fuel's part linear in the step's source left out, 8.3e-4
against 1e-6. Without the amplitude correction, or with its balance at zero,
the iteration count fails.
"""

import numpy as np
import pytest

from garnet import CylindricalModel, Kinetics, TriReactor
from garnet.precursor_drift import ExternalLoop, PrecursorFlow
from garnet.transient import StepNotConverged
from garnet.tri import TriGrid
from test_spn_transient_step import CORES, F3, HOT, KIN, R3, TIGHT

RTOL = 3e-8


def _run(core, method, *, step_solver="monolithic", tol_step=1e-9, hot=HOT, t_end=0.03, dt=0.01, **kw):
    kw.setdefault("steady_kwargs", TIGHT)
    return core.transient(t_end, dt, materials_at=lambda t: {"fuel": hot} if t > 0 else {},
                          method=method, device="cpu", tol_step=tol_step,
                          step_solver=step_solver, **kw)


@pytest.fixture(scope="module", params=list(CORES))
def core(request):
    return CORES[request.param]()


@pytest.mark.parametrize("method", ["sp3", "sdp1", "sdp2"])
def test_same_transient_as_the_fixed_point(core, method):
    mono, fixed = _run(core, method), _run(core, method, step_solver="fixed-point")
    assert mono.power[-1] > 2.0                               # the step matters
    np.testing.assert_allclose(mono.power, fixed.power, rtol=RTOL)       # 5e-10
    for a, b in ((mono.flux, fixed.flux), (mono.precursors, fixed.precursors)):
        np.testing.assert_allclose(a, b, rtol=0, atol=1e-7 * np.abs(b).max())
    assert max(mono.step_iterations) <= 16                    # 8 hexagonal, 13 Cartesian


@pytest.mark.parametrize("scheme", ["bdf2", "crank-nicolson"])
def test_every_time_scheme(core, scheme):
    from garnet import TimeControl
    time = TimeControl(scheme=scheme)
    np.testing.assert_allclose(_run(core, "sp3", time=time).power,
                               _run(core, "sp3", step_solver="fixed-point", time=time).power,
                               rtol=RTOL)


def test_sp1_is_the_diffusion_monolithic_step(core):
    sp1, diffusion = _run(core, "sp1"), _run(core, "diffusion")
    np.testing.assert_allclose(sp1.power, diffusion.power, rtol=RTOL)


def test_the_amplitude_correction_saves_iterations(core):
    with_it = _run(core, "sp3")
    without = _run(core, "sp3", multigroup_kwargs=dict(coarse_correction=False))
    np.testing.assert_allclose(with_it.power, without.power, rtol=RTOL)
    assert sum(with_it.step_iterations) < sum(without.step_iterations)


def test_cylindrical_source_weight():
    core = (CylindricalModel(radius=30.0, height=40.0, cells=(6, 8)).fill(R3)
            .add_box(F3, r=(0, 20), z=(10, 30)).set_kinetics(KIN))
    mono, fixed = _run(core, "sp3"), _run(core, "sp3", step_solver="fixed-point")
    assert abs(mono.power[-1] - 1.0) > 1e-2
    np.testing.assert_allclose(mono.power, fixed.power, rtol=RTOL)


@pytest.mark.parametrize("method", ["sp3", "sdp3"])
def test_moving_fuel(method):
    """The delayed emission of drifting precursors depends on the step's own
    fission source: part of the operator."""
    mm = np.ones((6, 6, 2), int)
    mm[:, 2:4, :] = 0
    grid = TriGrid(mm.shape, 4.0, 1.0)
    v = np.zeros((3,) + grid.shape)
    v[1] = 30.0
    flow = PrecursorFlow(grid, v, fluid=mm == 0, loop=ExternalLoop(transit_time=2.0))
    fuel, hot = F3.replace(nu_sigma_f=[0.009, 0.03, 0.3]), F3.replace(nu_sigma_f=[0.009, 0.03, 0.3], sigma_a=[0.008, 0.02, 0.0699])
    reactor = TriReactor(grid, [fuel, R3], mm).set_kinetics(
        Kinetics(velocities=[1.0e7, 1.0e6, 3.0e5], beta=[0.0065], decay=[0.08],
                 chi_delayed=[1.0, 0.0, 0.0]))

    def march(step_solver, flow):
        s = reactor.stepper(0.1, 0.05, device="cpu", method=method, precursor_flow=flow,
                            materials_at=lambda t: {"fuel": hot} if t > 0 else {},
                            tol_step=1e-8, steady_kwargs=TIGHT, step_solver=step_solver)
        s.advance(0.05)
        saved = s.save_state()
        s.advance(0.05)
        power = s.result().power
        s.restore_state(saved)
        s.advance(0.05)                                       # a checkpoint repeats the step
        np.testing.assert_allclose(s.result().power, power, rtol=1e-12)
        return s.result()
    mono, fixed, still = march("monolithic", flow), march("fixed-point", flow), march("monolithic", None)
    assert abs(mono.power[-1] / still.power[-1] - 1.0) > 1e-4   # the flow matters
    np.testing.assert_allclose(mono.power, fixed.power, rtol=1e-6)


@pytest.mark.parametrize("setting", [dict(max_sweeps=300), dict(anderson_depth=4),
                                     dict(scatter_subsweeps=6), dict(rebalance=False)])
def test_the_default_step(setting):
    """Monolithic, unless a setting of the fixed point is given (then the
    default solve is the fixed point's, iteration for iteration)."""
    core = CORES["hexagonal"]()
    default, mono = _run(core, "sp3", step_solver=None), _run(core, "sp3")
    assert list(default.step_iterations) == list(mono.step_iterations)
    np.testing.assert_array_equal(default.power, mono.power)
    chosen = _run(core, "sp3", step_solver=None, **setting)
    fixed = _run(core, "sp3", step_solver="fixed-point", **setting)
    assert list(chosen.step_iterations) == list(fixed.step_iterations)
    np.testing.assert_array_equal(chosen.power, fixed.power)
    assert list(chosen.step_iterations) != list(mono.step_iterations)


def test_refusals():
    core = CORES["hexagonal"]()
    with pytest.raises(StepNotConverged):
        _run(core, "sp3", multigroup_kwargs=dict(maxiter=2))
    with pytest.raises(ValueError, match="unknown multigroup_kwargs"):
        _run(core, "sp3", multigroup_kwargs=dict(energy_anderson=2))
    with pytest.raises(ValueError, match="step_solver must be"):
        _run(core, "sp3", step_solver="direct")
    with pytest.raises(ValueError, match="needs step_solver='monolithic'"):
        _run(core, "sp3", step_solver="fixed-point", multigroup_kwargs=dict(maxiter=2))
    # prompt-supercritical and too wide: no positive solution
    with pytest.raises(StepNotConverged, match="non-physical fission source"):
        _run(core, "sp3", hot=F3.replace(sigma_a=[0.008, 0.02, 0.055]), t_end=0.1, dt=0.05)


@pytest.mark.parametrize("order", [None, 1, 3])
def test_single_precision_steps_say_when_rounding_limits_them(order):
    """Diffusion (None), SP1 and SP3 on a 1 m slab after a kick, 20 steps. Before
    2026-12-31 every SP_N step in float32 ran out of iterations, asking for a
    residual below its rounding. 0.1 ms steps, 2 cm cells: P within 4e-5 of
    float64, silently; 10 ms steps: 0.1 % off, with one RuntimeWarning from
    the steps (the steady state is good to 0.3 pcm and silent). float64 is
    silent. Broken on purpose (no check in the steps): no warning."""
    import warnings

    from garnet import Grid, Kinetics, Material, TransientSolver
    from garnet.transient import TransientSPNSolver
    kinetics = Kinetics(velocities=[1e6], beta=[0.0065], decay=[0.08])
    mmap = np.zeros((50, 1, 1), int)
    mmap[20:30] = 1

    def core(t):
        a = 0.02 if t <= 0 else 0.02 * (1 - 1e-3)
        return [Material(name="fuel", diffusion=[1.0], sigma_a=[a], nu_sigma_f=[0.024], total=[1 / 3],
                         sigma_s=[[1 / 3 - a]]),
                Material(name="reflector", diffusion=[1.0], sigma_a=[0.01], nu_sigma_f=[0.0],
                         total=[1 / 3], sigma_s=[[1 / 3 - 0.01]])], mmap

    def run(dt, dtype):
        cls, kw = (TransientSolver, {}) if order is None else (TransientSPNSolver, dict(order=order))
        solver = cls(Grid((50, 1, 1), (100.0, 1.0, 1.0)), core, kinetics, device="cpu", dtype=dtype,
                     bc=("vacuum", "reflective", "reflective"), **kw)
        with warnings.catch_warnings(record=True) as seen:
            warnings.simplefilter("always")
            r = solver.solve(t_end=20 * dt, dt=dt, step_solver="monolithic",
                             steady_kwargs=dict(tol_k=1e-7, tol_source=1e-6))
        return np.asarray(r.power)[-1], [str(w.message) for w in seen
                                         if "single precision" in str(w.message)]
    for dt, limited in ((1e-4, False), (1e-2, True)):
        (double, silent), (single, said) = run(dt, np.float64), run(dt, np.float32)
        off = abs(single / double - 1)
        assert not silent and len(said) == limited, (off, said)
        assert all("this transient" in s for s in said)
        assert (off > 3e-4) if limited else (off < 1e-4)


@pytest.mark.parametrize("order", [None, 3])
def test_a_single_precision_transient_starts_with_tolerances_it_can_reach(order):
    """The published 3-D HP-MR, 2 groups, one step: before 2026-12-31 the steady
    state at 1e-8 / 1e-7 ran through its 2000 outers and the transient failed."""
    from garnet.benchmarks.hpmr import build_hpmr3d
    model = build_hpmr3d(2, 10, 0.0, absorber="polar").to_model()
    r = model.transient(1e-3, 1e-3, method="diffusion" if order is None else "sp3", device="cpu",
                        solver_kwargs=dict(dtype=np.float32))
    assert abs(np.asarray(r.power)[-1] - 1.0) < 1e-5
