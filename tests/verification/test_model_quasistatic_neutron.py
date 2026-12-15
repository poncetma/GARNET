"""Standalone neutron quasi-static transients (no thermal physics).

The quasi-static driver (``garnet.quasistatic._coupled_quasistatic``) runs
without thermal physics when its context has no thermal materials, feedback or
power; ``transient(time=TimeControl(quasistatic=QuasiStatic(...)))`` uses that path. Against
the full neutron transient on the two-group core of
test_quasistatic_accuracy.py (power x2.2 in 10 ms, x-z), measured maximum
relative power errors (2026-12-07):

    shape_dt   IQS        adiabatic
    1 dt       7.4e-9     (IQS is then one full backward-Euler step)
    2 dt       4.8e-4
    4 dt       2.0e-3     1.1e-2
    8 dt       5.5e-3

(r-z: 1.5e-9, 2.1e-4, 7.9e-4, 2.0e-3; adiabatic 3.4e-3.) The coupled path is
unchanged bit for bit (results/api-p4/qs/coupled_snapshot.py, 48 arrays).
Broken on purpose: the IQS corrector disabled (start-shape kinetics over the
interval) loses the convergence rate.
"""

import numpy as np
import pytest

import garnet.quasistatic as qs
from garnet import (DiffusionEigenSolver, HexLattice, Kinetics, Material, Model,
                    PWR_TWO_GROUP, quasistatic_coupled_transient)
from garnet.coupling import CouplingContext
from garnet.transient import TransientSolver
from garnet import QuasiStatic, TimeControl

BASE = PWR_TWO_GROUP
KIN = Kinetics(velocities=[1e7, 2.2e5], beta=[0.002, 0.004], decay=[0.08, 1.0],
               chi_delayed=[0.8, 0.2])
INSERTED = BASE.replace(name="inserted", sigma_a=BASE.sigma_a * np.array([1.0, 0.985]))
DT, T_END = 2.5e-4, 0.01
EIGEN = {"tol_k": 1e-11, "tol_source": 1e-11}
GRID = Model(size=(60.0, 1.0, 60.0), cells=(8, 1, 6)).grid


def _problem():
    base = np.zeros(GRID.shape, np.int32)
    inserted = base.copy()
    inserted[:3] = 1
    states = (([BASE, BASE], base), ([BASE, INSERTED], inserted))
    return lambda t: states[0] if t <= 0.0 else states[1]


def _context():
    return CouplingContext(grid=GRID, materials=[BASE, BASE],
                           material_map=np.zeros(GRID.shape, np.int32),
                           thermal_materials=None, feedback=None, total_power=None,
                           bc="reflective", device="cpu", kinetics=KIN,
                           solver_cls=DiffusionEigenSolver, eigen_kwargs=EIGEN)


@pytest.fixture(scope="module")
def full():
    return TransientSolver(GRID, _problem(), KIN, bc="reflective", device="cpu").solve(
        T_END, DT, tol_step=1e-10, steady_kwargs=EIGEN)


def _run(shape_every, method="iqs"):
    return quasistatic_coupled_transient(_context(), t_end=T_END, dt=DT,
                                         shape_dt=shape_every * DT, shape_method=method,
                                         problem_at=_problem())


def _error(result, full):
    return float(np.max(np.abs(result.power / full.power - 1.0)))


def test_neutron_iqs_converges_to_the_full_transient(full):
    assert full.power[-1] > 2.0                               # a real excursion
    exact = _run(1)
    assert _error(exact, full) < 1e-7                         # measured 7.4e-9
    assert np.isnan(exact.peak_temperature).all() and exact.temperature is None
    assert "peak T" not in repr(exact)
    e2, e4, e8 = (_error(_run(m), full) for m in (2, 4, 8))
    assert e4 < 4e-3 and e8 < 1.1e-2                          # about twice measured
    assert e4 / e2 > 3.0                                      # measured 4.07
    assert _error(_run(4, "adiabatic"), full) > 3.0 * e4      # measured 5.4x


def test_broken_corrector_loses_the_rate(full, monkeypatch):
    # Broken on purpose: start-shape kinetics over the whole interval
    # (ratio 4.06 -> 2.44).
    good = _error(_run(4), full) / _error(_run(2), full)
    monkeypatch.setattr(qs, "_interpolated_kinetics", lambda start, delta, weight: start)
    broken = _error(_run(4), full) / _error(_run(2), full)
    assert broken < 3.0 < good


def test_neutron_context_validation():
    ctx = _context()
    with pytest.raises(ValueError, match="dt_thermal"):
        quasistatic_coupled_transient(ctx, t_end=0.001, dt=DT, dt_thermal=DT, shape_dt=DT,
                                      problem_at=_problem())
    ctx.feedback = object()
    with pytest.raises(ValueError, match="thermal_materials"):
        quasistatic_coupled_transient(ctx, t_end=0.001, dt=DT, shape_dt=DT,
                                      problem_at=_problem())


# ------------------------------------------------------------------ models
def _model():
    region = BASE.replace(name="region")
    model = Model.from_grid(GRID, [BASE, region], np.where(np.arange(8)[:, None, None] < 3, 1,
                                                           0) * np.ones(GRID.shape, int),
                            bc="reflective", kinetics=KIN)
    return model


def _insert(t):
    return {"region": INSERTED.replace(name="region")} if t > 0 else {}


def test_model_quasistatic_is_the_driver_and_matches_the_full_model_transient():
    model = _model()
    full = model.transient(T_END, DT, materials_at=_insert, device="cpu", tol_step=1e-10,
                           steady_kwargs=EIGEN)
    exact = model.transient(T_END, DT, materials_at=_insert, device="cpu",
                            time=TimeControl(quasistatic=QuasiStatic(shape_dt=DT)),
                            steady_kwargs=EIGEN)
    assert exact.quasistatic and not full.quasistatic
    assert np.max(np.abs(exact.power / full.power - 1.0)) < 1e-7
    assert exact.k0 == pytest.approx(full.k0, abs=1e-10)
    assert exact.steady.method == "diffusion" and exact.flux.shape == full.flux.shape
    assert "quasi-static iqs" in exact.summary() and "backward-euler" in full.summary()
    coarse = model.transient(T_END, DT, materials_at=_insert, device="cpu",
                             time=TimeControl(quasistatic=QuasiStatic(shape_dt=4 * DT)),
                             steady_kwargs=EIGEN)
    assert np.max(np.abs(coarse.power / full.power - 1.0)) < 4e-3
    # the default shape interval is four fine steps
    default = model.transient(T_END, DT, materials_at=_insert, device="cpu",
                              time=TimeControl(quasistatic=QuasiStatic()),
                              steady_kwargs=EIGEN)
    np.testing.assert_array_equal(default.power, coarse.power)
    assert default.shape_dt == 4 * DT


def test_tri_reactor_quasistatic_matches_its_full_transient():
    fuel = BASE.replace(name="fuel")
    refl = Material(name="refl", diffusion=[1.3, 0.3], sigma_a=[0.001, 0.02],
                    nu_sigma_f=[0.0, 0.0], sigma_s=[[0.0, 0.03], [0.0, 0.0]])
    core = (HexLattice(pitch=10.0, refine=2).set_disk(1, fuel).set_ring(2, refl)
            .set_kinetics(KIN).build())

    def hot(t):
        return {"fuel": fuel.replace(sigma_a=fuel.sigma_a * np.array([1.0, 0.995]))} if t > 0 else {}

    full = core.transient(0.004, DT, materials_at=hot, device="cpu", tol_step=1e-10,
                          steady_kwargs=EIGEN)
    exact = core.transient(0.004, DT, materials_at=hot, device="cpu",
                           time=TimeControl(quasistatic=QuasiStatic(shape_dt=DT)),
                           steady_kwargs=EIGEN)
    assert full.power[-1] > 1.05
    assert np.max(np.abs(exact.power / full.power - 1.0)) < 1e-7


QS = TimeControl(quasistatic=QuasiStatic(shape_dt=DT))


@pytest.mark.parametrize("kw,error,match", [
    (dict(shape_dt=DT), TypeError, "quasi-static marching"),
    (dict(time=QS, event_times=[0.001]), ValueError, "full-transient"),
    (dict(time=QS, dt_thermal=DT), TypeError, "dt_thermal"),
    (dict(quasistatic="yes", shape_dt=DT), TypeError, "True or False"),
    (dict(time=QS, quasistatic=True), TypeError, "both"),
])
def test_quasistatic_requests_that_raise(kw, error, match):
    with pytest.raises(error, match=match):
        _model().transient(0.002, DT, materials_at=_insert, device="cpu", **kw)


def test_quasistatic_option_types_and_where_it_applies():
    """QuasiStatic checks its own fields; entry points that do not march
    quasi-statically refuse it rather than run a full transient."""
    with pytest.raises(ValueError, match="iqs' or 'adiabatic"):
        QuasiStatic(method="explicit")
    with pytest.raises(ValueError, match="shape_dt"):
        QuasiStatic(shape_dt=0.0)
    with pytest.raises(TypeError, match="QuasiStatic"):
        TimeControl(quasistatic={"shape_dt": DT})
    with pytest.raises(NotImplementedError, match="quasi-static marching"):
        _model().stepper(0.002, DT, materials_at=_insert, device="cpu", time=QS)


def test_deprecated_quasistatic_keywords_still_run_the_same_march():
    """quasistatic=True, shape_dt=, shape_method= (deprecated, T7 2026-12-11)
    warn and run the TimeControl(quasistatic=...) march, bit for bit."""
    typed = _model().transient(0.002, DT, materials_at=_insert, device="cpu",
                               time=TimeControl(quasistatic=QuasiStatic(shape_dt=DT,
                                                                        method="adiabatic")),
                               steady_kwargs=EIGEN)
    with pytest.deprecated_call(match="quasistatic=True"):
        loose = _model().transient(0.002, DT, materials_at=_insert, device="cpu",
                                   quasistatic=True, shape_dt=DT, shape_method="adiabatic",
                                   steady_kwargs=EIGEN)
    np.testing.assert_array_equal(typed.power, loose.power)
    assert loose.quasistatic and loose.shape_method == "adiabatic"


def test_bdf2_iqs_sets_the_corrector_and_the_amplitude_march(monkeypatch):
    """TimeControl(scheme="bdf2", quasistatic=QuasiStatic(...)) (plan T5,
    2026-12-09): the IQS corrector march and the amplitude/precursor march
    take BDF2, restarted at each shape interval. Against a fine full
    transient (BDF2, dt/16), shape_dt = 4 dt, 4 corrector substeps: max
    error 2.52e-3 (BE) -> 1.68e-3 (BDF2). The gain is capped by IQS itself
    (each interval re-solves the shape from a non-stationary start; the full
    transient at dt is 2.0e-3 BE, 2.2e-4 BDF2), not by the restarts:
    carrying the amplitude history across shape corrections gives 1.61e-3.
    Broken, the amplitude march left backward Euler: 2.35e-3."""
    fine = TransientSolver(GRID, _problem(), KIN, bc="reflective", device="cpu").solve(
        T_END, DT / 16, tol_step=1e-11, steady_kwargs=EIGEN, time_scheme="bdf2")

    def error(scheme=None):
        core = Model.from_grid(GRID, BASE, bc="reflective", kinetics=KIN)
        time = TimeControl(scheme=scheme, quasistatic=QuasiStatic(shape_dt=4 * DT))
        r = core.transient(T_END, DT, at=_problem(), time=time, device="cpu", iqs_substeps=4,
                           steady_kwargs=EIGEN)
        return float(np.max(np.abs(np.asarray(r.power)
                                   / np.interp(r.times, fine.times, fine.power) - 1.0)))

    euler = error()
    bdf2 = error("bdf2")
    assert bdf2 < 0.75 * euler, (euler, bdf2)
    monkeypatch.setattr(qs._AmplitudeMarch, "advance",
                        lambda self, p, dt, a, c: qs.advance_point_kinetics(p, dt, a, c))
    assert error("bdf2") > 0.9 * euler
