"""``transient(time=TimeControl(...))``: one typed argument for time integration.

The TimeControl path hands the diffusion solver exactly the keywords the
former loose spelling passed (recorded at TransientSolver.solve), so the
results are those of the former spelling. The loose keywords were deprecated
on 2026-12-08 and removed the same week: they raise, naming ``time=``.
Methods whose solver lacks a setting refuse it. Broken on purpose: a
TimeControl whose adaptive controller is dropped on the way to the solver
runs fixed steps and must not match.
"""

import functools

import numpy as np
import pytest

import garnet.options as options
from garnet.transient import TransientSolver
from garnet import (FTM, SN, AdaptiveBDF, AdaptiveFTM, Kinetics, Material, Model, QuasiStatic,
                    TimeControl)

FUEL = Material(name="fuel", diffusion=[1.3, 0.4], sigma_a=[0.01, 0.08],
                nu_sigma_f=[0.007, 0.135], sigma_s=[[0.0, 0.02], [0.0, 0.0]])
HOT = FUEL.replace(sigma_a=[0.01, 0.0795])
KIN = Kinetics(velocities=[1.0e7, 3.0e5], beta=[0.0065], decay=[0.08])


def _model():
    return (Model(size=(40.0, 40.0), cells=(4, 4)).fill(FUEL).set_boundary("vacuum")
            .set_kinetics(KIN))


def _hot(t):
    return {"fuel": HOT} if t > 0 else {}


CASES = [
    (TimeControl(scheme="bdf3"), dict(time_scheme="bdf3")),
    (TimeControl(scheme="theta", weight=0.6), dict(time_scheme="theta", time_weight=0.6)),
    (TimeControl(scheme="bdf3", startup="graded"), dict(time_scheme="bdf3", bdf_startup="graded")),
    (TimeControl(adaptive=AdaptiveBDF(rtol=1e-4, max_dt=0.01)),
     dict(adaptive_bdf={"rtol": 1e-4, "max_dt": 0.01})),
    (TimeControl(scheme="ftm2", ftm=FTM(frequency=0.0)),
     dict(time_scheme="ftm2", ftm_kwargs={"frequency": 0.0}, step_solver="monolithic")),
    (TimeControl(adaptive=AdaptiveFTM(rtol=1e-4, min_dt=1e-8, max_dt=0.01)),
     dict(adaptive_ftm={"rtol": 1e-4, "min_dt": 1e-8, "max_dt": 0.01})),
]


@pytest.mark.parametrize("time,loose", CASES,
                         ids=["bdf3", "theta", "graded", "adaptive-bdf", "ftm2", "adaptive-ftm"])
def test_time_control_is_the_former_keywords(time, loose, monkeypatch):
    extra = {k: v for k, v in loose.items() if k == "step_solver"}
    seen = []
    real = TransientSolver.solve

    @functools.wraps(real)                 # keeps the signature the keyword check reads
    def recording(solver, *args, **kwargs):
        seen.append({k: kwargs[k] for k in loose if k in kwargs})
        return real(solver, *args, **kwargs)
    monkeypatch.setattr(TransientSolver, "solve", recording)
    result = _model().transient(0.04, 0.005, materials_at=_hot, device="cpu", time=time, **extra)
    assert seen == [loose]
    assert np.all(np.isfinite(result.power)) and result.times[-1] == pytest.approx(0.04)
    # the removed spelling raises and names the replacement
    with pytest.raises(TypeError, match=r"time=TimeControl\(\.\.\.\) only"):
        _model().transient(0.04, 0.005, materials_at=_hot, device="cpu", **loose)


def test_a_dropped_adaptive_controller_is_caught(monkeypatch):
    time = TimeControl(adaptive=AdaptiveBDF(rtol=1e-4, max_dt=0.01))
    adaptive = _model().transient(0.04, 0.005, materials_at=_hot, device="cpu", time=time)
    real = TimeControl.solve_options
    monkeypatch.setattr(TimeControl, "solve_options",
                        lambda self: {k: v for k, v in real(self).items() if k != "adaptive_bdf"})
    fixed = _model().transient(0.04, 0.005, materials_at=_hot, device="cpu", time=time)
    assert len(fixed.times) != len(adaptive.times)


def test_only_set_fields_reach_the_solver():
    assert TimeControl().solve_options() == {}
    assert TimeControl(adaptive=AdaptiveFTM(estimator="history")).solve_options() == {
        "adaptive_ftm": {"estimator": "history"}}
    assert options.LOOSE_TIME_KEYWORDS == ("time_scheme", "time_weight", "bdf_startup",
                                           "adaptive_bdf", "adaptive_ftm", "ftm_kwargs")


@pytest.mark.parametrize("kw,error,match", [
    (dict(time=TimeControl(scheme="bdf2"), time_scheme="bdf2"), TypeError, "only"),
    (dict(time={"scheme": "bdf2"}), TypeError, "TimeControl"),
    (dict(time=TimeControl(scheme="ftm2", adaptive=AdaptiveFTM()), method="sn",
          transport=SN(n_polar=1, n_azi=1)), NotImplementedError, "adaptive FTM"),
    (dict(time=TimeControl(scheme="crank-nicolson", quasistatic=QuasiStatic())), ValueError,
     "non-stationary"),
    (dict(time=TimeControl(adaptive=AdaptiveBDF(), quasistatic=QuasiStatic())), ValueError,
     "quasi-static marching"),
    (dict(time=TimeControl(scheme="bdf2", quasistatic=QuasiStatic(method="adiabatic"))),
     ValueError, "adiabatic"),
])
def test_time_control_refusals(kw, error, match):
    with pytest.raises(error, match=match):
        _model().transient(0.01, 0.005, materials_at=_hot, device="cpu", **kw)


def test_time_control_types():
    with pytest.raises(TypeError, match="AdaptiveBDF or AdaptiveFTM"):
        TimeControl(adaptive={"rtol": 1e-3})
    with pytest.raises(TypeError, match="FTM"):
        TimeControl(ftm={"frequency": 0.0})
