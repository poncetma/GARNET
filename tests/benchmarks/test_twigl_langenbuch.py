"""TWIGL (2D) and Langenbuch/LMW (3D) kinetics benchmarks.

Reference eigenvalues and power histories live with the problem definitions
in garnet.benchmarks.twigl / .langenbuch; these tests march the transients on
coarse meshes and check against them.
"""

import numpy as np
import pytest

from garnet import Model, TimeControl
from garnet.benchmarks import build_langenbuch, build_twigl
from garnet.benchmarks.langenbuch import PEAK_REFERENCE
from garnet.benchmarks.twigl import K_REFERENCE, P_REFERENCE


def test_twigl_step_and_ramp():
    results = {}
    for pert in ("step", "ramp"):
        prob = build_twigl(perturbation=pert, refine=1)
        materials, mmap = prob.problem_at(0.0)
        core = Model.from_grid(prob.grid, materials, mmap, bc=prob.bc, kinetics=prob.kinetics)
        res = core.transient(t_end=0.5, dt=2e-3, at=prob.problem_at, device="cpu")
        results[pert] = res
        assert abs(res.k0 - K_REFERENCE) < 5e-3, res.k0
        assert res.power[-1] == pytest.approx(res.power[-2], rel=0.05)  # settled

    # This coarse 10x10 mesh lands ~1% high of the converged values (the
    # refined cells_per_8cm=4 solve reproduces them to <1e-3, see the README).
    # Measured P - P_ref: step +0.0206 (0.1 s), +0.0225 (0.5 s); ramp +0.0015,
    # +0.0206. abs=0.05 is ~2.2x the largest, so it is kept.
    step, ramp = results["step"], results["ramp"]
    i100 = np.searchsorted(step.times, 0.1)
    assert step.power[i100] == pytest.approx(P_REFERENCE["step"][0.1], abs=0.05)
    assert ramp.power[i100] == pytest.approx(P_REFERENCE["ramp"][0.1], abs=0.05)
    assert step.power[-1] == pytest.approx(P_REFERENCE["step"][0.5], abs=0.05)
    assert ramp.power[-1] == pytest.approx(P_REFERENCE["ramp"][0.5], abs=0.05)
    assert step.power[i100] > 1.5 * ramp.power[i100]  # step leads early on
    assert np.all(np.diff(ramp.power) > -1e-9)        # ramp power monotone


def test_langenbuch_rod_maps():
    prob = build_langenbuch()
    mats, mmap = prob.problem_at(0.0)
    # bank 1 half inserted: 4 rods x 4 fully-rodded cells (z = 100..180)
    assert int(np.sum(mmap == 3)) == 16
    assert int(np.sum(mmap == 4)) == 9  # rod guides in the top reflector
    mats2, mmap2 = prob.problem_at(5.0)  # tip at 115 cm: partial cell appears
    assert len(mats2) == 6
    assert int(np.sum(mmap2 == 5)) == 4
    mats3, mmap3 = prob.problem_at(1000.0)  # bank 1 out, bank 2 at 60 cm
    assert int(np.sum(mmap3 == 3)) == 5 * 6  # 5 rods cover z = 60..180
    assert prob.problem_at(1000.0) is prob.problem_at(1000.0)  # cached


# GARNET's own LMW trace on the 20 cm test mesh (BDF2, dt = 0.25 s, CPU):
# vv/verification/code-to-code/twigl-langenbuch/data/langenbuch.json, refine 1.
LMW_20CM_K0 = 1.0053482
LMW_20CM_PEAK = (20.75, 1.604708)   # (t, P/P0) at the maximum
LMW_20CM_POWER = {10.0: 1.282067, 20.0: 1.596192, 30.0: 1.337294, 60.0: 0.4407122}


def test_langenbuch_transient_shape():
    """LMW rod-bank transient on 20 cm nodes, pinned to GARNET's own trace.

    A regression pin, not an accuracy check: on this mesh the solution is far
    from mesh-converged. Mesh ladder (BDF2, dt = 0.1 s; GH200 2026-12-04 for
    10/5/2.5 cm, vv/verification/code-to-code/twigl-langenbuch/data/fine-mesh-20261204,
    Richardson limit and uncertainty in richardson.json there):

        h (cm)        20      10      5       2.5     mesh limit   Smith ref.
        P_max         1.6052  1.6922  1.7161  1.7230  1.7257(69)   --
        P(20 s)       1.5962  1.6871  1.7129  1.7204  1.7235(75)   1.7367
        P(30 s)       1.3373  1.3668  1.3758  1.3809  1.3809(52)   1.3993
        P(60 s)       0.4407  0.3957  0.3865  0.3862  0.3862(23)   0.3907

    (observed order 1.8 for the peak; t_max = 20.75-20.8 s on every mesh;
    dt = 0.25 vs 0.1 s changes P by <= 1e-4). The 20 cm peak is 7 % below
    the mesh limit. "Smith ref." is POWER_REFERENCE_SMITH, the Richardson-
    extrapolated CUBBOX trace of Smith (1979) Table 6-13, accurate to about
    1 % by Smith's own estimate: the converged trace is within -0.2 to
    -1.6 % of it at 5-60 s. The earlier "~3 % unexplained gap" was against
    POWER_REFERENCE_QUANDRY, Smith's Table 6-10 QUANDRY run without the
    rod-cusping adjustment (20 cm axial nodes), which Smith says is off by
    more than 5 %. Neither is a test target: this mesh is far from converged.
    Until 2026-12-04 the test ran backward Euler and checked P_max = 1.6 +- 0.15.

    Tolerances: rel 1e-5 on P. The same case reproduces to 2.3e-7 (this Model
    path vs the stored TransientSolver record from an older commit) and to
    3e-8 between CPU and GH200 (10 cm record); the step tolerance is 1e-6.
    Deliberate breaks (2026-12-04), largest P deviation in units of the
    tolerance: beta x 1.02 -> 1065x (peak 1.5876); both rod speeds x 1.05 ->
    4300x (P(30) 1.2798, t_max 20.25 s); dt = 0.5 s -> 42x (peak 1.6040,
    t_max 21.0 s); backward Euler instead of BDF2 -> 206x (P(10) 1.2847).
    Each one fails the test (report, section "Test pin").
    """
    prob = build_langenbuch()
    materials, mmap = prob.problem_at(0.0)
    core = Model.from_grid(prob.grid, materials, mmap, bc=prob.bc, kinetics=prob.kinetics)
    res = core.transient(t_end=60.0, dt=0.25, at=prob.problem_at, device="cpu",
                         time=TimeControl(scheme="bdf2"))
    t, p = np.asarray(res.times), np.asarray(res.power)
    i = int(np.argmax(p))
    got = {"k0": res.k0, "t_peak": t[i], "p_peak": p[i]}
    got.update({f"P({tq:g})": p[np.argmin(np.abs(t - tq))] for tq in LMW_20CM_POWER})
    msg = ", ".join(f"{k}={v:.7g}" for k, v in got.items())

    assert res.k0 == pytest.approx(LMW_20CM_K0, abs=1e-7), msg
    assert t[i] == pytest.approx(LMW_20CM_PEAK[0], abs=1e-6), msg  # bank-1 withdrawal
    assert p[i] == pytest.approx(LMW_20CM_PEAK[1], rel=1e-5), msg
    for tq, pq in LMW_20CM_POWER.items():
        assert got[f"P({tq:g})"] == pytest.approx(pq, rel=1e-5), msg
    # Physical shape: rise while bank 1 withdraws, driven down by bank 2.
    t_ref, _ = PEAK_REFERENCE
    assert t_ref - 3.0 < t[i] < t_ref + 3.0, msg
    assert p[-1] < 0.5 * p[i], msg


def test_langenbuch_top_reflector_rod_composition():
    """The rod positions in the top reflector: "reflector" (default, non-
    fissile, as in FEMFFUSION's input) vs "fuel" (fuel 1 rodded, Smith 1979
    Fig. A4-13). On 20 cm cells the fissile choice raises k0 by 9.3 pcm
    (+15 pcm at 2.5 cm cells; module docstring). Broken on purpose
    (2026-12-07): with the option ignored the difference is 0 and the check
    fails."""
    from garnet import DiffusionEigenSolver
    from garnet.benchmarks.langenbuch import FUEL1_ROD, REFLECTOR_ROD

    k = {}
    for comp in ("reflector", "fuel"):
        p = build_langenbuch(1, top_reflector_rods=comp)
        mats, mmap = p.problem_at(0.0)
        assert (mmap[:, :, -1] == (REFLECTOR_ROD if comp == "reflector" else FUEL1_ROD)).sum() == 9
        res = DiffusionEigenSolver(p.grid, mats, mmap, bc=p.bc, device="cpu").solve(
            tol_k=1e-10, tol_source=1e-9)
        k[comp] = res.k_eff
    assert (k["fuel"] - k["reflector"]) * 1e5 == pytest.approx(9.3, abs=0.5), k
    with pytest.raises(ValueError):
        build_langenbuch(1, top_reflector_rods="absorber")
