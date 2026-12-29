"""Takeda model 1, case 1 (void channel): triangular 2D/1D with nodal SP3 axial.

Regression records of GARNET's own answer (the benchmark's Monte Carlo
k = 0.97800 is ~1800 pcm away even at n = 10, a mesh effect: see
docs/sn_2d1d_solver.md, "Takeda model 1 at 5 cm planes"). Nothing else
re-checks this case: the V&V report has FD-axial case-1 rows only, and the
void channel is where the automatic axial drift relaxation acts (the lagged
nodal drift alternates and grows in the void columns).

* CPU, every run: n = 3 rows per 5 cm, 5 cm planes, S1x8 SCB, levels engine,
  LU CMFD, tol_k 1e-7 / tol_source 1e-6 (the documented tolerances).
  Recorded 2026-12-27 on the working tree of 3581928 (i5-1145G7, NumPy):
  case 1 k = 0.9458541444081179, 11 outers, one relaxation switch; case 2
  k = 0.9366696287176706, 9 outers, no switch. Repeated runs (same and
  fresh processes) give the case-1 k bit for bit; the LU engine agrees to
  2e-16 (asserted to 1e-12) with the same outer count; at n = 2 the fused
  sweep (NumPy fallback) gives the levels sweep's k bit for bit over the
  whole solve (13 outers, but 104 s, so the test compares the first two
  outers only), and k = 0.935696829035806 matches the abf10d0 smoke record
  to 2e-14.
* GPU only (``GARNET_TEST_DEVICE=gpu``), slow: the documented configuration,
  n = 10, dz = 5, 4x64 SCB, fused sweep, MG CMFD: k = 0.9597669 (-1823.3 pcm),
  12 outers (25 before the automatic drift relaxation). GH200 records
  (results/code-review-2026-12-15/takeda/runs/takeda-ab1, 4 commits x 3
  repeats): k = 0.95976693473389 +/- 2e-14, 12 outers, one switch.

Tolerances. k: 2e-8 on CPU (0.002 pcm; the converged k moves by 2.6e-9
when the relaxation is switched off and the iteration takes another path,
so a tighter pin would test the path, not the answer), 1e-6 on the GPU (the
documented value is given to 0.1 pcm; repeated GH200 runs spread by 3e-14,
other CMFD group solves by 4e-11, a 4x coarse CMFD by 4e-10). Outers: the
record + 1.

Broken on purpose (copies of this module with one change each, run with
pytest; results/code-review-2026-12-15/takeda/case1-test/breaks, 2026-12-27):

* axial_solver="diffusion": case-1 k 0.9372186, 864 pcm off the record
  (tolerance 0.002 pcm), also through the LU engine; case-2 k 507 pcm off.
  Kept below as a negative control;
* automatic drift relaxation off (axial_drift_relaxation=1.0): k within
  2.6e-9, but 18 outers against the bound 12 (record and LU tests fail);
* max_outer=8: not converged (and k 1.6e-7 off);
* case 2 in place of case 1: k 918 pcm off;
* the fused sweep's angular flux scaled by 1 + 1e-6: k history off by
  1.9e-7 against the levels sweep (tolerance 1e-13);
* the GPU test run on CPU at n = 2, S1x8: fails on k (0.9356968 against
  0.9597669); with the n = 2 values substituted it passes, so its code
  path runs. Its failing margins at n = 10 come from documented GH200 runs,
  not from a run here: axial diffusion -2665.7 pcm (842 pcm off), 25 outers
  before the automatic relaxation, 17 with a 4x coarse CMFD.
"""

import os

import pytest

from garnet.benchmarks.takeda import REFERENCE_K, build_takeda1
from garnet.sn_2d1d import TriSN2D1DSolver

DEVICE = os.environ.get("GARNET_TEST_DEVICE", "cpu")
ON_GPU = pytest.mark.skipif(
    DEVICE != "gpu",
    reason="GPU run only (GARNET_TEST_DEVICE=gpu): n=10, 4x64 SCB takes ~40 s on a GH200; "
           "on a CPU, hours and ~7 GB of SCB sweep tables")
TOL = dict(tol_k=1e-7, tol_source=1e-6)

# CPU records (n = 3, S1x8; see the module docstring)
K_CASE1_COARSE, OUTERS_CASE1_COARSE = 0.9458541444081179, 11
K_CASE2_COARSE, OUTERS_CASE2_COARSE = 0.9366696287176706, 9
# documented (docs/sn_2d1d_solver.md, n = 10, dz = 5, SP3 nodal)
K_CASE1_DOC, OUTERS_CASE1_DOC = 0.9597669, 12

_PROBLEMS = {}


def _problem(case, n):
    if (case, n) not in _PROBLEMS:
        _PROBLEMS[case, n] = build_takeda1(case=case, refine=n, dz=5.0)
    return _PROBLEMS[case, n]


def _coarse(case=1, n=3, axial="sp3", max_outer=60, form="cell", **kw):
    p = _problem(case, n)
    # the records are the cell-wise CMFD's
    kw = dict(dict(engine="levels", sweep="levels", cmfd_solver="lu", cmfd_coarsening=1), **kw)
    s = TriSN2D1DSolver(p.grid, p.materials, p.material_map, active=p.active,
                        axial_bc="vacuum", n_polar=1, n_azi=8, scheme="scb", scb_form=form,
                        axial_solver=axial, axial_discretization="nodal", **kw)
    return s, s.solve(max_outer=max_outer, **TOL)


def test_void_channel_nodal_sp3_coarse_record():
    """Case 1, n = 3, S1x8 SCB, nodal SP3: the recorded k and outer count;
    the automatic drift relaxation switches once (without it: 18 outers)."""
    s, r = _coarse()
    assert r.converged
    assert r.k_eff == pytest.approx(K_CASE1_COARSE, abs=2e-8)
    assert r.outer_iterations <= OUTERS_CASE1_COARSE + 1
    assert s.drift_relaxation_switches == 1


def test_void_channel_with_corner_sources():
    """The corner form, the default since 2026-12-29 (the records of this module
    are the cell form's): on this coarse mesh within 13 pcm of the cell form's
    n = 10 value, where the cell form is 1500 pcm off."""
    _, r = _coarse(form="corner")
    assert r.converged and r.outer_iterations <= 17                    # 16
    assert r.k_eff == pytest.approx(0.9596444410, abs=2e-8)
    assert abs(1.0 / r.k_eff - 1.0 / K_CASE1_DOC) < 2e-4 < abs(
        1.0 / K_CASE1_COARSE - 1.0 / K_CASE1_DOC)


def test_void_channel_automatic_blocks_keep_the_record():
    """The default cmfd_coarsening="auto" takes blocks on this mesh: the same
    k (4.7e-10 off) in 17 outers."""
    s, r = _coarse(cmfd_coarsening="auto")
    assert s.cmfd_coarsening > 1 and r.converged
    assert r.k_eff == pytest.approx(K_CASE1_COARSE, abs=2e-8)
    assert r.outer_iterations <= 20


def test_void_channel_coarse_record_is_engine_and_sweep_independent():
    """The LU engine (a different sweep implementation) reaches the same k in
    the same outers; the fused sweep (NumPy fallback) follows the levels
    sweep's k history bit for bit (first two outers, n = 2: the NumPy fused
    sweep takes ~8 s per outer)."""
    _, lu = _coarse(engine="lu")
    assert lu.converged and lu.outer_iterations <= OUTERS_CASE1_COARSE + 1
    # against the levels engine itself (3e-16): the k of both has moved 1e-11 from
    # the record since (7ac37ec, seen 2026-12-29)
    assert lu.k_eff == pytest.approx(_coarse()[1].k_eff, abs=1e-12)
    _, lev = _coarse(n=2, max_outer=2)
    _, fus = _coarse(n=2, max_outer=2, sweep="fused")
    assert len(fus.k_history) == len(lev.k_history) == 2
    assert fus.k_history == pytest.approx(lev.k_history, abs=1e-13)


def test_void_channel_error_exceeds_the_rodded_error():
    """At the same settings the void channel's error against its benchmark k
    is larger than the rodded core's (docs: -1823 / -881 pcm at n = 10; here
    -3215 / -2573 pcm, both mostly the coarse mesh); the rodded core never
    triggers the drift relaxation."""
    s2, r2 = _coarse(case=2)
    assert r2.converged and s2.drift_relaxation_switches == 0
    assert r2.k_eff == pytest.approx(K_CASE2_COARSE, abs=2e-8)
    assert r2.outer_iterations <= OUTERS_CASE2_COARSE + 1
    err1 = abs(K_CASE1_COARSE - REFERENCE_K[1]) * 1e5
    err2 = abs(r2.k_eff - REFERENCE_K[2]) * 1e5
    assert err1 > err2 + 300.0


def test_void_channel_coarse_record_rejects_a_diffusion_axial_closure():
    """Negative control: the axial diffusion closure moves k by ~1000 pcm, so
    the record's tolerance (2e-8) discriminates the closure."""
    _, r = _coarse(axial="diffusion")
    assert r.converged
    assert abs(r.k_eff - K_CASE1_COARSE) > 5e-3


@pytest.mark.slow
@ON_GPU
def test_void_channel_nodal_sp3_documented_value_gpu():
    """Case 1 at the documented configuration (n = 10, dz = 5, 4x64 SCB,
    nodal SP3, fused sweep, MG CMFD): k = 0.9597669 (-1823.3 pcm against
    0.978), at most 13 outers (12 since the automatic drift relaxation, 25
    before), one relaxation switch."""
    p = _problem(1, 10)
    s = TriSN2D1DSolver(p.grid, p.materials, p.material_map, active=p.active,
                        axial_bc="vacuum", n_polar=4, n_azi=64, axial_solver="sp3",
                        axial_discretization="nodal", scheme="scb", scb_form="cell", sweep="fused",
                        engine="levels", cmfd_solver="mg", device=DEVICE,
                        cmfd_coarsening=1)
    r = s.solve(max_outer=60, **TOL)
    assert r.converged
    assert r.k_eff == pytest.approx(K_CASE1_DOC, abs=1e-6)
    assert (r.k_eff - REFERENCE_K[1]) * 1e5 == pytest.approx(-1823.3, abs=0.1)
    assert r.outer_iterations <= OUTERS_CASE1_DOC + 1
    assert s.drift_relaxation_switches == 1
