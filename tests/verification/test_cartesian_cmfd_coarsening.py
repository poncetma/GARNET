"""The Cartesian S_N CMFD on a 7-group core with upscatter: the transient step
CMFD's coupled coarse solve, and ``cmfd_coarsening`` (steady and transient).

The core: C5G7 UO2 (6 x 6 cells of 1.26 cm) in a ring of water, vacuum, S4
(n_polar 2, n_azi 4); kinetics: the C5G7-TD UO2 row; a nu Sigma_f x 1.002
step at t = 0+. Every transient here solves its steady state to tol_k 1e-12:
at the default steady tolerances the steady flux alone moved the power after
one 50 ms step by 1.6e-7 (b = 1 against b = 2, 2026-12-27).

The references are the plain iteration (``step_acceleration="none"``) and
b = 1: CMFD, coarse or not, changes the convergence rate only, never the
converged answer.
"""

import numpy as np
import pytest

from garnet import Grid, Kinetics, TransientSNSolver
from garnet.benchmarks.c5g7 import c5g7_materials
from garnet.sn import SNTransportSolver

_M = c5g7_materials()
FUEL, WATER = _M["UO2"], _M["Water"]
HOT = FUEL.replace(nu_sigma_f=np.asarray(FUEL.nu_sigma_f) * 1.002)
N, H = 8, 1.26
GRID = Grid(shape=(N, N, 1), size=(N * H, N * H, 1.0))
MMAP = np.ones((N, N), int)
MMAP[1:-1, 1:-1] = 0
QUAD = dict(n_polar=2, n_azi=4)
KIN = Kinetics(velocities=[2.23466e+09, 5.07347e+08, 3.86595e+07, 5.13931e+06, 1.67734e+06,
                           7.28603e+05, 2.92902e+05],
               beta=[2.13333e-04, 1.04514e-03, 6.03969e-04, 1.33963e-03, 2.29386e-03,
                     7.05174e-04, 6.00381e-04, 2.07736e-04],
               decay=[1.247e-02, 2.829e-02, 4.252e-02, 1.330e-01, 2.925e-01, 6.665e-01,
                      1.635, 3.555])
TIGHT_STEADY = dict(tol_k=1e-12, tol_source=1e-11)


def _step(t):
    return ([HOT if t > 0 else FUEL, WATER], MMAP)


def _transient(dt, steps, accel="cmfd", tol_step=1e-9, max_sweeps=400, **engine):
    solver = TransientSNSolver(GRID, _step, KIN, bc="vacuum", step_acceleration=accel,
                               **QUAD, **engine)
    events = []
    original = solver._cmfd_step

    def logged(eng, S, phi, ctx):
        out = original(eng, S, phi, ctx)
        events.append(solver._cmfd_events[-1][0])
        return out
    solver._cmfd_step = logged
    res = solver.solve(steps * dt, dt, tol_step=tol_step, max_sweeps=max_sweeps,
                       steady_kwargs=TIGHT_STEADY)
    return res, events


# ---- cc-1: the step CMFD's coupled multigroup coarse solve ------------------------
def test_step_cmfd_with_upscatter_takes_the_coupled_coarse_solve():
    """The Cartesian t_cmfd_factor returns a CoarseGroupFactor (back-solve and
    matrix), so the step CMFD solves the coupled multigroup coarse step by
    GMRES (fission and upscatter inside the Krylov solve) and hands back the
    coarse flux: every coarse step accepted, 6 sweeps for the 2 ms step,
    against 352 for the plain iteration, and the same power (4e-10 apart).
    Broken (t_cmfd_factor returning the bare back-solve, as until
    2026-12-27): the step takes the fixed point on the fission source, which
    stalls near criticality ("stalled" events; 103 sweeps)."""
    acc, events = _transient(2e-3, 1)
    ref, _ = _transient(2e-3, 1, accel="none")
    assert events and set(events) == {"ok"}, events
    assert acc.step_iterations[0] <= 15 and ref.step_iterations[0] >= 100, \
        (acc.step_iterations, ref.step_iterations)
    np.testing.assert_allclose(acc.power, ref.power, rtol=0, atol=5e-9)


# ---- cc-3: steady coarsening --------------------------------------------------------
@pytest.mark.parametrize("b", [2, 3])
def test_steady_coarse_cmfd_keeps_the_eigenpair(b):
    """cmfd_coarsening = b (b x b cell blocks; b = 3 leaves partial blocks on
    the 8 x 8 lattice) solves the same eigenproblem as the per-cell CMFD:
    the same k and flux, in as many outers (12 each, b = 1 and 2). Broken
    (the coarse boundary currents zeroed in the restriction, as the
    negative controls of test_coarse_cmfd.py): the CMFD stalls and is
    switched off (the outers then still reach the same k with Anderson)."""
    ref = SNTransportSolver(GRID, [FUEL, WATER], MMAP, bc="vacuum", **QUAD)
    r1 = ref.solve(tol_k=1e-11, tol_source=1e-10)
    s = SNTransportSolver(GRID, [FUEL, WATER], MMAP, bc="vacuum", cmfd_coarsening=b, **QUAD)
    rb = s.solve(tol_k=1e-11, tol_source=1e-10)
    assert r1.converged and rb.converged
    # the coarse CMFD stayed on (a stalled one is switched off, and the
    # outers then converge without it to the same k)
    assert s.cmfd_switched_off is None and s.cmfd_undefined_drift == 0
    assert s._ccmfd is not None and s._ccmfd.Nc == (-(-N // b)) ** 2
    assert rb.k_eff == pytest.approx(r1.k_eff, abs=1e-9)
    shape_b, shape_1 = rb.flux / rb.flux.sum(), r1.flux / r1.flux.sum()   # any scale
    np.testing.assert_allclose(shape_b, shape_1, rtol=1e-7, atol=1e-9 * shape_1.max())
    assert rb.outer_iterations <= r1.outer_iterations + 10


def test_steady_coarse_cmfd_options_are_checked():
    with pytest.raises(ValueError, match="cmfd_coarsening"):
        SNTransportSolver(GRID, [FUEL, WATER], MMAP, cmfd_coarsening=0, **QUAD)
    with pytest.raises(ValueError, match="outer_acceleration"):
        SNTransportSolver(GRID, [FUEL, WATER], MMAP, cmfd_coarsening=2,
                          outer_acceleration="power", **QUAD)
    with pytest.raises(ValueError, match="backend"):
        SNTransportSolver(GRID, [FUEL, WATER], MMAP, cmfd_coarsening=2,
                          cmfd_coarse_backend="gpu", **QUAD)


# ---- cc-4: transient coarsening -------------------------------------------------------
@pytest.mark.parametrize("b", [2, 3])
def test_transient_coarse_step_cmfd_keeps_the_power_trace(b):
    """The step CMFD on b x b blocks (t_cmfd_coarse: the shared
    CoarseMeshCMFD.transient_step) converges to the per-cell step's power
    trace (two 50 ms steps, tol_step 1e-11: 3e-10 apart at b = 2), every
    coarse step accepted, in a handful of sweeps (b = 1: 8 + 5, b = 2: 8 + 7).
    Broken (the time source theta phi_old left out of the coarse right-hand
    side): the coarse step pulls the iterate off and the step does not
    converge in 60 sweeps."""
    ref, _ = _transient(0.05, 2, tol_step=1e-11)
    res, events = _transient(0.05, 2, tol_step=1e-11, max_sweeps=60, cmfd_coarsening=b)
    assert events and set(events) == {"ok"}, events
    assert max(res.step_iterations) <= 20, res.step_iterations
    np.testing.assert_allclose(res.power, ref.power, rtol=2e-9, atol=0)


# ---- the triangular engine: one option name, Wielandt when coarsened -------------------
def _tri(**kw):
    from garnet import Material, TriGrid
    from garnet.tri_sn import TriSNTransportSolver
    mat = Material(name="1g", diffusion=[1.3], sigma_a=[0.03], nu_sigma_f=[0.035],
                   sigma_s=[[0.0]])
    return TriSNTransportSolver(TriGrid(shape=(4, 4, 2), side=3.0), mat,
                                n_polar=2, n_azi=8, **kw)


def test_tri_cmfd_aggregate_is_a_deprecated_alias_of_cmfd_coarsening():
    """cmfd_aggregate warns and sets the transient step's blocks
    (cmfd_coarsening), keeping its old meaning: the steady CMFD stays per
    triangle (maintainer, 2026-12-27) -- no coarse steady object is built and
    the steady solve is the per-triangle one, outer for outer. cmfd_coarsening
    given too (equal) coarsens the steady CMFD as well; a conflicting pair is
    refused. Broken (the alias also coarsening the steady CMFD, the cc-1
    state): cmfd_steady_coarse is True and the coarse steady object is built."""
    ref_s = _tri(outer_acceleration="cmfd")
    ref = ref_s.solve(tol_k=1e-11, tol_source=1e-10)
    with pytest.warns(DeprecationWarning, match="cmfd_coarsening"):
        s = _tri(cmfd_aggregate=2, outer_acceleration="cmfd")
    assert s.cmfd_coarsening == 2 and s.cmfd_aggregate == 2
    assert s.cmfd_steady_coarse is False
    r = s.solve(tol_k=1e-11, tol_source=1e-10)
    assert s._ccmfd is None
    assert r.k_eff == ref.k_eff and r.outer_iterations == ref.outer_iterations
    with pytest.warns(DeprecationWarning):
        both = _tri(cmfd_aggregate=2, cmfd_coarsening=2, outer_acceleration="cmfd")
    assert both.cmfd_steady_coarse is True
    assert _tri(cmfd_coarsening=2, outer_acceleration="cmfd").cmfd_steady_coarse is True
    with pytest.warns(DeprecationWarning), pytest.raises(ValueError, match="disagree"):
        _tri(cmfd_aggregate=2, cmfd_coarsening=3)


def test_tri_coarse_cmfd_takes_its_wielandt_solve_whatever_cmfd_eigen_says():
    """cmfd_coarsening > 1 with the default cmfd_eigen="power" (a ValueError
    until 2026-12-27) runs the coarse class's Wielandt solve: same k."""
    ref = _tri().solve(tol_k=1e-11, tol_source=1e-10)
    s = _tri(cmfd_coarsening=2)
    r = s.solve(tol_k=1e-11, tol_source=1e-10)
    assert s.cmfd_eigen == "power" and s._ccmfd is not None
    assert r.converged and r.k_eff == pytest.approx(ref.k_eff, abs=1e-9)


def test_tri_prism_coarse_step_cmfd_keeps_the_power_trace():
    """The coarse step CMFD on prisms (b x b rhombi x cmfd_coarsening_z
    layers, refused until 2026-12-27): the per-cell step's power trace."""
    from garnet import Material, TriGrid
    from garnet.tri_sn import TriSNTransportSolver
    mat = Material(name="1g", diffusion=[1.3], sigma_a=[0.03], nu_sigma_f=[0.035],
                   sigma_s=[[0.0]])
    hot = mat.replace(nu_sigma_f=[0.0352])
    kin = Kinetics(velocities=[2.2e5], beta=[0.0065], decay=[0.08])
    grid = TriGrid(shape=(4, 4, 2, 4), side=4.0, height=16.0)

    def run(**kw):
        solver = TransientSNSolver(grid, lambda t: ([hot if t > 0 else mat], None), kin,
                                   bc="vacuum", engine_cls=TriSNTransportSolver,
                                   engine="levels", n_polar=1, n_azi=8,
                                   step_acceleration="cmfd", **kw)
        # 5e-10: with corner sources the amplitude error levels off at 1e-10 to
        # 2e-10 (W / Fx = 116; the driver's noise estimate is 1.2e-9)
        return solver.solve(0.04, 0.02, tol_step=5e-10, steady_kwargs=TIGHT_STEADY)
    ref = run()
    res = run(cmfd_coarsening=2, cmfd_coarsening_z=2)
    assert res.power[-1] > 1.01
    np.testing.assert_allclose(res.power, ref.power, rtol=5e-9, atol=0)


def test_coarse_blocks_average_out_the_negative_diamond_difference_fluxes():
    """C5G7 2-D at one cell per pin, S2x4: diamond differencing leaves
    negative fast-group fluxes in the reflector, so the per-cell drift is
    undefined and every per-cell CMFD step is rejected (76 outers, all
    rejected, Anderson alone). 4 x 4 blocks average them out: every coarse
    step accepted, 21 outers, the same k. (2 x 2 blocks are not enough here:
    some are negative on average.) Broken (the coarse drift check rejecting
    every step): 76 outers, as b = 1."""
    from garnet.benchmarks.c5g7 import build_c5g7_2d
    p = build_c5g7_2d(refine=1)
    mm = np.asarray(p.material_map).reshape(p.grid.shape[:2])
    bc = (("reflective", "vacuum"), ("reflective", "vacuum"))
    runs = {}
    for b in (1, 4, "fallback"):
        s = SNTransportSolver(p.grid, p.materials, mm, bc=bc, n_polar=1, n_azi=4,
                              cmfd_coarsening=1 if b == "fallback" else b)
        if b == 1:
            s.CMFD_FALLBACK = None
        runs[b] = (s, s.solve(tol_k=1e-9, tol_source=1e-8, max_outer=300))
    (s1, r1), (s4, r4) = runs[1], runs[4]
    assert r1.converged and r4.converged
    assert np.any(r1.flux < 0.0) and s1.cmfd_undefined_drift == r1.outer_iterations
    assert s4.cmfd_undefined_drift == 0
    assert r4.outer_iterations <= r1.outer_iterations // 2, (r4.outer_iterations,
                                                              r1.outer_iterations)
    assert r4.k_eff == pytest.approx(r1.k_eff, abs=1e-8)
    # b = 1 finds the blocks by itself: 3 x 3 cells from the first undefined drift
    # on, 15 outers. Broken: runs[1], the fallback off, 76.
    s, r = runs["fallback"]
    assert s.cmfd_undefined_drift == 1 and s.cmfd_blocks == 3 and r.converged
    assert r.outer_iterations <= r1.outer_iterations // 2, r.outer_iterations
    assert r.k_eff == pytest.approx(r1.k_eff, abs=1e-8)
    again = s.solve(tol_k=1e-9, tol_source=1e-8, max_outer=300)      # starts from b = 1 again
    assert again.outer_iterations == r.outer_iterations and again.k_eff == r.k_eff


@pytest.mark.parametrize("whole", [True, False])
def test_the_fallback_leaves_no_narrow_blocks_at_the_edge(monkeypatch, whole):
    """The same core cut to 49 x 49 pins: 3 does not divide 49, and a strip of
    one cell along the vacuum side holds negative fluxes only. The fallback adds
    it to the blocks beside it: 14 outers. Broken (the strip left as blocks of
    its own, as until 2026-12-29): 72 outers, every coarse step rejected."""
    from garnet import Grid, sn
    from garnet.benchmarks.c5g7 import build_c5g7_2d
    p = build_c5g7_2d(refine=1)
    mm = np.asarray(p.material_map).reshape(p.grid.shape[:2])[:49, :49]
    if not whole:
        blocks = sn._lattice_blocks
        monkeypatch.setattr(sn, "_lattice_blocks",
                            lambda i, j, shape, b, whole=False: blocks(i, j, shape, b))
    s = SNTransportSolver(Grid(shape=(49, 49, 1), size=(49 * 1.26, 49 * 1.26, p.grid.size[2])),
                          p.materials, mm, n_polar=1, n_azi=4,
                          bc=(("reflective", "vacuum"), ("reflective", "vacuum")))
    r = s.solve(tol_k=1e-9, tol_source=1e-8, max_outer=30)
    assert r.converged == whole
    assert (s.cmfd_undefined_drift == 1 and s.cmfd_blocks == 3) == whole
    if whole:
        assert r.outer_iterations <= 20


@pytest.mark.parametrize("fallback", [3, None])
def test_a_time_step_with_an_undefined_drift_goes_on_with_blocks(fallback):
    """The same core at 50 ms (C5G7-TD kinetics, nu Sigma_f x 1.0005 in the UO2):
    one undefined per-cell drift, then 3 x 3 blocks, every coarse step
    accepted. Broken (CMFD_FALLBACK None): every step CMFD rejected and no
    convergence in 40 sweeps."""
    from garnet.benchmarks.c5g7 import build_c5g7_2d
    from garnet.transient import StepNotConverged
    p = build_c5g7_2d(refine=1)
    mm = np.asarray(p.material_map).reshape(p.grid.shape[:2])
    uo2 = next(i for i, m in enumerate(p.materials) if m.name.startswith("UO2"))
    hot = list(p.materials)
    hot[uo2] = hot[uo2].replace(nu_sigma_f=np.asarray(hot[uo2].nu_sigma_f) * 1.0005)
    solver = TransientSNSolver(p.grid, lambda t: (hot if t > 0 else p.materials, mm), KIN,
                               bc=(("reflective", "vacuum"), ("reflective", "vacuum")),
                               n_polar=1, n_azi=4, step_acceleration="cmfd")

    def solve():
        return solver.solve(0.1, 0.05, tol_step=1e-7, max_sweeps=40,
                            steady_kwargs=dict(tol_k=1e-9, tol_source=1e-8))
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(SNTransportSolver, "CMFD_FALLBACK", fallback)
        if fallback is None:
            with pytest.raises(StepNotConverged):
                solve()
            assert {e[0] for e in solver._cmfd_events} == {"undefined"}
            return
        res = solve()
    tags = [e[0] for e in solver._cmfd_events]
    assert tags.count("undefined") <= 1 and "ok" in tags and "negative" not in tags, tags
    assert max(res.step_iterations) <= 15, res.step_iterations
    assert res.power[-1] > 1.0
