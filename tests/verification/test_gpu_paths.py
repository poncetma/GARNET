"""GPU-only code paths, checked against their CPU or uncaptured counterparts.

Audit item O4: these paths run only under CuPy, so the CPU suite never
executes them. Each test compares the GPU result with an independent path:

* the fused SDPN block stack, forward and transposed, against the unfused
  per-pair reaction and the CPU operator, and through forward and adjoint
  SDP3 eigen-solves against the CPU solves;
* the per-material beta precursor start (a mapped device field) through a
  short transient against the CPU transient;
* PCG with CUDA-graph capture against the same solve without capture: same
  iterate, same iteration count, one capture reused by a second solve;
* GMRES with two-pass classical Gram-Schmidt (CGS2) on the device against
  modified Gram-Schmidt on the host, across restarts;
* the transient triangular S_N on the level-scheduled sweep with CUDA graphs
  (tests/verification/test_transient_tri_sn_levels.py) against the CPU LU
  engine (5 steps of a nu*Sigma_f step, 2.8e-13), and its P2 steady state
  held (2.6e-12). Broken on purpose (no synchronization before a new graph's
  warm-up on its non-blocking stream) the seeded angular flux is overwritten
  by the warm-up and P(t) misses by 3e-3 -- a race, seen in every run.

The module skips without CuPy or a CUDA device.
"""

import numpy as np
import pytest

from garnet import Grid, Kinetics, kernels
from garnet.linalg import PCGWorkspace, gmres, pcg
from garnet.operator import GroupOperator, SDPNGroupOperator
from tests.verification.test_sdpn_symmetric import _bl_problem
from tests.verification.test_transient_per_material import _model, _two_region

TIGHT = dict(tol_k=1e-10, tol_source=1e-9)


@pytest.fixture
def cuda():
    try:
        import cupy as cp
    except ImportError:
        pytest.skip("CuPy or its GPU runtime is unavailable")
    try:
        if cp.cuda.runtime.getDeviceCount() < 1:
            pytest.skip("no CUDA device")
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip("no CUDA runtime")
    return cp


def _sdp3_vacuum_operator(xp, seed=11):
    grid = Grid(shape=(9, 7, 5), size=(9.0, 7.0, 5.0))
    rng = np.random.default_rng(seed)
    D1, st, rem = (0.5 + rng.random(grid.shape), 1.0 + rng.random(grid.shape),
                   0.1 + 0.3 * rng.random(grid.shape))
    bc = (("reflective", "vacuum"), ("vacuum", "reflective"), "reflective")
    op = SDPNGroupOperator(xp, grid, xp.asarray(D1), xp.asarray(st), xp.asarray(rem),
                           order=3, bc=bc)
    return grid, op, rng


def test_gpu_fused_sdpn_block_matches_unfused_and_cpu(cuda):
    cp = cuda
    grid, op, rng = _sdp3_vacuum_operator(cp)
    _, cpu_op, _ = _sdp3_vacuum_operator(np)
    assert not op.symmetric                      # a real transpose
    u = rng.random((op.M,) + grid.shape)
    assert kernels.use_fused(cp, "block")
    for name in ("apply", "apply_transpose"):
        fused = cp.asnumpy(getattr(op, name)(cp.asarray(u)))
        previous = kernels.set_fused(False)
        try:
            unfused = cp.asnumpy(getattr(op, name)(cp.asarray(u)))
        finally:
            kernels.set_fused(previous)
        reference = getattr(cpu_op, name)(u)
        scale = np.abs(reference).max()
        np.testing.assert_allclose(fused, unfused, rtol=0, atol=1e-13 * scale)
        np.testing.assert_allclose(fused, reference, rtol=0, atol=1e-13 * scale)
    assert op._stacked_coupling is not None and op._stacked_coupling_t is not None


def _marshak_operator(xp, lattice, seed=13):
    """An SDP3 block with the coupled Marshak vacuum (non-symmetric K), on a
    Cartesian grid with a vacuum mask or on a triangular lattice of prisms."""
    from garnet.spn import _SDPN_G
    from garnet.tri import TriGrid, TriGroupOperator
    rng = np.random.default_rng(seed)
    if lattice == "cartesian":
        grid, op_cls = Grid(shape=(9, 7, 5), size=(9.0, 7.0, 5.0)), None
        bc = (("reflective", "vacuum"), ("vacuum", "reflective"), "reflective")
    else:
        grid, op_cls = TriGrid((5, 6, 2, 4), 2.0, 8.0), TriGroupOperator
        bc = "vacuum"
    act = np.ones(grid.shape, bool)
    act.flat[rng.choice(act.size, size=act.size // 10, replace=False)] = False
    D1, st, rem = (0.5 + rng.random(grid.shape), 1.0 + rng.random(grid.shape),
                   0.1 + 0.3 * rng.random(grid.shape))
    op = SDPNGroupOperator(xp, grid, xp.asarray(D1), xp.asarray(st), xp.asarray(rem),
                           order=3, bc=bc, active=xp.asarray(act), mask_bc="vacuum",
                           op_cls=op_cls, boundary_g=_SDPN_G[3])
    return grid, op, rng


@pytest.mark.parametrize("lattice", ["cartesian", "triangular"])
def test_gpu_fused_block_carries_the_marshak_term(cuda, lattice):
    """The fused stack carries the coupled Marshak term (2026-12-15: folded
    in instead of a per-apply gather / batched product / scatter): equal to
    the unfused GPU path and to the CPU, forward and transposed. Broken on
    purpose (the term left out of the stack): off by O(1)."""
    cp = cuda
    grid, op, rng = _marshak_operator(cp, lattice)
    _, cpu_op, _ = _marshak_operator(np, lattice)
    assert op.marshak is not None and not op.symmetric
    u = rng.random((op.M,) + grid.shape)
    for name in ("apply", "apply_transpose"):
        fused = cp.asnumpy(getattr(op, name)(cp.asarray(u)))
        previous = kernels.set_fused(False)
        try:
            unfused = cp.asnumpy(getattr(op, name)(cp.asarray(u)))
        finally:
            kernels.set_fused(previous)
        reference = getattr(cpu_op, name)(u)
        scale = np.abs(reference).max()
        np.testing.assert_allclose(fused, unfused, rtol=0, atol=1e-13 * scale)
        np.testing.assert_allclose(fused, reference, rtol=0, atol=1e-13 * scale)


def test_gpu_sdp3_forward_and_adjoint_match_cpu(cuda):
    from garnet import SDP3EigenSolver

    grid, mats, mmap, bc = _bl_problem(20)
    solvers = {d: SDP3EigenSolver(grid, mats, material_map=mmap, bc=bc, device=d)
               for d in ("cpu", "gpu")}
    assert solvers["gpu"].device != "cpu"
    assert not all(op.symmetric for op in solvers["gpu"].ops)
    for adjoint in (False, True):
        result = {d: s.solve(adjoint=adjoint, **TIGHT) for d, s in solvers.items()}
        assert all(r.converged for r in result.values())
        assert result["gpu"].k_eff == pytest.approx(result["cpu"].k_eff, abs=1e-9)
        a, b = (np.asarray(result[d].flux_numpy) for d in ("cpu", "gpu"))
        np.testing.assert_allclose(b / np.linalg.norm(b), a / np.linalg.norm(a), atol=1e-7)


def test_gpu_per_material_beta_transient_matches_cpu(cuda):
    _, _, problem_at = _two_region()
    kinetics = Kinetics(velocities=np.tile([1.0e7, 2.0e5], (2, 1)),
                        beta=[[0.005, 0.0025], [0.006, 0.0020]], decay=[0.08, 0.4])
    power = {d: _model(problem_at, kinetics).transient(
        at=problem_at, device=d, t_end=0.05, dt=0.01).power for d in ("cpu", "gpu")}
    assert power["cpu"][-1] > 1.001                  # the step inserted reactivity
    np.testing.assert_allclose(power["gpu"], power["cpu"], rtol=1e-9)


def _device_stencil(cp, n=24):
    rng = np.random.default_rng(7)
    grid = Grid(shape=(n, n, n), size=(60.0, 60.0, 60.0))
    op = GroupOperator(cp, grid, cp.asarray(0.5 + rng.random(grid.shape)),
                       cp.asarray(0.02 + 0.05 * rng.random(grid.shape)))
    return op, cp.asarray(rng.random(grid.shape))


def test_gpu_pcg_graph_capture_matches_direct_iterations(cuda):
    cp = cuda
    op, b = _device_stencil(cp)
    kw = dict(rtol=1e-10, check_every=4)
    reference, reference_it = pcg(op.apply, b, cp.zeros_like(b), op.inv_diag, cp, **kw)
    workspace = PCGWorkspace.like(b, operator_out=True)
    solved, iterations = pcg(op.apply, b, cp.zeros_like(b), op.inv_diag, cp,
                             graph_block=4, workspace=workspace, **kw)
    assert workspace.graph_error is None, workspace.graph_error
    assert workspace.graph_captures == 1 and workspace.graph_replays > 0
    assert iterations == reference_it > 8
    expected = cp.asnumpy(reference)
    np.testing.assert_allclose(cp.asnumpy(solved), expected, rtol=0,
                               atol=1e-12 * np.abs(expected).max())
    # A second solve with the same operator replays the captured graph.
    replays = workspace.graph_replays
    _, again = pcg(op.apply, 2.0 * b, cp.zeros_like(b), op.inv_diag, cp,
                   graph_block=4, workspace=workspace, **kw)
    assert again == reference_it
    assert workspace.graph_captures == 1 and workspace.graph_replays > replays


def test_gpu_gmres_cgs2_matches_host_mgs(cuda):
    cp = cuda
    rng = np.random.default_rng(3)
    n = 400
    A = rng.random((n, n)) - 0.5
    A += np.diag(np.abs(A).sum(axis=1) * 0.3 + 1.0)   # non-normal, needs restarts
    b = rng.random(n)
    inv_diag = 1.0 / np.diag(A)
    kw = dict(rtol=1e-11, restart=10)
    host, host_it = gmres(lambda x: A @ x, b, np.zeros(n), inv_diag, np, **kw)
    A_d = cp.asarray(A)
    device, device_it = gmres(lambda x: A_d @ x, cp.asarray(b), cp.zeros(n),
                              cp.asarray(inv_diag), cp, **kw)
    assert host_it > 10                               # at least one restart
    assert abs(device_it - host_it) <= 1
    np.testing.assert_allclose(cp.asnumpy(device), host, rtol=1e-9)
    np.testing.assert_allclose(A @ cp.asnumpy(device), b, rtol=0,
                               atol=1e-10 * np.linalg.norm(b))


def _tri_sn_transients(form="corner", sweep="levels"):
    from garnet import TransientSNSolver
    from garnet.tri_sn import TriSNTransportSolver
    from tests.verification.test_transient_tri_sn_levels import (BASE, GRID, KIN, MMAP,
                                                                 STEADY, _step)

    def run(problem, engine, device, order=0):
        s = TransientSNSolver(GRID, problem, KIN, bc="vacuum", engine_cls=TriSNTransportSolver,
                              n_polar=2, n_azi=8, scheme="scb", engine=engine,
                              scb_form=form, scattering_order=order, device=device, step_acceleration="none",
                              sweep=sweep if engine == "levels" else "auto")
        return s.solve(0.05, 0.01, tol_step=1e-10, steady_kwargs=STEADY)

    return (run(_step, "lu", "cpu"), run(_step, "levels", "gpu"),
            run(lambda t: (BASE, MMAP), "levels", "gpu", order=2))


@pytest.mark.parametrize("sweep", ["levels", "fused"])     # graphs belong to "levels"
@pytest.mark.parametrize("form", ["corner", "cell"])
def test_gpu_tri_sn_transient_with_graphs_matches_the_cpu_lu_engine(cuda, form, sweep):
    lu, gpu, hold = _tri_sn_transients(form, sweep)
    np.testing.assert_allclose(gpu.power, lu.power, rtol=0, atol=1e-10)
    np.testing.assert_allclose(hold.power, 1.0, rtol=0, atol=1e-10)


def test_gpu_every_graph_capture_waits_for_queued_work(cuda, monkeypatch):
    """Without the wait the capture races the work still queued: the cell form
    missed the CPU by more than 1e-6 on one GH200 job and agreed to 3e-13 on
    another (2026-12-30), so a wrong result cannot be asserted, the wait can."""
    from garnet.tri_sn import TriSNTransportSolver
    events, wait = [], TriSNTransportSolver._sync_before_capture
    monkeypatch.setattr(TriSNTransportSolver, "_sync_before_capture",
                        lambda self: (events.append("wait"), wait(self))[1])
    monkeypatch.setattr(cuda.cuda, "Stream", _recording_stream(cuda.cuda.Stream, events))
    _tri_sn_transients("cell")
    captures = [i for i, e in enumerate(events) if e == "capture"]
    assert captures
    assert all("wait" in events[(captures[n - 1] + 1 if n else 0):i]
               for n, i in enumerate(captures))


def _recording_stream(stream, events):
    class Recording(stream):
        def begin_capture(self, *a, **k):
            events.append("capture")
            return super().begin_capture(*a, **k)
    return Recording


def _prism_p2_k(device, engine, cache="all", form="corner", sweep="levels"):
    from garnet.materials import Material
    from garnet.tri import TriGrid
    from garnet.tri_sn import TriSNTransportSolver
    s0 = np.array([[0.30, 0.05], [0.0, 0.60]])
    s1 = np.array([[0.12, 0.02], [0.0, 0.15]])
    s2 = np.array([[0.05, 0.01], [0.0, 0.04]])
    m = Material(diffusion=[1.2, 0.5], sigma_a=[0.02, 0.10], nu_sigma_f=[0.01, 0.20],
                 sigma_s=s0, chi=[1.0, 0.0], total=[0.37, 0.70],
                 sigma_s_moments=np.stack([s0, s1, s2]))
    grid = TriGrid(shape=(5, 5, 2, 5), side=1.5, height=5.0)
    act = np.ones(grid.shape, bool)
    act[0, 0] = False
    return TriSNTransportSolver(grid, [m], active=act, n_polar=2, n_azi=8, bc="vacuum",
                                scheme="scb", scb_form=form, engine=engine, device=device,
                                scattering_order=2, level_cache=cache, sweep=sweep if engine == "levels" else "auto",
                                ).solve(**TIGHT).k_eff


@pytest.mark.parametrize("form", ["corner", "cell"])
@pytest.mark.parametrize("cache", ["all", "group"])
def test_gpu_six_corner_prisms_match_the_cpu_lu_engine(cuda, cache, form):
    assert _prism_p2_k("gpu", "levels", cache, form) == pytest.approx(
        _prism_p2_k("cpu", "lu", form=form), abs=1e-9)


@pytest.mark.parametrize("form", ["corner", "cell"])
def test_gpu_prisms_with_the_default_sweep_match_the_cpu_lu_engine(cuda, form):
    """sweep="auto": the fused sweep (it needs no table cache)."""
    assert _prism_p2_k("gpu", "levels", form=form, sweep="auto") == pytest.approx(
        _prism_p2_k("cpu", "lu", form=form), abs=1e-9)


def test_gpu_broken_group_cache_without_refill_misses(cuda, monkeypatch):
    """In the cell form: the corner form does not even get to a k (its fluxes
    make the CMFD matrix singular)."""
    from garnet.tri_sn import TriSNTransportSolver
    build = TriSNTransportSolver._scb3d_level_tables
    first = {}

    def stale(self, g):
        if "views" not in first:
            first["views"] = build(self, g)
        return first["views"]

    monkeypatch.setattr(TriSNTransportSolver, "_scb3d_level_tables", stale)
    assert abs(_prism_p2_k("gpu", "levels", "group", "cell")
               - _prism_p2_k("cpu", "lu", form="cell")) > 1e-6
