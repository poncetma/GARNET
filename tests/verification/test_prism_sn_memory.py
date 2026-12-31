"""What the prism S_N solver keeps in memory (HP-MR at refine 16 and with 3 x 24
angles ran out of 96 GB on a GH200, 2026-12-30).

The arrays per direction and prism decide: with six corners the angular flux is
48 bytes, the level tables and work buffers the fused sweep never reads were 592.
Array sizes are the same on NumPy and CuPy, so the tests run on the CPU.
"""

import gc
import tracemalloc
import warnings
import weakref

import numpy as np
import pytest

from garnet.linalg import mix_source_history
from garnet.tri_sn import TriSNTransportSolver

from test_fused_sweep import _problem

PRISMS, TRIANGLES = (3, 4, 2, 3), (3, 4, 2)


def _solver(shape=PRISMS, order=0, **kw):
    grid, mats, mm, act = _problem(shape, order)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return TriSNTransportSolver(grid, mats, mm, active=act, device="cpu", n_polar=2, n_azi=4,
                                    scattering_order=order, quadrature_check="warn",
                                    **{"engine": "levels", "sweep": "fused", **kw})


FORMS = [dict(), dict(scb_form="cell"), dict(scb_form="cell", axial_corners=1), dict(scheme="step")]


@pytest.mark.parametrize("form", FORMS, ids=["corner", "cell", "cell, 3 corners", "step"])
@pytest.mark.parametrize("order", [0, 2])
def test_the_fused_sweep_builds_no_level_tables(form, order):
    """A fused solve leaves the level tables, work buffers and the time source
    unbuilt; asked for, they give the levels engine's sweep (bit for bit).
    Without the deferral they are there after the set-up."""
    s = _solver(order=order, **form)
    s.solve(max_outer=2)
    assert "_levels_v" not in s.__dict__ and not {"work", "IF"} & set(s._bufs)
    values = s._bufs["psi"].size
    if not form:                                 # psi, and with P2 the source per corner
        kept = sum(v.nbytes for k, v in s._bufs.items() if k != "mk_w")
        print("bytes per angular flux value", kept / values)
        assert kept < (10 if order == 0 else 18) * values
    ref = _solver(order=order, sweep="levels", **form)
    source = np.random.default_rng(1).uniform(0.1, 1.0, s._bufs["rhs"].shape)
    for x in (s, ref):
        x._bufs["rhs"][...] = source
        if order:
            x._bufs["rhs_ang"][...] = np.resize(source, x._bufs["rhs_ang"].shape)
        x._run_levels(0, False)
    assert ref._bufs["psi"].max() > 0.0
    np.testing.assert_array_equal(s._bufs["psi"], ref._bufs["psi"])


@pytest.mark.parametrize("shape", [PRISMS, TRIANGLES], ids=["prisms", "triangles"])
@pytest.mark.parametrize("kw", [dict(), dict(sweep="levels"), dict(cmfd_coarsening=2),
                                dict(cmfd_eigen="wielandt")],
                         ids=["fused", "levels", "blocks", "wielandt"])
def test_a_dropped_solver_frees_its_arrays_at_once(shape, kw):
    """No reference cycle: the angular flux goes with the last reference to the
    solver, not at the next garbage collection. Broken by a sweep object, a CMFD
    or a deferred table builder that holds the solver itself."""
    s = _solver(shape, **kw)
    s.solve(max_outer=2)
    alive = weakref.ref(s)
    gc.collect()
    gc.disable()
    try:
        del s
        assert alive() is None
    finally:
        gc.enable()


def _mixed_with_every_difference(history):
    """The mixing as written until 2026-12-31, all residuals held at once."""
    residuals = [output - source for source, output in history]
    differences = [r - residuals[-1] for r in residuals[:-1]]
    gram = np.array([[float(np.sum(a * b)) for b in differences] for a in differences])
    rhs = np.array([-float(np.sum(d * residuals[-1])) for d in differences])
    gram[np.diag_indices(len(rhs))] += 1e-12 * (np.trace(gram) + 1e-300)
    mixed = history[-1][1].copy()
    for c, (_, output) in zip(np.linalg.solve(gram, rhs), history):
        mixed += float(c) * (output - history[-1][1])
    return mixed


def test_mixing_holds_few_fields_besides_the_history():
    """Six pairs of fluxes: the result is the former one bit for bit and the
    peak is 4.0 fields besides the history (14.0 when every residual and difference
    is held; limit 6)."""
    rng = np.random.default_rng(5)
    history = [(rng.uniform(1, 2, (3, 40_000)), rng.uniform(1, 2, (3, 40_000))) for _ in range(6)]
    expected = _mixed_with_every_difference(history)
    tracemalloc.start()
    try:
        mixed = mix_source_history(history, history[-1][1], np, copy_raw=True)
        peak = tracemalloc.get_traced_memory()[1] / mixed.nbytes
    finally:
        tracemalloc.stop()
    print("fields at the peak", peak)
    np.testing.assert_array_equal(mixed, expected)
    assert peak < 6.0


def test_cross_sections_are_kept_per_prism_not_per_corner():
    """The cached cell fields of the corner form hold one value per prism (six
    times as many before) and come out repeated over the corners."""
    s = _solver()
    s._corner_start([np.ones(s.N)] * s.G)
    values = np.random.default_rng(2).uniform(size=s.N)
    np.testing.assert_array_equal(s._cfield(values), np.repeat(values[s._scb["ac"]], s._nco))
    assert all(x.size == s._scb["K"] for _, x in s._cfield_cache.values())


def test_a_large_host_factorization_is_announced(monkeypatch):
    """SuperLU's 32-bit counts: a CMFD LU on many prisms warns before it can end
    in a segmentation fault (HP-MR with 40 layers); the Wielandt CMFD, which
    factorizes nothing with its multigrid, does not."""
    s = _solver(sweep="levels", cmfd_coarsening=1)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        s.solve(max_outer=1)
    monkeypatch.setattr(TriSNTransportSolver, "LU_WARN_PRISMS", 10)
    with pytest.warns(RuntimeWarning, match="32 bits"):
        _solver(sweep="levels", cmfd_coarsening=1).solve(max_outer=1)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _solver(sweep="levels", cmfd_eigen="wielandt").solve(max_outer=1)


def test_the_levels_sweep_refuses_more_than_32_bits_of_flux(monkeypatch):
    """The level tables index the angular flux with 32 bits: too large a mesh
    is refused instead of wrapping to negative indices."""
    s = _solver()
    s.M = 2**31 // (s._scb["K"] * s._nco) + 1
    with pytest.raises(ValueError, match="32 bits"):
        s._ensure_level_tables()


def test_the_cmfd_reserves_the_krylov_space_it_uses():
    """The Wielandt CMFD keeps 2 restart fields of G values per active cell: restart
    20 from the start, 60 after a stall only. Until 2026-12-31 it reserved 60 at
    once and on the whole raster, twice the active cells of an HP-MR: 61 GB at
    refine 12 with 60 layers, where S_N did not fit. The reserve does not change k."""
    s = _solver(sweep="levels", cmfd_eigen="wielandt")
    k = s.solve(tol_k=1e-9, tol_source=1e-8).k_eff
    cmfd = s._wielandt_cmfd()
    active = int(np.count_nonzero(s.active))
    assert active < cmfd.N                       # the case has inactive cells
    assert cmfd._ws.V.shape == (21, cmfd.G, active)
    assert cmfd._ws.restart == cmfd.restart == 20 < cmfd.restart_max
    # a larger reserve, and the former vectors on the whole raster
    t = _solver(sweep="levels", cmfd_eigen="wielandt")
    large = t._wielandt_cmfd()
    large.restart = 60
    large._cells = None
    assert abs(t.solve(tol_k=1e-9, tol_source=1e-8).k_eff - k) < 1e-9
    assert large._ws.V.shape == (61, large.G, large.N)
    # an upgrade after a stall gets its larger space
    cmfd.restart = cmfd.restart_max
    s.solve(max_outer=2)
    assert cmfd._ws.V.shape == (61, cmfd.G, active)
