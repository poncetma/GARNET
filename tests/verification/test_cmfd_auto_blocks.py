"""The "auto" block sizes of the coarse CMFD (2026-12-28).

``cmfd_coarsening="auto"`` coarsens the steady CMFD of the triangular and
2D/1D S_N solvers, ``cmfd_two_level="auto"`` preconditions the prism step
CMFD, both only above ``HOST_MAX_CELLS`` unknowns (patched small here). They
are accelerators: k agrees to the solve's tolerance and P(t) to 10 x tol_step
at a tight tol_step, with the sweeps reported (maintainer's rule, 2026-12-28).
Broken on purpose: a coarse operator with a wrong removal moves k by more
than 1000 x the tolerance; blocks in the step cost it sweeps.
"""

from types import SimpleNamespace

import numpy as np
import pytest

from garnet import Kinetics, Material, _coarse_cmfd
from garnet._coarse_cmfd import auto_block, block_count
from garnet.sn_2d1d import TriSN2D1DSolver
from garnet.transient import TransientSNSolver
from garnet.tri import TriGrid
from garnet.tri_sn import TriSNTransportSolver

TIGHT = dict(tol_k=1e-10, tol_source=1e-9)
TOL_STEP = 1e-9


KIN = Kinetics(velocities=[2.0e7, 3.0e5], beta=[0.0065], decay=[0.08])


def _mat(name, st, s0, nsf, chi=(1.0, 0.0)):
    st, s0 = np.array(st), np.array(s0)
    return Material(name=name, diffusion=list(1 / (3 * st)), sigma_a=list(st - s0.sum(1)),
                    nu_sigma_f=list(nsf), sigma_s=s0.tolist(), total=list(st), chi=list(chi))


FUEL = _mat("fuel", [0.5, 1.2], [[0.40, 0.05], [0.0, 1.05]], [0.008, 0.20])
REFL = _mat("refl", [0.6, 1.8], [[0.50, 0.09], [0.0, 1.76]], [0.0, 0.0], (0.0, 0.0))
ABS = _mat("abs", [0.6, 3.0], [[0.45, 0.05], [0.0, 1.5]], [0.0, 0.0], (0.0, 0.0))


def _core(three_d):
    """16 x 16 rhombi (3 layers), fuel in reflector with an absorber patch
    and a cut corner; two groups."""
    shape = (16, 16, 2) + ((3,) if three_d else ())
    grid = TriGrid(shape, 1.0, 6.0) if three_d else TriGrid(shape, 1.0)
    mmap = np.zeros(shape, int)
    mmap[:3] = mmap[:, :3] = mmap[-3:] = mmap[:, -3:] = 1
    mmap[4:7, 9:12] = 2
    active = np.ones(shape, bool)
    active[13:, 13:] = False
    return SimpleNamespace(grid=grid, materials=[FUEL, REFL, ABS], material_map=mmap,
                           active=active, mix_material=None, mix_weight=None)


def _solver(p, cls=TriSNTransportSolver, **kw):
    if cls is TriSNTransportSolver:
        kw = dict(dict(bc="vacuum", engine="levels", outer_acceleration="cmfd"), **kw)
    return cls(p.grid, p.materials, p.material_map, active=p.active, n_polar=1, n_azi=4,
               mix_material=p.mix_material, mix_weight=p.mix_weight, **kw)


@pytest.fixture
def limit(monkeypatch):
    def small(cells, blocks=10):
        monkeypatch.setattr(_coarse_cmfd, "HOST_MAX_CELLS", cells)
        monkeypatch.setattr(_coarse_cmfd, "AUTO_MIN_BLOCKS", blocks)
    return small


def test_the_rule():
    """Smallest power of two that fits, 1 at the limit, 16 at most; 1 when
    none fits (such blocks cost outers and save nothing), except where the
    alternative is worse (the step's two-grid cycle) and on large meshes."""
    per_block = {b: 80_000 // (2 * b * b) for b in (2, 4, 8, 16)}      # 10000, 2500, ...
    assert auto_block(80_000, per_block.get) == 4
    assert auto_block(5_000, per_block.get) == 1
    assert auto_block(5_001, {2: 5_000}.get) == 2
    assert auto_block(10 ** 9, lambda b: 10 ** 8) == 1
    assert auto_block(10 ** 9, lambda b: 10 ** 8, otherwise_largest=True) == 16
    assert auto_block(10 ** 6, {2: 10 ** 5, 4: 10 ** 5, 8: 10 ** 5, 16: 5_000}.get) == 16
    # a tall core of few cells per layer: not below 100 blocks per layer
    assert auto_block(80_000, per_block.get, {2: 400, 4: 100}.get) == 4
    assert auto_block(80_000, per_block.get, {2: 400, 4: 99}.get) == 1
    assert auto_block(80_000, per_block.get, {2: 400, 4: 99}.get, otherwise_largest=True) == 2


def test_large_meshes_always_get_blocks():
    """The cases that ran without blocks, or out of memory, until 2027-01-02: (cells, {b: blocks}, {b: blocks per layer})
    of the HP-MR with its pins at refine 8 x 40, 16 x 40 and 24 x 20. A mesh just below LARGE_MESH keeps the former rule."""
    r8x40 = {2: 110_000, 4: 29_320, 8: 8_080, 16: 2_360, 32: 840}
    r16x40 = {2: 430_000, 4: 111_400, 8: 29_320, 16: 8_080, 32: 2_360}
    r24x20 = {2: 480_000, 4: 123_140, 8: 31_880, 16: 8_540, 32: 2_440}
    for cells, blocks, layers, want in ((844_800, r8x40, 40, 16), (3_379_200, r16x40, 40, 32), (3_801_600, r24x20, 20, 32)):
        assert auto_block(cells, blocks.get, lambda b: blocks[b] / layers) == want
    few = {2: 20_000, 4: 9_000, 8: 2_400}                   # only the second limit, of twice as many blocks, is met
    assert auto_block(600_000, few.get, {2: 220, 4: 90, 8: 24}.get) == 4
    assert auto_block(_coarse_cmfd.LARGE_MESH, r8x40.get, lambda b: r8x40[b] / 40) == 1
    assert auto_block(844_800, r8x40.get, lambda b: r8x40[b] / 40, otherwise_largest=True) == 8


def test_block_count_is_the_number_of_blocks_used():
    p = _core(True)
    s = _solver(p, cmfd_coarsening=4)
    fmap = s._coarse_fmap()
    assert block_count(np.asarray(p.active, bool), 4) == np.unique(fmap[fmap >= 0]).size
    assert s._cmfd_aggregation(4)["NC"] == block_count(np.asarray(p.active, bool), 4)


def test_small_meshes_keep_the_cell_wise_cmfd():
    s = _solver(_core(True))
    assert s.cmfd_steady_blocks == 1 and s.cmfd_two_level == 0
    assert _solver(_core(True), TriSN2D1DSolver).cmfd_coarsening == 1


@pytest.mark.parametrize("asked", [dict(cmfd_eigen="wielandt"), dict(cmfd_solver="mg"),
                                   dict(cmfd_reuse=2), dict(adjoint=True),
                                   dict(outer_acceleration="power"), dict(cmfd_coarsening=1)],
                         ids=lambda kw: next(iter(kw)))
def test_a_stated_choice_is_respected(limit, asked):
    limit(150)
    p = _core(True)
    assert _solver(p).cmfd_steady_blocks > 1
    assert _solver(p, **asked).cmfd_steady_blocks == 1


@pytest.mark.parametrize("cls, three_d", [(TriSNTransportSolver, False),
                                          (TriSNTransportSolver, True),
                                          (TriSN2D1DSolver, True)], ids=["2d", "prism", "2d1d"])
def test_steady_k_is_the_cell_wise_one(limit, monkeypatch, cls, three_d):
    limit(150)
    p = _core(three_d)
    auto, cell = _solver(p, cls), _solver(p, cls, cmfd_coarsening=1)
    b = auto.cmfd_coarsening if cls is TriSN2D1DSolver else auto.cmfd_steady_blocks
    assert b > 1
    ra, rc = auto.solve(**TIGHT), cell.solve(**TIGHT)
    print("outers", cls.__name__, three_d, "b", b, ra.outer_iterations, rc.outer_iterations,
          "dk", ra.k_eff - rc.k_eff)
    assert ra.converged and rc.converged
    assert abs(ra.k_eff - rc.k_eff) < 1e-9
    fa, fc = (np.asarray(r.flux) / np.sum(r.flux) for r in (ra, rc))
    np.testing.assert_allclose(fa, fc, rtol=0, atol=1e-7 * fc.max())


def _march(p, **kw):
    hot = [m.replace(nu_sigma_f=np.asarray(m.nu_sigma_f) * 1.002) for m in p.materials]
    s = TransientSNSolver(
        p.grid, lambda t: (hot if t > 0 else p.materials, p.material_map, p.mix_material,
                           p.mix_weight),
        KIN, engine_cls=TriSNTransportSolver, bc="vacuum", active=p.active,
        n_polar=1, n_azi=4, engine="levels", step_acceleration="cmfd", **kw)
    return s.solve(0.02, 0.01, tol_step=TOL_STEP, steady_kwargs=TIGHT)


def test_wielandt_when_no_block_fits(monkeypatch):
    """A large mesh for which no block size fits (here at least 400 blocks per
    layer) takes the Wielandt CMFD per cell, not one host factorization per
    group and outer (HP-MR with 40 layers: no outer in 16 minutes on a GPU).
    Same k as the power iteration, which a stated cmfd_coarsening=1 keeps.
    Broken on purpose (power iteration kept): cmfd_wielandt is False."""
    p = _core(True)
    power = _solver(p, cmfd_coarsening=1)
    k = power.solve(**TIGHT)
    assert not power.cmfd_wielandt and not _solver(p).cmfd_wielandt     # small mesh
    monkeypatch.setattr(_coarse_cmfd, "HOST_MAX_CELLS", 500)
    monkeypatch.setattr(_coarse_cmfd, "AUTO_MIN_BLOCKS", 400)
    s = _solver(p)
    assert s.cmfd_steady_blocks == 1 and s.cmfd_wielandt
    r = s.solve(**TIGHT)
    print("dk", r.k_eff - k.k_eff, r.outer_iterations, k.outer_iterations)
    assert r.converged and k.converged and s._wl_cmfd is not None
    assert not _solver(p, cmfd_coarsening=1).cmfd_wielandt              # a stated choice
    assert abs(r.k_eff - k.k_eff) < 1e-9


def test_prism_power_is_the_cell_wise_one(limit):
    """Both "auto" options at once against the cell-wise CMFD with its LU."""
    limit(200)
    p = _core(True)
    s = _solver(p)
    assert s.cmfd_two_level > 1 and s.cmfd_steady_blocks > 1 and s.cmfd_coarsening == 1
    auto = _march(p)
    cell = _march(p, cmfd_coarsening=1, cmfd_two_level=0)
    blocks = _march(p, cmfd_coarsening=4, cmfd_two_level=0)
    print("sweeps auto", auto.step_iterations, "cell", cell.step_iterations, "blocks",
          blocks.step_iterations, "b",
          s.cmfd_two_level, s.cmfd_steady_blocks, "dP", np.max(np.abs(auto.power / cell.power - 1)))
    assert cell.power[-1] > 1.005
    np.testing.assert_allclose(auto.power, cell.power, rtol=10 * TOL_STEP)
    assert max(np.abs(np.subtract(auto.step_iterations, cell.step_iterations))) <= 1
    # broken on purpose: the blocks applied to the step as well (23 sweeps against
    # 18 with the corner fluxes mixed, the default form since 2026-12-29)
    assert sum(blocks.step_iterations) >= 1.2 * sum(auto.step_iterations)


def test_broken_coarse_removal_moves_k(limit, monkeypatch):
    limit(150)
    p = _core(False)
    good = _solver(p).solve(**TIGHT).k_eff
    restrict = _coarse_cmfd.CoarseMeshCMFD._restrict_state

    def wrong(self, phi_h):
        phi, phic, safe, rem = restrict(self, phi_h)
        return phi, phic, safe, [1.001 * r for r in rem]
    monkeypatch.setattr(_coarse_cmfd.CoarseMeshCMFD, "_restrict_state", wrong)
    try:
        bad = _solver(p).solve(max_outer=60, **TIGHT)
        moved = not bad.converged or abs(bad.k_eff - good) > 1e-6
    except RuntimeError:
        moved = True
    assert moved
