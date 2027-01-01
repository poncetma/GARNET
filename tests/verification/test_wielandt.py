"""Wielandt-shifted k-eigenvalue iteration: ``solve(wielandt_shift=...)``.

The shift changes the iteration, not the eigenproblem. Every test therefore
compares the shifted solve with the plain power iteration, both converged far
below the compared digits, and asks for the agreement the benchmark protocol
demands of equivalent configurations (|dk| <= 2e-8): forward and adjoint, and
for each angular family that shares the outer loop (diffusion, SP3, SPN, the
non-symmetric SDP3 block, triangular prisms, the cylindrical r-z metric).

The upscatter core is the case the shift was built for: one Gauss-Seidel
group sweep per outer leaves the thermal upscatter to the outer loop, whose
per-outer change then understates the error. The shifted outer solves the
whole multigroup system (upscatter included) each time.
"""

import numpy as np
import pytest

import garnet

from garnet import CylindricalModel, Grid, Material
from garnet.benchmarks.iaea import build_iaea
from garnet.solver import (DiffusionEigenSolver, SDP3EigenSolver,
                           SP3UEigenSolver, SP5EigenSolver)
from garnet.tri import TriDiffusionEigenSolver, TriGrid

TIGHT = dict(tol_k=1e-11, tol_source=1e-9, inner_rtol_floor=1e-12, max_outer=4000)
EQUIVALENT = 2e-8

# Three groups with thermal upscatter (sigma_s[from][to]; [2][1] is upscatter),
# a fissile core in a moderating reflector -- a miniature of the HP-MR set.
FUEL = Material(name="fuel", diffusion=[1.5, 0.9, 0.4],
                sigma_a=[0.009, 0.03, 0.10], nu_sigma_f=[0.006, 0.04, 0.16],
                chi=[0.95, 0.05, 0.0],
                sigma_s=[[0.0, 0.030, 0.002], [0.0, 0.0, 0.060], [0.0, 0.012, 0.0]])
MODERATOR = Material(name="moderator", diffusion=[1.3, 0.8, 0.3],
                     sigma_a=[0.001, 0.002, 0.010], nu_sigma_f=[0.0, 0.0, 0.0],
                     chi=[1.0, 0.0, 0.0],
                     sigma_s=[[0.0, 0.040, 0.001], [0.0, 0.0, 0.080], [0.0, 0.030, 0.0]])


def _upscatter_core():
    grid = Grid((12, 12, 8), (60.0, 60.0, 40.0))
    mmap = np.ones(grid.shape, dtype=int)
    mmap[2:10, 2:10, 1:7] = 0
    return grid, [FUEL, MODERATOR], mmap


def _shape(r):
    phi = r.flux_numpy
    return phi / np.linalg.norm(phi)


def _assert_same_eigenpair(plain, shifted, shape_tol=1e-6):
    assert plain.converged and shifted.converged
    assert shifted.multigroup_iterations > 0
    assert abs(shifted.k_eff - plain.k_eff) <= EQUIVALENT
    assert np.max(np.abs(_shape(shifted) - _shape(plain))) <= shape_tol


@pytest.fixture(scope="module")
def iaea():
    return build_iaea(1)


def _solver(cls, p, **kw):
    return cls(p.grid, p.materials, p.material_map, bc=p.bc, active=p.active,
               mask_bc=p.mask_bc, device="cpu", **kw)


@pytest.mark.parametrize("mode", ["fixed", "adaptive"])
@pytest.mark.parametrize("adjoint", [False, True])
def test_diffusion_eigenpair_unchanged(iaea, adjoint, mode):
    s = _solver(DiffusionEigenSolver, iaea)
    plain = s.solve(adjoint=adjoint, **TIGHT)
    shifted = s.solve(adjoint=adjoint, wielandt_shift=0.1, wielandt_mode=mode,
                      **TIGHT)
    _assert_same_eigenpair(plain, shifted)


@pytest.mark.parametrize("cls", [SP3UEigenSolver, SP5EigenSolver, SDP3EigenSolver])
def test_block_solvers_eigenvalue_unchanged(iaea, cls):
    s = _solver(cls, iaea)
    plain = s.solve(**TIGHT)
    shifted = s.solve(wielandt_shift=0.1, **TIGHT)
    _assert_same_eigenpair(plain, shifted, shape_tol=1e-5)


def test_sdp3_adjoint_matches_forward(iaea):
    # The non-symmetric SDP3 block solves its adjoint on the transpose.
    s = _solver(SDP3EigenSolver, iaea)
    forward = s.solve(**TIGHT)
    adjoint = s.solve(adjoint=True, wielandt_shift=0.1, **TIGHT)
    assert adjoint.converged
    assert abs(adjoint.k_eff - forward.k_eff) <= EQUIVALENT


# Loose tolerances. The per-outer change of k understates the upscatter error,
# which only the outers reduce in a plain solve. The former outer loop stopped
# 1.78 tol_k off at tol_k = 1e-6 (forward, 13 outers). Error in units of tol_k
# (2026-12-30), the shared driver / the driver without the stopping test's
# allowance for the slowest mode:
#   forward  1e-6: 0.10 / 0.10     1e-5: 0.12 / 0.57
#   adjoint  1e-6: 0.76 / 3.36     1e-5: 1.08 / 2.57
# (the forward case at 1e-6 is not decided by the allowance: the inner
# tolerances and the mixing changed too).
STOP_ON_K = dict(tol_k=1e-6, tol_source=1e-5)


@pytest.mark.parametrize("adjoint,tol_k,bound", [
    (False, 1e-6, 0.3), (False, 1e-5, 0.3), (True, 1e-6, 1.5), (True, 1e-5, 1.5)])
def test_upscatter_core_plain_stops_within_tol_k(adjoint, tol_k, bound):
    grid, mats, mmap = _upscatter_core()
    s = DiffusionEigenSolver(grid, mats, mmap, bc="vacuum", device="cpu")
    reference = s.solve(adjoint=adjoint, **TIGHT)
    plain = s.solve(adjoint=adjoint, tol_k=tol_k, tol_source=10 * tol_k)
    assert reference.converged and plain.converged
    assert abs(plain.k_eff - reference.k_eff) <= bound * tol_k


@pytest.mark.parametrize("mode", ["fixed", "adaptive"])
def test_upscatter_core_shifted_stops_within_tol_k(mode):
    grid, mats, mmap = _upscatter_core()
    s = DiffusionEigenSolver(grid, mats, mmap, bc="vacuum", device="cpu")
    reference = s.solve(**TIGHT)
    assert reference.converged
    shifted = s.solve(wielandt_shift=0.3, wielandt_mode=mode, **STOP_ON_K)
    assert shifted.converged
    assert abs(shifted.k_eff - reference.k_eff) <= 0.2 * STOP_ON_K["tol_k"]
    default = s.solve(wielandt_shift=0.3, wielandt_mode=mode)   # default tolerances
    assert default.converged and default.outer_iterations < 30
    _assert_same_eigenpair(reference, s.solve(wielandt_shift=0.3, wielandt_mode=mode,
                                              **TIGHT))


@pytest.mark.parametrize("adjoint", [False, True])
def test_upscatter_core_on_triangular_prisms(adjoint):
    grid = TriGrid(shape=(8, 8, 2, 6), side=5.0, height=40.0)
    mmap = np.ones(grid.shape, dtype=int)
    mmap[2:6, 2:6, :, 1:5] = 0
    s = TriDiffusionEigenSolver(grid, [FUEL, MODERATOR], mmap, bc="vacuum",
                                device="cpu")
    plain = s.solve(adjoint=adjoint, **TIGHT)
    shifted = s.solve(adjoint=adjoint, wielandt_shift=0.3, **TIGHT)
    _assert_same_eigenpair(plain, shifted)


def test_cylindrical_model_passes_the_shift_through():
    # r-z grids weight the source by the cell metric (rhs_weight).
    mat = Material(diffusion=[1.3], sigma_a=[0.030], nu_sigma_f=[0.035])

    def steady(**kw):
        return (CylindricalModel(radius=80.0, height=160.0, cells=(10, 20))
                .fill(mat).set_boundary(r=("reflective", "zero-flux"), z="zero-flux")
                .steady(device="cpu", **TIGHT, **kw))

    shifted = steady(eigen=garnet.EigenControl(shift=0.2))
    assert shifted.wielandt_shift == 0.2 and steady().wielandt_shift is None      # one group: no upscatter
    assert abs(shifted.k_eff - steady().k_eff) <= EQUIVALENT


def test_options_are_validated(iaea):
    s = _solver(DiffusionEigenSolver, iaea)
    for bad in (0.0, -0.1, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="wielandt_shift"):
            s.solve(wielandt_shift=bad)
    with pytest.raises(ValueError, match="wielandt_mode"):
        s.solve(wielandt_shift=0.1, wielandt_mode="rayleigh")
    with pytest.raises(ValueError, match="only with wielandt_shift"):
        s.solve(multigroup_kwargs={"restart": 10})
    with pytest.raises(ValueError, match="unknown multigroup_kwargs"):
        s.solve(wielandt_shift=0.1, multigroup_kwargs={"tolerance": 1e-3})
    with pytest.raises(ValueError, match="inner_rtol"):
        s.solve(wielandt_shift=0.1, multigroup_kwargs={"inner_rtol": 1.5})


@pytest.mark.parametrize("cls", [DiffusionEigenSolver, SP3UEigenSolver])
def test_float32_shifted_solves_stop_at_their_rounding_level(cls):
    """22 and 24 multigroup iterations, k 1.3e-7 off float64 at most. Broken on
    purpose (_ROUNDING_RTOL 0, the solve until 2026-12-30): the late outers
    ask for a residual below the rounding of A x and run to 200 iterations
    each, 417 and 499 in all; on the 3-D HP-MR 25 times the float64 time."""
    grid, mats, mmap = _upscatter_core()
    r = [cls(grid, mats, mmap, bc="vacuum", device="cpu", dtype=dtype).solve(
        tol_k=1e-7, tol_source=1e-6, wielandt_shift=0.05, max_outer=40)
         for dtype in (np.float32, np.float64)]
    assert r[0].converged and r[1].converged
    assert r[0].flux.dtype == np.float32
    assert r[0].multigroup_iterations < 2 * r[1].multigroup_iterations
    assert abs(r[0].k_eff - r[1].k_eff) < 1e-6


@pytest.mark.parametrize("shift", [0.05, None])
def test_a_single_precision_solve_says_when_rounding_limits_it(shift):
    """A 1 m slab of fuel and reflector: k in float32 is 0.3 pcm off float64 with
    2 cm cells, silently, and 40 to 80 pcm off with 1.25 mm cells, shift or not, with a
    RuntimeWarning; float64 never warns. Broken on purpose (threshold 1): no
    warning on the fine mesh."""
    import warnings

    from garnet import Grid, Material
    materials = [Material(name="fuel", diffusion=[1.0], sigma_a=[0.02], nu_sigma_f=[0.024]),
                 Material(name="reflector", diffusion=[1.0], sigma_a=[0.01], nu_sigma_f=[0.0])]

    def run(n, dtype):
        mmap = np.zeros((n, 1, 1), int)
        mmap[2 * n // 5:3 * n // 5] = 1
        solver = DiffusionEigenSolver(Grid((n, 1, 1), (100.0, 1.0, 1.0)), materials, mmap,
                                      bc=("vacuum", "reflective", "reflective"), device="cpu",
                                      dtype=dtype)
        with warnings.catch_warnings(record=True) as seen:
            warnings.simplefilter("always")
            r = solver.solve(tol_k=1e-7, tol_source=1e-6, wielandt_shift=shift)
        assert r.converged
        return r.k_eff, any("single precision" in str(w.message) for w in seen)
    for n, off in ((50, False), (800, True)):
        (double, silent), (single, said) = run(n, np.float64), run(n, np.float32)
        difference = 1e5 * abs(single - double)
        assert not silent and said == off, difference
        assert (difference > 20.0) if off else (difference < 0.5)
