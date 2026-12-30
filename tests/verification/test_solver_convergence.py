"""Outer-iteration robustness of the k-eigenvalue power iteration.

* Default SDP3 on a vacuum-bounded core (non-symmetric block) must converge:
  BiCGStab's irregular inner error used to poison the Anderson history
  (BIBLIS: NOT converged after 2000 outers); the default is now GMRES and an
  explicit BiCGStab gets a tighter inner tolerance.
* When Anderson restarts keep stalling (a map made noisy by its inner
  solves), the outer loop first tightens the inner tolerance a decade and only
  then falls back to plain power iteration. IAEA-3D SDP3 (albedo faces, the
  non-symmetric Robin block on GMRES) used to fall straight back after 18
  outers: 877 outers at the default tolerance and 1434 at tol_k=1e-11.
* Plain power iteration (and the adjoint, which always runs it) stops on an
  error bound, not on the per-outer step: the step understates the error by
  1/(1 - dominance ratio).
* Excised (inactive) cells carry no fission or scattering source, whatever
  material the map puts there.
"""

import numpy as np
import pytest

from garnet import Grid, Material, SDP3EigenSolver
from garnet.benchmarks.biblis import build_biblis
from garnet.benchmarks.iaea import build_iaea
from garnet.materials import PWR_TWO_GROUP
from garnet.solver import DiffusionEigenSolver, SP3UEigenSolver


@pytest.fixture(scope="module")
def biblis():
    return build_biblis(2)


def _sdp3(p, **kw):
    return SDP3EigenSolver(p.grid, p.materials, p.material_map, bc=p.bc,
                           active=p.active, mask_bc=p.mask_bc, device="cpu", **kw)


def test_default_sdp3_converges_on_vacuum_bounded_core(biblis):
    s = _sdp3(biblis)
    assert not all(op.symmetric for op in s.ops)       # really the GMRES path
    r = s.solve(max_outer=200)
    assert r.converged and r.outer_iterations < 60, r
    ref = _sdp3(biblis, linear_solver="gmres").solve(tol_k=1e-9, tol_source=1e-8)
    assert r.k_eff == pytest.approx(ref.k_eff, abs=1e-6)


def test_explicit_bicgstab_sdp3_keeps_anderson_working(biblis):
    r = _sdp3(biblis, linear_solver="bicgstab").solve(max_outer=200)
    assert r.converged and r.outer_iterations < 60, r


# Wielandt-shifted (0.1, fixed) IAEA-3D SDP3 k at tol_k=1e-11 (24 outers;
# vv/verification/analytic/eigen-solvers, 2026-12-04), on FEMFFUSION's rod
# layout: since 2026-12-16 build_iaea defaults to the specification layout (the
# top-reflector rod of row 4 moved from (4, 11) to (4, 12), k 1.0327728492660078
# there), so the test builds layout="femffusion" to keep the pin and the outer
# counts below on the problem they were measured on; the test is about solver
# convergence, which the rod position does not change.
IAEA_SDP3_K = 1.032772778376973


@pytest.mark.parametrize("tol,max_outers", [
    ({}, 100),                                                     # was 877
    (dict(tol_k=1e-11, tol_source=1e-9, inner_rtol_floor=1e-12), 150),  # was 1434
], ids=["default", "tight"])
def test_sdp3_anderson_survives_noisy_inner_solves(tol, max_outers):
    # Measured with the inner-tightening safeguard: 51 / 73 outers. The plain
    # power fallback would need ~900-1400, so max_outer=300 makes a regression
    # fail fast (not converged) instead of taking 25 s.
    p = build_iaea(1, layout="femffusion")
    s = _sdp3(p)
    assert not all(op.symmetric for op in s.ops)       # the GMRES path
    r = s.solve(max_outer=300, **tol)
    assert r.converged and r.outer_iterations < max_outers, r.outer_iterations
    if tol:
        assert r.k_eff == pytest.approx(IAEA_SDP3_K, abs=1e-9)


def test_plain_power_iteration_stops_on_error_not_step():
    grid = Grid((60, 60, 1), (400.0, 400.0, 1.0))
    s = DiffusionEigenSolver(grid, PWR_TWO_GROUP,
                             bc=("vacuum", "vacuum", "reflective"), device="cpu")
    ref = s.solve(tol_k=1e-12, tol_source=1e-10, inner_rtol_floor=1e-13).flux_numpy
    ref /= np.linalg.norm(ref)
    r = s.solve(anderson_depth=1)                       # default tol_source=1e-6
    assert r.converged
    phi = r.flux_numpy / np.linalg.norm(r.flux_numpy)
    # Before: stopped at a 1e-6 step with a 5e-5 shape error.
    assert np.linalg.norm(phi - ref) < 5e-6


@pytest.mark.parametrize("cls", [DiffusionEigenSolver, SP3UEigenSolver])
def test_a_tight_tol_k_alone_gives_a_tight_k(cls):
    """k within 3 tol_k of a tighter solve, from ``tol_k`` alone, with plain
    outers (the slowest case). Measured: 1.1 tol_k. With the former fixed
    inner_rtol_floor of 1e-10 it is 66 (diffusion) and 61 tol_k (SP3), with
    tol_k / 10 as the floor the same: the allowance for slow modes needs room
    below tol_k. The default tolerances keep their floor and their outers."""
    s = cls(Grid((60, 60, 1), (400.0, 400.0, 1.0)), PWR_TWO_GROUP,
            bc=("vacuum", "vacuum", "reflective"), device="cpu")
    ref = s.solve(tol_k=1e-13, tol_source=1e-12, inner_rtol_floor=1e-14).k_eff
    tight = dict(tol_k=1e-10, anderson_depth=1, k_guess=ref)
    assert abs(s.solve(**tight).k_eff - ref) < 3e-10
    assert abs(s.solve(**tight, inner_rtol_floor=1e-10).k_eff - ref) > 2e-9
    assert (s.solve().outer_iterations
            == s.solve(inner_rtol_floor=1e-10).outer_iterations)


def _masked_box():
    grid = Grid((20, 20, 1), (100.0, 100.0, 1.0))
    x = (np.arange(20) + 0.5) * 5.0
    X, Y = np.meshgrid(x, x, indexing="ij")
    active = (X ** 2 + Y ** 2 < 90.0 ** 2)[:, :, None]
    bc = (("reflective", "vacuum"), ("reflective", "vacuum"), "reflective")
    return grid, active, bc


@pytest.mark.parametrize("cls", [DiffusionEigenSolver, SP3UEigenSolver])
def test_excised_cells_carry_no_source(cls):
    grid, active, bc = _masked_box()
    core = Material(diffusion=[1.3], sigma_a=[0.03], nu_sigma_f=[0.035])
    void = Material(diffusion=[1.0], sigma_a=[0.0], nu_sigma_f=[0.0])
    hot = Material(diffusion=[1.0], sigma_a=[0.1], nu_sigma_f=[1.5])
    mm = np.where(active, 0, 1)
    k_void = cls(grid, [core, void], mm, bc=bc, active=active,
                 device="cpu").solve().k_eff
    s = cls(grid, [core, hot], mm, bc=bc, active=active, device="cpu")
    r = s.solve()
    # Before: the isolated excised cells were a k = nu_sigma_f = 1.5 problem.
    assert r.k_eff == pytest.approx(k_void, abs=1e-6)
    phi = r.flux_numpy
    assert float(np.abs(phi[:, ~active]).max()) < 1e-12 * float(phi.max())


def test_fully_excised_fuel_is_not_fissile():
    grid, active, bc = _masked_box()
    fuel = Material(diffusion=[1.3], sigma_a=[0.03], nu_sigma_f=[0.035])
    refl = Material(diffusion=[1.0], sigma_a=[0.01], nu_sigma_f=[0.0])
    with pytest.raises(ValueError, match="fissile"):
        DiffusionEigenSolver(grid, [refl, fuel], np.where(active, 0, 1),
                             bc=bc, active=active, device="cpu")
