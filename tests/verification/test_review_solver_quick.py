"""Eigen-solver fixes from the 2026-12-15 code review (garnet/solver.py).

1. Below double precision, GMRES/FGMRES within-group solves ask for no less
   than the rounding level of the true residual they test,
   ``_ROUNDING_RTOL * eps * ||diag(A) x0|| / ||b||``. They used to be asked
   for the 1e-10 floor, restart until maxiter and raise "GMRES failed to
   converge in 5000 iterations": float32 SDP1/SDP2 on the default coupled
   Marshak vacuum (GMRES) did at the default tolerances. float64 solves are
   untouched.
2. Plain power iteration (``anderson_depth <= 1``, the adjoint) bounds the
   error from the first outer: until its dominance-ratio estimate exists
   (four outers) it takes the ratio at the estimate's cap, 0.999. A warm start
   (``state0``) near the solution used to stop on its first small steps.
3. ``symmetrize=True`` where the coupled Marshak vacuum applies by default
   raises unless ``marshak_vacuum=False`` is passed as well. It used to switch
   silently to the per-moment Robin vacuum.

The breaks were checked by monkeypatching or by temporarily editing
garnet/solver.py; each test's docstring says what failed.
"""

import numpy as np
import pytest

import garnet.solver as solver_module
from garnet import CylindricalModel, Grid, Material, Model
from garnet.linalg import gmres
from garnet.solver import DiffusionEigenSolver, SDP2EigenSolver

FUEL = Material(name="fuel", diffusion=[1.2627, 0.3543], sigma_a=[0.01207, 0.1210],
                nu_sigma_f=[0.008476, 0.18514], sigma_s=[[0.0, 0.02619], [0.0, 0.0]],
                chi=[1.0, 0.0])
REFLECTOR = Material(name="reflector", diffusion=[1.13, 0.16], sigma_a=[0.0004, 0.0197],
                     nu_sigma_f=[0.0, 0.0], sigma_s=[[0.0, 0.0494], [0.0, 0.0]])
VACUUM_2D = (("vacuum", "vacuum"), ("vacuum", "vacuum"), "reflective")


def _core(kind):
    """Vacuum-bounded two-group cores on which float32 SDP1 used to raise: a
    bare 24 cm square (2 cm cells) and a reflected r-z cylinder."""
    if kind == "square":
        return Model(size=(24.0, 24.0), cells=(12, 12)).fill(FUEL).set_boundary("vacuum")
    return (CylindricalModel(radius=30.0, height=45.0, cells=(15, 20)).fill(REFLECTOR)
            .add_box(FUEL, r=(0.0, 21.0), z=(9.0, 36.0)).set_boundary("vacuum"))


@pytest.mark.parametrize("kind", ["square", "r-z"])
def test_float32_sdp1_on_the_marshak_vacuum_converges(kind):
    """float32 SDP1 at the default tolerances runs GMRES (the coupled Marshak
    vacuum), converges, and lands within float32 resolution of the float64 k.

    Breaks checked on 2026-12-15 (scratch runs of these two cores): with
    ``_ROUNDING_RTOL = 0`` (the inner requests before the fix) both raise
    "GMRES failed to converge in 5000 iterations", square (residual 1.707e-05,
    target 8.425e-06) and r-z (residual 2.045e-04, target 1.046e-04).
    """
    model = _core(kind)
    r32 = model.steady("sdp1", device="cpu", solver_kwargs={"dtype": np.float32},
                       keep_solver=True)
    assert r32.solver._linsolve is gmres and r32.solver.marshak_vacuum
    assert r32.converged
    r64 = model.steady("sdp1", device="cpu", tol_k=1e-10, tol_source=1e-9)
    assert abs(r32.k_eff - r64.k_eff) < 5e-6           # tol_k is 1e-6


def test_the_rounding_floor_leaves_float64_alone(monkeypatch):
    """The floor exists below double precision only: inflating its factor a
    millionfold changes no bit of a float64 SDP1 (GMRES) solve.

    Break NOT yet checked (pending, 2026-12-15): applying the floor to every
    dtype (the dtype condition dropped) should floor the float64 inner solves
    under the inflated factor and change the counts and k.
    """
    model = _core("square")
    ref = model.steady("sdp1", device="cpu")
    monkeypatch.setattr(solver_module, "_ROUNDING_RTOL", 1e6)
    r = model.steady("sdp1", device="cpu")
    assert (r.k_eff, r.outer_iterations, r.inner_iterations) == (
        ref.k_eff, ref.outer_iterations, ref.inner_iterations)
    assert np.array_equal(r.flux_numpy, ref.flux_numpy)


def _slab(change):
    """360 cm one-group slab (dominance ratio 0.988) with nuSigma_f raised by
    the relative ``change`` on its left third."""
    n, length = 360, 360.0
    x = (np.arange(n) + 0.5) * length / n
    base = Material(diffusion=[1.0], sigma_a=[0.018], nu_sigma_f=[0.0181])
    left = base.replace(nu_sigma_f=np.array([0.0181 * (1.0 + change)]))
    material_map = np.where(x < length / 3.0, 1, 0).reshape(n, 1, 1)
    return DiffusionEigenSolver(Grid((n, 1, 1), (length, 1.0, 1.0)), [base, left],
                                material_map, bc=(("vacuum", "vacuum"), "reflective",
                                                  "reflective"), device="cpu")


def test_warm_started_plain_power_iteration_bounds_the_error():
    """Started from the flux before a 1e-5 nuSigma_f change, plain power
    iteration (and the adjoint, which always runs it) reaches the shape the
    cold start does (9.6e-6 at tol_source = 1e-5) instead of stopping on its
    first small steps. A start that is already converged still stops after the
    two outers the inner-tolerance test needs.

    Break checked on 2026-12-15 (scratch run of this slab): taking rho_hat = 0
    before the estimate (the old code) stops the anderson_depth=1 warm start
    after 2 outers with a shape error of 2.3e-4, 23x tol_source. Not yet
    checked (pending): the adjoint under the old code, and refusing to stop
    before the fourth outer instead of the cap stand-in (expected to take the
    converged restart from 2 to 4 outers).
    """
    before = _slab(0.0)
    before.solve(tol_k=1e-12, tol_source=1e-11, inner_rtol_floor=1e-13)
    warm_start = [s.copy() for s in before.state]
    solver = _slab(1e-5)
    exact = solver.solve(tol_k=1e-13, tol_source=1e-12, inner_rtol_floor=1e-14)
    converged_state = [s.copy() for s in solver.state]
    ref = exact.flux_numpy.ravel() / np.linalg.norm(exact.flux_numpy)

    def shape_error(result):
        phi = result.flux_numpy.ravel()
        return np.linalg.norm(phi / np.linalg.norm(phi) - ref)

    tol = dict(tol_k=1e-6, tol_source=1e-5)
    # One group: the operator is symmetric, so the adjoint shape is the flux.
    for options in (dict(anderson_depth=1), dict(adjoint=True)):
        warm = solver.solve(state0=warm_start, **tol, **options)
        assert warm.converged and warm.outer_iterations > 3, options
        assert shape_error(warm) < 2e-5, options          # 9.9e-6 measured
    again = solver.solve(state0=converged_state, k_guess=exact.k_eff,
                         anderson_depth=1, **tol)
    assert again.converged and again.outer_iterations == 2


def test_symmetrize_true_does_not_drop_the_default_marshak_vacuum():
    """symmetrize=True on a vacuum-bounded SDP2 core, where the coupled
    Marshak vacuum is the default, raises and names both ways out; each way
    out builds what it says. The two vacuum treatments differ by 365 pcm here,
    so the old silent swap was a different answer, not a change of basis.
    Without a vacuum face there is no Marshak term, and symmetrize=True stands.

    Seen before the fix (scratch run, 2026-12-15, the Model path on 24 x 24
    cells): with the old ``symmetrize is not True and _marshak_applies(...)``
    symmetrize=True built the Robin block on CG with no error, k 315 pcm below
    Marshak. Not yet checked (pending): this test run against the old line.
    """
    grid = Grid((12, 12, 1), (24.0, 24.0, 1.0))
    with pytest.raises(ValueError, match="marshak_vacuum=False"):
        SDP2EigenSolver(grid, FUEL, bc=VACUUM_2D, device="cpu", symmetrize=True)
    model = Model(size=(24.0, 24.0), cells=(12, 12)).fill(FUEL).set_boundary("vacuum")
    with pytest.raises(ValueError, match="leave symmetrize unset"):
        model.steady("sdp2", device="cpu", solver_kwargs={"symmetrize": True})

    robin = SDP2EigenSolver(grid, FUEL, bc=VACUUM_2D, device="cpu",
                            symmetrize=True, marshak_vacuum=False)
    marshak = SDP2EigenSolver(grid, FUEL, bc=VACUUM_2D, device="cpu")
    assert (robin._symmetrize, robin.marshak_vacuum) == (True, False)
    assert (marshak._symmetrize, marshak.marshak_vacuum) == (False, True)
    assert marshak.solve().k_eff - robin.solve().k_eff > 1e-3

    closed = (("zero-flux", "zero-flux"), ("zero-flux", "zero-flux"), "reflective")
    s = SDP2EigenSolver(grid, FUEL, bc=closed, device="cpu", symmetrize=True)
    assert s._symmetrize and not s.marshak_vacuum
