"""Anderson mixing of the steady S_N outers accepted from the coarse CMFD
(:class:`garnet._coarse_cmfd.CoarseOuterMixer`, 2026-12-28).

A coarse CMFD (``cmfd_coarsening`` > 1) corrects the flux block by block, so
the error shapes inside optically thick blocks are left to the transport
outers alone. Every coarse step is accepted and the flux change keeps
shrinking (so the stall switch never fires), but only by a few per cent per
outer. Each test runs the same problem with the mixing off (``DEPTH`` = 1: the
engines before 2026-12-28) as its negative control, and compares k with the
per-cell CMFD, which never enters the mixer."""

import os

import numpy as np
import pytest

from garnet import Grid, Material, TriGrid
from garnet._coarse_cmfd import CoarseOuterMixer
from garnet.sn import SNTransportSolver
from garnet.tri_sn import TriSNTransportSolver

DEVICE = os.environ.get("GARNET_TEST_DEVICE", "cpu")
TIGHT = dict(tol_k=1e-10, tol_source=1e-9, max_outer=300)


def _cartesian(b):
    """10 x 10 cells of tau = 10, c = 0.9 (one group), vacuum."""
    st, c = 10.0, 0.9
    mat = Material(name="thick", diffusion=[1 / (3 * st)], sigma_a=[(1 - c) * st],
                   nu_sigma_f=[1.2 * (1 - c) * st], sigma_s=[[c * st]], chi=[1.0],
                   total=[st])
    return SNTransportSolver(Grid(shape=(10, 10, 1), size=(10.0, 10.0, 1.0)), mat,
                             n_polar=2, n_azi=8, bc="vacuum", cmfd_coarsening=b,
                             device=DEVICE)


def _triangular(b, order=0, **solver):
    """Two groups with upscatter, thick triangles; ``order`` = 1 adds P1."""
    st = 6.0
    s0 = np.array([[0.80, 0.12], [0.02, 0.85]]) * st
    kw = {} if order == 0 else dict(sigma_s_moments=np.stack([s0, 0.3 * s0]))
    mat = Material(name="thick2g", diffusion=[1 / (3 * st)] * 2,
                   sigma_a=[0.08 * st, 0.13 * st], nu_sigma_f=[0.02 * st, 0.2 * st],
                   sigma_s=s0, chi=[1.0, 0.0], total=[st] * 2, **kw)
    return TriSNTransportSolver(TriGrid(shape=(8, 8, 2), side=1.5), mat, n_polar=1,
                                n_azi=4, bc="vacuum", outer_acceleration="cmfd",
                                cmfd_coarsening=b, scattering_order=order,
                                engine="lu" if DEVICE == "cpu" else "levels", device=DEVICE,
                                **solver)


def _shape(r):
    return r.flux / r.flux.sum()


def test_cartesian_coarse_cmfd_converges_on_thick_cells(monkeypatch):
    """b = 4: 74 outers; with the mixing off, not converged in 300 (k still
    4e-7 off, against the 2e-9 asked here)."""
    ref = _cartesian(1).solve(**TIGHT)
    s = _cartesian(4)
    r = s.solve(**TIGHT)
    assert ref.converged and r.converged and r.outer_iterations <= 120
    assert s.cmfd_switched_off is None          # the coarse CMFD did it, not the fallback
    assert r.k_eff == pytest.approx(ref.k_eff, abs=2e-9)
    np.testing.assert_allclose(_shape(r), _shape(ref), rtol=1e-6)
    monkeypatch.setattr(CoarseOuterMixer, "DEPTH", 1)
    broken = _cartesian(4).solve(**TIGHT)
    assert not broken.converged and abs(broken.k_eff - ref.k_eff) > 1e-7


@pytest.mark.parametrize("order", [0, 1])
def test_triangular_coarse_cmfd_outers_are_mixed(monkeypatch, order):
    """Step scheme, b = 4 with upscatter, isotropic and P1: 27 outers against 93 with the
    mixing off (isotropic; 89 for P1), same k and flux as the per-triangle
    CMFD. Not covered: the P1 moments' rescaling to the mixed flux, which moves
    neither the fixed point nor, here, the outer count (removed on purpose, the
    test still passes)."""
    ref = _triangular(1, order, scheme="step").solve(**TIGHT)
    r = _triangular(4, order, scheme="step").solve(**TIGHT)
    assert ref.converged and r.converged
    assert r.k_eff == pytest.approx(ref.k_eff, abs=1e-9)
    np.testing.assert_allclose(_shape(r), _shape(ref), rtol=1e-6)
    monkeypatch.setattr(CoarseOuterMixer, "DEPTH", 1)
    plain = _triangular(4, order, scheme="step").solve(**TIGHT)
    assert 2 * r.outer_iterations <= plain.outer_iterations


@pytest.mark.parametrize("b", [1, 4])
def test_corner_fluxes_are_mixed(monkeypatch, b):
    """Corner SCB: no CMFD sees the shape inside a triangle, so the corner
    fluxes are mixed with the per-triangle CMFD too. 36 and 50 outers for b = 1
    and 4 against 133 and more than 300 with the mixing off."""
    r = _triangular(b).solve(**TIGHT)
    assert r.converged and r.outer_iterations <= 70
    monkeypatch.setattr(CoarseOuterMixer, "DEPTH", 1)
    plain = _triangular(b).solve(**TIGHT)
    assert plain.outer_iterations > 2 * r.outer_iterations
    assert r.k_eff == pytest.approx(plain.k_eff, abs=2e-8)


def test_p1_case_is_not_the_isotropic_one():
    """The P1 case above exercises the moments: its k is far from P0's."""
    k0 = _triangular(4, 0).solve(**TIGHT).k_eff
    k1 = _triangular(4, 1).solve(**TIGHT).k_eff
    assert abs(k1 - k0) > 1e-3


def test_mixer_safeguards():
    """The mixer keeps the outer's fission total, hands back the plain iterate
    when the mix would give a negative fission source, and drops its history
    on growth of the flux change and on reset."""
    nsf = [np.array([1.0, 1.0]), np.array([0.0, 2.0])]
    a = [np.array([1.0, 1.0]), np.array([1.0, 1.0])]
    b = [np.array([1.5, 0.9]), np.array([1.0, 0.8])]
    c = [np.array([1.7, 0.85]), np.array([1.0, 0.72])]
    m = CoarseOuterMixer(nsf)
    out, _ = m(a, b, 1.0)
    assert out is b                                     # one pair: nothing to mix
    out, f = m(b, c, 0.5)
    assert out is not c and not np.allclose(out[0], c[0])
    assert f.sum() == pytest.approx(sum((nsf[g] * c[g]).sum() for g in range(2)))
    np.testing.assert_allclose(f, sum(nsf[g] * out[g] for g in range(2)))
    out, _ = m(b, c, 0.6)                               # grew by 1.2: restart
    assert out is c and len(m.hist) == 1
    m.reset()
    assert m.hist == [] and m.prev == np.inf
    # a nearly stagnant pair extrapolates far: cell 1 would go negative
    m(a, [np.array([1.5, 0.5]), np.array([1.0, 0.5])], 1.0)
    d = [np.array([1.98, 0.02]), np.array([1.0, 0.02])]
    out, _ = m([np.array([1.5, 0.5]), np.array([1.0, 0.5])], d, 1.0)
    assert out is d
