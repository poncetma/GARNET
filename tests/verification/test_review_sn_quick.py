"""S_N fixes from the 2026-12-15 code review (quick CPU checks).

* Cartesian S_N (``garnet.sn``) and the Cartesian hybrid (``garnet.hybrid_sn``)
  take the within-group scattering as total minus removal and keep it when
  negative for data with an explicit total, as the triangular S_N and the
  Cartesian 2D/1D planes do; only the 1/(3D) estimate is clipped at 0. A
  two-group infinite medium with Sigma_t1 = 0.5 below the removal 0.6 has
  k_inf = 1.5 (analytic); clipping gave 1.8 in ``Model.steady("sn")`` and
  1.533 in the hybrid.
* Sphere S_N (``garnet.sphere_sn``) takes the within-group P0 term as total
  minus removal with the same rule, not the sigma_s diagonal (which Material
  ignores). A material without that diagonal gave k = 0.12 instead of
  k_inf = 1.2 (R = 200 cm, not converged after 2000 outers).
* The hybrid S_N/diffusion solvers (Cartesian and triangular) give their S_N
  region no incoming flux on the domain edge. A region touching a face whose
  law is not vacuum now raises instead of turning that face to vacuum; before,
  k_inf = 1.2 media gave 1.168 (Cartesian, reflective, corner box) and 1.123
  (TriReactor, reflective core edge, region on row 0).
* ``pyproject.toml`` asks for scipy >= 1.12, the first release whose
  ``scipy.sparse.linalg.gmres`` takes ``rtol=`` (1.11 raised TypeError).

Breaks checked on 2026-12-15, each by monkeypatching the fixed code back to
its defect in a scratch process:

* Cartesian S_N clipping again (the old rule): k = 1.8 against 1.5
  (tolerance 1e-7), in the hybrid's boxes too. (The hybrid's own transient
  field was removed with its transient adapter, 2026-12-16.) No clip for the
  1/(3D) estimate either: -0.267 against 0.
* sphere S_N reading the sigma_s diagonal (the old code): k = 0.0221 without
  the diagonal against 0.4642 with it; the negative-scatter identity misses
  by 5e-2 (it holds to 1.4e-12; tolerance 1e-8), as it also does with the
  negative term clipped; the estimate's diagonal is 0 against 1.233. No clip
  for the estimate: -0.267 against 0.
* either edge check removed: DID NOT RAISE (those solves gave 1.168 and
  1.123 for k_inf = 1.2).
* the scipy floor back at 1.10: fails.
"""

import inspect
import re
from pathlib import Path

import numpy as np
import pytest
from scipy.sparse.linalg import gmres

from garnet import Grid, Material, Model, SN, TriGrid, TriReactor
from garnet.hybrid_sn import HybridSNDiffusionSolver
from garnet.hybrid_tri_sn import HybridTriSNDiffusionSolver
from garnet.sn import SNTransportSolver
from garnet.sphere_sn import SphereSNSolver

# the hybrids are deprecated (2026-12-29) and still tested; the full runs make
# every DeprecationWarning an error
pytestmark = pytest.mark.filterwarnings("ignore:Hybrid:DeprecationWarning")

TOL = dict(tol_k=1e-9, tol_source=1e-8)
QUAD = SN(n_polar=2, n_azi=4)

# Two groups, explicit total below the removal in group 1 (transport-corrected
# data can do this): Sigma_t1 = 0.5, removal 0.1 + 0.5 = 0.6, so the
# within-group scattering is -0.1. k_inf = nsf2 S12 / (R1 R2) = 1.5; clipping
# it at 0 leaves the removal Sigma_t1 = 0.5 instead: 1.8.
NEG = Material(name="neg", diffusion=[1.0, 0.5], sigma_a=[0.1, 0.2],
               nu_sigma_f=[0.0, 0.36], sigma_s=[[0.0, 0.5], [0.0, 0.0]],
               chi=[1.0, 0.0], total=[0.5, 1.0])
K_NEG = 0.36 * 0.5 / (0.6 * 0.2)

# One group, k_inf = 0.12 / 0.1 = 1.2
MEDIUM = Material(name="medium", diffusion=[1.0 / 3.0], sigma_a=[0.1],
                  nu_sigma_f=[0.12])


# ------------------------------------------------- Cartesian S_N, hybrid
def test_cartesian_sn_keeps_a_negative_self_scatter_with_an_explicit_total():
    model = Model(size=(8.0, 8.0), cells=(4, 4)).fill(NEG).set_boundary("reflective")
    k = model.steady("sn", device="cpu", transport=QUAD, **TOL).k_eff
    assert k == pytest.approx(K_NEG, abs=1e-7)
    # the 1/(3D) estimate (no total) is still clipped: 1/3 < 0.6 in group 1
    est = NEG.replace(total=None)
    s = SNTransportSolver(Grid(shape=(2, 2, 1), size=(2.0, 2.0, 1.0)), [est],
                          n_polar=1, n_azi=4)
    np.testing.assert_array_equal(s.ss_self[0], 0.0)
    np.testing.assert_allclose(s.ss_self[1], 2.0 / 3.0 - 0.2, rtol=1e-12)


def test_cartesian_hybrid_keeps_it_in_its_boxes():
    # (its transient field, the hybrid's ss_self, went with the unreachable
    # transient adapter on 2026-12-16)
    grid = Grid(shape=(6, 6, 1), size=(12.0, 12.0, 1.0))
    mask = np.zeros((6, 6), bool)
    mask[2:4, 2:4] = True                              # off the reflective edge
    h = HybridSNDiffusionSolver(grid, [NEG], sn_mask=mask, n_polar=2, n_azi=4,
                                bc="reflective")
    assert h.solve(**TOL).k_eff == pytest.approx(K_NEG, abs=1e-7)


# ------------------------------------------------------------ sphere S_N
def _sphere(material, radius, shells, n_mu=8):
    s = SphereSNSolver(np.linspace(0.0, radius, shells + 1)[1:], material, n_mu=n_mu)
    r = s.solve(tol_k=1e-11, tol_source=1e-10)
    assert r.converged and r.fixups == 0
    return r.k_eff


def test_sphere_sn_within_group_is_total_minus_removal():
    """Material ignores the sigma_s diagonal: the same data with and without
    it are one problem (two groups, a transfer, fission in both)."""
    bare = Material(name="bare", diffusion=[0.4, 0.3], sigma_a=[0.02, 0.1],
                    nu_sigma_f=[0.01, 0.15], sigma_s=[[0.0, 0.08], [0.0, 0.0]],
                    chi=[1.0, 0.0], total=[0.8, 1.2])
    full = bare.replace(sigma_s=[[0.7, 0.08], [0.0, 1.1]])    # total - removal
    k_bare, k_full = _sphere(bare, 6.0, 12), _sphere(full, 6.0, 12)
    assert k_bare == pytest.approx(k_full, abs=1e-12)


def test_sphere_sn_keeps_a_negative_self_scatter_with_an_explicit_total():
    """One group, one total: scattering and fission are both isotropic and
    flat, so the eigenproblem sees only Sigma_s + nsf / k. Sigma_s = -0.05
    (total 0.25 below the removal 0.3) and +0.05 (written in) then give
    nsf / k_neg = nsf / k_pos + 0.1, independently of the geometry."""
    neg = Material(name="neg", diffusion=[1.0], sigma_a=[0.3], nu_sigma_f=[0.36],
                   total=[0.25])
    pos = Material(name="pos", diffusion=[1.0], sigma_a=[0.2], nu_sigma_f=[0.36],
                   sigma_s=[[0.05]], total=[0.25])
    k_neg, k_pos = _sphere(neg, 20.0, 20), _sphere(pos, 20.0, 20)
    assert 0.36 / k_neg == pytest.approx(0.36 / k_pos + 0.1, abs=1e-8)


def test_sphere_sn_clips_only_the_estimate():
    # no total: 1/(3D) = (1/3, 4/3), below the removal 0.6 in group 1
    est = Material(name="est", diffusion=[1.0, 0.25], sigma_a=[0.5, 0.1],
                   nu_sigma_f=[0.0, 0.2], sigma_s=[[0.0, 0.1], [0.0, 0.0]],
                   chi=[1.0, 0.0])
    p0 = SphereSNSolver([1.0, 2.0], est, n_mu=2).scat[0, 0]
    np.testing.assert_allclose(p0, [[0.0, 0.1], [0.0, 4.0 / 3.0 - 0.1]], rtol=1e-12)


# ------------------------------------------ hybrid S_N on the domain edge
def test_cartesian_hybrid_refuses_a_region_on_a_non_vacuum_face():
    corner = np.zeros((6, 6, 1), bool)
    corner[:2, :2] = True
    inner = np.zeros((6, 6, 1), bool)
    inner[2:4, 2:4] = True
    reflective = Model(size=(12.0, 12.0), cells=(6, 6)).fill(MEDIUM).set_boundary("reflective")
    with pytest.raises(ValueError, match="not implemented yet"):
        reflective.steady("hybrid-sn", device="cpu", transport=QUAD,
                          transport_region=corner, **TOL)
    k = reflective.steady("hybrid-sn", device="cpu", transport=QUAD,
                          transport_region=inner, **TOL).k_eff
    assert k == pytest.approx(1.2, abs=1e-7)                  # k_inf
    vacuum = Model(size=(12.0, 12.0), cells=(6, 6)).fill(MEDIUM).set_boundary("vacuum")
    assert vacuum.steady("hybrid-sn", device="cpu", transport=QUAD,
                         transport_region=corner, **TOL).converged
    grid = Grid(shape=(6, 6, 1), size=(12.0, 12.0, 1.0))
    with pytest.raises(ValueError, match=r"x1 \(0\.3\)"):    # an albedo
        HybridSNDiffusionSolver(grid, [MEDIUM], sn_mask=corner[::-1, :, 0],
                                n_polar=2, n_azi=4, bc=0.3)


def test_tri_hybrid_refuses_a_region_on_a_non_vacuum_core_edge():
    grid = TriGrid(shape=(6, 6, 2), side=2.0)
    zero = np.zeros(grid.shape, dtype=np.int64)
    row0 = np.zeros(grid.shape, bool)
    row0[0] = True
    mid = np.zeros(grid.shape, bool)
    mid[2:4, 2:4] = True
    reflective = TriReactor(grid, [MEDIUM], zero, mask_bc="reflective")
    with pytest.raises(ValueError, match="not implemented yet"):
        reflective.steady("hybrid-sn", device="cpu", transport=QUAD,
                          transport_region=row0, **TOL)
    k = reflective.steady("hybrid-sn", device="cpu", transport=QUAD,
                          transport_region=mid, **TOL).k_eff
    assert k == pytest.approx(1.2, abs=1e-7)                  # k_inf
    assert TriReactor(grid, [MEDIUM], zero, mask_bc="vacuum").steady(
        "hybrid-sn", device="cpu", transport=QUAD, transport_region=row0, **TOL).converged
    # a face onto an inactive (void) cell is the core edge too
    active = np.ones(grid.shape, bool)
    active[3, 3] = False
    near = np.zeros(grid.shape, bool)
    near[2, 3, 1] = True                    # up(2, 3) shares an edge with down(3, 3)
    with pytest.raises(ValueError, match="core edge in 1 cell"):
        HybridTriSNDiffusionSolver(grid, [MEDIUM], zero, sn_mask=near, active=active,
                                   mask_bc="reflective", n_polar=2, n_azi=4)


# --------------------------------------------------------------- packaging
def test_scipy_floor_admits_gmres_rtol():
    text = (Path(__file__).resolve().parents[2] / "pyproject.toml").read_text()
    floor = re.search(r'"scipy>=(\d+)\.(\d+)', text)
    assert floor and tuple(int(v) for v in floor.groups()) >= (1, 12)
    assert "rtol" in inspect.signature(gmres).parameters


def test_low_level_hybrid_transient_is_refused():
    """The hybrid engine's transient adapter was removed (2026-12-16, W4-3):
    TransientSNSolver refuses it with the registry reason at construction,
    not with an AttributeError mid-run."""
    from garnet import Kinetics, Unsupported
    from garnet.transient import TransientSNSolver
    grid = Grid(shape=(4, 4, 1), size=(4.0, 4.0, 1.0))
    kin = Kinetics(velocities=[1e7], beta=[0.0065], decay=[0.08])
    with pytest.raises(Unsupported, match="hybrid-sn is steady only"):
        TransientSNSolver(grid, lambda _t: None, kin, engine_cls=HybridSNDiffusionSolver)
    TransientSNSolver(grid, lambda _t: None, kin, engine_cls=SNTransportSolver)
