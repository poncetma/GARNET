"""``n_polar`` counts the polar levels per hemisphere in 2-D and on prisms.

Until 2026-12-28 a prism's ``n_polar`` was the order over the full sphere: the
same setting had half the polar resolution of the 2-D solver, and an odd value
(3, the default) put one level at xi = 0, which does not stream axially.

Broken on purpose with the former ``quadrature_3d`` (``leggauss(n_polar)``):
every test below fails; the z-uniform k is off by the margin its docstring
gives.
"""

import numpy as np
import pytest

from garnet import SN, HexLattice, Material, TriGrid, TriSNTransportSolver
from garnet.sn import quadrature_2d, quadrature_3d

MAT = Material(name="f", diffusion=[1.0], sigma_a=[0.06], nu_sigma_f=[0.09],
               sigma_s=[[0.24]], total=[0.3])


@pytest.mark.parametrize("n_polar", [1, 2, 3, 5])
def test_prisms_and_2d_share_the_polar_levels(n_polar):
    """The upper hemisphere of the prism set is the 2-D set at half weight."""
    mu, eta, w = quadrature_2d(n_polar, 8)
    m3, e3, x3, w3 = quadrature_3d(n_polar, 8)
    assert m3.size == 2 * mu.size
    up = x3 > 0
    assert np.count_nonzero(up) == mu.size and np.all(x3 != 0)
    np.testing.assert_allclose(m3[up], mu, atol=1e-15)
    np.testing.assert_allclose(e3[up], eta, atol=1e-15)
    np.testing.assert_allclose(2 * w3[up], w, atol=1e-15)
    np.testing.assert_allclose(w3.sum(), 1.0, atol=1e-14)
    # mu^2 + eta^2 + xi^2 = 1 and the exact second axial moment
    np.testing.assert_allclose(m3**2 + e3**2 + x3**2, 1.0, atol=1e-14)
    np.testing.assert_allclose(np.sum(w3 * x3**2), 1 / 3, atol=1e-14)


@pytest.mark.parametrize("n_polar", [1, 2])
def test_same_setting_same_k_on_a_z_uniform_core(n_polar):
    """A leaking plane with periodic z ends is the 2-D problem, so 2-D and
    prisms agree at the same ``n_polar``. The next polar order is far off, so
    agreement is not a coincidence of a converged quadrature. (Break: the
    former meaning is off by 2.0e-2 at n_polar = 2 and 6.6e-2 at 1.)"""
    kw = dict(n_azi=4, engine="lu", device="cpu")
    tol = dict(tol_k=1e-10, tol_source=1e-9)
    k2 = TriSNTransportSolver(TriGrid((4, 4, 2), 2.0), [MAT], n_polar=n_polar,
                              **kw).solve(**tol).k_eff
    k3 = [TriSNTransportSolver(TriGrid((4, 4, 2, 2), 2.0, height=4.0), [MAT], n_polar=n,
                               bc=("vacuum", "periodic"), **kw).solve(**tol).k_eff
          for n in (n_polar, n_polar + 1)]
    assert k3[0] == pytest.approx(k2, abs=1e-8)
    assert abs(k3[1] - k2) > 1e-5


def test_defaults_three_levels_in_2d_two_on_prisms():
    flat = TriSNTransportSolver(TriGrid((3, 3, 2), 2.0), [MAT], device="cpu")
    prism = TriSNTransportSolver(TriGrid((3, 3, 2, 2), 2.0, height=4.0), [MAT], device="cpu")
    assert flat.M == 3 * 12
    assert prism.M == 2 * 2 * 12 and np.unique(np.round(prism.xi, 12)).size == 4
    with pytest.raises(ValueError, match="n_polar"):
        TriSNTransportSolver(TriGrid((3, 3, 2, 2), 2.0, height=4.0), [MAT], n_polar=0,
                             device="cpu")


@pytest.mark.parametrize("sn, flat, prism", [(SN(), 3, 2), (SN(n_polar=1), 1, 1)])
def test_the_model_api_passes_the_same_levels(sn, flat, prism):
    """``SN()`` takes the geometry's default, ``SN(n_polar=p)`` p levels per
    hemisphere: steady and transient settings of 2-D and prism reactors."""
    from garnet._model_transport import _tri_sn_kw
    lattice = HexLattice(pitch=6.0, refine=2).set_disk(1, MAT)
    for reactor, levels, both in ((lattice.build(), flat, 1),
                                  (lattice.extrude(height=8.0, nz=2).build(), prism, 2)):
        k = reactor.steady("sn", transport=sn, device="cpu", keep_solver=True)
        assert k.solver.M == both * levels * 12
        assert _tri_sn_kw(sn, "cpu", both == 2)["n_polar"] == levels
