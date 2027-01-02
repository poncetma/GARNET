"""TriSN2D1DSolver with scb_form="corner": planes in the corner form of SCB,
the axial leakage acting on every corner.

The independent check is garnet.mesh_2d1d, whose SCB is the corner form on a
general mesh. Broken on purpose: the leakage of the cell in place of the
corner's, and the default form.
"""

import numpy as np
import pytest

from garnet import SN, SN2D1D
from garnet.backend import asnumpy
from garnet.sn_2d1d import TriSN2D1DSolver
from test_lattice_refine_mesh import _lattice, _order
from test_tri_sn_corner_form import _with_moments

TIGHT = dict(tol_k=1e-10, tol_source=1e-9)
CLOSURES = [("diffusion", "fd"), ("sp3", "fd"), ("diffusion", "nodal"), ("sp3", "nodal"),
            ("sdp1", "nodal"), ("sp5", "nodal")]


def _steady(model, axial="diffusion", discretization="fd", scheme="scb", engine=None, **kw):
    return model.steady("sn-2d1d", device="cpu", solver_kwargs=kw, **TIGHT, transport=SN2D1D(
        scheme=scheme, n_polar=1, n_azi=12, axial=axial,
        axial_discretization=discretization, engine=engine))


@pytest.fixture(scope="module")
def prisms():
    """A hex core with a drum and an axial cap, z vacuum at both ends."""
    lattice = _lattice(2, 4)
    lattice.extrude(20.0, 4, boundary="vacuum")
    reactor, mesh = lattice.build(), lattice.refine_mesh(levels=0)
    return reactor, mesh, _steady(mesh)


@pytest.mark.parametrize("axial,discretization,positive", [c + (False,) for c in CLOSURES] + [
    c + (True,) for c in CLOSURES if c[1] == "nodal"])
def test_equals_the_mesh_2d1d(prisms, axial, discretization, positive, monkeypatch):
    """The finite-difference SP3 closure is another law inside a triangle: SP3
    on every corner here (k 1.4e-5 away), in the mesh solver diffusion with the
    drift of the cells' SP3 currents (lagged: it is not linear). With that law put in, the two are equal."""
    if (axial, discretization) == ("sp3", "fd"):
        own = _steady(prisms[0], axial, discretization, scb_form="corner").k_eff

        def couple(self, g):
            p = self.planar

            def apply(x):
                A = self._axial_matrix(g, self._axial_drift(
                    g, asnumpy(p._corner_mean(p._cphi[g]))))
                x, out = x.reshape(-1, 3), np.empty((x.size // 3, 3))
                for c in range(3):
                    cell = np.zeros(p.N)
                    cell[p._cac] = x[:, c]
                    out[:, c] = -(A @ cell)[p._cac]
                return out.reshape(-1)
            return apply
        monkeypatch.setattr(TriSN2D1DSolver, "_corner_couple", couple)
    reactor, mesh, _ = prisms
    a = _steady(reactor, axial, discretization, scb_form="corner", axial_drift_positive=positive)
    b = _steady(mesh, axial, discretization, axial_drift_positive=positive)
    assert a.converged and a.k_eff == pytest.approx(b.k_eff, rel=2e-9)
    fa = np.asarray(a.flux_numpy)[:, reactor.active]
    fb = b.flux_numpy[:, _order(mesh, reactor)]
    np.testing.assert_allclose(fa / fa.sum(), fb / fb.sum(), rtol=1e-6)
    if (axial, discretization) == ("sp3", "fd"):
        assert 1e-6 < abs(own / b.k_eff - 1.0) < 5e-5


@pytest.mark.parametrize("kw", [dict(engine="lu"), dict(engine="levels"),
                                dict(inner="sweep"), dict(axial_coupling="lagged"),
                                dict(cmfd_eigen="power"), dict(cmfd_coarsening=2),
                                dict(engine="lu", acceleration="gmres")],
                         ids=lambda kw: "-".join(map(str, kw.values())))
def test_every_path_has_the_same_answer(prisms, kw):
    reactor, _, b = prisms
    k = _steady(reactor, scb_form="corner", **kw).k_eff
    assert k == pytest.approx(b.k_eff, rel=2e-9)


@pytest.mark.parametrize("axial,dz", [("diffusion", 1.25), ("diffusion", 5.0), ("sp3", 5.0)])
@pytest.mark.parametrize("form", ["cell", "corner"])
def test_the_lagged_leakage_on_thin_layers(axial, dz, form):
    """The same k as with the implicit coupling. Until 2026-12-30 the corner
    form diverged at 2.5 cm (the leakage of the corners' deviation from the
    cell flux was lagged too), and inner="krylov" counted the leakage twice:
    converged at k 0.275 for 0.367 (cell form, 5 cm)."""
    lattice = _lattice(2, 4)
    lattice.extrude(4 * dz, 4, boundary="vacuum")
    reactor = lattice.build()
    k = _steady(reactor, axial, scb_form=form).k_eff
    for inner in ("auto", "krylov"):
        r = _steady(reactor, axial, scb_form=form, axial_coupling="lagged", inner=inner)
        assert r.converged and r.k_eff == pytest.approx(k, rel=2e-9)
    if form == "corner":
        with pytest.raises(ValueError, match="deviation"):
            _steady(reactor, axial, scb_form=form, axial_coupling="lagged", inner="si")


def test_a_diverging_plain_sweep_says_so():
    """inner="sweep" on 0.6 cm layers with vacuum ends; before, NaN fluxes and
    "field must be finite" from the result. The default inner converges there."""
    lattice = _lattice(2, 4)
    lattice.extrude(2.4, 4, boundary="vacuum")
    reactor = lattice.build()
    assert _steady(reactor, scb_form="corner").converged
    with pytest.raises(RuntimeError, match="inner='krylov'"):
        _steady(reactor, scb_form="corner", inner="sweep")


def test_broken_the_leakage_of_the_cell_and_the_cell_form(prisms, monkeypatch):
    reactor, _, b = prisms
    assert abs(_steady(reactor, scb_form="cell").k_eff / b.k_eff - 1.0) > 1e-3
    couple = TriSN2D1DSolver._corner_couple

    def flat(self, g):
        p, f = self.planar, couple(self, g)
        return lambda x: p._corner_spread(p._corner_mean(f(x)))
    monkeypatch.setattr(TriSN2D1DSolver, "_corner_couple", flat)
    assert abs(_steady(reactor, scb_form="corner").k_eff / b.k_eff - 1.0) > 1e-5


def test_a_uniform_stack_between_mirrors_is_the_plane_with_moments():
    """P2 scattering too; broken: a leaking end."""
    from garnet import TriGrid
    from garnet.tri_sn import TriSNTransportSolver
    flat = _lattice(2).build()
    materials = _with_moments(flat)
    kw = dict(n_polar=2, n_azi=12, scheme="scb", scb_form="corner", scattering_order=2,
              device="cpu", active=flat.active)
    k = TriSNTransportSolver(flat.grid, materials, flat.material_map, mix_material=
                             flat.mix_material, mix_weight=flat.mix_weight, **kw).solve(**TIGHT).k_eff

    def tall(x):
        return None if x is None else np.repeat(np.asarray(x)[..., None], 3, axis=-1)
    kw.pop("active")

    def stack(bc):
        return TriSN2D1DSolver(
            TriGrid((*flat.grid.shape[:3], 3), flat.grid.side, height=12.0), materials,
            tall(flat.material_map), active=tall(flat.active), axial_bc=bc,
            mix_material=tall(flat.mix_material), mix_weight=tall(flat.mix_weight),
            **kw).solve(**TIGHT).k_eff
    assert stack("reflective") == pytest.approx(k, rel=2e-9)
    assert stack("vacuum") < 0.99 * k
