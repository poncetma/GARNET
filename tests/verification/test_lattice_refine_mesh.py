"""TriReactor.refine and HexLattice.refine_mesh: triangles split on hanging nodes.

A lattice split nowhere or everywhere is the lattice built at that resolution
(k, fluxes; drum fractions and axial regions included). The refined drum band
converges to the uniformly fine lattice. Broken on purpose: the parts keeping
the whole cell's composition, the z laws replaced by the edge law, no grading.
"""

import numpy as np
import pytest

from garnet import HexLattice, Kinetics, Material, TriGrid
from garnet import local_refinement as lr
from garnet.model import TriReactor
from test_model_refine import FUEL, TIGHT, WATER, _same, _worst_jump

B4C = Material(name="b4c", diffusion=[0.8, 0.2], sigma_a=[0.05, 2.0], nu_sigma_f=[0.0, 0.0],
               sigma_s=[[0.0, 0.005], [0.0, 0.0]], chi=[1.0, 0.0])
CAP = WATER.replace(name="cap")


def _lattice(refine, nz=0, angle=30.0):
    lat = HexLattice(pitch=12.0, refine=refine).set_disk(1, FUEL)
    lat.set_drum((1, 0), WATER, B4C, 4.0, 5.0, 120.0)
    lat.set_drum_angle((1, 0), angle)
    if nz:
        lat.extrude(20.0, nz, boundary=("reflective", "vacuum"))
        lat.add_axial_region(CAP, (15.0, 20.0))
    return lat


def _order(mesh, reactor):
    """Mesh cell at each active cell of the reactor, by cell centre."""
    raster = reactor.raster
    centres = lr.triangle_centres(reactor, [o - 1 for o in raster.origin])[reactor.active]
    keys = [np.round(c * 1e4).astype(np.int64) for c in (mesh.mesh.centroid, centres)]
    sort = [np.lexsort(k.T) for k in keys]
    np.testing.assert_allclose(mesh.mesh.centroid[sort[0]], centres[sort[1]], atol=1e-3)
    order = np.empty(len(centres), int)
    order[sort[1]] = sort[0]
    return order


def _compare(mesh, reactor):
    a, b = mesh.steady(**TIGHT), reactor.steady(**TIGHT)
    fa = a.flux_numpy.reshape(2, -1)[:, _order(mesh, reactor)]
    fb = np.asarray(b.flux_numpy).reshape(2, -1)[:, reactor.active.reshape(-1)]
    return (abs(a.k_eff / b.k_eff - 1),
            np.max(np.abs(fa / fa.sum() - fb / fb.sum())) / (fb / fb.sum()).max())


@pytest.mark.parametrize("nz", [0, 2])
def test_levels_0_is_the_lattice(nz):
    lat = _lattice(3, nz)
    assert max(_compare(lat.refine_mesh(levels=0), lat.build())) < 1e-7


@pytest.mark.parametrize("nz, axial", [(0, False), (2, False), (2, True)])
def test_split_everywhere_is_the_finer_lattice(nz, axial):
    fine = _lattice(6, nz * (2 if axial else 1)).build()
    mesh = _lattice(3, nz).refine_mesh(None, axial=axial)
    order = _order(mesh, fine)
    np.testing.assert_array_equal(mesh.material_map[order], fine.material_map[fine.active])
    np.testing.assert_allclose(mesh._mix_weight[order], fine.mix_weight[fine.active], atol=1e-12)
    assert max(_compare(mesh, fine)) < 1e-7
    # broken: the parts keep the whole triangle's composition
    kept = _lattice(3, nz).build().refine(axial=axial)
    assert abs(kept.steady(**TIGHT).k_eff / fine.steady(**TIGHT).k_eff - 1) > 1e-5


def test_the_refined_drum_band_converges_to_the_fine_lattice():
    """The band split twice on base refine 3 and 6, against refine 24
    everywhere: 343 and 88 pcm, second order (12, split once: 20). Broken
    (non-orthogonal correction off): 18 pcm, then 107: no convergence.

    At one base refine, splitting the band alone need not improve k: at
    refine 3 the band's error (about -600 pcm) and the rest's (+350) partly
    cancel (-260 in all), and the split leaves the rest's."""
    fine = _lattice(24).build().steady(**TIGHT).k_eff
    meshes = [_lattice(r).refine_mesh("drums", levels=2) for r in (3, 6)]

    def errors(**kw):
        return [abs(m.steady(**TIGHT, **kw).k_eff / fine - 1) * 1e5 for m in meshes]
    good = errors()
    broken = errors(solver_kwargs=dict(nonorthogonal_correction=False))
    print("pcm, base 3 and 6:", good, "uncorrected", broken)
    assert good[1] < 0.33 * good[0] and good[1] < 120.0
    assert broken[1] > 0.9 * broken[0]


@pytest.mark.parametrize("nz, axial", [(0, False), (3, False), (3, True)])
def test_neighbours_differ_by_one_level(nz, axial, monkeypatch):
    reactor = _lattice(3, nz).build()
    where = np.zeros(reactor.grid.shape, bool)
    middle = tuple(np.argwhere(reactor.active)[int(reactor.active.sum()) // 2])
    where[middle] = True
    mesh = reactor.refine(where, levels=3, axial=axial)
    assert mesh.level.max() == 3 and _worst_jump(mesh) == 1
    volume = np.bincount(mesh.parent, mesh.mesh.area, minlength=where.size)
    np.testing.assert_allclose(volume[reactor.active.reshape(-1)], reactor.grid.cell_volume,
                               rtol=1e-10)
    monkeypatch.setattr(lr, "graded_triangle_levels",
                        lambda sel, levels, active: np.where(sel & active, levels, 0))
    assert _worst_jump(reactor.refine(where, levels=3, axial=axial)) == 3


def test_the_boundary_laws_carry_over():
    """Reflective bottom, albedo top, zero-flux edge. Broken (the edge law on
    the ends too): k far off. A periodic lattice raises."""
    lat = _lattice(2, 3)
    reactor = lat.build().set_boundary("zero-flux", z=("reflective", 0.2))
    mesh = reactor.refine(levels=0)
    k = reactor.steady(**TIGHT).k_eff
    assert mesh.steady(**TIGHT).k_eff == pytest.approx(k, rel=1e-9)
    assert abs(mesh.set_boundary("zero-flux").steady(**TIGHT).k_eff / k - 1) > 1e-2
    with pytest.raises(ValueError, match="periodic"):
        reactor.set_boundary(z="periodic").refine()


def test_a_plain_reactor_and_its_transient():
    """No raster, no void: TriReactor.refine on a bare TriGrid, steady and
    transient, against the same composition on the finer grid."""
    kinetics = Kinetics(velocities=[1e7, 2e5], beta=[0.0065], decay=[0.08],
                        chi_delayed=[1.0, 0.0])
    hot = FUEL.replace(nu_sigma_f=np.asarray(FUEL.nu_sigma_f) * 1.003)

    def reactor(n):
        maps = np.ones((n, n, 2), int)
        maps[: n // 2, : n // 2] = 0
        return TriReactor(TriGrid((n, n, 2), 48.0 / n), [FUEL, WATER], maps, kinetics=kinetics)
    run = dict(materials_at=lambda t: {"fuel": hot} if t > 0 else {}, device="cpu",
               tol_step=1e-9, steady_kwargs=dict(tol_k=1e-11, tol_source=1e-10))
    mesh = reactor(8).refine(levels=1)
    assert mesh.steady(**TIGHT).k_eff == pytest.approx(reactor(16).steady(**TIGHT).k_eff, rel=1e-9)
    power = [r.transient(0.03, 0.01, **run).power for r in (mesh, reactor(16))]
    assert power[1][-1] > 1.1
    np.testing.assert_allclose(power[0], power[1], rtol=1e-7)


def test_selections_and_refusals():
    lat = _lattice(3, 2)
    reactor = lat.build()
    cap = reactor.refine("cap")
    assert set(np.unique(cap.level)) == {0, 1}
    by_height = reactor.refine(lambda c: c[2] > 10.0)
    np.testing.assert_array_equal(by_height.parent, cap.parent)
    drum = lat.refine_mesh("b4c")                       # volume-mixed cells only
    assert 0 < np.count_nonzero(drum.level) < np.count_nonzero(lat.refine_mesh().level)
    with pytest.raises(ValueError, match="needs a drum"):
        HexLattice(12.0).set_disk(1, FUEL).refine_mesh()
    with pytest.raises(ValueError, match="selects no cells"):
        reactor.refine(~reactor.active)                    # only void cells
    with pytest.raises(ValueError, match="layers"):
        _lattice(3).refine_mesh(axial=True)
