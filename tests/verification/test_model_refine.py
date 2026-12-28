"""Model.refine: a Cartesian model with some cells split, on hanging nodes.

Identities: levels=0 is the structured solve, and splitting every cell is the
structured solve on the finer grid (k, fluxes, adjoint, transient). Across a
hanging interface: second order against an analytic k, and a closed particle
balance. Broken on purpose: the non-orthogonal correction off (order lost),
one boundary law for all sides, the volume mix dropped, no grading.
"""

import numpy as np
import pytest

from garnet import Grid, Kinetics, Material, MeshModel, Model
from garnet import local_refinement as lr

FUEL = Material(name="fuel", diffusion=[1.3, 0.4], sigma_a=[0.01, 0.08],
                nu_sigma_f=[0.006, 0.13], sigma_s=[[0.0, 0.02], [0.0, 0.0]], chi=[1.0, 0.0])
WATER = Material(name="water", diffusion=[1.5, 0.3], sigma_a=[5e-4, 0.02],
                 nu_sigma_f=[0.0, 0.0], sigma_s=[[0.0, 0.04], [0.0, 0.0]], chi=[1.0, 0.0])
TIGHT = dict(device="cpu", tol_k=1e-11, tol_source=1e-10)


def _core(n, nz=0):
    """Quarter core of 40 cm: a different law on each side."""
    model = Model((40.0, 40.0) + ((30.0,) if nz else ()), (n, n) + ((nz,) if nz else ()))
    model.fill(WATER).add_box(FUEL, x=(0, 20), y=(0, 20))
    return model.set_boundary(x=("reflective", "vacuum"), y=(0.0, "zero-flux"),
                              **(dict(z=("reflective", 0.3)) if nz else {}))


def _same(mesh, structured, order=None):
    """k (relative) and flux shape (to the maximum) differences."""
    a, b = (np.asarray(r.flux_numpy).reshape(r.flux_numpy.shape[0], -1)
            for r in (mesh, structured))
    if order is not None:
        a = a[:, order]
    a, b = a / a.sum(), b / b.sum()
    return abs(mesh.k_eff / structured.k_eff - 1), np.max(np.abs(a - b)) / b.max()


def _to_fine(model, fine_cells, size):
    """Mesh cell at each cell of the structured fine grid, C order."""
    index = np.floor(model.mesh.centroid / (np.array(size) / fine_cells)).astype(int)
    return np.argsort(np.ravel_multi_index(index.T, fine_cells))


@pytest.mark.parametrize("nz", [0, 4])
@pytest.mark.parametrize("adjoint", [False, True])
def test_levels_0_is_the_structured_solve(nz, adjoint):
    model = _core(8, nz)
    mesh = model.refine(levels=0)
    assert isinstance(mesh, MeshModel) and mesh.mesh.n_cells == 64 * max(nz, 1)
    dk, df = _same(mesh.steady(adjoint=adjoint, **TIGHT), model.steady(adjoint=adjoint, **TIGHT))
    assert dk < 1e-9 and df < 1e-7


@pytest.mark.parametrize("nz, axial", [(0, False), (3, False), (3, True)])
def test_splitting_every_cell_is_the_finer_grid(nz, axial):
    mesh = _core(6, nz).refine(levels=1, axial=axial)
    fine = _core(12, nz * (2 if axial else 1))
    size = (40.0, 40.0) + ((30.0,) if nz else ())
    a, b = mesh.steady(**TIGHT), fine.steady(**TIGHT)
    dk, df = _same(a, b, _to_fine(mesh, fine.cells, size))
    assert dk < 1e-9 and df < 1e-7
    assert abs(_core(6, nz).steady(**TIGHT).k_eff / b.k_eff - 1) > 5e-5     # the split matters


def test_each_side_keeps_its_law():
    """Broken (one vacuum law on every side): k moves by far more."""
    model = _core(8)
    k = model.steady(**TIGHT).k_eff
    mesh = model.refine(levels=0)
    assert "zero-flux" in mesh.steady(**TIGHT).summary()
    assert abs(mesh.set_boundary("vacuum").steady(**TIGHT).k_eff / k - 1) > 1e-2


def _bare_square_error(n, correction=True):
    """One group, zero flux on the sides: k = nuSf / (Sa + 2 D (pi / L)^2).
    The refined box is off centre, so no symmetry hides the interface."""
    d, sa, nsf, side = 1.2, 0.03, 0.05, 40.0
    mat = Material(name="m", diffusion=[d], sigma_a=[sa], nu_sigma_f=[nsf],
                   sigma_s=[[0.0]], chi=[1.0])
    model = Model((side, side), (n, n)).fill(mat).set_boundary("zero-flux")
    mesh = model.refine(lambda c: 5 < c[0] < 25 and 10 < c[1] < 30, levels=2)
    assert set(np.unique(mesh.level)) == {0, 1, 2}
    r = mesh.steady(solver_kwargs=dict(nonorthogonal_correction=correction), **TIGHT)
    x, y = (np.pi * mesh.mesh.centroid / side).T
    shape, flux = np.sin(x) * np.sin(y), r.flux_numpy.reshape(-1)
    v = mesh.mesh.area
    scale = (v * flux * shape).sum() / (v * shape * shape).sum()
    return (r.k_eff * (sa + 2 * d * (np.pi / side) ** 2) / nsf - 1,
            np.max(np.abs(flux / scale - shape)))


def test_second_order_across_the_hanging_interface():
    """Base grids 8, 16, 32 with a box refined twice. Broken (the mesh solver's
    non-orthogonal correction off): the pointwise flux error stops falling."""
    good = np.abs([_bare_square_error(n) for n in (8, 16, 32)])
    orders = np.log2(good[:-1] / good[1:])
    broken = np.abs([_bare_square_error(n, False) for n in (16, 32)])
    lost = np.log2(broken[0] / broken[1])
    print("k and flux errors", good, "orders", orders, "| uncorrected", broken, lost)
    assert np.all(orders[:, 0] > 1.7) and np.all(orders[:, 1] > 1.4)
    assert lost[1] < 1.2 and broken[1, 1] > 3 * good[2, 1]


@pytest.mark.parametrize("nz", [0, 4])
def test_particle_balance_closes(nz):
    """Production / k = absorption + leakage out of the boundary faces, over
    a mesh with hanging nodes on every kind of interface. (The boundary term
    of one side left out: far off.)"""
    mesh = _core(8, nz).refine("fuel", levels=2, axial=bool(nz))
    r = mesh.steady(keep_solver=True, **TIGHT)
    flux = r.flux_numpy.reshape(2, -1)
    v, cm = mesh.mesh.area, mesh.material_map
    xs = {n: np.array([getattr(m, n) for m in mesh.materials])[cm].T
          for n in ("nu_sigma_f", "sigma_a")}
    made = (v * xs["nu_sigma_f"] * flux).sum() / r.k_eff
    lost = (v * xs["sigma_a"] * flux).sum()
    leak = np.stack([r.solver._b_weight[g] * flux[g][r.solver._b_owner] for g in (0, 1)]).sum(0)
    assert abs(made - lost - leak.sum()) < 1e-7 * made
    top = mesh.mesh.bface_normal[:, 1] > 0.5
    assert leak[top].sum() > 1e-4 * made


def test_local_refinement_pays():
    """The fuel edge refined: closer to the fine grid than the coarse one is,
    with a fraction of the fine grid's cells."""
    fine = _core(32).steady(**TIGHT).k_eff
    edge = _core(8).refine(lambda c: (12 < c[0] < 28 and c[1] < 28)
                           or (12 < c[1] < 28 and c[0] < 28), levels=2)
    assert edge.mesh.n_cells < 0.6 * 32 ** 2
    errors = [abs(k / fine - 1) for k in (edge.steady(**TIGHT).k_eff, _core(8).steady(**TIGHT).k_eff)]
    assert errors[0] < 0.25 * errors[1]


# -------------------------------------------------------------- mesh construction
def _worst_jump(mesh):
    return max(abs(int(mesh.level[f[0]]) - int(mesh.level[f[1]])) for f in mesh.mesh.faces)


@pytest.mark.parametrize("nz, axial", [(0, False), (5, False), (5, True)])
def test_neighbours_differ_by_one_level(nz, axial, monkeypatch):
    model = Model((9.0, 9.0) + ((5.0,) if nz else ()), (9, 9) + ((nz,) if nz else ())).fill(FUEL)
    where = np.zeros(model.cells, bool)
    where[(4, 4) + ((2,) if nz else ())] = True
    mesh = model.refine(where, levels=3, axial=axial)
    assert mesh.level.max() == 3 and _worst_jump(mesh) == 1
    assert mesh.mesh.area.sum() == pytest.approx(81.0 * (5.0 if nz else 1.0), rel=1e-12)
    np.testing.assert_allclose(np.bincount(mesh.parent, mesh.mesh.area), 1.0, rtol=1e-12)
    monkeypatch.setattr(lr, "graded_levels", lambda sel, levels: np.where(sel, levels, 0))
    assert _worst_jump(model.refine(where, levels=3, axial=axial)) == 3


def test_the_ways_to_select_cells():
    model = _core(8, 2)
    by_name = model.refine("fuel")
    plane = np.zeros((8, 8), bool)
    plane[:4, :4] = True
    for where in (["fuel"], plane, np.repeat(plane[..., None], 2, 2),
                  lambda c: c[0] < 20 and c[1] < 20):
        np.testing.assert_array_equal(model.refine(where).parent, by_name.parent)
    assert by_name.mesh.n_cells == 2 * (16 * 4 + 48)
    for where, message in ((np.zeros((8, 8), bool), "selects no cells"), ("fule", "no material"),
                           (np.ones((4, 4), bool), "shape"), (np.ones((8, 8)), "boolean")):
        with pytest.raises(ValueError, match=message):
            model.refine(where)
    for levels in (-1, 1.5, True, 9):
        with pytest.raises(ValueError, match="levels"):
            model.refine(levels=levels)
    with pytest.raises(ValueError, match="2-D or 3-D"):
        Model(10.0, 5).fill(FUEL).refine()
    with pytest.raises(ValueError, match="layers"):
        _core(4).refine(axial=True)
    with pytest.raises(ValueError, match="fill"):
        Model((1.0, 1.0), (2, 2)).refine()


def test_the_cylindrical_model_refuses():
    from garnet import CylindricalModel
    with pytest.raises(NotImplementedError, match="CylindricalModel"):
        CylindricalModel(10.0, 10.0, (4, 4)).fill(FUEL).refine()


# --------------------------------------------------- what carries over
def _mixed(n):
    grid = Grid(shape=(n, n, 1), size=(20.0, 20.0, 1.0))
    x = (np.arange(n) + 0.5) * 20.0 / n
    # composition constant over the 5 cm squares of the 4 x 4 grid
    i = np.minimum((x // 5).astype(int), 3)
    weight = (np.arange(16).reshape(4, 4) / 20.0)[np.ix_(i, i)][..., None]
    return Model.from_grid(grid, [FUEL, WATER], np.zeros(grid.shape, int), bc="vacuum",
                           mix_material=np.where(weight > 0, 1, -1), mix_weight=weight)


def test_the_volume_mix_carries_over():
    mesh = _mixed(4).refine(levels=1)
    fine = _mixed(8).steady(**TIGHT)
    dk, df = _same(mesh.steady(**TIGHT), fine, _to_fine(mesh, (8, 8), (20.0, 20.0)))
    assert dk < 1e-9 and df < 1e-7
    mesh._mix_material = mesh._mix_weight = None                  # broken: dropped
    assert abs(mesh.steady(**TIGHT).k_eff / fine.k_eff - 1) > 1e-2
    # mixed cells are found under the partner's name; the pure cell is not
    assert np.count_nonzero(_mixed(4).refine("water").level == 0) == 1


def test_the_transient_is_the_finer_grids():
    """Kinetics and the per-side laws reach MeshModel.transient."""
    hot = FUEL.replace(nu_sigma_f=np.asarray(FUEL.nu_sigma_f) * 1.003)
    kinetics = Kinetics(velocities=[1e7, 2e5], beta=[0.0065], decay=[0.08],
                        chi_delayed=[1.0, 0.0])
    run = dict(materials_at=lambda t: {"fuel": hot} if t > 0 else {}, device="cpu",
               tol_step=1e-9, steady_kwargs=dict(tol_k=1e-11, tol_source=1e-10))
    mesh = _core(6).set_kinetics(kinetics).refine(levels=1).transient(0.05, 0.01, **run)
    fine = _core(12).set_kinetics(kinetics).transient(0.05, 0.01, **run)
    assert fine.power[-1] > 1.2
    np.testing.assert_allclose(mesh.power, fine.power, rtol=1e-7)


def test_the_result_is_independent_of_the_model():
    model = _core(4)
    mesh = model.refine("fuel")
    before = mesh.material_map
    model.add_box(WATER, x=(0, 40), y=(0, 40))
    np.testing.assert_array_equal(mesh.material_map, before)
    mesh.add_box(WATER, x=(0, 5), y=(0, 5))                       # finer than the coarse cells
    assert np.count_nonzero(mesh.material_map != before) == 1
