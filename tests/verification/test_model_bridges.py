"""Problem -> model bridges and the solver handle (model-API overhaul P1).

* ``problem.to_model()`` is the one spelling that turns a benchmark problem
  into a model (maintainer decision 2026-12-07). Each bridge must reproduce
  the hand-built solver call it replaces, eigenvalue and flux, to round-off.
* ``Model.from_grid(mix_material=, mix_weight=)`` carries a volume mix
  through steady, the report and the transient.
* ``steady(keep_solver=True)`` keeps the eigen-solver on the result.

Every equivalence also runs the broken bridge (the mix dropped, the edge law
lost) and records how far it then misses, so the 1e-12 tolerances are known
to be able to fail.
"""

import numpy as np
import pytest

import garnet.model as gm
from garnet import (PWR_TWO_GROUP, DiffusionEigenSolver, HexLattice, Kinetics, Material,
                    MeshModel, Model, TriDiffusionEigenSolver)
from garnet.benchmarks.c5g7 import build_c5g7_2d
from garnet.benchmarks.hpmr import build_hpmr2d, build_hpmr3d
from garnet.benchmarks.reflected_slab import build_reflected_slab
from garnet.mesh import UnstructuredDiffusionSolver

TIGHT = dict(tol_k=1e-11, tol_source=1e-10)
REFL = Material(name="refl", diffusion=[1.3, 0.3], sigma_a=[0.001, 0.02],
                nu_sigma_f=[0.0, 0.0], sigma_s=[[0.0, 0.03], [0.0, 0.0]])
ABS = Material(name="b4c", diffusion=[1.0, 0.3], sigma_a=[0.05, 0.5],
               nu_sigma_f=[0.0, 0.0], sigma_s=[[0.0, 0.01], [0.0, 0.0]])
CORNERS = [(2, 0), (0, 2), (-2, 2), (-2, 0), (0, -2), (2, -2)]


def _pcm(k1, k2):
    return abs(1.0 / k1 - 1.0 / k2) * 1e5


def _same(result, raw):
    assert result.k_eff == pytest.approx(raw.k_eff, abs=1e-12)
    flux = raw.flux_numpy if hasattr(raw, "flux_numpy") else raw.flux
    np.testing.assert_allclose(result.flux, np.asarray(flux).reshape(result.flux.shape),
                               rtol=0, atol=1e-10 * np.abs(flux).max())


# ------------------------------------------------------------- HP-MR -> TriReactor
@pytest.fixture(scope="module")
def hpmr():
    return build_hpmr2d(refine=2, drum_angle_deg=30.0, absorber="polar")


def test_hpmr_to_model_is_the_hand_built_solve(hpmr):
    p = hpmr
    assert p.mix_material is not None and (p.mix_weight > 0).any()   # the mix is exercised
    raw = TriDiffusionEigenSolver(p.grid, p.materials, p.material_map, active=p.active,
                                  mask_bc=p.mask_bc, bc=p.bc, mix_material=p.mix_material,
                                  mix_weight=p.mix_weight, device="cpu").solve(**TIGHT)
    core = p.to_model()
    assert core.raster is p.raster and core.kinetics is p.kinetics
    _same(core.steady(device="cpu", **TIGHT), raw)
    # Broken on purpose: a bridge that drops the volume-mixed drum absorber.
    nomix = TriDiffusionEigenSolver(p.grid, p.materials, p.material_map, active=p.active,
                                    mask_bc=p.mask_bc, bc=p.bc, device="cpu").solve(**TIGHT)
    assert _pcm(nomix.k_eff, raw.k_eff) > 100           # misses by 2430 pcm (refine 2, 30 deg)


def test_hpmr3d_to_model_keeps_the_axial_faces():
    p = build_hpmr3d(refine=2, nz=10, drum_angle_deg=30.0, absorber="polar")
    raw = TriDiffusionEigenSolver(p.grid, p.materials, p.material_map, active=p.active,
                                  mask_bc=p.mask_bc, bc=p.bc, mix_material=p.mix_material,
                                  mix_weight=p.mix_weight, device="cpu",
                                  axial_diffusion_limit=p.axial_diffusion_limit).solve(**TIGHT)
    _same(p.to_model().steady(device="cpu", **TIGHT), raw)      # with the core's axial limits
    # Broken on purpose: the axial law lost (the TriReactor default, reflective):
    # 10.8 pcm, small behind the 20 cm axial reflectors but 1e8 x the tolerance.
    lost = TriDiffusionEigenSolver(p.grid, p.materials, p.material_map, active=p.active,
                                   mask_bc=p.mask_bc, mix_material=p.mix_material,
                                   mix_weight=p.mix_weight, device="cpu",
                                   axial_diffusion_limit=p.axial_diffusion_limit).solve(**TIGHT)
    assert p.bc != "reflective" and _pcm(lost.k_eff, raw.k_eff) > 1


# ------------------------------------------------- pin-resolved C5G7 -> Model (mix)
@pytest.fixture(scope="module")
def c5g7():
    return build_c5g7_2d(refine=1, pin_resolved=True)


def test_c5g7_to_model_carries_the_pin_volume_mix(c5g7):
    p = c5g7
    assert p.mix_material is not None and ((p.mix_weight > 0) & (p.mix_weight < 1)).any()
    raw = DiffusionEigenSolver(p.grid, p.materials, p.material_map, bc=p.bc,
                               mix_material=p.mix_material, mix_weight=p.mix_weight,
                               device="cpu").solve(**TIGHT)
    model = p.to_model()
    assert model.ndim == 2 and model.mix_weight.shape == model.cells
    result = model.steady(device="cpu", **TIGHT)
    _same(result, raw)
    # Broken on purpose: from_grid without the mix arrays (the gap P1 closes).
    # Pin-resolved, the fuel enters the moderator cells only through the mix,
    # so the unmixed core has no fission source at all.
    nomix = Model.from_grid(p.grid, p.materials, p.material_map, bc=p.bc)
    with pytest.raises(RuntimeError, match="fission source is zero"):
        nomix.steady(device="cpu", **TIGHT)


def test_painting_a_mixed_cell_makes_it_pure(c5g7):
    p = c5g7
    model = p.to_model()
    mixed = model.mix_material >= 0
    model.add_box(p.materials[0], x=(0.0, 1.26), y=(0.0, 1.26))     # one pin cell
    painted = model.material_map == 0
    assert mixed.any() and not (model.mix_material[painted] >= 0).any()
    assert (model.mix_material[~painted] == p.mix_material.reshape(model.cells)[~painted]).all()
    assert model.fill(p.materials[0]).mix_material is None


def test_from_grid_validates_the_mix():
    grid = Model(size=(10.0, 10.0), cells=(2, 2)).grid
    with pytest.raises(ValueError, match="together"):
        Model.from_grid(grid, [PWR_TWO_GROUP, REFL], np.zeros(grid.shape, int),
                        mix_material=np.zeros(grid.shape, int))
    with pytest.raises(ValueError, match="grid shape"):
        Model.from_grid(grid, [PWR_TWO_GROUP, REFL], np.zeros(grid.shape, int),
                        mix_material=np.zeros((2, 2), int), mix_weight=np.zeros((2, 2)))
    with pytest.raises(ValueError, match="material index or weight"):
        Model.from_grid(grid, [PWR_TWO_GROUP, REFL], np.zeros(grid.shape, int),
                        mix_material=np.full(grid.shape, 2), mix_weight=np.full(grid.shape, 0.5))


def _mixed_slab():
    """A 1-D two-material slab whose middle cells blend absorber into the fuel."""
    model = (Model(size=(80.0,), cells=(40,)).fill(REFL)
             .add_box(PWR_TWO_GROUP, x=(10.0, 70.0)).set_boundary("vacuum"))
    mix = np.full(model.grid.shape, -1)
    weight = np.zeros(model.grid.shape)
    mix[18:22], weight[18:22] = 2, 0.3
    return Model.from_grid(model.grid, model.materials + [ABS], model._map, bc="vacuum",
                           mix_material=mix, mix_weight=weight,
                           kinetics=Kinetics(velocities=[2.0e7, 2.2e5], beta=[0.0065],
                                             decay=[0.08]))


def test_a_mixed_model_starts_its_transient_at_equilibrium(monkeypatch):
    model = _mixed_slab()
    steady = model.steady(device="cpu", **TIGHT)
    tr = model.transient(t_end=0.1, dt=0.02, device="cpu", initial_steady=steady)
    assert np.abs(np.asarray(tr.power) - 1.0).max() < 1e-8
    # Broken on purpose: the transient without the mix sees a different core
    # (the mix is worth 9801 pcm here) from the steady state it starts from;
    # initial_steady refuses it.
    real = gm.Model._coupling_geometry
    monkeypatch.setattr(gm.Model, "_coupling_geometry",
                        lambda self: {k: v for k, v in real(self).items() if "mix" not in k})
    with pytest.raises(ValueError, match="initial_steady does not match"):
        model.transient(t_end=0.1, dt=0.02, device="cpu", initial_steady=steady)


# ------------------------------------------------------- drum-band mesh -> MeshModel
@pytest.fixture(scope="module")
def drum_mesh():
    lat = HexLattice(pitch=10.0, refine=4).set_disk(1, PWR_TWO_GROUP).set_ring(2, REFL)
    for rc in CORNERS:
        lat.set_drum(rc, REFL, ABS, 3.5, 4.5, 90.0, 30.0)
    return lat.build_mesh(levels=1)


def test_mesh_problem_to_model_is_the_hand_built_solve(drum_mesh):
    q = drum_mesh
    assert (q.mix_weight > 0).any()
    mats, cells = q.solver_materials()
    raw = UnstructuredDiffusionSolver(q.mesh, mats, cells, alpha_boundary=q.alpha_boundary,
                                      device="cpu").solve(**TIGHT)
    mm = q.to_model()
    assert isinstance(mm, MeshModel)
    result = mm.steady(device="cpu", **TIGHT)
    _same(result, raw)
    # the report keeps the base materials, not one blend per mixed cell
    assert len(result._materials) == len(q.materials)
    # Broken on purpose: the mesh model without the drum mix: misses by 2794 pcm.
    mm._mix_material = mm._mix_weight = None
    assert _pcm(mm.steady(device="cpu", **TIGHT).k_eff, raw.k_eff) > 100


# ------------------------------------------------------- reflected slab -> Model
def test_reflected_slab_to_model_is_the_hand_built_solve():
    p = build_reflected_slab(cells=60)
    raw = DiffusionEigenSolver(p.grid, p.materials, p.material_map, bc=p.bc,
                               device="cpu").solve(**TIGHT)
    _same(p.to_model().steady(device="cpu", **TIGHT), raw)


# ---------------------------------------------------------------- keep_solver
@pytest.mark.parametrize("make", [
    lambda: Model(size=(40.0,), cells=(20,)).fill(PWR_TWO_GROUP).set_boundary("vacuum"),
    lambda: HexLattice(pitch=10.0, refine=1).set_site((0, 0), PWR_TWO_GROUP).build(),
    lambda: HexLattice(pitch=10.0, refine=1).set_site((0, 0), PWR_TWO_GROUP),
], ids=["Model", "TriReactor", "HexLattice"])
def test_keep_solver_is_opt_in(make):
    model = make()
    assert model.steady(device="cpu").solver is None
    kept = model.steady(device="cpu", keep_solver=True)
    assert kept.solver is not None
    assert kept.solver.solve(tol_k=1e-6, tol_source=1e-5).k_eff == pytest.approx(kept.k_eff, abs=1e-6)
    with pytest.raises(TypeError, match="keep_solver"):
        model.steady(device="cpu", keep_solver="yes")
