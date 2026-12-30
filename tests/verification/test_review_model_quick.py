"""Review fixes of 2026-12-15 in the model builders (garnet/model.py).

Each test fails without its fix (the break and the failure are in each docstring):

* a quasi-static transient with method "sp3", "sdp1" or "sn" was labelled
  "diffusion", the result and its steady state, although k0 is that
  method's eigenvalue;
* a quasi-static transient given a list of step widths raised a TypeError
  (float() of the list, for the default shape_dt) instead of refusing the
  non-scalar dt;
* CylindricalModel.add_box kept the volume mix in the cells it painted;
* TriReactor did not validate bc and mask_bc (nor HexLattice.extrude its
  boundary), and silently replaced an in-plane bc by mask_bc, which every
  exposed in-plane face takes: bc="reflective" solved a vacuum lattice. Such
  a bc now raises; the default, HexLattice builds, set_boundary,
  with_materials and HpmrProblem.to_model (same k as before) do not;
* the SP_N/SDP_N and S_N steppers refused TimeControl(startup="uniform"),
  the default start-up, which the diffusion stepper takes;
* Model.set_kinetics before fill() skipped the group check;
* MeshModel.steady read "rocm" or "hip" in the method's place as a method.

CPU only, small problems.
"""

import numpy as np
import pytest

from garnet import (PWR_TWO_GROUP, SN, Grid, HexLattice, Kinetics, Material, Model, QuasiStatic,
                    TimeControl, TriReactor, assemble_mesh)
from garnet.benchmarks.hpmr import build_hpmr2d, build_hpmr3d
from garnet.model import CylindricalModel, MeshModel
from garnet.tri import TriDiffusionEigenSolver, TriGrid

TOL = dict(tol_k=1e-10, tol_source=1e-9)
FUEL = Material(name="fuel", diffusion=[1.4, 0.4], sigma_a=[0.010, 0.08],
                nu_sigma_f=[0.007, 0.135], chi=[0.97, 0.03],
                sigma_s=[[0.0, 0.018], [0.0005, 0.0]])
REFL = Material(name="refl", diffusion=[1.2, 0.2], sigma_a=[0.001, 0.02],
                nu_sigma_f=[0.0, 0.0], sigma_s=[[0.0, 0.03], [0.0, 0.0]])
ABS = Material(name="abs", diffusion=[1.0, 0.3], sigma_a=[0.05, 0.5],
               nu_sigma_f=[0.0, 0.0], sigma_s=[[0.0, 0.01], [0.0, 0.0]])
HOT = {"fuel": FUEL.replace(name="hot", sigma_a=[0.010, 0.0795])}
KIN = Kinetics(velocities=[1e7, 3e5], beta=[0.0065], decay=[0.08])
SN_QUAD = SN(n_polar=2, n_azi=4)


def _xz_core():
    """Two-group fuel corner in a reflector, x-z, reflective at x = z = 0."""
    grid = Grid(shape=(6, 1, 6), size=(40.0, 1.0, 40.0))
    cells = np.ones(grid.shape, dtype=np.int64)
    cells[:4, :, :4] = 0
    return Model.from_grid(grid, [FUEL, REFL], cells, kinetics=KIN,
                           bc=[("reflective", "vacuum"), "reflective", ("reflective", "vacuum")])


def _xy_core():
    """The same materials on a 2-D x-y core (Cartesian S_N is 2-D), vacuum."""
    grid = Grid(shape=(6, 6, 1), size=(12.0, 12.0, 1.0))
    cells = np.zeros(grid.shape, dtype=np.int64)
    cells[:2] = 1
    cells[:, :2] = 1
    return Model.from_grid(grid, [FUEL, REFL], cells, bc="vacuum", kinetics=KIN)


# ------------------------------------------------------ quasi-static method
@pytest.mark.parametrize("method", ["sp3", "sdp1", "sn"])
def test_quasistatic_result_carries_its_method(method):
    """k0 is the method's own eigenvalue (its steady solve to 1e-9; diffusion
    differs by 4.4e-3 for sp3 and sdp1 and by 0.021 for sn), and the result
    and its steady state say so; an S_N steady state has its sweeps and engine
    result, as in a full S_N transient. Breaks checked on 2026-12-15: without
    method= in _neutron_quasistatic (the old code) every case fails with
    'diffusion' == method; with method= but S_N adapted twice (the guard in
    TransientModelResult dropped), the sn case fails with AttributeError:
    'types.SimpleNamespace' object has no attribute 'n_sweeps'."""
    model, kw = (_xy_core(), dict(transport=SN_QUAD)) if method == "sn" else (_xz_core(), {})
    result = model.transient(0.01, 0.005, method=method, device="cpu",
                             time=TimeControl(quasistatic=QuasiStatic(shape_dt=0.01)),
                             steady_kwargs=TOL, **kw)
    steady = model.steady(method, device="cpu", **TOL, **kw)
    assert result.quasistatic
    assert result.method == method and result.steady.method == method
    assert result.k0 == pytest.approx(steady.k_eff, abs=1e-9)
    assert abs(result.k0 - model.steady(device="cpu", **TOL).k_eff) > 1e-3
    if method == "sn":
        assert result.steady.sweeps > 0
        assert type(result.steady.raw).__name__ == "SNResult"


def test_quasistatic_refuses_a_list_of_widths():
    """Breaks checked on 2026-12-15: with the scalar check after the default
    shape_dt (the old order), the default case fails with TypeError: float()
    argument must be a string or a real number, not 'list'."""
    model = _xz_core()
    for qs in (QuasiStatic(), QuasiStatic(shape_dt=0.01)):
        with pytest.raises(ValueError, match="one fixed dt"):
            model.transient(0.01, [0.005, 0.005], device="cpu",
                            time=TimeControl(quasistatic=qs))


# ------------------------------------------------------ cylindrical painting
def test_cylindrical_painted_cells_are_pure():
    """A volume mix everywhere (from_grid), then the inner ring painted: the
    painted cells lose the mix, as Model.add_box's do, the others keep it,
    and k is the k of the model given those maps directly, bit for bit.
    Breaks checked on 2026-12-15: without the reset (the old add_box) the
    painted ring keeps mix 1 / weight 0.5, failing the map check; its k,
    0.104780 against 0.101525, is 30,596 pcm off."""
    grid = Grid((4, 1, 4), (8.0, 1.0, 8.0), geometry="cylindrical")
    model = Model.from_grid(grid, [FUEL, REFL], np.zeros(grid.shape, dtype=np.int64),
                            bc="vacuum", mix_material=np.ones(grid.shape, dtype=np.int64),
                            mix_weight=np.full(grid.shape, 0.5))
    assert isinstance(model, CylindricalModel)
    model.add_box(ABS, r=(0.0, 2.0))
    ring = np.zeros(grid.shape, dtype=bool)
    ring[0] = True                                 # the r-centre 1 cm cells
    mix, weight = np.where(ring, -1, 1), np.where(ring, 0.0, 0.5)
    np.testing.assert_array_equal(model.mix_material, mix.reshape(model.cells))
    np.testing.assert_array_equal(model.mix_weight, weight.reshape(model.cells))
    direct = Model.from_grid(grid, [FUEL, REFL, ABS], np.where(ring, 2, 0), bc="vacuum",
                             mix_material=mix, mix_weight=weight)
    assert model.steady(device="cpu", **TOL).k_eff == direct.steady(device="cpu", **TOL).k_eff


# ------------------------------------------------------ TriReactor boundaries
ONE_GROUP = Material(name="m", diffusion=[1.0], sigma_a=[0.08], nu_sigma_f=[0.1])
K_INF = 1.25                                       # 0.1 / 0.08
SHAPE = (6, 6, 2)


def _tri(**kw):
    """A homogeneous one-group 6 x 6 rhombus lattice, every cell active."""
    return TriReactor(TriGrid(shape=SHAPE, side=2.0), [ONE_GROUP],
                      np.zeros(SHAPE, dtype=np.int64), **kw)


@pytest.mark.parametrize("kw", [dict(bc="reflective"), dict(bc="zero-flux"),
                                dict(bc=("periodic", "reflective", "vacuum")),
                                dict(bc="vacuum", mask_bc="reflective")])
def test_an_in_plane_bc_the_core_edge_overrides_raises(kw):
    """Every exposed in-plane face takes mask_bc, the lattice edge included,
    so an in-plane bc that differs would be ignored. Breaks checked on
    2026-12-15: with the old constructor (bc stored unchecked) every case
    fails with DID NOT RAISE; bc="reflective" then solves the vacuum lattice,
    k = 0.580111, for its k_inf of 1.25."""
    with pytest.raises(ValueError, match="takes the core-edge law mask_bc"):
        _tri(**kw)


def test_in_plane_bc_agreeing_with_the_core_edge_and_the_default():
    """The default (in-plane faces on mask_bc, z reflective), an in-plane bc
    equal to mask_bc by name or albedo, and a periodic wrap all construct;
    the in-plane law is mask_bc's: vacuum 0.580111, reflective k_inf.
    Breaks checked on 2026-12-15: the default stored as the old 'reflective'
    fails the bc check ('reflective' != ('vacuum', 'vacuum', 'reflective'))."""
    default = _tri()
    assert default.bc == ("vacuum", "vacuum", "reflective") and default.mask_bc == "vacuum"
    k_vacuum = default.steady(device="cpu", **TOL).k_eff
    assert k_vacuum == pytest.approx(0.580111, abs=1e-6)
    for kw in (dict(bc="vacuum"), dict(bc=0.5), dict(bc=("vacuum", "vacuum", "zero-flux"))):
        assert _tri(**kw).steady(device="cpu", **TOL).k_eff == k_vacuum
    for kw in (dict(mask_bc="reflective"), dict(bc="reflective", mask_bc="reflective"),
               dict(bc=("periodic", "periodic", "vacuum"))):
        assert _tri(**kw).steady(device="cpu", **TOL).k_eff == pytest.approx(K_INF, abs=1e-8)


@pytest.mark.parametrize("make, match", [
    (lambda: _tri(bc="garbage"), "invalid TriReactor bc"),
    (lambda: _tri(bc=("vacuum", "vacuum", ("periodic", "vacuum"))), "both z faces"),
    (lambda: _tri(mask_bc="nonsense"), "invalid TriReactor core-edge boundary"),
    (lambda: _tri(bc="periodic", mask_bc="periodic"), "invalid TriReactor core-edge boundary"),
    (lambda: HexLattice(10.0, 2).set_site((0, 0), ONE_GROUP).extrude(10.0, 2,
                                                                     boundary="garbage"),
     "invalid HexLattice axial boundary"),
    (lambda: HexLattice(10.0, 2).set_site((0, 0), ONE_GROUP).extrude(
        10.0, 2, boundary=("periodic", "vacuum")), "invalid HexLattice axial boundary"),
])
def test_boundaries_are_validated_where_given(make, match):
    """Breaks checked on 2026-12-15: with the old constructor every TriReactor
    case fails with DID NOT RAISE (they raised at the first solve, or for
    mask_bc="periodic" with S_N's "vacuum core edge only"); without the check
    in extrude both HexLattice cases fail with DID NOT RAISE (build() too;
    'garbage' raised at steady())."""
    with pytest.raises(ValueError, match=match):
        make()


def test_hex_lattice_builds_keep_their_physics():
    """A 2-D and an extruded build (a (bottom, top) axial pair) construct, with
    bc's in-plane entries on the lattice edge law, and solve bit for bit as
    the hand-built solver with the former placeholder bc ("reflective"
    in-plane), which the active mask never applied. Breaks checked on
    2026-12-15: with the 3-D placeholder restored in build() the extruded
    build raises "gives in-plane faces 'reflective'"."""
    lattice = HexLattice(pitch=10.0, refine=2).set_disk(1, PWR_TWO_GROUP)
    for z, placeholder in ((None, "reflective"),
                           (("reflective", "vacuum"),
                            ("reflective", "reflective", ("reflective", "vacuum")))):
        if z is not None:
            lattice.extrude(40.0, 3, boundary=z)
        reactor = lattice.build()
        assert reactor.bc[:2] == ("vacuum", "vacuum") and reactor.mask_bc == "vacuum"
        raw = TriDiffusionEigenSolver(reactor.grid, reactor.materials, reactor.material_map,
                                      active=reactor.active, mask_bc="vacuum", bc=placeholder,
                                      device="cpu").solve(**TOL)
        assert reactor.steady(device="cpu", **TOL).k_eff == raw.k_eff


def test_hpmr_to_model_keeps_its_k():
    """HpmrProblem.bc holds the z faces only ("reflective", the 2-D default;
    ("reflective", "reflective", "vacuum") in 3-D), and to_model() passed it
    as the reactor's whole bc, which the in-plane check refuses. It now
    passes the z faces with mask_bc in-plane, and k is the k of before: the
    HEAD TriReactor on the same fields gave 1.0039478732475815 (2-D, refine
    1, polar; refine 1 "raster" is refused by the builder) and
    0.9953267841449873 (3-D, nz 10), the hand-built solver with the former
    bc bit for bit (the core's geometry of then, "former"). Breaks checked on 2026-12-15: with the old to_model both
    cases raise "gives in-plane faces 'reflective'"."""
    for p, before in ((build_hpmr2d(refine=1, absorber="polar", geometry="former"), 1.0039478732475815),
                      (build_hpmr3d(refine=1, nz=10, absorber="polar", geometry="former"),
                       0.9953267841449873)):
        k = p.to_model().steady(device="cpu", **TOL).k_eff
        raw = TriDiffusionEigenSolver(p.grid, p.materials, p.material_map, active=p.active,
                                      mask_bc=p.mask_bc, bc=p.bc, mix_material=p.mix_material,
                                      mix_weight=p.mix_weight, device="cpu").solve(**TOL)
        assert k == raw.k_eff
        assert k == pytest.approx(before, abs=1e-9)


def test_set_boundary_keeps_bc_on_the_core_edge():
    """set_boundary moves bc's in-plane entries with mask_bc (a prism's z
    faces and a periodic axis kept), so with_materials and a TriReactor built
    from (bc, mask_bc) construct. Breaks checked on 2026-12-15: without that
    (bc left as given) with_materials raises "gives in-plane faces 'vacuum'"."""
    reactor = _tri(bc="vacuum").set_boundary("reflective")
    copied = reactor.with_materials([ONE_GROUP.replace(name="m2")])
    rebuilt = TriReactor(reactor.grid, reactor.materials, reactor.material_map,
                         active=reactor.active, bc=reactor.bc, mask_bc=reactor.mask_bc)
    assert reactor.bc == ("reflective", "reflective", "vacuum")
    for model in (copied, rebuilt):
        assert model.steady(device="cpu", **TOL).k_eff == pytest.approx(K_INF, abs=1e-8)
    prism = TriReactor(TriGrid(shape=(4, 4, 2, 3), side=2.0, height=6.0), [ONE_GROUP],
                       np.zeros((4, 4, 2, 3), dtype=np.int64))
    prism.set_boundary(z=("reflective", "vacuum")).set_boundary("zero-flux")
    assert prism.bc == ("zero-flux", "zero-flux", ("reflective", "vacuum"))
    torus = _tri(bc=("periodic", "periodic", "vacuum")).set_boundary(0.3)
    assert torus.bc == ("periodic", "periodic", "vacuum") and torus.mask_bc == 0.3
    torus.with_materials([ONE_GROUP])


# ------------------------------------------------------ stepper start-up
@pytest.mark.parametrize("method", ["sp3", "sdp1", "sn"])
def test_transport_stepper_takes_the_uniform_startup(method):
    """startup="uniform" is TimeControl's default: the stepper given it is
    the stepper without it, bit for bit, across a step insertion; a graded
    start-up is still refused. Breaks checked on 2026-12-15: without the
    uniform start-up dropped (the old code) every case fails with ValueError:
    ['bdf_startup'] belong to transient()."""
    model, kw = (_xy_core(), dict(transport=SN_QUAD)) if method == "sn" else (_xz_core(), {})

    def march(time):
        stepper = model.stepper(0.01, 0.005, device="cpu", method=method, time=time,
                                materials_at=lambda t: HOT if t > 0 else {},
                                steady_kwargs=TOL, tol_step=1e-8, **kw)
        stepper.advance(0.005)
        stepper.advance(0.005)
        return np.asarray(stepper.result().power)

    uniform = march(TimeControl(scheme="bdf2", startup="uniform"))
    np.testing.assert_array_equal(uniform, march(TimeControl(scheme="bdf2")))
    assert uniform[-1] > 1.3                       # the insertion moved the power
    with pytest.raises(ValueError, match="stepper.restart"):
        model.stepper(0.01, 0.005, device="cpu", method=method,
                      time=TimeControl(scheme="bdf3", startup="graded"), **kw)


# ------------------------------------------------------ kinetics before fill
def test_kinetics_before_fill_is_checked_at_fill():
    """Breaks checked on 2026-12-15: without the check in fill (the old code)
    the one-group kinetics ride on the two-group core (DID NOT RAISE); only
    transient() refused them."""
    one_group = Kinetics(velocities=[2.2e5], beta=[0.0065], decay=[0.08])
    for model in (Model(size=(10.0,), cells=(4,)),
                  CylindricalModel(radius=10.0, height=10.0, cells=(2, 2))):
        model.set_kinetics(one_group)
        with pytest.raises(ValueError, match="2 velocities per row"):
            model.fill(FUEL)
        assert model.materials == []               # the refused fill changed nothing
    model = Model(size=(10.0,), cells=(4,)).set_kinetics(KIN).fill(FUEL).add_box(REFL, x=(0, 5))
    assert model.kinetics is KIN and model.n_groups == 2


# ------------------------------------------------------ device names
@pytest.mark.parametrize("device", ["rocm", "hip", "ROCm", "cuda", "gpu", "cpu", "auto"])
def test_mesh_model_refuses_a_device_in_the_method_place(device):
    """Every device name of garnet.backend.get_backend. Breaks checked on
    2026-12-15: with the old names (no "rocm", "hip") the three ROCm cases
    fail with ValueError: MeshModel supports method='diffusion' only, got
    'rocm'."""
    mesh = assemble_mesh([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]],
                         [(0, 1, 2), (1, 3, 2)], [1, 1])
    with pytest.raises(TypeError, match="takes the method first"):
        MeshModel(mesh).fill(FUEL).steady(device)
