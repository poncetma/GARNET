"""Streaming between the walls of an empty channel in a diffusion core (garnet.cavity).

Two-group HP-MR at refine 1 with 10 layers unless noted. GPU: GARNET_TEST_DEVICE=gpu.
"""
import os

import numpy as np
import pytest

from garnet import HexLattice, Material, QuasiStatic, TimeControl, TransientSolver, TriDiffusionEigenSolver
from garnet.backend import asnumpy, get_backend
from garnet.benchmarks import hpmr_core, hpmr_problem
from garnet.benchmarks.hpmr import PITCH, cell_sites
from garnet.benchmarks.hpmr_thermal import hpmr_drum_ramp
from garnet.capabilities import Unsupported
from garnet.cavity import StreamingCavity, view_factors
from garnet.tri import TriGrid, TriGroupOperator

DEVICE = os.environ.get("GARNET_TEST_DEVICE", "cpu")
TIGHT = dict(tol_k=1e-10, tol_source=1e-9)


def _hexagon(per_side=1, side=15.0):
    corner = side * np.array([[np.cos(a), np.sin(a)] for a in np.arange(6) * np.pi / 3])
    return np.array([(corner[s] + (corner[(s + 1) % 6] - corner[s]) * i / per_side,
                      corner[s] + (corner[(s + 1) % 6] - corner[s]) * (i + 1) / per_side)
                     for s in range(6) for i in range(per_side)])


def _core(**kw):
    return hpmr_problem(1, 10, 0.0, data="placeholder", **kw)


def _solver(p, **kw):
    options = dict(active=p.active, bc=p.bc, mask_bc=p.mask_bc, mix_material=p.mix_material,
                   mix_weight=p.mix_weight, axial_diffusion_limit=p.axial_diffusion_limit, device=DEVICE)
    return TriDiffusionEigenSolver(p.grid, p.materials, p.material_map, **{**options, **kw})


def test_view_factors_of_a_hexagonal_channel():
    """Infinitely long, a side of a regular hexagon sees its neighbours with 1 - sqrt(3)/2, the opposite side with
    2 - sqrt(3) and the two others with half of what is left. Summed over a tall channel."""
    F = view_factors(_hexagon(), 400, 20.0)
    whole = F[:, :, 0] + 2.0 * F[:, :, 1:].sum(2)
    near, opposite = 1.0 - np.sqrt(3.0) / 2.0, 2.0 - np.sqrt(3.0)
    np.testing.assert_allclose(whole[0], [0.0, near, 0.5 * (1 - 2 * near - opposite), opposite,
                                          0.5 * (1 - 2 * near - opposite), near], atol=1e-7)


def test_the_open_ends_take_what_a_tube_loses():
    """A wall point of a round tube of radius R sees the end at the distance h with (x^2 + 1/2) / sqrt(x^2 + 1) - x,
    x = h / 2R. A hexagon is close to a tube: within 0.008 at every height with R = half its width."""
    layers, height, side = 20, 200.0, 15.44
    dz, R = height / layers, side * np.sqrt(3.0) / 2.0
    F = view_factors(_hexagon(4, side), layers, dz)
    apart = np.abs(np.arange(layers)[:, None] - np.arange(layers))
    stay = F.sum(1)[:, apart].sum(2).mean(0)
    x = (np.arange(layers) + 0.5) * dz / (2 * R)
    end = (x * x + 0.5) / np.sqrt(x * x + 1) - x
    assert np.abs(1.0 - stay - end - end[::-1]).max() < 0.008
    assert 1.0 - stay[0] > 0.3 and 1.0 - stay[layers // 2] < 0.02          # the ends lose, the middle does not


def test_exchange_and_response_are_symmetric_for_any_diffusion_coefficient():
    """The operator must stay symmetric for CG, also when feedback makes D vary along the wall. Control: dropping
    delta / D from the diagonal's side only (rows scaled by it) breaks the symmetry."""
    cavity = _core(central="streaming").cavity
    K = cavity.exchange(1)
    assert np.abs(K - K.T).max() < 1e-15 and K.min() >= 0.0 and K.sum(1).max() < 1.0
    rng = np.random.default_rng(1)
    D = rng.uniform(0.3, 3.0, cavity.index.size)
    Kg, M = cavity._wall(1, D, np)
    B = np.linalg.solve(M.T, np.eye(len(K)) - Kg).T                         # before response() averages B and B.T
    assert np.abs(B - B.T).max() < 1e-12 * np.abs(B).max()
    wrong = (np.eye(len(K)) - Kg) @ np.linalg.inv(2 * (np.eye(len(K)) + Kg)) * D
    assert np.abs(wrong - wrong.T).max() > 1e-2 * np.abs(wrong).max()
    np.testing.assert_allclose(cavity.response(1, D), B, rtol=1e-11, atol=1e-16)


def test_wall_currents_are_the_net_current_of_the_operator():
    p = _core(central="streaming")
    r = _solver(p, cavity=p.cavity).solve(tol_k=1e-7, tol_source=1e-6)
    D = [np.array([m.diffusion[g] for m in p.materials])[p.material_map] for g in range(2)]
    out, back = p.cavity.wall_currents(r.flux, D)
    for g in range(2):
        cells = np.asarray(asnumpy(r.flux[g])).reshape(-1)[p.cavity.index]
        net = p.cavity.response(g, D[g].reshape(-1)[p.cavity.index]) @ cells
        np.testing.assert_allclose((out[g] - back[g]).reshape(-1), net, rtol=1e-9, atol=1e-12 * net.max())
    assert out.min() > 0.0 and back.min() > 0.0
    assert (out - back).sum() > 0.0 and np.all((out - back)[0, :, 0] < 0.0)   # fast neutrons stream to the ends


@pytest.mark.parametrize("walls, boundary", [("mirror", 0.0), ("black", 1.0)])
def test_mirror_and_black_walls_are_the_known_boundary_conditions(walls, boundary, monkeypatch):
    """K = 1 is a closed channel (no current, boundary factor 0), K = 0 a black one (vacuum, factor 1): the existing
    boundary law of an excised region gives the same k. Control: free flight differs from both by more than 500 pcm."""
    p = _core(central="streaming")
    free = _solver(p, cavity=p.cavity).solve(**TIGHT).k_eff
    size = p.cavity.index.size
    monkeypatch.setattr(StreamingCavity, "exchange",
                        lambda self, g=0, xp=np: xp.eye(size) if walls == "mirror" else xp.zeros((size, size)))
    q = _core(central="streaming")
    k = _solver(q, cavity=q.cavity).solve(**TIGHT).k_eff
    factor = np.ones((2, *p.grid.shape))
    factor.reshape(2, -1)[:, p.cavity.index] = boundary
    known = _solver(p, active=p.active & ~p.cavity.mask, bcf=factor).solve(**TIGHT).k_eff
    assert k == pytest.approx(known, abs=1e-9)
    assert abs(free - known) > 5e-3


def test_operator_matrix_adjoint_and_precision():
    """apply() is the assembled matrix, its transpose and, in single precision, itself to 1e-6."""
    p = _core(central="streaming")
    xp = get_backend(DEVICE)
    D = np.array([m.diffusion[0] for m in p.materials])[p.material_map]
    op = TriGroupOperator(xp, p.grid, xp.asarray(D), xp.full(p.grid.shape, 0.02), bc=p.bc, mask_bc=p.mask_bc,
                          active=p.cavity.outside(p.active), cavity=p.cavity.group(0))
    x = np.random.default_rng(2).random(p.grid.shape) * p.cavity.outside(p.active)
    y = asnumpy(op.apply(xp.asarray(x)))
    np.testing.assert_allclose(y.reshape(-1), op.assemble() @ x.reshape(-1), rtol=1e-12, atol=1e-13)
    np.testing.assert_allclose(asnumpy(op.apply_transpose(xp.asarray(x))), y, rtol=1e-12, atol=1e-13)
    out = xp.empty(p.grid.shape)
    np.testing.assert_array_equal(asnumpy(op.apply(xp.asarray(x), out=out)), y)
    low = TriGroupOperator(xp, p.grid, xp.asarray(D, dtype=np.float32), xp.full(p.grid.shape, 0.02, dtype=np.float32),
                           bc=p.bc, mask_bc=p.mask_bc, active=p.cavity.outside(p.active), cavity=p.cavity.group(0))
    z = low.apply(xp.asarray(x, dtype=np.float32))
    assert z.dtype == np.float32
    np.testing.assert_allclose(asnumpy(z), y, atol=2e-6 * np.abs(y).max())


def test_the_model_uses_it_in_diffusion_only():
    """k moves by less than 300 pcm from the meshed air (closed: thousands), forward and adjoint agree, the inner
    iterations drop at least by half; S_N and SP3 of the same model still mesh the cell."""
    air, core = (hpmr_core(1, 10, 0.0, data="placeholder", central=c) for c in ("air", "streaming"))
    tol = dict(device=DEVICE, tol_k=1e-8, tol_source=1e-7)
    a, s = air.steady("diffusion", **tol), core.steady("diffusion", **tol)
    assert 1e-6 < abs(a.k_eff - s.k_eff) < 3e-3
    assert core.steady("diffusion", adjoint=True, **tol).k_eff == pytest.approx(s.k_eff, abs=1e-7)
    assert s.inner_iterations < 0.5 * a.inner_iterations
    hole = core.cavity.mask
    flux = np.asarray(asnumpy(s.flux[0]))
    assert flux[hole].max() < 1e-20 * flux.max() and np.all(core.active[hole])
    loose = dict(device=DEVICE, tol_k=1e-6, tol_source=1e-5)
    assert core.steady("sp3", **loose).k_eff == air.steady("sp3", **loose).k_eff


def test_set_cavity_takes_a_material_a_mask_or_a_lattice_site():
    """The same cavity from the material, the mask and the benchmark's option; its absorption follows with_materials,
    not when it was given. Control: ten times the absorption moves k by more than 1 pcm."""
    core = hpmr_core(1, 10, 0.0, data="placeholder")
    mask = hpmr_core(1, 10, 0.0, data="placeholder", central="streaming").cavity.mask
    tol = dict(device=DEVICE, tol_k=1e-9, tol_source=1e-8)
    k = core.set_cavity(mask).steady("diffusion", **tol).k_eff
    assert core.set_cavity(mask[..., 0]).cavity.absorption.tolist() == list(core.materials[2].sigma_a)
    assert "free flight" in core._boundary_line()
    materials = list(core.materials)
    air = materials[2]
    materials[2] = Material(air.diffusion, 10.0 * np.asarray(air.sigma_a), air.nu_sigma_f, sigma_s=air.sigma_s,
                            name=air.name)
    more = core.with_materials(materials)
    np.testing.assert_allclose(more.cavity.absorption, 10.0 * core.cavity.absorption)
    assert more.cavity.factors is core.cavity.factors                      # the geometry is not computed again
    assert more.steady("diffusion", **tol).k_eff < k - 1e-5
    fixed = core.set_cavity(mask, absorption=[0.0, 0.0]).with_materials(materials)
    assert not np.any(fixed.cavity.absorption)
    core.set_cavity(None)
    assert core.cavity is None and core.steady("diffusion", **tol).k_eff != pytest.approx(k, abs=1e-6)

    fuel, gas = core.materials[1], core.materials[2]
    lattice = HexLattice(pitch=20.0, refine=2).set_disk(1, fuel).set_site((0, 0), gas).extrude(100.0, 5)
    by_site = lattice.set_cavity((0, 0)).build()
    by_name = lattice.set_cavity(None).build().set_cavity(gas)
    np.testing.assert_array_equal(by_site.cavity.mask, by_name.cavity.mask)
    assert by_site.cavity.mask.sum() == 6 * 2**2 * 5
    assert by_site.steady("diffusion", **tol).k_eff == by_name.steady("diffusion", **tol).k_eff


@pytest.fixture(scope="module")
def pair():
    return [hpmr_core(1, 10, 90.0, data="placeholder", central=c) for c in ("air", "streaming")]


def _step(model, change):
    """materials_at: the fuel's absorption changes at t = 0+."""
    fuel = model.materials[1]
    other = list(model.materials)
    other[1] = Material(fuel.diffusion, np.asarray(fuel.sigma_a) * (1.0 + change), fuel.nu_sigma_f, sigma_s=fuel.sigma_s,
                        chi=fuel.chi, name=fuel.name)
    return lambda t: model.materials if t <= 0.0 else other


@pytest.mark.parametrize("kind", ["transient", "stepper", "quasi-static"])
def test_every_kinetics_path_keeps_equilibrium_and_follows_the_meshed_air(kind, pair):
    """Null: the power stays at 1. A step of +0.1 % in the fuel's absorption: the power change is that of the core with
    meshed air within 2 %. Control (transient): steps that forget the cavity leave equilibrium by more than 1e-3."""
    def run(model, change):
        kw = dict(materials_at=_step(model, change), device=DEVICE)
        if kind == "stepper":
            stepper = model.stepper(0.2, 0.05, **kw)
            for _ in range(4):
                stepper.advance(0.05)
            r = stepper.result()
        elif kind == "quasi-static":
            r = model.transient(0.2, 0.05, time=TimeControl(quasistatic=QuasiStatic(shape_dt=0.1)), **kw)
        else:
            r = model.transient(0.2, 0.05, **kw)
        power = np.asarray(r.power)
        return power / power[0]
    air, core = pair
    assert np.abs(run(core, 0.0) - 1.0).max() < 2e-5
    change, same = run(core, 1e-3)[-1] - 1.0, run(air, 1e-3)[-1] - 1.0
    assert change < -0.01 and change == pytest.approx(same, rel=0.02)
    if kind == "transient":
        plain = TransientSolver._step_operators

        def without(self, *a, **kw):
            self.cavity = None
            return plain(self, *a, **kw)
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(TransientSolver, "_step_operators", without)
            assert np.abs(run(core, 0.0) - 1.0).max() > 1e-3


def test_thermal_feedback_with_a_cavity():
    """Thermal feedback changes the cross sections beside the wall; the coupled k moves as in the core with meshed air,
    within 5 % of the change (fuel at 800 and 1100 K)."""
    from garnet.benchmarks.hpmr_thermal import build_hpmr_coupling
    from garnet.coupling import neutronics_step
    change = []
    for central in ("air", "streaming"):
        p = _core(central=central)
        ctx = build_hpmr_coupling(p, device=DEVICE)
        assert ctx.limit_kwargs.get("cavity") is p.cavity
        cold, hot = (neutronics_step(np.full(p.grid.shape, t), ctx)[1].k_eff for t in (800.0, 1100.0))
        change.append(hot - cold)
    assert abs(change[1]) > 1e-4 and change[1] == pytest.approx(change[0], rel=0.05)


def test_a_changed_diffusion_coefficient_updates_the_response():
    """After the first inverse, new D go by Newton's iteration from it: the same matrix as from a fresh cavity, without
    np.linalg.inv. Control: the old matrix is off by more than 1e-3."""
    cavity, fresh = (_core(central="streaming").cavity for _ in range(2))
    D = np.random.default_rng(3).uniform(0.8, 1.2, cavity.index.size)
    old = cavity.response(0, D)
    new = D * np.random.default_rng(4).uniform(0.97, 1.03, D.size)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(np.linalg, "inv", lambda M: pytest.fail("inverted again"))
        B = cavity.response(0, new)
        assert cavity.response(0, D) is old                                 # two states are remembered
    direct = fresh.response(0, new)
    assert np.abs(B - direct).max() < 1e-11 * np.abs(direct).max()
    assert np.abs(old - direct).max() > 1e-3 * np.abs(direct).max()
    far = cavity.response(0, 50.0 * D)                                      # too far for Newton: inverted
    np.testing.assert_allclose(far, fresh.response(0, 50.0 * D), rtol=1e-9, atol=1e-12)


def test_a_mesh_gives_the_k_of_the_prisms():
    """The same triangles as TriReactor and as MeshModel: k to 1e-8 in the fast steady solver, the adjoint and the
    equilibrium of a transient. Control: meshed air is more than 1 pcm away."""
    core = hpmr_core(1, 10, 0.0, data="placeholder", central="streaming")
    tol = dict(device=DEVICE, tol_k=1e-10, tol_source=1e-9)
    k = core.steady("diffusion", **tol).k_eff
    mesh = hpmr_core(1, 10, 0.0, data="placeholder", central="streaming", mesh="local", levels=0)
    assert mesh.cavity.on_mesh and mesh.cavity.index.size == core.cavity.index.size
    r = mesh.steady("diffusion", **tol)
    assert r.k_eff == pytest.approx(k, abs=1e-8)
    assert r.flux[0][mesh.cavity.mask].max() < 1e-12 * r.flux[0].max()
    assert mesh.steady("diffusion", adjoint=True, **tol).k_eff == pytest.approx(k, abs=1e-8)
    power = np.asarray(mesh.transient(0.1, 0.05, device=DEVICE).power)
    assert np.abs(power / power[0] - 1.0).max() < 2e-5
    mesh.set_cavity(None)
    assert abs(mesh.steady("diffusion", **tol).k_eff - k) > 1e-5


@pytest.mark.parametrize("mesh, options", [("local", {}), ("conforming", dict(sectors=24, absorber_rings=2))])
def test_cores_with_meshed_drums(mesh, options):
    """The refined and the arc-conforming core: k within 100 pcm of the meshed air, fewer inner iterations, and drums that
    turn keep the cavity. The small drum cells of the arc mesh leave less to gain (1089 to 737 inners) than the others."""
    air, core = (hpmr_core(2, 10, 0.0, data="placeholder", mesh=mesh, central=c, **options)
                 for c in ("air", "streaming"))
    tol = dict(device=DEVICE, tol_k=1e-8, tol_source=1e-7)
    a, s = air.steady("diffusion", **tol), core.steady("diffusion", **tol)
    assert 1e-6 < abs(a.k_eff - s.k_eff) < 1e-3
    assert s.inner_iterations < 0.8 * a.inner_iterations
    turned = core.problem.turned(90.0)
    assert turned.cavity is core.cavity and turned.to_model().cavity is core.cavity
    ramp = hpmr_drum_ramp(core.problem, angle_from=0.0, angle_to=4.0, t_start=0.0, t_ramp=0.1, n_angles=3)
    power = [np.asarray(m.transient(0.2, 0.05, at=ramp, device=DEVICE).power) for m in (air, core)]
    change = [p[-1] / p[0] - 1.0 for p in power]
    assert abs(change[0]) > 1e-3 and change[1] == pytest.approx(change[0], rel=0.03)


def test_refinement_keeps_the_cavity_away_from_its_wall():
    core = hpmr_core(1, 10, 0.0, data="placeholder", central="streaming")
    rows, cols = cell_sites(core.raster, PITCH)
    ring = np.abs(rows) + np.abs(cols) + np.abs(rows + cols)
    fine = core.refine(np.broadcast_to((ring >= 6)[..., None], core.grid.shape) & core.active)
    assert fine.mesh.n_cells > core.active.sum() and fine.cavity.mask.sum() == core.cavity.mask.sum()
    k = fine.steady("diffusion", device=DEVICE, tol_k=1e-8, tol_source=1e-7).k_eff
    assert k == pytest.approx(core.steady("diffusion", device=DEVICE).k_eff, abs=2e-2)
    # the six hexagons around the channel split whole: the wall's edges are halves, still orthogonal
    around = np.broadcast_to((ring == 2)[..., None], core.grid.shape) & core.active
    near = core.refine(around)
    assert near.cavity.index.size == 2 * core.cavity.index.size
    air = near.with_materials({}).set_cavity(None)
    tol = dict(device=DEVICE, tol_k=1e-8, tol_source=1e-7)
    assert near.steady("diffusion", **tol).k_eff == pytest.approx(air.steady("diffusion", **tol).k_eff, abs=1e-3)
    # split up to the wall's cells: their other faces have hanging nodes, whose correction would read the channel
    around = around.copy()
    around.reshape(-1)[core.cavity.index] = False
    with pytest.raises(ValueError, match="not orthogonal at the cavity"):
        core.refine(around).steady("diffusion", device=DEVICE)


def test_wrong_channels_are_refused():
    p = _core(central="streaming")
    mask = p.cavity.mask
    with pytest.raises(ValueError, match="convex"):
        ring = np.zeros_like(mask)
        ring[np.nonzero(mask)[0][0], np.nonzero(mask)[1][0], :, :] = True   # a rhombus and a triangle beside it: L shape
        i, j = np.nonzero(mask)[0][0], np.nonzero(mask)[1][0]
        ring[i + 1, j, 0] = ring[i + 1, j + 1, 0] = ring[i + 1, j + 1, 1] = True
        StreamingCavity(p.grid, ring)
    with pytest.raises(ValueError, match="all layers"):
        part = mask.copy()
        part[..., 0] = False
        StreamingCavity(p.grid, part)
    with pytest.raises(ValueError, match="layers"):
        StreamingCavity(TriGrid(shape=(4, 4, 2), side=1.0), np.ones((4, 4, 2), bool))
    for kw in (dict(layers=None), dict(layers=None, mesh="conforming"), dict(layers=10, geometry="former"),
               dict(layers=10, mesh="local", geometry="former")):
        with pytest.raises(ValueError):
            hpmr_core(1, drums=0.0, data="placeholder", central="streaming", **kw)
    with pytest.raises(ValueError, match="belongs to a grid"):
        _solver(hpmr_problem(1, 20, 0.0, data="placeholder"), cavity=p.cavity)
    core = p.to_model()
    with pytest.raises(ValueError, match="one unmixed material"):
        core.set_cavity(core.active)
    with pytest.raises(ValueError, match="0 materials"):
        core.set_cavity("helium")
    with pytest.raises(Unsupported, match="cavity"):
        core.noise(1.0, {})
    with pytest.raises(ValueError, match="preserve the cavity"):
        core._state_problem(_core().to_model())
    with pytest.raises(Unsupported, match="prism"):
        hpmr_core(1, drums=0.0, data="placeholder").set_cavity("central")
