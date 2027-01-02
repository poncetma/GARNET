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
from garnet.spn import _SDPN_G, _SPN_C, _SPN_G, SDPNGroupOperator
from garnet.transient import TransientSDPNSolver
from garnet.tri import (TriGrid, TriGroupOperator, TriSDP2EigenSolver, TriSP1EigenSolver,
                        TriSP3UEigenSolver)

DEVICE = os.environ.get("GARNET_TEST_DEVICE", "cpu")
TIGHT = dict(tol_k=1e-10, tol_source=1e-9)


@pytest.fixture(scope="module")
def pair():
    return [hpmr_core(1, 10, 90.0, data="placeholder", central=c) for c in ("air", "streaming")]


def _hexagon(per_side=1, side=15.0):
    corner = side * np.array([[np.cos(a), np.sin(a)] for a in np.arange(6) * np.pi / 3])
    return np.array([(corner[s] + (corner[(s + 1) % 6] - corner[s]) * i / per_side,
                      corner[s] + (corner[(s + 1) % 6] - corner[s]) * (i + 1) / per_side)
                     for s in range(6) for i in range(per_side)])


def _core(central="air"):
    return hpmr_problem(1, 10, 0.0, data="placeholder", central=central)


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


def test_the_model_uses_it():
    """Diffusion: k moves by less than 300 pcm from the meshed air (closed: thousands), forward and adjoint agree, the inner
    iterations drop at least by half."""
    air, core = (hpmr_core(1, 10, 0.0, data="placeholder", central=c) for c in ("air", "streaming"))
    tol = dict(device=DEVICE, tol_k=1e-8, tol_source=1e-7)
    a, s = air.steady("diffusion", **tol), core.steady("diffusion", **tol)
    assert 1e-6 < abs(a.k_eff - s.k_eff) < 3e-3
    assert core.steady("diffusion", adjoint=True, **tol).k_eff == pytest.approx(s.k_eff, abs=1e-7)
    assert s.inner_iterations < 0.5 * a.inner_iterations
    hole = core.cavity.mask
    flux = np.asarray(asnumpy(s.flux[0]))
    assert flux[hole].max() < 1e-20 * flux.max() and np.all(core.active[hole])


def _moment_solver(cls, p, **kw):
    options = dict(active=p.active, bc=p.bc, mask_bc=p.mask_bc, mix_material=p.mix_material,
                   mix_weight=p.mix_weight, axial_diffusion_limit=p.axial_diffusion_limit, device=DEVICE)
    return cls(p.grid, p.materials, p.material_map, **{**options, **kw})


def test_sp1_is_diffusion():
    """One moment: the same wall law as diffusion's, by other code. k to 1e-9."""
    p = _core(central="streaming")
    k = _solver(p, cavity=p.cavity).solve(**TIGHT).k_eff
    assert _moment_solver(TriSP1EigenSolver, p, cavity=p.cavity).solve(**TIGHT).k_eff == pytest.approx(k, abs=1e-9)


@pytest.mark.parametrize("method", ["sp3", "sp7", "sdp1", "sdp2", "sdp3"])
def test_moments_follow_the_meshed_air(method):
    """k within 5 pcm of the meshed air (black channel: see below), forward = adjoint, fewer inner iterations."""
    # drums at 30 degrees: fully in, SDP2's Anderson mixing takes 40 to 60 outers depending on
    # the start's last details, against 26 to 29 at other angles (2027-01-01)
    air, core = (hpmr_core(1, 10, 30.0, data="placeholder", central=c) for c in ("air", "streaming"))
    tol = dict(device=DEVICE, tol_k=1e-8, tol_source=1e-7)
    a, s = air.steady(method, **tol), core.steady(method, **tol)
    assert 1e-7 < abs(a.k_eff - s.k_eff) < 5e-5 and s.inner_iterations < 0.9 * a.inner_iterations
    assert core.steady(method, adjoint=True, **tol).k_eff == pytest.approx(s.k_eff, abs=1e-7)
    flux = np.asarray(asnumpy(s.flux[0]))
    assert flux[core.cavity.mask].max() < 1e-20 * flux.max()


@pytest.mark.parametrize("cls", [TriSP3UEigenSolver, TriSDP2EigenSolver])
def test_a_black_channel_is_the_marshak_vacuum_of_an_excised_one(cls, monkeypatch):
    """K = 0 against the existing coupled Marshak boundary around a region that is not active. Control: free flight
    is more than 500 pcm away."""
    p = _core(central="streaming")
    size = p.cavity.index.size
    free = _moment_solver(cls, p, cavity=p.cavity).solve(tol_k=1e-7, tol_source=1e-6).k_eff
    known = _moment_solver(cls, p, active=p.active & ~p.cavity.mask).solve(**TIGHT).k_eff
    monkeypatch.setattr(StreamingCavity, "exchange", lambda self, g=0, xp=np: xp.zeros((size, size)))
    q = _core(central="streaming")
    assert _moment_solver(cls, q, cavity=q.cavity).solve(**TIGHT).k_eff == pytest.approx(known, abs=1e-9)
    assert abs(free - known) > 5e-3


@pytest.mark.parametrize("coeffs, boundary, order", [(_SPN_C, _SPN_G, 1), (_SPN_C, _SPN_G, 3),
                                                     (None, _SDPN_G, 1), (None, _SDPN_G, 2), (None, _SDPN_G, 3)])
def test_isotropic_flux_in_a_closed_channel_carries_no_current(coeffs, boundary, order, monkeypatch):
    """Every row of K adds up to 1 (nothing lost): the flux U = (1, 0, ...) then has no leakage at the walls in any
    moment. Control: open ends leave more than 1e-3 of a vacuum face's. And apply_transpose is the transpose."""
    p = _core(central="streaming")
    xp = get_backend(DEVICE)
    closed = StreamingCavity.exchange

    def scaled(self, g=0, xp=np):
        K = closed(self, g, xp)
        return K + xp.diag(1.0 - K.sum(1))
    D = xp.asarray(np.array([m.diffusion[0] for m in p.materials])[p.material_map])
    total, none = xp.full(p.grid.shape, 0.4), xp.zeros(p.grid.shape)

    def block():
        cavity = _core(central="streaming").cavity
        return cavity, SDPNGroupOperator(
            xp, p.grid, D, total, none, order, bc="reflective", active=xp.asarray(cavity.outside(p.active)),
            mask_bc=p.mask_bc, op_cls=TriGroupOperator, coeffs=coeffs, boundary_g=boundary[order],
            cavity=cavity.group(0))
    U = xp.zeros((order + 1, *p.grid.shape))
    U[0] = xp.asarray(p.cavity.outside(p.active) * 1.0)
    _, op = block()
    at = lambda op: np.abs(asnumpy(op.apply(U)).reshape(order + 1, -1)[:, p.cavity.index]).max()  # noqa: E731
    leak = at(op)
    rng = np.random.default_rng(5)
    x, y = (rng.random(U.shape) * p.cavity.outside(p.active) for _ in range(2))
    forward = (y * asnumpy(op.apply(xp.asarray(x)))).sum()
    assert (x * asnumpy(op.apply_transpose(xp.asarray(y)))).sum() == pytest.approx(forward, rel=1e-12)
    swapped = (x * asnumpy(op.apply(xp.asarray(y)))).sum()
    assert (abs(swapped / forward - 1.0) < 1e-12) == (coeffs is _SPN_C)         # SP_N is symmetric, SDP_N is not
    monkeypatch.setattr(StreamingCavity, "exchange", scaled)
    assert at(block()[1]) < 1e-12 and leak > 1e-4


@pytest.mark.parametrize("method", ["sp3", "sdp2"])
def test_moments_on_a_mesh(method):
    """The prisms as MeshModel: the same k (1e-7), and a transient that stays in equilibrium."""
    core, mesh = (hpmr_core(1, 10, 0.0, data="placeholder", central="streaming", **o)
                  for o in ({}, dict(mesh="local", levels=0)))
    tol = dict(device=DEVICE, tol_k=1e-8, tol_source=1e-7)
    assert mesh.steady(method, **tol).k_eff == pytest.approx(core.steady(method, **tol).k_eff, abs=1e-7)
    power = np.asarray(mesh.transient(0.1, 0.05, method=method, device=DEVICE).power)
    assert np.abs(power / power[0] - 1.0).max() < 2e-5


@pytest.mark.parametrize("method", ["sp3", "sdp2"])
@pytest.mark.parametrize("kind", ["transient", "stepper", "quasi-static"])
def test_moment_kinetics_keep_equilibrium_and_follow_the_meshed_air(kind, method, pair):
    """As the diffusion test above; control (transient): steps without the exchange leave equilibrium by 1e-3."""
    def run(model, change):
        kw = dict(materials_at=_step(model, change), device=DEVICE, method=method)
        if kind == "stepper":
            stepper = model.stepper(0.1, 0.05, **kw)
            stepper.advance(0.05), stepper.advance(0.05)
            r = stepper.result()
        elif kind == "quasi-static":
            r = model.transient(0.1, 0.05, time=TimeControl(quasistatic=QuasiStatic(shape_dt=0.1)), **kw)
        else:
            r = model.transient(0.1, 0.05, **kw)
        power = np.asarray(r.power)
        return power / power[0]
    air, core = pair
    assert np.abs(run(core, 0.0) - 1.0).max() < 2e-5
    change, same = run(core, 1e-3)[-1] - 1.0, run(air, 1e-3)[-1] - 1.0
    assert change < -0.01 and change == pytest.approx(same, rel=0.02)
    if kind == "transient":
        plain = TransientSDPNSolver._build_ops

        def without(self, *a, **kw):
            ops, preconds = plain(self, *a, **kw)
            for op in ops:
                op._streaming = None
            return ops, preconds
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(TransientSDPNSolver, "_build_ops", without)
            assert np.abs(run(core, 0.0) - 1.0).max() > 1e-3


def test_moment_solvers_refuse_what_the_cavity_cannot_carry():
    p = _core(central="streaming")
    for kw in (dict(marshak_vacuum=False), dict(symmetrize=True), dict(hybrid_mask=p.active)):
        with pytest.raises(ValueError, match="cavity"):
            _moment_solver(TriSDP2EigenSolver, p, cavity=p.cavity, **kw)


def test_set_cavity_takes_a_material_a_mask_or_a_lattice_site():
    """The same cavity from the material, the mask and the benchmark's option; its absorption follows with_materials,
    not when it was given. Control: ten times the absorption moves k by more than 1 pcm."""
    core = hpmr_core(1, 10, 0.0, data="placeholder", central="air")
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
    # the channel itself split: its half edges join to those of the core's cells, and nothing changes
    inner = core.refine(core.cavity.mask, levels=1)
    assert inner.mesh.n_cells > core.active.sum() and inner.cavity.index.size == core.cavity.index.size
    for method in ("diffusion", "sp3"):
        assert inner.steady(method, **tol).k_eff == pytest.approx(core.steady(method, **tol).k_eff, abs=1e-7)
    # split up to the wall's cells: their other faces have hanging nodes, whose correction would read the channel
    around = around.copy()
    around.reshape(-1)[core.cavity.index] = False
    with pytest.raises(ValueError, match="not orthogonal at the cavity"):
        core.refine(around).steady("diffusion", device=DEVICE)


def test_streaming_is_the_default_of_the_published_3d_core():
    """Published geometry with layers: the cavity, in the model, the drum worth and the coupling. Elsewhere air."""
    from garnet.benchmarks.hpmr_thermal import build_hpmr_coupling, hpmr_drum_worth
    plain, air, free = (hpmr_problem(1, 10, 0.0, data="placeholder", **kw)
                        for kw in ({}, dict(central="air"), dict(central="streaming")))
    assert air.cavity is None and np.array_equal(plain.cavity.mask, free.cavity.mask)
    assert plain.to_model().cavity is plain.cavity and build_hpmr_coupling(plain).cavity is plain.cavity
    assert hpmr_problem(1, 10, 0.0, data="placeholder", mesh="local").cavity is not None
    for kw in (dict(layers=None), dict(layers=10, geometry="former"), dict(layers=None, mesh="local")):
        assert hpmr_problem(1, drums=0.0, data="placeholder", **kw).cavity is None
    worth = {c: hpmr_drum_worth(0.0, [180.0], refine=1, nz=10, central=c, device=DEVICE)[180.0]
             for c in (None, "air", "streaming")}
    assert worth[None] == worth["streaming"] and abs(worth["air"] - worth[None]) > 0.1
    own = hpmr_drum_worth(0.0, [180.0], device=DEVICE, core=hpmr_problem(
        1, 10, 0.0, data="placeholder", mesh="local", levels=0))[180.0]
    assert own == pytest.approx(worth["streaming"], abs=0.05)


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


def test_view_factors_between_layers_of_different_heights():
    """Exact over the emitting layer: reciprocal, equal to the sums of thin equal layers, and to the equal-layer ones,
    which integrate over it by six points (1.3e-5). Control: six points on a 25 cm layer miss reciprocity by 0.7 %."""
    side = _hexagon(side=10.0)
    z = np.array([0.0, 1.0, 3.0, 7.0, 15.0, 40.0])
    height = np.diff(z)
    F = view_factors(side, z)
    flow = height[:, None] * F
    assert np.abs(flow - flow.transpose(1, 0, 3, 2)).max() < 1e-13 * flow.max()
    thin, layer = view_factors(side, np.arange(41.0)), np.repeat(np.arange(5), height.astype(int))
    for low in range(5):
        for high in range(5):
            summed = thin[:, :, layer == low][..., layer == high].sum(3).mean(2)
            assert np.abs(summed - F[:, :, low, high]).max() < 1e-13
    apart = np.abs(np.arange(8)[:, None] - np.arange(8))
    assert np.abs(view_factors(side, 5.0 * np.arange(9)) - view_factors(side, 8, 5.0)[:, :, apart]).max() < 3e-5


def test_a_channel_through_layers_of_different_heights():
    """Six boundaries moved by 2 cm: the channel's k changes as the meshed channel's does."""
    even = np.linspace(0.0, 200.0, 21)
    moved = even.copy()
    moved[[1, 5, 9, 12, 16, 19]] += 2.0
    k = {}
    for name, layers in (("equal", 20), ("moved", moved)):
        for central in ("air", "streaming"):
            core = hpmr_problem(1, layers, 180.0, data="placeholder", mesh="conforming", sectors=24, central=central).to_model()
            k[name, central] = core.steady(device=DEVICE, **TIGHT).k_eff
            if central == "streaming":
                K = core.cavity.exchange(1)
                grid, wall = core.grid, core.cavity.mask            # every patch leaks through its own face of the mesh
                face = np.flatnonzero(wall[grid.face_owner] != wall[grid.face_neighbor])
                own = np.where(wall[grid.face_owner[face]], grid.face_neighbor[face], grid.face_owner[face])
                measure = np.bincount(own, weights=grid.face_measure[face], minlength=wall.size)[core.cavity.index]
                np.testing.assert_allclose(core.cavity.scale, measure, rtol=1e-9)
                assert np.abs(core.cavity.area[:, None] * K - (core.cavity.area[:, None] * K).T).max() < 1e-14 * core.cavity.area.max()
    gain = {name: 1e5 * np.log(k[name, "streaming"] / k[name, "air"]) for name in ("equal", "moved")}
    assert abs(gain["equal"]) > 20.0 and abs(gain["moved"] - gain["equal"]) < 2.0


def test_layer_heights_are_checked():
    with pytest.raises(ValueError, match="include 20 and 180"):
        hpmr_problem(2, [0.0, 50.0, 200.0], data="placeholder", mesh="conforming", sectors=24)
    with pytest.raises(ValueError, match="uniform grid"):
        hpmr_problem(2, [0.0, 20.0, 180.0, 200.0], data="placeholder")


def test_sph_factors_common_to_a_group_change_nothing_with_the_wall_factor():
    """Every material times mu_g, the boundary law too: the flux is phi / mu and k the same. Without the wall factor the
    channel streams with phi / mu and k moves."""
    from garnet.sph import apply_sph_factors
    core = hpmr_problem(1, 10, 180.0, data="placeholder", mesh="conforming", sectors=24, central="streaming").to_model()
    mu = np.array([0.7, 1.4])
    plain = core.steady(device=DEVICE, **TIGHT)
    scaled = core.with_materials(apply_sph_factors(core.materials, np.tile(mu, (len(core.materials), 1))))
    scaled.axial_diffusion_limit = np.asarray(core.axial_diffusion_limit) * mu[:, None]
    options = dict(device=DEVICE, solver_kwargs={"bcf": np.tile(mu[:, None], (1, core.mesh.n_cells))}, **TIGHT)
    scaled._cavity_own, scaled.cavity = False, core.cavity
    without = scaled.steady(**options).k_eff
    scaled.cavity = core.cavity.with_wall_factors(mu)
    fixed = scaled.steady(**options)
    assert 1e5 * abs(fixed.k_eff / plain.k_eff - 1.0) < 0.01 < 10.0 < 1e5 * abs(without / plain.k_eff - 1.0)
    ratio = np.asarray(plain.flux) / np.asarray(fixed.flux) / mu[:, None]
    assert np.ptp(ratio[:, ~core.cavity.mask]) < 1e-5 * ratio[0, 0]
