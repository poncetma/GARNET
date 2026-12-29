"""S_N and hybrid S_N/diffusion through ``steady()`` (model-API overhaul P2).

* ``steady(method="sn", transport=SN(...))`` on a TriReactor (2-D, prismatic,
  forward and adjoint) and a 2-D Model, and ``method="hybrid-sn"`` with a
  ``transport_region``, must equal the hand-built engine call on the same
  arrays: k and flux bit for bit (the same solver, the same arguments).
* Boundary laws are mapped one to one and never changed: a law the engine
  cannot represent raises (maintainer decision 2026-12-07). The size of the
  error a silent remap would make is recorded next to each refusal.
* Options are typed: ``garnet.SN`` only, never a dict.

Each equivalence also runs a broken variant (the volume mix dropped, the
transport region moved, a face law changed) and records how far it misses.

The S_N cases run on GARNET_TEST_DEVICE ("gpu" in a GH200 job). On a GPU the
model and the hand-built engine are the same solver on the same arrays, but
atomic additions make two GPU runs differ at round-off: the comparison there
is to 1e-9 instead of bit for bit.
"""

import os


import numpy as np
import pytest

import garnet
from garnet import PWR_TWO_GROUP, SN, HexLattice, Material, Model
from garnet.backend import asnumpy
from garnet.benchmarks.hpmr import build_hpmr2d
from garnet.hybrid_sn import HybridSNDiffusionSolver
from garnet.hybrid_tri_sn import HybridTriSNDiffusionSolver
from garnet.sn import SNTransportSolver
from garnet.tri_sn import TriSNTransportSolver

# the hybrids are deprecated (2026-12-29) and still tested; the full runs make
# every DeprecationWarning an error
pytestmark = pytest.mark.filterwarnings("ignore:Hybrid:DeprecationWarning")

DEVICE = os.environ.get("GARNET_TEST_DEVICE", "cpu")
TOL = dict(tol_k=1e-8, tol_source=1e-7)
QUAD = SN(n_polar=2, n_azi=4, scheme="scb")
ENGINE = dict(n_polar=2, n_azi=4, scheme="scb", bc="vacuum", device=DEVICE)
REFL = Material(name="refl", diffusion=[1.3, 0.3], sigma_a=[0.001, 0.02],
                nu_sigma_f=[0.0, 0.0], sigma_s=[[0.0, 0.03], [0.0, 0.0]])
DRUM = "hpmr-drum_be (placeholder)"      # the absorber is in the volume mix
ABSORBER = "hpmr-drum_absorber (placeholder)"


def _pcm(k1, k2):
    return abs(1.0 / k1 - 1.0 / k2) * 1e5


def _close(a, b):
    """Bit for bit on the CPU; to 1e-9 on a GPU (atomic-add round-off)."""
    a, b = np.asarray(a), np.asarray(b)
    if DEVICE == "cpu":
        np.testing.assert_array_equal(a, b)
    else:
        np.testing.assert_allclose(a, b, rtol=1e-9, atol=1e-12 * np.abs(b).max())


def _same(result, raw, shape):
    _close(result.k_eff, raw.k_eff)
    _close(result.flux, np.asarray(asnumpy(raw.flux)).reshape((-1,) + shape))
    assert type(result.raw) is type(raw)
    if DEVICE == "cpu":
        assert result.sweeps == raw.n_sweeps


@pytest.fixture(scope="module")
def hpmr():
    return build_hpmr2d(refine=2, drum_angle_deg=30.0, absorber="polar")


# ------------------------------------------------------------- TriReactor, S_N
def test_tri_sn_is_the_hand_built_engine(hpmr):
    p = hpmr
    result = p.to_model().steady("sn", device=DEVICE, transport=QUAD, **TOL)
    raw = TriSNTransportSolver(p.grid, p.materials, p.material_map, active=p.active,
                               mix_material=p.mix_material, mix_weight=p.mix_weight,
                               **ENGINE).solve(**TOL)
    _same(result, raw, p.grid.shape)
    assert result.method == "sn" and result.sweeps > 0
    # Broken on purpose: the engine without the drum volume mix (3096 pcm).
    nomix = TriSNTransportSolver(p.grid, p.materials, p.material_map, active=p.active,
                                 **ENGINE).solve(**TOL)
    assert _pcm(nomix.k_eff, raw.k_eff) > 100


def test_tri_sn_adjoint_is_the_hand_built_adjoint(hpmr):
    p = hpmr
    core = p.to_model()
    fwd = core.steady("sn", device=DEVICE, transport=QUAD, **TOL)
    adj = core.steady("sn", device=DEVICE, adjoint=True, transport=QUAD, **TOL)
    raw = TriSNTransportSolver(p.grid, p.materials, p.material_map, active=p.active,
                               mix_material=p.mix_material, mix_weight=p.mix_weight,
                               adjoint=True, **ENGINE).solve(**TOL)
    _same(adj, raw, p.grid.shape)
    assert adj.adjoint and adj.k_eff == pytest.approx(fwd.k_eff, abs=1e-6)
    # the adjoint is a different flux, not the forward one relabelled
    f = fwd.flux / np.abs(fwd.flux).max()
    a = adj.flux / np.abs(adj.flux).max()
    assert np.abs(f - a).max() > 0.05


def test_tri_sn_refuses_a_core_edge_it_cannot_represent(hpmr):
    core = hpmr.to_model()
    k_vacuum = core.steady(device=DEVICE, **TOL).k_eff
    core.set_boundary("reflective")
    with pytest.raises(ValueError, match="vacuum core edge only"):
        core.steady("sn", device=DEVICE, transport=QUAD, **TOL)
    # What a silent remap to vacuum would hide: the edge law is worth 72 pcm
    # here (refine 2, diffusion), far beyond any solver tolerance.
    assert _pcm(core.steady(device=DEVICE, **TOL).k_eff, k_vacuum) > 10


def test_prismatic_tri_sn_and_its_axial_law():
    lattice = (HexLattice(pitch=10.0, refine=2).set_disk(1, PWR_TWO_GROUP).set_ring(2, REFL)
               .extrude(40.0, 4, boundary="vacuum"))
    reactor = lattice.build()
    result = reactor.steady("sn", device=DEVICE, transport=SN(n_polar=1, n_azi=4), **TOL)
    raw = TriSNTransportSolver(reactor.grid, reactor.materials, reactor.material_map,
                               active=reactor.active, n_polar=1, n_azi=4, bc="vacuum",
                               device=DEVICE).solve(**TOL)
    _same(result, raw, reactor.grid.shape)
    reflected = lattice.extrude(40.0, 4, boundary="reflective").build()
    with pytest.raises(ValueError, match="axial faces"):
        reflected.steady("sn", device=DEVICE, transport=SN(n_polar=2, n_azi=4), **TOL)


# ------------------------------------------- TriReactor, periodic lattice
# The low-level engine wraps the lattice to a torus (bc="periodic", CPU LU);
# the Model API refused it until 2026-12-14 ("vacuum core edge only"). It now
# passes the law through unchanged, in-plane and axially independently, and
# every method that cannot represent it refuses it (the rule above). Diffusion
# and SP_N/SDP_N wrap too (tests/verification/test_tri_periodic.py).
PER_MAT = Material(name="medium", diffusion=[1.0, 0.4], sigma_a=[0.01, 0.08],
                   nu_sigma_f=[0.005, 0.12], sigma_s=[[0.0, 0.02], [0.0, 0.0]])
PER_KINF = (0.005 + 0.02 / 0.08 * 0.12) / (0.01 + 0.02)          # 7/6, exact
PER_SN = SN(n_polar=2, n_azi=8, engine="lu")
PER_ENGINE = dict(n_polar=2, n_azi=8, engine="lu", device="cpu")


def _periodic(shape, **kw):
    grid = garnet.TriGrid(shape=shape, side=3.0, **({"height": 6.0} if len(shape) == 4 else {}))
    return garnet.TriReactor(grid, [PER_MAT], np.zeros(grid.shape, dtype=np.int64), **kw)


def _engine(reactor, bc):
    return TriSNTransportSolver(reactor.grid, reactor.materials, reactor.material_map,
                                active=reactor.active, bc=bc, **PER_ENGINE).solve(**TOL)


def test_periodic_lattice_is_the_hand_built_engine():
    reactor = _periodic((6, 6, 2), bc="periodic")
    result = reactor.steady("sn", device="cpu", transport=PER_SN, **TOL)
    _same(result, _engine(reactor, "periodic"), reactor.grid.shape)
    assert result.k_eff == pytest.approx(PER_KINF, abs=2e-6)     # the torus is k_inf
    assert result.boundary_conditions[0][0] == ("periodic", "periodic")
    # what the old refusal's only alternative (vacuum) would give: 0.294
    vacuum = _periodic((6, 6, 2)).steady("sn", device="cpu", transport=PER_SN, **TOL)
    assert vacuum.k_eff < 0.5


@pytest.mark.parametrize("spec, engine_bc", [
    (dict(bc="periodic"), "periodic"),
    (dict(bc=("periodic", "periodic", "vacuum")), ("periodic", "vacuum")),
    (dict(z="periodic"), ("vacuum", "periodic")),
])
def test_prismatic_periodic_laws_are_the_hand_built_engine(spec, engine_bc):
    reactor = _periodic((4, 4, 2, 3), **{k: v for k, v in spec.items() if k == "bc"})
    if "z" in spec:
        reactor.set_boundary(z=spec["z"])
    result = reactor.steady("sn", device="cpu", transport=PER_SN, **TOL)
    _same(result, _engine(reactor, engine_bc), reactor.grid.shape)
    if engine_bc == "periodic":
        assert result.k_eff == pytest.approx(PER_KINF, abs=2e-6)
    else:                                   # one direction leaks: below k_inf
        assert result.k_eff < PER_KINF - 0.01


@pytest.mark.parametrize("make, call, match", [
    (lambda: _periodic((4, 4, 2), bc=("periodic", "vacuum", "vacuum")),
     dict(method="sn"), "every in-plane face"),
    (lambda: _periodic((4, 4, 2, 3), bc=("vacuum", "vacuum", ("periodic", "vacuum"))),
     dict(method="sn"), "both z faces"),
    (lambda: _periodic((4, 4, 2), bc="periodic", mask_bc="reflective"),
     dict(method="sn"), "vacuum core edge only"),
    # "periodic" is a lattice wrap, not a core-edge law: refused when built
    (lambda: _periodic((4, 4, 2), bc="periodic", mask_bc="periodic"),
     dict(method="sn"), "core-edge boundary 'periodic'"),
    (lambda: _periodic((4, 4, 2), bc="periodic"),
     dict(method="hybrid-sn", transport_region=["medium"]), "periodic lattice is a boundary"),
    (lambda: _periodic((4, 4, 2, 3), bc="periodic"),
     dict(method="sn-2d1d", transport=garnet.SN2D1D()), "periodic lattice is a boundary"),
    (lambda: _periodic((4, 4, 2), bc="periodic"),
     dict(method="sn", transport=SN(n_polar=2, n_azi=8, engine="levels")), "needs vacuum bc"),
])
def test_periodic_lattice_refusals(make, call, match):
    call = dict(call)
    method = call.pop("method")
    transport = call.pop("transport", PER_SN if method in ("sn", "hybrid-sn") else None)
    with pytest.raises(ValueError, match=match):
        make().steady(method, device="cpu", transport=transport, **call, **TOL)


def test_set_boundary_takes_a_bottom_top_pair():
    """The docstring's (bottom, top) pair raised before 2026-12-14."""
    reactor = _periodic((4, 4, 2, 3)).set_boundary(z=("reflective", "vacuum"))
    assert reactor.bc[2] == ("reflective", "vacuum")
    assert reactor.steady(device="cpu", **TOL).converged


def test_periodic_sn_transient_holds_power():
    kinetics = garnet.Kinetics(velocities=[1.0e7, 3.0e5], beta=[0.0065], decay=[0.08])
    reactor = _periodic((4, 4, 2), bc="periodic").set_kinetics(kinetics)
    result = reactor.transient(0.03, 0.01, method="sn", transport=PER_SN, device="cpu",
                               tol_step=1e-10)
    assert np.abs(np.asarray(result.power) - 1.0).max() < 1e-7


# ------------------------------------------------------- TriReactor, hybrid
def test_tri_hybrid_is_the_hand_built_engine(hpmr):
    p = hpmr
    result = p.to_model().steady("hybrid-sn", device=DEVICE, transport=SN(n_polar=2, n_azi=4),
                                 transport_region=DRUM, **TOL)
    names = [m.name for m in p.materials]
    mask = p.material_map == names.index(DRUM)
    raw = HybridTriSNDiffusionSolver(p.grid, p.materials, p.material_map, sn_mask=mask,
                                     active=p.active, mask_bc=p.mask_bc, n_polar=2, n_azi=4,
                                     mix_material=p.mix_material, mix_weight=p.mix_weight,
                                     device=DEVICE).solve(**TOL)
    _close(result.k_eff, raw.k_eff)
    assert result.sweeps is None
    _close(result.flux, np.asarray(asnumpy(raw.flux)).reshape(result.flux.shape))
    # Broken on purpose: the transport region moved to the reflector (374 pcm).
    moved = p.to_model().steady("hybrid-sn", device=DEVICE, transport=SN(n_polar=2, n_azi=4),
                                transport_region="hpmr-be_reflector (placeholder)", **TOL)
    assert _pcm(moved.k_eff, raw.k_eff) > 1
    with pytest.raises(ValueError, match="names no material"):
        p.to_model().steady("hybrid-sn", device=DEVICE, transport_region="drum", **TOL)
    # the polar absorber exists only in the volume mix: naming it selects
    # nothing, which must not pass silently as an empty or partial region
    with pytest.raises(ValueError, match="volume mix"):
        p.to_model().steady("hybrid-sn", device=DEVICE, transport_region=[DRUM, ABSORBER], **TOL)


# ------------------------------------------------------------ Model (2-D)
def _cartesian(bc=None):
    model = (Model(size=(40.0, 40.0), cells=(16, 16)).fill(REFL)
             .add_box(PWR_TWO_GROUP, x=(0, 25), y=(0, 25)))
    return model.set_boundary(x=("reflective", "vacuum"), y=("reflective", "vacuum")) \
        if bc is None else model.set_boundary(bc)


def test_cartesian_sn_is_the_hand_built_engine():
    model = _cartesian()
    result = model.steady("sn", device=DEVICE, transport=SN(n_polar=2, n_azi=4), **TOL)
    raw = SNTransportSolver(model.grid, model.materials, material_map=model._map,
                            bc=model.boundary_conditions, n_polar=2, n_azi=4,
                            device=DEVICE).solve(**TOL)
    _same(result, raw, model.grid.shape)
    # Broken on purpose: the symmetry faces turned to vacuum (33567 pcm).
    open_ = _cartesian("vacuum").steady("sn", device=DEVICE, transport=SN(n_polar=2, n_azi=4),
                                        **TOL)
    assert _pcm(open_.k_eff, raw.k_eff) > 1000


def test_cartesian_hybrid_is_the_hand_built_engine():
    model = _cartesian("vacuum")
    result = model.steady("hybrid-sn", device=DEVICE, transport=SN(n_polar=2, n_azi=4),
                          transport_region=PWR_TWO_GROUP.name, **TOL)
    mask = (model._map == 1).reshape(16, 16)
    raw = HybridSNDiffusionSolver(model.grid, model.materials, material_map=model._map,
                                  sn_mask=mask, n_polar=2, n_azi=4, bc="vacuum",
                                  device=DEVICE).solve(**TOL)
    _close(result.k_eff, raw.k_eff)


@pytest.mark.parametrize("make,kw,error,match", [
    (lambda: _cartesian(), dict(transport={"n_polar": 2}), TypeError, "garnet.SN"),
    (lambda: _cartesian(), dict(method="diffusion", transport=SN()), TypeError, "S_N methods"),
    (lambda: _cartesian(), dict(transport_region="refl"), TypeError, "hybrid-sn"),
    (lambda: _cartesian("zero-flux"), {}, ValueError, "no zero-flux or albedo"),
    (lambda: _cartesian(), dict(adjoint=True), NotImplementedError, "no adjoint"),
    (lambda: _cartesian(), dict(transport=SN(scheme="scb")), ValueError, "diamond"),
    (lambda: _cartesian(), dict(transport=SN(scattering_order=1)), NotImplementedError,
     "isotropic"),
    (lambda: Model(size=(20.0, 20.0, 20.0), cells=(4, 4, 4)).fill(PWR_TWO_GROUP), {},
     NotImplementedError, "2-D"),
    (lambda: _cartesian("vacuum"), dict(method="hybrid-sn"), ValueError, "transport_region"),
    (lambda: _cartesian(), dict(method="hybrid-sn", transport_region=PWR_TWO_GROUP.name),
     ValueError, "one boundary law"),
    (lambda: _cartesian(), dict(max_outr=3), TypeError, "max_outr"),
])
def test_unsupported_requests_raise(make, kw, error, match):
    kw = dict(kw)
    method = kw.pop("method", "sn")
    with pytest.raises(error, match=match):
        make().steady(method, device="cpu", **kw)


def test_sn_options_are_validated():
    with pytest.raises(ValueError, match="n_polar"):
        SN(n_polar=0)
    with pytest.raises(ValueError, match="engine"):
        SN(engine="fast")
    assert garnet.SN is SN


def test_diffusion_results_report_no_sweeps():
    assert _cartesian().steady(device="cpu").sweeps is None
