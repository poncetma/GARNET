"""``axial_diffusion_limit`` of diffusion, SP_N and SDP_N on triangular prisms
(2026-12-31): the largest D of the axial faces, for columns of near-void."""

import os

import numpy as np
import pytest

from garnet import (Material, TriDiffusionEigenSolver, TriGrid, TriSDP1UEigenSolver,
                    TriSDP2EigenSolver, TriSNTransportSolver, TriSP3UEigenSolver)
from garnet.tri import TriSDP3EigenSolver, TriSP1EigenSolver

FUEL = Material(name="fuel", diffusion=[1 / 1.2], sigma_a=[0.02], nu_sigma_f=[0.03],
                sigma_s=[[0.38]], chi=[1.0], total=[0.4])
AIR = Material(name="air", diffusion=[1 / 0.006], sigma_a=[1e-5], nu_sigma_f=[0.0],
               sigma_s=[[0.00199]], chi=[0.0], total=[0.002])
DEVICE = os.environ.get("GARNET_TEST_DEVICE", "cpu")
SIDE, HEIGHT = 6.0, 60.0
WIDTH = 2 * SIDE * np.sqrt(3) / 2                     # flat to flat of the channel, cm
TOL = dict(tol_k=1e-9, tol_source=1e-8)
METHODS = dict(diffusion=TriDiffusionEigenSolver, sp3=TriSP3UEigenSolver, sdp1=TriSDP1UEigenSolver,
               sdp2=TriSDP2EigenSolver, sdp3=TriSDP3EigenSolver)


def _core(channel, nz=10):
    grid = TriGrid((6, 6, 2, nz), SIDE, HEIGHT)
    mmap = np.zeros(grid.shape, int)
    if channel:
        mmap[2:4, 2:4] = 1
    return grid, [FUEL, AIR], mmap


def _k(cls, core, **kw):
    r = cls(*core, bc="vacuum", device=DEVICE, **kw).solve(**TOL)
    assert r.converged
    return r.k_eff


def _leak(k3, k2):
    return 1e5 * (1 / k3 - 1 / k2)


@pytest.mark.parametrize("method", METHODS)
def test_axial_leakage_of_an_air_channel_against_sn(method):
    """1/k of the core minus 1/k between axial mirrors, so that the in-plane
    error of the method drops out."""
    core = _core(True)
    ends = ("vacuum", "vacuum", "reflective")
    cls = METHODS[method]
    mirrored = cls(*core, bc=ends, device=DEVICE).solve(**TOL).k_eff
    free, limited = (_leak(_k(cls, core, axial_diffusion_limit=limit), mirrored)
                     for limit in (None, WIDTH / 3))
    sn = _leak(*(TriSNTransportSolver(*core, bc=("vacuum", axial), n_polar=2, n_azi=8,
                                      engine="lu", device="cpu").solve(**TOL).k_eff
                 for axial in ("vacuum", "periodic")))
    print("axial leakage, pcm", method, "S_N", round(sn), "free", round(free), "limited", round(limited))
    assert free - sn > 3 * abs(limited - sn)


@pytest.mark.parametrize("method", METHODS)
def test_a_limit_above_every_coefficient_changes_nothing(method):
    core, cls = _core(False), METHODS[method]
    kw = dict(symmetrize=False) if method == "sdp3" else {}
    k = _k(cls, core, **kw)
    assert _k(cls, core, axial_diffusion_limit=1.0, **kw) == pytest.approx(k, abs=1e-12)
    assert abs(_k(cls, core, axial_diffusion_limit=0.4) - k) > 1e-3


def test_the_limit_is_a_smaller_axial_d():
    """A homogeneous stack between lateral mirrors with the limit L is the one
    of a material with D = L, end faces included."""
    grid = TriGrid((2, 2, 2, 12), SIDE, HEIGHT)
    bc = ("reflective", "reflective", "vacuum")

    def k(material, **kw):
        return TriDiffusionEigenSolver(grid, [material], bc=bc, device=DEVICE, **kw).solve(**TOL).k_eff
    assert k(FUEL, axial_diffusion_limit=0.3) == pytest.approx(
        k(FUEL.replace(diffusion=[0.3])), abs=1e-10)
    assert abs(k(FUEL) - k(FUEL.replace(diffusion=[0.3]))) > 1e-3


def test_sp1_is_diffusion_with_a_limit_too():
    """The coupled Marshak end faces take the limit as the Robin ones do."""
    core = _core(True)
    limit = np.where(core[2] == 1, WIDTH / 3, np.inf)
    a, b = (_k(cls, core, axial_diffusion_limit=limit)
            for cls in (TriDiffusionEigenSolver, TriSP1EigenSolver))
    assert a == pytest.approx(b, abs=1e-9)


@pytest.mark.parametrize("method", ["diffusion", "sp3", "sdp2"])
def test_a_refined_core_keeps_it(reactor, method):
    """refine(levels=0) is the raster as a mesh: the same k with the limit, the
    adjoint's too; with hanging nodes a transient starts at the steady k. Broken on
    purpose: end faces without the limit, k off by 3.6e-3; side faces with it, 4e-4."""
    k = reactor.steady(method, device=DEVICE, **TOL).k_eff
    mesh = reactor.refine(levels=0)
    np.testing.assert_array_equal(mesh.axial_diffusion_limit[0], np.where(
        reactor.material_map.reshape(-1)[mesh.parent] == 1, WIDTH / 3, np.inf))
    assert mesh.steady(method, device=DEVICE, **TOL).k_eff == pytest.approx(k, abs=1e-8)
    assert mesh.steady(method, device=DEVICE, adjoint=True, **TOL).k_eff == pytest.approx(k, abs=1e-8)
    assert abs(mesh.steady(method, device=DEVICE,
                           solver_kwargs=dict(axial_diffusion_limit=None)).k_eff - k) > 0.05
    split = reactor.refine(where=["air"], levels=1)
    run = split.transient(0.02, 0.01, method=method, device=DEVICE)
    fine = split.steady(method, device=DEVICE, **TOL).k_eff
    assert abs(fine - k) < 0.05 and run.k0 == pytest.approx(fine, abs=1e-7)
    np.testing.assert_allclose(run.power, 1.0, atol=3e-5)


def test_refusals():
    plane = TriGrid((4, 4, 2), SIDE)
    with pytest.raises(ValueError, match="prism"):
        TriDiffusionEigenSolver(plane, [FUEL], axial_diffusion_limit=1.0)
    with pytest.raises(ValueError, match="positive"):
        TriSP3UEigenSolver(*_core(False), axial_diffusion_limit=-1.0)
    from garnet import Grid, SP3UEigenSolver
    with pytest.raises(ValueError, match="prisms and meshes"):
        SP3UEigenSolver(Grid((4, 4, 4), (10.0, 10.0, 10.0)), [FUEL], axial_diffusion_limit=1.0)


def _reactor(limit):
    from garnet import Kinetics, ThermalMaterial, TriReactor
    grid, materials, mmap = _core(True)
    out = TriReactor(grid, materials, mmap, bc="vacuum", mask_bc="vacuum",
                     kinetics=Kinetics(velocities=[1e6], beta=[0.0065], decay=[0.08]))
    if limit:
        out.axial_diffusion_limit = np.where(mmap == 1, WIDTH / 3, np.inf)
    solid = ThermalMaterial(name="solid", conductivity=0.3, heat_capacity=3.0)
    return out.configure_thermal([solid, solid], total_power=1e3, thermal_bc=1e-2,
                                 thermal_mask_bc=1e-2)


@pytest.fixture(scope="module")
def reactor():
    return _reactor(True)


@pytest.mark.parametrize("method", ["diffusion", "sp3", "sdp1", "sdp2", "sdp3"])
def test_a_transient_has_the_limit_of_its_steady_state(reactor, method):
    """k0 is the steady k and an undisturbed core stays at P = 1. Broken on
    purpose (steps without the limit): P falls by more than 1e-2 in 0.03 s;
    a start without it is 6000 pcm away. The start is converged tightly: an
    error dk of k0 moves P by -dk / beta (measured)."""
    k = reactor.steady(method, device=DEVICE, **TOL).k_eff
    run = reactor.transient(0.03, 0.01, method=method, device=DEVICE, steady_kwargs=TOL)
    assert run.k0 == pytest.approx(k, abs=1e-7)
    np.testing.assert_allclose(run.power, 1.0, atol=3e-6)
    off = reactor.transient(0.01, 0.01, method=method, device=DEVICE,
                            solver_kwargs=dict(axial_diffusion_limit=None))
    assert abs(off.k0 - k) > 0.05


@pytest.mark.parametrize("method", ["diffusion", "sp3"])
def test_quasi_static_runs_have_it(reactor, method):
    from garnet import QuasiStatic, TimeControl
    k = reactor.steady(method, device=DEVICE, **TOL).k_eff
    run = reactor.transient(0.03, 0.01, method=method, device=DEVICE,
                            time=TimeControl(quasistatic=QuasiStatic()))
    assert run.k0 == pytest.approx(k, abs=1e-7)
    np.testing.assert_allclose(run.power, 1.0, atol=1e-5)


def test_coupled_runs_have_it(reactor):
    k = reactor.steady(device=DEVICE, **TOL).k_eff
    steady = reactor.coupled_steady(device=DEVICE)
    assert steady.k_eff == pytest.approx(k, abs=1e-7)              # no feedback here
    run = reactor.coupled_transient(0.02, 0.01, device=DEVICE)
    np.testing.assert_allclose(run.power, 1.0, atol=1e-5)
    assert abs(_reactor(False).coupled_steady(device=DEVICE).k_eff - k) > 0.05


def test_a_reactivity_worth_has_it(reactor):
    more = reactor.with_materials({"fuel": FUEL.replace(sigma_a=[0.0202])})
    exact = 1e5 * (1 / reactor.steady(device=DEVICE, **TOL).k_eff
                   - 1 / more.steady(device=DEVICE, **TOL).k_eff)
    worth = reactor.reactivity_worth(more)
    assert worth.first_order_pcm == pytest.approx(exact, rel=2e-2)
