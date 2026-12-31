"""Analysis workflows on models and results (model-API overhaul P3).

Each call wraps one low-level function and must give exactly what that
function gives on the same arrays and solvers (the raw call is made by hand
here). Each also runs a broken variant -- the ingredient the wrapper is
responsible for removed or swapped -- and records how far it then misses:

* reactivity_worth: first order agrees with 1/k - 1/k' to O(delta^2) (error
  ratio ~100 for delta / 10); forward and adjoint swapped is refused.
* effective_kinetics: the forward flux used as the importance changes beta_eff.
* pin_powers / power_at: the layer argument reaches the reconstruction.
* homogenize: r-z cells weighted by their annular volumes, not by 1.
* sph: SPH reproduces the reference k; no correction misses it.
* noise: a material-named source equals the grid-shaped source on its cells.
* drum_worth / critical_angle: one build per angle; angles restored.
"""

import os

import numpy as np
import pytest

from garnet import (PWR_TWO_GROUP, CylindricalModel, HexLattice, Kinetics, Material, Model,
                    SN)
from garnet.benchmarks import hpmr_problem
from garnet.noise import NoiseSolver, NoiseSource
from garnet.perturbation import first_order_reactivity
from garnet.pin_power import reconstruct_pin_powers, sample_power_shape
from garnet.quasistatic import project_effective_kinetics
from garnet import DiffusionEigenSolver
from garnet.sph import flux_weighted_homogenize, region_average, sph_correct
from garnet.tri_sn import TriSNTransportSolver, sn_effective_kinetics

TOL = dict(tol_k=1e-10, tol_source=1e-9)
#: the S_N effective-kinetics case runs on GARNET_TEST_DEVICE ("gpu" in a GH200 job)
DEVICE = os.environ.get("GARNET_TEST_DEVICE", "cpu")


def _close(a, b):
    """Bit for bit on the CPU; to 1e-9 on a GPU (atomic-add round-off)."""
    if DEVICE == "cpu":
        assert a == b
    else:
        assert a == pytest.approx(b, rel=1e-9)
REFL = Material(name="refl", diffusion=[1.3, 0.3], sigma_a=[0.001, 0.02],
                nu_sigma_f=[0.0, 0.0], sigma_s=[[0.0, 0.03], [0.0, 0.0]])
ABS = Material(name="b4c", diffusion=[1.0, 0.3], sigma_a=[0.05, 0.5],
               nu_sigma_f=[0.0, 0.0], sigma_s=[[0.0, 0.01], [0.0, 0.0]])
KIN = Kinetics(velocities=[2.0e7, 2.2e5], beta=[0.0065], decay=[0.08])
POISON = PWR_TWO_GROUP.replace(name="poisoned")


def _core():
    return (Model(size=(60.0, 60.0), cells=(20, 20)).fill(REFL)
            .add_box(PWR_TWO_GROUP, x=(0, 40), y=(0, 40))
            .add_box(POISON, x=(15, 27), y=(15, 27))
            .set_boundary(x=("reflective", "vacuum"), y=("reflective", "vacuum"))
            .set_kinetics(KIN))


def _poisoned(model, delta):
    sa = np.asarray(POISON.sigma_a) * np.array([1.0, 1.0 + delta])
    return model.with_materials({"poisoned": POISON.replace(sigma_a=list(sa))})


# ------------------------------------------------------- reactivity_worth
def test_reactivity_worth_is_the_raw_perturbation_and_second_order_exact():
    model = _core()
    fwd = model.steady(device="cpu", **TOL)
    adj = model.steady(device="cpu", adjoint=True, **TOL)
    errors = []
    for delta in (0.1, 0.01):
        changed = _poisoned(model, delta)
        worth = model.reactivity_worth(changed, forward=fwd, adjoint=adj, exact=True,
                                       tol_k=1e-11, tol_source=1e-10)
        raw = first_order_reactivity(model._eigen_solver(device="cpu"), fwd.raw, adj.raw,
                                     changed._eigen_solver(device="cpu")) * 1e5
        assert worth.first_order_pcm == raw
        assert worth.first_order_pcm < 0 and worth.exact_pcm < 0     # more absorption
        errors.append(abs(worth.first_order_pcm - worth.exact_pcm))
    assert errors[0] / errors[1] > 30          # O(delta^2): measured ratio 91
    # Broken on purpose: the forward solve passed as the importance.
    with pytest.raises(ValueError, match="adjoint solve"):
        model.reactivity_worth(_poisoned(model, 0.1), forward=fwd, adjoint=fwd)
    swapped = first_order_reactivity(model._eigen_solver(device="cpu"), fwd.raw, fwd.raw,
                                     _poisoned(model, 0.1)._eigen_solver(device="cpu")) * 1e5
    good = model.reactivity_worth(_poisoned(model, 0.1), forward=fwd, adjoint=adj)
    assert abs(swapped - good.first_order_pcm) > 0.05 * abs(good.first_order_pcm)


def test_reactivity_worth_refuses_a_different_problem():
    model = _core()
    with pytest.raises(ValueError, match="boundary"):
        model.reactivity_worth(_core().set_boundary("vacuum"))
    with pytest.raises(ValueError, match="same grid"):
        model.reactivity_worth(Model(size=(60.0, 60.0), cells=(10, 10)).fill(REFL))


# ------------------------------------------------------ effective kinetics
def test_effective_kinetics_is_the_raw_projection():
    model = _core()
    fwd = model.steady(device="cpu", **TOL)
    adj = model.steady(device="cpu", adjoint=True, **TOL)
    ek = fwd.effective_kinetics(adj)
    raw = project_effective_kinetics(model._eigen_solver(device="cpu"), fwd.raw, adj.raw, KIN)
    assert ek.beta_total == raw.beta_total and ek.generation_time == raw.generation_time
    # Broken on purpose: the forward flux as the importance (unweighted). With
    # one delayed family and one spectrum beta_eff = beta either way; the
    # generation time is where the weighting shows (33.5 us adjoint-weighted,
    # 8.5 us unweighted).
    flat = project_effective_kinetics(model._eigen_solver(device="cpu"), fwd.raw, fwd.raw, KIN)
    assert abs(flat.generation_time / ek.generation_time - 1.0) > 0.5


def test_sn_effective_kinetics_needs_the_kept_solvers():
    p = hpmr_problem(2, drums=30.0, data="placeholder")
    core = p.to_model().set_kinetics(Kinetics(velocities=[2.0e7, 2.2e5], beta=[0.0065],
                                              decay=[0.08]))
    quad = SN(n_polar=2, n_azi=4, scheme="scb")
    tol = dict(tol_k=1e-8, tol_source=1e-7)
    fwd = core.steady("sn", device=DEVICE, transport=quad, keep_solver=True, **tol)
    adj = core.steady("sn", device=DEVICE, adjoint=True, transport=quad, keep_solver=True, **tol)
    ek = fwd.effective_kinetics(adj)
    raw = sn_effective_kinetics(fwd.solver, fwd.raw, adj.solver, adj.raw, core.kinetics)
    _close(ek.beta_total, raw.beta_total)
    _close(ek.generation_time, raw.generation_time)
    plain = core.steady("sn", device=DEVICE, transport=quad, **tol)
    with pytest.raises(ValueError, match="keep_solver"):
        plain.effective_kinetics(adj)


# ------------------------------------------------------------- pin powers
@pytest.fixture(scope="module")
def core3d():
    reactor = (HexLattice(pitch=10.0, refine=2).set_disk(1, PWR_TWO_GROUP)
               .extrude(100.0, 4, boundary="vacuum").build())
    return reactor, reactor.steady(device="cpu", **TOL)


def test_pin_powers_and_power_at_are_the_raw_reconstruction(core3d):
    reactor, result = core3d
    sites = np.array([[0.0, 0.0], [10.0, 0.0]])
    pins = np.array([[0.0, 0.0], [2.5, 0.0]])
    form = np.array([1.2, 0.8])
    for layer in (None, 1, "integrate"):
        power, xy = result.pin_powers(sites, pins, form, layer=layer)
        raw, raw_xy = reconstruct_pin_powers(reactor.raster, result.flux, reactor.materials,
                                             reactor.material_map, sites, pins, form,
                                             active=reactor.active, layer=layer)
        np.testing.assert_array_equal(power, raw)
        np.testing.assert_array_equal(xy, raw_xy)
    at = result.power_at(sites, layer=2)
    np.testing.assert_array_equal(at, sample_power_shape(
        reactor.raster, result.flux, reactor.materials, reactor.material_map, sites,
        active=reactor.active, layer=2))
    # Broken on purpose: the layer not passed through (end layer vs middle).
    assert np.abs(result.power_at(sites, layer=0) / at - 1.0).max() > 0.1
    with pytest.raises(ValueError, match="raster"):
        _core().steady(device="cpu").pin_powers(sites, pins, form)


# ------------------------------------------------------ homogenize and SPH
def _rz(cells=(30, 6)):
    poison = Material(name="poison", diffusion=[1.15, 0.55], sigma_a=[0.009, 0.12],
                      nu_sigma_f=[0, 0], sigma_s=[[0, 0.03], [0, 0]])
    model = (CylindricalModel(radius=90.0, height=60.0, cells=cells)
             .fill(PWR_TWO_GROUP).add_box(poison, r=(30.0, 60.0)))
    return model.set_boundary(r="vacuum", z="reflective")


def test_homogenize_weights_rz_cells_by_their_volumes():
    model = _rz()
    result = model.steady(device="cpu", **TOL)
    regions = model.material_map
    hom = result.homogenize(regions)
    region = regions.reshape(model.grid.shape)
    mats, rflux, rvol = flux_weighted_homogenize(result.flux, model.materials, region, region,
                                                 cell_volume=model.grid.cell_volumes)
    np.testing.assert_array_equal(hom.region_flux, rflux)
    np.testing.assert_array_equal(hom.region_volume, rvol)
    # one material per region: homogenization returns the materials themselves
    for h, m in zip(hom.materials, model.materials):
        np.testing.assert_allclose(h.sigma_a, m.sigma_a, rtol=1e-12)
    # Broken on purpose: unit cell volumes on the r-z grid.
    _, unit, _ = flux_weighted_homogenize(result.flux, model.materials, region, region)
    assert np.abs(unit / hom.region_flux - 1.0).max() > 0.05


def test_sph_is_the_raw_correction_and_improves_the_coarse_model():
    fine = _rz((60, 12))
    reference = fine.steady(device="cpu", **TOL)
    hom = reference.homogenize(fine.material_map)
    coarse_grid = _rz((15, 3)).grid
    region = _rz((15, 3)).material_map.reshape(coarse_grid.shape)
    bc = (("reflective", "vacuum"), "reflective", "reflective")
    coarse = Model.from_grid(coarse_grid, hom.materials, region, bc=bc)
    # normalization="flux-volume" (2026-12-16): the model-level default became
    # "none" with k_ref = the reference k on this R-Z model (SPH-DF on a leaking
    # 2-D TriReactor); this test compares with the raw sph_correct, whose own
    # default stays flux-volume, so it asks for that normalization explicitly.
    out = coarse.sph(reference, fine.material_map, tol=1e-9,
                     normalization="flux-volume", **TOL)

    def solve(materials):                      # the hand-written closure of test_sph
        r = DiffusionEigenSolver(coarse_grid, materials, material_map=region, bc=bc,
                                 device="cpu").solve(**TOL)
        return region_average(r.flux_numpy, region,
                              cell_volume=coarse_grid.cell_volumes), r.k_eff

    raw = sph_correct(hom.materials, None, hom.region_flux, solve,
                      region_volume=hom.region_volume, tol=1e-9)
    assert out.converged and raw.converged
    np.testing.assert_allclose(out.factors, raw.factors, rtol=1e-11)
    k_sph = out.model.steady(device="cpu", **TOL).k_eff
    assert k_sph == pytest.approx(out.k_eff, abs=1e-8)
    # Flux-volume SPH preserves region rates, not the boundary leakage, so k
    # is closer but not exact. Broken on purpose (no correction): farther.
    plain = coarse.steady(device="cpu", **TOL).k_eff
    assert abs(k_sph - reference.k_eff) < abs(plain - reference.k_eff)


# -------------------------------------------------------------------- noise
def test_material_named_noise_source_is_the_grid_shaped_one():
    model = _core()
    omega = 2 * np.pi * 1.0
    named = model.noise(omega, {"poisoned": NoiseSource(d_sigma_a=[0.0, 1e-3])},
                        device="cpu", tol=1e-10)
    names = [m.name for m in model.materials]
    cells = (model._map == names.index("poisoned")).astype(complex)
    raw = NoiseSolver(model.grid, model.materials, model._map, kinetics=KIN,
                      bc=model.boundary_conditions, device="cpu").solve(
        NoiseSource(d_sigma_a=[None, 1e-3 * cells]), omega, tol=1e-10)
    expected = np.asarray(raw.d_flux_numpy())
    np.testing.assert_array_equal(np.asarray(named.d_flux_numpy()), expected)
    # Broken on purpose: the source on the fuel instead of the poisoned box.
    wrong = model.noise(omega, {PWR_TWO_GROUP.name: NoiseSource(d_sigma_a=[0.0, 1e-3])},
                        device="cpu", tol=1e-10)
    rel = np.abs(np.asarray(wrong.d_flux_numpy()) - expected).max() / np.abs(expected).max()
    assert rel > 0.1
    with pytest.raises(ValueError, match="names no material"):
        model.noise(omega, {"fuel": NoiseSource(d_sigma_a=[0.0, 1e-3])}, device="cpu")


# ------------------------------------------------------------- drum sweeps
def _drum_lattice():
    lat = HexLattice(pitch=10.0, refine=2).set_disk(1, PWR_TWO_GROUP).set_ring(2, REFL)
    for rc in [(2, 0), (0, 2), (-2, 2), (-2, 0), (0, -2), (2, -2)]:
        lat.set_drum(rc, REFL, ABS, 3.5, 4.5, 90.0, 10.0)
    return lat


def test_drum_worth_builds_each_angle_and_restores_the_drums():
    lat = _drum_lattice()
    curve = lat.drum_worth([0.0, 90.0, 180.0], device="cpu", tol_k=1e-10, tol_source=1e-9)
    for angle, k in zip(curve.angles, curve.k_eff):
        ref = _drum_lattice()
        for rc in list(ref._drums):
            ref.set_drum_angle(rc, angle)
        assert k == ref.build().steady(device="cpu", tol_k=1e-10, tol_source=1e-9).k_eff
    assert all(d["angle_deg"] == 10.0 for d in lat._drums.values())
    # Broken on purpose (a stale build would give zero worth): turning the
    # drums out must raise k by a real amount.
    assert curve.worth_pcm[0] == 0.0 and curve.worth_pcm[-1] > 100


def test_critical_angle_finds_the_angle_of_a_known_k():
    lat = _drum_lattice()
    curve = lat.drum_worth([70.0], device="cpu", tol_k=1e-11, tol_source=1e-10)
    found = lat.critical_angle((0.0, 180.0), target_k=float(curve.k_eff[0]), device="cpu",
                               tol_angle=1e-4)
    assert found.angle_deg == pytest.approx(70.0, abs=0.05)
    assert all(d["angle_deg"] == 10.0 for d in lat._drums.values())
    with pytest.raises(ValueError, match="same sign"):
        lat.critical_angle((0.0, 180.0), target_k=5.0, device="cpu")
