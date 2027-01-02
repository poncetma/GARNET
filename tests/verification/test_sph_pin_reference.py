"""SPH-DF fitted to a reference with its pins resolved, on a mesh of its own (2027-01-02): zone-wise data only
(garnet.ZoneReference), from one solution or a 3-D one corrected with the mesh refinement of 2-D ones."""

import numpy as np
import pytest

from garnet import SN, ArcSphTable, ZoneReference, arc_drum_zones, zones_at
from garnet.benchmarks import hpmr_problem
from garnet.benchmarks.hpmr import DRUM_BE, FUEL, PITCH, hpmr_drum_specs

MESH = dict(data="placeholder", mesh="conforming", sectors=24, absorber_rings=1, size=4.0)
SOLVE = dict(device="cpu", transport=SN(n_polar=1, n_azi=4), keep_solver=True, tol_k=1e-9, tol_source=1e-8)


@pytest.fixture(scope="module")
def plane():
    core = hpmr_problem(2, drums=90.0, **MESH)
    zones = arc_drum_zones(core, hpmr_drum_specs(90.0), PITCH, body=DRUM_BE, merge="rotation")
    found = {}
    for refine in (4, 6):
        pins = hpmr_problem(refine, drums=90.0, pins=True, **MESH)
        where = zones_at(core.mesh, zones.regions, pins.mesh.centroid)
        result = pins.to_model().steady("sn", **SOLVE)
        found[refine] = (pins, where, result, ZoneReference.of(result, where))
    return core, zones, found


def test_the_zones_of_the_fine_mesh_have_the_same_volume(plane):
    core, zones, found = plane
    own = np.bincount(zones.regions, weights=core.mesh.area)
    for pins, where, _, ref in found.values():
        np.testing.assert_allclose(ref.volume, np.bincount(where, weights=pins.mesh.area))
        fuel = [z for z, k in enumerate(zones.keys) if k[1] == FUEL]
        np.testing.assert_allclose(ref.volume[fuel], own[fuel], rtol=1e-9)
        assert np.abs(ref.volume / own - 1).max() < 0.35                 # rows of cells at the edge differ


def test_the_zone_data_are_in_balance(plane):
    """Production over losses gives k: no leakage or reaction is missing."""
    for _, _, result, ref in plane[2].values():
        assert abs(ref.balance_k / result.k_eff - 1) < 1e-6
        assert 0.0 < ref.current.sum() < 0.5


def test_diffusion_fitted_to_pins_has_their_k_and_powers(plane, tmp_path):
    core, zones, found = plane
    pins, where, result, ref = found[6]
    model = core.to_model()
    coarse = model.with_zones(zones.regions, ref)
    fit = coarse.sph(ref, zones.regions, device="cpu", boundary_regions=zones.boundary, follow=zones.follow,
                     streaming=zones.streaming, depth=10, max_iter=120, tol=1e-5, tol_k=1e-9, tol_source=1e-8)
    assert fit.converged
    k = fit.model.steady(device="cpu", tol_k=1e-9, tol_source=1e-8)
    plain = model.steady(device="cpu", tol_k=1e-9, tol_source=1e-8).k_eff
    print("pins", result.k_eff, "fitted", k.k_eff, "homogenized diffusion", plain, "solves", fit.iterations)
    assert abs(k.k_eff / result.k_eff - 1) < 2e-4 and abs(plain / result.k_eff - 1) > 2e-3
    # the table takes the assemblies' constants from the pins, and keeps them through a file
    fuel = {z: ref.materials[z] for z, key in enumerate(zones.keys) if key[1] == FUEL}
    table = ArcSphTable().add(90.0, zones, fit, constants=fuel)
    table.save(tmp_path / "t.npz")
    for t in (table, ArcSphTable.load(tmp_path / "t.npz")):
        assert abs(t.model(90.0, core, zones).steady(device="cpu", tol_k=1e-9, tol_source=1e-8).k_eff / k.k_eff - 1) < 1e-4
    without = ArcSphTable().add(90.0, zones, fit).model(90.0, core, zones).steady(device="cpu").k_eff
    assert abs(without / k.k_eff - 1) > 2e-3


def test_the_mesh_correction_turns_the_coarse_solution_into_the_fine_one(plane, tmp_path):
    """Applied to the 2-D solution itself the ratios must give the fine one, constants, fluxes, leakage and k; zones
    outside ``core`` stay, and half a correction is none."""
    _, zones, found = plane
    coarse, fine = found[4][3], found[6][3]
    every = np.arange(len(zones.keys))
    got = coarse.refined(coarse, fine, every, np.ones(every.size, bool))
    np.testing.assert_allclose(got.flux, fine.flux, rtol=0.02)           # the zones' volumes differ a little
    np.testing.assert_allclose(got.flux / got.flux[0], fine.flux / fine.flux[0], rtol=1e-9)
    for a, b in zip(got.materials, fine.materials):
        np.testing.assert_allclose(a.sigma_a, b.sigma_a, rtol=1e-9)
        np.testing.assert_allclose(a.sigma_s, b.sigma_s, rtol=1e-9, atol=1e-14)
    assert abs(got.k_eff / fine.k_eff - 1) < 1e-12 and abs(coarse.k_eff / fine.k_eff - 1) > 1e-4
    same = coarse.refined(coarse, fine, every, np.zeros(every.size, bool))
    np.testing.assert_allclose(same.flux, coarse.flux, rtol=1e-12)
    got.save(tmp_path / "r.npz")
    again = ZoneReference.load(tmp_path / "r.npz")
    np.testing.assert_array_equal(again.flux, got.flux)
    np.testing.assert_array_equal(again.materials[3].sigma_s, got.materials[3].sigma_s)


def test_the_pin_core_in_layers_holds_what_the_uniform_one_holds():
    """Every pin on the arc mesh in 3-D: fissile content and, in the fuel hexagons, the reflectors' content (heat pipes
    above the fuel) of the core on uniform prisms."""
    from garnet.hexraster import point_sites
    opt = dict(drums=90.0, pins=True, data="placeholder", central="air")
    mesh = hpmr_problem(4, [0, 10, 20, 60, 100, 140, 180, 190, 200], mesh="conforming", sectors=24, absorber_rings=1,
                        size=6.0, **opt)
    even = hpmr_problem(4, 10, **opt)
    inside = np.where(even.active, even.material_map, -1)
    fuel = np.unique(np.column_stack(point_sites(mesh.mesh.centroid[:, :2], PITCH))[
        np.array([np.any(m.nu_sigma_f) for m in mesh.materials])[mesh.cell_material]], axis=0)
    sites = np.column_stack(point_sites(mesh.mesh.centroid[:, :2], PITCH))
    hexes = (sites[:, None] == fuel[None]).all(axis=2).any(axis=1)
    z, where = mesh.mesh.centroid[:, 2], np.asarray(even.raster.material_map) == FUEL
    for low, high, layers in ((0, 20, [0]), (20, 180, range(1, 9)), (180, 200, [9])):
        for name in ("sigma_a", "nu_sigma_f", "sigma_t"):
            value = np.array([getattr(m, name) for m in mesh.materials])
            part = hexes & (z > low) & (z < high)
            got = (value[mesh.cell_material[part]] * mesh.mesh.area[part, None]).sum(axis=0)
            value = np.array([getattr(m, name) for m in even.materials])
            want = sum(value[inside[..., k][where]].sum(axis=0) for k in layers) * float(even.grid.cell_volume)
            np.testing.assert_allclose(got, want, rtol=1e-9, atol=1e-12)


def test_2d1d_on_a_mesh_with_columns_without_nodal_flux():
    """20 layers overflowed in the second outer until 2027-01-02: node averages of zero or less gave a drift of 1e295."""
    from garnet import SN2D1D
    core = hpmr_problem(2, 20, drums=90.0, pins=True, central="air", data="placeholder", mesh="conforming", sectors=24,
                        absorber_rings=1, size=8.0).to_model()
    r = core.steady("sn-2d1d", device="cpu", tol_k=1e-3, tol_source=1e-2, max_outer=8,
                    transport=SN2D1D(n_polar=1, n_azi=4, axial="sp3", axial_discretization="nodal"))
    assert np.all(np.isfinite(np.asarray(r.flux))) and abs(r.k_eff - 1.2176) < 0.01
