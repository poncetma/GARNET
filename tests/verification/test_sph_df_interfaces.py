"""Hybrid SPH-DF with discontinuity factors on the surfaces between zones.

Reference: S_N (corner SCB) on a fine raster of a core with six control drums.
Each drum has a core, one ring zone (no sectors) and an absorber-free outer
layer. The coarse node must reproduce k, the rate of EVERY zone (also those
without an SPH factor) and the currents. A drum smeared over its whole hexagon
has no solution: it cannot leak as much as the reference.
"""

import numpy as np
import pytest

from garnet import (HexLattice, PWR_TWO_GROUP, TriSNTransportSolver, flux_weighted_homogenize,
                    sph_bcf_correct)
from garnet.equivalence import (SphDfNode, drum_core_zones, inherit_zones,
                                reference_interface_currents, zone_interfaces)
from garnet.pin_power import tri_cell_centroids
from test_equivalence import ABS, CORNERS, REFL

TIGHT = dict(tol_k=1e-10, tol_source=1e-9)


def _lattice(refine, angle):
    lat = HexLattice(pitch=10.0, refine=refine).set_disk(1, PWR_TWO_GROUP).set_ring(2, REFL)
    for rc in CORNERS:
        lat.set_drum(rc, REFL, ABS, 3.5, 4.5, 90.0, angle)
    return lat


@pytest.fixture(scope="module")
def case():
    lat = _lattice(4, 30.0)
    node = lat.build()
    zones, cells, boundary, _ = drum_core_zones(lat, node, n_sectors=1)
    p = _lattice(8, 30.0).build()
    solver = TriSNTransportSolver(p.grid, p.materials, p.material_map, active=p.active,
                                  mix_material=p.mix_material, mix_weight=p.mix_weight,
                                  scheme="scb", scb_form="corner", engine="levels", n_polar=1,
                                  n_azi=12, device="cpu")
    ref = solver.solve(**TIGHT)
    assert ref.converged
    fine = inherit_zones(zones, cells, tri_cell_centroids(p.raster), p.grid.shape, p.active,
                         p.mix_material, np.unique(p.mix_material[p.mix_material >= 0]))
    hm, flux, volume = flux_weighted_homogenize(
        ref.flux, p.materials, p.material_map, fine.region_map, cell_volume=p.grid.cell_volume,
        mix_material=p.mix_material, mix_weight=p.mix_weight,
        mix_region_map=fine.mix_region_map)
    return dict(node=node, zones=zones, solver=solver, ref=ref, fine=fine, hm=hm,
                flux=flux, volume=volume, boundary=boundary)


def _correct(c, variant, **options):
    zones, node = c["zones"], c["node"]
    nonfuel = [z for z in range(1, zones.n_zones) if not zones.fuel[z]]
    pairs = zone_interfaces(zones, node.active, nonfuel if variant == "hybrid" else None)
    net, out = reference_interface_currents(c["solver"], c["ref"], c["fine"], pairs, c["boundary"])
    model = SphDfNode.raster(zones, c["boundary"], node.grid, node.active,
                             mix_weight=node.mix_weight, device="cpu", tol=TIGHT, interfaces=pairs)
    mask = zones.fuel if variant == "hybrid" else np.zeros(zones.n_zones, bool)
    result = sph_bcf_correct(c["hm"], c["flux"], out, model, region_volume=c["volume"],
                             sph_regions=mask, reference_interface_current=net, **options)
    return result, model, net, out


@pytest.mark.parametrize("variant", ["hybrid", "df"])
def test_reproduces_k_every_rate_and_every_current(case, variant):
    c = case
    r, model, net, out = _correct(c, variant, tol=1e-6, max_iter=150, depth=40)
    assert r.converged, r.residual
    assert r.k_eff == pytest.approx(c["ref"].k_eff, abs=2e-6)
    flux, k, leak, current, _ = model(r.corrected_materials, r.bcf, r.log_df)
    scale = (c["volume"] @ c["flux"]).sum() / (c["volume"] @ flux).sum()
    live = c["volume"] > 0                      # zone 0 is the void
    np.testing.assert_allclose((r.factors * flux * scale)[live], c["flux"][live], rtol=5e-4)
    top = np.abs(net).max()
    np.testing.assert_allclose(current * scale, net, atol=1e-4 * top)
    np.testing.assert_allclose(leak * scale, out, rtol=5e-4)
    # the factors do something: without them k and the rates are far off
    plain, k0, *_ = model(c["hm"])
    plain = plain * (c["volume"] @ c["flux"]).sum() / (c["volume"] @ plain).sum()
    assert abs(k0 - c["ref"].k_eff) > 1e-4
    assert np.abs(plain / np.where(c["flux"] > 0, c["flux"], 1.0) - 1)[live].max() > 0.01
    if variant == "df":
        assert np.all(r.factors == 1.0)
    else:
        assert np.all(r.factors[~c["zones"].fuel] == 1.0)
        assert np.abs(np.log(r.factors[c["zones"].fuel])).max() > 1e-3


def test_a_drum_smeared_over_its_hexagon_has_no_solution(case):
    """The boundary factor runs to its cap with the leakage still short: the
    reason for the outer layer. The solver reports it as not converged."""
    from garnet.equivalence import NodeCells, boundary_zones, site_zones
    from garnet.hexraster import cell_sites
    lat = _lattice(4, 30.0)
    node = lat.build()
    cells = NodeCells.from_raster(node.raster, node.active)
    rows, cols = cell_sites(node.raster, lat.pitch)
    fuel = [rc for rc, m in lat._sites.items() if np.any(np.asarray(m.nu_sigma_f) > 0)]
    zones = site_zones(cells, rows, cols, {rc: "hex" for rc in lat._sites}, fuel)
    p = _lattice(8, 30.0).build()
    fine = inherit_zones(zones, cells, tri_cell_centroids(p.raster), p.grid.shape, p.active)
    hm, flux, volume = flux_weighted_homogenize(
        case["ref"].flux, p.materials, p.material_map, fine.region_map,
        cell_volume=p.grid.cell_volume, mix_material=p.mix_material, mix_weight=p.mix_weight,
        mix_region_map=np.where(np.asarray(p.mix_material) >= 0, fine.region_map, -1))
    c = dict(case, zones=zones, fine=fine, hm=hm, flux=flux, volume=volume,
             boundary=boundary_zones(zones, cells), node=node)
    c["node"].mix_weight = None
    r = _correct(c, "hybrid", tol=3e-6, max_iter=60, depth=20)[0]
    assert not r.converged and r.bcf.max() > 100 and r.residual > 1e-3
