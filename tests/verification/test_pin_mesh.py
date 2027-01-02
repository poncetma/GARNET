"""The HP-MR's fuel assemblies meshed along their pins (2027-01-02): exact areas, one material a cell, and a k near the converged
one on few cells."""

import math

import numpy as np
import pytest

from garnet.benchmarks import hpmr_problem
from garnet.benchmarks.hpmr import PITCH
from garnet.benchmarks.hpmr_assembly import _PIN_LAYERS
from garnet.pin_mesh import pin_cells

MESH = dict(drums=90.0, pins=True, data="placeholder", mesh="conforming", sectors=24, absorber_rings=1, size=6.0)


def _area(v):
    x, y = np.asarray(v).T
    return 0.5 * float(np.sum(x * np.roll(y, -1) - y * np.roll(x, -1)))


@pytest.fixture(scope="module")
def assembly():
    pins = hpmr_problem(4, drums=90.0, pins=True, data="placeholder").pins
    xy, kind = np.asarray(pins.xy), np.asarray(pins.kind)
    own = np.asarray(pins.assembly) == 0
    return xy[own] - xy[own].mean(axis=0), kind[own]


@pytest.mark.parametrize("sectors, rings", [(6, (1, 1)), (12, (1, 1)), (12, (2, 2)), (24, (1, 2))])
def test_the_cells_tile_the_hexagon_and_hold_the_circles_areas(assembly, sectors, rings):
    xy, kind = assembly
    circles = [[r for r, _ in _PIN_LAYERS[k]] for k in kind]
    cells = pin_cells(xy, circles, (0.0, 0.0), PITCH, sectors, *rings)
    area = np.array([_area(v) for v, *_ in cells])
    assert area.min() > 0.0                                              # none turned over
    assert abs(area.sum() / (math.sqrt(3.0) / 2.0 * PITCH ** 2) - 1) < 1e-12
    pin, region = np.array([c[1] for c in cells]), np.array([c[2] for c in cells])
    for p in range(len(xy)):
        inside = 0.0
        for i, r in enumerate(circles[p]):
            inside += area[(pin == p) & (region == i)].sum()
            assert abs(inside / (math.pi * r * r) - 1) < 1e-12


def test_a_pin_that_leaves_its_cell_is_refused(assembly):
    xy, kind = assembly
    with pytest.raises(ValueError, match="beyond its cell"):
        pin_cells(xy, [[1.16]] * len(xy), (0.0, 0.0), PITCH, 12)


def test_the_core_has_the_rasters_content_without_blended_cells():
    core, raster = hpmr_problem(4, pin_sectors=6, **MESH), hpmr_problem(4, **MESH)
    assert not any("pin-blend" in core.materials[i].name for i in np.unique(core.cell_material))
    assert any("pin-blend" in raster.materials[i].name for i in np.unique(raster.cell_material))
    for name in ("sigma_a", "nu_sigma_f", "sigma_t"):
        a, b = ((np.array([getattr(m, name) for m in p.materials])[p.cell_material] * p.mesh.area[:, None]).sum(axis=0)
                for p in (core, raster))
        np.testing.assert_allclose(a, b, rtol=1e-9)


def test_in_layers_the_heat_pipes_go_on_above_the_fuel():
    core = hpmr_problem(4, [0, 20, 60, 100, 140, 180, 200], central="air", pin_sectors=6, **MESH)
    n, z = core.mesh.n_cells // 6, core.mesh.centroid[:, 2]
    names = np.array([m.name for m in core.materials])[core.cell_material]
    pipe = np.array(["heatpipe" in s for s in names])
    assert not pipe[z < 20].any() and pipe[z > 180].sum() == pipe[(z > 60) & (z < 100)].sum() > 0
    fuel = np.array([bool(np.any(m.nu_sigma_f)) for m in core.materials])[core.cell_material]
    assert not fuel[(z < 20) | (z > 180)].any() and fuel[n:2 * n].any()
    limit = core.axial_diffusion_limit
    assert np.all(np.isfinite(limit[:, pipe])) and np.all(limit[:, pipe] < 5.0)


def test_s_n_on_the_pin_mesh_ends_and_is_near_the_finer_one():
    """The minimum-degree ordering of the acceleration's factors did not end on this mesh."""
    from garnet import SN
    k = [hpmr_problem(4, pin_sectors=n, **MESH).to_model().steady(
        "sn", device="cpu", transport=SN(n_polar=1, n_azi=4), tol_k=1e-5, tol_source=1e-4).k_eff for n in (6, 12)]
    assert abs(k[0] / k[1] - 1) < 5e-4
