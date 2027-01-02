"""The HP-MR as published (``geometry="published"``, the default since
2026-12-30): central cell, drum hexagons and upper reflector as in the Virtual
Test Bed inputs (ANL/NEAMS-24/3).

Until then the central cell was graphite, and nothing compared the core with
the published k and drum worth: every reference was GARNET's own S_N on the
same geometry (docs/qa/hpmr_modelling_review_2026-12.md, section 8).

Areas are checked against the hexagon and the circles, with one tracer group
per material, not against the code that computes them. Broken on purpose: with
the absorber weight of the rim cells not corrected for their share of air, the
B4C area misses by more than 1 % (limit 1e-8).
"""
import math

import numpy as np
import pytest

from garnet import HexLattice
from garnet.benchmarks import hpmr as H
from garnet.benchmarks.hpmr_assembly import _PIN_LAYERS, pin_materials_builtin
from garnet.benchmarks import hpmr_problem
from garnet.benchmarks.hpmr_core_pins import hpmr_pin_core_materials
from garnet.drum_mesh import DrumRims, pure_absorber
from garnet.materials import Material

HEX = math.sqrt(3) / 2 * H.PITCH ** 2
DISK = math.pi * H.DRUM_RADIUS ** 2
ARC = math.pi / 4 * (H.DRUM_RADIUS ** 2 - H.DRUM_ABSORBER_INNER ** 2)
PUBLISHED = {H.CENTRAL: 12 * (HEX - DISK), H.DRUM_ABSORBER: 12 * ARC, H.DRUM_BE: 12 * (DISK - ARC)}
FORMER = {H.DRUM_ABSORBER: 12 * ARC, H.DRUM_BE: 12 * (HEX - ARC)}


def _tracers(n=6):
    """One group per material: the total of group i is the share of material i."""
    out = []
    for i in range(n):
        t = np.full(8, 1e-3)
        t[i] += 1.0
        out.append(Material(name=f"m{i}", diffusion=1 / (3 * t), sigma_a=t, nu_sigma_f=t,
                            sigma_s=np.zeros((8, 8)), total=t))
    return out


def _areas(materials, cell_material, mix_material, mix_weight, area, drums):
    """{material: area in the drum hexagons, cm2}."""
    share = np.array([np.asarray(m.sigma_t) - 1e-3 for m in materials])
    cells = share[cell_material[drums]]
    if mix_weight is not None:
        w = mix_weight[drums][:, None]
        cells = (1 - w) * cells + w * share[np.maximum(mix_material[drums], 0)]
    total = (np.broadcast_to(area, drums.shape)[drums][:, None] * cells).sum(axis=0)
    return {i: a for i, a in enumerate(total) if a > 1e-6}


def _raster_areas(p, layer=None):
    f = (lambda a: a) if layer is None else (lambda a: None if a is None else a[..., layer])
    return _areas(p.materials, f(p.material_map), f(p.mix_material), f(p.mix_weight),
                  math.sqrt(3) / 4 * p.raster.side ** 2, p.raster.material_map == H.DRUM_BE)


def _mesh_areas(p):
    from garnet.hexraster import point_sites
    rows, cols = point_sites(np.asarray(p.mesh.centroid)[:, :2], H.PITCH)
    drums = np.isin(rows * 100 + cols, [r * 100 + c for r, c in H.HPMR_DRUM_SITES])
    return _areas(p.materials, p.cell_material, p.mix_material, p.mix_weight,
                  np.asarray(p.mesh.area), drums)


def _lattice(angle, refine=3):
    m, lat = _tracers(), HexLattice(H.PITCH, refine)
    lat.set_site((0, 0), m[H.CENTRAL])
    lat.set_sites(H.HPMR_FUEL_SITES, m[H.FUEL]).set_sites(H.HPMR_BE_SITES, m[H.BE_REFLECTOR])
    for s in H.HPMR_DRUM_SITES:
        lat.set_drum(s, m[H.DRUM_BE], m[H.DRUM_ABSORBER], H.DRUM_ABSORBER_INNER, H.DRUM_RADIUS,
                     90.0, angle, outside=m[H.CENTRAL])
    return lat


def _same(found, expected, atol=1e-8 * 12 * HEX):
    assert set(found) == set(expected)
    for i, a in expected.items():
        assert found[i] == pytest.approx(a, abs=atol), i


@pytest.mark.parametrize("refine, angle", [(3, 0.0), (3, 37.0), (8, 37.0)])
def test_the_drum_hexagons_hold_the_published_areas(refine, angle):
    m = _tracers()
    _same(_raster_areas(hpmr_problem(refine, drums=angle, data=m or "placeholder")), PUBLISHED)
    _same(_raster_areas(hpmr_problem(refine, drums=angle, data=m or "placeholder",
                                     geometry="former")),
          FORMER)
    _same(_raster_areas(hpmr_problem(refine, 10, drums=angle, data=_tracers(7)), 0),
          PUBLISHED)


@pytest.mark.parametrize("angle", [0.0, 37.0])
def test_so_do_the_refined_and_the_conforming_mesh(angle):
    _same(_mesh_areas(hpmr_problem(3, drums=angle, mesh="local", data=_tracers(), levels=1)), PUBLISHED)
    conforming = hpmr_problem(3, drums=7.5 * round(angle / 7.5), mesh="conforming", corrected=False, data=_tracers())
    assert conforming.mix_material is None and len(conforming.materials) == 6
    _same(_mesh_areas(conforming), PUBLISHED, atol=1e-6 * 12 * HEX)     # nodes rounded to 1e-6 cm


def test_the_smeared_and_the_painted_drum():
    m = _tracers()
    _same(_raster_areas(hpmr_problem(4, drums=0.0, data=m or "placeholder", absorber="smeared")), PUBLISHED)
    p = hpmr_problem(24, drums=0.0, data=m or "placeholder", absorber="raster")
    in_drums = H.hpmr_raster(24, np.zeros(12), paint_absorber=False).material_map == H.DRUM_BE
    air = (p.material_map[in_drums] == H.CENTRAL).mean() * 12 * HEX
    assert air == pytest.approx(PUBLISHED[H.CENTRAL], rel=0.05)          # by centroid: a staircase


def test_a_lattice_with_a_material_around_its_drums_is_the_same_core():
    for angle in (0.0, 37.0):
        ours = hpmr_problem(3, drums=angle, data=_tracers())
        model = _lattice(angle).build()
        share = [np.array([np.asarray(m.sigma_t) for m in x.materials]) for x in (ours, model)]
        cell = [(1 - x.mix_weight[..., None]) * s[x.material_map]
                + x.mix_weight[..., None] * s[np.maximum(x.mix_material, 0)]
                for x, s in zip((ours, model), share)]
        act = ours.active
        np.testing.assert_allclose(cell[0][act], cell[1][act], atol=1e-9)
        _same(_mesh_areas(_lattice(angle).build_mesh(1)), PUBLISHED)


def test_materials_and_map_do_not_depend_on_the_drum_angle():
    """A drum transient keeps both and moves the weights alone."""
    a, b = (hpmr_problem(4, drums=x, data="placeholder") for x in (0.0, 131.0))
    np.testing.assert_array_equal(a.material_map, b.material_map)
    assert [m.name for m in a.materials] == [m.name for m in b.materials]
    for x, y in zip(a.materials, b.materials):
        np.testing.assert_array_equal(x.sigma_t, y.sigma_t)
    assert not np.array_equal(a.mix_weight, b.mix_weight)
    assert a.mix_weight.max() <= 1.0


def test_an_uncorrected_absorber_weight_is_seen(monkeypatch):
    real = DrumRims.cell

    def broken(self, V, centre, radius, body, absorber, weight):
        i, m, _ = real(self, V, centre, radius, body, absorber, weight)
        return i, m, weight if m >= 0 else 0.0
    monkeypatch.setattr(DrumRims, "cell", broken)
    found = _raster_areas(hpmr_problem(3, drums=0.0, data=_tracers()))
    assert abs(found[H.DRUM_ABSORBER] / PUBLISHED[H.DRUM_ABSORBER] - 1) > 0.01


def test_the_axial_reflectors():
    r, m = 4, _tracers(8)
    new, old = (hpmr_problem(r, 10, drums=180.0, data=m[:n], geometry=g)
                for n, g in ((8, "published"), (7, "former")))
    centre, fuel = (new.raster.material_map == i for i in (H.CENTRAL, H.FUEL))
    assert np.all(new.material_map[centre] == H.CENTRAL)
    assert np.all(old.material_map[centre][:, [0, 9]] == H.AXIAL_REFLECTOR)
    assert np.all(new.material_map[fuel][:, 0] == H.AXIAL_REFLECTOR)
    assert np.all(new.material_map[fuel][:, 9] == H.UPPER_REFLECTOR)
    assert np.all(old.material_map[fuel][:, 9] == H.AXIAL_REFLECTOR)


@pytest.mark.parametrize("geometry", H.GEOMETRIES)
def test_every_material_has_its_own_name(geometry):
    """Named regions, thermal and feedback mappings go by name. The upper
    reflector was a second "axial_reflector" when only seven materials came."""
    names = [m.name for m in hpmr_problem(3, 10, drums=30.0, data="placeholder", geometry=geometry).materials]
    assert len(set(names)) == len(names)
    assert any("upper_reflector" in n for n in names) == (geometry == "published")


def test_heat_pipes_go_through_the_upper_reflector():
    """37 pipes and shells in each of the 30 hexagons, only above the fuel."""
    core, pins = _tracers(6), []
    for i in range(6):                     # pin materials: tracers of groups 6 and 7 for the pipe
        t = np.full(8, 1e-3)
        t[{4: 6, 5: 7}.get(i, H.FUEL)] += 1.0
        pins.append(Material(name=f"p{i}", diffusion=1 / (3 * t), sigma_a=t, nu_sigma_f=t,
                             sigma_s=np.zeros((8, 8)), total=t))
    p = hpmr_problem(6, 10, drums=0.0, pins=True, core_materials=core, pin_materials=pins)
    share = np.array([np.asarray(m.sigma_t) - 1e-3 for m in p.materials])
    fuel = p.raster.material_map == H.FUEL
    area = math.sqrt(3) / 4 * p.raster.side ** 2
    layer = [area * share[p.material_map[..., z][fuel]].sum(axis=0) for z in range(10)]
    inner, outer = (_PIN_LAYERS["hp"][i][0] for i in (0, 1))
    pipe, shell = (30 * 37 * math.pi * a for a in (inner ** 2, outer ** 2 - inner ** 2))
    for z in range(1, 10):
        assert layer[z][6:] == pytest.approx([pipe, shell], rel=1e-6)
    assert layer[0][6:] == pytest.approx([0.0, 0.0], abs=1e-6)
    assert layer[9][H.BE_REFLECTOR] == pytest.approx(30 * HEX - pipe - shell, rel=1e-6)
    assert len(p.material_slot) == len(p.materials)


def test_the_builtin_materials():
    f = hpmr_pin_core_materials(geometry="former")[0]
    p = hpmr_pin_core_materials()[0]
    assert np.all(np.asarray(p[H.CENTRAL].sigma_t) < 0.1 * np.asarray(f[H.CENTRAL].sigma_t))
    assert p[H.DRUM_BE].sigma_t == pytest.approx(f[H.DRUM_BE].sigma_t)
    fuel = pin_materials_builtin()[1]
    assert len(H.hpmr_materials_builtin(fuel, three_d=True)) == 8
    assert len(H.hpmr_materials_builtin(fuel, three_d=True, geometry="former")) == 7


def test_the_zones_put_the_air_around_a_drum_in_its_zone():
    from garnet.benchmarks.hpmr import hpmr_assembly_zones, hpmr_drum_sector_zones
    p, q = (hpmr_problem(8, drums=0.0, data="placeholder", geometry=g) for g in H.GEOMETRIES)
    for kw in ({}, dict(merge_drum=True), dict(per_hex=True), dict(merge_drum=True, per_hex=True)):
        a, b = hpmr_assembly_zones(p, **kw), hpmr_assembly_zones(q, **kw)
        assert a.names == b.names
        np.testing.assert_array_equal(a.region_map, b.region_map)
    a, b = hpmr_drum_sector_zones(p)[0], hpmr_drum_sector_zones(q)[0]
    np.testing.assert_array_equal(a.region_map, b.region_map)


def _zone_volumes(zones, problem, cell_volume):
    region = np.asarray(zones.region_map).reshape(-1)
    mix = np.asarray(zones.mix_region_map).reshape(-1)
    w = np.where(mix >= 0, np.asarray(problem.mix_weight).reshape(-1), 0.0)
    v = np.broadcast_to(cell_volume, region.shape)
    return (np.bincount(region, v * (1 - w), zones.n_zones)
            + np.bincount(np.maximum(mix, 0), v * w, zones.n_zones))[1:]


@pytest.mark.parametrize("angle", [120.0, 180.0])
def test_node_and_reference_zones_have_the_same_volumes(angle):
    """On ``pure_absorber`` of both: with the weights of the rim blends an outer
    drum zone is 25 % off at 180 degrees, 6 % at 120."""
    from garnet.equivalence import inherit_zones
    from garnet.pin_power import tri_cell_centroids

    def worst(view):
        q = view(hpmr_problem(4, drums=angle, mesh="local", data="placeholder", levels=1))
        p = view(hpmr_problem(16, drums=angle, data="placeholder"))
        zones, cells, _, _ = H.hpmr_drum_sector_zones(q)
        slot = p.material_slot
        fine = inherit_zones(zones, cells, tri_cell_centroids(p.raster), p.active.shape, p.active,
                             p.mix_material, absorber_ids=np.flatnonzero(slot == H.DRUM_ABSORBER))
        return np.abs(_zone_volumes(zones, q, q.mesh.area)
                      / _zone_volumes(fine, p, p.grid.cell_volume) - 1).max()
    assert worst(pure_absorber) < 1e-9
    assert worst(lambda x: x) > 0.02


def test_the_pure_absorber_is_the_same_core():
    p = hpmr_problem(6, drums=100.0, data=_tracers())
    lattice = _lattice(100.0, 6).build()
    for problem in (p, lattice):
        pure = pure_absorber(problem)
        cell = []
        for x in (problem, pure):
            share = np.array([np.asarray(m.sigma_t) for m in x.materials])
            w = np.asarray(x.mix_weight)[..., None]
            cell.append((1 - w) * share[x.material_map] + w * share[np.maximum(x.mix_material, 0)])
        np.testing.assert_allclose(*cell, atol=1e-10)
        area = (pure.mix_weight * problem.grid.cell_volume).sum()
        assert area == pytest.approx(12 * ARC, rel=1e-10)
    former = hpmr_problem(6, drums=100.0, data="placeholder", geometry="former")
    assert pure_absorber(former) is former


def test_refusals():
    with pytest.raises(ValueError, match="geometry must be"):
        hpmr_problem(6, data="placeholder", absorber="raster", geometry="vtb")
    core = hpmr_problem(3, data="placeholder", geometry="former")
    with pytest.raises(ValueError, match="geometry"):
        H._conforming_problem(core=core)


def test_every_builder_defaults_to_the_published_geometry():
    """All public functions of the HP-MR modules that take ``geometry``."""
    import inspect

    from garnet.benchmarks import hpmr, hpmr_core_pins, hpmr_thermal
    from garnet.benchmarks.hpmr_core import hpmr_core, hpmr_problem
    found = {f.__name__: inspect.signature(f).parameters["geometry"].default
             for f in (hpmr_core, hpmr_problem)}
    for module in (hpmr, hpmr_core_pins, hpmr_thermal):
        for name, function in inspect.getmembers(module, inspect.isfunction):
            parameter = inspect.signature(function).parameters.get("geometry")
            if parameter is not None and parameter.default is not parameter.empty:
                found[name] = parameter.default
    assert {"build_hpmr2d", "build_hpmr3d", "build_hpmr2d_pins", "hpmr_locally_refined_problem",
            "hpmr_conforming_problem"} <= set(found)
    assert set(found.values()) == {"published"}, found


def test_the_pin_resolved_core_has_the_limits_of_the_homogenized_one():
    from garnet.benchmarks import hpmr_problem
    from garnet.benchmarks.hpmr import hpmr_axial_diffusion_limit
    core, pins = hpmr_problem(4, 10, drums=30.0, data="placeholder"), hpmr_problem(4, 10, drums=30.0,
                                                                           pins=True)
    hole = [np.isfinite(hpmr_axial_diffusion_limit(p, pipe=np.inf)[0]) & p.active for p in (core, pins)]
    assert hole[0].any() and np.array_equal(*hole)
    # by default the heat pipes as well (2027-01-01), which the homogenized core does not show
    limited = [np.isfinite(p.axial_diffusion_limit[0]) & p.active for p in (core, pins)]
    assert np.array_equal(limited[0], hole[0]) and np.all(limited[1] >= hole[1]) and limited[1].sum() > hole[1].sum()


def test_no_3d_script_solves_diffusion_without_the_axial_limits():
    """Scripts that take a 3-D core apart for a diffusion or SP_N solver must hand
    over its axial_diffusion_limit; four did not on 2026-12-31."""
    import ast
    import re
    from pathlib import Path
    root = Path(__file__).resolve().parents[2]
    solver = re.compile(r"TriDiffusionEigenSolver|TriSD?P\w*EigenSolver|TransientSolver")
    seen, missing = 0, []
    for folder in ("examples", "tools", "garnet/benchmarks", "vv"):
        for path in sorted((root / folder).rglob("*.py")):
            text = path.read_text(encoding="utf-8")
            if "hpmr_problem" not in text and "_extruded_problem" not in text:
                continue
            calls = [(getattr(node.func, "id", getattr(node.func, "attr", "")), node)
                     for node in ast.walk(ast.parse(text)) if isinstance(node, ast.Call)]
            if not any(name.startswith("_extruded") or name == "hpmr_problem"
                       and (len(n.args) > 1 or any(k.arg == "layers" for k in n.keywords))
                       for name, n in calls):
                continue
            for name, node in calls:
                if solver.fullmatch(name):
                    seen += 1                             # a ** argument counts as given
                    if not {"axial_diffusion_limit", None} & {k.arg for k in node.keywords}:
                        missing.append(f"{path.relative_to(root)}:{node.lineno}")
    assert seen >= 5 and not missing, missing
