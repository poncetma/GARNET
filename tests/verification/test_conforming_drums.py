"""Drum hexagons meshed along the absorber arc (garnet.drum_mesh.conform_drums)."""
import math

import numpy as np
import pytest

from garnet import SN, HexLattice, Material
from garnet.drum_mesh import conform_drums, correct_absorber, refine_drum_band

PITCH, INNER, OUTER, ARC = 12.0, 4.7, 5.7, 90.0
FUEL = Material(diffusion=[1.3, 0.5], sigma_a=[0.010, 0.085], nu_sigma_f=[0.006, 0.135],
                sigma_s=[[0.0, 0.020], [0.0, 0.0]], chi=[1.0, 0.0], name="fuel")
BODY = Material(diffusion=[1.1, 0.7], sigma_a=[0.0002, 0.001], nu_sigma_f=[0.0, 0.0],
                sigma_s=[[0.0, 0.030], [0.0, 0.0]], chi=[1.0, 0.0], name="body")
BLACK = Material(diffusion=[0.6, 0.05], sigma_a=[0.05, 6.0], nu_sigma_f=[0.0, 0.0],
                 sigma_s=[[0.0, 0.001], [0.0, 0.0]], chi=[1.0, 0.0], name="absorber")


def _lattice(refine, angle, site=(0, 0)):
    """Seven hexagons, one of them a drum."""
    lat = HexLattice(pitch=PITCH, refine=refine).set_disk(1, FUEL)
    lat.set_drum(site, BODY, BLACK, INNER, OUTER, ARC)
    lat.set_drum_angle(site, angle)
    return lat


def _conformed(refine, angle, site=(0, 0), **kw):
    lat = _lattice(refine, angle, site)
    core = lat.build()
    return conform_drums(core.raster, core.materials, lat.drum_specs(), PITCH, **kw)


def _k(problem):
    r = problem.to_model().steady("sn", device="cpu", tol_k=1e-9, tol_source=1e-8,
                                  transport=SN(scheme="scb", n_polar=1, n_azi=12))
    assert r.converged
    return r.k_eff


@pytest.mark.parametrize("angle,sectors,rings", [(15.0, 24, 1), (180.0, 48, 3), (90.0, 96, 5)])
def test_areas_and_materials(angle, sectors, rings):
    q = _conformed(2, angle, (0, 1), sectors=sectors, absorber_rings=rings)
    names = np.array([m.name for m in q.materials])[q.cell_material]
    area = {n: q.mesh.area[names == n].sum() for n in ("fuel", "body", "absorber")}
    hexagon = PITCH ** 2 * math.sqrt(3) / 2
    arc = math.radians(ARC) / 2 * (OUTER ** 2 - INNER ** 2)
    assert area["absorber"] == pytest.approx(arc, rel=1e-12)
    assert area["body"] == pytest.approx(hexagon - arc, rel=1e-12)
    assert area["fuel"] == pytest.approx(6 * hexagon, rel=1e-12)
    # the arc points where the spec says (at 180 degrees it crosses the x axis)
    (d,) = q.drums
    xy = q.mesh.centroid[names == "absorber"] - d["centre"]
    w = q.mesh.area[names == "absorber"]
    middle = math.atan2(w @ xy[:, 1], w @ xy[:, 0])
    assert math.cos(middle - d["arc_az"]) == pytest.approx(1.0, abs=1e-12)
    assert (np.hypot(*xy.T) > INNER).all() and (np.hypot(*xy.T) < OUTER).all()
    assert q.mix_material is None


def test_refusals():
    with pytest.raises(ValueError, match="multiple of 12"):
        _conformed(2, 0.0, sectors=32)


@pytest.mark.parametrize("angle", [7.0, 180.3, 359.9])
def test_any_angle_mixes_only_the_ends_of_the_arc(angle):
    """24 sectors of 15 degrees: only the two that an end crosses are mixed, one cell per
    absorber ring. Broken on purpose: covered shares rounded to 0 or 1 leave no mixed cell."""
    q = _conformed(2, angle, (0, 1), sectors=24, absorber_rings=3)
    (d,) = q.drums
    absorber = np.where(q.cell_material == d["absorber_id"], 1.0, q.mix_weight)
    assert ((absorber > 0) & (absorber < 1)).sum() == 2 * 3
    area = absorber * q.mesh.area
    assert area.sum() == pytest.approx(math.radians(ARC) / 2 * (OUTER ** 2 - INNER ** 2), rel=1e-12)
    x, y = area @ (q.mesh.centroid - d["centre"])
    turned = math.atan2(y, x) - d["arc_az"]
    assert abs(math.degrees(math.remainder(turned, 2 * math.pi))) < 0.05


def test_blend_keeps_mesh_and_map_while_the_drum_turns():
    a, b = (_conformed(2, x, (0, 1), sectors=24, absorber_rings=2, blend=True) for x in (0.0, 41.0))
    assert np.array_equal(a.cell_material, b.cell_material)
    assert np.array_equal(a.mesh.coords, b.mesh.coords)
    assert not np.array_equal(a.mix_weight, b.mix_weight)
    # on sector lines the same core as without it
    assert _k(a) == pytest.approx(_k(_conformed(2, 0.0, (0, 1), sectors=24, absorber_rings=2)), abs=2e-8)


def _diffusion(problem):
    r = problem.to_model().steady("diffusion", device="cpu", tol_k=1e-9, tol_source=1e-8)
    assert r.converged
    return -1e5 / r.k_eff


def test_the_absorber_does_not_depend_on_its_rings_in_diffusion():
    """One ring against 24, drum in the middle of a small core: 970 pcm apart with
    correct_absorber, 9200 without it (2 rings: 160 and 5400)."""
    def spread(corrected):
        a, b = (_conformed(2, 0.0, sectors=48, absorber_rings=n) for n in (1, 24))
        return abs(_diffusion(corrected(a)) - _diffusion(corrected(b)))
    plain, right = spread(lambda q: q), spread(correct_absorber)
    assert right < 0.15 * plain, (right, plain)


@pytest.mark.parametrize("method", ["diffusion", "sn"])
def test_small_rotations_are_smooth(method):
    """Between two sector lines (24 sectors, 15 degrees) against the parabola through three
    of them, in pcm: linear mix 1150 off in diffusion and 650 in S_N, corrected 130 and 42."""
    solve = _diffusion if method == "diffusion" else (lambda q: -1e5 / _k(q))
    kw = dict(sectors=24, absorber_rings=2)
    def off(corrected):
        rho = {a: solve(corrected(_conformed(2, a, (0, 1), **kw))) for a in (75.0, 90.0, 105.0, 94.0, 97.5, 101.0)}
        line = np.polyfit([-15, 0, 15], [rho[a] for a in (75.0, 90.0, 105.0)], 2)
        return max(abs(rho[a] - np.polyval(line, a - 90)) for a in (94.0, 97.5, 101.0))
    plain, right = off(lambda q: q), off(correct_absorber)
    assert right < 0.2 * plain, (right, plain)


def test_correct_absorber_leaves_transport_alone_on_sector_lines():
    """S_N reads no diffusion coefficient: the same k. The gap's limit holds around the drum
    only, not in the same material elsewhere."""
    q = _conformed(2, 15.0, (0, 1), sectors=24, absorber_rings=2)
    fixed = correct_absorber(q)
    assert _k(fixed) == pytest.approx(_k(q), abs=2e-8)
    assert np.array_equal(fixed.material_slot[fixed.cell_material], q.cell_material)
    from garnet.benchmarks import hpmr_problem
    from garnet.benchmarks.hpmr import CENTRAL, GAP_AXIAL_LIMIT
    core = hpmr_problem(2, mesh="conforming", sectors=24, absorber_rings=2)
    air = core.material_slot[core.cell_material] == CENTRAL
    D = np.array([m.diffusion[5] for m in core.materials])[core.cell_material]
    middle = np.hypot(*core.mesh.centroid.T) < 16.0
    assert (D[air & ~middle] <= GAP_AXIAL_LIMIT + 1e-12).all() and (air & ~middle).sum() > 200
    assert (D[air & middle] > 30.0).all()
    plain = hpmr_problem(2, mesh="conforming", sectors=24, absorber_rings=2, corrected=False)
    assert plain.material_slot is None and len(plain.materials) == 6


def test_symmetry_of_the_core():
    """A drum in the middle of six equal hexagons turned to 60 and 180 degrees: the same
    core. If the arc is not carried across the x axis, half of it is missing at 180."""
    k = [_k(_conformed(2, a, sectors=24, absorber_rings=2)) for a in (0.0, 60.0, 180.0)]
    assert k[1:] == pytest.approx([k[0]] * 2, abs=2e-8)


def test_the_volume_mixed_raster_converges_to_it():
    """Drum next to the core centre, arc inwards. Extrapolated (second order here, first
    order for the blended arc) the two agree to 0.0002; the raster itself is 0.0017 off at
    refine 12. An arc one sector too wide misses by 0.0011."""
    def mixed(refine):
        lat = _lattice(refine, 0.0, (0, 1))
        core = lat.build()
        return _k(refine_drum_band(core.raster, core.materials, lat.drum_specs(), levels=0))
    a, b = (_k(_conformed(n, 0.0, (0, 1), sectors=48, absorber_rings=4)) for n in (4, 8))
    c, d = mixed(8), mixed(12)
    conformed, blended = b + (b - a) / 3, d + (d - c) / (12 / 8 - 1)
    assert conformed == pytest.approx(blended, abs=4e-4)
    assert conformed - d > 1.2e-3


def test_hpmr_problem():
    """The wrapper: twelve arcs of the VTB size at their angles, on the pins' core too."""
    from garnet.benchmarks.hpmr import (DRUM_ABSORBER, DRUM_ABSORBER_INNER, DRUM_RADIUS,
                                        HPMR_FUEL_SITES, PITCH as CORE_PITCH)
    from garnet.benchmarks import hpmr_problem
    angles = 15.0 * np.arange(12)
    core = hpmr_problem(4, drums=angles, pins=True)
    for q in (hpmr_problem(4, drums=angles, mesh="conforming", data="placeholder", sectors=48,
                           absorber_rings=2),
              hpmr_problem(4, drums=angles, pins=True, mesh="conforming", sectors=48,
                           absorber_rings=2)):
        arcs = q.mesh.area[q.material_slot[q.cell_material] == DRUM_ABSORBER].sum()
        assert arcs == pytest.approx(12 * math.pi / 4 * (DRUM_RADIUS ** 2 - DRUM_ABSORBER_INNER ** 2))
        assert q.refine == 4 and len(q.drums) == 12
    fissile = np.array([m.nu_sigma_f.sum() > 0 for m in q.materials])[q.cell_material]
    raster = np.array([m.nu_sigma_f.sum() > 0 for m in core.materials])[core.material_map]
    assert fissile.sum() == raster.sum() > 90 * len(HPMR_FUEL_SITES)
    hexagon = CORE_PITCH ** 2 * math.sqrt(3) / 2
    assert q.mesh.area.sum() == pytest.approx(55 * hexagon)


def test_undershoot_in_the_absorber_keeps_the_cmfd():
    """HP-MR, drums out: SCB undershoots zero in the B4C by 1e-8 of the peak flux. 20 outers;
    not converged after 60 when one such cell discarded the whole CMFD (before 2026-12-28)."""
    from garnet.benchmarks import hpmr_problem
    from garnet.benchmarks.hpmr_core_pins import hpmr_pin_core_materials
    from garnet.mesh_sn import MeshSNTransportSolver
    materials, _ = hpmr_pin_core_materials("g11", "outscatter")
    q = hpmr_problem(2, drums=180.0, mesh="conforming", data=materials, sectors=48,
                     absorber_rings=3)
    m = q.to_model()
    s = MeshSNTransportSolver(m.mesh, m._materials, m._cellmat, bc=m._face_bc, n_polar=1,
                              n_azi=12, scheme="scb", device="cpu")
    r = s.solve(tol_k=1e-7, tol_source=1e-6, max_outer=30)
    assert np.asarray(r.flux).min() < 0.0
    assert r.converged, r.outer_iterations
