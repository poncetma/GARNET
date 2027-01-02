"""HP-MR heat-pipe microreactor core on a body-fitted triangular mesh (2D
radial slice, or full 3D as extruded triangular prisms).

Assembly-level radial model of the ANL/INL HP-MR reference microreactor (the
NEAMS Virtual Test Bed model; Stauff et al., "High Fidelity Multiphysics
Modeling of a Heat-Pipe Microreactor using BlueCrab", NSE 2024): 2 MWt, 30
hexagonal TRISO fuel assemblies around a central shutdown-rod cell, ringed by
12 beryllium reflector hexes alternating with 12 rotating control drums, all
on a 26.752 cm flat-to-flat lattice. Geometry decoded from the VTB Serpent
model (microreactors/mrad/Serpent_Model/serpent_input.i): fuel fills hex
rings 1-2 plus the twelve ring-3 edge cells; the six ring-3 corner sites
(80.256 cm from centre) and six ring-4 mid-edge sites (92.67 cm) hold the
drums; twelve ring-4 sites hold the Be hexes. Each drum is a beryllium
cylinder of radius 13.25 cm carrying a 1 cm thick B4C absorber layer
(12.25-13.25 cm) spanning a 90 degree arc; rotating the arc toward the core
inserts negative reactivity. The central cell and the space between a drum and
its hexagon are air with 1 % steel. Vacuum boundary outside (the surrounding
air is treated as void). Until 2026-12-30 the central cell was graphite and the
drum hexagons beryllium up to their corners: ``geometry="former"``
(:data:`GEOMETRIES`).

The core is rasterized onto the structured triangular lattice exactly like
the VVER-440 benchmark (6 r^2 triangles per hex at refinement r); the drum
circle and its absorber arc are painted per-triangle inside the drum's hex
cell, so the arc resolution follows the mesh refinement (r >= 4 recommended,
r >= 6 for drum-worth studies).

Cross sections are two-group PLACEHOLDERS with plausible magnitudes for a
graphite/YH2-moderated TRISO core with Be reflector and B4C arcs -- good for
exercising geometry, symmetry and drum-worth behaviour, not for predicting
k_eff. Swap in SPH-corrected constants (e.g. read with garnet.femffusion) via
the ``materials`` argument, ordered as ``MATERIAL_NAMES``.

Reference concept and VTB geometry: Stauff et al., Nuclear Science and
Engineering (2024), doi:10.1080/00295639.2024.2375175.
"""

from __future__ import annotations

import functools
import math
import warnings
from dataclasses import dataclass, replace

import numpy as np

from ..backend import asnumpy
from ..drum_mesh import DrumRims, TriMeshProblem, pure_absorber, refine_drum_band
from ..equivalence import EquivalenceZones
from ..griffin_xs import TRANSPORT_CORRECTION
from ..hexraster import (TriRaster, cell_sites, hex_site_xy, point_sites,
                         rasterize_hex_sites)
from ..materials import Kinetics, Material
from ..tri import TriGrid

PITCH = 26.752            # cm, assembly flat-to-flat / lattice spacing
DRUM_RADIUS = 13.25       # cm, drum outer radius
DRUM_ABSORBER_INNER = 12.25   # cm, B4C layer inner radius
DRUM_ARC_HALF_DEG = 45.0  # B4C arc spans +-45 deg about its facing direction
#: B4C arc area over the drum hex area. The 90 deg annular arc (12.25-13.25
#: cm) lies wholly inside the hex (13.25 cm < 13.376 cm inradius), so this is
#: the absorber fraction of a drum hex homogenized as one material.
DRUM_ARC_AREA_FRACTION = ((math.pi / 4.0) * (DRUM_RADIUS ** 2 - DRUM_ABSORBER_INNER ** 2)
                          / (math.sqrt(3.0) / 2.0 * PITCH ** 2))
CORE_HEIGHT = 160.0       # cm, fueled length
AXIAL_REFLECTOR_HEIGHT = 20.0  # cm, Be slab above and below the fuel
TOTAL_HEIGHT = CORE_HEIGHT + 2 * AXIAL_REFLECTOR_HEIGHT

# Axial (R, C) hex sites, decoded from the VTB Serpent 13x13 core lattice.
# x = PITCH * (C + R/2), y = PITCH * sqrt(3)/2 * R.
_FUEL_SITES = [
    (-3, 1), (-3, 2), (-2, -1), (-2, 0), (-2, 1), (-2, 2), (-2, 3),
    (-1, -2), (-1, -1), (-1, 0), (-1, 1), (-1, 2), (-1, 3),
    (0, -2), (0, -1), (0, 1), (0, 2),
    (1, -3), (1, -2), (1, -1), (1, 0), (1, 1), (1, 2),
    (2, -3), (2, -2), (2, -1), (2, 0), (2, 1), (3, -2), (3, -1),
]
_BE_SITES = [
    (-4, 1), (-4, 3), (-3, -1), (-3, 4), (-1, -3), (-1, 4),
    (1, -4), (1, 3), (3, -4), (3, 1), (4, -3), (4, -1),
]
# Drum sites: 6 ring-3 corners (outward azimuth 0, 60, ... deg), then 6
# ring-4 mid-edges (30, 90, ... deg). Order fixes the per-drum angle indexing.
_DRUM_SITES = [
    (0, 3), (3, 0), (3, -3), (0, -3), (-3, 0), (-3, 3),
    (2, 2), (4, -2), (2, -4), (-2, -2), (-4, 2), (-2, 4),
]

# Stable public geometry metadata for examples and downstream diagnostics.
# Keep the private lists for compatibility with the internal raster builders,
# but expose immutable tuples so example code does not depend on internals.
HPMR_FUEL_SITES = tuple(_FUEL_SITES)
HPMR_BE_SITES = tuple(_BE_SITES)
HPMR_DRUM_SITES = tuple(_DRUM_SITES)

# material_map indices; keep in sync with _placeholder_materials().
VOID, FUEL, CENTRAL, BE_REFLECTOR, DRUM_BE, DRUM_ABSORBER, AXIAL_REFLECTOR = range(7)
#: published 3-D geometry only: beryllium with the heat pipes above the fuel
UPPER_REFLECTOR = 7
MATERIAL_NAMES = ("void", "fuel", "central", "be_reflector", "drum_be",
                  "drum_absorber")
MATERIAL_NAMES_3D = MATERIAL_NAMES + ("axial_reflector",)

# Graphite-moderated thermal system, one delayed family (placeholder values).
HPMR_KINETICS = Kinetics(velocities=[1.1e7, 3.0e5], beta=[0.0065], decay=[0.078])

# Griffin/YakXs library material IDs for the HP-MR (VTB mrad Serpent model).
_XS_FUEL_COMPACT, _XS_MODERATOR, _XS_GRAPHITE = 801, 802, 803
_XS_BERYLLIUM, _XS_DRUM_BE, _XS_DRUM_B4C = 805, 810, 811
_XS_HEATPIPE, _XS_MOD_SHELL, _XS_HP_SHELL, _XS_CENTRAL = 815, 816, 817, 820

# Fuel-assembly volume fractions, from the Serpent 19x19 pin lattice (63 fuel,
# 27 moderator, 37 heat-pipe pins; pin radii 1.0 / 0.825(+0.92 shell) /
# 0.97(+1.07 shell) cm) over the 26.752 cm assembly hex; graphite monolith is
# the balance. Used to flat-flux-homogenize the pin materials into one
# assembly material (the pre-SPH homogenization).
_ASSEMBLY_VOLUME_FRACTIONS = {
    _XS_FUEL_COMPACT: 0.3193, _XS_MODERATOR: 0.0931, _XS_MOD_SHELL: 0.0227,
    _XS_HEATPIPE: 0.1765, _XS_HP_SHELL: 0.0383, _XS_GRAPHITE: 0.3501,
}


#: The descriptions of the core outside the fuel, the ``geometry`` of the
#: builders. "published" (default since 2026-12-30): the Virtual Test Bed
#: inputs (ANL/NEAMS-24/3). The central cell is air with 1 % steel (library
#: material 820) over the full height, so is what lies in the drum hexagons
#: outside the drums' circles, and in 3-D the heat pipes go on through the upper
#: reflector. "former": the central cell a graphite block with beryllium above
#: and below, the drum hexagons beryllium up to their corners, no heat pipes in
#: the reflector. The 3-D core with pins (S_N, refine 8) has k = 0.956 / 1.062
#: with the drums in / out and a worth of 10,409 pcm as published, 0.999 / 1.092
#: and 8,513 pcm in the former geometry; Griffin 0.940 / 1.045 and 10,658.
#: Two details of the Serpent input are left out: its B4C is cut by a plane
#: (+37 pcm of worth), and the core stands in air out to 115 cm (+4 pcm).
GEOMETRIES = ("published", "former")
DEFAULT_GEOMETRY = "published"

#: Share of a drum hexagon outside the drum's circle.
DRUM_OUTSIDE_AREA_FRACTION = 1.0 - (math.pi * DRUM_RADIUS ** 2
                                    / (math.sqrt(3.0) / 2.0 * PITCH ** 2))


def _is_published(geometry):
    if geometry not in GEOMETRIES:
        raise ValueError(f"geometry must be one of {GEOMETRIES}, got {geometry!r}")
    return geometry == "published"


def hpmr_materials_builtin(fuel, three_d=False, transport_correction=TRANSPORT_CORRECTION,
                           absorption="net", geometry=DEFAULT_GEOMETRY):
    """Core material list in MATERIAL_NAMES order, from VENDORED cross sections.

    The structural constants (graphite/central cell, Be reflector, drum body,
    B4C arc) are the same real 11-group ENDF/B-8 data
    :func:`hpmr_endfb8_materials` reads, extracted once into
    ``data/hpmr_core_xs_g11.npz`` -- so a full-core run needs no external
    library file. ``fuel`` is the assembly material, normally the FLUX-weighted
    homogenization of a heterogeneous assembly solve
    (:mod:`garnet.benchmarks.hpmr_assembly`) rather than a flat-flux volume mix.

    What the data carry (since 2026-12-16), by default prepared for diffusion,
    SP_N and isotropic S_N (:func:`garnet.griffin_xs.prepare_material`):

    * net absorption Sigma_t - sum_g' P0(g -> g'), which keeps the Be (n,2n)
      gain (negative in Be's fastest group);
    * the out-scatter transport correction from the library's own P1 moments:
      ``total`` is the transport-corrected total, the within-group P0 is
      lowered by the same amount, D = 1/(3 Sigma_tr), no moments.

    ``fuel`` is prepared the same way if it carries scattering moments (a raw
    blend of library pins, e.g. :func:`garnet.blend.blend_materials`); a fuel
    without moments is taken as given, so it must already be prepared (as
    :func:`garnet.griffin_xs.volume_homogenize` and
    :func:`hpmr_sn_homogenization` return it by default).

    geometry : see :data:`GEOMETRIES`; give the core's builder the same value.
    It decides what the ``central`` slot holds; with ``three_d`` the published
    list has an eighth entry, the upper reflector with its heat pipes.

    The raw data: ``transport_correction=None, absorption="library"`` returns
    the library as stored (TRUE total, D = 1/(3 Sigma_t), library absorption,
    P0-P5 moments): for an anisotropic S_N solve, after
    :func:`garnet.materials.net_absorption`. Before 2026-12-16 that was the
    default. Measured 2026-12-16 (2-D core, polar absorber, diffusion,
    fuel = flat-flux volume mix): the raw data put k higher than the prepared
    data by 1941 pcm with the drums in and 386 pcm with them out at refine 3
    (1967 / 347 at refine 4), and the all-drum worth at 4975 instead of 6530
    pcm (5246 / 6866 at refine 4). Against the pin-resolved anisotropic S_N
    reference with net absorption (:func:`~garnet.benchmarks.hpmr_core_pins.
    hpmr_pin_power_reference`, k = 1.0159931 / 1.1126178, worth 8548 pcm; all in the former geometry) the
    refine-4 diffusion core is still +4421 pcm (in) / +2740 pcm (out) and the
    worth 20 % low (raw data: +6389 / +3087 pcm, 39 % low): what remains is
    diffusion next to the B4C arc and flat-flux homogenization, which SPH
    addresses, not the data.
    """
    import os

    from ..griffin_xs import prepare_material

    published = _is_published(geometry)
    path = os.path.join(os.path.dirname(__file__), "data",
                        "hpmr_core_xs_g11.npz")
    d = np.load(path, allow_pickle=False)

    def mat(mid, name):
        n = str(mid)
        chi = d[f"{n}.chi"]
        raw = Material(name=name, diffusion=d[f"{n}.D"], sigma_a=d[f"{n}.sa"],
                       nu_sigma_f=d[f"{n}.nsf"], sigma_s=d[f"{n}.ss"],
                       chi=chi if chi.sum() > 0 else None,
                       kappa_fission=(d[f"{n}.kf"]
                                      if d[f"{n}.kf"].sum() > 0 else None),
                       sigma_s_moments=(d[f"{n}.ssL"]
                                        if f"{n}.ssL" in d.files else None))
        return prepare_material(raw, transport_correction, absorption)

    G = int(d["G"])
    void = Material(name="void", diffusion=[1.0] * G, sigma_a=[0.0] * G,
                    nu_sigma_f=[0.0] * G, sigma_s=np.zeros((G, G)))
    mats = [void, prepare_material(fuel, transport_correction, absorption),
            mat(_XS_CENTRAL if published else _XS_GRAPHITE, "central"), mat(805, "be_reflector"),
            mat(810, "drum_be"), mat(811, "drum_absorber")]
    if three_d:
        mats.append(mat(805, "axial_reflector"))
        if published:
            from .hpmr_assembly import PIN_XS_IDS, pin_materials_builtin
            pins = dict(zip(PIN_XS_IDS, pin_materials_builtin()))
            mats.append(_upper_reflector(mats[-1], *(
                prepare_material(pins[i], transport_correction, absorption)
                for i in (_XS_HEATPIPE, _XS_HP_SHELL))))
    return mats


def _upper_reflector(beryllium, pipe, shell):
    """A fuel hexagon above the fuel: beryllium with the 37 heat pipes."""
    from ..blend import blend_materials
    f = [_ASSEMBLY_VOLUME_FRACTIONS[i] for i in (_XS_HEATPIPE, _XS_HP_SHELL)]
    return blend_materials([beryllium, pipe, shell], [1.0 - sum(f)] + f, name="upper_reflector")


def hpmr_endfb8_materials(xs_path, grid_index="3 3", three_d=True,
                          sph_fuel=None, transport_correction=TRANSPORT_CORRECTION,
                          absorption="net", geometry=DEFAULT_GEOMETRY) -> list:
    """Real multigroup HP-MR materials from a Griffin/YakXs library.

    Reads the VTB HP-MR cross-section library (e.g.
    ``fullcore_xml_G11_endfb8_ss_tr.xml``, 11-group ENDF/B-8) and returns the
    material list in ``MATERIAL_NAMES_3D`` order, ready for
    ``build_hpmr3d(materials=...)`` / ``build_hpmr2d``. The library's
    ``Total`` is the true total (see :mod:`garnet.griffin_xs`); by default
    (since 2026-12-16) every material is prepared for diffusion, SP_N and
    isotropic S_N as in :func:`hpmr_materials_builtin`: net absorption and the
    out-scatter transport correction from the library's P1 moments (``total``
    transport-corrected, D = 1/(3 Sigma_tr), no moments).
    ``transport_correction=None, absorption="library"`` returns the library
    data as stored (true total, library absorption, moments).

    The fuel assembly is flat-flux-homogenized from its pin constituents (fuel
    compact, YH2 moderator + shell, heat pipe + shell, graphite monolith) via
    :data:`_ASSEMBLY_VOLUME_FRACTIONS` (:func:`garnet.griffin_xs.
    volume_homogenize`, each pin prepared before mixing); reflector, drum
    body, B4C arc and central cell are taken from the library directly. This
    is the *pre-SPH* homogenization -- pass ``sph_fuel`` (per-group
    multipliers from a transport reference) to apply a superhomogenization
    correction to the fuel material.

    geometry : :data:`GEOMETRIES`, as in :func:`hpmr_materials_builtin`.
    grid_index : temperature node of the library to read ("3 3" ~ 800 K, the
                 node nearest the 873 K operating point).
    """
    from ..griffin_xs import prepare_material, read_library, volume_homogenize

    ids = (_XS_FUEL_COMPACT, _XS_MODERATOR, _XS_GRAPHITE, _XS_BERYLLIUM,
           _XS_DRUM_BE, _XS_DRUM_B4C, _XS_HEATPIPE, _XS_MOD_SHELL,
           _XS_HP_SHELL, _XS_CENTRAL)
    published = _is_published(geometry)
    lib = read_library(xs_path, ids, grid_index)
    G = lib[_XS_FUEL_COMPACT].n_groups

    def prep(mid):
        return prepare_material(lib[mid], transport_correction, absorption)

    void = Material(name="void", diffusion=[1.0] * G, sigma_a=[0.0] * G,
                    nu_sigma_f=[0.0] * G, sigma_s=np.zeros((G, G)))
    fuel = volume_homogenize(lib, _ASSEMBLY_VOLUME_FRACTIONS, name="hpmr-fuel-asm",
                             sph_factors=sph_fuel,
                             transport_correction=transport_correction,
                             absorption=absorption)
    mats = [void, fuel,
            prep(_XS_CENTRAL if published else _XS_GRAPHITE),   # central
            prep(_XS_BERYLLIUM),    # radial Be reflector
            prep(_XS_DRUM_BE),      # drum body (Be)
            prep(_XS_DRUM_B4C),     # B4C absorber arc
            ]
    if three_d:
        mats.append(prep(_XS_BERYLLIUM))  # axial Be reflector
        if published:
            mats.append(_upper_reflector(mats[-1], prep(_XS_HEATPIPE), prep(_XS_HP_SHELL)))
    return mats


def _placeholder_materials(three_d: bool = False, geometry: str = DEFAULT_GEOMETRY) -> list:
    """Two-group placeholder set (see module docstring); index = map id."""
    def mat(name, D, sa, nsf=(0.0, 0.0), s12=0.0, chi=None):
        return Material(name=f"hpmr-{name} (placeholder)", diffusion=D,
                        sigma_a=sa, nu_sigma_f=nsf,
                        sigma_s=[[0.0, s12], [0.0, 0.0]],
                        chi=chi if chi is not None else [1.0, 0.0])

    mats = [
        mat("void", [1.0, 1.0], [0.0, 0.0]),
        # TRISO fuel + graphite monolith + YH2 pins + heat pipes, homogenized;
        # nu_sigma_f trimmed so k_eff(drums out) ~ 1.03, the Griffin reference
        mat("fuel", [1.4, 0.9], [0.010, 0.100], nsf=[0.005, 0.1265], s12=0.025),
        # central shutdown-rod cell, rod withdrawn: air with 1 % steel, or
        # (former geometry) a graphite block
        (mat("central", [25.0, 20.0], [0.0001, 0.0015], s12=0.0002) if _is_published(geometry)
         else mat("central", [1.1, 0.7], [0.0004, 0.004], s12=0.030)),
        # beryllium reflector hex / drum body
        mat("be_reflector", [0.60, 0.45], [0.0006, 0.0012], s12=0.055),
        mat("drum_be", [0.60, 0.45], [0.0006, 0.0012], s12=0.055),
        # B4C absorber arc (strong thermal absorber; diffusion-level values)
        mat("drum_absorber", [0.60, 0.30], [0.10, 2.5], s12=0.008),
    ]
    if three_d:
        # axial Be slab; a separate entry so measured data can differ from
        # the radial ring
        mats.append(mat("axial_reflector", [0.60, 0.45], [0.0006, 0.0012],
                        s12=0.055))
    return mats


def hpmr_placeholder_materials(three_d: bool = False,
                               geometry: str = DEFAULT_GEOMETRY) -> list:
    """Return the illustrative HP-MR material set used by simple examples.

    The constants exercise geometry and solver behavior; they are not a
    predictive reactor library. Prefer :func:`hpmr_materials_builtin` for the
    vendored 11-group benchmark data.
    """
    return _placeholder_materials(three_d=three_d, geometry=geometry)


def _drum_geometry(drum_angle_deg):
    """(drum centres, per-drum absorber-arc centre azimuths) at these angles.

    Convention: angle 0 points each drum's B4C arc squarely at the core centre
    (fully inserted), 180 squarely away (fully withdrawn). atan2(y, x) is the
    drum's outward radial azimuth, so the arc centre is that direction rotated by
    180 + angle -- i.e. toward the centre at angle 0, back outward at angle 180.
    Every drum is measured from its own radial line, so a given angle is the same
    physical insertion for all 12 drums.
    """
    drum_xy = [hex_site_xy(R, C, PITCH) for R, C in _DRUM_SITES]
    arc_az = [math.atan2(y, x) + math.radians(180.0 + a)   # 0 = toward centre
              for (x, y), a in zip(drum_xy, drum_angle_deg)]
    return drum_xy, arc_az


def hpmr_raster(refine: int, drum_angle_deg, paint_absorber: bool = True,
                geometry: str = DEFAULT_GEOMETRY) -> TriRaster:
    """Rasterize the radial core (see :mod:`garnet.hexraster`).

    drum_angle_deg : per-drum absorber rotation (12,); 0 = arc facing the core
    centre (inserted), 180 = facing radially outward (withdrawn).
    paint_absorber : if True (default) the B4C arc is stamped by centroid
    (staircase); if False the drum cells stay drum-body Be, for the polar
    volume-mixing path (see :func:`absorber_fraction_map`).
    geometry : with "published" the painted map also has CENTRAL (air) where a
    centroid of a drum hexagon lies outside the drum. The unpainted map is the
    map of the sites in both.
    """
    published = _is_published(geometry)
    site_mat = {(0, 0): CENTRAL}
    site_mat.update({s: FUEL for s in _FUEL_SITES})
    site_mat.update({s: BE_REFLECTOR for s in _BE_SITES})
    site_mat.update({s: DRUM_BE for s in _DRUM_SITES})
    if not paint_absorber:
        return rasterize_hex_sites(site_mat, PITCH, refine)

    drum_index = {s: d for d, s in enumerate(_DRUM_SITES)}
    drum_xy, arc_az = _drum_geometry(drum_angle_deg)
    arc_half = math.radians(DRUM_ARC_HALF_DEG)

    def paint(cx, cy, site, mid):
        """B4C where the centroid falls inside a drum's absorber arc."""
        if mid != DRUM_BE:
            return mid
        d = drum_index[site]
        dx, dy = cx - drum_xy[d][0], cy - drum_xy[d][1]
        rr = math.hypot(dx, dy)
        if published and rr > DRUM_RADIUS:
            return CENTRAL
        if DRUM_ABSORBER_INNER < rr <= DRUM_RADIUS:
            dphi = (math.atan2(dy, dx) - arc_az[d] + math.pi) \
                   % (2 * math.pi) - math.pi
            if abs(dphi) <= arc_half:
                return DRUM_ABSORBER
        return mid

    return rasterize_hex_sites(site_mat, PITCH, refine, paint=paint)


def absorber_fraction_map(raster: TriRaster, drum_angle_deg, samples: int = 10):
    """Per-cell B4C area fraction of each drum's absorber arc.

    The absorber is a polar region -- an annular sector r in
    [DRUM_ABSORBER_INNER, DRUM_RADIUS], azimuth within +-DRUM_ARC_HALF_DEG of
    the (rotated) arc centre. For every triangle within reach of a drum, the
    fraction of the cell area covered by that region is computed exactly
    (closed-form triangle / annular-sector intersection, see
    :func:`garnet.model.annular_sector_fraction`), so the total absorber area is
    the analytic sector area at every refinement. Unlike the centroid raster it
    is non-zero for cells the thin (1 cm) annulus only partly crosses -- so the
    arc is represented (diluted) even when it is thinner than a triangle, and
    the fraction varies smoothly as the drum rotates. Feed the result as
    ``mix_weight`` with ``mix_material`` = DRUM_ABSORBER to volume-mix the
    absorber into the drum-body cells.

    samples : retained for compatibility and ignored. It was the order of a
    barycentric sub-sampling lattice whose vertex/edge points biased the
    absorber area by up to -17%.
    """
    from ..model import annular_sector_fraction

    mmap = raster.material_map
    ni, nj, _ = mmap.shape
    frac = np.zeros((ni, nj, 2), dtype=float)
    drum_xy, arc_az = _drum_geometry(drum_angle_deg)
    drum_xy = np.asarray(drum_xy)
    arc_az = np.asarray(arc_az)
    arc_half = math.radians(DRUM_ARC_HALF_DEG)
    reach2 = (DRUM_RADIUS + raster.side) ** 2

    # Nearest drum of every cell, vectorized; the exact area is computed only
    # for cells within reach of it, cell by cell as before (bit-identical).
    from ..pin_power import tri_cell_centroids
    cen = tri_cell_centroids(raster)                              # (ni, nj, 2, 2)
    d2 = ((cen[..., None, 0] - drum_xy[:, 0]) ** 2 +
          (cen[..., None, 1] - drum_xy[:, 1]) ** 2)               # (ni, nj, 2, drums)
    nearest = d2.argmin(axis=-1)
    near = (mmap != 0) & (d2.min(axis=-1) <= reach2)
    for a, b, t in zip(*np.nonzero(near)):
        d = int(nearest[a, b, t])
        frac[a, b, t] = annular_sector_fraction(
            raster.cell_vertices(a, b, t), drum_xy[d], DRUM_ABSORBER_INNER, DRUM_RADIUS,
            arc_az[d], arc_half)
    return frac


def smeared_drum_material(materials, fraction: float = DRUM_ARC_AREA_FRACTION,
                          name: str = "drum_smeared", outside: float = 0.0):
    """One material for a whole drum hex: the B4C arc smeared into the drum body.

    Flat-flux (area-weighted) mix of ``materials[DRUM_ABSORBER]`` at area
    ``fraction`` into ``materials[DRUM_BE]``. Total, absorption, scattering
    (moments included) and production are averaged and 1/(3D) too, so every
    cross section -- the transport one included -- is linear in ``fraction``.
    The arc's rotation is invisible at this level: this is the hex-homogenized
    drum. ``outside`` is the share of ``materials[CENTRAL]`` (the air around the
    drum: :data:`DRUM_OUTSIDE_AREA_FRACTION` in the published geometry); the
    body takes the rest. The materials are mixed as given, in whatever convention they
    are (prepared by default, raw with moments for anisotropic S_N): smearing
    does not prepare data.
    """
    from ..griffin_xs import volume_homogenize

    if not 0.0 <= fraction <= 1.0:
        raise ValueError(f"fraction must lie in [0, 1], got {fraction}")
    parts = {DRUM_BE: materials[DRUM_BE], DRUM_ABSORBER: materials[DRUM_ABSORBER]}
    shares = {DRUM_BE: 1.0 - fraction, DRUM_ABSORBER: fraction}
    if outside:
        parts[CENTRAL], shares[CENTRAL] = materials[CENTRAL], outside
        shares[DRUM_BE] -= outside
    return volume_homogenize(parts, shares,
                             name=name, transport_correction=None,
                             absorption="library")


def _smear_drums(materials, geometry=DEFAULT_GEOMETRY):
    """Copy of ``materials`` with the drum body replaced by the smeared drum."""
    mats = list(materials)
    mats[DRUM_BE] = smeared_drum_material(
        mats, outside=DRUM_OUTSIDE_AREA_FRACTION if _is_published(geometry) else 0.0)
    return mats


def _add_drum_rims(raster, mmap, mats, absorber_fraction, slot=None):
    """The published drum hexagons (:class:`garnet.drum_mesh.DrumRims`), with
    ``mats[CENTRAL]`` around the drums. Returns (material_map, materials,
    mix_material, mix_weight, rims); the map and the materials do not depend on
    the drum angle."""
    from ..pin_power import tri_cell_centroids, tri_cell_vertices
    mmap, mix = np.array(mmap), np.full(np.shape(mmap), -1, dtype=np.int64)
    weight = np.zeros(mmap.shape)
    cells = np.nonzero(raster.material_map == DRUM_BE)
    V, cen = tri_cell_vertices(raster)[cells], tri_cell_centroids(raster)[cells]
    xy = np.asarray(_drum_geometry(np.zeros(len(_DRUM_SITES)))[0])
    own = ((cen[:, None] - xy) ** 2).sum(axis=-1).argmin(axis=1)
    rims = DrumRims(mats, CENTRAL, slot)
    for *cell, v, d in zip(*cells, V, own):
        cell = tuple(cell)
        mmap[cell], mix[cell], weight[cell] = rims.cell(
            v, xy[d], DRUM_RADIUS, DRUM_BE, DRUM_ABSORBER, float(absorber_fraction[cell]))
    return mmap, rims.materials, mix, weight, rims


@dataclass
class HpmrMeshProblem(TriMeshProblem):
    """An HP-MR on an unstructured mesh, 2-D or extruded (:func:`_extruded_mesh_problem`): a
    :class:`garnet.drum_mesh.TriMeshProblem` that also records the drum
    angles. cell_material is the base material of each cell; with the
    volume-mixed absorber, drum cells carry ``mix_material = DRUM_ABSORBER`` and
    the exact arc area fraction ``mix_weight`` (else -1 / 0). The unstructured
    solver takes one material per cell, so :meth:`solver_materials` expands
    every mixed cell into its own blended material by the raster solvers'
    rules.
    """

    drum_angle_deg: np.ndarray = None
    kinetics: object = None
    pins: object = None

    #: (G, n_cells) on an extruded core, as :attr:`HpmrProblem.axial_diffusion_limit`; None in a plane.
    axial_diffusion_limit: np.ndarray = None
    #: Layers over the height; None in a plane. Cells are numbered layer by layer from the bottom.
    layers: int = None
    #: drum angles -> the problem with them, set by :func:`~garnet.benchmarks.hpmr_problem`
    rebuild: object = None
    cavity: object = None                # :func:`hpmr_cavity`, with ``central="streaming"``
    geometry: str = DEFAULT_GEOMETRY     # of :data:`GEOMETRIES`

    def turned(self, drums) -> "HpmrMeshProblem":
        """This core with the drums at other angles (degrees), on the same mesh object.
        Materials and maps are new ones: the corrections of the arc mesh depend on the
        angle, and a transient takes both (:func:`~garnet.benchmarks.hpmr_thermal.hpmr_drum_ramp`)."""
        if self.rebuild is None:
            raise ValueError("only a problem of hpmr_problem or hpmr_core can turn its drums")
        out = self.rebuild(drums, self.mesh)
        out.cavity = self.cavity
        return out

    def to_model(self):
        """As :meth:`garnet.drum_mesh.TriMeshProblem.to_model`, with the kinetics, the
        axial diffusion limits and the cavity."""
        out = super().to_model()
        out.axial_diffusion_limit, out.cavity = self.axial_diffusion_limit, self.cavity
        out._cavity_own = self.cavity is not None    # its absorption is the air's
        return out if self.kinetics is None else out.set_kinetics(self.kinetics)


def hpmr_layer_heights(layers) -> np.ndarray:
    """(n + 1,) heights of the layer boundaries, cm: ``layers`` equal ones, a multiple of 10, or the
    boundaries themselves, which run from 0 to 200 and include the fuel's ends at 20 and 180."""
    if np.ndim(layers) == 0:
        if layers % 10 != 0:
            raise ValueError("layers must be a multiple of 10 so layer boundaries "
                             "align with the 20 cm axial reflectors")
        return np.linspace(0.0, TOTAL_HEIGHT, int(layers) + 1)
    z = np.asarray(layers, dtype=float)
    needed = (0.0, AXIAL_REFLECTOR_HEIGHT, TOTAL_HEIGHT - AXIAL_REFLECTOR_HEIGHT, TOTAL_HEIGHT)
    if z.ndim != 1 or not np.all(np.diff(z) > 0.0) or abs(z[0]) > 1e-9 or abs(z[-1] - TOTAL_HEIGHT) > 1e-9 \
            or any(np.abs(z - h).min() > 1e-9 for h in needed):
        raise ValueError(f"layer heights must increase from 0 to {TOTAL_HEIGHT:g} cm and include {needed[1]:g} and {needed[2]:g}")
    return z


def _extruded_mesh_problem(plane: HpmrMeshProblem, layers, materials: list,
                           geometry: str = DEFAULT_GEOMETRY, mesh=None, ends=None) -> HpmrMeshProblem:
    """The 2-D core ``plane`` in the ``layers`` of :func:`hpmr_layer_heights` over 200 cm, as :func:`_extruded_problem`:
    160 cm of fuel between 20 cm reflectors, drums and their arcs over the full height, vacuum
    outside. ``plane`` was built with the 3-D list ``materials``; the published core gets the
    axial diffusion limits of :func:`hpmr_axial_diffusion_limit`. ``mesh``: the extruded mesh, if
    it is there already. ``ends``: the cells' materials below and above the fuel, where ``plane`` has pins.
    """
    from dataclasses import replace as replaced

    from ..mesh import extrude_mesh
    heights = hpmr_layer_heights(layers)
    layers = heights.size - 1
    published, n = _is_published(geometry), plane.mesh.n_cells
    slot = (np.arange(len(plane.materials)) if plane.material_slot is None
            else np.array(plane.material_slot))
    stands_for = slot[plane.cell_material]
    middle = 0.5 * (heights[1:] + heights[:-1])
    cells = np.tile(plane.cell_material, (layers, 1))
    fuel = stands_for == FUEL
    lower = middle < AXIAL_REFLECTOR_HEIGHT
    upper = middle > TOTAL_HEIGHT - AXIAL_REFLECTOR_HEIGHT
    limit = None
    if published:
        if ends is None:
            cells[np.ix_(lower, fuel)] = AXIAL_REFLECTOR
            cells[np.ix_(upper, fuel)] = UPPER_REFLECTOR
            slot[UPPER_REFLECTOR] = AXIAL_REFLECTOR
        else:
            cells[lower], cells[upper] = ends
        rims = [] if plane.drum_rims is None else list(plane.drum_rims.outside_share)
        centre = (stands_for == CENTRAL) & (np.hypot(*plane.mesh.centroid.T) < PITCH / math.sqrt(3.0))
        around = ((stands_for == CENTRAL) | np.isin(plane.cell_material, rims)) & ~centre
        body = np.asarray(materials[DRUM_BE].diffusion, dtype=float)
        limit = np.full((body.size, n), np.inf)
        limit[:, centre] = CENTRAL_AXIAL_LIMIT
        limit[:, around] = np.maximum(GAP_AXIAL_LIMIT, body)[:, None]
        limit = np.tile(limit, (1, layers))
    else:
        cells[np.ix_(lower | upper, fuel | (stands_for == CENTRAL))] = AXIAL_REFLECTOR

    def tile(a):
        return None if a is None else np.tile(a, layers)
    if mesh is None:
        mesh = extrude_mesh(plane.mesh, heights)
    return replaced(plane, mesh=mesh,
                    cell_material=cells.ravel(), mix_material=tile(plane.mix_material),
                    mix_weight=tile(plane.mix_weight), parent=tile(plane.parent), material_slot=slot,
                    axial_diffusion_limit=limit, layers=layers)


def _stacked_pins(plane, stacked, layers, geometry, mesh, options, pin_mesh=None) -> HpmrMeshProblem:
    """The pin-resolved core on the mesh along the drum arcs, in layers: ``plane`` is the 2-D core on its raster,
    ``stacked`` the same in ten layers, whose first and last hold the reflectors (heat pipes above the fuel)."""
    from dataclasses import replace as replaced
    if not _is_published(geometry):
        raise ValueError("pins on the arc mesh in 3-D are for the published geometry")
    if stacked.raster.material_map.shape != plane.raster.material_map.shape:
        raise ValueError("the two cores differ")
    flat = [_conforming_problem(core=replaced(plane, materials=stacked.materials, material_slot=stacked.material_slot,
                                              material_map=stacked.material_map[..., k]), geometry=geometry, pin_mesh=pin_mesh,
                                level=level, **options)
            for k, level in ((0, "below"), (5, "fuel"), (9, "above"))]
    below, middle, above = flat
    if not len(below.materials) == len(middle.materials) == len(above.materials):
        raise RuntimeError("the planes have different material lists")
    out = _extruded_mesh_problem(middle, layers, middle.materials, geometry, mesh,
                                 ends=(below.cell_material, above.cell_material))
    share = dict(stacked.pipe_share or {})
    from .hpmr_assembly import GRAPHITE, HEATPIPE
    share[len(MATERIAL_NAMES) + HEATPIPE] = 1.0
    D, offset = np.array([m.diffusion for m in out.materials], dtype=float), len(MATERIAL_NAMES)
    empty = D[offset + HEATPIPE]
    held = np.minimum(np.maximum(PIPE_AXIAL_LIMIT, D[offset + GRAPHITE]), empty)
    for material, part in share.items():
        at = out.cell_material == material
        if at.any():
            out.axial_diffusion_limit[:, at] = (
                1.0 / (1.0 / D[material] + part * (1.0 / held - 1.0 / empty)))[:, None]
    return out


def hpmr_drum_specs(drum_angle_deg, geometry: str = DEFAULT_GEOMETRY) -> list:
    """Drum specs of the 2-D HP-MR for :func:`garnet.drum_mesh.refine_drum_band`
    and :mod:`garnet.equivalence`: centre, absorber radii, arc direction and
    half-angle, absorber material, hex site."""
    angles = np.broadcast_to(np.asarray(drum_angle_deg, dtype=float), (len(_DRUM_SITES),))
    drum_xy, arc_az = _drum_geometry(angles)
    air = dict(outside_id=CENTRAL, pitch=PITCH) if _is_published(geometry) else {}
    return [dict(centre=(float(x), float(y)), inner=DRUM_ABSORBER_INNER, outer=DRUM_RADIUS,
                 arc_az=float(az), arc_half=math.radians(DRUM_ARC_HALF_DEG),
                 absorber_id=DRUM_ABSORBER, site=tuple(rc), **air)
            for (x, y), az, rc in zip(drum_xy, arc_az, _DRUM_SITES)]


def _local_problem(refine: int = 3, drum_angle_deg=0.0, levels: int = 1,
                                 band_margin: float = 1.5, absorber: str = "polar",
                                 materials=None,
                                 geometry: str = DEFAULT_GEOMETRY) -> HpmrMeshProblem:
    """Locally refined 2-D HP-MR: the drum absorber band split ``levels`` times.

    Coarse triangular lattice (``refine``) everywhere; each coarse cell whose
    centroid lies in the annular band the B4C arc sweeps (radius in
    [DRUM_ABSORBER_INNER - band_margin, DRUM_RADIUS + band_margin] of a drum)
    is split into 4**levels sub-triangles, so the drums are resolved at
    refine * 2**levels for any rotation. Coarse-to-fine interfaces are hanging
    nodes, handled conservatively by :func:`garnet.mesh.assemble_mesh`. The
    HP-MR case of :func:`garnet.drum_mesh.refine_drum_band`.

    absorber : "polar" (default) volume-mixes the exact arc area fraction into
        every drum cell (:func:`absorber_fraction_map`'s geometry), smooth in
        drum angle; "centroid" paints a cell B4C when its centroid is in the
        arc (the staircase of :func:`hpmr_locally_refined_mesh`).
    geometry : :data:`GEOMETRIES`.
    """
    angles = np.broadcast_to(np.asarray(drum_angle_deg, dtype=float),
                             (len(_DRUM_SITES),))
    mats = _placeholder_materials(geometry=geometry) if materials is None else list(materials)
    raster = hpmr_raster(refine, angles, paint_absorber=False)   # drums = DRUM_BE
    q = refine_drum_band(raster, mats, hpmr_drum_specs(angles, geometry), levels=levels,
                         band_margin=band_margin, absorber=absorber, refine=refine,
                         drum_cell=lambda m: m == DRUM_BE)
    return HpmrMeshProblem(**{f: getattr(q, f) for f in q.__dataclass_fields__},
                           drum_angle_deg=np.array(angles))


def _conforming_problem(refine: int = 8, drum_angle_deg=0.0, materials=None,
                            core=None, geometry: str = DEFAULT_GEOMETRY,
                            corrected: bool = True, pin_mesh=None, level: str = "fuel",
                            **drum_mesh) -> HpmrMeshProblem:
    """2-D HP-MR whose drum hexagons are meshed along the B4C arc: only the cells at the
    arc's ends are mixed, none at angles on sector lines (:func:`garnet.drum_mesh.conform_drums`,
    which takes ``sectors``, ``absorber_rings`` ...).

    corrected : the materials of :func:`garnet.drum_mesh.correct_absorber`, with
        :data:`GAP_AXIAL_LIMIT` in the air around the drums. False: the plain ones, with the
        linear mix at the arc's ends; also the default with ``blend=True``, whose material map
        stays the same as the drums turn.

    core : a problem of :func:`~garnet.benchmarks.hpmr_core_pins.build_hpmr2d_pins`,
        whose cells outside the drums, materials and angles are used; ``refine`` and
        ``materials`` then come from it. Default: the homogenized assemblies.
    geometry : :data:`GEOMETRIES`, the core's own where one is given.
    pin_mesh : (layout, sectors, core_rings, outer_rings): the fuel hexagons of ``core`` along their pins
        (:mod:`garnet.pin_mesh`). ``level``: "fuel", "below" it or "above", with the heat pipes alone.
    """
    from dataclasses import replace

    from ..drum_mesh import conform_drums
    if pin_mesh is not None:
        from .hpmr_core_pins import pin_hexagons
        if core is None:
            raise ValueError("pin_mesh needs the pin-resolved core")
        drum_mesh = dict(drum_mesh, insert=pin_hexagons(*pin_mesh, level=level))
    if core is not None:
        if materials is not None:
            raise ValueError("materials come with core")
        angles, mats = np.asarray(core.drum_angle_deg, dtype=float), core.materials
        if core.geometry != geometry:
            raise ValueError(f"the core has geometry={core.geometry!r}, not {geometry!r}")
        # the drum hexagons are meshed anew: their cells go back to the drum body
        sites = np.asarray(core.raster.material_map)
        raster = replace(core.raster, material_map=np.where(sites == DRUM_BE, DRUM_BE,
                                                            core.material_map))
        refine = round(PITCH / (math.sqrt(3.0) * raster.side))
    else:
        angles = np.broadcast_to(np.asarray(drum_angle_deg, dtype=float), (len(_DRUM_SITES),))
        mats = _placeholder_materials(geometry=geometry) if materials is None else list(materials)
        raster = hpmr_raster(refine, angles, paint_absorber=False)
    from ..drum_mesh import correct_absorber
    q = conform_drums(raster, mats, hpmr_drum_specs(angles, geometry), PITCH, refine=refine,
                      **drum_mesh)
    if corrected and not drum_mesh.get("blend"):
        q = correct_absorber(q, gap_limit=GAP_AXIAL_LIMIT)
    return HpmrMeshProblem(**{f: getattr(q, f) for f in q.__dataclass_fields__},
                           drum_angle_deg=np.array(angles))


def _local_mesh(refine: int = 3, drum_angle_deg=0.0,
                              refine_drums: bool = True, band_margin: float = 1.5,
                              materials=None, geometry: str = DEFAULT_GEOMETRY):
    """Locally-refined 2D HP-MR triangular finite-volume mesh.

    Coarse triangular lattice everywhere; each coarse cell whose centroid lies
    in the annular band the drum B4C arc occupies (radius in
    [DRUM_ABSORBER_INNER - band_margin, DRUM_RADIUS + band_margin] of any drum)
    is split one level into four sub-triangles, resolving the absorber directly
    at the fine scale -- no volume mixing needed there -- at a fraction of the
    cells a globally fine mesh would cost. The full radial band is refined (all
    azimuths), so the same mesh serves any drum rotation. The coarse-to-fine
    interface is a 2:1 hanging node, handled conservatively by
    :func:`garnet.mesh.assemble_mesh`.

    Returns ``(mesh, cell_material, materials, alpha_boundary)`` for
    :class:`garnet.mesh.UnstructuredDiffusionSolver`. With ``refine_drums=False``
    the mesh is uniform (the coarse-baseline / global-fine reference). This is
    :func:`hpmr_locally_refined_problem` with one level and the centroid
    (staircase) absorber; that function also offers more levels and the
    volume-mixed absorber.
    """
    p = _local_problem(refine, drum_angle_deg, levels=1 if refine_drums else 0,
                       band_margin=band_margin, absorber="centroid", materials=materials,
                       geometry=geometry)
    return p.mesh, p.cell_material, p.materials, p.alpha_boundary


@dataclass
class HpmrProblem:
    grid: TriGrid
    materials: list
    material_map: np.ndarray
    active: np.ndarray
    mask_bc: object
    bc: object = "reflective"   # z faces only (2D grids ignore it)
    kinetics: object = None
    drum_angle_deg: np.ndarray = None
    mix_material: np.ndarray = None   # polar absorber volume-mixing (optional)
    mix_weight: np.ndarray = None
    # The rasterizer's physical frame (side + lattice origin). Needed to place
    # anything given in CORE coordinates onto the mesh -- e.g. pin positions for
    # pin-power reconstruction (garnet.pin_power), which must land in the same
    # frame the raster used or the sampled flux is taken from the wrong cells.
    raster: object = None
    geometry: str = DEFAULT_GEOMETRY
    #: For every material the listed one (``MATERIAL_NAMES_3D``) it stands for:
    #: a rim blend its drum body or absorber, a pin material the fuel; None
    #: where each stands for itself.
    material_slot: object = None
    drum_rims: object = None             # the garnet.drum_mesh.DrumRims, if any
    pins: object = None                  # the PinLayout of a pin-resolved core
    cavity: object = None                # :func:`hpmr_cavity`, with ``central="streaming"``
    pipe_share: dict = None              # pin-resolved: {material: area share of heat pipe}

    @property
    def axial_diffusion_limit(self):
        """The core's :func:`hpmr_axial_diffusion_limit` for the diffusion, SP_N,
        SDP_N and 2D/1D solvers; None in 2-D and for the former geometry."""
        return (hpmr_axial_diffusion_limit(self)
                if len(self.grid.shape) == 4 and _is_published(self.geometry) else None)

    def to_model(self):
        """This core as a :class:`~garnet.TriReactor` (every field carried over).

        ``bc`` gives the z faces only: every exposed in-plane face takes
        ``mask_bc``, which the reactor's ``bc`` repeats in-plane (TriReactor
        refuses another in-plane law since 2026-12-15; the former
        ``"reflective"`` placeholder there was never applied)."""
        from ..model import TriReactor
        z = self.bc[2] if isinstance(self.bc, (tuple, list)) else self.bc
        out = TriReactor(self.grid, self.materials, self.material_map, active=self.active,
                         bc=(self.mask_bc, self.mask_bc, z), mask_bc=self.mask_bc,
                         mix_material=self.mix_material,
                         mix_weight=self.mix_weight, kinetics=self.kinetics,
                         raster=self.raster, name="HP-MR")
        out.drum_rims, out.material_slot = self.drum_rims, self.material_slot
        out.lattice_pitch = PITCH
        out.axial_diffusion_limit, out.cavity = self.axial_diffusion_limit, self.cavity
        out._cavity_own = self.cavity is not None    # its absorption is the air's
        return out


def _radial_core(refine, angles, mats, absorber, geometry):
    """(raster, material_map, materials, mix_material, mix_weight, rims) of the
    core's cross section with the material list ``mats``."""
    published = _is_published(geometry)
    if absorber == "raster" and refine < 4:
        raise ValueError("refine >= 4 required for absorber='raster': below "
                         "that the 1 cm B4C annulus is thinner than a triangle "
                         "and no absorber is rasterized (use absorber='polar', "
                         "which volume-mixes the arc at any refinement)")
    if absorber == "raster":
        raster = hpmr_raster(refine, angles, geometry=geometry)
        return raster, raster.material_map, mats, None, None, None
    raster = hpmr_raster(refine, angles, paint_absorber=False)
    if absorber == "smeared":
        return raster, raster.material_map, _smear_drums(mats, geometry), None, None, None
    if absorber != "polar":
        raise ValueError("absorber must be 'raster', 'polar' or 'smeared', "
                         f"got {absorber!r}")
    frac = absorber_fraction_map(raster, angles)
    if published:
        mmap, mats, mix_material, mix_weight, rims = _add_drum_rims(
            raster, raster.material_map, mats, frac)
        return raster, mmap, mats, mix_material, mix_weight, rims
    mix_material = np.where(frac > 0.0, DRUM_ABSORBER, -1).astype(np.int64)
    return raster, raster.material_map, mats, mix_material, frac, None


def _plane_problem(refine: int = 4, drum_angle_deg=0.0,
                 materials: list | None = None,
                 absorber: str = "raster", samples: int = 10,
                 geometry: str = DEFAULT_GEOMETRY) -> HpmrProblem:
    """Assemble the 2D HP-MR core on a body-fitted triangular mesh.

    refine         : triangles per hex = 6 refine^2; also sets the drum-arc
                     rasterization fidelity (>= 4 recommended for "raster").
    drum_angle_deg : absorber-arc rotation, scalar or one value per drum (12).
                     0 = arc toward the core centre (inserted), 180 = outward
                     (withdrawn).
    materials      : optional replacement list ordered as MATERIAL_NAMES
                     (e.g. SPH-corrected sets read via garnet.femffusion).
    absorber       : "raster" (centroid staircase, one material per cell),
                     "polar" (exact polar area fraction volume-mixed into the
                     drum cells; sets ``mix_material``/``mix_weight`` on the
                     problem -- pass them to the solver), or "smeared" (every
                     drum hex is one material, :func:`smeared_drum_material`,
                     stored in the DRUM_BE slot; the drum angle has no effect).
                     The polar path represents the arc's area and rotation
                     smoothly and works below the raster's refine>=4 floor;
                     "smeared" is the fully hex-homogenized core.
    samples        : ignored (the polar area fractions are exact); kept for
                     compatibility.
    geometry       : "published" (default) or "former" (:data:`GEOMETRIES`).
                     ``materials`` must hold that geometry's central cell
                     (``hpmr_materials_builtin(..., geometry=...)``). In the
                     published one the space around the drums is CENTRAL, and
                     with absorber="polar" the cells on a drum's rim get
                     materials of their own after the listed ones.

    Use with TriDiffusionEigenSolver, e.g.::

        p = build_hpmr2d(refine=6, drum_angle_deg=120.0, absorber="polar")
        res = TriDiffusionEigenSolver(p.grid, p.materials, p.material_map,
                                      active=p.active, mask_bc=p.mask_bc,
                                      mix_material=p.mix_material,
                                      mix_weight=p.mix_weight).solve()
    """
    angles = np.broadcast_to(np.asarray(drum_angle_deg, dtype=float),
                             (len(_DRUM_SITES),))
    mats = _placeholder_materials(geometry=geometry) if materials is None else list(materials)
    if len(mats) != len(MATERIAL_NAMES):
        raise ValueError(f"expected {len(MATERIAL_NAMES)} materials "
                         f"({', '.join(MATERIAL_NAMES)}), got {len(mats)}")
    raster, mmap, mats, mix_material, mix_weight, rims = _radial_core(
        refine, angles, mats, absorber, geometry)
    return HpmrProblem(grid=TriGrid(shape=mmap.shape, side=raster.side),
                       materials=mats, material_map=mmap, active=mmap > 0,
                       mask_bc="vacuum", kinetics=HPMR_KINETICS,
                       drum_angle_deg=np.array(angles),
                       mix_material=mix_material, mix_weight=mix_weight,
                       raster=raster, geometry=geometry, drum_rims=rims,
                       material_slot=None if rims is None else rims.slot)


# Homogenization / SPH zones of an HP-MR raster or mesh: the generic
# :class:`garnet.equivalence.EquivalenceZones` (region_map, mix_region_map,
# names, material, fuel, site).
HpmrZones = EquivalenceZones


def _site_lookup(sites, rows, cols):
    """Index of each cell's hex site in ``sites`` (-1 if not one of them)."""
    keys = np.array([(R + 1000) * 4096 + (C + 1000) for R, C in sites])
    order = np.argsort(keys)
    cell_key = (np.asarray(rows) + 1000) * 4096 + (np.asarray(cols) + 1000)
    pos = np.clip(np.searchsorted(keys[order], cell_key), 0, len(keys) - 1)
    hit = keys[order][pos] == cell_key
    return np.where(hit, order[pos], -1)


def _zones_from_sites(rows, cols, mmap, mix_material, merge_drum, per_hex=False, slot=None):
    """Zone map from per-cell hex sites and base materials (see
    :func:`hpmr_assembly_zones`). ``slot``: the problem's ``material_slot``."""
    mmap = np.asarray(mmap)
    if slot is not None:
        mmap = np.asarray(slot)[mmap]
        mix_material = np.where(np.asarray(mix_material) >= 0,
                                np.asarray(slot)[np.maximum(mix_material, 0)], -1)
    # the air around a drum belongs to the drum's hexagon, not to the central cell
    around = (mmap == CENTRAL) & (_site_lookup(_DRUM_SITES, rows, cols) >= 0)
    mmap = np.where(around, DRUM_BE, mmap)
    zone_of_material = np.full(max(int(mmap.max()) + 1, len(MATERIAL_NAMES)), -1,
                               dtype=np.int64)
    if not per_hex:
        if merge_drum:
            others = (VOID, CENTRAL, BE_REFLECTOR, DRUM_BE)
            names = ("void", "central", "be_reflector", "drum")
        else:
            others = (VOID, CENTRAL, BE_REFLECTOR, DRUM_BE, DRUM_ABSORBER)
            names = tuple(MATERIAL_NAMES[m] for m in others)
        zone_of_material[list(others)] = np.arange(len(others))
        if merge_drum:
            zone_of_material[DRUM_ABSORBER] = zone_of_material[DRUM_BE]
        region = zone_of_material[mmap]
        absorber_zone = np.full(mmap.shape, zone_of_material[DRUM_ABSORBER])
        material = list(others)
        sites = [None] * len(others)
    else:
        # One zone per hex of the outer ring: each Be reflector hex, and each
        # drum's body and absorber arc separately (or together with
        # merge_drum), as Laboure et al. (2019) give every hexagon its own
        # equivalence region.
        nbe, nd = len(_BE_SITES), len(_DRUM_SITES)
        names = (("void", "central") + tuple(f"be_reflector{s}" for s in _BE_SITES)
                 + (tuple(f"drum{s}" for s in _DRUM_SITES) if merge_drum else
                    tuple(f"drum_be{s}" for s in _DRUM_SITES)
                    + tuple(f"drum_absorber{s}" for s in _DRUM_SITES)))
        zone_of_material[[VOID, CENTRAL]] = [0, 1]
        region = zone_of_material[mmap]
        be_idx = _site_lookup(_BE_SITES, rows, cols)
        drum_idx = _site_lookup(_DRUM_SITES, rows, cols)
        sel = (mmap == BE_REFLECTOR) & (be_idx >= 0)
        region[sel] = 2 + be_idx[sel]
        body_zone = np.where(drum_idx >= 0, 2 + nbe + drum_idx, -1)
        absorber_zone = (body_zone if merge_drum
                         else np.where(drum_idx >= 0, 2 + nbe + nd + drum_idx, -1))
        sel = (mmap == DRUM_BE) & (drum_idx >= 0)
        region[sel] = body_zone[sel]
        sel = (mmap == DRUM_ABSORBER) & (drum_idx >= 0)
        region[sel] = absorber_zone[sel]
        material = ([VOID, CENTRAL] + [BE_REFLECTOR] * nbe
                    + [DRUM_BE] * nd + ([] if merge_drum else [DRUM_ABSORBER] * nd))
        sites = ([None, None] + list(_BE_SITES) + list(_DRUM_SITES)
                 + ([] if merge_drum else list(_DRUM_SITES)))
    nother = len(names)
    fuel_idx = _site_lookup(_FUEL_SITES, rows, cols)
    fuel_cells = (fuel_idx >= 0) & (mmap != VOID)
    region[fuel_cells] = nother + fuel_idx[fuel_cells]
    if np.any(region < 0):
        raise ValueError("cells outside the fuel sites carry a material with no "
                         "zone; mesh and site list are inconsistent")
    mix_region = None
    if mix_material is not None:
        mm = np.asarray(mix_material)
        mix_region = np.where(mm == DRUM_ABSORBER, absorber_zone,
                              np.where(mm >= 0, region, -1)).astype(np.int64)
        if np.any((mm == DRUM_ABSORBER) & (mix_region < 0)):
            raise ValueError("absorber mixed into a cell outside the drum sites")
    names = names + tuple(f"fuel{s}" for s in _FUEL_SITES)
    material = np.array(material + [FUEL] * len(_FUEL_SITES), dtype=np.int64)
    return HpmrZones(region_map=region, mix_region_map=mix_region, names=names,
                     material=material, fuel=material == FUEL,
                     site=tuple(sites + list(_FUEL_SITES)))


def hpmr_material_regions(problem):
    """``(view, region_map)``: one homogenization region per listed material.

    A drum's rim cells hold blends of the drum body with the air around it
    (:data:`GEOMETRIES`); they count as the drum body, and the absorber is the
    mixed component of ``view`` (:func:`garnet.drum_mesh.pure_absorber`). Solve,
    homogenize and average on ``view``.
    """
    view = pure_absorber(problem)
    if view.material_slot is None:
        return view, np.asarray(view.material_map)
    slot = np.array([i if s is None else s for i, s in enumerate(view.material_slot)])
    return view, slot[np.asarray(view.material_map)]


def hpmr_assembly_zones(problem: HpmrProblem, merge_drum: bool = False,
                        per_hex: bool = False) -> HpmrZones:
    """One zone per fuel assembly and one per other material.

    Zones 0-4 are the void, central block, Be reflector, drum body and drum
    absorber (material order without the fuel); zones 5.. are the fuel
    assemblies in :data:`HPMR_FUEL_SITES` order. A fuel zone is every cell of
    its hexagon whatever its material, so a pin-resolved core
    (:mod:`garnet.benchmarks.hpmr_core_pins`) gets the same zones, and its
    volume-mixed pin constituents stay in their assembly's zone. The numbering
    depends only on the core layout, not on ``refine``, so a reference raster
    and a coarser node raster of the same core share it: this is the zone map
    of the assembly-level SPH workflow (one equivalence zone per fuel assembly,
    as in Kumar et al., Ann. Nucl. Energy 230 (2026) 112111).

    merge_drum : one "drum" zone for drum body and absorber together (zones
        0-3, fuel from 4): the hex-homogenized drum, whose flux-weighted
        constants a ``absorber="smeared"`` node raster uses (Kumar et al.'s
        homogenized-drum variant).
    per_hex : one zone per hex of the outer ring instead of one per material:
        each of the 12 Be reflector hexes, and each of the 12 drums' body and
        absorber arc ("be_reflector(R, C)", "drum_be(R, C)",
        "drum_absorber(R, C)"; zones 2.., fuel after them). The drums sit in
        two environments (ring-3 corners, ring-4 mid-edges), which pooled
        zones force to share one factor; Laboure et al. (Ann. Nucl. Energy 128
        (2019) 443, HTTR) give every hexagon its own equivalence region.
        ``site`` then holds the hex of every zone but the void and the
        central block.
    """
    if problem.raster is None or np.asarray(problem.material_map).ndim != 3:
        raise ValueError("hpmr_assembly_zones needs a 2-D problem from build_hpmr2d")
    rows, cols = cell_sites(problem.raster, PITCH)
    return _zones_from_sites(rows, cols, problem.material_map, problem.mix_material,
                             merge_drum, per_hex, problem.material_slot)


def hpmr_mesh_zones(problem, merge_drum: bool = False, per_hex: bool = False) -> HpmrZones:
    """:func:`hpmr_assembly_zones` for an unstructured HP-MR mesh
    (:func:`hpmr_locally_refined_problem`), same numbering; arrays are per cell
    (n_cells,)."""
    rows, cols = point_sites(np.asarray(problem.mesh.centroid)[:, :2], PITCH)
    return _zones_from_sites(rows, cols, problem.cell_material, problem.mix_material,
                             merge_drum, per_hex, problem.material_slot)


def hpmr_drum_sector_zones(problem, n_sectors: int = 4, r_inner: float = 10.25,
                           aligned: bool = True, **options):
    """Baseline SPH-DF zones of a 2-D HP-MR node model (raster from
    :func:`build_hpmr2d` or drum-band mesh from
    :func:`hpmr_locally_refined_problem`): per-hex zones, every boundary hex
    split inner/outer, each drum a core and ``n_sectors`` ring sectors with an
    absorber-free outer layer (:mod:`garnet.equivalence`).

    options pass through to :func:`garnet.equivalence.drum_ring_sectors`
    (``outer_arc_to_sector`` default True, ``outer_sectors``); ``drum_outer=
    False`` splits only the Be hexes, leaving the drum sectors on the boundary.
    Give zone averages and homogenizations the weights of
    :func:`garnet.drum_mesh.pure_absorber` of the problem.
    Returns (zones, NodeCells, boundary zones, {zone: outer zone}).
    """
    from ..equivalence import (NodeCells, boundary_zones, drum_ring_sectors,
                               split_boundary_layer)
    if hasattr(problem, "mesh"):
        cells = NodeCells.from_mesh(problem.mesh)
        base = hpmr_mesh_zones(problem, merge_drum=True, per_hex=True)
    else:
        cells = NodeCells.from_raster(problem.raster, problem.active)
        base = hpmr_assembly_zones(problem, merge_drum=True, per_hex=True)
    drum_outer = options.pop("drum_outer", True)
    split = [i for i, n in enumerate(base.names)
             if n.startswith("be_reflector") or (drum_outer and n.startswith("drum"))]
    zs, outer_of = split_boundary_layer(base, cells, split=split)
    options.setdefault("outer_arc_to_sector", True)
    zs = drum_ring_sectors(zs, cells, hpmr_drum_specs(problem.drum_angle_deg), outer_of,
                           n_sectors=n_sectors, r_inner=r_inner, aligned=aligned, **options)
    return zs, cells, boundary_zones(zs, cells), outer_of


def hpmr_sphdf_geometry(refine: int = 4, levels: int = 1, absorber: str = "polar",
                        n_sectors: int = 4, r_inner: float = 10.25,
                        geometry: str = DEFAULT_GEOMETRY, **options):
    """``geometry_at(angle) -> (zones, mix_weight)`` of the baseline SPH-DF node
    for :class:`garnet.equivalence.SphDfTable`: the drum-band refined mesh
    (:func:`hpmr_locally_refined_problem`; ``levels=0`` the refine-``refine``
    triangles as a mesh) zoned by :func:`hpmr_drum_sector_zones`. The mesh and
    zone map are the same at every angle; the zones' absorber blend moves: the
    absorber's own area fraction (:func:`garnet.drum_mesh.pure_absorber`).
    ``geometry_at.problem(angle)`` returns the node problem itself (its
    ``mesh`` for :class:`garnet.mesh.MeshGrid`).

    ``n_sectors`` must be the table's own: 4 by default since 2026-12-29, 8 in
    tables made with the earlier default. So must ``geometry``: a table made
    before 2026-12-30 needs ``"former"``."""
    def problem(angle):
        return _local_problem(refine=refine, levels=levels,
                                            drum_angle_deg=float(angle), absorber=absorber,
                                            geometry=geometry)

    def geometry_at(angle):
        q = pure_absorber(problem(angle))
        zones = hpmr_drum_sector_zones(q, n_sectors=n_sectors, r_inner=r_inner,
                                       **dict(options))[0]
        return zones, q.mix_weight

    geometry_at.problem = problem
    return geometry_at


def hpmr_transport_mask(problem: HpmrProblem, region: str = "drum") -> np.ndarray:
    """Cells that keep the full transport (SP3/SDPN) block in a hybrid solve;
    every other cell runs pure diffusion. Pass the result as ``hybrid_mask`` to
    a Tri SP3/SDPN eigen-solver.

    region
        "drum" (default): the whole rotating drum body -- the beryllium plus
            its B4C arc. Running transport over the entire drum gives a Be
            buffer around the strong absorber, so the reflective hybrid
            interface at the drum/reflector boundary sees an already-decayed
            second moment; this is the recommended, closure-insensitive choice.
        "absorber": only the B4C arc cells (raster: material == DRUM_ABSORBER;
            polar: the volume-mixed cells, mix_weight > 0). The tightest
            transport region -- fewest transport cells, but the reflective
            interface then sits right at the absorber edge.
    """
    mmap = np.asarray(problem.material_map)
    if problem.material_slot is not None:          # rim blends count as drum
        mmap = np.asarray(problem.material_slot)[mmap]
    if region == "drum":
        mask = (mmap == DRUM_BE) | (mmap == DRUM_ABSORBER)
    elif region == "absorber":
        if problem.mix_weight is not None:         # polar: arc is volume-mixed
            mask = np.asarray(problem.mix_weight) > 0.0
        else:                                      # raster: arc is its own id
            mask = mmap == DRUM_ABSORBER
    else:
        raise ValueError(f"region must be 'drum' or 'absorber', got {region!r}")
    return mask & (mmap > 0)                        # never mark excised void cells


def _materials_3d(materials, geometry) -> list:
    """The 3-D material list, with the upper reflector of the published core as its last entry."""
    published = _is_published(geometry)
    mats = (_placeholder_materials(three_d=True, geometry=geometry) if materials is None
            else list(materials))
    n = len(MATERIAL_NAMES_3D)
    if len(mats) != n and not (published and len(mats) == n + 1):
        raise ValueError(f"expected {n} materials "
                         f"({', '.join(MATERIAL_NAMES_3D)}), got {len(mats)}")
    if published and len(mats) == n:
        axial = mats[AXIAL_REFLECTOR]                  # its own name: regions go by name
        name = axial.name or "axial_reflector"
        mats.append(replace(axial, name=name.replace("axial", "upper") if "axial" in name
                            else name + "-upper"))
    return mats


def _extruded_problem(refine: int = 4, nz: int = 20, drum_angle_deg=0.0,
                 materials: list | None = None,
                 absorber: str = "raster", samples: int = 10,
                 geometry: str = DEFAULT_GEOMETRY) -> HpmrProblem:
    """Assemble the 3D HP-MR: the 2D radial core extruded to 200 cm.

    The fueled length is 160 cm with 20 cm beryllium axial reflectors above
    and below (fuel cells become AXIAL_REFLECTOR there, UPPER_REFLECTOR with the
    heat pipes above the fuel; the central cell runs through. In the former
    geometry fuel and central cells become AXIAL_REFLECTOR at both ends); the
    radial Be ring and the drums -- including their B4C arcs -- run the full
    height, as in the VTB Serpent model. Vacuum on both z faces.

    refine, drum_angle_deg, absorber, samples, geometry : as in :func:`build_hpmr2d`.
    Because the drums (arc included) run the full height, the ``"polar"``
    absorber volume-mixing is the same in every axial layer, so the 2D
    ``mix_material``/``mix_weight`` are simply extruded over z.
    nz        : number of uniform axial layers over the 200 cm height; must be
                a multiple of 10 so layer boundaries fall on the 20/180 cm
                core-reflector interfaces (nz=20 -> dz=10 cm).
    materials : optional replacement list ordered as MATERIAL_NAMES_3D; the
                published geometry takes the upper reflector as an eighth entry
                and uses the axial reflector for it if there is none.

    Use with TriDiffusionEigenSolver, passing ``bc=p.bc`` for the vacuum z
    faces (and the mix arrays for absorber="polar")::

        p = build_hpmr3d(refine=4, nz=20, absorber="polar")
        res = TriDiffusionEigenSolver(p.grid, p.materials, p.material_map,
                                      active=p.active, mask_bc=p.mask_bc,
                                      bc=p.bc, mix_material=p.mix_material,
                                      mix_weight=p.mix_weight,
                                      axial_diffusion_limit=p.axial_diffusion_limit).solve()

    or, with all of these filled in, ``p.to_model().steady()``. The central cell is meshed as air
    here; :func:`~garnet.benchmarks.hpmr_core` leaves it out by default (``central``).
    """
    if nz % 10 != 0:
        raise ValueError("nz must be a multiple of 10 so layer boundaries "
                         "align with the 20 cm axial reflectors")
    angles = np.broadcast_to(np.asarray(drum_angle_deg, dtype=float),
                             (len(_DRUM_SITES),))
    published, slot = _is_published(geometry), None
    mats = _materials_3d(materials, geometry)
    raster, mmap, mats, mix_material, mix_weight, rims = _radial_core(
        refine, angles, mats, absorber, geometry)
    if published:
        slot = np.arange(len(mats)) if rims is None else rims.slot
        slot[UPPER_REFLECTOR] = AXIAL_REFLECTOR

    def extrude(a):
        return None if a is None else np.repeat(a[..., None], nz, axis=3)

    mmap = extrude(mmap)
    dz = TOTAL_HEIGHT / nz
    zc = (np.arange(nz) + 0.5) * dz
    lower, upper = zc < AXIAL_REFLECTOR_HEIGHT, zc > TOTAL_HEIGHT - AXIAL_REFLECTOR_HEIGHT
    if published:
        fuel = mmap == FUEL
        mmap[fuel & lower] = AXIAL_REFLECTOR
        mmap[fuel & upper] = UPPER_REFLECTOR
    else:
        mmap[((mmap == FUEL) | (mmap == CENTRAL)) & (lower | upper)] = AXIAL_REFLECTOR
    grid = TriGrid(shape=mmap.shape, side=raster.side, height=TOTAL_HEIGHT)
    return HpmrProblem(grid=grid, materials=mats, material_map=mmap,
                       active=mmap > 0, mask_bc="vacuum",
                       bc=("reflective", "reflective", "vacuum"),
                       kinetics=HPMR_KINETICS, drum_angle_deg=np.array(angles),
                       mix_material=extrude(mix_material), mix_weight=extrude(mix_weight),
                       # The extrusion keeps the 2D raster's physical frame, so
                       # anything given in core coordinates (pin positions,
                       # coupling-mesh vertices) can be placed in 3D too.
                       raster=raster, geometry=geometry, material_slot=slot,
                       drum_rims=rims)


#: Largest axial diffusion coefficients in the air of the published core, cm: a
#: third of the channel width, the mean of the non-local axial coefficient of a
#: long empty channel (Larsen, Morel, Lou, M&C 2017). The central cell is PITCH wide. The space between
#: the drums and their hexagons has 4 area / perimeter = 1.5 cm for a drum's six
#: corners each on its own and 3.3 cm where three drums meet.
CENTRAL_AXIAL_LIMIT, GAP_AXIAL_LIMIT = PITCH / 3.0, 0.7
#: cm, for the heat pipes (1.94 cm wide) of a pin-resolved core, fitted to 3-D S_N at 90 degrees. 2D/1D minus S_N at
#: refine 8 / 16: k +148 / +46 pcm, power per 20 cm within 0.6 / 1.2 %. A third of the width, the rule of the central
#: cell, is too strict between thin walls (k +418 / +445, 5.7 / 6.8 %), no limit too loose (-243 / -1007, 5 / 13 %).
PIPE_AXIAL_LIMIT = 3.0


def hpmr_axial_diffusion_limit(problem, central: float = CENTRAL_AXIAL_LIMIT,
                               gap: float = GAP_AXIAL_LIMIT,
                               pipe: float = PIPE_AXIAL_LIMIT) -> np.ndarray:
    """``axial_diffusion_limit`` of the diffusion, SP_N, SDP_N and 2D/1D solvers
    for a :func:`build_hpmr3d` core of the published geometry, (G, *grid.shape)
    in cm.

    ``central`` holds in the central cell, ``gap`` in the air around the drums
    and in the cells a drum's rim cuts, there never below the drum body's own
    diffusion coefficient: neutrons that cross the wall are not held by the
    channel's width. ``pipe`` holds in the heat pipes of a pin-resolved core, not below the D
    of the graphite around them; in a cell that a pipe shares with its wall and the monolith, for
    the pipe's share of the area (1 / D adds up with the areas, as in the blend). Without it the
    axial leakage of 2D/1D grows with every refinement that shows more of the pipes. inf (no limit)
    elsewhere. With smeared drums there is no
    air around them, only in the central cell.
    """
    if not _is_published(problem.geometry):
        raise ValueError("the axial diffusion limit is for the published geometry")
    mmap = np.asarray(problem.material_map)
    R, C = cell_sites(problem.raster, PITCH)
    centre = ((R == 0) & (C == 0))[..., None] & (mmap == CENTRAL)
    rims = [] if problem.drum_rims is None else list(problem.drum_rims.outside_share)
    around = np.isin(mmap, [CENTRAL, *rims]) & ~centre
    body = np.asarray(problem.materials[DRUM_BE].diffusion, dtype=float)
    out = np.full((body.size, *mmap.shape), np.inf)
    out[:, centre] = central
    out[:, around] = np.maximum(gap, body)[:, None]
    if problem.pipe_share and np.isfinite(pipe):
        from .hpmr_assembly import GRAPHITE, HEATPIPE
        offset = len(MATERIAL_NAMES)
        D = np.array([m.diffusion for m in problem.materials], dtype=float)
        empty = D[offset + HEATPIPE]
        held = np.minimum(np.maximum(pipe, D[offset + GRAPHITE]), empty)
        for material, share in problem.pipe_share.items():
            at = mmap == material
            if at.any():
                out[:, at] = (1.0 / (1.0 / D[material] + share * (1.0 / held - 1.0 / empty)))[:, None]
    return out


def hpmr_cavity(problem):
    """The empty central cell of a 3-D published core as a :class:`garnet.cavity.StreamingCavity`,
    with the absorption of its material (air and 1 % steel)."""
    from ..cavity import model_cavity

    if isinstance(problem, HpmrMeshProblem):
        from ..mesh import MeshGrid
        if problem.axial_diffusion_limit is None:      # a plane, or the former geometry
            raise ValueError("a streaming central cell is for the 3-D core of the published geometry")
        xy = problem.mesh.centroid[:, :2]
        slot = (np.arange(len(problem.materials)) if problem.material_slot is None
                else np.asarray(problem.material_slot))
        centre = (slot[problem.cell_material] == CENTRAL) & (np.hypot(*xy.T) < PITCH / math.sqrt(3.0))
        return model_cavity(MeshGrid(problem.mesh), centre, problem.materials, problem.cell_material,
                            problem.mix_material, problem.mix_weight)
    mmap = np.asarray(problem.material_map)
    if not _is_published(problem.geometry) or mmap.ndim != 4:
        raise ValueError("a streaming central cell is for the 3-D core of the published geometry")
    R, C = cell_sites(problem.raster, PITCH)
    return model_cavity(problem.grid, ((R == 0) & (C == 0))[..., None] & (mmap == CENTRAL),
                        problem.materials, mmap, problem.mix_material, problem.mix_weight)


def hpmr_sn_homogenization(refine: int = 6, n_polar: int = 2, n_azi: int = 12,
                           scheme: str = "scb", device: str = "auto",
                           tol_k: float = 1e-7, tol_source: float = 1e-6,
                           materials=None, transport_correction=TRANSPORT_CORRECTION,
                           absorption: str = "net", scattering_order: int = 0):
    """Transport-weighted homogenization of the HP-MR assembly: one tri-S_N solve
    of the pin-resolved geometry, collapsed two ways.

    The assembly constants for :func:`build_hpmr2d` are normally taken from a
    *diffusion* solve of the pin lattice. The pin cell is precisely where
    diffusion is least trustworthy, so this routes the homogenization through a
    transport reference instead (about 90 s of CPU at refine 6).

      ``assembly``       1 material, flux-weighted over the whole assembly. Feed
                         to :func:`hpmr_materials_builtin` for a core built on
                         transport-weighted constants.
      ``pin_materials``  the same flux collapsed per *pin type* instead -- 4
                         materials (graphite, fuel_compact, moderator_pin,
                         heatpipe_pin), each clad sharing its pin's region so the
                         homogenization performs the clad smearing. Diagnostic
                         here, and the natural starting point for a per-pin SPH
                         correction.

    Data (since 2026-12-16). The pin materials (``materials``, default the
    vendored library pins) carry the TRUE total and P1-P5 moments, the YH
    moderator's P1 reaching 56 % of its total, so an isotropic S_N solve must
    not run on them as they are. Each pin is prepared
    (:func:`garnet.griffin_xs.prepare_material`: ``absorption``, then
    ``transport_correction``) and the homogenized constants are flux-weighted
    from the prepared tables: transport-corrected total, net absorption,
    D = 1/(3 Sigma_tr), no moments -- what :func:`hpmr_materials_builtin`
    expects of a fuel.

    scattering_order : 0 (default) solves isotropic S_N on the prepared data.
        L >= 1 solves anisotropic S_N (P_L, Griffin's ``NA = L``) on the
        true totals and moments with the net absorption, the reference the
        transport correction approximates; the constants are then the
        prepared tables weighted with that flux. Measured 2026-12-16 at
        refine 4 (2x12 angles): k_inf 1.207246 on the prepared data, 1.207645
        with P1 scattering (1.206969 with P3 on 3x16 angles), and 1.206319
        isotropic on the raw data (the former default). The lattice k_inf
        barely moves; the constants do: the raw assembly total is 11-26 %
        above the prepared one, and a D taken from it is low by as much.
    transport_correction=None keeps the true totals: it needs
        ``scattering_order`` >= 1 (an isotropic solve on true totals with P1
        moments is refused), and the constants are not transport-corrected:
        the true total, the ``absorption`` asked for and the P1+ moments,
        collapsed like the P0 matrix with the scalar flux
        (:func:`~garnet.sph.flux_weighted_homogenize` carries them since
        2026-12-16; it dropped them before) -- data for an anisotropic S_N
        solve, not for diffusion.

    Note this is plain flux weighting, NOT SPH: reaction rates are exact only at
    the reference flux, and a coarse solve has a different one. See
    :func:`~garnet.sph.sph_correct` for the correction that closes that gap
    (``method="jfnk"`` -- Picard runs away).

    Returns a dict with keys: k_inf, pin_materials, assembly, region_flux,
    region_volume, problem, flux. ``problem.materials`` are the materials the
    S_N solve used.
    """
    from ..griffin_xs import _check_preparation, prepare_material
    from ..sph import flux_weighted_homogenize
    from ..tri_sn import TriSNTransportSolver
    from .hpmr_assembly import build_hpmr_assembly2d, pin_materials_builtin

    _check_preparation(transport_correction, absorption)
    scattering_order = int(scattering_order)
    given = pin_materials_builtin() if materials is None else list(materials)
    anisotropic = any(m.scattering_order >= 1 for m in given)
    if scattering_order == 0 and transport_correction is None and anisotropic:
        raise ValueError(
            "isotropic S_N on the true total of data with P1 moments ignores "
            "the anisotropy (the YH moderator's P1 is up to 56 % of its "
            "total): pass a transport_correction, or scattering_order >= 1")
    # Tables the constants are weighted from, and the data the solve runs on.
    prepared = [prepare_material(m, transport_correction, absorption) for m in given]
    solved = (prepared if scattering_order == 0 else
              [prepare_material(m, None, absorption) for m in given])

    asm = build_hpmr_assembly2d(refine=refine, materials=solved)
    r = TriSNTransportSolver(
        asm.grid, asm.materials, asm.material_map, bc="periodic", scheme=scheme,
        device=device, n_polar=n_polar, n_azi=n_azi,
        mix_material=asm.mix_material, mix_weight=asm.mix_weight,
        scattering_order=scattering_order,
    ).solve(tol_k=tol_k, tol_source=tol_source)
    if not r.converged:
        raise RuntimeError(f"S_N assembly reference did not converge: {r}")
    flux = asnumpy(r.flux)

    # Pin types, not materials: each clad shares its pin's region, which is what
    # turns the homogenization into the smearing we want.
    #   0 graphite | 1 fuel | 2 moderator+clad | 3 heat pipe+wall
    region_of = np.array([0, 1, 2, 2, 3, 3])
    mm = np.asarray(asm.mix_material)
    kw = dict(cell_volume=asm.grid.cell_volume, mix_material=asm.mix_material,
              mix_weight=asm.mix_weight)
    pins, rflux, rvol = flux_weighted_homogenize(
        flux, prepared, asm.material_map, region_of[asm.material_map],
        mix_region_map=region_of[np.clip(mm, 0, None)], **kw)
    whole, _, _ = flux_weighted_homogenize(
        flux, prepared, asm.material_map,
        np.zeros(asm.material_map.shape, dtype=np.int64),
        mix_region_map=np.zeros(mm.shape, dtype=np.int64), **kw)

    return dict(k_inf=float(r.k_eff), pin_materials=pins, assembly=whole[0],
                region_flux=rflux, region_volume=rvol, problem=asm, flux=flux)


def former_builder(function, name, instead):
    """``function`` under its former public ``name``, with a DeprecationWarning."""
    @functools.wraps(function)
    def builder(*args, **kwargs):
        warnings.warn(f"{name} is deprecated: use garnet.benchmarks.{instead}",
                      DeprecationWarning, stacklevel=2)
        return function(*args, **kwargs)
    builder.__name__ = builder.__qualname__ = name
    return builder


build_hpmr2d = former_builder(_plane_problem, "build_hpmr2d", "hpmr_problem(refine, drums=...)")
build_hpmr3d = former_builder(_extruded_problem, "build_hpmr3d", "hpmr_problem(refine, layers, drums=...)")
hpmr_locally_refined_problem = former_builder(
    _local_problem, "hpmr_locally_refined_problem", 'hpmr_problem(mesh="local", levels=...)')
hpmr_locally_refined_mesh = former_builder(
    _local_mesh, "hpmr_locally_refined_mesh", 'hpmr_problem(mesh="local", absorber="centroid")')
hpmr_conforming_problem = former_builder(
    _conforming_problem, "hpmr_conforming_problem", 'hpmr_problem(mesh="conforming")')
