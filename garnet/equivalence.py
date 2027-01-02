"""Equivalence zones and SPH-DF node models for hex cores with control drums.

The assembly-level SPH workflow homogenizes a fine reference into zones,
solves a coarse diffusion "node" model with the zone constants, and corrects
the zones with SPH factors (:mod:`garnet.sph`). For a core with rotating
control drums and a vacuum boundary, the method that reproduces k and every
zone rate, at every drum angle, is SPH with boundary discontinuity factors
(SPH-DF, Laboure et al., Ann. Nucl. Energy 128 (2019) 443;
:func:`garnet.sph.sph_bcf_correct`), on these zones:

* one zone per hex site, each drum hex one zone (body and arc together);
* every non-fuel hex on the vacuum boundary split into an inner zone and an
  outer zone, the first row of node cells (:func:`split_boundary_layer`):
  without the split the coarse model's zero-flux leakage limit falls below
  the reference and no boundary factor can match it;
* each drum hex's inner part split into a core and ``n`` ring sectors fixed
  in space (:func:`drum_ring_sectors`). The arc moves through the sectors as
  the drum turns, so their constants change continuously with angle, and
  with ``aligned=True`` the arc edges cross the sector boundaries at drum
  angles that are multiples of 360/n degrees (table points);
* each drum's outer layer kept free of absorber (``outer_arc_to_sector``):
  the absorber fraction of its cells goes to the ring sector at the same
  azimuth. A zone with a vacuum face that holds part of the arc is uniform in
  the coarse model and cannot place where the reference leaks; SPH-DF then
  has no solution at some angles.

Zones are built on the node cells, of a raster (:meth:`NodeCells.from_raster`)
or of an unstructured mesh with a refined drum band
(:meth:`NodeCells.from_mesh`, :mod:`garnet.drum_mesh`), and carried to a nested
reference by containment (:func:`inherit_zones`): every reference cell takes
the zone of the node cell it lies in, its absorber fraction the node cell's
absorber zone. :func:`drum_core_zones` does all of it for a
:class:`garnet.HexLattice`; :class:`SphDfNode` is the node solve that
:func:`garnet.sph.sph_bcf_correct` iterates.

Measured on the 2-D HP-MR (docs/qa/sph_audit_2026-11-13.md Sec. 10.6): SPH-DF
converges at all drum angles with k exact, and 5-degree tables of the zone
constants, SPH and boundary factors and form functions interpolate to
38 pcm and 0.22 % pin RMS at the midpoints between table points.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import NamedTuple

import numpy as np

from .backend import asnumpy


@dataclass
class EquivalenceZones:
    """Homogenization / SPH zones of a 2-D core.

    region_map     : zone index of every cell (the raster's (nr, nc, 2) or a
                     mesh's (n_cells,)).
    mix_region_map : zone of every cell's volume-mixed component (the drum
                     absorber), -1 where the cell has none; None without
                     mixing. Pass it as ``mix_region_map`` to
                     :func:`garnet.sph.flux_weighted_homogenize` and
                     :func:`garnet.sph.region_average`.
    names          : zone names.
    material       : (Z,) base material index of each zone.
    fuel           : (Z,) True for fuel zones.
    site           : (Z,) hex site (R, C) of each zone, None for the void.
    """

    region_map: np.ndarray
    mix_region_map: np.ndarray | None
    names: tuple
    material: np.ndarray
    fuel: np.ndarray
    site: tuple

    @property
    def n_zones(self) -> int:
        return len(self.names)


def _rebuild(zones, region, mix, names, material, fuel, site):
    return replace(zones, region_map=region, mix_region_map=mix, names=tuple(names),
                   material=np.asarray(material), fuel=np.asarray(fuel, bool),
                   site=tuple(site))


# --------------------------------------------------------------------------
# Node-cell geometry
# --------------------------------------------------------------------------
@dataclass
class NodeCells:
    """Triangle geometry of a node model's cells, flattened.

    vertices : (N, 3, 2) vertex coordinates; area : (N,); active : (N,);
    exposed : (N,) cells with a vacuum edge; touches : (N,) cells with a
    vertex on the vacuum boundary (the outer boundary layer); shape : the
    shape zone maps take (a raster's (nr, nc, 2) or (N,)).
    """

    vertices: np.ndarray
    area: np.ndarray
    active: np.ndarray
    exposed: np.ndarray
    touches: np.ndarray
    shape: tuple

    @property
    def centroid(self) -> np.ndarray:
        return self.vertices.mean(axis=1)

    @classmethod
    def from_raster(cls, raster, active=None):
        """Cells of a hex-lattice raster (:class:`garnet.hexraster.TriRaster`)."""
        from .pin_power import tri_cell_vertices
        from .tri_sn import _EDGES
        mmap = np.asarray(raster.material_map)
        act = (mmap > 0) if active is None else np.asarray(active, bool)
        nr, nc = act.shape[:2]
        V = tri_cell_vertices(raster)                               # (nr, nc, 2, 3, 2)
        exposed = np.zeros_like(act)
        I, J = np.meshgrid(np.arange(nr), np.arange(nc), indexing="ij")
        for t, di, dj, tn, _ in _EDGES:
            ii, jj = I + di, J + dj
            inside = (ii >= 0) & (ii < nr) & (jj >= 0) & (jj < nc)
            nbr = np.zeros((nr, nc), bool)
            nbr[inside] = act[ii[inside], jj[inside], tn]
            exposed[:, :, t] |= act[:, :, t] & ~nbr
        scale = 1e6 / raster.side
        keys = np.round(V * scale).astype(np.int64)
        key = keys[..., 0] * 4_000_000_007 + keys[..., 1]            # (nr, nc, 2, 3)
        boundary = np.intersect1d(key[act].ravel(), key[~act].ravel())
        touches = np.isin(key, boundary).any(axis=-1) & act
        area = np.full(act.size, np.sqrt(3.0) / 4.0 * raster.side ** 2)
        return cls(vertices=V.reshape(-1, 3, 2), area=area, active=act.reshape(-1),
                   exposed=exposed.reshape(-1), touches=touches.reshape(-1),
                   shape=tuple(act.shape))

    @classmethod
    def from_mesh(cls, mesh):
        """Cells of a 2-D triangular :class:`garnet.mesh.Mesh` (e.g. from
        :func:`garnet.drum_mesh.refine_drum_band`); every cell is active."""
        cells = np.array([tuple(c) for c in mesh.cells])
        if cells.ndim != 2 or cells.shape[1] != 3:
            raise ValueError("NodeCells.from_mesh needs a triangular 2-D mesh")
        coords = np.asarray(mesh.coords, dtype=float)[:, :2]
        V = coords[cells]
        n = len(cells)
        exposed = np.zeros(n, bool)
        owners = np.array([b[0] for b in mesh.bfaces], dtype=np.int64)
        exposed[owners] = True
        # Boundary vertices: the end points of every boundary face.
        bn = np.asarray(mesh.bface_normal, dtype=float).reshape(len(owners), -1)[:, :2]
        bc = np.asarray(mesh.bface_center, dtype=float).reshape(len(owners), -1)[:, :2]
        half = np.array([b[1] for b in mesh.bfaces], dtype=float)[:, None] / 2.0
        tang = np.stack([bn[:, 1], -bn[:, 0]], axis=1)
        ends = np.concatenate([bc + half * tang, bc - half * tang])
        scale = 1e6 / max(float(np.sqrt(np.median(np.asarray(mesh.area)))), 1e-12)
        kb = np.round(ends * scale).astype(np.int64)
        kv = np.round(V * scale).astype(np.int64)
        bkey = kb[:, 0] * 4_000_000_007 + kb[:, 1]
        vkey = kv[..., 0] * 4_000_000_007 + kv[..., 1]
        touches = np.isin(vkey, bkey).any(axis=1)
        return cls(vertices=V, area=np.asarray(mesh.area, dtype=float), active=np.ones(n, bool),
                   exposed=exposed, touches=touches, shape=(n,))


def locate(points, cells: NodeCells, k: int = 12) -> np.ndarray:
    """Index of the node cell containing each point (-1 outside every cell)."""
    from scipy.spatial import cKDTree
    pts = np.asarray(points, dtype=float).reshape(-1, 2)
    V = cells.vertices

    def cross(u, v, w):
        return ((u[..., 0] - w[..., 0]) * (v[..., 1] - w[..., 1])
                - (v[..., 0] - w[..., 0]) * (u[..., 1] - w[..., 1]))

    def inside(p, idx):
        T = V[idx]
        d = np.stack([cross(p, T[..., 0, :], T[..., 1, :]), cross(p, T[..., 1, :], T[..., 2, :]),
                      cross(p, T[..., 2, :], T[..., 0, :])])
        return ~((d < -1e-12).any(0) & (d > 1e-12).any(0))

    hit = np.full(len(pts), -1)
    kk = min(k, len(V))
    _, cand = cKDTree(V.mean(axis=1)).query(pts, k=kk)
    cand = cand.reshape(len(pts), kk)
    for j in range(kk):
        ok = (hit < 0) & inside(pts, cand[:, j])
        hit[ok] = cand[ok, j]
    miss = np.flatnonzero(hit < 0)
    if miss.size:                                   # large coarse cells: search them all
        lo, hi = V.min(axis=1), V.max(axis=1)
        for i in miss:
            p = pts[i]
            box = np.flatnonzero(np.all((lo <= p + 1e-9) & (p - 1e-9 <= hi), axis=1))
            if box.size:
                ok = inside(np.broadcast_to(p, (box.size, 2)), box)
                if ok.any():
                    hit[i] = box[np.argmax(ok)]
    return hit


# --------------------------------------------------------------------------
# Zone construction
# --------------------------------------------------------------------------
def site_zones(cells: NodeCells, rows, cols, site_label: dict, fuel_sites=(),
               cell_material=None, mix_material=None, site_material=None) -> EquivalenceZones:
    """One zone per hex site: every cell of the site whatever its material
    (a drum's body and arc together), zone 0 the void (inactive cells).

    rows, cols : per-cell hex site (flat or in ``cells.shape``);
    site_label : {(R, C): label}, the zone is named ``f"{label}{(R, C)}"``;
    fuel_sites : sites whose zones are fuel; site_material : {(R, C): base
    material index} (else the most common base material of its cells);
    mix_material : per-cell mixed material (-1 none): its component joins the
    cell's own zone.
    """
    rows = np.asarray(rows).reshape(-1)
    cols = np.asarray(cols).reshape(-1)
    act = cells.active
    region = np.zeros(act.size, dtype=np.int64)
    names, material, fuel, site = ["void"], [0], [False], [None]
    fuel_sites = {tuple(s) for s in fuel_sites}
    cm = None if cell_material is None else np.asarray(cell_material).reshape(-1)
    for rc in site_label:
        sel = act & (rows == rc[0]) & (cols == rc[1])
        if not sel.any():
            continue
        region[sel] = len(names)
        names.append(f"{site_label[rc]}{tuple(rc)}")
        if site_material is not None and rc in site_material:
            material.append(int(site_material[rc]))
        elif cm is not None:
            material.append(int(np.bincount(cm[sel]).argmax()))
        else:
            material.append(-1)
        fuel.append(tuple(rc) in fuel_sites)
        site.append(tuple(rc))
    if np.any(act & (region == 0)):
        raise ValueError("active cells outside every labelled site")
    mix = None
    if mix_material is not None:
        mm = np.asarray(mix_material).reshape(-1)
        mix = np.where(mm >= 0, region, -1).astype(np.int64)
    return EquivalenceZones(region_map=region.reshape(cells.shape),
                            mix_region_map=None if mix is None else mix.reshape(cells.shape),
                            names=tuple(names), material=np.array(material),
                            fuel=np.array(fuel), site=tuple(site))


def split_boundary_layer(zones: EquivalenceZones, cells: NodeCells, split=None):
    """Split each zone on the vacuum boundary into an inner and an outer zone.

    The outer zone is every node cell of the zone with a vertex on the vacuum
    boundary (``cells.touches``), named ``"<name>:outer"`` and appended.
    ``split`` lists the zones to split (default: every non-fuel zone but the
    void that touches the boundary; a split fuel zone would break assembly
    powers). Returns (zones, {zone: its outer zone}).
    """
    region = np.asarray(zones.region_map).reshape(-1)
    touch = cells.touches
    if split is None:
        split = [z for z in range(zones.n_zones)
                 if z != 0 and not zones.fuel[z] and np.any(touch & (region == z))]
    new = region.copy()
    names, material = list(zones.names), list(zones.material)
    fuel, site = list(zones.fuel), list(zones.site)
    outer_of = {}
    for z in split:
        o = len(names)
        outer_of[z] = o
        new[touch & (region == z)] = o
        names.append(f"{zones.names[z]}:outer")
        material.append(zones.material[z])
        fuel.append(False)
        site.append(zones.site[z])
    mix = zones.mix_region_map
    if mix is not None:
        m = np.asarray(mix).reshape(-1)
        mix = np.where((m == region) & (new != region), new, m).reshape(cells.shape)
    return _rebuild(zones, new.reshape(cells.shape), mix, names, material, fuel, site), outer_of


# sector-coordinate tolerance of drum_ring_sectors (fraction of a sector)
_SECTOR_TIE = 1e-9


def drum_ring_sectors(zones: EquivalenceZones, cells: NodeCells, drums, outer_of=None,
                      n_sectors: int = 4, r_inner=None, aligned: bool = True,
                      outer_arc_to_sector: bool = True, outer_sectors: bool = False,
                      core_centre=(0.0, 0.0)):
    """Split each drum zone into a core and ``n_sectors`` ring sectors fixed in space.

    drums : drum specs (``site``, ``centre``, ``inner``; as from
        :meth:`garnet.HexLattice.drum_specs`); the drum's zone is the
        non-outer zone of its site. Node cells of the zone with centroid at
        ``r_inner`` (default ``inner - 2 * (outer - inner)``) or more from the
        drum centre form the ring; the rest stays the core, renamed
        ``"<name>:core"``; sectors are appended as ``"<name>:s<k>"``.
    aligned : sector k spans outward azimuth + (k, k + 1) * 360/n, its
        boundaries on the drum's outward line (from ``core_centre``);
        ``False`` centres sector 0 on that line.
    outer_of : {zone: outer zone} of :func:`split_boundary_layer`; with
        ``outer_arc_to_sector`` the absorber fraction of the drum's outer-layer
        cells goes to the ring sector at the cell's azimuth, so the outer zone
        holds no absorber; with ``outer_sectors`` the outer layer is split
        into the same sectors instead (not recommended: with the arc facing
        out an outer sector is mostly absorber and SPH-DF has no solution).
    """
    outer_of = {} if outer_of is None else dict(outer_of)
    region = np.asarray(zones.region_map).reshape(-1)
    mix = None if zones.mix_region_map is None else np.asarray(zones.mix_region_map).reshape(-1).copy()
    new = region.copy()
    names, material = list(zones.names), list(zones.material)
    fuel, site = list(zones.fuel), list(zones.site)
    cen = cells.centroid
    dtheta = 2.0 * np.pi / n_sectors
    outer_zones = set(outer_of.values())
    moves = []
    for dm in drums:
        rc = tuple(dm["site"])
        cands = [z for z in range(zones.n_zones) if zones.site[z] == rc and z not in outer_zones]
        if len(cands) != 1:
            raise ValueError(f"drum at {rc}: expected one zone, found {len(cands)}")
        d = cands[0]
        cx, cy = dm["centre"]
        out_az = math.atan2(cy - core_centre[1], cx - core_centre[0])
        dx, dy = cen[:, 0] - cx, cen[:, 1] - cy
        r = np.hypot(dx, dy)
        shift = 0.0 if aligned else dtheta / 2.0
        # Ties: on the HP-MR drum-band mesh 48 ring centroids lie exactly on an
        # aligned sector boundary, where floor() of the sector coordinate was
        # decided by libm round-off -- differently on x86 and aarch64 (tables
        # generated on a GH200 then missed their own reference k by up to
        # 14 pcm on x86; +-1e-12 rad moved it by -39..+122 pcm). A cell within
        # _SECTOR_TIE of a boundary now always goes to the sector above.
        f = np.mod(np.arctan2(dy, dx) - out_az + shift, 2.0 * np.pi) / dtheta
        k = np.floor(f + _SECTOR_TIE).astype(int) % n_sectors
        ri = (dm["inner"] - 2.0 * (dm["outer"] - dm["inner"])) if r_inner is None else r_inner
        base = len(names)
        names[d] = f"{zones.names[d]}:core"
        for s in range(n_sectors):
            names.append(f"{zones.names[d]}:s{s}")
            material.append(zones.material[d])
            fuel.append(False)
            site.append(rc)
        ring = (region == d) & (r >= ri)
        new[ring] = base + k[ring]
        o = outer_of.get(d)
        if o is None:
            continue
        ocells = region == o
        if outer_sectors:
            held = sorted(set(k[ocells].tolist()))
            names[o] = f"{zones.names[o]}:s{held[0]}"
            for s in held[1:]:
                new[ocells & (k == s)] = len(names)
                names.append(f"{zones.names[o]}:s{s}")
                material.append(zones.material[o])
                fuel.append(False)
                site.append(rc)
        elif outer_arc_to_sector and mix is not None:
            moves.append((o, ocells, base + k))
    if mix is not None:
        mix = np.where((mix == region) & (new != region), new, mix)
        for o, ocells, sector in moves:
            mix = np.where(ocells & (mix == o), sector, mix)
    if np.any(np.bincount(new[cells.active], minlength=len(names))[1:] == 0):
        empty = [names[i] for i in np.flatnonzero(
            np.bincount(new[cells.active], minlength=len(names)) == 0) if i != 0]
        raise ValueError(f"empty zones {empty[:6]}: the node mesh is too coarse for "
                         f"{n_sectors} sectors (refine the drum band or use fewer)")
    return _rebuild(zones, new.reshape(cells.shape),
                    None if mix is None else mix.reshape(cells.shape),
                    names, material, fuel, site)


def drum_equivalence_zones(zones: EquivalenceZones, cells: NodeCells, drums,
                           n_sectors: int = 4, r_inner=None, aligned: bool = True,
                           core_centre=(0.0, 0.0)):
    """The baseline SPH-DF zoning from per-site zones: boundary split, then drum
    core and aligned ring sectors with absorber-free drum outer layers.
    Returns (zones, boundary zones (sorted list of the zones with vacuum
    edges), {zone: outer zone}).

    ``n_sectors`` was 8 until 2026-12-29. Four sectors interpolate better in
    drum angle on coarse tables and as well on 5 degree ones, the spacing to
    use when the drums move in a transient; one sector has no SPH-DF solution
    with the drums in (docs/qa/hpmr_modelling_review_2026-12.md). A table must
    be used with the number of sectors it was made with."""
    zs, outer_of = split_boundary_layer(zones, cells)
    zs = drum_ring_sectors(zs, cells, drums, outer_of, n_sectors=n_sectors, r_inner=r_inner,
                           aligned=aligned, outer_arc_to_sector=True, core_centre=core_centre)
    return zs, boundary_zones(zs, cells), outer_of


def boundary_zones(zones: EquivalenceZones, cells: NodeCells) -> list:
    """Sorted zones that own a vacuum edge (where boundary factors act)."""
    region = np.asarray(zones.region_map).reshape(-1)
    return sorted(set(region[cells.exposed].tolist()))


def inherit_zones(node_zones: EquivalenceZones, node_cells: NodeCells, fine_centroids,
                  fine_shape, fine_active=None, fine_mix_material=None,
                  absorber_ids=()) -> EquivalenceZones:
    """Carry node zones to a nested fine (reference) mesh by containment.

    Every fine cell takes the zone of the node cell containing its centroid
    (inactive or uncontained cells the void, zone 0). A fine cell's mixed
    component takes the node cell's mix zone when it is one of
    ``absorber_ids`` (the drum absorber; so with absorber-free outer layers
    the reference's arc fraction lands in the same ring sector), its own
    zone otherwise. Exact when every fine cell lies in one node cell, as for
    a raster refined by an integer factor (a multiple of ``2**levels`` for a
    drum-band mesh).
    """
    cen = np.asarray(fine_centroids, dtype=float).reshape(-1, 2)
    act = (np.ones(len(cen), bool) if fine_active is None
           else np.asarray(fine_active, bool).reshape(-1))
    parent = np.full(len(cen), -1)
    parent[act] = locate(cen[act], node_cells)
    if np.any(act & (parent < 0)):
        raise ValueError(f"{int((act & (parent < 0)).sum())} active fine cells lie in no "
                         "node cell: the meshes are not nested")
    nreg = np.asarray(node_zones.region_map).reshape(-1)
    region = np.where(parent >= 0, nreg[np.maximum(parent, 0)], 0)
    region = np.where(act, region, 0)
    mix = None
    if fine_mix_material is not None:
        fm = np.asarray(fine_mix_material).reshape(-1)
        nmix = (nreg if node_zones.mix_region_map is None
                else np.asarray(node_zones.mix_region_map).reshape(-1))
        pm = np.where(parent >= 0, nmix[np.maximum(parent, 0)], -1)
        pm = np.where(pm >= 0, pm, region)
        is_abs = np.isin(fm, list(absorber_ids)) & act
        mix = np.where(is_abs, pm, np.where(fm >= 0, region, -1)).astype(np.int64)
    return replace(node_zones, region_map=region.reshape(fine_shape),
                   mix_region_map=None if mix is None else mix.reshape(fine_shape))


def drum_core_zones(lattice, model, n_sectors: int = 4, r_inner=None,
                    aligned: bool = True):
    """Baseline SPH-DF zones of a :class:`garnet.HexLattice` with control drums.

    model : the lattice's :meth:`~garnet.HexLattice.build` (raster) or
    :meth:`~garnet.HexLattice.build_mesh` (drum band refined). Sites are
    named by their material (``"fuel(0, 1)"``), drums ``"drum(R, C)"``; fuel
    sites are those whose material has fission. Returns (zones, NodeCells,
    boundary zones, drum specs). ``n_sectors``: see
    :func:`drum_equivalence_zones`. For drums with an ``outside`` material pass
    :func:`garnet.drum_mesh.pure_absorber` of the model, here and to whatever
    takes its ``mix_weight``.
    """
    from .hexraster import cell_sites, point_sites
    drums = lattice.drum_specs()
    if hasattr(model, "mesh"):
        cells = NodeCells.from_mesh(model.mesh)
        rows, cols = point_sites(cells.centroid, lattice.pitch)
        cm, mm = model.cell_material, model.mix_material
    else:
        cells = NodeCells.from_raster(model.raster, model.active)
        rows, cols = cell_sites(model.raster, lattice.pitch)
        cm, mm = model.material_map, model.mix_material
    drum_sites = {tuple(d["site"]) for d in drums}
    label = {rc: ("drum" if rc in drum_sites else mat.name) for rc, mat in lattice._sites.items()}
    fuel = [rc for rc, mat in lattice._sites.items()
            if rc not in drum_sites and np.any(np.asarray(mat.nu_sigma_f) > 0)]
    base = site_zones(cells, rows, cols, label, fuel, cell_material=cm, mix_material=mm)
    zones, bz, _ = drum_equivalence_zones(base, cells, drums, n_sectors=n_sectors,
                                          r_inner=r_inner, aligned=aligned)
    return zones, cells, bz, drums


# --------------------------------------------------------------------------
# The SPH-DF node solve
# --------------------------------------------------------------------------
class ArcZones(NamedTuple):
    """Zones of :func:`arc_drum_zones`, for ``coarse = model.with_zones(z.regions)`` and
    ``coarse.sph(reference, z.regions, follow=z.follow, streaming=z.streaming)``.

    regions : (n_cells,) zone of every cell.
    keys    : per zone (place, part, sector, edge): the hexagon or group of equivalent hexagons;
              the material slot, -1 for the air gap of a drum; 0 or the drum sector 1..n; 1 for
              the row of cells on the boundary. Equal keys are the same zone at every drum
              angle, which is what a table in angle interpolates.
    follow, streaming : as :meth:`MeshModel.sph` takes them: the gaps take the factor of the
              drum body beside them, and those on the boundary carry its leakage.
    boundary : the zones with a leakage to match, ``boundary_regions`` of :meth:`MeshModel.sph`.
    In 3-D (:func:`arc_layer_zones`) a key has the axial level as its fifth number."""
    regions: np.ndarray
    keys: list
    follow: dict
    streaming: dict
    boundary: list = None


def arc_drum_zones(problem, drums, pitch: float, *, body: int, n_sectors: int = 4,
                   r_inner=None, merge=None) -> ArcZones:
    """SPH-DF zones of a 2-D core meshed along its drum arcs (:func:`garnet.drum_mesh.conform_drums`).

    Every hexagon is a zone, split where it lies on the boundary into the row of cells that
    touch it and the rest (not in fuel); a drum is a core, ``n_sectors`` sectors of its body
    beyond ``r_inner`` (default 2 cm inside the absorber) fixed in space and counted from the
    drum's outward line, its absorber, and the air gap of every sector. Fast neutrons stream
    along that gap to the edge behind the absorber, which a zone factor cannot make diffusion
    do: without ``streaming`` the HP-MR has no SPH-DF solution (34 % of a leakage missing).

    problem : a TriMeshProblem; ``material_slot`` names the absorber and the air of ``drums``
    drums   : drum specs with ``site`` and ``outside_id``
    body    : material slot of the drum body
    merge   : None, one place per hexagon; "rotation", one for hexagons that a turn by 60
              degrees about the origin exchanges (all drums at one angle); "mirror", also for
              mirror images (drums at 0 or 180 degrees only)."""
    from scipy.spatial import cKDTree

    from .hexraster import point_sites
    if merge not in (None, "rotation", "mirror"):
        raise ValueError(f"merge must be None, 'rotation' or 'mirror', got {merge!r}")
    mesh, xy = problem.mesh, problem.mesh.centroid
    if xy.shape[1] != 2:
        raise ValueError("arc_drum_zones needs a 2-D mesh")
    slot = np.asarray(problem.material_slot)[problem.cell_material]
    rows, cols = point_sites(xy, pitch)
    _, place = np.unique(np.column_stack([rows, cols]), axis=0, return_inverse=True)
    place = place.reshape(-1)
    ends = []                                             # the corners of the boundary
    for face, normal, centre in zip(mesh.bfaces, mesh.bface_normal, mesh.bface_center):
        half = 0.5 * float(face[1]) * np.array([normal[1], -normal[0]])
        ends += [centre + half, centre - half]
    corner = cKDTree(np.array(ends)).query(np.asarray(mesh.coords))[0] < 1e-6
    edge = np.array([bool(corner[list(c)].any()) for c in mesh.cells])
    part, sector = slot.copy(), np.zeros(slot.size, int)
    fuel = np.array([bool(np.any(m.nu_sigma_f)) for m in problem.materials])[problem.cell_material]
    for d in drums:
        if d.get("site") is None or d.get("outside_id") is None:
            raise ValueError("every drum needs its site and the slot of the air around it")
        own = (rows == d["site"][0]) & (cols == d["site"][1])
        offset = xy - np.asarray(d["centre"])
        outward = np.arctan2(d["centre"][1], d["centre"][0])
        turn = np.mod(np.arctan2(offset[:, 1], offset[:, 0]) - outward, 2 * np.pi)
        number = 1 + np.minimum(((turn + 1e-9) * n_sectors / (2 * np.pi)).astype(int), n_sectors - 1)
        gap = own & (slot == d["outside_id"])
        beyond = np.hypot(*offset.T) > (d["inner"] - 2.0 if r_inner is None else r_inner)
        ring = (own & (slot == body) & beyond) | gap
        sector[ring] = number[ring]
        if merge == "mirror":
            sector[ring] = np.minimum(number, n_sectors + 1 - number)[ring]
        part[gap] = -1
    if merge is not None:
        where = np.array([xy[place == s].mean(axis=0) for s in range(place.max() + 1)])
        radius = np.round(10 * np.hypot(*where.T)).astype(int)
        angle = np.round(np.degrees(np.arctan2(where[:, 1], where[:, 0]))).astype(int) % 60
        group = 100 * radius + np.where(radius > 10, angle if merge == "rotation" else 0, 0)
        place = group[place]
    keys, regions = np.unique(np.column_stack([place, part, sector, edge & ~fuel]), axis=0,
                              return_inverse=True)
    regions, keys = regions.reshape(-1), [tuple(int(v) for v in k) for k in keys]
    index = {k: i for i, k in enumerate(keys)}
    bodies = {k[:3]: i for i, k in enumerate(keys) if k[1] == body}
    follow = {index[k]: bodies.get((k[0], body, k[2]), bodies.get((k[0], body, 0)))
              for k in keys if k[1] == -1}
    if None in follow.values():
        raise ValueError(f"no drum body (slot {body}) beside an air gap")
    streaming = {}
    for k in keys:
        if k[1] == -1 and k[3]:
            for same in (k, k[:3] + (0,)):
                if same in index:
                    streaming[index[same]] = index[k]
    return ArcZones(regions, keys, follow, streaming, [i for i, k in enumerate(keys) if k[3]])


_CONSTANTS = ("diffusion", "sigma_a", "nu_sigma_f", "sigma_s", "chi", "total", "kappa_fission")


def zones_at(mesh, regions, points):
    """The zone of every point (N, 2) of a 2-D ``mesh`` whose cells have the zones ``regions``: the zones of a
    coarse core on the cells of a finer one, from their centroids."""
    from scipy.spatial import cKDTree
    coords, points = np.asarray(mesh.coords)[:, :2], np.asarray(points, dtype=float)[:, :2]
    centre = np.asarray(mesh.centroid)[:, :2]
    near = cKDTree(centre).query(points, k=min(96, len(centre)))[1]
    cells = [coords[list(c)] for c in mesh.cells]
    found = np.full(len(points), -1)
    for column in near.reshape(len(points), -1).T:
        for p in np.flatnonzero(found < 0):
            v = cells[column[p]]
            side = np.roll(v, -1, axis=0) - v
            cross = side[:, 0] * (points[p, 1] - v[:, 1]) - side[:, 1] * (points[p, 0] - v[:, 0])
            if cross.min() >= -1e-9 or cross.max() <= 1e-9:
                found[p] = column[p]
    if np.any(found < 0):
        raise ValueError(f"{np.count_nonzero(found < 0)} points lie in no cell of the mesh")
    return np.asarray(regions).reshape(-1)[found]


@dataclass
class ZoneReference:
    """What an SPH-DF fit needs of its reference, zone by zone: takes the place of the reference result in
    ``coarse.with_zones(regions, reference)`` and ``coarse.sph(reference, regions, boundary_regions=...)``, so that the
    reference may have a mesh of its own (every pin resolved) or come from several solutions.

    materials : flux-weighted constants per zone;  flux (Z, G) : average flux, for a total production of 1
    volume (Z,);  current (Z, G) : outward current through the vacuum boundary;  k_eff."""
    materials: list
    flux: np.ndarray
    volume: np.ndarray
    current: np.ndarray
    k_eff: float

    @classmethod
    def of(cls, result, regions) -> "ZoneReference":
        """From an S_N or 2D/1D ``result`` on a mesh (``keep_solver=True``) and the zone of each of its cells."""
        if result.solver is None or not result.converged:
            raise ValueError("a converged result with its solver is needed: steady(..., keep_solver=True)")
        regions = np.asarray(regions).reshape(-1)
        hom = result.homogenize(regions)
        current = np.zeros_like(hom.region_flux)
        for zone, pair in result.solver.region_partial_currents(result.raw, regions)[1].items():
            current[zone] = pair[:, 0] - pair[:, 1]
        made = sum(v * float(np.dot(m.nu_sigma_f, f)) for m, f, v in zip(hom.materials, hom.region_flux, hom.region_volume))
        return cls(list(hom.materials), hom.region_flux / made, np.asarray(hom.region_volume), current / made, float(result.k_eff))

    @property
    def balance_k(self) -> float:
        """Production over absorption and leakage: ``k_eff`` itself for one solution, and the k a fit reproduces."""
        made = lost = 0.0
        for m, f, v in zip(self.materials, self.flux, self.volume):
            made += v * float(np.dot(m.nu_sigma_f, f))
            lost += v * float(np.dot(m.sigma_a, f))
        return made / (lost + float(self.current.sum()))

    def refined(self, coarse: "ZoneReference", fine: "ZoneReference", plane, core) -> "ZoneReference":
        """This 3-D reference with the mesh correction of two 2-D ones, on its own plane mesh (``coarse``) and on a
        fine one: constants, fluxes and side leakage of every zone times fine / coarse of its plane zone.

        plane (Z,) : the zone of the plane each zone lies in;  core (Z,) : whether it lies within the fuel's height
        or holds the same materials there (False, such as the reflector over a fuel assembly: unchanged). On the
        HP-MR with its pins the step from refine 8 to 16 is 1,039 / 918 / 954 pcm of k in 3-D and 1,006 / 885 / 907
        in 2-D."""
        plane, core = np.asarray(plane), np.asarray(core, dtype=bool)

        def ratio(a, b):
            a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
            return np.divide(a, b, out=np.ones_like(a), where=np.abs(b) > 1e-14 * np.abs(b).max(initial=0.0))
        materials, flux, current = list(self.materials), self.flux.copy(), self.current.copy()
        for z in np.flatnonzero(core):
            a, b = fine.materials[plane[z]], coarse.materials[plane[z]]
            new = {n: np.asarray(getattr(materials[z], n)) * ratio(getattr(a, n), getattr(b, n)) for n in _CONSTANTS
                   if all(getattr(m, n, None) is not None for m in (a, b, materials[z]))}
            if "chi" in new and new["chi"].sum() > 0.0:
                new["chi"] = new["chi"] / new["chi"].sum()
            materials[z] = materials[z].replace(**new)
            flux[z] = flux[z] * ratio(fine.flux[plane[z]], coarse.flux[plane[z]])
            current[z] = current[z] * ratio(fine.current[plane[z]], coarse.current[plane[z]])
        out = type(self)(materials, flux, self.volume, current, self.k_eff * fine.k_eff / coarse.k_eff)
        made = sum(v * float(np.dot(m.nu_sigma_f, f)) for m, f, v in zip(out.materials, out.flux, out.volume))
        out.flux, out.current = out.flux / made, out.current / made
        return out

    def save(self, path):
        arrays = {n: np.array([np.asarray(getattr(m, n)) for m in self.materials]) for n in _CONSTANTS
                  if all(getattr(m, n, None) is not None for m in self.materials)}
        np.savez_compressed(path, flux=self.flux, volume=self.volume, current=self.current, k_eff=self.k_eff,
                            names=np.array([m.name for m in self.materials]), **arrays)

    @classmethod
    def load(cls, path) -> "ZoneReference":
        from .materials import Material
        with np.load(path) as d:
            given = [n for n in _CONSTANTS if n in d]
            materials = [Material(name=str(name), **{n: d[n][i] for n in given}) for i, name in enumerate(d["names"])]
            return cls(materials, d["flux"], d["volume"], d["current"], float(d["k_eff"]))


class ArcSphTable:
    """SPH or SPH-DF factors of a core meshed along its drum arcs against the drum angle.

    From fits at ``angles`` whose zones have the same keys at every angle (``merge`` None or
    "rotation", and the same axial levels): :meth:`add` each ``(angle, zones, result)``, the result
    of ``coarse.sph(...)``. :meth:`at` gives the corrected core at any angle between them,
    factors linear in angle, every cell keeping its own material. The cells that the ends of an arc
    cut stay mixed as they are (:attr:`CUT_POWER`). Measured on the 2-D HP-MR, 11 groups: 11 pcm and
    0.2 % of an assembly's power halfway through steps of 15 degrees, 17 pcm with 30.

    Per angle: ``mu`` (Z, G) factor of a zone's cross sections, ``diffusion`` (Z, G) that of its
    D (another one in a streaming gap), ``gamma`` (Z, G) of its boundary faces (1 inside), and
    ``wall`` (G,) for the walls of a streaming channel, or None.

    ``constants`` of :meth:`add`: zones whose cells take the fitted reference's constants, interpolated too,
    in place of the core's own material (fuel assemblies whose reference has its pins resolved)."""

    #: The cells an end of the arc cuts take the factor of the drum's body (None), or (1 - w^p) body + w^p absorber with
    #: p this number and w their share of absorber. An experiment: no choice holds everywhere. HP-MR, 2-D, 11 groups,
    #: a turn of 3 degrees from 90 / from 45: S_N 205 / 204 pcm; None 271 / not run; p = 2, chosen on the first, 204 / 138;
    #: diffusion without factors 175 / 147 (2027-01-02). Between its angles a table of SPH-DF is no better than that.
    CUT_POWER = None

    def __init__(self):
        self.keys, self._rows, self._own = None, {}, {}

    @property
    def angles(self) -> list:
        return sorted(self._rows)

    def add(self, angle, zones: ArcZones, result, constants=None) -> "ArcSphTable":
        """``constants`` : {zone: Material}, the same zones at every angle."""
        if not result.converged:
            raise ValueError(f"the fit at {angle:g} degrees did not converge (residual {result.residual:.1e})")
        if self.keys is None:
            self.keys = list(zones.keys)
        elif self.keys != list(zones.keys):
            raise ValueError(f"the zones at {angle:g} degrees are not those of the table: same merge= and levels?")
        mu = np.asarray(result.factors, dtype=float)
        gamma = np.ones_like(mu)
        if result.bcf is not None:
            gamma[list(result.boundary_regions)] = result.bcf
        spread = mu if result.diffusion_factors is None else np.asarray(result.diffusion_factors, dtype=float)
        cavity = getattr(result.model, "cavity", None)
        wall = None if cavity is None else cavity.wall_factors
        constants = constants or {}
        if self._own and sorted(constants) != sorted(next(iter(self._own.values()))):
            raise ValueError("constants= must name the same zones at every angle")
        if self._rows and bool(self._own) != bool(constants):
            raise ValueError("constants= at every angle or at none")
        if constants:
            self._own[float(angle)] = dict(constants)
        self._rows[float(angle)] = (mu, spread, gamma, wall)
        return self

    def join(self, other: "ArcSphTable") -> "ArcSphTable":
        """Take the angles of another table of the same zones."""
        if self.keys is not None and (self.keys != other.keys or bool(self._own) != bool(other._own)):
            raise ValueError("the tables have other zones")
        self.keys = other.keys
        self._rows.update(other._rows)
        self._own.update(other._own)
        return self

    def _constants(self, angle) -> dict:
        """{zone: Material} at ``angle``, linear between the table's."""
        if not self._own:
            return {}
        low, high, w = self._between(angle)
        out = {}
        for zone, a in self._own[low].items():
            b = self._own[high][zone]
            out[zone] = a.replace(**{n: (1.0 - w) * np.asarray(getattr(a, n)) + w * np.asarray(getattr(b, n))
                                     for n in _CONSTANTS if getattr(a, n, None) is not None})
        return out

    def save(self, path):
        rows = [self._rows[a] for a in self.angles]
        walls = {} if rows[0][3] is None else {"wall": np.array([r[3] for r in rows])}
        if self._own:
            zones = sorted(self._own[self.angles[0]])
            walls["own"] = np.array(zones)
            for n in _CONSTANTS:
                if all(getattr(self._own[a][z], n, None) is not None for a in self.angles for z in zones):
                    walls["own_" + n] = np.array([[np.asarray(getattr(self._own[a][z], n)) for z in zones] for a in self.angles])
        np.savez_compressed(path, keys=np.array(self.keys), angles=self.angles, mu=np.array([r[0] for r in rows]),
                            diffusion=np.array([r[1] for r in rows]), gamma=np.array([r[2] for r in rows]), **walls)

    @classmethod
    def load(cls, path) -> "ArcSphTable":
        out = cls()
        with np.load(path) as d:
            out.keys = [tuple(int(v) for v in k) for k in d["keys"]]
            walls = d["wall"] if "wall" in d else [None] * len(d["angles"])
            out._rows = {float(a): (m, f, g, w) for a, m, f, g, w in
                         zip(d["angles"], d["mu"], d["diffusion"], d["gamma"], walls)}
            if "own" in d:
                from .materials import Material
                given = [n for n in _CONSTANTS if "own_" + n in d]
                arrays = {n: d["own_" + n] for n in given}
                out._own = {float(a): {int(z): Material(name=f"zone {z}", **{n: arrays[n][i, j] for n in given})
                                       for j, z in enumerate(d["own"])} for i, a in enumerate(d["angles"])}
        return out

    def factors(self, angle):
        """(mu, diffusion, gamma, wall) at ``angle``, which must lie within the table."""
        low, high, w = self._between(angle)
        return tuple(None if a is None else (1.0 - w) * np.asarray(a) + w * np.asarray(b)
                     for a, b in zip(self._rows[low], self._rows[high]))

    def _between(self, angle):
        """The table's angles around ``angle`` and the weight of the upper one."""
        known, angle = self.angles, float(angle)
        if not known or not known[0] - 1e-9 <= angle <= known[-1] + 1e-9:
            raise ValueError(f"{angle:g} degrees is outside the table ({known})")
        i = min(max(int(np.searchsorted(known, angle, side="right")) - 1, 0), max(len(known) - 2, 0))
        low, high = known[i], known[min(i + 1, len(known) - 1)]
        return low, high, 0.0 if high == low else min(max((angle - low) / (high - low), 0.0), 1.0)

    def _pairs(self, zones, cells, per_zone):
        """Index of the corrected material of every cell: ``per_zone`` slots a zone, in the order of its materials."""
        pairs, cell = np.unique(np.column_stack([zones.regions, np.asarray(cells)]), axis=0, return_inverse=True)
        first = np.searchsorted(pairs[:, 0], pairs[:, 0])
        rank = np.arange(len(pairs)) - first
        if rank.max() >= per_zone:
            raise ValueError(f"a zone holds {rank.max() + 1} materials, more than per_zone={per_zone}")
        return pairs, pairs[:, 0] * per_zone + rank, cell.reshape(-1)

    def at(self, angle, problem, zones: ArcZones, per_zone: int = 8):
        """(materials, cell_material, None, None, bcf) of ``problem``, the core turned to ``angle``, whose zones
        there are ``zones``: a frame for ``at=`` of :meth:`MeshModel.transient`. The list always has ``per_zone``
        materials a zone, in one order, as per-material kinetics need."""
        from .sph import _scale_material
        if list(zones.keys) != self.keys:
            raise ValueError("these zones are not those of the table")
        mu, spread, gamma, _ = self.factors(angle)
        constants = self._constants(angle)
        pairs, slot, cell = self._pairs(zones, problem.cell_material, per_zone)
        out = [None] * (len(self.keys) * per_zone)
        share = getattr(problem, "absorber_share", None) or {}
        dark = {}
        if share:
            absorber = problem.drums[0]["absorber_id"]
            dark = {(k[0], *k[4:]): i for i, k in enumerate(self.keys) if k[1] == absorber}
        for (zone, own), s in zip(pairs, slot):
            m, f, d = constants.get(int(zone), problem.materials[own]), mu[zone], spread[zone]
            if own in share and self.CUT_POWER is not None:
                # a cell that an end of the arc cuts, in a zone of the drum's body: its factor goes from the body's
                # to the absorber's (2 to 3 in the lower groups) with the square of the absorber's share
                key, w = self.keys[zone], share[own] ** self.CUT_POWER
                at = dark[(key[0], *key[4:])]
                f, d = (1.0 - w) * f + w * mu[at], (1.0 - w) * d + w * spread[at]
            out[s] = _scale_material(m, f).replace(diffusion=np.asarray(m.diffusion) * d)
        for zone in range(len(self.keys)):                    # unused slots repeat the zone's first
            row = out[zone * per_zone:(zone + 1) * per_zone]
            out[zone * per_zone:(zone + 1) * per_zone] = [row[0] if m is None else m for m in row]
        return out, slot[cell], None, None, gamma[zones.regions].T.copy()

    def model(self, angle, problem, zones: ArcZones, per_zone: int = 8):
        """The corrected core at ``angle`` as a :class:`MeshModel`, its kinetics with the speeds v / mu of this angle
        (:func:`garnet.sph.sph_kinetics`) and its streaming channel with the walls' factors. A transient started
        from it with ``at=`` frames of :meth:`at` keeps these speeds and wall factors."""
        from .sph import sph_kinetics
        materials, cells, _, _, bcf = self.at(angle, problem, zones, per_zone)
        out = problem.to_model()
        mu, _, _, wall = self.factors(angle)
        out._materials, out._cellmat, out._drum_rims, out._sph_bcf = materials, cells, None, bcf
        if out.cavity is not None:
            out.cavity, out._cavity_own = out.cavity.with_wall_factors(wall), False
        if out._kinetics is not None:
            out.set_kinetics(sph_kinetics(out._kinetics, np.repeat(mu, per_zone, axis=0)))
        return out


def arc_layer_zones(plane: ArcZones, heights, fuel_ends, *, fuel: int, absorber: int,
                    channel=None, streams: bool = True, bounds=(3.0, 10.0, 30.0),
                    end_gaps: str = "free") -> ArcZones:
    """The zones of :func:`arc_drum_zones` times axial levels, for SPH-DF in 3-D:
    ``coarse.sph(reference, z.regions, boundary_regions=z.boundary, follow=z.follow,
    streaming=z.streaming)`` on a mesh of the plane's cells in the layers ``heights``.

    Levels from the bottom: the outermost layer, the rest of the axial reflector, the fuel from
    its end to ``bounds`` (cm from the nearer end of ``fuel_ends``, (low, high)), and the same
    above. The outermost layer has its own rates, and its leakage through the end is matched
    like the side's: on the HP-MR that leakage is 3 % of all neutrons, and 210 pcm of k were
    missing without. It must be thin (2 cm), and so must the layers at the fuel's ends (1 cm,
    growing by 1.5): a zone leaks at most D flux / distance whatever its factors.

    fuel, absorber : their material slots in ``plane.keys``. The absorber of the outermost layer
              takes the factor of the layer beside it: it hardly leaks.
    channel : plane zone of an empty hole, or None. It takes the factor of the fuel nearest to the
              axis: as one zone over the height if it ``streams`` (``set_cavity``), level by level
              if it is meshed as air.
    end_gaps : the drums' gaps on the boundary in the outermost layer do not stream; "free": their
              leakage is not matched; "boundary": it is, by their boundary factor."""
    if end_gaps not in ("free", "boundary"):
        raise ValueError(f"end_gaps must be 'free' or 'boundary', got {end_gaps!r}")
    z = np.asarray(heights, dtype=float)
    low, high = (float(h) for h in fuel_ends)
    bounds = np.asarray(bounds, dtype=float).reshape(-1)
    if np.any(np.diff(z) <= 0.0) or any(np.abs(z - h).min() > 1e-6 for h in (low, high)):
        raise ValueError("heights must increase and include the ends of the fuel")
    if np.any(np.diff(np.r_[0.0, bounds]) <= 0.0) or 2.0 * bounds.max(initial=0.0) >= high - low:
        raise ValueError("bounds must increase from above 0 to less than half the fuel's height")
    n, layers = bounds.size, z.size - 1
    middle, top = 0.5 * (z[1:] + z[:-1]), 2 * n + 4
    depth = np.minimum(middle - low, high - middle)
    step = np.searchsorted(bounds, depth, side="right")
    level = np.where(middle > 0.5 * (low + high), 2 + 2 * n - step, 2 + step)
    level = np.where(middle < low, 1, np.where(middle > high, top - 1, level))
    level[0], level[-1] = 0, top
    if set(level) != set(range(top + 1)):
        raise ValueError("every axial level needs a layer: at least two in each axial reflector and "
                         f"one between consecutive bounds (levels {sorted(set(range(top + 1)) - set(level.tolist()))} have none)")
    count, ends = len(plane.keys), (0, top)
    inner = min((k[0], i) for i, k in enumerate(plane.keys) if k[1] == fuel)[1]
    whole = channel if streams else None
    number, keys = {}, []
    for i, key in enumerate(plane.keys):
        for l in range(top + 1):
            if i == whole and l:
                number[i, l] = number[i, 0]
                continue
            number[i, l] = len(keys)
            keys.append(key + ((1 + n + 1 if i == whole else l),))
    follow, streaming, boundary = {}, {}, []
    for i, key in enumerate(plane.keys):
        gap = i in plane.follow
        for l in range(top + 1):
            if i == channel:
                follow[number[i, l]] = number[inner, 2 + n if streams else l]
                continue
            if gap:
                follow[number[i, l]] = number[plane.follow[i], l]
            elif l in ends and key[1] == absorber:
                follow[number[i, l]] = number[i, 1 if l == 0 else top - 1]
            if i in plane.streaming and l not in ends:
                streaming[number[i, l]] = number[plane.streaming[i], l]
            if key[3] and not (gap and l in ends and end_gaps == "free"):
                boundary.append(number[i, l])
            elif not key[3] and l in ends and number[i, l] not in follow:
                boundary.append(number[i, l])
    table = np.array([[number[i, l] for l in range(top + 1)] for i in range(count)])
    regions = table[np.tile(plane.regions, layers), np.repeat(level, plane.regions.size)]
    return ArcZones(regions, keys, follow, streaming, boundary)


class SphDfNode:
    """Coarse diffusion model for :func:`garnet.sph.sph_bcf_correct`.

    ``node(materials, gamma)`` solves the node model with zone ``materials``
    and boundary discontinuity factors ``gamma`` (B, G) on the vacuum edges
    of ``boundary`` zones, and returns (zone-average flux (R, G), k, boundary
    leakage (B, G)); :meth:`solve_full` returns the cell flux instead of the
    zone average. Warm-started from the previous solve. Build it with
    :meth:`raster` (``TriDiffusionEigenSolver``) or :meth:`mesh`
    (``UnstructuredDiffusionSolver``, e.g. a drum-band refined mesh).
    """

    def __init__(self, kind, zones, boundary, device="cpu", tol=None, interfaces=None, **geo):
        self.kind, self.zones, self.boundary = kind, zones, list(boundary)
        self.interfaces = None if interfaces is None else [tuple(p) for p in interfaces]
        self.device = device
        self.tol = dict(tol_k=1e-11, tol_source=1e-10) if tol is None else dict(tol)
        self.geo = geo
        self._last = {"state": None, "k": 1.0}

    @classmethod
    def raster(cls, zones, boundary, grid, active, mix_weight=None, mask_bc="vacuum",
               device="cpu", wielandt_shift=None, tol=None, interfaces=None):
        """``interfaces``: zone pairs (a, b) that carry discontinuity factors
        (:func:`zone_interfaces`). The node then takes their log ratios
        ln(f_a / f_b) (I, G) as a third argument and also returns the net
        current from a to b and the exchange current phi_s / 4, both (I, G)."""
        return cls("raster", zones, boundary, device, tol, interfaces, grid=grid, active=active,
                   mix_weight=mix_weight, mask_bc=mask_bc, wielandt_shift=wielandt_shift)

    @classmethod
    def mesh(cls, zones, boundary, problem, device="cpu", tol=None):
        """``problem``: a :class:`garnet.drum_mesh.TriMeshProblem`; its
        absorber enters with its own area (:func:`garnet.drum_mesh.pure_absorber`)."""
        from .drum_mesh import pure_absorber
        return cls("mesh", zones, boundary, device, tol, problem=pure_absorber(problem))

    def _cell_volume(self):
        if self.kind == "raster":
            return self.geo["grid"].cell_volume
        return np.asarray(self.geo["problem"].mesh.area)

    def _mix(self):
        z = self.zones
        if z.mix_region_map is None:
            return {}
        w = self.geo["mix_weight"] if self.kind == "raster" else self.geo["problem"].mix_weight
        return dict(mix_material=z.mix_region_map, mix_weight=w)

    def face_df(self, log_ratio):
        """The operator's per-face factors of one group: exp(+-ln(f_a/f_b)/2) on
        the two sides of every face of an interface, 1 elsewhere."""
        table = np.ones((self.zones.n_zones,) * 2)
        a, b = np.array(self.interfaces, dtype=int).reshape(-1, 2).T
        table[a, b], table[b, a] = np.exp(0.5 * log_ratio), np.exp(-0.5 * log_ratio)
        out = ()
        for left, right in _raster_faces(np.asarray(self.zones.region_map)):
            out += (table[left, right], table[right, left])
        return out

    def _interface_currents(self, op, flux, active):
        """(net current a to b, exchange current phi_s / 4), one group, (I,)."""
        Z = self.zones.n_zones
        a, b = np.array(self.interfaces, dtype=int).reshape(-1, 2).T
        index = np.full((Z, Z), -1)
        index[a, b], index[b, a] = np.arange(a.size), np.arange(a.size)
        sign = np.zeros((Z, Z))
        sign[a, b], sign[b, a] = 1.0, -1.0
        net, exchange = np.zeros(a.size), np.zeros(a.size)
        pairs = zip(_raster_faces(np.asarray(self.zones.region_map)), _raster_faces(flux),
                    _raster_faces(np.asarray(active, bool)),
                    ((op.a_hyp, op.b_hyp), (op.a_v, op.b_v), (op.a_h, op.b_h)))
        for (rl, rr), (pl, pr), (al, ar), (wa, wb) in pairs:
            use = (index[rl, rr] >= 0) & al & ar
            i, s = index[rl, rr][use], sign[rl, rr][use]
            J = (asnumpy(wa) * pl - asnumpy(wb) * pr)[use] * op.face_area * op.j_scale
            net += np.bincount(i, weights=s * J, minlength=a.size)
            exchange += np.bincount(i, weights=0.125 * op.face_area * (pl + pr)[use],
                                    minlength=a.size)
        return net, exchange

    def solve_full(self, materials, gamma=None, log_df=None):
        """(cell flux (G, *shape), k, boundary leakage (B, G)), and with
        interfaces the net and exchange currents (I, G)."""
        z = self.zones
        G = materials[0].n_groups
        region = np.asarray(z.region_map)
        gamma = (np.ones((len(self.boundary), G)) if gamma is None
                 else np.asarray(gamma, dtype=float))
        bcf = np.ones((G,) + region.shape)
        for b, reg in enumerate(self.boundary):
            bcf[:, region == reg] = gamma[b][:, None]
        last = self._last
        if self.kind == "raster":
            from .tri import TriDiffusionEigenSolver, tri_boundary_leakage
            geo = self.geo
            # None: the plain iteration, which a warm start of the fit suits
            shift = dict(wielandt_shift=geo["wielandt_shift"] or None)
            linked = self.interfaces is not None
            extra = self._mix()
            if linked:
                log_df = (np.zeros((len(self.interfaces), G)) if log_df is None
                          else np.asarray(log_df, dtype=float))
                extra.update(df=[self.face_df(log_df[:, g]) for g in range(G)],
                             linear_solver="bicgstab")
            s = TriDiffusionEigenSolver(geo["grid"], materials, region, active=geo["active"],
                                        mask_bc=geo["mask_bc"], device=self.device,
                                        bcf=bcf, **extra)
            r = s.solve(state0=last["state"], k_guess=last["k"], **shift, **self.tol)
            last["state"], last["k"] = [r.flux[g] for g in range(G)], r.k_eff
            flux = r.flux_numpy
            leak = np.array([tri_boundary_leakage(s.ops[g], flux[g], region, z.n_zones,
                                                  geo["active"])[self.boundary]
                             for g in range(G)]).T
            if linked:
                found = [self._interface_currents(s.ops[g], flux[g], geo["active"])
                         for g in range(G)]
                return (flux, r.k_eff, leak) + tuple(np.array(x).T for x in zip(*found))
            return flux, r.k_eff, leak
        from .mesh import UnstructuredDiffusionSolver
        q = self.geo["problem"]
        mats, cell_mat = q.solver_materials(materials, region, z.mix_region_map)
        s = UnstructuredDiffusionSolver(q.mesh, mats, cell_mat, q.alpha_boundary,
                                        device=self.device, bcf=bcf)
        r = s.solve(initial_flux=last["state"], k_guess=last["k"], **self.tol)
        flux = asnumpy(r.flux)
        last["state"], last["k"] = flux, r.k_eff
        leak = np.array([s.boundary_leakage(g, flux[g], region, z.n_zones)[self.boundary]
                         for g in range(G)]).T
        return flux, r.k_eff, leak

    def __call__(self, materials, gamma=None, log_df=None):
        from .sph import region_average
        flux, k, leak, *currents = self.solve_full(materials, gamma, log_df)
        avg = region_average(flux, self.zones.region_map, cell_volume=self._cell_volume(),
                             **self._mix())
        R = self.zones.n_zones
        if avg.shape[0] < R:
            avg = np.vstack([avg, np.zeros((R - avg.shape[0], avg.shape[1]))])
        return (avg, k, leak, *currents)


def _raster_faces(field):
    """The two sides of every interior face family of a triangular raster, in
    the operator's order: hypotenuse, rows, columns (down side, up side)."""
    down, up = field[:, :, 0], field[:, :, 1]
    return ((down, up), (down[1:, :], up[:-1, :]), (down[:, 1:], up[:, :-1]))


def zone_interfaces(zones: EquivalenceZones, active, touching=None) -> list:
    """Sorted pairs (a < b) of raster zones that share a face; ``touching``
    keeps the pairs with at least one of these zones."""
    found = set()
    for (rl, rr), (al, ar) in zip(_raster_faces(np.asarray(zones.region_map)),
                                  _raster_faces(np.asarray(active, bool))):
        use = al & ar & (rl != rr)
        pairs = np.sort(np.stack([rl[use], rr[use]], axis=1), axis=1)
        found |= set(map(tuple, np.unique(pairs, axis=0).tolist()))
    if touching is not None:
        keep = set(int(z) for z in touching)
        found = {p for p in found if keep & set(p)}
    return sorted(found)


def reference_interface_currents(sn_solver, sn_result, fine_zones: EquivalenceZones,
                                 interfaces, boundary):
    """Reference currents of an S_N solve on zone surfaces: (net current a to b
    of each pair in ``interfaces`` (I, G), outgoing current through the vacuum
    boundary of each zone in ``boundary`` (B, G)). ``sn_solver``: a
    :class:`garnet.TriSNTransportSolver` or a mesh S_N solver
    (``region_partial_currents``), with the zones on its cells."""
    inner, outer = sn_solver.region_partial_currents(sn_result, np.asarray(fine_zones.region_map))
    G = np.shape(sn_result.flux)[0]
    zero = np.zeros((G, 2))
    net = [inner.get((a, b), zero) @ [1.0, -1.0] for a, b in interfaces]
    return (np.array(net).reshape(-1, G),
            np.array([outer.get(b, zero)[:, 0] for b in boundary]).reshape(-1, G))


def reference_boundary_currents(sn_solver, sn_result, fine_zones: EquivalenceZones,
                                boundary) -> np.ndarray:
    """Reference outgoing current through the vacuum boundary of each zone in
    ``boundary``, (B, G), from a converged :class:`garnet.TriSNTransportSolver`
    solve on the levels engine (:meth:`~garnet.TriSNTransportSolver.region_partial_currents`)
    with the zones carried to the reference mesh (:func:`inherit_zones`). The
    target of the boundary factors in :func:`garnet.sph.sph_bcf_correct`."""
    _, bnd = sn_solver.region_partial_currents(sn_result, np.asarray(fine_zones.region_map))
    G = next(iter(bnd.values())).shape[0] if bnd else 0
    return np.array([bnd[b][:, 0] if b in bnd else np.zeros(G) for b in boundary])


# --- tabulated SPH-DF model in drum angle ------------------------------------

#: Arrays of one zone-constant table entry (one row per zone).
ZONE_KEYS = ("D", "sa", "nsf", "ss", "st", "chi", "kf")


def zone_material_arrays(materials) -> dict:
    """Stack zone :class:`~garnet.materials.Material` data into arrays (one row
    per zone): the storage format of the SPH-DF tables."""
    G = materials[0].n_groups
    kf = np.array([m.kappa_fission if m.kappa_fission is not None else np.zeros(G)
                   for m in materials])
    return dict(D=np.array([m.diffusion for m in materials]),
                sa=np.array([m.sigma_a for m in materials]),
                nsf=np.array([m.nu_sigma_f for m in materials]),
                ss=np.array([m.sigma_s for m in materials]),
                st=np.array([m.sigma_t for m in materials]),
                chi=np.array([m.chi for m in materials]), kf=kf,
                has_kf=np.array([m.kappa_fission is not None for m in materials]))


def zone_materials(arrays) -> list:
    """Zone materials from :func:`zone_material_arrays` arrays."""
    from .materials import Material
    return [Material(name=f"zone-{i}", diffusion=arrays["D"][i], sigma_a=arrays["sa"][i],
                     nu_sigma_f=arrays["nsf"][i], sigma_s=arrays["ss"][i],
                     chi=arrays["chi"][i], total=arrays["st"][i],
                     kappa_fission=arrays["kf"][i] if arrays["has_kf"][i] else None)
            for i in range(len(arrays["D"]))]


@dataclass
class SphDfState:
    """The SPH-DF node model at one drum angle, ready for a solver.

    ``materials`` are the SPH-corrected zone materials (one per zone, a stable
    order: per-material kinetics index them), ``region_map`` /
    ``mix_region_map`` / ``mix_weight`` the node cells' zones and absorber
    blend at that angle, ``bcf`` (G, *shape) the boundary coefficients (the
    boundary factors gamma on the cells of the boundary zones, 1 elsewhere).
    ``mu`` (R, G), ``gamma`` (B, G) and ``form`` are the interpolated factors.
    """
    angle: float
    materials: list
    region_map: np.ndarray
    mix_region_map: np.ndarray | None
    mix_weight: np.ndarray | None
    bcf: np.ndarray
    mu: np.ndarray
    gamma: np.ndarray
    form: np.ndarray | None
    k_table: float | None = None       # the node k stored at a table angle

    def problem(self):
        """(materials, material_map, mix_material, mix_weight, bcf), the
        ``problem_at`` tuple of :class:`garnet.transient.TransientSolver`."""
        return (self.materials, self.region_map, self.mix_region_map, self.mix_weight,
                self.bcf)


class SphDfTable:
    """SPH-DF model tabulated in drum angle, linearly interpolated, and the
    ``problem_at`` of a drum transient.

    Each table entry holds, at one angle, the zone constants (homogenized from
    the reference: ``zone_material_arrays`` keys), the SPH factors ``mu``
    (R, G), the boundary factors ``gamma`` (B, G) of the boundary zones
    ``bregs`` and the per-group pin form functions ``form``. Between table
    angles every array is interpolated linearly and the factors applied to the
    interpolated constants (``apply_sph_factors``), as in the steady
    evaluation (docs/qa/sph_audit_2026-11-13.md Sec. 10.6).

    ``geometry_at(angle)`` returns ``(zones, mix_weight)`` of the node at that
    angle: an :class:`EquivalenceZones` whose zone names and order match the
    table, and the node cells' absorber fraction. The node mesh and the zone
    map are fixed in space; only the absorber blend moves with the drums.
    Geometries are cached per angle (``cache_size`` most recent).
    """

    def __init__(self, entries: dict, geometry_at, cache_size: int = 8):
        if len(entries) < 2:
            raise ValueError("an SPH-DF table needs at least two angles")
        self.angles = np.array(sorted(float(a) for a in entries))
        self.entries = {float(a): e for a, e in entries.items()}
        first = self.entries[self.angles[0]]
        self.names = tuple(str(n) for n in first["names"]) if "names" in first else None
        self.bregs = [int(b) for b in first["bregs"]]
        for a, e in self.entries.items():
            if [int(b) for b in e["bregs"]] != self.bregs:
                raise ValueError(f"boundary zones differ at {a:g} deg")
            if self.names is not None and tuple(str(n) for n in e["names"]) != self.names:
                raise ValueError(f"zone names differ at {a:g} deg")
            if "converged" in e and not bool(e["converged"]):
                raise ValueError(f"the SPH-DF generation at {a:g} deg did not converge")
        self.geometry_at = geometry_at
        self.cache_size = int(cache_size)
        self._geo = {}

    @classmethod
    def load(cls, directory, geometry_at, angles=None, **kwargs):
        """Read the ``sphdf_<angle>.npz`` entries of a table directory (as
        written by ``tools/assess_sph_df_tables.py generate``), all of them
        or those at ``angles``."""
        import glob
        import os
        import re
        entries = {}
        for path in glob.glob(os.path.join(directory, "sphdf_*.npz")):
            m = re.fullmatch(r"sphdf_([0-9.]+)\.npz", os.path.basename(path))
            if m is None:
                continue
            a = float(m.group(1))
            if angles is not None and not np.any(np.isclose(a, angles)):
                continue
            with np.load(path) as d:
                entries[a] = {k: d[k] for k in d.files}
        return cls(entries, geometry_at, **kwargs)

    def subset(self, angles):
        """The table restricted to ``angles`` (e.g. a coarser spacing)."""
        keep = {a: e for a, e in self.entries.items() if np.any(np.isclose(a, angles))}
        return SphDfTable(keep, self.geometry_at, self.cache_size)

    def interpolate(self, angle: float) -> dict:
        """Table arrays at ``angle``: linear between the two neighbouring
        table angles, exact at a table angle."""
        a = float(angle)
        grid = self.angles
        if not grid[0] - 1e-9 <= a <= grid[-1] + 1e-9:
            raise ValueError(f"angle {a:g} outside the table [{grid[0]:g}, {grid[-1]:g}]")
        i = int(np.searchsorted(grid, a))
        if i < len(grid) and abs(grid[i] - a) < 1e-9:
            out = {k: np.asarray(v) for k, v in self.entries[grid[i]].items()}
            out["exact"] = True
            return out
        lo, hi = self.entries[grid[i - 1]], self.entries[grid[i]]
        w = (a - grid[i - 1]) / (grid[i] - grid[i - 1])
        out = {k: (1 - w) * np.asarray(lo[k]) + w * np.asarray(hi[k])
               for k in ZONE_KEYS + ("mu", "gamma") + (("form",) if "form" in lo else ())}
        out["has_kf"] = lo["has_kf"]
        out["exact"] = False
        return out

    def _geometry(self, angle):
        key = round(float(angle), 9)
        if key not in self._geo:
            if len(self._geo) >= self.cache_size:
                self._geo.pop(next(iter(self._geo)))
            zones, mix_weight = self.geometry_at(float(angle))
            n_zones = np.asarray(self.entries[self.angles[0]]["mu"]).shape[0]
            if len(zones.names) != n_zones or (self.names is not None
                                               and tuple(zones.names) != self.names):
                raise ValueError(
                    f"geometry_at({angle:g}) zones do not match the table ({len(zones.names)} "
                    f"zones, the table has {n_zones}): build the geometry with the table's own "
                    f"n_sectors (tables made before 2026-12-29 with the defaults have 8)")
            self._geo[key] = (zones, mix_weight)
        return self._geo[key]

    def state(self, angle: float) -> SphDfState:
        """The node model at ``angle``: SPH-corrected zone materials, the
        node's zone maps and absorber blend, and the boundary coefficients."""
        from .sph import apply_sph_factors
        t = self.interpolate(angle)
        mats = apply_sph_factors(zone_materials(t), t["mu"])
        zones, mix_weight = self._geometry(angle)
        region = np.asarray(zones.region_map)
        G = t["mu"].shape[1]
        bcf = np.ones((G,) + region.shape)
        for b, reg in enumerate(self.bregs):
            bcf[:, region == reg] = np.asarray(t["gamma"][b], dtype=float)[:, None]
        mix_map = zones.mix_region_map
        return SphDfState(angle=float(angle), materials=mats, region_map=region,
                          mix_region_map=None if mix_map is None else np.asarray(mix_map),
                          mix_weight=None if mix_map is None else np.asarray(mix_weight),
                          bcf=bcf, mu=np.asarray(t["mu"]), gamma=np.asarray(t["gamma"]),
                          form=t.get("form"),
                          k_table=float(t["k"]) if t["exact"] and "k" in t else None)

    def problem_at(self, angle_of_t):
        """``problem_at(t)`` for :class:`garnet.transient.TransientSolver`:
        the node state at the drum angle ``angle_of_t(t)``. The same tuple is
        returned while the angle does not change, so the solver does not
        rebuild its operators on a hold."""
        last = {}

        def problem_at(t):
            a = float(angle_of_t(t))
            if last.get("angle") != a:
                last["angle"], last["problem"] = a, self.state(a).problem()
            return last["problem"]

        return problem_at

    def kinetics(self, base, angle: float):
        """Per-zone kinetics with the SPH speeds v/mu at ``angle``
        (:func:`garnet.sph.sph_kinetics`). The transient's kinetics are fixed
        in time, so this freezes mu for the speeds at one angle."""
        from .sph import sph_kinetics
        return sph_kinetics(base, self.interpolate(angle)["mu"])
