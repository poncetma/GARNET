"""Control-drum band refinement: a hex-lattice raster made unstructured.

A control drum carries a thin absorber arc (HP-MR: 1 cm of B4C on a 13.25 cm
drum) that a raster coarse enough for the rest of the core cannot resolve.
:func:`refine_drum_band` keeps the coarse triangular raster everywhere and
splits every cell in the annular band the arc sweeps into ``4**levels``
sub-triangles, for all rotations at once, so the drums are resolved at
``refine * 2**levels``. Coarse-to-fine interfaces are hanging nodes, handled
conservatively by :func:`garnet.mesh.assemble_mesh`, and the result is solved
by :class:`garnet.mesh.UnstructuredDiffusionSolver`.

The arc is volume-mixed at its exact area fraction in every cell it crosses
(``absorber="polar"``, smooth in drum angle), or painted by cell centroid
(``"centroid"``, a staircase kept for comparison). The sub-triangles nest in
the coarse raster and in every raster refined by an integer factor that is a
multiple of ``2**levels``, so equivalence zones defined on this mesh carry
over exactly to such a reference (:func:`garnet.equivalence.inherit_zones`).

:meth:`garnet.HexLattice.build_mesh` builds one from a lattice;
:func:`garnet.benchmarks.hpmr_core.hpmr_problem` is the HP-MR case.
"""

from __future__ import annotations

import copy

import math
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np

_VACUUM_ALPHA = 0.5


@dataclass
class TriMeshProblem:
    """A 2-D core on an unstructured triangular mesh with volume-mixed drums.

    mesh          : :class:`garnet.mesh.Mesh` (triangles).
    cell_material : (n_cells,) base material index of every cell.
    materials     : material list (index 0 the void, as on the rasters).
    alpha_boundary: Robin coefficient of the outer boundary (0.5 = vacuum).
    mix_material  : (n_cells,) volume-mixed absorber material, -1 where none;
                    None without mixing.
    mix_weight    : (n_cells,) absorber area fraction, 0 where none.
    refine, levels: coarse raster refinement and drum-band split levels.
    parent        : (n_cells,) flat index of the coarse raster cell each mesh
                    cell came from.
    drums         : the drum specs the mesh was built for (centre, radii,
                    arc direction and half-angle, absorber material).
    material_slot : for every material the one it stands for: itself, or the
                    drum body or absorber of a rim blend (:class:`DrumRims`);
                    None where there are no such blends.
    """

    mesh: object
    cell_material: np.ndarray
    materials: list
    alpha_boundary: float
    mix_material: np.ndarray | None
    mix_weight: np.ndarray | None
    refine: int
    levels: int
    parent: np.ndarray = None
    drums: list = field(default_factory=list)
    material_slot: np.ndarray = None
    drum_rims: object = None             # the DrumRims, if any
    absorber_share: dict = None          # {material: share of absorber} of cut cells (correct_absorber)

    def to_model(self):
        """This mesh as a :class:`~garnet.MeshModel`: the base materials, the
        drum volume mix and the outer Robin law ``alpha_boundary`` (0.5, the
        Marshak vacuum, becomes ``"vacuum"``, which every method takes)."""
        from ._model_support import checked_materials
        from .model import MeshModel, _checked_mix
        out = MeshModel(self.mesh)
        out._materials = checked_materials(list(self.materials))
        out._cellmat = np.array(self.cell_material, dtype=np.int64, copy=True).reshape(-1)
        out._mix_material, out._mix_weight = _checked_mix(
            None if self.mix_material is None else np.reshape(self.mix_material, -1),
            None if self.mix_weight is None else np.reshape(self.mix_weight, -1),
            (self.mesh.n_cells,), len(out._materials))
        # for garnet.postprocess: the absorber's area on the rims, the hexagons
        out._drum_rims = self.drum_rims
        out.lattice_pitch = next((d["pitch"] for d in self.drums if "pitch" in d), None)
        alpha = float(self.alpha_boundary)
        return out.set_boundary("vacuum" if alpha == 0.5 else alpha)

    def solver_materials(self, materials=None, cell_material=None, mix_material=None):
        """(materials, cell_material) for UnstructuredDiffusionSolver; pass zone
        materials and zone maps to solve a homogenized model on this mesh.
        Every mixed cell gets its own blended material by the raster solvers'
        rules (linear cross sections, harmonic D)."""
        from .blend import per_cell_blended_materials
        mats = self.materials if materials is None else list(materials)
        cm = self.cell_material if cell_material is None else cell_material
        mm = self.mix_material if mix_material is None else mix_material
        if mm is None:
            return mats, np.asarray(cm)
        return per_cell_blended_materials(mats, cm, mm, self.mix_weight)


def in_hexagon(points, centre, pitch):
    """Mask of the points inside the pointy-top hexagon of flat-to-flat ``pitch``."""
    d = np.asarray(points, dtype=float) - np.asarray(centre, dtype=float)
    a = np.array([0.0, math.pi / 3, 2 * math.pi / 3])
    return np.all(np.abs(d @ np.array([np.cos(a), np.sin(a)])) <= 0.5 * pitch, axis=-1)


@lru_cache(maxsize=100_000)              # the drums and the angles repeat the same cells
def _outside_share(corners, radius):
    """Share of a triangle (corners about the centre, flat) outside the circle."""
    from .model import annular_sector_fraction
    return 1.0 - annular_sector_fraction(np.reshape(corners, (3, 2)), (0.0, 0.0), 0.0, radius,
                                         0.0, math.pi)


class DrumRims:
    """What lies between a drum's rim and its hexagon, at its exact area.

    materials : the core's list; ``outside_id`` fills the space around the
    drums. A cell wholly outside a drum's outer circle becomes ``outside_id``.
    A cell the circle cuts is a share y of the outside material and 1 - y of
    drum: it gets two materials of its own, body and absorber each with the
    share y of the outside material, and its absorber fraction w becomes
    w / (1 - y). Every area is then exact, and only the weight depends on the
    drum angle, so a transient can keep its materials and material map.

    ``materials`` is the extended list, ``slot`` names for every entry the
    material it stands for. Homogenize on :func:`pure_absorber` of the problem:
    w / (1 - y) is not additive, so a coarse and a fine mesh would put different
    volumes in the zones.
    """

    def __init__(self, materials, outside_id, slot=None):
        self.materials, self.outside_id = list(materials), int(outside_id)
        self._slot = list(range(len(self.materials))) if slot is None else list(slot)
        self._pairs = {}
        #: {rim body material: its share of the outside material}
        self.outside_share = {}

    @property
    def slot(self):
        return np.array(self._slot, dtype=np.int64)

    def cell(self, V, centre, radius, body, absorber, weight):
        """(base material, mixed material, weight) of a triangle of the drum's
        hexagon that holds ``weight`` of absorber."""
        from .blend import blend_materials
        V = np.asarray(V, dtype=float) - np.asarray(centre)
        mix = absorber if weight > 0.0 else -1
        if np.hypot(V[:, 0], V[:, 1]).max() <= radius:
            return body, mix, weight
        y = _outside_share(tuple(np.round(V, 12).ravel()), radius)
        if y < 1e-9:
            return body, mix, weight
        if y > 1.0 - 1e-9:
            return self.outside_id, -1, 0.0
        key = (round(y, 11), body, absorber)
        pair = self._pairs.get(key)
        if pair is None:
            pair = self._pairs[key] = len(self.materials)
            m = self.materials
            for i in (body, absorber):
                m.append(blend_materials([m[i], m[self.outside_id]], [1.0 - key[0], key[0]],
                                         name=f"{m[i].name}-rim-{len(self._pairs)}"))
                self._slot.append(self._slot[i])
            self.outside_share[pair] = key[0]
        return pair, (pair + 1 if weight > 0.0 else -1), min(weight / (1.0 - key[0]), 1.0)

    def with_materials(self, former, materials, given=()):
        """(materials, rims) after a replacement of materials: the rim blends of a replaced
        body, absorber or outside material are blended again, unless ``given`` (indices) names
        them. ``former``: the list before."""
        from .blend import blend_materials
        materials, given = list(materials), set(given)
        for pair, y in self.outside_share.items():
            for blend in (pair, pair + 1):
                parts = (self._slot[blend], self.outside_id)
                if blend not in given and any(materials[i] is not former[i] for i in parts):
                    materials[blend] = blend_materials([materials[i] for i in parts], [1.0 - y, y],
                                                       name=former[blend].name)
        out = copy.copy(self)
        out.materials = list(materials)
        return materials, out


def pure_absorber(problem):
    """``problem`` with the drums' absorber itself as the mixed component of the
    cells on a drum's rim, at its own area fraction.

    The same core cell by cell, for homogenization and zone averages: these
    fractions add up between nested meshes, the weights of the rim blends
    (:class:`DrumRims`) do not. The materials of the rim cells then depend on the
    drum angle, which is why the builders do not do this. A problem without rim
    blends is returned as it is.

    problem : a problem or model with ``drum_rims`` (HP-MR problems,
    :class:`TriMeshProblem`, ``HexLattice.build()``).
    """
    import copy

    from .blend import blend_materials
    rims = getattr(problem, "drum_rims", None)
    if rims is None or not rims.outside_share:
        return problem
    name = "cell_material" if hasattr(problem, "cell_material") else "material_map"
    mmap = np.array(getattr(problem, name))
    mix, weight = np.array(problem.mix_material), np.array(problem.mix_weight, dtype=float)
    materials, slot = list(problem.materials), list(rims.slot)
    slot += [None] * (len(materials) - len(slot))
    slots = None if problem.material_slot is None else list(problem.material_slot)
    done = {}
    cells = np.isin(mmap, list(rims.outside_share)) & (mix >= 0)
    for cell in zip(*np.nonzero(cells)):
        body, y, w = int(mmap[cell]), rims.outside_share[int(mmap[cell])], weight[cell]
        w_abs = w * (1.0 - y)
        key = (body, round(w, 12))
        if key not in done and w_abs < 1.0:
            done[key] = len(materials)
            f = np.array([1.0 - w, w * y])
            materials.append(blend_materials([materials[body], materials[rims.outside_id]],
                                             f / f.sum(), name=f"{materials[body].name}-rest"))
            if slots is not None:
                slots.append(slots[body])
        mmap[cell], mix[cell], weight[cell] = done[key], slot[mix[cell]], w_abs
    out = copy.copy(problem)
    for key, value in ((name, mmap), ("mix_material", mix), ("mix_weight", weight),
                       ("materials", materials), ("drum_rims", None),
                       ("material_slot", None if slots is None else np.array(slots))):
        setattr(out, key, value)
    return out


def split_triangle(V, levels):
    """Midpoint subdivision, ``levels`` times: 4**levels sub-triangles."""
    tris = [tuple(np.asarray(v, dtype=float) for v in V)]
    for _ in range(levels):
        nxt = []
        for T in tris:
            M = [(T[i] + T[(i + 1) % 3]) / 2 for i in range(3)]
            nxt += [(T[0], M[0], M[2]), (M[0], T[1], M[1]),
                    (M[2], M[1], T[2]), (M[0], M[1], M[2])]
        tris = nxt
    return tris


def refine_drum_band(raster, materials, drums, levels: int = 1, band_margin: float = 1.5,
                     absorber: str = "polar", refine: int | None = None,
                     drum_cell=None) -> TriMeshProblem:
    """Split the drum absorber band of a hex-lattice raster ``levels`` times.

    raster    : :class:`garnet.hexraster.TriRaster` with the drum bodies
                painted (no absorber).
    materials : material list the raster indexes (0 = void).
    drums     : list of dicts with ``centre`` (x, y) cm, ``inner`` and
                ``outer`` absorber radii, ``arc_az`` (direction of the arc
                centre, rad), ``arc_half`` (half-angle, rad) and
                ``absorber_id`` (material index). With ``outside_id`` and
                ``pitch`` the drum's hexagon holds that material outside the
                circle of radius ``outer`` (:class:`DrumRims`).
    levels    : sub-triangles per band cell are ``4**levels``.
    band_margin : the band is [inner - margin, outer + margin] from the
                nearest drum centre, by coarse-cell centroid.
    absorber  : "polar" (exact area fraction volume-mixed into every cell the
                arc crosses) or "centroid" (cell painted absorber when its
                centroid is in the arc).
    drum_cell : optional callable(base material) -> bool restricting the
                absorber to cells of the drum body material (default: any
                cell the arc touches).
    """
    from .mesh import assemble_mesh
    from .model import annular_sector_fraction

    if absorber not in ("polar", "centroid"):
        raise ValueError(f"absorber must be 'polar' or 'centroid', got {absorber!r}")
    if not drums:
        raise ValueError("refine_drum_band needs at least one drum")
    mm = raster.material_map
    xy = np.array([d["centre"] for d in drums], dtype=float)
    reach = max(d["outer"] for d in drums) + band_margin

    def nearest(cc):
        d2 = (xy[:, 0] - cc[0]) ** 2 + (xy[:, 1] - cc[1]) ** 2
        d = int(d2.argmin())
        return d, math.sqrt(d2[d])

    def in_arc(cc, d):
        dm = drums[d]
        rr = math.hypot(cc[0] - xy[d, 0], cc[1] - xy[d, 1])
        if dm["inner"] < rr <= dm["outer"]:
            dphi = (math.atan2(cc[1] - xy[d, 1], cc[0] - xy[d, 0])
                    - dm["arc_az"] + math.pi) % (2 * math.pi) - math.pi
            return abs(dphi) <= dm["arc_half"]
        return False

    node_at, coords = {}, []

    def node(p):
        k = (round(float(p[0]), 6), round(float(p[1]), 6))
        i = node_at.get(k)
        if i is None:
            i = len(coords)
            node_at[k] = i
            coords.append([float(p[0]), float(p[1])])
        return i

    outside = {d["outside_id"] for d in drums if "outside_id" in d}
    if len(outside) > 1:
        raise ValueError("the drums must share one outside material")
    rims = DrumRims(materials, outside.pop()) if outside else None
    cells, cmat, mix_w, mix_m, parent = [], [], [], [], []
    ni, nj, _ = mm.shape
    for a in range(ni):
        for b in range(nj):
            for t in (0, 1):
                base = int(mm[a, b, t])
                if base == 0:
                    continue
                V = raster.cell_vertices(a, b, t)
                d0, r0 = nearest(V.mean(0))
                dm0 = drums[d0]
                split = levels if dm0["inner"] - band_margin <= r0 <= dm0["outer"] + band_margin else 0
                for tri in split_triangle(V, split):
                    cells.append(tuple(node(p) for p in tri))
                    parent.append((a * nj + b) * 2 + t)
                    cc = np.mean(tri, 0)
                    d, rr = nearest(cc)
                    eligible = rr <= reach and (drum_cell is None or drum_cell(base))
                    in_hex = ("outside_id" in drums[d]
                              and bool(in_hexagon(cc, xy[d], drums[d]["pitch"])))
                    if absorber == "centroid":
                        cmat.append(rims.outside_id if in_hex and rr > drums[d]["outer"] else
                                    drums[d]["absorber_id"] if eligible and in_arc(cc, d) else base)
                        mix_w.append(0.0)
                        mix_m.append(-1)
                        continue
                    f = (annular_sector_fraction(np.asarray(tri), xy[d], drums[d]["inner"],
                                                 drums[d]["outer"], drums[d]["arc_az"],
                                                 drums[d]["arc_half"]) if eligible else 0.0)
                    i, m = base, (drums[d]["absorber_id"] if f > 0.0 else -1)
                    if in_hex:
                        i, m, f = rims.cell(tri, xy[d], drums[d]["outer"], base,
                                            drums[d]["absorber_id"], f)
                    cmat.append(i)
                    mix_w.append(f)
                    mix_m.append(m)

    mesh = assemble_mesh(np.array(coords), cells, cmat)
    mix_material = mix_weight = None
    if absorber == "polar":
        mix_weight = np.array(mix_w)
        mix_material = np.array(mix_m, dtype=np.int64)
    return TriMeshProblem(mesh=mesh, cell_material=np.array(cmat, dtype=np.int64),
                          materials=list(materials) if rims is None else rims.materials,
                          alpha_boundary=_VACUUM_ALPHA,
                          material_slot=None if rims is None else rims.slot, drum_rims=rims,
                          mix_material=mix_material, mix_weight=mix_weight,
                          refine=int(refine) if refine is not None else -1,
                          levels=int(levels), parent=np.array(parent, dtype=np.int64),
                          drums=[dict(d) for d in drums])


def _drum_rings(inner, outer, size, absorber_rings):
    """Radii from the drum's innermost ring to its rim, the absorber's cells
    first: finest at its two faces, where the flux drops, then growing by half
    towards the centre up to ``size``. Also the number of absorber rings."""
    n = int(absorber_rings)
    band = inner + (outer - inner) * 0.5 * (1.0 - np.cos(np.pi * np.arange(n + 1) / n))
    radii, step = list(band), band[1] - band[0]
    while radii[0] > 2.5 * size:
        step = min(1.5 * step, size)
        radii.insert(0, radii[0] - step)
    return np.array(radii), n


def conform_drums(raster, materials, drums, pitch: float, sectors: int = 96,
                  absorber_rings: int = 6, gap_rings: int = 2,
                  size: float | None = None, refine: int | None = None,
                  blend: bool = False, insert=None) -> TriMeshProblem:
    """The raster with every drum hexagon replaced by a polar mesh whose rings follow
    the faces of the absorber. Every cell is pure absorber or pure drum body, except
    those that an end of the arc crosses: they are volume-mixed, at their exact share.

    raster    : :class:`garnet.hexraster.TriRaster`, drum bodies painted, no
                absorber. Its other cells are kept, materials included.
    drums     : as for :func:`refine_drum_band`, each with its ``site``. With
                ``outside_id`` the cells beyond the rim are that material.
    pitch     : flat-to-flat width of the hexagons, cm.
    sectors   : azimuthal cells of a drum, a multiple of 12. At angles that put the
                ends of the arc on sector lines nothing is mixed; at any other angle
                one sector at each end is, on the same mesh.
    blend     : True puts all of the absorber in ``mix_material`` and ``mix_weight``, so
                that mesh and material map are the same at every angle (transients).
    absorber_rings, gap_rings : rings across the absorber, and between the drum's
                rim and the hexagon.
    size      : largest ring thickness in the drum body (default: the raster's
                triangle side).

    insert    : {site: [(vertices, material), ...]}, hexagons with cells of their own in place of the
                raster's (:func:`garnet.pin_mesh.pin_cells`).

    The circles are polygons scaled to the area of the circle, so the absorber's
    area is exact. The drum meets the raster along the hexagon's straight sides
    in hanging nodes. For :class:`garnet.mesh_sn.MeshSNTransportSolver` (polygons
    with up to 5 sides). ``parent`` holds the raster cell nearest to each drum cell.
    """
    from scipy.spatial import cKDTree

    from .hexraster import cell_sites
    from .mesh import assemble_mesh
    if sectors < 12 or sectors % 12:
        raise ValueError("sectors must be a multiple of 12")
    if absorber_rings < 1 or gap_rings < 1:
        raise ValueError("absorber_rings and gap_rings must be at least 1")
    size = raster.side if size is None else float(size)
    step = 2.0 * math.pi / sectors
    # polygon radius over circle radius, for equal area
    scale = math.sqrt(step / math.sin(step))
    phi = step * np.arange(sectors)
    # distance to the hexagon's side; its corners are at 30, 90, ... degrees
    side = 0.5 * pitch / np.cos((phi + math.pi / 6) % (math.pi / 3) - math.pi / 6)

    mm = raster.material_map
    R, C = cell_sites(raster, pitch)
    body = {}
    for d in drums:
        own = (R == d["site"][0]) & (C == d["site"][1]) & (mm > 0)
        found = np.unique(mm[own])
        if found.size != 1:
            raise ValueError(f"drum site {d['site']} must hold one material, not {found.size}")
        body[tuple(d["site"])] = int(found[0])
        if scale * d["outer"] >= 0.5 * pitch:
            raise ValueError("the drum's rim leaves the hexagon; use more sectors")

    node_at, coords = {}, []

    def node(p):
        k = (round(float(p[0]), 6), round(float(p[1]), 6))
        i = node_at.get(k)
        if i is None:
            i = node_at[k] = len(coords)
            coords.append([float(p[0]), float(p[1])])
        return i

    cells, cmat, parent = [], [], []
    share = {}                              # cell: (absorber material, area share)
    for a, b, t in np.argwhere(mm > 0):
        if (int(R[a, b, t]), int(C[a, b, t])) in body or (int(R[a, b, t]), int(C[a, b, t])) in (insert or {}):
            continue
        cells.append(tuple(node(p) for p in raster.cell_vertices(a, b, t)))
        cmat.append(int(mm[a, b, t]))
        parent.append(int((a * mm.shape[1] + b) * 2 + t))
    kept = len(cells)
    for polygons in (insert or {}).values():
        for corners, material in polygons:
            cells.append(tuple(node(p) for p in corners))
            cmat.append(int(material))

    for d in drums:
        x0, y0 = d["centre"]
        base = body[tuple(d["site"])]
        ends = [((d["arc_az"] + s * d["arc_half"]) / step) for s in (-1, 1)]
        ends = [round(e) if abs(e - round(e)) < 1e-6 else e for e in ends]
        # share of every sector that the arc covers; it may pass the x axis
        first = math.floor(ends[0])
        j = np.arange(first, math.ceil(ends[1]))
        covered = np.zeros(sectors)
        np.add.at(covered, j % sectors, np.minimum(j + 1, ends[1]) - np.maximum(j, ends[0]))
        radii, n_abs = _drum_rings(d["inner"], d["outer"], size, absorber_rings)

        def ring(rho, every=1):
            rho = np.broadcast_to(rho, (sectors,))
            return [node((x0 + rho[j] * math.cos(phi[j]), y0 + rho[j] * math.sin(phi[j])))
                    for j in range(0, sectors, every)]

        def layer(inner, outer, absorber, base=base):
            """Cells between two rings; the inner one may have half the nodes."""
            n, m = len(outer), len(inner)
            for j in range(m):
                if n == m:
                    out = [outer[j], outer[(j + 1) % n]]
                else:
                    out = [outer[2 * j], outer[2 * j + 1], outer[(2 * j + 2) % n]]
                cells.append(tuple([inner[j]] + out + [inner[(j + 1) % m]]))
                w = covered[j] if absorber else 0.0
                if w == 1.0 and not blend:
                    cmat.append(d["absorber_id"])
                    continue
                if w > 0.0:
                    share[len(cmat)] = (d["absorber_id"], w)
                cmat.append(base)

        rim = scale * radii[-1]
        rings = [ring(rim + (side - rim) * i / gap_rings) for i in range(gap_rings + 1)]
        for i in range(gap_rings):
            layer(rings[i], rings[i + 1], False, d.get("outside_id", base))
        outer, every = rings[0], 1
        for i in range(len(radii) - 2, -1, -1):
            in_band = i >= len(radii) - 1 - n_abs
            # towards the centre, half the sectors once they are half as wide as the ring
            width_in = radii[i] * step * every
            if (not in_band and width_in < 0.5 * (radii[i + 1] - radii[i])
                    and (sectors // every) % 24 == 0):
                every *= 2
            inner = ring(scale * radii[i], every)
            layer(inner, outer, in_band)
            outer = inner
        centre = node((x0, y0))
        for j in range(len(outer)):
            cells.append((centre, outer[j], outer[(j + 1) % len(outer)]))
            cmat.append(base)

    mesh = assemble_mesh(np.array(coords), cells, cmat)
    active = np.argwhere(mm > 0)
    near = cKDTree([raster.cell_centroid(*c) for c in active]).query(mesh.centroid[kept:])[1]
    a, b, t = active[near].T
    parent = np.concatenate([np.array(parent, dtype=np.int64), (a * mm.shape[1] + b) * 2 + t])
    mix = weight = None
    if share or blend:
        mix, weight = np.full(len(cmat), -1, dtype=np.int64), np.zeros(len(cmat))
        for c, (m, w) in share.items():
            mix[c], weight[c] = m, w
    return TriMeshProblem(mesh=mesh, cell_material=np.array(cmat, dtype=np.int64),
                          materials=list(materials), alpha_boundary=_VACUUM_ALPHA,
                          mix_material=mix, mix_weight=weight,
                          refine=int(refine) if refine is not None else -1, levels=0,
                          parent=parent, drums=[dict(d) for d in drums])


def correct_absorber(problem, gap_limit=None):
    """``problem`` of :func:`conform_drums` with materials that make its absorber and
    the space around its drums right for the mesh. Without them small rotations carry
    errors of up to several hundred pcm (HP-MR, 11 groups).

    - **Ends of the arc.** A cell that an end crosses holds the share w of absorber. Spread
      evenly it absorbs too much; it counts as f = w / (1 + Sa l (1 - w)), with l twice the
      absorber's thickness, the mean chord of a layer. Every method.
    - **Absorber cells in diffusion, SP_N and SDP_N.** With D = 0.001 cm the half cell d / D
      between a cell's centre and its face hides the absorber, the more the thicker the
      ring. D becomes D x / tanh(x), x = d sqrt(Sr / D), which is exact for the
      exponential flux of a uniform layer and D itself on a fine mesh. S_N does not use D.
    - **Space around the drums** (``outside_id``), for diffusion, SP_N and SDP_N: D at most
      ``gap_limit`` (cm), never below the drum body's. In air D is 30 to 160 cm and the gap a
      short circuit around the drum. None: as it is.

    Returns a new problem without ``mix_material``: the mixed cells have materials of their
    own, which depend on the drum angle. ``material_slot`` names the material each one stands
    for, the drum body for the mixed cells, and ``absorber_share`` {material: share of absorber} of those.
    """
    import copy

    if not problem.drums or any(problem.drums[0][k] != d[k] for d in problem.drums
                                for k in ("inner", "outer", "absorber_id")):
        raise ValueError("correct_absorber needs drums with the same absorber")
    drum, mesh = problem.drums[0], problem.mesh
    absorber, chord = drum["absorber_id"], 2.0 * (drum["outer"] - drum["inner"])
    materials, cells, share = list(problem.materials), np.array(problem.cell_material), {}
    slot = list(range(len(materials))) if problem.material_slot is None else list(problem.material_slot)
    centres = np.array([d["centre"] for d in problem.drums], dtype=float)
    nearest = np.min(np.hypot(*(mesh.centroid[:, None] - centres[None]).transpose(2, 0, 1)), axis=1)

    dark = {absorber}
    if problem.mix_weight is not None:
        weight, mix, known = np.asarray(problem.mix_weight), np.asarray(problem.mix_material), {}
        for c in np.flatnonzero((mix >= 0) & (weight > 0.0)):
            key = (int(cells[c]), round(float(weight[c]), 12))
            if key not in known:
                known[key] = absorber if key[1] == 1.0 else len(materials)
                if key[1] < 1.0:
                    materials.append(_shielded(materials[key[0]], materials[absorber], key[1], chord))
                    slot.append(slot[key[0]])
                    dark.add(known[key])
                    share[known[key]] = key[1]
            cells[c] = known[key]

    # distance from every absorber cell's centre to its nearest face
    half = np.full(mesh.n_cells, np.inf)
    inside = np.isin(cells, list(dark))
    for (i, j, *_), n, x in zip(mesh.faces, mesh.face_normal, mesh.face_center):
        for c in (i, j):
            if inside[c]:
                half[c] = min(half[c], abs(n @ (x - mesh.centroid[c])))
    known = {}
    for c in np.flatnonzero(inside):
        key = (int(cells[c]), round(float(half[c]), 9))
        if key not in known:
            m = materials[key[0]]
            removal = np.maximum(m.sigma_a, 0.0) + m.sigma_s.sum(axis=1) - np.diag(m.sigma_s)
            x = np.maximum(key[1] * np.sqrt(removal / m.diffusion), 1e-6)
            known[key] = len(materials)
            materials.append(m.replace(diffusion=m.diffusion * x / np.tanh(x), total=m.sigma_t))
            slot.append(slot[key[0]])
            if key[0] in share:
                share[known[key]] = share[key[0]]
        cells[c] = known[key]

    outside = {d.get("outside_id") for d in problem.drums} - {None}
    if gap_limit is not None and outside:
        body = np.max([materials[i].diffusion for i in
                       {int(problem.cell_material[np.argmin(np.hypot(*(mesh.centroid - c).T))]) for c in centres}], axis=0)
        for i in outside:
            m = materials[i]
            around = (cells == i) & (nearest < drum["pitch"] / math.sqrt(3.0))
            cells[around] = len(materials)
            materials.append(m.replace(diffusion=np.minimum(m.diffusion, np.maximum(gap_limit, body)),
                                       total=m.sigma_t))
            slot.append(slot[i])
    out = copy.copy(problem)
    out.materials, out.cell_material, out.mix_material, out.mix_weight = materials, cells, None, None
    out.material_slot = np.array(slot, dtype=np.int64)
    out.absorber_share = share
    return out


def _shielded(body, absorber, w, chord):
    """A cell with the share w of absorber behind its own surface: see
    :func:`correct_absorber`."""
    from .blend import blend_material
    plain = blend_material(body, absorber, w)
    sigma = np.maximum(absorber.sigma_a, 0.0)
    counted = 1.0 / (1.0 + sigma * chord * (1.0 - w))

    def cell(of_body, of_absorber):
        """The blend of a total or transport cross section with that part of the absorption;
        some data give an absorber less of it than its absorption."""
        rest = np.maximum(of_absorber - sigma, 0.0)
        return (1.0 - w) * of_body + w * (rest + counted * np.minimum(sigma, of_absorber))
    transport = cell(1.0 / (3.0 * body.diffusion), 1.0 / (3.0 * absorber.diffusion))
    return plain.replace(diffusion=1.0 / (3.0 * transport), total=cell(body.sigma_t, absorber.sigma_t),
                         sigma_a=(1.0 - w) * body.sigma_a + w * (absorber.sigma_a - sigma + counted * sigma),
                         name=f"{w:.4f}*{absorber.name}, shielded")
