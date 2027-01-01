"""An empty channel in a diffusion core, not meshed: its walls exchange neutrons by free flight.

Diffusion has no meaning in a void. The usual way out meshes the channel as air with a limited diffusion coefficient
(``axial_diffusion_limit``), whose large values cost many inner iterations. Here the channel's cells are left out and every
patch i of its wall (one triangle edge, one layer) receives what the other patches send:

    J-_i = sum_j K_ij J+_j,

K the view factors between the patches (cosine emission; the channel's two ends are open to vacuum), each times the
absorption on the way. With the P1 relations at the wall, surface flux 2 (J+ + J-) and net current J = J+ - J- =
D (phi - phi_surface) / delta, delta the distance from the centroid of the wall's cell to its edge, J+ drops out:

    J = B phi,   B = (1 - K) [2 (1 + K) + (delta / D) (1 - K)]^-1.

B^-1 = 2 (1 + K) (1 - K)^-1 + delta / D is symmetric because K is, for any D: the within-group operator stays symmetric.
B couples all patches of one group with each other and no groups; scattering in the channel is not modelled.
The method goes back to Hassitt, AERE-T/R-1692 (1955), who iterated on the streaming between all points of a hole's surface.

In the plane the view factors are exact (crossed strings), along the height the flight kernel is integrated in closed form.
"""
from __future__ import annotations

import copy

import numpy as np

from .backend import asnumpy

_SQRT3 = np.sqrt(3.0)


def _flight(x, rho):
    """Share of the neutrons of a wall point that arrive below the height x of a wall line at the distance rho in the plane."""
    return 0.5 + (rho * x / (rho * rho + x * x) + np.arctan(x / rho)) / np.pi


def view_factors(ends, layers, dz, points=6):
    """F[i, j, k]: from a patch of edge i to the patch of edge j that lies k layers above (or below) it.

    ``ends`` (E, 2, 2): the end points of the channel's edges in the plane, a closed convex polygon."""
    ends = np.asarray(ends, dtype=float)
    p, q = ends[:, 0], ends[:, 1]
    along = q - p
    length = np.linalg.norm(along, axis=1)
    normal = np.stack([-along[:, 1], along[:, 0]], 1) / length[:, None]

    def distance(a, b):
        return np.linalg.norm(a[:, None] - b[None], axis=2)
    strings = np.sort(np.stack([distance(p, p) + distance(q, q), distance(p, q) + distance(q, p)]), axis=0)
    plane = (strings[1] - strings[0]) / (2.0 * length[:, None])
    offset = np.abs(((p[None] - p[:, None]) * normal[:, None]).sum(2))
    parallel = np.abs(np.abs(normal @ normal.T) - 1.0) < 1e-9
    plane[parallel & (offset < 1e-9 * length.max())] = 0.0                  # one side of the polygon
    if not np.allclose(plane.sum(1), 1.0, atol=1e-8):
        raise ValueError("the cavity's cross section must be one closed convex polygon")
    x, w = np.polynomial.legendre.leggauss(points)
    x, w = 0.5 * (x + 1.0), 0.5 * w
    spots = p[:, None] + x[None, :, None] * along[:, None]                  # (E, points, 2)
    F = np.zeros((len(ends), len(ends), layers))
    for i in range(len(ends)):
        way = spots[i][None, :, None] - spots[:, None, :]                   # (E, on i, on j, 2)
        rho = np.linalg.norm(way, axis=-1)
        rho = np.where(rho > 0.0, rho, 1.0)
        weight = (np.abs((way * normal[i]).sum(-1) * (way * normal[:, None, None]).sum(-1)) / rho**3
                  * w[None, :, None] * w[None, None])
        weight /= np.maximum(weight.sum((1, 2), keepdims=True), 1e-300)
        for k in range(layers):
            arrive = sum(wu * (_flight((k + 0.5) * dz - u, rho) - _flight((k - 0.5) * dz - u, rho))
                         for u, wu in zip((x - 0.5) * dz, w))
            F[i, :, k] = plane[i] * (weight * arrive).sum((1, 2))
    return F


class StreamingCavity:
    """The channel ``mask`` of an extruded core as walls that exchange neutrons (module docstring).

    grid : :class:`garnet.tri.TriGrid` with layers, or :class:`garnet.mesh.MeshGrid` of an extruded mesh
        (equal layers; hanging nodes and any cells elsewhere).
    mask : bool, grid.shape: the channel's cells, the same in every layer, one convex polygon in the plane.
    absorption : (G,) macroscopic absorption of the channel's gas in 1/cm, or None.

    ``model.set_cavity(...)`` (:class:`garnet.TriReactor`, :class:`garnet.HexLattice`, :class:`garnet.MeshModel`) makes
    one from the model; a diffusion solver takes it as ``cavity=``. The flux of the channel's cells is then 0. Diffusion only.
    """

    #: D and removal that take the channel's cells out of a mesh operator (it has no inactive cells)
    CLOSED, SINK = 1e-30, 1e3

    def __init__(self, grid, mask, absorption=None):
        mask = np.asarray(asnumpy(mask), dtype=bool)
        if mask.shape != tuple(grid.shape):
            raise ValueError(f"the cavity mask must have the grid's shape {tuple(grid.shape)}, got {mask.shape}")
        if not mask.any():
            raise ValueError("the cavity must hold cells")
        self.absorption = None if absorption is None else np.asarray(absorption, dtype=float)
        if self.absorption is not None and not np.all(self.absorption >= 0.0):
            raise ValueError("the cavity's absorption must be non-negative")
        self.mask, self.shape = mask, tuple(grid.shape)
        self.on_mesh = getattr(grid, "geometry", None) == "mesh"
        (self._mesh_walls if self.on_mesh else self._triangle_walls)(grid)
        #: (E, 2, 2) end points and (E,) lengths of the wall's edges in the plane; patch = edge * layers + layer
        self.length = np.linalg.norm(self.ends[:, 1] - self.ends[:, 0], axis=1)
        #: flat index of the core cell at every patch
        self.index = self.index.reshape(-1)
        self.factors = view_factors(self.ends, self.layers, self.dz)
        if np.unique(self.index).size != self.index.size:
            raise ValueError("a core cell has two edges on the cavity's wall: refine the mesh")
        self._last = {}

    def _triangle_walls(self, grid):
        from .tri_sn import _EDGES
        if len(grid.shape) != 4:
            raise ValueError("a streaming cavity needs a triangular-prism grid (layers)")
        mask = self.mask
        if np.any(mask != mask[..., :1]):
            raise ValueError("the cavity must run through all layers with one cross section")
        plane, h, reach = mask[..., 0], float(grid.side), float(grid.side) / _SQRT3
        self.dz, self.layers = float(grid.dz), int(grid.shape[3])
        up = np.array(_EDGES[0][4]) * reach                                 # from a down to its up triangle
        cells, ends = [], []
        for t, di, dj, tn, n in _EDGES:
            for i, j in np.argwhere(~plane[:, :, t]):
                a, b = i + di, j + dj
                if 0 <= a < plane.shape[0] and 0 <= b < plane.shape[1] and plane[a, b, tn]:
                    middle = np.array([(j + 0.5 * i) * h, 0.5 * _SQRT3 * i * h]) + up * t + 0.5 * reach * np.array(n)
                    half = 0.5 * h * np.array([-n[1], n[0]])
                    cells.append((i, j, t)), ends.append((middle - half, middle + half))
        self.ends = np.array(ends)
        i, j, t = (np.repeat(c, self.layers) for c in np.array(cells).T)
        self.index = np.ravel_multi_index((i, j, t, np.tile(np.arange(self.layers), len(cells))), self.shape)
        edges = len(cells)
        #: (E,) distance from the cell's centroid to its edge; what turns a current density into the operator's leakage term
        self.delta, self.scale = np.full(edges, 0.5 * reach), np.full(edges, 4.0 / (_SQRT3 * h))

    def _mesh_walls(self, grid):
        if grid.centroid.shape[1] != 3 or not grid.has_geometry:
            raise ValueError("a streaming cavity needs an extruded 3-D mesh with face normals (layers)")
        own, other = self.mask[grid.face_owner], self.mask[grid.face_neighbor]
        wall = np.flatnonzero(own != other)
        normal, center, core = grid.face_normal[wall], grid.face_center[wall], own[wall]
        if not wall.size or np.any(np.abs(normal[:, 2]) > 1e-9):
            raise ValueError("the cavity must run through all layers with one cross section")
        heights = np.unique(np.round(center[:, 2], 6))
        self.layers = nz = heights.size
        steps = np.diff(heights)
        if nz < 2 or np.ptp(steps) > 1e-5:
            raise ValueError("a streaming cavity needs two or more equal layers")
        self.dz = dz = float((heights[-1] - heights[0]) / (nz - 1))
        places, edge = np.unique(np.round(center[:, :2], 6), axis=0, return_inverse=True)
        edge, layer = edge.reshape(-1), np.searchsorted(heights, np.round(center[:, 2], 6))
        if edge.size != len(places) * nz or np.any(np.bincount(edge * nz + layer) != 1):
            raise ValueError("the cavity must run through all layers with one cross section")
        length = grid.face_measure[wall] / dz
        by_layer = np.empty((len(places), nz))
        by_layer[edge, layer] = length
        if np.ptp(by_layer, axis=1).max() > 1e-6 * length.max():
            raise ValueError("a streaming cavity needs two or more equal layers")
        first = np.empty(len(places), int)
        first[edge[::-1]] = np.arange(edge.size)[::-1]
        half = 0.5 * length[first, None] * np.stack([-normal[first, 1], normal[first, 0]], 1)
        self.ends = np.stack([center[first, :2] - half, center[first, :2] + half], 1)
        index = np.empty((len(places), nz), int)
        index[edge, layer] = np.where(core, grid.face_neighbor[wall], grid.face_owner[wall])
        self.index = index
        self.delta = np.where(core, grid.dist_neighbor[wall], grid.dist_owner[wall])[first]
        self.scale = grid.face_measure[wall][first]                         # a volume-integrated operator

    def outside(self, active):
        """``active`` (None: all cells) without the channel; on a mesh, which has no inactive cells, None."""
        if self.on_mesh:
            if active is not None:
                raise ValueError("a mesh has no inactive cells: active must be None")
            return None
        active = np.ones(self.shape, bool) if active is None else np.asarray(asnumpy(active), dtype=bool)
        if active.shape != self.shape:
            raise ValueError(f"the cavity belongs to a grid of the shape {self.shape}, not {active.shape}")
        if not np.all(active.reshape(-1)[self.index]):
            raise ValueError("every cell at the cavity's wall must be active")
        return active & ~self.mask

    def exchange(self, g=0, xp=np):
        """K (patches, patches) of group g: J- = K J+. Patch areas times K is symmetric."""
        E, nz = len(self.ends), self.layers
        apart = np.abs(np.arange(nz)[:, None] - np.arange(nz)[None])
        F = xp.asarray(self.factors)[:, :, xp.asarray(apart)]               # (E, E, nz, nz)
        if self.absorption is not None and self.absorption[g] > 0.0:
            middle = self.ends.mean(1)
            flat = np.linalg.norm(middle[:, None] - middle[None], axis=2)
            way = xp.sqrt(xp.asarray(flat)[:, :, None, None] ** 2 + xp.asarray(apart * self.dz)[None, None] ** 2)
            F = F * xp.exp(-self.absorption[g] * way)
        K = F.transpose(0, 2, 1, 3).reshape(E * nz, E * nz)
        area = xp.asarray(np.repeat(self.length, nz))[:, None]
        K = area * K
        return 0.5 * (K + K.T) / area

    def _wall(self, g, D, xp):
        """K and the matrix M = 2 (1 + K) + (delta / D) (1 - K) that gives the cell fluxes from J+."""
        K = self.exchange(g, xp)
        one = xp.eye(len(K))
        ratio = xp.asarray(np.repeat(self.delta, self.layers) / np.asarray(asnumpy(D), dtype=float))
        return K, 2.0 * (one + K) + ratio[:, None] * (one - K)

    def response(self, g, D, xp=np):
        """B of group g for the diffusion coefficients ``D`` of the wall's cells: net currents per unit area from fluxes.

        The first inverse of M comes from the host (CuPy's dense solver is not in every installation); later ones,
        after feedback has changed D, from it by Newton's iteration Y (2 - M Y), a few products on the device."""
        D = np.asarray(asnumpy(D), dtype=float)
        known = self._last.get((g, xp is np), ())
        for old, B, _ in known:                        # a time step rebuilds its operators more often than D changes
            if np.array_equal(old, D):
                return B
        K, M = self._wall(g, D, xp)
        one = xp.eye(len(K))
        Y = self._refined(known[0][2], M, one, xp) if known else None
        if Y is None:
            Y = xp.asarray(np.linalg.inv(asnumpy(M)))
        area = xp.asarray(np.repeat(self.length, self.layers))[:, None]
        B = area * ((one - K) @ Y)
        B = 0.5 * (B + B.T) / area
        self._last[g, xp is np] = [(D, B, Y), *((d, b, None) for d, b, _ in known[:1])]
        return B

    @staticmethod
    def _refined(Y, M, one, xp, tolerance=1e-12):
        """The inverse of M by Newton's iteration from Y, or None if it does not converge in eight steps."""
        last = 1.0
        for _ in range(8):
            rest = one - M @ Y
            size = float(xp.abs(rest).sum(1).max())
            if size < tolerance:
                return Y
            if not size < 0.5 * last + 1e-300:         # not contracting (NaN too), or stuck at round-off
                return Y if size < 100 * tolerance else None
            Y, last = Y + Y @ rest, size
        return None

    def wall_currents(self, flux, diffusion):
        """J+ (core to channel) and J- of every patch, (G, edges, layers) each, per unit area. ``flux``: per group on the
        grid; ``diffusion``: per group, on the grid or a number."""
        out, back = [], []
        for g, phi in enumerate(flux):
            D = np.broadcast_to(np.asarray(asnumpy(diffusion[g]), dtype=float), self.shape).reshape(-1)[self.index]
            K, M = self._wall(g, D, np)
            J = np.linalg.solve(M, np.asarray(asnumpy(phi), dtype=float).reshape(-1)[self.index])
            out.append(J.reshape(-1, self.layers)), back.append((K @ J).reshape(-1, self.layers))
        return np.array(out), np.array(back)

    def group(self, g):
        """What one group's operator needs (``TriGroupOperator(cavity=)``, ``MeshGroupOperator(cavity=)``)."""
        return _GroupCavity(self, g)


class _GroupCavity:
    def __init__(self, cavity, g):
        self.cavity, self.g, self.mask = cavity, g, cavity.mask

    def terms(self, xp, D):
        """Flat indices of the wall's cells, the diagonal of their coupling in the operator and the rest of it."""
        c = self.cavity
        cells = xp.asarray(c.index)
        B = (c.response(self.g, asnumpy(D.reshape(-1)[c.index if isinstance(D, np.ndarray) else cells]), xp)
             * xp.asarray(np.repeat(c.scale, c.layers))[:, None])
        own = xp.diagonal(B).copy()
        return cells, own, B - xp.diag(own)

    def taken_out(self, D, removal):
        """Host D and removal of a mesh operator that couples the channel's cells to nothing."""
        return np.where(self.mask, self.cavity.CLOSED, D), np.where(self.mask, self.cavity.SINK, removal)

    def check_correction(self, terms, nbr):
        """Refuse a non-orthogonal correction that needs the gradient of a cell at the wall: its fit reads the channel."""
        if terms is None:
            return
        _, _, corrA, corrB = terms
        small = 1e-9 * max(np.abs(corrA).max(), np.abs(corrB).max())
        used = np.any(np.abs(corrA) > small, axis=0)
        used[nbr[np.any(np.abs(corrB) > small, axis=0)]] = True
        if np.any(used[self.cavity.index]):
            raise ValueError("the mesh is not orthogonal at the cavity's wall")


def chosen_cells(where, shape, materials, material_map, active=None):
    """The mask of ``set_cavity``'s ``where``: a material of the model or its name, or a mask of the grid's shape (on
    triangles also of the plane's)."""
    if isinstance(where, str) or hasattr(where, "sigma_a"):
        found = [i for i, m in enumerate(materials) if m is where or m.name == where]
        if len(found) != 1:
            raise ValueError(f"{len(found)} materials of the model are called {where!r}")
        mask = np.asarray(material_map) == found[0]
        return mask if active is None else mask & active
    mask = np.asarray(where, dtype=bool)
    if len(shape) == 4 and mask.shape == tuple(shape[:3]):
        mask = mask[..., None]
    elif mask.shape != tuple(shape):
        raise ValueError(f"the cavity mask must have the shape {tuple(shape)}, got {mask.shape}")
    return np.broadcast_to(mask, shape)


def model_cavity(grid, mask, materials, material_map, mix_material=None, mix_weight=None, known=None):
    """The :class:`StreamingCavity` of a model's cells ``mask`` with the absorption of the one material that fills them.
    ``known``: a cavity of the same grid, used again if the mask is its own."""
    mask = np.broadcast_to(np.asarray(mask, dtype=bool), grid.shape)
    inside = np.unique(np.asarray(material_map)[mask])
    if inside.size > 1 or (mix_material is not None and np.any((np.asarray(mix_material)[mask] >= 0)
                                                               & (np.asarray(mix_weight)[mask] > 0.0))):
        raise ValueError("a cavity's cells must hold one unmixed material (or give its absorption)")
    absorption = np.asarray(materials[inside[0]].sigma_a, dtype=float) if inside.size else None
    if known is None or known.shape != tuple(grid.shape) or not np.array_equal(known.mask, mask):
        return StreamingCavity(grid, mask, absorption)
    if np.array_equal(known.absorption, absorption):
        return known
    out = copy.copy(known)
    out.absorption, out._last = absorption, {}
    return out


def cavity_groups(cavity, groups, grid):
    """Per group the ``cavity`` keyword of the leakage operators, or none."""
    if cavity is None:
        return [{}] * groups
    if not isinstance(cavity, StreamingCavity) or cavity.shape != tuple(grid.shape):
        raise ValueError("cavity must be a garnet.cavity.StreamingCavity of this grid")
    if cavity.absorption is not None and cavity.absorption.shape != (groups,):
        raise ValueError(f"the cavity's absorption must have {groups} groups")
    return [dict(cavity=cavity.group(g)) for g in range(groups)]


__all__ = ["StreamingCavity", "view_factors"]
