"""Delayed-neutron precursors carried by a moving (liquid) fuel.

For precursor family i with decay constant lambda_i and a fixed velocity
field u (cm/s)::

    dC_i/dt + div(u C_i) = beta_i S - lambda_i C_i,

with the inlet concentration returned by an external loop (a delay line).
Plan: docs/model_api_expansion_plan.md, "Future: moving precursors for
liquid-fuelled reactors"; user documentation: docs/precursor_drift.md.

Discretization (this module): conservative upwind finite volumes on the face
flows Q_f = u_f . A_f (cm^3/s) of a structured :class:`~garnet.grid.Grid`
(Cartesian, or r-z with full-annulus volumes and areas). Per unit volume the
transport operator is ``U C = (1/V) (sum_out Q C_cell - sum_in Q C_upwind)``,
so ``s I + w U`` (s, w > 0) is an M-matrix whatever the discrete divergence
of the field: its column sums are ``s + w * boundary outflow / V >= s``.

* Without recirculation the flow graph has no cycle: its cells are ordered
  once into levels (every level depends only on earlier ones) and a family is
  solved in one sweep, level by level -- the structure of a one-direction
  S_N sweep. Recirculation (a cycle) falls back to a sparse LU per (s, w).
* Domain-boundary faces with inflow are the inlet, those with outflow the
  outlet. The outlet concentration is the flow-weighted mean over the outlet
  faces. An :class:`ExternalLoop` returns it at the inlet after the loop
  transit time, decayed by exp(-lambda tau); without a loop the inlet
  concentration is zero (once-through, fresh fuel).
* The loop closure is exact in every solve: the solution is affine in the
  inlet value, so two sweeps (one cached per (s, w)) and a scalar equation
  per family give it, with no iteration.

The neutron coupling (diffusion steady state and transient) lives in
:mod:`garnet.transient` and :mod:`garnet.solver`; this module is host
(NumPy) code and the callers move fields to and from the device.
"""

from __future__ import annotations

import copy
import math

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from .grid import Grid

__all__ = ["ExternalLoop", "PrecursorFlow", "TriPrecursorFlow", "DelayLine", "coupled_flow"]

#: The t = 0 eigen tolerance of a transient whose field moves (when the caller
#: gives none). Without drift any converged flux gives an exact local
#: equilibrium; with drift the equilibrium is the eigenvector's, and the
#: default tol_source = 1e-7 left a 5e-6 power drift in an r-z null transient
#: (2.8e-8 without flow; 4.1e-8 with drift at 1e-11).
DRIFT_STEADY_TOLERANCE = dict(tol_k=1e-10, tol_source=1e-9)


class ExternalLoop:
    """The out-of-core part of the fuel circuit, as plug flow (a delay line).

    Give exactly one of

    transit_time : seconds from the outlet back to the inlet, fixed;
    volume : loop volume in cm^3 -- the transit time then follows the flow:
        tau = volume / Q_out at steady state, and in a transient the fuel
        that re-enters at t left the outlet at the t' where the volume
        pumped through the outlet between t' and t equals ``volume`` (a pump
        coast-down lengthens the delay).

    Precursors decay in the loop by exp(-lambda_i (t - t')). No mixing in the
    loop (plug flow); the outlet is mixed (flow-weighted mean).
    """

    def __init__(self, transit_time: float | None = None, *, volume: float | None = None):
        if (transit_time is None) == (volume is None):
            raise ValueError("give exactly one of transit_time and volume")
        if transit_time is not None:
            transit_time = float(transit_time)
            if not np.isfinite(transit_time) or transit_time < 0.0:
                raise ValueError("transit_time must be finite and non-negative")
        if volume is not None:
            volume = float(volume)
            if not np.isfinite(volume) or volume < 0.0:
                raise ValueError("loop volume must be finite and non-negative")
        self.transit_time = transit_time
        self.volume = volume

    def steady_delay(self, q_out: float) -> float:
        """The transit time at a steady outlet flow ``q_out`` (cm^3/s)."""
        if self.transit_time is not None:
            return self.transit_time
        if q_out <= 0.0:
            raise ValueError("a volume loop needs a positive outlet flow")
        return self.volume / q_out

    def __repr__(self):
        if self.transit_time is not None:
            return f"ExternalLoop(transit_time={self.transit_time!r})"
        return f"ExternalLoop(volume={self.volume!r})"


class PrecursorFlow:
    """A velocity field carrying precursors on a structured grid.

    grid : the :class:`~garnet.grid.Grid` of the neutronics (Cartesian or
        cylindrical r-z; on r-z the x axis is r, the y component unused).
    velocity : cell-centred velocity, shape (3, nx, ny, nz) in cm/s (x, y, z
        components). Face normal velocities are the mean of the two cells
        (the boundary cell's own value on a domain-boundary face). A field
        from a host code (MOOSE) on GARNET's cells comes this way; it is not
        discretely divergence-free, which upwinding tolerates (the operator
        stays an M-matrix) at the cost of the divergence as a spurious
        source/sink of concentration -- see :attr:`divergence`.
    face_velocity : instead, the normal velocity on every face, a tuple
        (ux (nx+1, ny, nz), uy (nx, ny+1, nz), uz (nx, ny, nz+1)) along +x,
        +y, +z: a discretely divergence-free field stays so.
    fluid : optional (nx, ny, nz) bool mask of the cells the fuel occupies.
        Faces between a fluid and a non-fluid cell carry no flow (a wall),
        nor do domain-boundary faces of non-fluid cells. Default: every cell.
    loop : an :class:`ExternalLoop`, or None for once-through flow (zero
        inlet concentration).

    Return the SAME object from a ``precursor_flow(t)`` callable while the
    field does not change: the sweep levels and factorizations are cached on
    it.
    """

    def __new__(cls, grid=None, *args, **kwargs):
        from .tri import TriGrid
        if cls is PrecursorFlow and isinstance(grid, TriGrid):
            cls = TriPrecursorFlow                  # the triangular lattice's faces
        return super().__new__(cls)

    def __init__(self, grid: Grid, velocity=None, *, face_velocity=None,
                 fluid=None, loop: ExternalLoop | None = None):
        if not isinstance(grid, Grid):
            raise TypeError("PrecursorFlow needs a garnet.grid.Grid or a garnet.tri.TriGrid "
                            "(unstructured meshes: not yet)")
        if (velocity is None) == (face_velocity is None):
            raise ValueError("give exactly one of velocity and face_velocity")
        if loop is not None and not isinstance(loop, ExternalLoop):
            raise TypeError("loop must be an ExternalLoop or None")
        self.grid, self.loop = grid, loop
        shape = tuple(int(n) for n in grid.shape)
        self.shape = shape
        nx, ny, nz = shape
        if fluid is None:
            fluid = np.ones(shape, dtype=bool)
        else:
            fluid = np.asarray(fluid)
            if fluid.shape != shape:
                raise ValueError(f"fluid mask shape {fluid.shape} != grid shape {shape}")
            fluid = fluid.astype(bool)
        self.fluid = fluid
        if velocity is not None:
            velocity = np.asarray(velocity, dtype=float)
            if velocity.shape != (3,) + shape:
                raise ValueError(f"velocity shape {velocity.shape} != {(3,) + shape}")
            if not np.all(np.isfinite(velocity)):
                raise ValueError("velocity must be finite")
            faces = [self._faces_from_cells(velocity[a], a) for a in range(3)]
        else:
            if len(face_velocity) != 3:
                raise ValueError("face_velocity is a tuple (ux, uy, uz)")
            faces = []
            for a, u in enumerate(face_velocity):
                expected = tuple(n + (1 if b == a else 0) for b, n in enumerate(shape))
                u = np.asarray(u, dtype=float)
                if u.shape != expected:
                    raise ValueError(f"face_velocity[{a}] shape {u.shape} != {expected}")
                if not np.all(np.isfinite(u)):
                    raise ValueError("face_velocity must be finite")
                faces.append(u.copy())
        for a in range(3):
            faces[a] = faces[a] * self._wall_mask(a)
        if grid.geometry == "cylindrical" and np.any(faces[1] != 0.0):
            raise ValueError("an r-z grid has no y flow: the y velocity must be zero")
        self.volumes = np.asarray(grid.cell_volumes, dtype=float)
        areas = self._face_areas()
        #: signed face flows Q (cm^3/s) along +x, +y, +z
        self.face_flows = tuple(f * a for f, a in zip(faces, areas))
        self._assemble()

    # ---- geometry --------------------------------------------------------------------
    def _faces_from_cells(self, u, axis):
        n = self.shape[axis]
        out_shape = tuple(m + (1 if b == axis else 0) for b, m in enumerate(self.shape))
        out = np.empty(out_shape)
        lo = [slice(None)] * 3
        hi = [slice(None)] * 3
        mid = [slice(None)] * 3
        lo[axis], hi[axis], mid[axis] = slice(0, n - 1), slice(1, n), slice(1, n)
        out[tuple(mid)] = 0.5 * (u[tuple(lo)] + u[tuple(hi)])
        first = [slice(None)] * 3
        last = [slice(None)] * 3
        first[axis], last[axis] = slice(0, 1), slice(n, n + 1)
        cfirst = [slice(None)] * 3
        clast = [slice(None)] * 3
        cfirst[axis], clast[axis] = slice(0, 1), slice(n - 1, n)
        out[tuple(first)] = u[tuple(cfirst)]
        out[tuple(last)] = u[tuple(clast)]
        return out

    def _wall_mask(self, axis):
        """1 on faces that may carry flow: both sides fluid (interior), the
        cell fluid (boundary)."""
        fluid = self.fluid.astype(float)
        n = self.shape[axis]
        pad = [(0, 0)] * 3
        pad[axis] = (1, 1)
        padded = np.pad(fluid, pad, constant_values=1.0)    # outside: no wall
        lo = [slice(None)] * 3
        hi = [slice(None)] * 3
        lo[axis], hi[axis] = slice(0, n + 1), slice(1, n + 2)
        return padded[tuple(lo)] * padded[tuple(hi)]

    def _face_areas(self):
        nx, ny, nz = self.shape
        dx, dy, dz = self.grid.spacing
        if self.grid.geometry == "cylindrical":
            r = np.arange(nx + 1) * dx
            ax = (2.0 * np.pi * r * dz).reshape(-1, 1, 1) * np.ones((1, ny, nz))
            ay = np.zeros((nx, ny + 1, nz))
            ring = np.pi * np.diff(r**2)
            az = ring.reshape(-1, 1, 1) * np.ones((1, ny, nz + 1))
            return ax, ay, az
        return (np.full((nx + 1, ny, nz), dy * dz), np.full((nx, ny + 1, nz), dx * dz),
                np.full((nx, ny, nz + 1), dx * dy))

    # ---- the upwind operator -----------------------------------------------------------
    def _faces(self):
        """The faces in assembly order: ``("interior", lo, hi, q)`` (flat cell
        indices, q the flow from lo to hi) and ``("boundary", cells, q_out)``
        (q_out the outward flow, negative for inflow)."""
        shape = self.shape
        index = np.arange(int(np.prod(shape))).reshape(shape)
        for axis in range(3):
            q = self.face_flows[axis]
            m = shape[axis]
            sl = lambda a, b: tuple(slice(a, b) if k == axis else slice(None) for k in range(3))
            # interior faces: between cell (lo) and its +axis neighbour (hi)
            yield ("interior", index[sl(0, m - 1)].ravel(), index[sl(1, m)].ravel(),
                   q[sl(1, m)].ravel())
            # boundary faces: low (index 0, outward -x) and high (index m)
            yield "boundary", index[sl(0, 1)].ravel(), -q[sl(0, 1)].ravel()
            yield "boundary", index[sl(m - 1, m)].ravel(), q[sl(m, m + 1)].ravel()

    def _assemble(self):
        shape, n = self.shape, int(np.prod(self.shape))
        self.n = n
        vol = self.volumes.ravel()
        diag = np.zeros(n)                 # outflow / V
        b_in = np.zeros(n)                 # boundary inflow / V (inlet weight)
        outlet = np.zeros(n)               # boundary outflow Q (outlet weight)
        rows, cols, vals = [], [], []
        up_edges, down_edges = [], []
        for kind, *face in self._faces():
            if kind == "interior":
                lo, hi, qi = face
                pos, neg = qi > 0.0, qi < 0.0
                up = np.concatenate((lo[pos], hi[neg]))
                down = np.concatenate((hi[pos], lo[neg]))
                flow = np.concatenate((qi[pos], -qi[neg]))
                np.add.at(diag, up, flow / vol[up])
                rows.append(down)
                cols.append(up)
                vals.append(-flow / vol[down])
                up_edges.append(up)
                down_edges.append(down)
            else:
                cells, q_out = face
                np.add.at(b_in, cells, np.where(q_out < 0.0, -q_out, 0.0) / vol[cells])
                out = np.where(q_out > 0.0, q_out, 0.0)
                np.add.at(diag, cells, out / vol[cells])
                np.add.at(outlet, cells, out)
        rows, cols, vals = (np.concatenate(x) for x in (rows, cols, vals))
        self.diag = diag
        self.offdiag = sp.csr_matrix((vals, (rows, cols)), shape=(n, n))
        self.offdiag.sum_duplicates()
        self.offdiag_t = self.offdiag.T.tocsr()
        self.inlet = b_in
        self.outlet = outlet
        #: total boundary inflow and outflow, cm^3/s
        self.q_in = float(np.sum(b_in * vol))
        self.q_out = float(np.sum(outlet))
        #: |q_in - q_out| / max: zero for a discretely divergence-free field
        self.imbalance = (abs(self.q_in - self.q_out) / max(self.q_in, self.q_out)
                          if max(self.q_in, self.q_out) > 0.0 else 0.0)
        #: the loop returns what left: inflow q_in C_in = q_out C_out (decayed),
        #: so a field whose boundary flows do not balance neither creates nor
        #: loses precursors in the loop (C_in carries q_out / q_in)
        self.return_ratio = (self.q_out / self.q_in
                             if self.q_in > 0.0 and self.q_out > 0.0 else 1.0)
        if self.loop is not None and self.imbalance > 1e-3:
            import warnings
            warnings.warn(f"precursor flow: boundary inflow {self.q_in:.6g} and outflow "
                          f"{self.q_out:.6g} cm^3/s differ by {100 * self.imbalance:.2g} % "
                          "(not divergence-free); the loop return is scaled to the "
                          "outflow. Prefer face_velocity from conservative fluxes.",
                          stacklevel=3)
        #: net outflow per unit volume (1/s): zero for a discretely
        #: divergence-free field
        # outflow/V (diag) - interior inflow/V (minus the row sums of the
        # off-diagonal) - boundary inflow/V
        self.divergence = (diag + np.asarray(self.offdiag.sum(axis=1)).ravel() - b_in
                           ).reshape(shape)
        #: cells touched by any flow
        moving = (diag > 0.0) | (b_in > 0.0)
        moving[rows] = True
        self.moving = moving.reshape(shape)
        self._levels(np.concatenate(up_edges), np.concatenate(down_edges))
        self._lu = {}
        self._inlet_response = {}

    def _levels(self, up, down):
        """Order the cells into dependency levels (Kahn's algorithm, one
        vectorized level at a time); ``self.levels`` is None on a cycle."""
        n = self.n
        succ = sp.csr_matrix((np.ones(up.size), (up, down)), shape=(n, n))
        succ.sum_duplicates()
        indeg = np.diff(succ.T.tocsr().indptr).copy()   # distinct predecessors
        frontier = np.flatnonzero(indeg == 0)
        levels, seen = [], 0
        while frontier.size:
            levels.append(frontier)
            seen += frontier.size
            nxt = succ[frontier].indices
            if nxt.size == 0:
                break
            np.subtract.at(indeg, nxt, 1)
            candidates = np.unique(nxt)
            frontier = candidates[indeg[candidates] == 0]
        if seen != n:
            self.levels = None                          # recirculation: LU
            return
        self.levels = levels
        self._rows = [self.offdiag[lv] for lv in levels]
        self._rows_t = [self.offdiag_t[lv] for lv in levels]

    @property
    def acyclic(self) -> bool:
        """True when the flow graph has no cycle (one sweep per solve)."""
        return self.levels is not None

    @property
    def has_flow(self) -> bool:
        return bool(np.any(self.diag > 0.0) or np.any(self.inlet > 0.0))

    def _matrix(self, s, w):
        return (sp.diags(s + w * self.diag) + w * self.offdiag).tocsc()

    def _factor(self, s, w):
        key = (float(s), float(w))
        lu = self._lu.get(key)
        if lu is None:
            if len(self._lu) > 32:
                self._lu.clear()
            lu = self._lu[key] = spla.splu(self._matrix(s, w))
        return lu

    def solve(self, s: float, w: float, rhs):
        """C with (s I + w U) C = rhs (flat host arrays)."""
        rhs = np.asarray(rhs, dtype=float).ravel()
        if self.levels is None:
            return self._factor(s, w).solve(rhs)
        c = np.zeros(self.n)
        d = s + w * self.diag
        for level, rows in zip(self.levels, self._rows):
            c[level] = (rhs[level] - w * (rows @ c)) / d[level]
        return c

    def solve_transposed(self, s: float, w: float, rhs):
        """y with (s I + w U)^T y = rhs."""
        rhs = np.asarray(rhs, dtype=float).ravel()
        if self.levels is None:
            return self._factor(s, w).solve(rhs, trans="T")
        y = np.zeros(self.n)
        d = s + w * self.diag
        for level, rows in zip(reversed(self.levels), reversed(self._rows_t)):
            y[level] = (rhs[level] - w * (rows @ y)) / d[level]
        return y

    def apply(self, c):
        """U C (flat): the net outflow per unit volume, without the inlet."""
        c = np.asarray(c, dtype=float).ravel()
        return self.diag * c + self.offdiag @ c

    def cells(self, value):
        """A scalar or a cell field (grid-shaped or flat) as a flat host array."""
        value = np.asarray(value, dtype=float)
        if value.size == self.n:
            return value.ravel()
        return np.broadcast_to(value, self.shape).ravel()

    def outlet_mean(self, c) -> float:
        """Flow-weighted mean concentration over the outlet faces."""
        if self.q_out <= 0.0:
            return 0.0
        return float(self.outlet @ np.asarray(c, dtype=float).ravel()) / self.q_out

    def _response(self, s, w):
        """Y = (s I + w U)^-1 (w b_in): the response to a unit inlet value."""
        key = (float(s), float(w))
        y = self._inlet_response.get(key)
        if y is None:
            if len(self._inlet_response) > 32:
                self._inlet_response.clear()
            y = self._inlet_response[key] = self.solve(s, w, w * self.inlet)
        return y

    def solve_family(self, s: float, w: float, rhs, c0: float = 0.0, c1: float = 0.0):
        """One family's concentration with the loop closed exactly.

        Solves (s I + w U) C = rhs + w b_in C_in with the inlet value
        ``C_in = c0 + c1 * outlet_mean(C)`` (c1: the share of the current
        outlet returning now, already decayed). Returns (C, C_in, C_out)."""
        x = self.solve(s, w, rhs)
        if self.q_in <= 0.0 or (c0 == 0.0 and c1 == 0.0):
            return x, 0.0, self.outlet_mean(x)
        y = self._response(s, w)
        ox, oy = self.outlet_mean(x), self.outlet_mean(y)
        denominator = 1.0 - c1 * oy
        if not denominator > 0.0:
            raise ValueError("the loop return exceeds the outlet: check the flows")
        c_in = (c0 + c1 * ox) / denominator
        c = x + c_in * y
        return c, c_in, ox + c_in * oy

    def response_weight(self, s: float, w: float, weight, c1: float = 0.0):
        """y with sum(weight * C_lin(x)) = sum(y * x) for every x, C_lin the
        part of :meth:`solve_family`'s C linear in rhs (c0 dropped): the
        adjoint that turns a source into its total precursor inventory."""
        weight = self.cells(weight)
        y = self.solve_transposed(s, w, weight)
        if self.q_in <= 0.0 or c1 == 0.0 or self.q_out <= 0.0:
            return y
        resp = self._response(s, w)
        denominator = 1.0 - c1 * self.outlet_mean(resp)
        kappa = c1 * float(weight @ resp) / (self.q_out * denominator)
        return y + kappa * self.solve_transposed(s, w, self.outlet)

    def steady_precursors(self, beta, lam, source):
        """Steady families (lambda + U) C = beta S with the loop closed.

        beta : per family a scalar or a cell field; lam : decay constants;
        source : the fission source S (cells). Returns (C list, outlet
        values, inlet values) on the host."""
        source = np.asarray(source, dtype=float).ravel()
        out, c_outs, c_ins = [], [], []
        for b, l in zip(beta, lam):
            l = float(l)
            c1 = 0.0
            if self.loop is not None and self.q_out > 0.0:
                c1 = self.return_ratio * math.exp(-l * self.loop.steady_delay(self.q_out))
            rhs = self.cells(b) * source
            c, c_in, c_out = self.solve_family(l, 1.0, rhs, 0.0, c1)
            out.append(c.reshape(self.shape))
            c_ins.append(c_in)
            c_outs.append(c_out)
        return out, np.array(c_outs), np.array(c_ins)


_SQRT3 = math.sqrt(3.0)
#: unit normals (x, y) of the triangular lattice's in-plane face families,
#: from the lower-indexed cell to the higher (the frame of
#: :class:`garnet.hexraster.TriRaster`): "hyp" from down (a, b) to up (a, b),
#: "v" from up (a-1, b) to down (a, b), "h" from up (a, b-1) to down (a, b)
TRI_FACE_NORMALS = {"hyp": (0.5, 0.5 * _SQRT3), "v": (-0.5, 0.5 * _SQRT3), "h": (1.0, 0.0)}


class TriPrecursorFlow(PrecursorFlow):
    """A velocity field carrying precursors on a triangular lattice
    (:class:`~garnet.tri.TriGrid`, 2-D or extruded prisms): the operator,
    sweeps, loop and checks of :class:`PrecursorFlow` on the lattice's faces.
    ``PrecursorFlow(tri_grid, ...)`` builds one.

    grid : the TriGrid of the neutronics, shape (nr, nc, 2) or (nr, nc, 2, nz).
    velocity : cell-centred velocity (3, *grid.shape) in cm/s, x and y in the
        frame of :class:`~garnet.hexraster.TriRaster` (the HexLattice /
        TriReactor rasterizer: cell (a, b, t) has the vertices of
        ``TriRaster.cell_vertices``; :func:`garnet.coupling.cell_centroids`
        gives the centroids to evaluate a field at), z along the extrusion.
        A 2-D grid takes no z flow. Face normal velocities are the mean of the
        two cells (the cell's own value on the lattice edge).
    face_velocity : instead, the normal velocity on every face, a tuple
        (u_hyp (nr, nc[, nz]), u_v (nr+1, nc[, nz]), u_h (nr, nc+1[, nz])
        [, u_z (nr, nc, 2, nz+1)]) along the normals of
        :data:`TRI_FACE_NORMALS` (u_v[a]: from up (a-1, b) to down (a, b);
        rows 0 and nr are the lattice's lower and upper edges, likewise the
        columns of u_h) and +z.
    fluid, loop : as for :class:`PrecursorFlow` (fluid on grid.shape). The
        lattice edges (and the z ends) are the inlet and outlet faces; the
        flow does not wrap around a periodic lattice.
    """

    def __init__(self, grid, velocity=None, *, face_velocity=None, fluid=None,
                 loop: ExternalLoop | None = None):
        from .tri import TriGrid
        if not isinstance(grid, TriGrid):
            raise TypeError("TriPrecursorFlow needs a garnet.tri.TriGrid")
        if (velocity is None) == (face_velocity is None):
            raise ValueError("give exactly one of velocity and face_velocity")
        if loop is not None and not isinstance(loop, ExternalLoop):
            raise TypeError("loop must be an ExternalLoop or None")
        self.grid, self.loop = grid, loop
        shape = tuple(int(n) for n in grid.shape)
        self.shape = shape
        self._prisms = len(shape) == 4
        nr, nc = shape[:2]
        nz = shape[3] if self._prisms else 1
        if fluid is None:
            fluid = np.ones(shape, dtype=bool)
        else:
            fluid = np.asarray(fluid)
            if fluid.shape != shape:
                raise ValueError(f"fluid mask shape {fluid.shape} != grid shape {shape}")
            fluid = fluid.astype(bool)
        self.fluid = fluid
        # internal layout: (nr, nc, 2, nz) also in 2-D (nz = 1)
        fl = fluid.reshape(nr, nc, 2, nz)
        expected = ((nr, nc, nz), (nr + 1, nc, nz), (nr, nc + 1, nz), (nr, nc, 2, nz + 1))
        if velocity is not None:
            velocity = np.asarray(velocity, dtype=float)
            if velocity.shape != (3,) + shape:
                raise ValueError(f"velocity shape {velocity.shape} != {(3,) + shape}")
            if not np.all(np.isfinite(velocity)):
                raise ValueError("velocity must be finite")
            u = velocity.reshape(3, nr, nc, 2, nz)
            if not self._prisms and np.any(u[2] != 0.0):
                raise ValueError("a 2-D triangular grid has no z flow: the z velocity "
                                 "must be zero")
            faces = self._faces_from_cells(u)
        else:
            face_velocity = tuple(face_velocity)
            if len(face_velocity) != (4 if self._prisms else 3):
                raise ValueError("face_velocity is a tuple (u_hyp, u_v, u_h"
                                 + (", u_z)" if self._prisms else ")"))
            faces = []
            for f, (u, exp) in enumerate(zip(face_velocity, expected)):
                u = np.asarray(u, dtype=float)
                want = exp if self._prisms else exp[:-1]
                if f == 3:
                    want = shape[:3] + (nz + 1,)
                if u.shape != want:
                    raise ValueError(f"face_velocity[{f}] shape {u.shape} != {want}")
                if not np.all(np.isfinite(u)):
                    raise ValueError("face_velocity must be finite")
                faces.append(u.reshape(exp).copy())
            if len(faces) == 3:
                faces.append(np.zeros(expected[3]))
        # walls: a face carries flow only between two fluid cells (interior)
        # or out of a fluid cell (lattice edge, z ends)
        down, up = fl[:, :, 0], fl[:, :, 1]                      # (nr, nc, nz)
        wall_v = np.ones(expected[1], bool)
        wall_v[1:-1] = up[:-1] & down[1:]
        wall_v[0], wall_v[-1] = down[0], up[-1]
        wall_h = np.ones(expected[2], bool)
        wall_h[:, 1:-1] = up[:, :-1] & down[:, 1:]
        wall_h[:, 0], wall_h[:, -1] = down[:, 0], up[:, -1]
        wall_z = np.ones(expected[3], bool)
        wall_z[..., 1:-1] = fl[..., :-1] & fl[..., 1:]
        wall_z[..., 0], wall_z[..., -1] = fl[..., 0], fl[..., -1]
        masks = (down & up, wall_v, wall_h, wall_z)
        faces = [f * m for f, m in zip(faces, masks)]
        h, dz = float(grid.side), float(grid.dz)
        area_xy, area_z = h * dz, 0.25 * _SQRT3 * h * h
        self.volumes = np.full(shape, area_z * dz)
        #: signed face flows Q (cm^3/s) of the families hyp, v, h, z (the
        #: (nr, nc, 2, nz) layout's: a trailing nz axis also in 2-D)
        self.face_flows = (faces[0] * area_xy, faces[1] * area_xy, faces[2] * area_xy,
                           faces[3] * area_z)
        self._assemble()

    def _faces_from_cells(self, u):
        """Face normal velocities from the cell-centred field u (3, nr, nc, 2, nz)."""
        nr, nc, _, nz = u.shape[1:]
        un = {k: n[0] * u[0] + n[1] * u[1] for k, n in TRI_FACE_NORMALS.items()}
        hyp = 0.5 * (un["hyp"][:, :, 0] + un["hyp"][:, :, 1])
        uv = un["v"]
        v = np.empty((nr + 1, nc, nz))
        v[1:-1] = 0.5 * (uv[:-1, :, 1] + uv[1:, :, 0])
        v[0], v[-1] = uv[0, :, 0], uv[-1, :, 1]
        uh = un["h"]
        hh = np.empty((nr, nc + 1, nz))
        hh[:, 1:-1] = 0.5 * (uh[:, :-1, 1] + uh[:, 1:, 0])
        hh[:, 0], hh[:, -1] = uh[:, 0, 0], uh[:, -1, 1]
        uz = u[2]
        z = np.empty((nr, nc, 2, nz + 1))
        z[..., 1:-1] = 0.5 * (uz[..., :-1] + uz[..., 1:])
        z[..., 0], z[..., -1] = uz[..., 0], uz[..., -1]
        return [hyp, v, hh, z]

    def _faces(self):
        nr, nc = self.shape[:2]
        nz = self.shape[3] if self._prisms else 1
        idx = np.arange(nr * nc * 2 * nz).reshape(nr, nc, 2, nz)
        down, up = idx[:, :, 0], idx[:, :, 1]
        q_hyp, q_v, q_h, q_z = self.face_flows
        yield "interior", down.ravel(), up.ravel(), q_hyp.ravel()
        yield "interior", up[:-1].ravel(), down[1:].ravel(), q_v[1:-1].ravel()
        yield "boundary", down[0].ravel(), -q_v[0].ravel()
        yield "boundary", up[-1].ravel(), q_v[-1].ravel()
        yield "interior", up[:, :-1].ravel(), down[:, 1:].ravel(), q_h[:, 1:-1].ravel()
        yield "boundary", down[:, 0].ravel(), -q_h[:, 0].ravel()
        yield "boundary", up[:, -1].ravel(), q_h[:, -1].ravel()
        if nz > 1:
            yield "interior", idx[..., :-1].ravel(), idx[..., 1:].ravel(), q_z[..., 1:-1].ravel()
        yield "boundary", idx[..., 0].ravel(), -q_z[..., 0].ravel()
        yield "boundary", idx[..., -1].ravel(), q_z[..., -1].ravel()


class DelayLine:
    """The loop's state in a transient: outlet concentrations at accepted
    times, returned at the inlet after the loop delay (plug flow).

    Samples are kept only while the outlet flows (a stopped pump sends
    nothing into the loop). A volume loop follows the pumped volume: the
    fuel re-entering when the volume V has been pumped left the outlet when
    V - (loop volume) had, and its concentration is interpolated in pumped
    volume. Before t = 0 the loop is at the steady state of the first sample.
    Checkpointed with the march (plain lists and arrays: deep-copyable)."""

    def __init__(self, loop: ExternalLoop, c_out0, q_out0: float):
        self.loop = loop
        self.q0 = float(q_out0)
        # samples (time, pumped volume since t = 0, outlet values)
        self.samples = [(0.0, 0.0, np.array(c_out0, dtype=float))]
        self.t_now, self.v_now = 0.0, 0.0      # the last accepted time, volume

    def _volume_end(self, t_end, q_end):
        return self.v_now + float(q_end) * (float(t_end) - self.t_now)

    def inlet(self, t_end, q_end, lam):
        """(c0, c1) per family: the inlet value at t_end is ``c0 + c1 *
        C_out(t_end)`` -- c1 is nonzero only when the delay is shorter than
        the current step (the fuel leaving now partly returns now)."""
        lam = np.asarray(lam, dtype=float)
        zero = np.zeros_like(lam)
        t_end, q_end = float(t_end), float(q_end)
        ts, vs, cs = self.samples[-1]
        if self.loop.transit_time is not None:
            t_dep = t_end - self.loop.transit_time
            decay = np.exp(-lam * (t_end - t_dep))
            if t_dep >= ts:                    # left after the last sample
                span = t_end - ts
                share = 1.0 if span <= 0.0 else (t_dep - ts) / span
                return decay * (1.0 - share) * cs, decay * share
            if t_dep <= self.samples[0][0]:
                return decay * self.samples[0][2], zero
            for (ta, _, ca), (tb, _, cb) in zip(self.samples, self.samples[1:]):
                if t_dep <= tb:
                    share = (t_dep - ta) / (tb - ta)
                    return decay * ((1.0 - share) * ca + share * cb), zero
            raise AssertionError("unreachable")
        v_end = self._volume_end(t_end, q_end)
        target = v_end - self.loop.volume
        if target >= vs and v_end > vs:       # left after the last sample
            if target > self.v_now and q_end > 0.0:      # within this step
                t_dep = self.t_now + (target - self.v_now) / q_end
            elif self.v_now > vs:                        # since the last sample
                t_dep = ts + (self.t_now - ts) * (target - vs) / (self.v_now - vs)
            else:                     # the pump stopped there: it left then
                t_dep = ts
            share = (target - vs) / (v_end - vs)
            decay = np.exp(-lam * (t_end - t_dep))
            return decay * (1.0 - share) * cs, decay * share
        if target <= 0.0:
            # before t = 0; a loop at rest then holds fuel that left long ago
            t_dep = target / self.q0 if self.q0 > 0.0 else -np.inf
            return np.exp(-lam * (t_end - t_dep)) * self.samples[0][2], zero
        for (ta, va, ca), (tb, vb, cb) in zip(self.samples, self.samples[1:]):
            if target <= vb:
                share = (target - va) / (vb - va)
                t_dep = ta + share * (tb - ta)
                decay = np.exp(-lam * (t_end - t_dep))
                return decay * ((1.0 - share) * ca + share * cb), zero
        return np.exp(-lam * (t_end - ts)) * cs, zero

    def commit(self, t_end, q_end, c_out):
        """Advance the clock to the accepted t_end; record the outlet values
        when the outlet flows; forget samples no later step can reach."""
        t_end, q_end = float(t_end), float(q_end)
        self.v_now = self._volume_end(t_end, q_end)
        self.t_now = t_end
        if q_end > 0.0:
            self.samples.append((t_end, self.v_now, np.array(c_out, dtype=float)))
        # departures never move back (time and pumped volume only grow), so a
        # sample is needed only while it brackets the oldest departure
        if self.loop.transit_time is not None:
            oldest, key = t_end - self.loop.transit_time, 0
        else:
            oldest, key = self.v_now - self.loop.volume, 1
        while len(self.samples) > 1 and self.samples[1][key] <= oldest:
            self.samples.pop(0)

    def copy(self):
        return copy.deepcopy(self)


class DriftCoupling:
    """The diffusion transient's side of the drift: resolves the flow at a
    time, closes the eigenproblem's delayed emission, and per step gives the
    delayed source as a function of the fission-source iterate.

    Splitting (plan: keep the group operator SPD). With the BDF form
    ``(a0 + lambda dt + dt U) C^{n+1} = H + dt beta S + dt b_in C_in`` the
    step's delayed emission is ``lambda C(S)``. The existing elimination keeps
    the local part ``(beta - bcoef) S`` implicit in the fission emission
    weights (bcoef = beta a0 / (a0 + lambda dt)); the rest,

        D(S) = lambda C(S) - (beta - bcoef) S,

    is the delayed source, re-evaluated at every sweep of the fission-source
    fixed point. With zero velocity D(S) reduces to the usual decayed source.
    ``emission_weight`` is the part of D linear in S as a per-cell weight, so
    the whole-core rebalance sees the drift (an adjoint precursor solve).
    """

    def __init__(self, flow_spec, grid, active, kinetics, xp, dtype, field_shape=None,
                 index=None):
        self.spec, self.grid, self.xp, self.dtype = flow_spec, grid, xp, np.dtype(dtype)
        self.set_layout(field_shape, index)
        self.active = None if active is None else np.asarray(
            active.get() if hasattr(active, "get") else active, dtype=bool)
        self.lam = np.asarray(kinetics.decay, dtype=float)
        self.families = int(kinetics.n_families)
        self._checked = None
        self.delay = None
        self.inlet_trace, self.outlet_trace = [], []
        self._step = None
        # per family U C - b_in C_in at the last accepted time, with that
        # time's field (the theta-method's explicit half, the start-up
        # predictor): arrays, so they are checkpointed with the march
        self._old_rate = [np.zeros(int(np.prod(grid.shape))) for _ in range(self.families)]

    def set_layout(self, field_shape=None, index=None):
        """The solver's cell-field layout: the grid's shape (default), the 2-D
        S_N engine's (nx, ny) on an nz = 1 grid (the same flat order), or,
        with ``index``, an engine layout holding the grid's cells at
        ``index[i]`` (flat; grid cell i in C order) -- the stacked planes of
        the 2D/1D engine, whose other entries (gap rows) carry nothing."""
        n_grid = int(np.prod(self.grid.shape))
        self.field_shape = (tuple(self.grid.shape) if field_shape is None
                            else tuple(int(n) for n in field_shape))
        n_field = int(np.prod(self.field_shape))
        if index is None:
            if n_field != n_grid:
                raise ValueError("field_shape must hold the grid's cells")
            self.index = None
        else:
            index = np.asarray(index, dtype=np.intp).ravel()
            if index.size != n_grid or index.min() < 0 or index.max() >= n_field \
                    or np.unique(index).size != n_grid:
                raise ValueError("index must place every grid cell in the field layout once")
            self.index = index
        self._n_field = n_field

    # ---- flow --------------------------------------------------------------------------
    def moving(self, t) -> bool:
        """Whether the field at t carries anything: a step or steady state
        without flow takes the solver's own (local precursor) path, bit for
        bit."""
        return self.flow_at(t).has_flow

    def needed(self, t, theta: bool) -> bool:
        """Whether the step ending at t needs the drift path: its field
        moves, or (theta-method) the field it starts from moved -- the
        explicit half of a pump-trip step still carries the old transport."""
        return self.moving(t) or (theta and any(bool(np.any(r)) for r in self._old_rate))

    def _rates(self, flow, families, c_in):
        self._old_rate = [flow.apply(c) - flow.inlet * float(ci)
                          for c, ci in zip(families, c_in)]

    def flow_at(self, t) -> PrecursorFlow:
        flow = self.spec
        if not isinstance(flow, PrecursorFlow):
            flow = flow(float(t))
        if flow is self._checked:
            return flow
        if not isinstance(flow, PrecursorFlow):
            raise TypeError("precursor_flow(t) must return a PrecursorFlow")
        if flow.grid != self.grid:
            raise ValueError("the PrecursorFlow was built on another grid")
        if self.active is not None and np.any(flow.moving & ~self.active):
            raise ValueError("the precursor flow reaches cells outside the active region")
        if (self.delay is not None) != (flow.loop is not None) and self._checked is not None:
            raise ValueError("an external loop cannot appear or vanish during a transient")
        self._checked = flow
        return flow

    def _host(self, value):
        """A scalar, or a field in the solver's layout as a host array in the
        grid's cell order."""
        from .backend import asnumpy
        value = np.asarray(asnumpy(value), dtype=float)
        if self.index is not None and value.size == self._n_field:
            return value.ravel()[self.index]
        return value

    def _device(self, flat):
        flat = np.asarray(flat)
        if self.index is not None:
            out = np.zeros(self._n_field)
            out[self.index] = flat.ravel()
            flat = out
        return self.xp.asarray(flat.reshape(self.field_shape), dtype=self.dtype)

    # ---- steady state ------------------------------------------------------------------
    def eigen_hook(self, beta, chi, emission):
        """F -> per-group sum_i chi_d,i (lambda_i C_i(F) - beta_i F), C_i
        the steady drifting families of the source F (= fission source / k)."""
        flow = self.flow_at(0.0)
        beta_h = [flow.cells(self._host(b)) for b in beta]

        def hook(source):
            f = self._host(source).ravel()
            families, _, _ = flow.steady_precursors(beta_h, self.lam, f)
            extra = [self._device(l * c.ravel() - b * f)
                     for l, c, b in zip(self.lam, families, beta_h)]
            return emission.project(extra, chi)
        return hook

    def initial(self, beta, source):
        """The drifting equilibrium families of the normalized t = 0 source,
        and the loop's delay line started from its outlet."""
        flow = self.flow_at(0.0)
        beta_h = [flow.cells(self._host(b)) for b in beta]
        families, c_out, c_in = flow.steady_precursors(
            beta_h, self.lam, self._host(source).ravel())
        self.delay = (None if flow.loop is None
                      else DelayLine(flow.loop, c_out, flow.q_out))
        self.inlet_trace, self.outlet_trace = [c_in], [c_out]
        self._rates(flow, [c.ravel() for c in families], c_in)
        return [self._device(c) for c in families]

    def start_from(self, precursors):
        """A supplied initial state (initial_precursors): the delay line
        starts from its outlet values."""
        flow = self.flow_at(0.0)
        c_out = np.array([flow.outlet_mean(self._host(c)) for c in precursors])
        self.delay = (None if flow.loop is None
                      else DelayLine(flow.loop, c_out, flow.q_out))
        c_in = np.zeros(self.families) if self.delay is None else (
            flow.return_ratio * self.delay.inlet(0.0, flow.q_out, self.lam)[0])
        self.inlet_trace, self.outlet_trace = [c_in], [c_out]
        self._rates(flow, [self._host(c).ravel() for c in precursors], c_in)

    # ---- a step ------------------------------------------------------------------------
    def prepare_step(self, t, a0, dt, history, beta, removed, rhs_weight, *,
                     theta=None, previous=None):
        """Set up the step ending at t.

        BDF form (``theta`` None): ``(a0 + lambda dt + dt U) C = H + dt beta S
        + dt b_in C_in`` with ``history`` the BDF combinations H_i.

        theta-method (weight ``theta`` = w on the new time): ``(1 + w lambda
        dt + w dt U) C = C^n - (1-w) dt (lambda C^n + U C^n - beta^n S^n -
        b_in C_in^n) + w dt (beta S + b_in C_in)``; ``history`` is then C^n
        and ``previous`` = (S^n, beta^n) the accepted source and fractions.

        ``removed``: bcoef_i of the step (the local new-time fraction not
        emitted within the step); ``rhs_weight``: the operator's source
        weight (None: 1)."""
        flow = self.flow_at(t)
        if self.delay is not None:
            self.delay.loop = flow.loop
            c0, c1 = self.delay.inlet(float(t), flow.q_out, self.lam)
            c0, c1 = flow.return_ratio * c0, flow.return_ratio * c1
        else:
            c0 = c1 = np.zeros(self.families)
        r = np.ones(flow.n) if rhs_weight is None else flow.cells(self._host(rhs_weight))
        if theta is None:
            weight_new = float(dt)
        else:
            w = float(theta)
            weight_new = w * float(dt)
            s_old = self._host(previous[0]).ravel()
        fams, weight = [], 0.0
        for i, l in enumerate(self.lam):
            l = float(l)
            b = flow.cells(self._host(beta[i]))
            h = flow.cells(self._host(history[i]))
            if theta is None:
                s = float(a0) + l * dt
            else:
                s = 1.0 + w * l * dt
                b_old = flow.cells(self._host(previous[1][i]))
                # the old transport with the old field (stored at acceptance)
                h = h - (1.0 - w) * dt * (l * h + self._old_rate[i] - b_old * s_old)
            local = b - flow.cells(self._host(removed[i]))
            y = flow.response_weight(s, weight_new, l * r, float(c1[i]))
            weight = weight + (weight_new * b * y / r - local)
            fams.append(dict(s=s, H=h, b=b, local=local, c0=float(c0[i]), c1=float(c1[i])))
        self._step = dict(flow=flow, w=weight_new, fams=fams, t=float(t))
        self.emission_weight = self._device(weight)

    def _families(self, source, linear=False):
        """Solve every family for the source S (None: S = 0); ``linear``:
        the part linear in S only (no history, no c0)."""
        step = self._step
        flow, w = step["flow"], step["w"]
        f = None if source is None else self._host(source).ravel()
        out = []
        for fam in step["fams"]:
            if linear:
                out.append(flow.solve_family(fam["s"], w, w * fam["b"] * f, 0.0, fam["c1"]))
                continue
            rhs = fam["H"] if f is None else fam["H"] + w * fam["b"] * f
            out.append(flow.solve_family(fam["s"], w, rhs, fam["c0"], fam["c1"]))
        return f, out

    def linear(self, source, chi, emission):
        """Per-group D(S) - D(0): the drift's part linear in S, for an
        operator that keeps the precursors eliminated (monolithic steps)."""
        f, solved = self._families(source, linear=True)
        family_sources = [self._device(l * c - fam["local"] * f)
                          for l, fam, (c, _, _) in zip(self.lam, self._step["fams"], solved)]
        return emission.project(family_sources, chi)

    def transport_rates(self, t, precursors):
        """Per family U C - b_in C_in at an accepted time t (device fields):
        what the drift takes from dC/dt, for an explicit start-up predictor."""
        return [self._device(r) for r in self._old_rate]

    def delayed(self, source, chi, emission):
        """Per-group delayed source D(S) of the prepared step (S None: the
        source-free part, for the step's fixed-source totals)."""
        f, solved = self._families(source)
        family_sources = []
        for l, fam, (c, _, _) in zip(self.lam, self._step["fams"], solved):
            d = l * c if f is None else l * c - fam["local"] * f
            family_sources.append(self._device(d))
        return emission.project(family_sources, chi)

    def update(self, source):
        """The end-of-step families for the converged source (pending until
        :meth:`commit`)."""
        _, solved = self._families(source)
        self._pending = (np.array([c_in for _, c_in, _ in solved]),
                         np.array([c_out for _, _, c_out in solved]),
                         [c for c, _, _ in solved])
        return [self._device(c) for c, _, _ in solved]

    def commit_static(self, t, precursors):
        """Record a step taken without flow (the local precursor path)."""
        flow = self.flow_at(t)
        c_out = np.array([flow.outlet_mean(self._host(c)) for c in precursors])
        c_in = np.zeros(self.families)
        if self.delay is not None:
            self.delay.loop = flow.loop
            c0, c1 = self.delay.inlet(float(t), flow.q_out, self.lam)
            c_in = flow.return_ratio * (c0 + c1 * c_out)
            self.delay.commit(float(t), flow.q_out, c_out)
        self.inlet_trace.append(c_in)
        self.outlet_trace.append(c_out)
        self._rates(flow, [self._host(c).ravel() for c in precursors], c_in)

    def commit(self, t):
        c_in, c_out, families = self._pending
        if self.delay is not None:
            self.delay.commit(float(t), self._step["flow"].q_out, c_out)
        self.inlet_trace.append(c_in)
        self.outlet_trace.append(c_out)
        self._rates(self._step["flow"], families, c_in)

    # ---- checkpoints -------------------------------------------------------------------
    def state(self):
        return copy.deepcopy(dict(delay=self.delay, inlet=self.inlet_trace,
                                  outlet=self.outlet_trace, old_rate=self._old_rate))

    def set_state(self, state):
        state = copy.deepcopy(state)
        self.delay = state["delay"]
        self.inlet_trace, self.outlet_trace = state["inlet"], state["outlet"]
        self._old_rate = state["old_rate"]
        self._step = None


def coupled_flow(grid: Grid, names=("velocity_x", "velocity_y", "velocity_z"), *,
                 fluid=None, loop: ExternalLoop | None = None, initial=None,
                 scale: float = 1.0):
    """``flow_at(t, inputs)`` for ``Model.stepper(precursor_flow=...,
    with_inputs=True)``: the velocity from a host code's coupled inputs (for
    MOOSE, ``moose_app(fields_in={"vel_x": "velocity_x", ...})``).

    names : the input names of the x, y, z cell velocities (cm/s); None for a
        component the problem does not have (zero).
    fluid, loop : as for :class:`PrecursorFlow`.
    scale : multiplies the inputs into cm/s (100 for a host code in m/s).
    initial : the cell velocity (3, nx, ny, nz) in cm/s before the inputs arrive --
        the t = 0 steady state of ``stepper()`` is computed before the first
        transfer -- or None for fuel at rest.

    One :class:`PrecursorFlow` per distinct field (the previous one is
    returned while the inputs are unchanged, so nothing is rebuilt).
    """
    names = tuple(names)
    if len(names) != 3:
        raise ValueError("names lists the x, y and z velocity inputs (None: zero)")
    shape = tuple(grid.shape)
    if initial is not None:
        initial = np.asarray(initial, dtype=float)
        if initial.shape != (3,) + shape:
            raise ValueError(f"initial velocity shape {initial.shape} != {(3,) + shape}")
    cache = {}

    def flow_at(t, inputs):
        given = [n for n in names if n is not None and n in inputs]
        if given and len(given) != sum(n is not None for n in names):
            missing = [n for n in names if n is not None and n not in inputs]
            raise ValueError(f"velocity inputs missing: {missing}")
        if given:
            velocity = float(scale) * np.stack([
                np.zeros(shape) if n is None
                else np.asarray(inputs[n], dtype=float).reshape(shape) for n in names])
        elif initial is not None:
            velocity = initial
        else:
            velocity = np.zeros((3,) + shape)
        key = velocity.tobytes()
        if cache.get("key") != key:
            cache["flow"] = PrecursorFlow(grid, velocity, fluid=fluid, loop=loop)
            cache["key"] = key
        return cache["flow"]
    return flow_at
