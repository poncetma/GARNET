"""2D/1D transport on meshes of whole layers, locally refined planes included.

:class:`MeshSN2D1DSolver` solves the equations of
:class:`garnet.sn_2d1d.TriSN2D1DSolver` (planar S_N in every layer, the axial
leakage from a diffusion, SP_N or SDP_N closure) with the machinery of
:class:`garnet.mesh_sn.MeshSNTransportSolver`. The ordinates have no axial
component, so a sweep leaves the horizontal faces out by itself. The axial
currents of those faces,

    J = w (phi_o - phi_n) + d (phi_o + phi_n),

w the two-point diffusion weight, d the drift that turns it into the closure's
current (zero for finite-difference diffusion), enter in three places: as a
leakage in the within-group operator, solved implicitly by its GMRES; in its
diffusion preconditioner; and in the CMFD, as the currents of these faces. The
CMFD balance is then the 2D/1D balance.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from .axial_diffusion import AxialDiffusionOperator
from .backend import asnumpy
from .capabilities import Unsupported
from .mesh_sn import MeshSNTransportSolver
from .sn import DEFAULT_N_POLAR, quadrature_2d
from .mesh_sn_transient import MeshSNEngine, TransientMeshSNSolver
from .sn_2d1d import AXIAL_ORDER, axial_cross_sections


class MeshSN2D1DSolver(MeshSNTransportSolver):
    """2D/1D k-eigenvalue solver on a 3-D :class:`~garnet.Mesh` or
    :class:`~garnet.MeshGrid` of whole layers of upright prisms
    (``Model.refine``, ``HexLattice.refine_mesh`` without ``axial=True``).

    Parameters as for :class:`~garnet.mesh_sn.MeshSNTransportSolver`
    (``n_polar`` the planar quadrature's; forward and isotropic only), and

    axial_solver : ``"diffusion"``, ``"sp3"``, ``"sp5"``, ``"sdp1"``, ``"sdp2"``.
    axial_discretization : ``"fd"`` (diffusion and sp3) or ``"nodal"``.
    axial_diffusion : ``"auto"``, ``"total"``, ``"outscatter"``, ``"material"``.
    axial_diffusion_limit : largest axial diffusion coefficient in cm, for columns
        of near-void (None: no limit), a number or an array, as in :class:`garnet.sn_2d1d.TriSN2D1DSolver`.
    axial_drift_positive : one-sided drift where it exceeds the face's conductance, as for the structured solver but on
        by default: pins on thin layers diverged without (HP-MR, nodal SP3, 20 layers). Same current of a face,
        spread otherwise over the corners of its cells: k within 1e-6 on a small core.
    axial_drift_relaxation, nodal_sweeps, nodal_transverse : as for
        :class:`~garnet.sn_2d1d.TriSN2D1DSolver`.

    The faces at the two axial ends are vacuum (Marshak) or reflective, one law
    per end; the side faces are vacuum or reflective.
    """

    planar = True

    def __init__(self, mesh, materials, material_map=None, *, axial_solver="diffusion",
                 axial_discretization="fd", axial_diffusion="auto",
                 axial_diffusion_limit=None,
                 axial_drift_relaxation="auto", axial_drift_positive=True, nodal_sweeps=3, nodal_transverse="quadratic",
                 **kw):
        if axial_solver not in AXIAL_ORDER:
            raise ValueError(f"axial_solver must be one of {tuple(AXIAL_ORDER)}")
        if axial_discretization not in ("fd", "nodal"):
            raise ValueError("axial_discretization must be 'fd' or 'nodal'")
        if axial_discretization == "fd" and axial_solver not in ("diffusion", "sp3"):
            raise ValueError(f"axial_solver={axial_solver!r} needs axial_discretization='nodal'")
        if axial_diffusion not in ("auto", "total", "outscatter", "material"):
            raise ValueError("axial_diffusion must be 'auto', 'total', 'outscatter' or 'material'")
        if nodal_transverse not in ("flux", "quadratic"):
            raise ValueError("nodal_transverse must be 'flux' or 'quadratic'")
        if axial_drift_relaxation != "auto" and not 0.0 < float(axial_drift_relaxation) <= 1.0:
            raise ValueError("axial_drift_relaxation must be 'auto' or in (0, 1]")
        if int(nodal_sweeps) < 1:
            raise ValueError("nodal_sweeps must be at least 1")
        if kw.get("adjoint"):
            raise ValueError("the 2D/1D solvers have no adjoint")
        if kw.pop("axial_corners", 1) != 1:
            raise ValueError("axial_corners does not apply to 2D/1D")
        self.axial_solver, self.axial_discretization = axial_solver, axial_discretization
        self.axial_diffusion, self.axial_diffusion_limit = axial_diffusion, axial_diffusion_limit
        self.axial_drift_relaxation = axial_drift_relaxation
        self.axial_drift_positive = bool(axial_drift_positive)
        self.nodal_sweeps, self.nodal_transverse = int(nodal_sweeps), nodal_transverse
        self.drifts = axial_discretization == "nodal" or axial_solver != "diffusion"
        if self.drifts and kw.get("outer_acceleration", "cmfd") != "cmfd":
            raise ValueError("this axial closure needs outer_acceleration='cmfd'")
        super().__init__(mesh, materials, material_map, axial_corners=1, **kw)

    # ---- hooks of the constructor ------------------------------------------------
    def _set_ordinates(self, n_polar, n_azi):
        if not self.is3d:
            raise ValueError("2D/1D needs a 3-D mesh")
        self.mu, self.eta, self.w = quadrature_2d(
            DEFAULT_N_POLAR if n_polar is None else n_polar, n_azi)
        self._omega = np.stack([self.mu, self.eta, np.zeros(self.mu.size)], axis=1)

    def _set_fields(self, materials, material_map, mix_material=None, mix_weight=None):
        super()._set_fields(materials, material_map, mix_material, mix_weight)
        self._cell_data = materials, material_map, mix_material, mix_weight

    def _clear(self):
        super()._clear()
        self._axial = None
        self._leakage = [None] * self.G

    def _build_links(self):
        """The 3-D links, and the horizontal faces by column and layer boundary:
        ``_rows`` (column, boundary) of the interior ones, ``_rise`` +1 where the
        neighbour is above, and the same of the end faces."""
        super()._build_links()
        layers, grid = self.layers, self.grid
        up = self._up = np.asarray(layers.up, np.int64)
        a, b = grid.face_owner[up], grid.face_neighbor[up]
        self._rows = layers.column[a], np.maximum(layers.layer[a], layers.layer[b])
        self._rise = np.where(layers.layer[b] > layers.layer[a], 1.0, -1.0)
        ends = self._ends = layers.ends
        owner = grid.boundary_owner[ends]
        self._end_rise = np.sign(layers.normal[layers.ni + ends, 2])
        self._end_rows = (layers.column[owner],
                          np.where(self._end_rise > 0, layers.n_layers, 0))
        self._columns = layers.cells.T                      # (columns, layers) -> cell
        self._side = np.ones(len(grid.face_owner), bool)
        self._side[up] = False
        self._end_law = []
        for sign in (-1.0, 1.0):
            laws = {str(grid.boundary_conditions[f]) for f in ends[self._end_rise == sign]}
            if len(laws) != 1:
                raise ValueError("2D/1D takes one boundary law per axial end")
            self._end_law.append(laws.pop())

    def _lateral_faces(self):
        return self._side

    def shifted(self, theta):
        """The time term belongs to the planes: the axial law stays the steady one."""
        axial = self._axial_data()
        out = super().shifted(theta)
        out._axial, out._leakage = axial, self._leakage
        return out

    # ---- the axial operator --------------------------------------------------------
    def _axial_data(self):
        """The columns' two-point diffusion operator, the closure's own solver
        and the drift of every horizontal face, for the present cross sections."""
        if self._axial is not None:
            return self._axial
        materials, cells, mix, weight = self._cell_data
        G, cols, heights = self.G, self._columns, self.layers.height
        order = AXIAL_ORDER[self.axial_solver]
        st = np.stack([self.st[g].reshape(-1)[cols] for g in range(G)])
        _, D, sigma_l = axial_cross_sections(
            materials, st, self.axial_diffusion, order, self.grid, np.asarray(cells),
            mix, weight, cols, self.axial_diffusion_limit)
        bc = tuple(self._end_law)
        operator = AxialDiffusionOperator(D, 0.0, heights, bc)
        closure = None
        if self.axial_discretization == "nodal":
            from .axial_nodal import AxialNodalSolver

            def col(x):
                return None if x is None else np.asarray(x).reshape(-1)[cols]
            closure = AxialNodalSolver(
                D, np.stack([col(self.st[g] - self.ss_self[g]) for g in range(G)]), heights, bc,
                nsf=np.stack([col(x) for x in self.nsf]), chi=np.stack([col(x) for x in self.chi]),
                scatter=[[None if gf == gt else col(self.scatter[gf][gt]) for gt in range(G)]
                         for gf in range(G)],
                closure=self.axial_solver, sigma_l=sigma_l, xp=self.xp)
        elif order:
            from .axial_sp3 import AxialSP3Operator
            closure = AxialSP3Operator(D, sigma_l[2], sigma_l[3], heights, bc)
        grid = self.grid
        c, i = self._rows
        inner = operator.face_conductance[:, c, i - 1] * grid.face_measure[self._up]
        low, high = operator.boundary_conductance
        c = self._end_rows[0]
        ends = (np.where(self._end_rise > 0, high[:, c], low[:, c])
                * grid.boundary_measure[self._ends])
        self._axial = [operator, closure, inner, ends, np.zeros_like(inner), np.zeros_like(ends)]
        # both without the one-sided faces of _renew_drift
        self._conductance, self._two_sided = inner, np.zeros_like(inner)
        return self._axial

    def _leakage_matrix(self, g):
        """Axial leakage per volume of the points' flux of group g."""
        if self._leakage[g] is None:
            _, _, inner, ends, drift, end_drift = self._axial_data()
            grid, n = self.grid, self.home.size
            # the links of the horizontal faces: each a column of points
            place = np.full(len(grid.face_owner), -1)
            place[self._up] = np.arange(self._up.size)
            link = np.flatnonzero(place[self.up_face] >= 0)
            f = place[self.up_face[link]]
            share = np.abs(self.up_v[link, 2]) / grid.face_measure[self._up[f]]
            a, b = self.point[self.up_a[link]], self.point[self.up_b[link]]
            out = (inner[g] + drift[g])[f] * share
            inc = (drift[g] - inner[g])[f] * share
            place = np.full(len(grid.boundary_owner), -1)
            place[self._ends] = np.arange(self._ends.size)
            link = np.flatnonzero(place[self.bd_face] >= 0)
            f = place[self.bd_face[link]]
            share = np.abs(self.bd_v[link, 2]) / grid.boundary_measure[self._ends[f]]
            c = self.point[self.bd_a[link]]
            L = sp.csr_matrix(
                (np.concatenate([out, inc, -out, -inc, (ends[g] + end_drift[g])[f] * share]),
                 (np.concatenate([a, a, b, b, c]), np.concatenate([a, b, a, b, c]))), shape=(n, n))
            self._leakage[g] = sp.diags(1.0 / self.point_volume) @ L
        return self._leakage[g]

    def _within(self, g, x):
        if isinstance(x, np.ndarray):
            return super()._within(g, x) - self._leakage_matrix(g) @ x
        return super()._within(g, x) - self._leakage_of(g, x, self.xp)

    def _axial_links(self):
        """The links across horizontal faces and the axial ends: (face among ``_up``, share of it,
        point a, point b) and (end, share, point)."""
        grid = self.grid
        place = np.full(len(grid.face_owner), -1)
        place[self._up] = np.arange(self._up.size)
        link = np.flatnonzero(place[self.up_face] >= 0)
        f = place[self.up_face[link]]
        inner = (f, np.abs(self.up_v[link, 2]) / grid.face_measure[self._up[f]],
                 self.point[self.up_a[link]], self.point[self.up_b[link]])
        place = np.full(len(grid.boundary_owner), -1)
        place[self._ends] = np.arange(self._ends.size)
        link = np.flatnonzero(place[self.bd_face] >= 0)
        f = place[self.bd_face[link]]
        return inner, (f, np.abs(self.bd_v[link, 2]) / grid.boundary_measure[self._ends[f]],
                       self.point[self.bd_a[link]])

    def _leakage_of(self, g, x, xp):
        """:meth:`_leakage_matrix` times ``x`` on ``xp``, without the matrix: assembled for every
        group in every outer, it was most of the host's work there."""
        from ._cmfd_2d1d import _scatter_add
        maps = self._maps(xp)
        if not hasattr(maps, "axial"):
            maps.axial = [[xp.asarray(v) for v in part] for part in self._axial_links()]
        (f, share, a, b), (e, end_share, c) = maps.axial
        _, _, inner, ends, drift, end_drift = self._axial_data()
        key = "leakage", g
        kept = self._on_device.get(key)
        if kept is None or kept[0] is not drift or kept[1] is not end_drift:
            kept = drift, end_drift, [xp.asarray(v) for v in (
                inner[g] + drift[g], drift[g] - inner[g], ends[g] + end_drift[g])]
            self._on_device[key] = kept
        out, inc, end = kept[2]
        flow = share * (out[f] * x[a] + inc[f] * x[b])
        y = xp.zeros_like(x)
        _scatter_add(xp, y, a, flow)
        _scatter_add(xp, y, b, -flow)
        _scatter_add(xp, y, c, end[e] * end_share * x[c])
        return y / maps.point_volume

    # ---- diffusion operators ---------------------------------------------------------
    def _diffusion_weight(self, g, thick=False):
        weight = super()._diffusion_weight(g, thick)
        weight[self._up] = self._axial_data()[2][g]
        return weight

    def _vacuum_weight(self, g):
        weight = super()._vacuum_weight(g)
        weight[self._ends] = self._axial_data()[3][g]
        return weight

    # ---- outer iteration ---------------------------------------------------------------
    def _start(self):
        """The diffusion eigenpair on the CMFD cells: a flat flux would hand the
        first sweeps the huge leakage of a vacuum end."""
        ones = np.ones(self.N)
        still = np.zeros(len(self.grid.face_owner))
        self._k_seen, self._relax = [], 1.0
        if self.axial_drift_relaxation != "auto":
            self._relax = float(self.axial_drift_relaxation)
        self._turns = 0
        phi, k, ok = self._cmfd([ones] * self.G,
                                [(still, self._vacuum_weight(g)) for g in range(self.G)],
                                1.0, list(range(self.G)))
        if not ok:
            return super()._start()
        return [np.asarray(p, float)[self.home] for p in phi], float(k)

    def _finish_currents(self, average, currents, k):
        """The axial currents of the swept cell fluxes, with the drift renewed."""
        data = self._axial_data()
        inner, ends = data[2:4]
        if self.drifts:
            self._renew_drift(average, currents, k)
        drift, end_drift = data[4:]
        grid = self.grid
        a, b = grid.face_owner[self._up], grid.face_neighbor[self._up]
        c = grid.boundary_owner[self._ends]
        for g, p in enumerate(average):
            J, Jb = currents[g]
            J[self._up] = inner[g] * (p[a] - p[b]) + drift[g] * (p[a] + p[b])
            Jb[self._ends] = (ends[g] + end_drift[g]) * p[c]

    def region_partial_currents(self, result, region_map):
        """As :meth:`MeshSNTransportSolver.region_partial_currents`; the boundary of a region includes the two
        axial ends, whose current is the axial solver's (a net one: it counts as outgoing)."""
        interfaces, boundaries = super().region_partial_currents(result, region_map)
        regions, data = np.asarray(region_map).reshape(-1), self._axial_data()
        c = self.grid.boundary_owner[self._ends]
        for g in range(self.G):
            J = (data[3][g] + data[5][g]) * np.asarray(result.flux[g]).reshape(-1)[c]
            total = np.bincount(regions[c], weights=J)
            for r in np.unique(regions[c]):
                boundaries.setdefault(int(r), np.zeros((self.G, 2)))[g, 0] += total[r]
        return interfaces, boundaries

    def _renew_drift(self, average, currents, k):
        operator, closure, inner, ends, *old = data = self._axial_data()
        grid, cols = self.grid, self._columns
        flux = np.stack([p[cols] for p in average])
        if self.axial_discretization == "nodal":
            # the nodal problem's own node averages go with its currents (as
            # TriSN2D1DSolver._nodal_drifts)
            side, a, b = self._side, grid.face_owner, grid.face_neighbor
            edge = np.ones(len(grid.boundary_owner), bool)
            edge[self._ends] = False
            leak = np.stack([
                (np.bincount(a[side], weights=J[side], minlength=self.N)
                 - np.bincount(b[side], weights=J[side], minlength=self.N)
                 + np.bincount(grid.boundary_owner[edge], weights=Jb[edge], minlength=self.N))
                / grid.cell_volume for J, Jb in currents])
            J = asnumpy(closure.currents(flux, k, leak[:, cols], self.nodal_sweeps,
                                         tl_shape=self.nodal_transverse))
            flux = asnumpy(closure.average)
        else:
            J = closure.currents(flux)
        self._k_seen.append(k)
        if self.axial_drift_relaxation == "auto" and self._relax == 1.0 and len(self._k_seen) > 2:
            # the lagged drift may alternate in void columns or thick layers
            x, y, z = self._k_seen[-3:]
            turning = (z - y) * (y - x) < 0.0 and abs(z - y) > abs(y - x) / 3.0
            self._turns = self._turns + 1 if turning else 0
            if self._turns >= 2:
                self._relax = 0.65
        excess = J - operator.currents(flux)
        c, i = self._rows
        tiny = 1e-300

        def per(current, total):
            # no drift where the node averages give none (zero or negative: divided by 1e-300 until
            # 2027-01-02, and the next outer overflowed), as garnet.axial_nodal.drift_bands
            return np.divide(current, total, out=np.zeros_like(total), where=total > tiny)
        new = per(excess[:, c, i] * self._rise * grid.face_measure[self._up], flux[:, c, i - 1] + flux[:, c, i])
        c, i = self._end_rows
        end = flux[:, c, np.where(i > 0, i - 1, 0)]
        new_end = per(excess[:, c, i] * self._end_rise * grid.boundary_measure[self._ends], end)
        relax = self._relax if len(self._k_seen) > 1 else 1.0
        # relaxed in the two-sided form: a one-sided face's entry is not its drift (mixing with that one ended
        # at another solution, k off by 3e-7 on a small core; 2027-01-02)
        drift, weight = self._two_sided + relax * (new - self._two_sided), self._conductance
        self._two_sided = drift
        # a drift above the conductance leaves the coupling to one of the two cells with the wrong sign, and the
        # iteration may diverge (pin-resolved HP-MR, nodal SP3, 20 layers; 2027-01-02): such a face takes the
        # one-sided form of the same current, as in garnet.axial_nodal.drift_bands
        if not self.axial_drift_positive:
            data[4], data[5] = drift, old[1] + relax * (new_end - old[1])
            self._leakage = [None] * self.G
            return
        c, i = self._rows
        below, above = flux[:, c, i - 1], flux[:, c, i]
        here, there = np.where(self._rise > 0, below, above), np.where(self._rise > 0, above, below)
        current = (weight + drift) * here - (weight - drift) * there
        out, back = (drift > weight) & (here > tiny), (drift < -weight) & (there > tiny)
        half = 0.5 * np.where(out, current / np.where(out, here, 1.0), np.where(back, -current / np.where(back, there, 1.0), 0.0))
        data[2] = np.where(out | back, half, weight)
        data[4] = np.where(out, half, np.where(back, -half, drift))
        data[5] = old[1] + relax * (new_end - old[1])
        self._leakage = [None] * self.G


class MeshSN2D1DEngine(MeshSNEngine):
    """The transient driver's calls, with the axial leakage where the source of a
    given flux is assembled outside the steady solver."""

    def __init__(self, steady):
        if steady.drifts:
            raise Unsupported("the 2D/1D transient on a mesh takes the finite-difference "
                              "diffusion closure only (axial='diffusion', "
                              "axial_discretization='fd')")
        super().__init__(steady)

    def _start(self, result, solver):
        self._seed = solver.point_flux
        return super()._start(result, solver)

    def t_local_source(self, g, content):
        """Minus the axial leakage of a flux, as contents: what the stepper adds
        to the emission where the materials jump."""
        return self._minus_leakage(g, content)

    def _minus_leakage(self, g, content):
        return self.xp.asarray(-(self.steady._leakage_matrix(g) @ self.density(content))
                               * self.part)

    def t_seed_psi(self, g, src, state):
        leak = self._minus_leakage(g, self._seed[g] * self.part)
        return super().t_seed_psi(g, self.xp.asarray(src).reshape(-1) + leak, state)


class TransientMeshSN2D1DSolver(TransientMeshSNSolver):
    """:class:`~garnet.mesh_sn_transient.TransientMeshSNSolver` with
    :class:`MeshSN2D1DSolver`: the time term in the planar transport equation,
    the axial law the steady one, as :mod:`garnet.sn2d1d_stepper`.
    Finite-difference axial diffusion only."""

    _capability_method = "sn-2d1d"
    _steady_cls, _mesh_engine_cls = MeshSN2D1DSolver, MeshSN2D1DEngine
