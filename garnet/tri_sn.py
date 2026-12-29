"""Discrete-ordinates (S_N) transport on the body-fitted triangular mesh.

The triangular counterpart of ``garnet.sn`` (2D Cartesian S_N), so discrete-
ordinates transport -- and the hybrid S_N/diffusion drum treatment -- run on the
actual HP-MR hex/triangular core, not a Cartesian stand-in.

The mesh is the same structured equilateral-triangle lattice the diffusion/SP3
solvers use (:class:`garnet.tri.TriGrid`): cells stored on (nrows, ncols, 2) with
the last index the down/up triangle of each rhombus, every interior cell coupled
to three neighbours at fixed offsets. That structure is what makes S_N tractable
here. Two sweep engines share identical algebra (``engine=``):

* ``"lu"`` (CPU default): per ordinate, the sparse streaming+collision
  operator L_Omega = Omega.grad + Sigma_t is assembled once and LU-factorized;
  a "sweep" is a triangular solve. scipy-bound, CPU only; the only engine that
  supports the periodic torus and the hybrid iface coupling.
* ``"levels"`` (default on GPU via ``device=``; also slightly faster on CPU
  for large meshes): a level-scheduled wavefront. For vacuum bc the upwind
  dependency graph is a DAG (Omega . centroid strictly increases along every
  dependency edge), so cells sort into topological levels; a sweep is
  max-level sequential steps, each one batched gather/scatter update over
  *all* ordinates at once (plus batched per-cell 3x3 corner-block inverses
  for SCB) on the numpy/cupy array backend -- the GPU-friendly shape, and
  machine-precision identical to the LU engine. (cupy path untested: no GPU
  on the dev machine.)

Either way the within-group scattering fixed
point is collapsed by the same acceleration menu as the Cartesian solver
(``acceleration=``: "dsa" default, "dsa-gmres", "gmres", "si" -- see
``garnet.sn``), with the DSA error solve a triangular finite-volume diffusion
operator matching ``TriGroupOperator`` (harmonic face D = 1/(3 Sigma_t),
4D/h^2 coupling, Marshak-vacuum Robin on faces to excised/off-mesh cells --
the *error* equation has zero incoming there -- and periodic wrap on the
torus), one lazy sparse LU per group. All of it sits inside a fission power
iteration.

Upwind (step) differencing keeps every angular flux non-negative -- robust
through the near-black B4C drums where diamond differencing would ring -- at the
cost of being first-order in space (more numerically diffusive than the diamond
scheme of ``garnet.sn``). The equilateral triangle has edge length h, area
sqrt(3)/4 h^2, and the six (type, edge) outward normals below.

Boundaries: ``vacuum`` (the HP-MR core surface; incoming flux zero on edges
facing an excised/void cell or off-mesh) and ``periodic`` (wrap the lattice to a
torus -- an infinite medium whose flat-flux k is exactly k_inf, used to validate
the operator). CPU/numpy reference, not the GPU path.
"""

from __future__ import annotations

import os
import time
from typing import NamedTuple

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import LinearOperator, factorized, gmres, splu

from . import kernels
from ._coarse_cmfd import CoarseGroupFactor, CoarseOuterMixer
from ._eigen_driver import (EigenDriver, EigenEngine, InnerTolerance, SourceAnderson,
                            StoppingTest, coarse_tolerance)
from .backend import asnumpy, get_backend, resolve_device
from .capabilities import Unsupported, refuse
from .materials import Material
from .sn import (DEFAULT_N_POLAR, DEFAULT_N_POLAR_PRISMS, SNResult, _anderson,
                 _cmfd_power, quadrature_2d, quadrature_3d)
from .solver import Fields
from .stencil import face_alpha, harmonic_mean
from .tri import TriGrid

_SQRT3_2 = np.sqrt(3.0) / 2.0

# (source type, neighbour rhombus offset di, dj, neighbour type, outward normal).
# Down triangle (t=0): hypotenuse->up(i,j), bottom->up(i-1,j), left->up(i,j-1).
# Up   triangle (t=1): hypotenuse->down(i,j), top->down(i+1,j), right->down(i,j+1).
_EDGES = [
    (0, 0, 0, 1, (_SQRT3_2, 0.5)),
    (0, -1, 0, 1, (0.0, -1.0)),
    (0, 0, -1, 1, (-_SQRT3_2, 0.5)),
    (1, 0, 0, 0, (-_SQRT3_2, -0.5)),
    (1, 1, 0, 0, (0.0, 1.0)),
    (1, 0, 1, 0, (_SQRT3_2, -0.5)),
]


class _StepLevel(NamedTuple):
    cell_indices: object
    angular_indices: object
    upwind_indices: object
    inflow_weights: object


class _CornerLevel(NamedTuple):
    cell_indices: object
    angular_cell_indices: object
    angular_indices: object
    upwind_indices: object
    inflow_weights: object


class _StepWork(NamedTuple):
    gathered_inflow: object
    incoming_sum: object
    cell_source: object


class _CornerWork(NamedTuple):
    gathered_inflow: object
    corner_rhs: object
    cell_source: object
    interface_source: object
    matrix_products: object
    corner_flux: object


class _LazyBufs(dict):
    """Sweep buffers; the levels engine's ("IF", "work") are created by the
    solver's lazy table builder on first access (see ``_setup_levels``)."""

    ensure = None

    def __missing__(self, key):
        if key in ("IF", "work") and self.ensure is not None:
            self.ensure()
            if dict.__contains__(self, key):
                return dict.__getitem__(self, key)
        raise KeyError(key)


def _topological_sweep_levels(dependency_sources, dependency_targets, active_cells,
                              keys=None):
    """Kahn levels for each direction's acyclic upwind dependency graph.

    A cell is ready after all its upstream cells have been evaluated. Cells
    in the same level have no dependencies on one another and can run in parallel.
    ``keys`` (optional, one hashable per direction): directions with equal
    keys have identical dependency graphs (e.g. the same signs of Omega.n on
    every face orientation); their levels are computed once and copied.
    """
    directions = len(dependency_sources)
    cells = active_cells.size
    level_by_direction = np.full((directions, cells), -1, np.int64)
    active_count = int(active_cells.sum())
    first = {}
    for direction in range(directions):
        if keys is not None:
            if keys[direction] in first:
                level_by_direction[direction] = level_by_direction[first[keys[direction]]]
                continue
            first[keys[direction]] = direction
        sources = (np.concatenate(dependency_sources[direction])
                   if dependency_sources[direction] else np.zeros(0, np.int64))
        targets = (np.concatenate(dependency_targets[direction])
                   if dependency_targets[direction] else np.zeros(0, np.int64))
        incoming_count = np.zeros(cells, np.int64)
        np.add.at(incoming_count, targets, 1)
        order = np.argsort(sources, kind="stable")
        sorted_sources, sorted_targets = sources[order], targets[order]
        row_offsets = np.searchsorted(sorted_sources, np.arange(cells + 1))
        ready = active_cells & (incoming_count == 0)
        completed = level = 0
        while completed < active_count:
            ready_cells = np.where(ready)[0]
            if ready_cells.size == 0:
                raise RuntimeError("sweep dependency cycle (unexpected for vacuum bc)")
            level_by_direction[direction, ready_cells] = level
            completed += ready_cells.size
            ready[ready_cells] = False
            counts = row_offsets[ready_cells + 1] - row_offsets[ready_cells]
            edge_count = int(counts.sum())
            if edge_count:
                starts = np.repeat(row_offsets[ready_cells], counts)
                offsets = np.arange(edge_count) - np.repeat(
                    np.concatenate(([0], np.cumsum(counts)[:-1])), counts)
                downstream = sorted_targets[starts + offsets]
                np.subtract.at(incoming_count, downstream, 1)
                newly_ready = downstream[incoming_count[downstream] == 0]
                ready[newly_ready[level_by_direction[direction, newly_ready] < 0]] = True
            level += 1
    return level_by_direction


#: Largest input of one corner-sum reduction. CuPy's CUB segmented
#: reduction (cupy 13.6) addresses its input with 32-bit offsets and faults
#: (CUDA_ERROR_ILLEGAL_ADDRESS) beyond 2**31 elements -- 3.5 M SCB cells x
#: 256 directions x 3 corners, e.g. Takeda at n = 10, dz = 0.25 cm.
_REDUCE_LIMIT = 2**31 - 1


def _corner_sum(xp, psi, M, K, nc, out):
    """out[m, k] = sum_c psi[m, k, c], in direction chunks of at most
    ``_REDUCE_LIMIT`` input elements (one call when it fits)."""
    p3 = psi.reshape(M, K, nc)
    step = max(1, _REDUCE_LIMIT // max(1, K * nc))
    for a in range(0, M, step):
        xp.sum(p3[a:a + step], axis=2, out=out[a:a + step])
    return out


def _inv3(A, xp):
    """Batched inverse of 3x3 matrices (..., 3, 3) in closed form (adjugate over
    determinant): a few elementwise kernels on any backend."""
    a, b, c = A[..., 0, 0], A[..., 0, 1], A[..., 0, 2]
    d, e, f = A[..., 1, 0], A[..., 1, 1], A[..., 1, 2]
    g, h, i = A[..., 2, 0], A[..., 2, 1], A[..., 2, 2]
    c00, c01, c02 = e * i - f * h, f * g - d * i, d * h - e * g
    det = a * c00 + b * c01 + c * c02
    out = xp.empty_like(A)
    out[..., 0, 0], out[..., 0, 1], out[..., 0, 2] = c00, c * h - b * i, b * f - c * e
    out[..., 1, 0], out[..., 1, 1], out[..., 1, 2] = c01, a * i - c * g, c * d - a * f
    out[..., 2, 0], out[..., 2, 1], out[..., 2, 2] = c02, b * g - a * h, a * e - b * d
    out /= det[..., None, None]
    return out


def _check_user_quadrature(q):
    """Validate a user 3-D ordinate set (see ``quadrature``)."""
    mu, eta, xi, w = (np.asarray(a, dtype=float).reshape(-1) for a in q)
    if not (mu.size == eta.size == xi.size == w.size) or mu.size < 2:
        raise ValueError("quadrature needs equal-length mu, eta, xi, w")
    if np.max(np.abs(mu * mu + eta * eta + xi * xi - 1.0)) > 1e-10:
        raise ValueError("quadrature directions must be unit vectors")
    if np.any(w <= 0.0):
        raise ValueError("quadrature weights must be positive")
    if np.any(np.abs(xi) < 1e-12):
        raise ValueError("quadrature directions with xi = 0 do not stream axially")
    pts = np.round(np.stack([mu, eta, xi], 1), 12)
    neg = {tuple(p) for p in np.round(-np.stack([mu, eta, xi], 1), 12)}
    if any(tuple(p) not in neg for p in pts):
        raise ValueError("quadrature must be closed under Omega -> -Omega")
    return mu, eta, xi, w / w.sum()


class _TriSNEngine(EigenEngine):
    """:class:`TriSNTransportSolver` under the shared outer iteration, and the
    parts of it that 2D/1D shares. ``p`` holds the cell data and the corner
    state (2D/1D: the stacked planes).

    The state is the cell fluxes ``phi`` (host, flat), with the higher moments
    ``mom`` (cell form, P_L) or the corner fluxes and moments, which ``p``
    keeps and which follow the cell fluxes. Nothing is scaled: an accepted
    CMFD sets the scale of flux and source together (``measure`` None), and
    after the other outers the source alone has mean one."""

    def __init__(self, solver, planar, phi):
        s, p = solver, planar
        self.solver, self.p, self.groups = s, p, range(s.G)
        self.nsf, self.chi, self.ss = (
            [x[g].reshape(-1) for g in self.groups] for x in (p.nsf, p.chi, p.ss_self))
        self.scatter = [[None if x is None else x.reshape(-1) for x in row] for row in p.scatter]
        self.phi = self.before = phi
        self.corner = getattr(p, "_corner", False)
        self.aniso = p._aniso and not self.corner
        self.mom = [np.zeros((len(p._mom_l), p.N)) for _ in self.groups] if self.aniso else None
        if self.corner:
            p._corner_start(phi)
        self.mixer = None

    def integral(self, field):
        return field.sum()

    def source(self):
        return sum(self.nsf[g] * self.phi[g] for g in self.groups)

    def external(self, g, phi, extra=None):
        """Source of group g without its own scattering."""
        q = self.chi[g] * self.fission
        if extra is not None:
            q = q + extra
        for gf in self.groups:
            if gf != g and self.scatter[gf][g] is not None:
                q = q + self.scatter[gf][g] * phi[gf]
        return q

    def begin(self, source, k):
        """What the outer starts from; the fluxes become lists to update
        group by group (Gauss-Seidel)."""
        self.k, self.fission = k, source / k
        self.before, self.phi = self.phi, list(self.phi)
        if self.aniso:
            self.mom = list(self.mom)

    def begin_corners(self):
        self.corners_before = list(self.p._cphi)
        self.corner_fission = self.p._corner_fission(self.fission, self.nsf)

    def follow(self, new, old):
        """The higher moments follow the scalar flux, cell by cell."""
        for g in self.groups if self.aniso else ():
            a, b = asnumpy(new[g]), asnumpy(old[g])
            ratio = np.divide(a, b, out=np.ones_like(b), where=np.abs(b) > 1e-300)
            self.mom[g] = self.mom[g] * ratio[None, :]

    def change(self, factor):
        """Largest change of a group flux over the largest flux of the group,
        of the cells and of the corners."""
        pairs = [(np, self.phi, self.before)]
        if self.corner:
            self.p._corner_follow([asnumpy(x) for x in self.phi])
            pairs.append((self.p._cxp, self.p._cphi, self.corners_before))
        return max(float(xp.max(xp.abs(a - b))) / max(float(xp.max(xp.abs(a))), 1e-30)
                   for xp, new, old in pairs for a, b in zip(new, old))

    def mix_coarse(self, source, error):
        if self.mixer is None:
            return source
        if self.corner:
            self.phi = self.p._corner_mix(self.mixer, self.corners_before, error)
            return self.source()
        raw = [asnumpy(x) for x in self.phi]
        self.phi, source = self.mixer(self.before, raw, error)
        self.follow(self.phi, raw)
        return source

    def coarse_rejected(self):
        if self.mixer is not None:
            self.mixer.reset()


class _TriSNSolveEngine(_TriSNEngine):
    """The steady solve of :class:`TriSNTransportSolver`."""

    def __init__(self, solver, phi, drift):
        super().__init__(solver, solver, phi)
        s = solver
        self.drift, self.active = drift, float(s._act_flat.sum())
        self.has_coarse = s.outer_acceleration == "cmfd"
        # thermal to fast for the adjoint (transposed transfers)
        self.order = list(self.groups)[::-1] if s.adjoint else list(self.groups)
        # accepted outers are mixed when their CMFD leaves a shape inside its
        # cells: the coarse one, and on corner fluxes any
        self.blocks = s.cmfd_steady_blocks > 1 or s.cmfd_coarsening_z > 1
        if self.has_coarse and self.corner:
            self.mixer = s._corner_mixer(self.nsf)
        elif self.has_coarse and self.blocks:
            self.mixer = CoarseOuterMixer(self.nsf)

    def sweep(self, source, k, tol):
        s, t0 = self.solver, time.perf_counter()
        self.begin(source, k)
        self.measure = self.active
        extra = [None] * s.G
        if self.drift is not None:
            extra = [np.asarray(asnumpy(x), dtype=float).reshape(-1) if np.ndim(x) else None
                     for x in self.drift(self.fission)]
        if self.corner:
            self.begin_corners()
        for g in self.order:
            if self.corner:
                more = None if extra[g] is None else s._corner_fission(extra[g], self.nsf)
                self.phi[g] = s._solve_group_corner(g, self.corner_fission, self.chi,
                                                    self.scatter, tol, more)
                continue
            q = self.external(g, self.phi, extra[g])
            if self.aniso:
                S = s._moment_source(g, self.mom, exclude_self=True)
                self.phi[g], self.mom[g] = s._solve_group_aniso(
                    g, q, S, self.phi[g], self.mom[g], tol)
            else:
                self.phi[g] = s._solve_group(g, q, self.phi[g], tol)
        s._sync()
        s.t_groups += time.perf_counter() - t0
        return self.source()

    def currents(self, g):
        """One more sweep at the group's converged source: a flux and face
        currents in balance."""
        s = self.solver
        src = self.ss[g] * self.phi[g] + self.external(g, self.phi)
        ang = ()
        if self.aniso:
            ang = (s._expand(s._moment_source(g, self.mom, exclude_self=False)),)
        if s.is3d:
            sweep = s._sweep_currents_scb_3d if s.scheme == "scb" else s._sweep_currents_3d
        else:
            sweep = s._sweep_currents_aniso if self.aniso else s._sweep_currents
        return sweep(g, src, *ang)[:2]

    def coarse(self, k, error):
        s, t0 = self.solver, time.perf_counter()
        wielandt = s.cmfd_eigen == "wielandt"
        if self.corner:
            swept, operators = s._corner_currents(self.corner_fission, self.chi, self.scatter)
        else:
            swept, operators = map(list, zip(*(self.currents(g) for g in self.groups)))
        if not self.blocks:
            matrix = (s._wielandt_cmfd().matrix if wielandt
                      else s._cmfd_factor_3d if s.is3d else s._cmfd_factor)
            operators = [matrix(g, swept[g], operators[g]) for g in self.groups]
        s._sync()
        t1 = time.perf_counter()
        if self.blocks:
            phi, k, ok = s._coarse_cmfd().update(swept, operators, self.k,
                                                 coarse_tolerance(error), s.cmfd_shift)
        elif wielandt:
            guess = [asnumpy(x) for x in swept]
            for retry, shift in enumerate((s.cmfd_shift, 10.0 * s.cmfd_shift)):
                s.cmfd_retries += retry
                phi, k, ok, _ = s._wielandt_cmfd().eigensolve(
                    operators, guess, self.k, coarse_tolerance(error), shift)
                if ok:
                    break
        else:
            phi, k, ok = _cmfd_power(operators, self.nsf, self.chi, self.scatter, swept, self.k,
                                     xp=s.xp, group_order=self.order)
        s.t_power += time.perf_counter() - t1
        s.t_cmfd += time.perf_counter() - t0
        if not ok:
            return None
        self.follow(phi, swept)
        self.phi, self.measure = list(phi), None
        return self.source(), k


class TriSNTransportSolver:
    """S_N transport k-eigenvalue solver on a triangular mesh.

    Parameters
    ----------
    grid          : TriGrid (2D; shape (nrows, ncols, 2)).
    materials     : a Material or list indexed by material_map.
    material_map  : int array of shape grid.shape; omit for a homogeneous medium.
    active        : optional bool mask of in-core cells (shape grid.shape). Cells
                    outside it are excised; active cells facing them see the
                    ``bc`` boundary law. Defaults to all-active.
    n_polar, n_azi: product-quadrature sizes (n_azi a multiple of 4). n_polar
                    counts the polar levels per hemisphere in 2-D and on
                    prisms (default 3 in 2-D, 2 on prisms). A prism sweeps
                    both hemispheres: 2 * n_polar * n_azi ordinates. Until
                    2026-12-28 it counted the full sphere on prisms.
    axial_corners : SCB on prisms only. 2 (default): each prism is split into
                    six corner sub-prisms, three in-plane corners times a lower
                    and an upper half, the halves coupled through an internal
                    mid-height face carrying their average -- corner balance in
                    z as in-plane, second order in z. 1: three corner
                    sub-prisms spanning the full height, axial caps upwinded
                    (step in z, first order; the scheme before 2026-11-22).
    cmfd_reuse    : 3-D CMFD with the LU solver: 0 (default) refactorizes every
                    group's drift matrix at every outer. n > 0 keeps each
                    group's last factorization as the preconditioner of a GMRES
                    solve on the new matrix (started from the old LU's
                    solution) and refactorizes only when a solve needs more than
                    n iterations or fails. The drift correction settles as the
                    outers converge, so the stale LU becomes nearly exact: at
                    1e5 cells a 3-D LU costs ~30 s per group, a GMRES iteration
                    one LU solve (~0.1 s).
    sweep         : levels engine only: "levels" (default) runs each
                    dependency level as a chain of batched kernels from per-
                    (direction, cell) tables; "fused" runs one CUDA thread
                    block per direction over its levels, building and solving
                    each cell's step or SCB block in registers
                    (:mod:`garnet._fused_sweep`); same algebra, same buffers.
    cmfd_eigen    : CMFD eigensolve. "power" (default): Anderson-accelerated
                    power iteration (``_cmfd_power``) on host-assembled drift
                    matrices, converged to 1e-9 every outer. "wielandt": the
                    device-assembled, Wielandt-shifted multigroup solve of
                    :mod:`garnet._cmfd_2d1d` (shift k_s = k (1 + cmfd_shift),
                    one AMG V-cycle per group when pyamg is present, a CMFD
                    tolerance tied to the outer residual, a failed solve
                    retried with a 10 times larger shift).
    cmfd_shift, cmfd_precond ("auto", "amg", "lu"), cmfd_options : see
                    ``cmfd_eigen="wielandt"``.
    cmfd_coarsening : "auto" (default) or b: the CMFD on blocks of b x b rhombi
                    (2 b^2 triangles, partial at the footprint edge) instead
                    of one CMFD cell per transport cell. Steady: the
                    eigenvalue CMFD (:class:`garnet._coarse_cmfd.CoarseMeshCMFD`:
                    flux-weighted restriction, area-averaged face currents,
                    drift-corrected coarse operator, flux-ratio prolongation;
                    same fixed point), solved by its own Wielandt-shifted
                    eigensolve whatever ``cmfd_eigen`` says (the coarse class
                    has no power iteration; until 2026-12-27 b > 1 with
                    ``cmfd_eigen="power"`` raised a ValueError); needs
                    ``outer_acceleration="cmfd"``, forward only. Transient:
                    the step CMFD on the same blocks (:meth:`t_cmfd_coarse`;
                    the former ``cmfd_aggregate``, 2-D only until
                    2026-12-27; on prisms not split by material).
                    "auto" coarsens the steady CMFD only (the step keeps one
                    cell per triangle: blocks cost it sweeps), with the
                    smallest b = 1, 2, 4, 8, 16 that leaves at most
                    :data:`garnet._coarse_cmfd.HOST_MAX_CELLS` coarse cells
                    and at least 100 blocks per layer;
                    :attr:`cmfd_steady_blocks` is the b in use. It keeps 1
                    for an adjoint, a periodic lattice, or when
                    ``cmfd_eigen``, ``cmfd_solver`` or ``cmfd_reuse`` asks for
                    a per-triangle solver. Until 2026-12-28 the default was 1.
    cmfd_coarsening_z : prisms: layers per coarse CMFD cell (default 1).
    cmfd_aggregate : deprecated (DeprecationWarning): the transient step's
                    block size alone, as before 2026-12-27 -- the steady CMFD
                    stays per triangle (``cmfd_steady_coarse`` False). Use
                    ``cmfd_coarsening`` to coarsen both.
    cmfd_split_material : transient coarse step: also split the blocks by
                    material (as OpenSN; default False: blocks may mix
                    materials, the flux weighting keeps the fixed point).
    cmfd_two_level : transient: the per-triangle step CMFD solved by GMRES
                    preconditioned by a two-grid cycle on b x b rhombus blocks
                    (on prisms those of each layer apart); 0: the per-group LU
                    block preconditioner. "auto" (default): 0 in 2-D and up
                    to :data:`garnet._coarse_cmfd.HOST_MAX_CELLS` prisms, else
                    the smallest b whose coupled coarse system (blocks x
                    groups) has at most that many unknowns. Same step equations either way. Until
                    2026-12-28 the default was 0.
    cmfd_coarse_backend : "auto" (host up to
                    :data:`garnet._coarse_cmfd.HOST_MAX_CELLS` coarse
                    cells, else the device), "host" or "device".
    level_cache   : SCB on prisms, levels engine: keep every group's corner-block
                    inverses ("all", default) or only the group being swept
                    ("group"; one table refilled in place on a group switch, so
                    captured CUDA graphs stay valid). The tables hold nc^2
                    values per (ordinate, prism): 36 for six corners, 128
                    directions and 1e5 prisms make 3.7 GB per group.
    quadrature    : 3-D only: a user ordinate set (mu, eta, xi, w) in place of
                    the product set, e.g. :func:`garnet.sn.octant_quadrature`
                    or :func:`garnet.genfoam.read_quadrature_set`. Unit
                    directions, positive weights (normalized to 1), closed
                    under Omega -> -Omega, no xi = 0.
    quadrature_check : with anisotropic scattering, a set that does not
                    integrate the P_L harmonics exactly is refused ("raise",
                    default) or accepted with a warning ("warn"). The moment
                    source sum_k R_lk(O) R_lk(O') equals P_l(O.O') for any two
                    directions, so the discrete operator is then that of a
                    direction-pair code (GeN-Foam) on the same set.
    bc            : "vacuum" (default) or "periodic" (torus / infinite medium).
    scheme        : spatial differencing. "step" -- upwind, robustly
                    non-negative, first-order. "scb" (default since 2026-12-29,
                    "step" before) -- simple corner balance, a
                    second-order finite-volume scheme: each triangle is split into
                    three corner sub-volumes (3 unknowns per cell), with the cell
                    boundary half-edges upwinded to the neighbour's corner at the
                    shared vertex and the interior corner faces carrying the
                    average of the two corner fluxes. It is a genuine finite-volume
                    balance (not a difference stencil), stays linear so it
                    factorizes once, is exact for a flat flux (k_inf exact), and --
                    unlike the earlier edge-average scheme -- reaches second-order
                    convergence, resolving the HP-MR drum worth at far coarser mesh
                    than step. Costs ~3x the unknowns of step.
    scb_form      : "corner" (the default, None; "cell" until 2026-12-29) or
                    "cell", the form of SCB. "cell" takes
                    the scattering and fission source flat over the cell and
                    averages two corners on the faces between them, which
                    leaves a first-order error on fine meshes. "corner" takes
                    the source corner by corner and the mean of the triangle's
                    three corners on those faces: second order, and an order
                    of magnitude closer on coarse meshes. Steady solves, forward
                    and adjoint, and transients, on triangles and prisms,
                    both engines, P_L included; sweep="fused" refuses it.
                    In a transient the precursors stay one value per cell and
                    are emitted with the shape of the present production.
    scattering_order : 0 (default) for isotropic scattering, whose total
                    cross section must then be transport-corrected data
                    (:func:`garnet.materials.transport_corrected`) if the
                    physical scattering is anisotropic. L > 0 scatters
                    anisotropically with the Legendre moments P1..PL of
                    ``Material.sigma_s_moments`` and the TRUE total cross
                    section, as Griffin's ``NA = L``. 2-D lattices and prisms; both engines
                    (a transient scatters anisotropically on the 'levels'
                    engine only, 2-D and prisms).
                    The flux is carried as real spherical-harmonic moments
                    (in 2-D only those even in the z cosine survive:
                    (L+1)(L+2)/2 of them, scalar flux included), the
                    within-group iteration updates all of them, DSA
                    accelerates the scalar flux with D = 1/(3(Sigma_t -
                    Sigma_s1,gg)), and CMFD rescales the higher moments with
                    the scalar flux.
    adjoint       : solve the adjoint k-eigenproblem instead (same k). The
                    adjoint angular flux is psi+(r, O) = psit(r, -O), where
                    psit solves a forward problem with every group-to-group
                    transfer transposed, Sigma_s,l(g -> g') -> Sigma_s,l(g' -> g)
                    in every Legendre order (the kernel depends on O.O' only),
                    the fission spectrum and production swapped (spectrum
                    nu*Sigma_f, production chi in the fissile cells), and the
                    total and within-group terms unchanged; vacuum boundaries
                    map to vacuum since the quadrature is symmetric. ``flux``
                    is then the adjoint scalar flux (and the odd moments of
                    psit are those of psi+ with the sign flipped). For the
                    step scheme this is the exact discrete adjoint: the step
                    streaming matrix of direction O, transposed, is that of -O
                    (the outgoing and incoming face terms of a closed cell are
                    equal), and the scattering moments are symmetric in the
                    quadrature-weighted inner product. In one group the
                    problem is self-adjoint: the adjoint scalar flux equals
                    the forward one. Bilinear weights such as
                    <phi+, nu*Sigma_f phi> use the scalar fluxes for any
                    isotropic operator (fission, isotropic scattering).
    """

    ACCELERATIONS = ("dsa", "dsa-gmres", "gmres", "si")

    def __init__(self, grid: TriGrid, materials, material_map=None, active=None,
                 n_polar: int | None = None, n_azi: int = 12, bc: str = "vacuum",
                 scheme: str = "scb", require_fissile: bool = True,
                 mix_material=None, mix_weight=None, acceleration: str = "dsa",
                 outer_acceleration: str = "cmfd", max_inner: int = 800,
                 engine: str | None = None, device: str = "auto",
                 lu_cache: str = "all",
                 dsa_rtol: float = 1e-4, dsa_maxiter: int = 100,
                 cmfd_solver: str = "lu", sigma_t_shift=None,
                 graphs: bool = True, scattering_order: int = 0,
                 adjoint: bool = False, cmfd_aggregate: int | None = None,
                 cmfd_split_material: bool = False, cmfd_two_level: int | str = "auto",
                 quadrature=None, quadrature_check: str = "raise",
                 axial_corners: int = 2, level_cache: str = "all",
                 cmfd_reuse: int = 0, sweep: str = "levels",
                 cmfd_eigen: str = "power", cmfd_shift: float = 0.03,
                 cmfd_precond: str = "auto", cmfd_options: dict | None = None,
                 cmfd_coarsening: int | str = "auto", cmfd_coarsening_z: int = 1,
                 cmfd_coarse_backend: str = "auto", scb_form: str | None = None):
        if len(grid.shape) not in (3, 4) or grid.shape[2] != 2:
            raise ValueError("tri-S_N grid shape must be (nr, nc, 2) or "
                             "(nr, nc, 2, nz) for extruded prisms")
        # bc: a single spec for all faces, or (radial, axial) for prisms. Each
        # spec is "vacuum" or "periodic" (tri-S_N has no reflective law).
        if isinstance(bc, (tuple, list)):
            if len(grid.shape) != 4:
                raise ValueError("per-(radial, axial) bc needs an extruded grid")
            bc_radial, bc_axial = bc
        else:
            bc_radial = bc_axial = bc
        for b in (bc_radial, bc_axial):
            if b not in ("vacuum", "periodic"):
                raise ValueError("bc specs must be 'vacuum' or 'periodic'")
        self.bc_radial, self.bc_axial = bc_radial, bc_axial
        if scheme not in ("step", "scb"):
            raise ValueError("scheme must be 'step' or 'scb'")
        if acceleration not in self.ACCELERATIONS:
            raise ValueError(f"acceleration must be one of {self.ACCELERATIONS}")
        if outer_acceleration not in ("cmfd", "power"):
            raise ValueError("outer_acceleration must be 'cmfd' or 'power'")
        # "auto": the CPU when an option exists only there (LU, periodic)
        self.xp = get_backend(resolve_device(
            device, cpu_only=engine == "lu" or "periodic" in (bc_radial, bc_axial)))
        if engine is None:                       # LU is scipy-bound: CPU only
            engine = "lu" if self.xp is np else "levels"
        if engine not in ("lu", "levels"):
            raise ValueError("engine must be 'lu' or 'levels'")
        if engine == "levels" and (self.bc_radial != "vacuum"
                                   or self.bc_axial != "vacuum"):
            raise ValueError("engine='levels' needs vacuum bc (the periodic "
                             "torus wraps the sweep dependency graph into cycles)")
        if engine == "lu" and self.xp is not np:
            raise ValueError("engine='lu' is CPU-only; use engine='levels'")
        self.engine = engine
        if scb_form is None:
            scb_form = "corner" if scheme == "scb" else "cell"
        if scb_form not in ("cell", "corner"):
            raise ValueError("scb_form must be 'cell' or 'corner'")
        if scb_form == "corner" and scheme != "scb":
            raise ValueError("scb_form='corner' needs scheme='scb'")
        if scb_form == "corner" and sweep == "fused":
            raise ValueError("sweep='fused' has no corner form: pass scb_form='cell' or "
                             "scheme='step', or use sweep='levels'")
        self.scb_form = scb_form
        self._corner = scb_form == "corner"
        if sweep not in ("levels", "fused"):
            raise ValueError("sweep must be 'levels' or 'fused'")
        if sweep == "fused" and engine != "levels":
            raise ValueError("sweep='fused' runs on engine='levels'")
        self.sweep = sweep
        self._fused = None
        if cmfd_eigen not in ("power", "wielandt"):
            raise ValueError("cmfd_eigen must be 'power' or 'wielandt'")
        if not np.isfinite(cmfd_shift) or cmfd_shift <= 0.0:
            raise ValueError("cmfd_shift must be positive")
        if cmfd_precond == "auto":
            try:
                import pyamg  # noqa: F401
                cmfd_precond = "amg"
            except ImportError:
                cmfd_precond = "lu"
        if cmfd_precond not in ("amg", "lu"):
            raise ValueError("cmfd_precond must be 'auto', 'amg' or 'lu'")
        self.cmfd_eigen, self.cmfd_shift = cmfd_eigen, float(cmfd_shift)
        self.cmfd_precond, self.cmfd_options = cmfd_precond, dict(cmfd_options or {})
        self._wl_cmfd = None
        self.cmfd_retries = 0
        self.cmfd_iterations = 0
        # steady coarse CMFD on the cmfd_coarsening blocks; off when only the
        # deprecated cmfd_aggregate asked for blocks (it keeps its old meaning,
        # the transient step alone; maintainer, 2026-12-27)
        steady_coarse = True
        self._cmfd_auto = cmfd_coarsening == "auto"
        if self._cmfd_auto:                  # the steady CMFD alone (cmfd_steady_blocks)
            cmfd_coarsening = 1
        if cmfd_aggregate is not None:
            import warnings
            warnings.warn("cmfd_aggregate is deprecated; use cmfd_coarsening (the same "
                          "b x b rhombus blocks, which also coarsen the steady CMFD; "
                          "cmfd_aggregate alone still coarsens only the transient step)",
                          DeprecationWarning, stacklevel=2)
            if int(cmfd_aggregate) > 1:
                if int(cmfd_coarsening) not in (1, int(cmfd_aggregate)):
                    raise ValueError("cmfd_aggregate (deprecated) and cmfd_coarsening "
                                     "disagree; pass cmfd_coarsening alone")
                steady_coarse = int(cmfd_coarsening) > 1
                cmfd_coarsening = int(cmfd_aggregate)
        b, bz = int(cmfd_coarsening), int(cmfd_coarsening_z)
        if b < 1 or bz < 1:
            raise ValueError("cmfd_coarsening and cmfd_coarsening_z must be >= 1")
        if bz > 1 and len(grid.shape) != 4:
            raise ValueError("cmfd_coarsening_z needs an extruded (prism) grid")
        if bz > 1:
            steady_coarse = True
        # coarsened: the coarse class's own Wielandt solve, whatever
        # cmfd_eigen says (maintainer, 2026-12-26)
        if (b > 1 or bz > 1) and steady_coarse and outer_acceleration != "cmfd":
            raise ValueError("cmfd_coarsening needs outer_acceleration='cmfd'")
        self.cmfd_steady_coarse = steady_coarse
        # "auto" stays out of the way of an explicit per-triangle CMFD choice
        self._cmfd_auto = (self._cmfd_auto and b == bz == 1 and not adjoint
                           and outer_acceleration == "cmfd" and cmfd_eigen == "power"
                           and cmfd_solver == "lu" and not cmfd_reuse)
        self._steady_b = None
        if cmfd_coarse_backend not in ("auto", "host", "device"):
            raise ValueError("cmfd_coarse_backend must be 'auto', 'host' or 'device'")
        self.cmfd_coarsening, self.cmfd_coarsening_z = b, bz
        self.cmfd_coarse_backend = cmfd_coarse_backend
        self._ccmfd = None
        self.acceleration = acceleration
        self.outer_acceleration = outer_acceleration
        self.max_inner = max_inner
        # CUDA graph capture of the level sweep. On by default: replay is never
        # slower than launching the same kernels individually, and it is a large
        # win on small grids. Exposed so the claim is measurable rather than
        # assumed -- and note that what capture *forbids* used to cost more than
        # it saved on large problems (see _run_levels).
        self.graphs = bool(graphs)
        self.dsa_rtol = dsa_rtol            # device DSA solve: loose tol + capped
        self.dsa_maxiter = dsa_maxiter      # iters (a preconditioner, not exact)
        self.cmfd_solver = cmfd_solver      # CMFD solve: "lu" or "mg" (O(N), 3D)
        self.scheme = scheme
        self.grid = grid
        self.nr, self.nc = grid.shape[0], grid.shape[1]
        self.bc = self.bc_radial                             # in-plane law (2D paths)
        self.h = grid.side
        self.area = (np.sqrt(3.0) / 4.0) * self.h ** 2
        self.is3d = len(grid.shape) == 4                     # extruded prisms
        if self.is3d:
            self.nz = grid.shape[3]
            self.dz = grid.dz
            self.vol = self.area * self.dz                   # prism cell measure
            if acceleration in ("gmres", "dsa-gmres"):       # Phase 3: dsa / si
                self.acceleration = "dsa"
        else:
            self.nz = 1
        self.N = self.nr * self.nc * 2 * self.nz
        self._measure = self.vol if self.is3d else self.area  # step cell measure

        mats = [materials] if isinstance(materials, Material) else list(materials)
        self.G = mats[0].n_groups
        mmap = (np.zeros(grid.shape, int) if material_map is None
                else np.asarray(material_map).reshape(grid.shape))
        self.active = (np.ones(grid.shape, bool) if active is None
                       else np.asarray(active).reshape(grid.shape))

        # Transient collision shift: backward Euler adds theta_g = 1/(v_g dt) to
        # the total cross section. Applied *after* ss_self (within-group
        # scattering is untouched) and *before* _prefactor, so the prefactored
        # streaming+collision operator, the DSA matrix and the CMFD drift
        # operator all pick it up with no further plumbing -- the tri engine
        # factorizes its operator once, so the shift belongs at construction.
        self.sigma_t_shift = None
        if sigma_t_shift is not None:
            shift = np.asarray(sigma_t_shift, float).reshape(-1)
            if shift.size != self.G:
                raise ValueError("sigma_t_shift needs one value per group")
            if np.any(shift < 0.0):
                raise ValueError("sigma_t_shift must be non-negative")
            self.sigma_t_shift = shift
        self._set_fields(mats, mmap, mix_material, mix_weight)
        # transient CMFD on aggregated coarse cells (t_cmfd_coarse): the
        # cmfd_coarsening blocks, split by material on request
        self.cmfd_split_material = bool(cmfd_split_material)
        # transient CMFD on the triangles, its GMRES preconditioned by a
        # two-grid cycle with b x b rhombus aggregates (t_cmfd_preconditioner);
        # 0 keeps the per-group LU block preconditioner
        if cmfd_two_level == "auto":
            from ._coarse_cmfd import auto_block, block_count
            # per-group LUs against one LU of the blocks x groups
            cmfd_two_level = 1 if not self.is3d else auto_block(
                int(np.count_nonzero(self.active)),
                lambda b: self.G * block_count(self.active, b), otherwise_largest=True)
            cmfd_two_level = cmfd_two_level if cmfd_two_level > 1 else 0
        self.cmfd_two_level = int(cmfd_two_level)
        self._mmap0 = np.asarray(mmap).reshape(-1).copy()
        self._agg = None
        if require_fissile and not np.any(self.nsf):
            raise ValueError("no fissile material: k-eigenvalue is undefined")

        self.cmfd_reuse = int(cmfd_reuse)
        if self.cmfd_reuse < 0:
            raise ValueError("cmfd_reuse must be >= 0")
        if level_cache not in ("all", "group"):
            raise ValueError("level_cache must be 'all' or 'group'")
        self.level_cache = level_cache
        if axial_corners not in (1, 2):
            raise ValueError("axial_corners must be 1 or 2")
        self.axial_corners = int(axial_corners)
        if quadrature_check not in ("raise", "warn"):
            raise ValueError("quadrature_check must be 'raise' or 'warn'")
        self.quadrature_check = quadrature_check
        if n_polar is None:
            n_polar = DEFAULT_N_POLAR_PRISMS if self.is3d else DEFAULT_N_POLAR
        if quadrature is not None:
            if not self.is3d:
                raise ValueError("a user quadrature (mu, eta, xi, w) needs extruded prisms")
            self.mu, self.eta, self.xi, self.w = _check_user_quadrature(quadrature)
        elif self.is3d:
            self.mu, self.eta, self.xi, self.w = quadrature_3d(n_polar, n_azi)
        else:
            self.mu, self.eta, self.w = quadrature_2d(n_polar, n_azi)
            self.xi = None
        self.M = self.mu.size
        self._setup_anisotropy(int(scattering_order), mats, mmap, mix_material,
                               mix_weight)
        self.adjoint = bool(adjoint)
        if self.adjoint:
            self._make_adjoint()
        self._cell = np.arange(self.N).reshape(grid.shape)
        self._act_flat = self.active.reshape(-1)
        self._dsa_fac = [None] * self.G                      # lazy DSA LU per group
        self._sweep_count = 0
        self._ang_src = False             # step levels sweep: per-ordinate source
        if not self.is3d:
            self._build_nbr_maps()                           # CMFD/currents: 2D only
        self.lu_cache = lu_cache
        if self.lu_cache not in ("all", "group"):
            raise ValueError("lu_cache must be 'all' or 'group'")
        # lu_cache="group" defers factorization: _ensure_group builds one group
        # on demand and drops the others. See _prefactor for why this matters.
        if self.lu_cache == "all":
            self._prefactor()
        else:
            # Allocate the cache, then run the dispatcher with an EMPTY group
            # list: that still builds the geometry it owns (SCB corner data,
            # level schedules) while factorizing nothing. Skipping the call
            # entirely leaves _scb unbuilt and the first sweep fails.
            self._solvers = [[None] * self.M for _ in range(self.G)]
            self._lu_resident = None
            self._prefactor([])
        if self._corner:
            self._setup_corner_form()

    def _set_fields(self, mats, mmap, mix_material, mix_weight):
        """Per-cell cross-section fields (st with the transient shift, ss_self,
        nsf, chi, scatter) from the materials, map and volume blend. Called at
        construction and by ``t_update_materials``."""
        grid = self.grid
        # Per-cell fields via the validated Fields blend, so the optional polar
        # volume-mixing (mix_material/mix_weight) that dilutes the thin B4C arc
        # into the drum cells applies to S_N exactly as it does to diffusion:
        # cross sections mix linearly, D harmonically, chi by fission share. With
        # Sigma_t = 1/(3D) (no explicit total) the linear Sigma_t mix equals the
        # harmonic-D mix, so S_N stays P1-consistent with the diffusion reference.
        f = Fields(np, grid, mats, mmap, np.float64,
                   mix_material=mix_material, mix_weight=mix_weight)
        st = np.stack(f.sigma_t)                             # (G, nr, nc, 2)
        removal = np.stack(f.removal)
        # Within-group scattering = total - removal. Data with an explicit
        # total define the balance, and transport-corrected data (out-scatter
        # correction of a hydrogenous moderator) can put it below zero; it is
        # kept, since clipping would create neutrons wherever it bites (HP-MR
        # YH, groups 7-8: +1470 pcm at refine 16). Total = 1/(3D) is only an
        # estimate, and a negative value there is clipped as before.
        self_scatter = st - removal
        explicit = np.array([m.total is not None for m in mats])
        keep = explicit[mmap]
        if mix_material is not None:
            mixm = np.asarray(mix_material).reshape(grid.shape)
            mixw = np.asarray(mix_weight, float).reshape(grid.shape)
            # no partner (sentinel mix_material < 0, whatever its weight: the
            # blend ignores it) or weight 0 counts as a pure cell. Until
            # 2026-12-27 the sentinel was clipped to material 0 and checked
            # against it, so a pure cell was clipped when material 0's total
            # is 1/(3D).
            keep = keep & ((mixm < 0) | (mixw <= 0.0)
                           | explicit[np.clip(mixm, 0, len(mats) - 1)])
        self.ss_self = np.where(keep[None] & self.active[None], self_scatter,
                                np.maximum(self_scatter, 0.0))
        if self.sigma_t_shift is not None:
            st = st + self.sigma_t_shift.reshape((self.G,) + (1,) * (st.ndim - 1))
        self.st = st
        if getattr(self, "_fused", None) is not None:
            self._fused.invalidate()             # Sigma_t cached on the device
        self.nsf = np.stack(f.nu_sigma_f)
        self.chi = np.stack(f.chi)
        self.scatter = [[None] * self.G for _ in range(self.G)]
        for gf in range(self.G):
            for gt in range(self.G):
                if gf != gt and f.sigma_s[gf][gt] is not None:
                    self.scatter[gf][gt] = np.asarray(f.sigma_s[gf][gt])

    # ---- adjoint ------------------------------------------------------------
    def _make_adjoint(self):
        """Turn the data into the adjoint problem's (see ``adjoint`` in the class
        docstring): every group-to-group transfer transposed, in every Legendre
        order, and the fission spectrum and production swapped. The total and
        the within-group terms are unchanged, so the streaming-collision
        operators, DSA and CMFD need nothing else."""
        G = self.G
        self.scatter = [[self.scatter[gt][gf] for gt in range(G)] for gf in range(G)]
        if self._aniso:
            self._scat_l = [[[sl[gt][gf] for gt in range(G)] for gf in range(G)]
                            for sl in self._scat_l]
        fissile = np.any(self.nsf > 0.0, axis=0)
        self.nsf, self.chi = np.where(fissile[None], self.chi, 0.0), self.nsf.copy()

    # ---- anisotropic scattering ---------------------------------------------
    def _setup_anisotropy(self, order, mats, mmap, mix_material, mix_weight):
        """Per-cell Legendre scattering moments P1..PL and the real
        spherical-harmonic basis on the quadrature (see ``scattering_order``)."""
        if order < 0:
            raise ValueError("scattering_order must be >= 0")
        self.scattering_order = order
        self._aniso = order > 0
        if not self._aniso:
            return
        if self.acceleration not in ("dsa", "si"):
            raise ValueError("anisotropic scattering supports acceleration 'dsa' "
                             f"or 'si', got {self.acceleration!r}")
        from scipy.special import factorial, lpmv

        G, N, L = self.G, self.N, order
        # basis: real harmonics R_lk, Schmidt semi-normalized (addition theorem
        # P_l(O.O') = sum_k R_lk(O) R_lk(O')), polar axis z, l = 1..L. In 2-D
        # only those even in the z cosine (l + k even) survive the folded
        # hemisphere; prisms carry all (l, k) with the signed z cosine. The
        # scalar flux is moment 0.
        if self.is3d:
            xi = np.asarray(self.xi, float)
        else:
            xi = np.sqrt(np.maximum(0.0, 1.0 - self.mu ** 2 - self.eta ** 2))
        az = np.arctan2(self.eta, self.mu)
        rows, ls = [], []
        for l in range(1, L + 1):
            for k in range(0, l + 1):
                if not self.is3d and (l + k) % 2:
                    continue
                plk = lpmv(k, l, xi)
                if k == 0:
                    rows.append(plk)
                    ls.append(l)
                else:
                    c = np.sqrt(2.0 * factorial(l - k) / factorial(l + k))
                    rows.append(c * plk * np.cos(k * az))
                    rows.append(c * plk * np.sin(k * az))
                    ls += [l, l]
        R = np.array(rows)                                # (J, M)
        self._mom_l = np.array(ls)
        gram = (R * self.w) @ R.T
        want = np.diag(1.0 / (2.0 * self._mom_l + 1.0))
        self.quadrature_gram_error = float(np.abs(gram - want).max())
        if self.quadrature_gram_error > 1e-8:
            msg = (f"the ({len(self.w)}-direction) quadrature does not integrate the "
                   f"P{L} harmonics exactly (error {self.quadrature_gram_error:.1e})")
            if self.quadrature_check == "raise":
                raise ValueError(msg + "; use more polar or azimuthal directions, or "
                                 "quadrature_check='warn'")
            import warnings
            warnings.warn(msg + ": the scattering source is that of a direction-pair "
                          "code on this set", stacklevel=3)
        self._R = R
        self._Rw = R * self.w                             # moments  = Rw @ psi
        self._Rc = (R * (2.0 * self._mom_l[:, None] + 1.0)).T   # source = Rc @ S
        xp = self.xp
        self._Rw_dev = xp.asarray(self._Rw)
        self._Rc_dev = xp.asarray(self._Rc)
        self._set_aniso_tables(mats, mmap, mix_material, mix_weight)
        self._last_moments = None

    def _set_aniso_tables(self, mats, mmap, mix_material, mix_weight):
        """Per-cell Legendre moments P1..PL of every scattering pair and the
        DSA cross section (construction and ``t_update_materials``)."""
        G, L = self.G, self.scattering_order
        self._scat_dev = None                              # device copies, lazy
        # per-cell moments l = 1..L for every (from, to) pair that scatters
        mm = np.asarray(mmap).reshape(-1)
        table = np.zeros((len(mats), L, G, G))
        for i, m in enumerate(mats):
            if m.sigma_s_moments is not None:
                n = min(L, m.scattering_order)
                table[i, :n] = m.sigma_s_moments[1:n + 1]
        mixed = None
        if mix_material is not None and mix_weight is not None:
            mx = np.asarray(mix_material).reshape(-1)
            mw = np.asarray(mix_weight, dtype=float).reshape(-1)
            mixed = (mx >= 0) & (mw > 0.0)
            mx, mw = np.where(mixed, mx, 0), np.where(mixed, mw, 0.0)
        self._scat_l = [[[None] * G for _ in range(G)] for _ in range(L)]
        for l in range(L):
            for gf in range(G):
                for gt in range(G):
                    col = table[:, l, gf, gt]
                    if not np.any(col):
                        continue
                    cellv = col[mm]
                    if mixed is not None:
                        cellv = np.where(mixed, (1.0 - mw) * cellv + mw * col[mx], cellv)
                    self._scat_l[l][gf][gt] = np.where(self._act_flat_init(), cellv, 0.0)
        # DSA with anisotropic within-group scattering: D = 1/(3(St - Ss1,gg))
        self._dsa_sigma = [np.maximum(self.st[g].reshape(-1)
                                      - (self._scat_l[0][g][g]
                                         if self._scat_l[0][g][g] is not None else 0.0),
                                      1e-12) for g in range(G)]

    def _act_flat_init(self):
        return np.asarray(self.active).reshape(-1)

    def _expand(self, S):
        """Per-direction scattering source (M, N) from moment sources S (J, N):
        q_m = sum_j (2 l_j + 1) R_j(O_m) S_j."""
        xp = np if isinstance(S, np.ndarray) else self.xp
        Rc = self._Rc if xp is np else self._Rc_dev
        return Rc @ S

    def _sweep_aniso_dev(self, g, src_dev, ang_dev):
        """Levels-engine sweep with an angular source: isotropic part
        ``src_dev`` (N,) plus ``ang_dev`` (M, N) or None. Returns (phi (N,),
        moments (J, N)) as backend arrays; phi is a reused buffer."""
        self._sweep_count += 1
        xp, bufs, M = self.xp, self._bufs, self.M
        if self.scheme == "step":
            R = bufs["rhs_ang"].reshape(M, self.N)
            R[...] = src_dev[None, :]
            if ang_dev is not None:
                R += ang_dev
            R *= self._measure
            R *= self._act_flat_dev[None, :]
            self._levels_exec(g, False)
            psi = bufs["psi"].reshape(M, self.N)
            return bufs["phiM"].ravel(), self._Rw_dev @ psi
        ac, K = self._ac_dev, self._scb["K"]
        nco = self._scb.get("nc", 3)
        R = bufs["rhs_ang"].reshape(M, K)
        R[...] = xp.take(src_dev, ac)[None, :]
        if ang_dev is not None:
            R += xp.take(ang_dev, ac, axis=1)
        R *= (self._measure / nco)
        self._levels_exec(g, False)
        pf = bufs["phiN"]
        pf.fill(0.0)
        pf[ac] = bufs["phk"].ravel()
        mom = xp.zeros((len(self._mom_l), self.N))
        mom[:, ac] = (self._Rw_dev / nco) @ bufs["mk"]
        return pf, mom

    def _sweep_aniso_lu(self, g, src, ang):
        """LU-engine sweep with an angular source (host arrays). Returns
        (phi (N,), moments (J, N))."""
        self._sweep_count += 1
        J = len(self._mom_l)
        phi = np.zeros(self.N)
        mom = np.zeros((J, self.N))
        if self.scheme == "step":
            for m in range(self.M):
                q = src if ang is None else src + ang[m]
                psi = self._lu(g, m)(np.where(self._act_flat, q * self._measure, 0.0))
                phi += self.w[m] * psi
                mom += self._Rw[:, m][:, None] * psi[None, :]
            return phi, mom
        d = self._scb
        ac, nco = d["ac"], d.get("nc", 3)
        for m in range(self.M):
            q = src if ang is None else src + ang[m]
            psi = self._lu(g, m)(np.repeat(q[ac] * (self._measure / nco), nco))
            cell_psi = psi.reshape(-1, nco).mean(1)
            phi[ac] += self.w[m] * cell_psi
            mom[:, ac] += self._Rw[:, m][:, None] * cell_psi[None, :]
        return phi, mom

    def _sweep_currents_aniso(self, g, src, ang):
        """CMFD's current-accumulating sweep with an angular source (host in,
        host out): (phi, J6, moments)."""
        if self.engine == "levels":
            xp = self.xp
            phi, mom = self._sweep_aniso_dev(g, xp.asarray(src), xp.asarray(ang))
            phi = asnumpy(phi).copy()
            return phi, self._currents_from_psi(g, self._bufs["psi"]), asnumpy(mom)
        self._sweep_count += 1
        nr, nc, J = self.nr, self.nc, len(self._mom_l)
        phi = np.zeros(self.N)
        mom = np.zeros((J, self.N))
        if self.scheme == "step":
            J6 = np.zeros((6, nr, nc))
            for m in range(self.M):
                psi = self._lu(g, m)(np.where(self._act_flat, (src + ang[m]) * self.area,
                                              0.0))
                phi += self.w[m] * psi
                mom += self._Rw[:, m][:, None] * psi[None, :]
                psi3 = psi.reshape(nr, nc, 2)
                for kk, (t, tn, nic, njc, nbr_act, src_act, (nxv, nyv)) in \
                        enumerate(self._nbr_maps):
                    On = self.mu[m] * nxv + self.eta[m] * nyv
                    face = (psi3[:, :, t] if On > 0
                            else np.where(nbr_act, psi3[nic, njc, tn], 0.0))
                    J6[kk] += (self.w[m] * On) * np.where(src_act, face, 0.0)
            return phi, J6, mom
        d = self._scb
        ac, K = d["ac"], d["K"]
        Jh = np.zeros((K, 3, 2))
        for m in range(self.M):
            psi = self._lu(g, m)(np.repeat((src + ang[m])[ac] * (self.area / 3.0), 3)
                                 ).reshape(K, 3)
            cell_psi = psi.mean(1)
            phi[ac] += self.w[m] * cell_psi
            mom[:, ac] += self._Rw[:, m][:, None] * cell_psi[None, :]
            oe = self.mu[m] * d["ext_n"][..., 0] + self.eta[m] * d["ext_n"][..., 1]
            nbr = d["ext_nbr"]
            nbr_psi = np.where(nbr >= 0, psi.ravel()[np.clip(nbr, 0, None)], 0.0)
            face = np.where(oe > 0, psi[:, :, None], nbr_psi)
            Jh += self.w[m] * oe * (self.h / 2.0) * face
        return phi, self._fold_half_currents(Jh), mom

    def _moment_source(self, g, mom, exclude_self):
        """Anisotropic scattering source into group g, (J, N) host:
        S_j = sum_g' Sigma_s,l_j(g' -> g) moment_j(g')."""
        J = len(self._mom_l)
        S = np.zeros((J, self.N))
        for gf in range(self.G):
            if exclude_self and gf == g:
                continue
            for j, l in enumerate(self._mom_l):
                c = self._scat_l[l - 1][gf][g]
                if c is not None:
                    S[j] += c * mom[gf][j]
        return S

    def _solve_group_aniso(self, g, q_iso, S_ext, phi0, mom0, tol):
        """Within-group source iteration with anisotropic scattering, all
        moments updated each sweep, DSA on the scalar flux. Host in/out."""
        levels = self.engine == "levels"
        xp = self.xp if levels else np
        ss0 = xp.asarray(self.ss_self[g].reshape(-1))
        selfl = [(j, xp.asarray(self._scat_l[l - 1][g][g]))
                 for j, l in enumerate(self._mom_l) if self._scat_l[l - 1][g][g] is not None]
        q = xp.asarray(q_iso)
        Sx = xp.asarray(S_ext)
        phi = xp.asarray(np.asarray(phi0, float))
        mom = xp.asarray(np.asarray(mom0, float))
        tol = min(tol, 1e-4)
        accelerate = self.acceleration == "dsa"
        fac = self._dsa_factor(g) if accelerate else None
        prev = None
        bad = 0
        for _ in range(self.max_inner):
            S = Sx.copy()
            for j, c in selfl:
                S[j] += c * mom[j]
            ang = self._expand(S)
            src = q + ss0 * phi
            if levels:
                half, mom_new = self._sweep_aniso_dev(g, src, ang)
                half = half.copy()
            else:
                half, mom_new = self._sweep_aniso_lu(g, src, ang)
            new = half + fac(ss0 * (half - phi)) if accelerate else half
            dd = float(xp.max(xp.abs(new - phi)))
            dm = float(xp.max(xp.abs(mom_new - mom))) if mom.size else 0.0
            scale = max(float(xp.max(xp.abs(new))), 1e-300)
            phi, mom = new, mom_new
            if max(dd, dm) <= tol * scale:
                break
            if accelerate:
                if prev is not None and dd > prev:
                    bad += 1
                    if bad >= 3:
                        accelerate = False
                else:
                    bad = 0
                prev = dd
        return asnumpy(phi), asnumpy(mom)

    def _build_nbr_maps(self):
        """Per _EDGES entry: the neighbour lookup (clipped indices + activity
        masks) shared by the face-current accumulation and the CMFD assembly."""
        nr, nc = self.nr, self.nc
        ii, jj = np.meshgrid(np.arange(nr), np.arange(nc), indexing="ij")
        self._nbr_maps = []
        for (t, di, dj, tn, nrm) in _EDGES:
            ni, nj = ii + di, jj + dj
            if self.bc == "periodic":
                ni, nj = ni % nr, nj % nc
                inb = np.ones((nr, nc), bool)
            else:
                inb = (ni >= 0) & (ni < nr) & (nj >= 0) & (nj < nc)
            nic, njc = np.clip(ni, 0, nr - 1), np.clip(nj, 0, nc - 1)
            nbr_act = np.zeros((nr, nc), bool)
            nbr_act[inb] = self.active[ni[inb], nj[inb], tn]
            self._nbr_maps.append(
                (t, tn, nic, njc, nbr_act, self.active[:, :, t], nrm))

    def _lu(self, g, m):
        """The (group, ordinate) factorization, making group g resident first.

        Every consumer reads through here rather than indexing ``_solvers``
        directly, so lu_cache="group" cannot be defeated by a sweep path that
        forgot to ask -- there are six of them, and a missed one fails only on
        the schemes that use it.
        """
        self._ensure_group(g)
        return self._solvers[g][m]

    def _ensure_group(self, g):
        """Make group g's ordinate factorizations resident (lu_cache="group").

        The default cache holds one sparse LU per (group, ordinate) for the
        whole solve -- 11 groups x 16 ordinates = 176 factorizations of a
        3K x 3K matrix, which is what dominates memory on a refined mesh
        (measured 9.3 GB at 33 800 cells, against ~140 MB for the angular flux
        itself). The matrices depend only on Sigma_t and the ordinate, not on
        the iterate, so holding them all is pure speed-for-memory.

        With lu_cache="group" only the current group stays resident, cutting
        that by ~G at the cost of re-factorizing when the sweep moves to
        another group -- once per group per outer, not per sweep. Use it when
        the mesh, not the runtime, is the binding constraint.
        """
        if self.lu_cache == "all" or self._solvers[g][0] is not None:
            return
        if self._lu_resident is not None and self._lu_resident != g:
            self._solvers[self._lu_resident] = [None] * self.M
            # Only the TRANSPORT factorizations are evicted. Dropping DSA's
            # per-group diffusion LU (_dsa_fac) as well was tried and showed no
            # benefit -- 1.85 and 1.71 GB with it against 1.61 GB without, on a
            # measurement whose run-to-run spread is ~0.1 GB -- while adding a
            # rebuild per group switch. Plausible cause: a rebuild holds the
            # assembled matrix and its factorization at once, and freed blocks
            # are not returned to the OS, so the high-water mark does not fall.
        self._prefactor([g])
        self._lu_resident = g

    def _prefactor(self, groups=None):
        if self.is3d:
            if self.engine == "levels":
                if self.scheme == "scb":
                    self._build_corners_3d()
                self._setup_levels_3d()
            elif self.scheme == "scb":
                self._build_corners_3d()
                self._prefactor_scb_3d(groups)
            else:
                self._prefactor_step_3d(groups)
            return
        if self.engine == "levels":
            if self.scheme == "scb":
                self._build_corners()
            self._setup_levels()
            return
        if self.scheme == "scb":
            self._build_corners()
            self._prefactor_scb(groups)
        else:
            self._prefactor_step(groups)

    def _prefactor_step(self, groups=None):
        """Assemble and LU-factorize L_Omega = Omega.grad + Sigma_t (upwind) for
        every ordinate and group, once."""
        h, area = self.h, self.area
        nr, nc = self.nr, self.nc
        cell = self._cell
        act = self.active
        # base diagonal per group = Sigma_t * area (collision); streaming adds to it.
        if getattr(self, "_solvers", None) is None or groups is None:
            self._solvers = [[None] * self.M for _ in range(self.G)]
        for g in (range(self.G) if groups is None else groups):
            st_area = (self.st[g] * area).reshape(-1)
            for m in range(self.M):
                mu, eta = self.mu[m], self.eta[m]
                diag = st_area.copy()
                rows, cols, vals = [], [], []
                for (t, di, dj, tn, (nx, ny)) in _EDGES:
                    On = (mu * nx + eta * ny) * h            # (Omega.n) * edge length
                    src = cell[:, :, t]                      # (nr, nc) source cell ids
                    src_act = act[:, :, t]
                    ii, jj = np.meshgrid(np.arange(nr), np.arange(nc), indexing="ij")
                    ni, nj = ii + di, jj + dj
                    if self.bc == "periodic":
                        ni %= nr
                        nj %= nc
                        inb = np.ones_like(ni, bool)
                    else:
                        inb = (ni >= 0) & (ni < nr) & (nj >= 0) & (nj < nc)
                    nbr = np.full((nr, nc), -1)
                    nbr[inb] = cell[ni[inb], nj[inb], tn]
                    nbr_act = np.zeros((nr, nc), bool)
                    nbr_act[inb] = act[ni[inb], nj[inb], tn]
                    valid = src_act & nbr_act                # interior coupled edge
                    if On > 0:                               # outflow: psi_face = psi_c
                        # leakage out across every edge of an active cell (to an
                        # active neighbour or across the vacuum/void boundary).
                        d = np.where(src_act, On, 0.0)
                        np.add.at(diag, src.reshape(-1), d.reshape(-1))
                    else:                                    # inflow: psi_face = psi_nbr
                        s = src[valid]
                        n = nbr[valid]
                        rows.append(s)
                        cols.append(n)
                        vals.append(np.full(s.size, On))
                        # inflow across a vacuum/void boundary contributes 0.
                # inactive cells: identity rows (psi = 0)
                inact = ~self._act_flat
                diag = np.where(inact, 1.0, diag)
                rows.append(np.arange(self.N))
                cols.append(np.arange(self.N))
                vals.append(diag)
                A = sp.csr_matrix((np.concatenate(vals),
                                   (np.concatenate(rows), np.concatenate(cols))),
                                  shape=(self.N, self.N))
                # zero any stray couplings out of inactive rows
                self._solvers[g][m] = factorized(A.tocsc())

    @staticmethod
    def _add_face(On, src, src_act, nbr, nbr_act, diag, rows, cols, vals):
        """One face family's step-upwind contribution: outflow (On>0) adds |On|
        to the source diagonal (leakage out, to a neighbour or the boundary);
        inflow (On<0) couples On to the upwind neighbour, only where both cells
        are active (inflow across a vacuum/void boundary contributes 0)."""
        if On > 0.0:
            np.add.at(diag, src.reshape(-1),
                      np.where(src_act, On, 0.0).reshape(-1))
        elif On < 0.0:
            valid = src_act & nbr_act
            s = src[valid]
            rows.append(s)
            cols.append(nbr[valid])
            vals.append(np.full(s.size, On))

    def _prefactor_step_3d(self, groups=None):
        """Assemble + LU-factorize L_Omega = Omega.grad + Sigma_t (step upwind)
        per ordinate and group on the extruded triangular-prism mesh. Each prism
        has 3 lateral faces (tri edges extruded: area h*dz, in-plane normal, the
        2D _EDGES normals) coupling within a z layer, plus 2 axial caps (area =
        tri area, normal +/-z) coupling adjacent layers via the z-cosine xi."""
        nr, nc, nz, N = self.nr, self.nc, self.nz, self.N
        h, area, dz, vol = self.h, self.area, self.dz, self.vol
        cell, act = self._cell, self.active                  # (nr, nc, 2, nz)
        ii, jj = np.meshgrid(np.arange(nr), np.arange(nc), indexing="ij")
        rad_per = self.bc_radial == "periodic"               # in-plane wrap
        ax_per = self.bc_axial == "periodic"                 # axial wrap
        if getattr(self, "_solvers", None) is None or groups is None:
            self._solvers = [[None] * self.M for _ in range(self.G)]
        for g in (range(self.G) if groups is None else groups):
            st_vol = (self.st[g] * vol).reshape(-1)
            for m in range(self.M):
                mu, eta, xi = self.mu[m], self.eta[m], self.xi[m]
                diag = st_vol.copy()
                rows, cols, vals = [], [], []
                for (t, di, dj, tn, (nx, ny)) in _EDGES:      # lateral faces
                    On = (mu * nx + eta * ny) * (h * dz)
                    ni, nj = ii + di, jj + dj
                    if rad_per:
                        inb = np.ones((nr, nc), bool)
                        ni2, nj2 = ni % nr, nj % nc
                    else:
                        inb = (ni >= 0) & (ni < nr) & (nj >= 0) & (nj < nc)
                        ni2, nj2 = np.clip(ni, 0, nr - 1), np.clip(nj, 0, nc - 1)
                    nbr = np.full((nr, nc, nz), -1)
                    nbr_act = np.zeros((nr, nc, nz), bool)
                    nbr[inb] = cell[ni2[inb], nj2[inb], tn, :]
                    nbr_act[inb] = act[ni2[inb], nj2[inb], tn, :]
                    self._add_face(On, cell[:, :, t, :], act[:, :, t, :],
                                   nbr, nbr_act, diag, rows, cols, vals)
                kk = np.arange(nz)
                for dk in (+1, -1):                           # axial caps
                    On = (xi if dk > 0 else -xi) * area
                    nk = kk + dk
                    if ax_per:
                        inbz = np.ones(nz, bool)
                        nk2 = nk % nz
                    else:
                        inbz = (nk >= 0) & (nk < nz)
                        nk2 = np.clip(nk, 0, nz - 1)
                    nbr = np.full((nr, nc, 2, nz), -1)
                    nbr_act = np.zeros((nr, nc, 2, nz), bool)
                    nbr[:, :, :, inbz] = cell[:, :, :, nk2[inbz]]
                    nbr_act[:, :, :, inbz] = act[:, :, :, nk2[inbz]]
                    self._add_face(On, cell, act, nbr, nbr_act,
                                   diag, rows, cols, vals)
                diag = np.where(~self._act_flat, 1.0, diag)   # excised: identity
                rows.append(np.arange(N))
                cols.append(np.arange(N))
                vals.append(diag)
                A = sp.csr_matrix(
                    (np.concatenate([np.atleast_1d(v) for v in vals]),
                     (np.concatenate([np.atleast_1d(r) for r in rows]),
                      np.concatenate([np.atleast_1d(c) for c in cols]))),
                    shape=(N, N))
                self._solvers[g][m] = factorized(A.tocsc())

    def _setup_levels_3d(self):
        """Level schedule for the prism step sweep (engine='levels', GPU path).

        Same topological scheme as the 2D step engine but the upwind dependency
        graph adds axial edges, so a cell has up to FIVE inflow faces (3 lateral
        + 2 axial) instead of 3. The per-level gather tables are width-5; the
        width-agnostic _run_levels/_sweep_dev/CUDA-graph machinery is otherwise
        unchanged. Vacuum bc only (a periodic wrap would cycle the graph)."""
        xp, N, M = self.xp, self.N, self.M
        nr, nc, nz = self.nr, self.nc, self.nz
        h, area, dz = self.h, self.area, self.dz
        cell, act = self._cell, self.active
        act_flat = self._act_flat
        ii, jj = np.meshgrid(np.arange(nr), np.arange(nc), indexing="ij")
        max_inflow_faces = 5
        outflow_sum = np.zeros((M, N))
        upwind_neighbors = np.zeros((M, N, max_inflow_faces), np.int64)
        inflow_weights = np.zeros((M, N, max_inflow_faces))
        inflow_count = np.zeros((M, N), np.int64)
        dependency_sources = [[] for _ in range(M)]
        dependency_targets = [[] for _ in range(M)]
        # (s_all outflow ids, sv/nv inflow src/nbr ids, kind, g1, g2) per face
        faces = []
        for (t, di, dj, tn, (nx, ny)) in _EDGES:              # lateral
            src, src_act = cell[:, :, t, :], act[:, :, t, :]
            ni, nj = ii + di, jj + dj
            inb = (ni >= 0) & (ni < nr) & (nj >= 0) & (nj < nc)
            ni2, nj2 = np.clip(ni, 0, nr - 1), np.clip(nj, 0, nc - 1)
            nbr = np.full((nr, nc, nz), -1)
            nbr_act = np.zeros((nr, nc, nz), bool)
            nbr[inb] = cell[ni2[inb], nj2[inb], tn, :]
            nbr_act[inb] = act[ni2[inb], nj2[inb], tn, :]
            valid = src_act & nbr_act
            faces.append((src[src_act], src[valid], nbr[valid], "lat", nx, ny))
        for dk in (+1, -1):                                    # axial caps
            nk = np.arange(nz) + dk
            inbz = (nk >= 0) & (nk < nz)
            nk2 = np.clip(nk, 0, nz - 1)
            nbr = np.full((nr, nc, 2, nz), -1)
            nbr_act = np.zeros((nr, nc, 2, nz), bool)
            nbr[:, :, :, inbz] = cell[:, :, :, nk2[inbz]]
            nbr_act[:, :, :, inbz] = act[:, :, :, nk2[inbz]]
            valid = act & nbr_act
            faces.append((cell[act], cell[valid], nbr[valid], "ax", dk, None))
        for (outflow_cells, downstream_cells, upstream_cells, kind, g1, g2) in faces:
            for m in range(M):
                if kind == "lat":
                    normal_streaming = (self.mu[m] * g1 + self.eta[m] * g2) * (h * dz)
                else:
                    normal_streaming = (self.xi[m] if g1 > 0 else -self.xi[m]) * area
                if normal_streaming > 0.0:
                    outflow_sum[m][outflow_cells] += normal_streaming
                elif normal_streaming < 0.0:
                    dependency_sources[m].append(upstream_cells)
                    dependency_targets[m].append(downstream_cells)
                    slot = inflow_count[m][downstream_cells]
                    upwind_neighbors[m, downstream_cells, slot] = upstream_cells
                    inflow_weights[m, downstream_cells, slot] = -normal_streaming
                    inflow_count[m][downstream_cells] += 1
        keys = [tuple(int(np.sign(self.mu[m] * g1 + self.eta[m] * g2)) if kind == "lat"
                      else int(np.sign(self.xi[m] if g1 > 0 else -self.xi[m]))
                      for (*_, kind, g1, g2) in faces) for m in range(M)]
        level_by_direction = _topological_sweep_levels(dependency_sources, dependency_targets,
                                                       act_flat, keys)
        self._level_by_direction = level_by_direction      # fused sweep (_fused_sweep)
        # per-level width-5 tables (same layout as the 2D step branch)
        direction_indices, cell_indices = np.where(level_by_direction >= 0)
        levels = level_by_direction[direction_indices, cell_indices]
        order = np.argsort(levels, kind="stable")
        direction_indices, cell_indices, levels = direction_indices[order], cell_indices[order], levels[order]
        bounds = np.searchsorted(levels, np.arange(int(levels.max()) + 2))
        spans = list(zip(bounds[:-1], bounds[1:]))
        i32 = np.int32
        self._w_xp = xp.asarray(self.w)
        self._lv_group = {}
        self._graphs = {}
        self.graphs_active = None
        self._graph_error = None
        self._fused_reduce = kernels.use_fused(xp, "block")   # latched, see _run_levels
        self._act_flat_dev = xp.asarray(act_flat)
        if self.scheme == "scb":
            self._setup_levels_scb_tables_3d(direction_indices, cell_indices, spans)
            return
        pidx = direction_indices * N + cell_indices
        off = (np.arange(M) * N)[:, None, None]
        nbr_f = np.where(
            inflow_weights > 0.0,
            off + upwind_neighbors,
            0,
        ).reshape(M * N, max_inflow_faces)
        coef = inflow_weights.reshape(M * N, max_inflow_faces)
        self._lv_out = outflow_sum
        self._levels = []
        for a, b in spans:
            p = pidx[a:b]
            self._levels.append(_StepLevel(xp.asarray(cell_indices[a:b].astype(i32)),
                                 xp.asarray(p.astype(i32)),
                                 xp.asarray(nbr_f[p].astype(i32)),
                                 xp.asarray(coef[p])))
        self._bufs = dict(
            psi=xp.zeros(M * N), rhs=xp.zeros(N),
            phiM=xp.zeros(N), psiw=self._reduce_buf((M, N)),
            wcol=xp.asarray(self.w[:, None]),
            wvec=xp.asarray(self.w),
            work=[_StepWork(xp.zeros((n, max_inflow_faces)), xp.zeros(n), xp.zeros(n))
                  for n in (b - a for a, b in spans)])
        if self._aniso:                                # per-(ordinate, cell) source
            self._bufs["rhs_ang"] = xp.zeros(M * N)

    def _setup_levels_scb_tables_3d(self, direction_indices, cell_indices, spans):
        """SCB per-level tables for the prism levels engine: the corner external
        inflow gather (width 2 lateral half-faces + the corner's external axial
        caps) and buffers for the batched nc x nc corner-block sweep. The
        within-prism block is ``_lv_tables``' Binv (``_scb3d_blocks``)."""
        xp, N, M = self.xp, self.N, self.M
        d = self._scb
        ac, K, nco = d["ac"], d["K"], d["nc"]
        h2, hi, Acap, Vc = self._scb3d_geometry()
        A = d["ax_sign"].shape[1]
        width = 2 + A
        aidx = np.full(N, -1, np.int64)
        aidx[ac] = np.arange(K)
        rr = aidx[cell_indices]
        pidx = direction_indices * K + rr
        off = (np.arange(M) * (nco * K))[:, None, None, None]
        extn, enbr = d["ext_n"], d["ext_nbr"]
        oe = (self.mu[:, None, None, None] * extn[None, ..., 0]
              + self.eta[:, None, None, None] * extn[None, ..., 1])      # (M,K,nc,2)
        c_lat = np.where((oe < 0.0) & (enbr >= 0)[None], -oe * h2, 0.0)
        n_lat = np.where(c_lat > 0.0, off + np.maximum(enbr, 0)[None], 0)
        oz = (self.xi[:, None, None] * d["ax_sign"][None])[:, None]     # (M,1,nc,A)
        anbr = d["ax_nbr"]
        c_ax = np.where((oz < 0.0) & (anbr >= 0)[None], -oz * Acap, 0.0)
        n_ax = np.where(c_ax > 0.0, off + np.maximum(anbr, 0)[None], 0)
        coef = np.concatenate([c_lat, c_ax], 3).reshape(M * K, nco, width)
        nbr_f = np.concatenate([n_lat, n_ax], 3).reshape(M * K, nco, width)
        self._lv_oe = oe
        self._levels = []
        for a, b in spans:
            p = pidx[a:b]
            sidx = ((p[:, None] * nco) + np.arange(nco)).ravel()
            self._levels.append(_CornerLevel(xp.asarray(rr[a:b].astype(np.int32)),
                                 xp.asarray(p.astype(np.int32)),
                                 xp.asarray(sidx.astype(np.int32)),
                                 xp.asarray(nbr_f[p].astype(np.int32)),
                                 xp.asarray(coef[p])))
        self._bufs = dict(
            psi=xp.zeros(M * K * nco), rhs=xp.zeros(K),
            IF=xp.zeros((M * K, nco)),
            mk=xp.zeros((M, K)), phk=xp.zeros(K),
            mk_w=self._reduce_buf((M, K)),
            w3col=xp.asarray(self.w[:, None] / nco),
            w3vec=xp.asarray(self.w / nco),
            work=[_CornerWork(xp.zeros((n, nco, width)), xp.zeros((n, nco)), xp.zeros(n),
                   xp.zeros((n, nco)), self._reduce_buf((n, nco, nco)),
                   xp.zeros((n, nco)))
                  for n in (b - a for a, b in spans)])
        self._ac_dev = xp.asarray(ac)
        self._bufs["phiN"] = xp.zeros(N)
        if self._aniso:                                # per-(ordinate, cell) source
            self._bufs["rhs_ang"] = xp.zeros(M * K)

    def _sweep_3d(self, g, src_flat):
        """One isotropic-source sweep on the prism mesh: phi = sum_m w_m psi_m,
        psi_m = L_Omega^-1 (src * cell-volume) for active cells."""
        self._sweep_count += 1
        rhs = np.where(self._act_flat, src_flat * self.vol, 0.0)
        self._ensure_group(g)
        phi = np.zeros(self.N)
        for m in range(self.M):
            phi += self.w[m] * self._lu(g, m)(rhs)
        return phi

    # ---- level-scheduled sweep (engine="levels", the GPU path) -------------
    # The levels engine's tables (see ``build_tables`` in _setup_levels) are
    # lazy under sweep="fused": these accessors build them on first use.
    def _ensure_level_tables(self):
        builder = self.__dict__.get("_level_builder")
        if builder is not None:
            self.__dict__["_level_builder"] = None
            builder()

    def _lazy_level_attr(self, name):
        if name not in self.__dict__:
            self._ensure_level_tables()
            if name not in self.__dict__:
                raise AttributeError(name)
        return self.__dict__[name]

    @property
    def _levels(self):
        return self._lazy_level_attr("_levels_v")

    @_levels.setter
    def _levels(self, value):
        self.__dict__["_levels_v"] = value

    @property
    def _lv_oe(self):
        return self._lazy_level_attr("_lv_oe_v")

    @_lv_oe.setter
    def _lv_oe(self, value):
        self.__dict__["_lv_oe_v"] = value

    @property
    def _lv_out(self):
        return self._lazy_level_attr("_lv_out_v")

    @_lv_out.setter
    def _lv_out(self, value):
        self.__dict__["_lv_out_v"] = value

    def _setup_levels(self):
        """Topological level schedule for the batched sweep. Per ordinate the
        upwind dependency graph on the tri lattice is a DAG for vacuum bc (the
        potential Omega.x_centroid strictly increases along every dependency
        edge, faces with Omega.n = 0 carrying none), so cells sort into levels
        and each level is one batched update -- concatenated across all
        ordinates, so a sweep is max-level-count sequential steps of large
        gather/scatter (and, for SCB, batched 3x3 corner-block) kernels on the
        array backend. The unknowns and update algebra are identical to the LU
        engine's assembled systems, solved in topological order."""
        xp, N, M, h = self.xp, self.N, self.M, self.h
        cell, act = self._cell, self._act_flat
        scb = self.scheme == "scb"
        if not scb:
            outflow_sum = np.zeros((M, N))
            upwind_neighbors = np.zeros((M, N, 3), np.int64)
            inflow_weights = np.zeros((M, N, 3))
            inflow_count = np.zeros((M, N), np.int64)
        dependency_sources = [[] for _ in range(M)]
        dependency_targets = [[] for _ in range(M)]
        for (t, tn, nic, njc, nbr_act, src_act, (nxv, nyv)) in self._nbr_maps:
            src = cell[:, :, t]
            nbr = cell[nic, njc, tn]
            valid = src_act & nbr_act
            outflow_cells = src[src_act]
            downstream_cells, upstream_cells = src[valid], nbr[valid]
            for m in range(M):
                normal_streaming = (self.mu[m] * nxv + self.eta[m] * nyv) * h
                if normal_streaming > 0.0:
                    if not scb:
                        outflow_sum[m][outflow_cells] += normal_streaming
                elif normal_streaming < 0.0:
                    dependency_sources[m].append(upstream_cells)
                    dependency_targets[m].append(downstream_cells)
                    if not scb:
                        slot = inflow_count[m][downstream_cells]
                        upwind_neighbors[m, downstream_cells, slot] = upstream_cells
                        inflow_weights[m, downstream_cells, slot] = -normal_streaming
                        inflow_count[m][downstream_cells] += 1
        # the dependency graph of an ordinate depends only on the signs of
        # Omega.n on the lattice's face orientations
        keys = [tuple(int(np.sign(self.mu[m] * nxv + self.eta[m] * nyv))
                      for (*_, (nxv, nyv)) in self._nbr_maps) for m in range(M)]
        level_by_direction = _topological_sweep_levels(dependency_sources, dependency_targets,
                                                       act, keys)
        self._level_by_direction = level_by_direction      # fused sweep (_fused_sweep)
        i32 = np.int32
        self._w_xp = xp.asarray(self.w)
        self._lv_group = {}
        self._graphs = {}
        self.graphs_active = None                # None until a GPU sweep runs
        self._graph_error = None                 # reason capture fell back, if any
        # Latched once: the captured graph records whichever formulation was in
        # force, so this must not flip between capture and replay.
        self._fused_reduce = kernels.use_fused(self.xp, "block")
        # step scheme: read the per-(ordinate, cell) source rhs_ang instead of
        # the shared cell source (set by the transient adapter)
        self._ang_src = False
        self._act_flat_dev = xp.asarray(self._act_flat)   # device-resident masks

        def build_tables():
            """The levels engine's per-level tables and work buffers, and the
            host normal tables (_lv_oe / _lv_out). The fused sweep needs none
            of them: with sweep="fused" they are built on first use only (a
            levels-engine fallback or a host current fold)."""
            # (m, cell) pairs grouped by level, concatenated across ordinates.
            # Everything below is stored PER LEVEL, pre-gathered, so the sweep
            # loop is a short fixed sequence of allocation-free out= kernels per
            # level (few launches, and safe to record into a CUDA graph on cupy).
            direction_indices, cell_indices = np.where(level_by_direction >= 0)
            levels = level_by_direction[direction_indices, cell_indices]
            order = np.argsort(levels, kind="stable")
            direction_indices, cell_indices, levels = (direction_indices[order],
                                                       cell_indices[order], levels[order])
            bounds = np.searchsorted(levels, np.arange(int(levels.max()) + 2))
            spans = list(zip(bounds[:-1], bounds[1:]))
            if scb:
                d = self._scb
                ac, K = d["ac"], d["K"]
                aidx = np.full(N, -1, np.int64)
                aidx[ac] = np.arange(K)
                rr = aidx[cell_indices]
                pidx = direction_indices * K + rr
                # inflow gather tables per (m, corner-cell, corner, face)
                extn, nbr = d["ext_n"], d["ext_nbr"]
                oe = (self.mu[:, None, None, None] * extn[None, ..., 0]
                      + self.eta[:, None, None, None] * extn[None, ..., 1])
                coef = np.where((oe < 0.0) & (nbr >= 0)[None],
                                -oe * (h / 2.0), 0.0)              # (M, K, 3, 2)
                off = (np.arange(M) * (3 * K))[:, None, None, None]
                nbr_f = np.where(coef > 0.0, off + np.maximum(nbr, 0)[None],
                                 0).reshape(M * K, 3, 2)
                coef = coef.reshape(M * K, 3, 2)
                self._lv_oe = oe                                   # host, Binv + iface
                lv = []
                for a, b in spans:
                    p = pidx[a:b]
                    sidx = ((p[:, None] * 3) + np.arange(3)).ravel()
                    lv.append(_CornerLevel(xp.asarray(rr[a:b].astype(i32)),
                                           xp.asarray(p.astype(i32)),
                                           xp.asarray(sidx.astype(i32)),
                                           xp.asarray(nbr_f[p].astype(i32)),
                                           xp.asarray(coef[p])))
                self._levels = lv
                self._bufs["IF"] = xp.zeros((M * K, 3))
                self._bufs["work"] = [
                    _CornerWork(xp.zeros((n, 3, 2)), xp.zeros((n, 3)), xp.zeros(n),
                                xp.zeros((n, 3)), self._reduce_buf((n, 3, 3)),
                                xp.zeros((n, 3)))
                    for n in (b - a for a, b in spans)]
            else:
                pidx = direction_indices * N + cell_indices
                off = (np.arange(M) * N)[:, None, None]
                nbr_f = np.where(inflow_weights > 0.0, off + upwind_neighbors,
                                 0).reshape(M * N, 3)
                coef = inflow_weights.reshape(M * N, 3)
                self._lv_out = outflow_sum                          # host, per-group denom
                lv = []
                for a, b in spans:
                    p = pidx[a:b]
                    lv.append(_StepLevel(xp.asarray(cell_indices[a:b].astype(i32)),
                                         xp.asarray(p.astype(i32)),
                                         xp.asarray(nbr_f[p].astype(i32)),
                                         xp.asarray(coef[p])))
                self._levels = lv
                self._bufs["work"] = [_StepWork(xp.zeros((n, 3)), xp.zeros(n), xp.zeros(n))
                                      for n in (b - a for a, b in spans)]

        if scb:
            d = self._scb
            ac, K = d["ac"], d["K"]
            self._bufs = _LazyBufs(
                psi=xp.zeros(M * K * 3), rhs=xp.zeros(K),
                mk=xp.zeros((M, K)), phk=xp.zeros(K),
                mk_w=self._reduce_buf((M, K)),
                w3col=xp.asarray(self.w[:, None] / 3.0),
                w3vec=xp.asarray(self.w / 3.0))
            self._ac_dev = xp.asarray(ac)
            self._bufs["phiN"] = xp.zeros(N)          # full-N device phi scatter
            if self._aniso:                            # per-(ordinate, cell) source
                self._bufs["rhs_ang"] = xp.zeros(M * K)
        else:
            self._bufs = _LazyBufs(
                psi=xp.zeros(M * N), rhs=xp.zeros(N),
                phiM=xp.zeros(N), psiw=self._reduce_buf((M, N)),
                wcol=xp.asarray(self.w[:, None]),
                wvec=xp.asarray(self.w))
            if self._aniso:                            # per-(ordinate, cell) source
                self._bufs["rhs_ang"] = xp.zeros(M * N)
        self._bufs.ensure = self._ensure_level_tables
        self._level_builder = build_tables
        if self.sweep != "fused":
            build_tables()

    def _lv_tables(self, g):
        """Group-dependent sweep tables, pre-gathered per level: the step
        denominator, or the SCB per-cell 3x3 corner-block inverses (batched),
        per ordinate."""
        if g in self._lv_group:
            return self._lv_group[g]
        xp, M = self.xp, self.M
        if self.scheme == "step":
            denom = (self.st[g].reshape(-1)[None, :] * self._measure
                     + self._lv_out).reshape(-1)
            out = [xp.asarray(denom[asnumpy(lev.angular_indices)]) for lev in self._levels]
        elif self.is3d:
            if self.level_cache == "group":
                if getattr(self, "_lv_resident", None) == g:
                    return self._lv_group[g]
                self._lv_group = {}
            out = self._scb3d_level_tables(g)
            if self.level_cache == "group":
                self._lv_resident = g
        else:
            d = self._scb
            K = d["K"]
            dzf = self.dz if self.is3d else 1.0              # lateral face area x dz
            h2 = (self.h / 2.0) * dzf
            hi = (self.h / (2.0 * np.sqrt(3.0))) * dzf
            A3 = (self.area / 3.0) * dzf                     # corner sub-volume
            ax_out = (np.abs(self.xi) * (self.area / 3.0)    # axial cap outflow
                      if self.is3d else np.zeros(M))
            st_c = self.st[g].reshape(-1)[d["ac"]]
            oi = (self.mu[:, None, None, None] * d["int_n"][None, ..., 0]
                  + self.eta[:, None, None, None] * d["int_n"][None, ..., 1])
            wloc = d["int_w"] - np.arange(K)[:, None, None] * 3   # (K, 3, 2)
            rK = np.arange(K)
            Binv = np.empty((M, K, 3, 3))
            for m in range(M):
                B = np.zeros((K, 3, 3))
                diag = (st_c[:, None] * A3
                        + (np.maximum(self._lv_oe[m], 0.0) * h2).sum(2)
                        + (oi[m] * hi * 0.5).sum(2) + ax_out[m])   # (K, 3)
                B[:, np.arange(3), np.arange(3)] = diag
                for lc in range(3):
                    for f in range(2):
                        B[rK, lc, wloc[:, lc, f]] += oi[m, :, lc, f] * hi * 0.5
                if self._corner:
                    self._mean_faces(B, oi[m] * hi, wloc, np)
                Binv[m] = np.linalg.inv(B)
            Binv = Binv.reshape(M * K, 3, 3)
            out = [xp.asarray(Binv[asnumpy(lev.angular_cell_indices)]) for lev in self._levels]
        self._lv_group[g] = out
        return out

    def _refresh_lv_tables(self):
        """Recompute every cached group's sweep tables after a material update,
        writing IN PLACE into the existing per-level arrays (captured CUDA
        graphs hold their addresses). Only the collision term depends on the
        materials, so the geometric part is cached per level once: the step
        outflow sums, or the SCB corner blocks without collision; the corner
        blocks are then inverted on the backend in closed form."""
        if not self._lv_group:
            return
        xp, M = self.xp, self.M
        if self.is3d and self.scheme == "scb":
            # prism corner blocks (nc = 3 or 6): rebuilt by _scb3d_level_tables
            # and copied into the cached per-level arrays (level_cache="group"
            # already refills its one shared table in place)
            for g, tabs in self._lv_group.items():
                for tab, new in zip(tabs, self._scb3d_level_tables(g)):
                    if tab is not new:
                        tab[...] = new
            return
        if getattr(self, "_lv_geo", None) is None:
            if self.scheme == "step":
                out = self._lv_out.reshape(-1)
                self._lv_geo = [xp.asarray(out[asnumpy(lev.angular_indices)])
                                for lev in self._levels]
            else:
                d = self._scb
                K = d["K"]
                h2, hi = self.h / 2.0, self.h / (2.0 * np.sqrt(3.0))
                oi = (self.mu[:, None, None, None] * d["int_n"][None, ..., 0]
                      + self.eta[:, None, None, None] * d["int_n"][None, ..., 1])
                wloc = d["int_w"] - np.arange(K)[:, None, None] * 3
                rK = np.arange(K)
                Bgeo = np.empty((M, K, 3, 3))
                for m in range(M):
                    B = np.zeros((K, 3, 3))
                    diag = ((np.maximum(self._lv_oe[m], 0.0) * h2).sum(2)
                            + (oi[m] * hi * 0.5).sum(2))
                    B[:, np.arange(3), np.arange(3)] = diag
                    for lc in range(3):
                        for f in range(2):
                            B[rK, lc, wloc[:, lc, f]] += oi[m, :, lc, f] * hi * 0.5
                    if self._corner:
                        self._mean_faces(B, oi[m] * hi, wloc, np)
                    Bgeo[m] = B
                Bgeo = Bgeo.reshape(M * K, 3, 3)
                self._lv_geo = [xp.asarray(Bgeo[asnumpy(lev.angular_cell_indices)])
                                for lev in self._levels]
                del Bgeo
        for g, tabs in self._lv_group.items():
            if self.scheme == "step":
                st = xp.asarray(self.st[g].reshape(-1)) * self._measure
                for lev, geo, tab in zip(self._levels, self._lv_geo, tabs):
                    tab[...] = xp.take(st, lev.cell_indices) + geo
            else:
                st_c = xp.asarray(self.st[g].reshape(-1)[self._scb["ac"]]
                                  * (self.area / 3.0))
                eye = xp.eye(3)
                for lev, geo, tab in zip(self._levels, self._lv_geo, tabs):
                    B = geo + xp.take(st_c, lev.cell_indices)[:, None, None] * eye
                    tab[...] = _inv3(B, xp)

    def _reduce_buf(self, shape):
        """Scratch for the broadcast-multiply form of a weighted contraction --
        or a zero-size stand-in when the fused kernels make it unnecessary.

        Worth the branch because these are the *largest* buffers in the sweep:
        the step scheme's ``psiw`` is (M, N), the size of the angular flux
        itself, and the SCB per-level ``bm`` blocks total three times it. They
        exist only to hold the intermediate of a contraction that is now a
        single kernel, so on the fused path they are pure footprint -- and
        footprint is what limits the large 3D cases this is all aimed at.
        """
        return self.xp.zeros(0) if self._fused_reduce else self.xp.zeros(shape)

    def _run_levels(self, g, iface):
        """Apply the scheduled sweep using persistent, allocation-free buffers.

        The fused contractions and their broadcast fallbacks both support
        CUDA graph capture. The choice is latched during setup so graph
        capture and replay execute the same kernels on the same buffers.
        Source arrays live in ``rhs`` and ``IF``; results in ``psi`` and the
        scalar-flux reduction buffers.
        """
        xp = self.xp
        bufs = self._bufs
        tab = self._lv_tables(g)
        psi = bufs["psi"]
        psi.fill(0.0)
        if self.scheme == "step":
            rhs = bufs["rhs"]
            for level, denominator, work in zip(
                    self._levels, tab, bufs["work"]):
                xp.take(psi, level.upwind_indices, out=work.gathered_inflow)
                xp.multiply(work.gathered_inflow, level.inflow_weights,
                            out=work.gathered_inflow)
                xp.sum(work.gathered_inflow, axis=1, out=work.incoming_sum)
                if self._aniso or self._ang_src:
                    xp.take(bufs["rhs_ang"], level.angular_indices,
                            out=work.cell_source)
                else:
                    xp.take(rhs, level.cell_indices, out=work.cell_source)
                xp.add(work.incoming_sum, work.cell_source, out=work.incoming_sum)
                xp.divide(work.incoming_sum, denominator, out=work.incoming_sum)
                xp.put(psi, level.angular_indices, work.incoming_sum)
            # phi_n = sum_m w_m psi[m, n].
            if self._fused_reduce:
                kernels.moment_gather(xp, psi.reshape(self.M, self.N),
                                      bufs["wvec"], out=bufs["phiM"])
            else:
                xp.multiply(psi.reshape(self.M, self.N), bufs["wcol"],
                            out=bufs["psiw"])
                xp.sum(bufs["psiw"], axis=0, out=bufs["phiM"])
            return
        base = bufs["rhs"]
        IF = bufs["IF"]
        for level, inverse_corner_block, work in zip(
                self._levels, tab, bufs["work"]):
            xp.take(psi, level.upwind_indices, out=work.gathered_inflow)
            xp.multiply(work.gathered_inflow, level.inflow_weights,
                        out=work.gathered_inflow)
            xp.sum(work.gathered_inflow, axis=2, out=work.corner_rhs)
            if self._corner:                 # a source per corner
                if self._aniso:
                    xp.take(bufs["rhs_ang"], level.angular_indices,
                            out=work.interface_source.reshape(-1))
                else:
                    xp.take(base, level.cell_indices, axis=0, out=work.interface_source)
                xp.add(work.corner_rhs, work.interface_source, out=work.corner_rhs)
            else:
                if self._aniso:
                    xp.take(bufs["rhs_ang"], level.angular_cell_indices,
                            out=work.cell_source)
                else:
                    xp.take(base, level.cell_indices, out=work.cell_source)
                xp.add(work.corner_rhs, work.cell_source[:, None], out=work.corner_rhs)
            if iface:
                xp.take(IF, level.angular_cell_indices, axis=0,
                        out=work.interface_source)
                xp.add(work.corner_rhs, work.interface_source, out=work.corner_rhs)
            # Solve each cell's three coupled corner equations in one matvec.
            if self._fused_reduce:
                kernels.batched_matvec(xp, work.corner_flux, inverse_corner_block,
                                      work.corner_rhs)
            else:
                xp.multiply(inverse_corner_block, work.corner_rhs[:, None, :],
                            out=work.matrix_products)
                xp.sum(work.matrix_products, axis=2, out=work.corner_flux)
            xp.put(psi, level.angular_indices, work.corner_flux)
        if self._corner:                         # _corner_sweep reduces psi
            return
        K = self._scb["K"]
        _corner_sum(xp, psi, self.M, K, self._scb.get("nc", 3), bufs["mk"])
        # phi_k = sum_m (w_m/3) mk[m, k].
        if self._fused_reduce:
            kernels.moment_gather(xp, bufs["mk"], bufs["w3vec"], out=bufs["phk"])
        else:
            xp.multiply(bufs["mk"], bufs["w3col"], out=bufs["mk_w"])
            xp.sum(bufs["mk_w"], axis=0, out=bufs["phk"])

    def _wielandt_cmfd(self):
        """The device CMFD of ``cmfd_eigen="wielandt"`` (built on first use)."""
        if self._wl_cmfd is None:
            if self.adjoint:
                raise ValueError("cmfd_eigen='wielandt' is forward-only")
            from ._cmfd_2d1d import StackedCMFD, prism_families, triangle_families
            G = self.G
            fam = list(prism_families(self) if self.is3d else triangle_families(self))
            self._wl_cmfd = StackedCMFD(
                self, None, [self.nsf[g].reshape(-1) for g in range(G)],
                [self.chi[g].reshape(-1) for g in range(G)],
                [[None if self.scatter[gf][g] is None else self.scatter[gf][g].reshape(-1)
                  for g in range(G)] for gf in range(G)],
                precond=self.cmfd_precond, families=fam, **self.cmfd_options)
        return self._wl_cmfd

    def _coarse_cmfd(self):
        """The coarse-mesh CMFD of ``cmfd_coarsening`` > 1 (built on first
        use): b x b rhombus blocks (cells (i, j, t) with the same (i // b,
        j // b)), on prisms also ``cmfd_coarsening_z`` layers."""
        if self._ccmfd is None:
            if self.adjoint:
                raise ValueError("cmfd_coarsening > 1 is forward-only")
            from ._cmfd_2d1d import prism_families, triangle_families
            from ._coarse_cmfd import CoarseMeshCMFD
            fam = list(prism_families(self) if self.is3d else triangle_families(self))
            self._ccmfd = CoarseMeshCMFD(self, self, self._coarse_fmap(), fam,
                                         backend=self.cmfd_coarse_backend)
        return self._ccmfd

    @property
    def cmfd_steady_blocks(self):
        """b of the steady CMFD's b x b rhombus blocks: ``cmfd_coarsening``,
        or what "auto" picked (1: one CMFD cell per triangle)."""
        if not self.cmfd_steady_coarse:
            return 1
        if not self._cmfd_auto:
            return self.cmfd_coarsening
        if self._steady_b is None:
            from ._coarse_cmfd import auto_block, block_count
            act = self.active if self.is3d else self.active[..., None]
            self._steady_b = 1 if "periodic" in (self.bc_radial, self.bc_axial) else auto_block(
                int(np.count_nonzero(act)), lambda b: block_count(act, b),
                lambda b: block_count(act, b) / act.shape[-1])
        return self._steady_b

    def _coarse_fmap(self):
        """Coarse cell of every cell (-1 off the active mesh): b x b rhombus
        blocks, on prisms also ``cmfd_coarsening_z`` layers."""
        shape = self.grid.shape
        idx = np.indices(shape)
        b, bz = max(self.cmfd_coarsening, self.cmfd_steady_blocks), self.cmfd_coarsening_z
        coarse = (idx[0] // b) * -(-shape[1] // b) + idx[1] // b
        if self.is3d:
            coarse = coarse * -(-shape[3] // bz) + idx[3] // bz
        return np.where(np.asarray(self._act_flat).reshape(shape), coarse, -1).ravel()

    def _run_fused(self, g):
        """The fused sweep (garnet._fused_sweep): one block per direction walks
        its levels, cell blocks built and solved in registers; then the same
        flux reductions as ``_run_levels`` on the same buffers."""
        from ._fused_sweep import FusedSweep
        if self._fused is None:
            self._fused = FusedSweep(self)
        xp, bufs = self.xp, self._bufs
        psi = bufs["psi"]
        if self.scheme == "step":
            per_dir = bool(self._aniso or self._ang_src)
            src = bufs["rhs_ang"] if per_dir else bufs["rhs"]
            self._fused.run(g, psi, src, per_dir)
            if self._fused_reduce:
                kernels.moment_gather(xp, psi.reshape(self.M, self.N),
                                      bufs["wvec"], out=bufs["phiM"])
            else:
                xp.multiply(psi.reshape(self.M, self.N), bufs["wcol"],
                            out=bufs["psiw"])
                xp.sum(bufs["psiw"], axis=0, out=bufs["phiM"])
            return
        per_dir = bool(self._aniso)
        src = bufs["rhs_ang"] if per_dir else bufs["rhs"]
        self._fused.run(g, psi, src, per_dir)
        K = self._scb["K"]
        _corner_sum(xp, psi, self.M, K, self._scb.get("nc", 3), bufs["mk"])
        if self._fused_reduce:
            kernels.moment_gather(xp, bufs["mk"], bufs["w3vec"], out=bufs["phk"])
        else:
            xp.multiply(bufs["mk"], bufs["w3col"], out=bufs["mk_w"])
            xp.sum(bufs["mk_w"], axis=0, out=bufs["phk"])

    def _sync_before_capture(self):
        """The warm-up and capture of a new CUDA graph run on a NON-BLOCKING
        stream, which does not wait for work still queued on the current
        stream -- e.g. a copy of the previous sweep's psi, which the warm-up
        overwrites. Unsynchronized, the transient's seeded angular flux was
        corrupted whenever the next group captured a new graph (P(t) off by
        3e-3 on a held steady state; the steady solve iterated it away)."""
        self.xp.cuda.get_current_stream().synchronize()

    def _levels_exec(self, g, iface):
        """Execute the level loop -- directly on numpy; on cupy, captured once
        per (group, iface) into a CUDA graph and replayed as a single launch
        per sweep (the loop's kernels and buffer addresses are identical every
        sweep; only the input buffers' contents change). Any capture failure
        falls back permanently to the plain loop."""
        xp = self.xp
        if self.sweep == "fused" and not iface:
            self._run_fused(g)
            return
        if xp is np or not self.graphs:
            self._run_levels(g, iface)
            return
        # The step scheme's source layout (shared cell source or per-ordinate
        # rhs_ang) is part of what a graph records, so it is part of the key.
        key = (g, iface, self._ang_src)
        entry = self._graphs.get(key)
        if entry == "fallback":
            self._run_levels(g, iface)
            return
        if entry is not None:
            self._lv_tables(g)                   # group cache: refill in place
        if entry is None:
            self._lv_tables(g)                   # build outside the capture
            self._sync_before_capture()
            try:
                stream = xp.cuda.Stream(non_blocking=True)
                with stream:
                    # Warm-up: run once so the memory pool caches every scratch
                    # block and the kernels are compiled. Allocating from the
                    # pool (cudaMalloc) is illegal *during* capture, so the pool
                    # must already hold every block the captured run will reuse.
                    self._run_levels(g, iface)
                    stream.synchronize()
                    stream.begin_capture()
                    self._run_levels(g, iface)
                    graph = stream.end_capture()
                self._graphs[key] = graph
                self.graphs_active = True
            except Exception as e:               # capture unsupported/failed
                try:
                    stream.end_capture()
                except Exception:
                    pass
                self._graph_error = f"{type(e).__name__}: {e}"
                self._graphs[key] = "fallback"
                if self.graphs_active is None:
                    self.graphs_active = False
                self._run_levels(g, iface)
                return
            entry = self._graphs[key]
        entry.launch()                           # replays on the current stream

    def _buf_set(self, buf, values):
        """Copy host values into a (possibly device) persistent buffer."""
        if self.xp is np:
            np.copyto(buf, values)
        else:
            buf.set(np.ascontiguousarray(values))

    def _make_diff_solver(self, A_host, symmetric):
        """Return a callable ``solve(b) -> x`` for the assembled diffusion
        operator, on the solver's backend. NumPy: an exact sparse LU (scipy
        ``factorized``, cheap reused back-solves). CuPy: the operator is moved
        to the device once and solved iteratively -- Jacobi-preconditioned CG
        when ``symmetric`` (the DSA operator), else BiCGStab (the non-symmetric
        CMFD drift operator). On CuPy ``b`` and the returned ``x`` are device
        arrays, so the caller's iteration never leaves the GPU."""
        if self.xp is np:
            return factorized(A_host.tocsc())
        xp = self.xp
        import cupyx.scipy.sparse as csp
        from .linalg import pcg, bicgstab
        Ad = csp.csr_matrix(A_host.tocsr())
        inv_diag = 1.0 / Ad.diagonal()
        # DSA/CMFD is an ACCELERATOR, not part of the fixed point -- an inexact
        # solve only changes the outer rate, so cap the iterations and check
        # convergence rarely (each check is a GPU sync). The source-iteration
        # watchdog drops the acceleration if a too-weak solve stops contracting.
        rtol, maxit = self.dsa_rtol, self.dsa_maxiter
        chk = max(1, min(maxit, 25))

        def _solve(b):
            # Accept and return whichever side of the bus the caller is on. The
            # hybrid solvers (hybrid_tri_sn, hybrid_sn) are host-side and reach
            # in for this solver's DSA factor as a preconditioner, so a device
            # solve handed a host residual is a real call pattern -- and it used
            # to fail deep inside pcg on `b - apply_A(x)` mixing backends.
            host = isinstance(b, np.ndarray)
            bd = xp.asarray(b) if host else b
            if symmetric:
                x, _ = pcg(lambda v: Ad @ v, bd, xp.zeros_like(bd), inv_diag, xp,
                           rtol=rtol, maxiter=maxit, check_every=chk,
                           raise_on_fail=False)
            else:
                x, _ = bicgstab(lambda v: Ad @ v, bd, xp.zeros_like(bd), inv_diag,
                                xp, rtol=rtol, maxiter=maxit)
            return asnumpy(x) if host else x
        return _solve

    def _sweep_dev(self, g, src_dev):
        """Device-resident isotropic sweep for the levels engine: ``src_dev``
        is a backend array and the returned ``(phi_N, psi)`` are backend arrays
        too (no host round-trip), so a within-group iteration can stay on the
        GPU. ``phi_N`` is a reused buffer -- copy it if it must outlive the next
        sweep. Mirrors ``_sweep_levels`` exactly, only the source assembly and
        flux read-out move onto the device."""
        if self._aniso:                     # the sweep reads the angular source
            phi, _ = self._sweep_aniso_dev(g, src_dev, None)
            return phi, self._bufs["psi"]
        self._sweep_count += 1
        xp, bufs = self.xp, self._bufs
        if self.scheme == "step":
            rhs = bufs["rhs"]
            xp.multiply(src_dev, self._measure, out=rhs)
            rhs *= self._act_flat_dev                # zero the excised cells
            self._levels_exec(g, False)
            return bufs["phiM"].ravel(), bufs["psi"]
        ac = self._ac_dev
        xp.take(src_dev, ac, out=bufs["rhs"])
        bufs["rhs"] *= (self._measure / self._scb.get("nc", 3))
        self._levels_exec(g, False)
        pf = bufs["phiN"]
        pf.fill(0.0)
        pf[ac] = bufs["phk"].ravel()
        return pf, bufs["psi"]

    def _solve_group_dev(self, g, qext_flat, phi0, tol):
        """The (DSA-accelerated) within-group source iteration, run entirely on
        the backend for the levels engine: the sweep, the scattering source and
        the DSA diffusion correction all operate on device arrays, so the only
        host<->device traffic is ``qext_flat``/``phi0`` in and the flux out (per
        group per outer -- not per sweep). Numerically identical to the host
        loop in ``_solve_group``; on NumPy it simply runs on NumPy."""
        xp = self.xp
        ss = xp.asarray(self.ss_self[g].reshape(-1))
        b = self._sweep_dev(g, xp.asarray(qext_flat))[0].copy()
        tol = min(tol, 1e-4)
        accelerate = self.acceleration == "dsa"
        fac = self._dsa_factor(g) if accelerate else None
        phi = xp.asarray(np.asarray(phi0, float))
        prev = None
        bad = 0
        for _ in range(self.max_inner):
            half = b + self._sweep_dev(g, ss * phi)[0]
            new = half + fac(ss * (half - phi)) if accelerate else half
            d = float(xp.max(xp.abs(new - phi)))
            scale = max(float(xp.max(xp.abs(new))), 1e-300)
            phi = new
            if d <= tol * scale:
                break
            if accelerate:
                if prev is not None and d > prev:
                    bad += 1
                    if bad >= 3:
                        accelerate = False
                else:
                    bad = 0
                prev = d
        return asnumpy(phi)

    def _sweep_levels(self, g, src_flat, iface_in=None):
        """One batched level-scheduled sweep; returns (phi, psi) with psi the
        full per-ordinate angular flux (backend array, a reused buffer -- read
        it before the next sweep) for current folds. iface_in (SCB only)
        enters as a fixed source on the inflow interface half-edges, exactly
        as in the LU engine's ``_iface_rhs`` -- interface faces are boundary
        faces (no dependency edges), so the level schedule is unchanged."""
        bufs = self._bufs
        if self._aniso:                     # the sweep reads the angular source
            if iface_in is not None:
                raise ValueError("anisotropic scattering does not support iface_in")
            phi, _ = self._sweep_aniso_dev(g, self.xp.asarray(src_flat), None)
            return asnumpy(phi).copy(), bufs["psi"]
        if self.scheme == "step":
            if iface_in is not None:
                raise ValueError("iface_in is SCB-only")
            self._buf_set(bufs["rhs"],
                          np.where(self._act_flat, src_flat * self._measure, 0.0))
            self._levels_exec(g, False)
            return asnumpy(bufs["phiM"]).ravel().copy(), bufs["psi"]
        d = self._scb
        ac, K = d["ac"], d["K"]
        self._buf_set(bufs["rhs"], src_flat[ac] * (self._measure / d.get("nc", 3)))
        iface = iface_in is not None
        if iface:
            psi_in, is_iface = iface_in
            cif = np.where(is_iface[None] & (self._lv_oe < 0.0),
                           -self._lv_oe * (self.h / 2.0), 0.0)  # (M, K, 3, 2)
            self._buf_set(bufs["IF"],
                          (cif * psi_in[None]).sum(3).reshape(self.M * K, 3))
        self._levels_exec(g, iface)
        phi = np.zeros(self.N)
        phi[ac] = asnumpy(bufs["phk"]).ravel()
        return phi, bufs["psi"]

    def partial_currents_from_psi(self, g, psi):
        """Per-edge PARTIAL currents (J_out, J_in), step scheme, host-side.

        Implemented for both the step and SCB spatial schemes.

        ``_currents_from_psi`` folds both hemispheres into the NET current
        sum_m w_m (Omega.n) psi. Discontinuity factors are instead generated to
        reproduce reference *partial outgoing* currents at macro-region
        interfaces (Laboure et al., PHYSOR 2018), and boundary coefficients do
        the same at vacuum boundaries -- so the two half-range integrals are
        needed separately:

            J_out = sum_{Omega.n > 0} w_m (Omega.n) psi_m
            J_in  = sum_{Omega.n < 0} w_m |Omega.n| psi_m

        Net = J_out - J_in recovers _currents_from_psi, which is the check.
        A region's net leakage is a sum over its faces and so does NOT
        determine the per-face partial currents -- which is why a net-leakage
        equivalence condition leaves the DFs underdetermined.
        """
        psi = asnumpy(psi)
        M = self.M
        if self.scheme == "scb":
            # SCB carries psi on corner sub-volumes; the net fold accumulates
            # w * oe * (h/2) * face over ALL ordinates. Splitting on the sign of
            # oe = Omega.n gives the two half-range integrals, then the same
            # half-edge fold as the net version.
            d = self._scb
            K = d["K"]
            # Two SCB angular-flux layouts are in circulation: the levels
            # engine's buffer (flat, which _currents_from_psi indexes as
            # psi[m*3*K:]) and t_seed_psi's (M, K, 3). ext_nbr indexes a flat
            # per-ordinate block of length 3*K, so normalize to flat here and
            # take both. _currents_from_psi is only ever called on the levels
            # buffer, so it is correct as written and is left alone.
            psi = np.asarray(psi)
            pflat = psi.reshape(M, 3 * K) if psi.size == M * 3 * K else None
            if pflat is None:
                raise ValueError(f"unexpected SCB psi size {psi.size}, "
                                 f"expected {M * 3 * K}")
            psi3 = pflat.reshape(M, K, 3)
            nbr = d["ext_nbr"]
            # Omega.n on the external corner faces. The level-scheduled engine
            # caches this as _lv_oe; the default LU engine does not build it, so
            # compute it on demand from the same data (it depends only on the
            # face normals and the ordinate set, not on the sweep engine).
            oe_all = getattr(self, "_lv_oe", None)
            if oe_all is None:
                extn = d["ext_n"]
                oe_all = (self.mu[:, None, None, None] * extn[None, ..., 0]
                          + self.eta[:, None, None, None] * extn[None, ..., 1])
            Jh_out = np.zeros((K, 3, 2))
            Jh_in = np.zeros((K, 3, 2))
            for m in range(M):
                oe = oe_all[m]
                pm = psi3[m]
                nbr_psi = np.where(nbr >= 0, pflat[m][np.maximum(nbr, 0)], 0.0)
                out_m = np.where(oe > 0, pm[:, :, None], 0.0)
                in_m = np.where(oe < 0, nbr_psi, 0.0)
                Jh_out += self.w[m] * np.maximum(oe, 0.0) * (self.h / 2.0) * out_m
                Jh_in += self.w[m] * np.maximum(-oe, 0.0) * (self.h / 2.0) * in_m
            return (self._fold_half_currents(Jh_out),
                    self._fold_half_currents(Jh_in))
        psi3 = psi.reshape(M, self.nr, self.nc, 2)
        Jout = np.zeros((6, self.nr, self.nc))
        Jin = np.zeros((6, self.nr, self.nc))
        for k, (t, tn, nic, njc, nbr_act, src_act, (nxv, nyv)) in \
                enumerate(self._nbr_maps):
            for m in range(M):
                On = self.mu[m] * nxv + self.eta[m] * nyv
                if On > 0:
                    face = psi3[m, :, :, t]
                    Jout[k] += (self.w[m] * On) * np.where(src_act, face, 0.0)
                elif On < 0:
                    face = np.where(nbr_act, psi3[m, nic, njc, tn], 0.0)
                    Jin[k] += (self.w[m] * -On) * np.where(src_act, face, 0.0)
        return Jout, Jin

    def region_partial_currents(self, result, region_map):
        """Reference partial currents on equivalence-region surfaces, per group.

        One extra sweep per group with the converged source of ``result`` (the
        SNResult of this solver's :meth:`solve`, with the anisotropic moments
        it kept) gives an angular flux consistent with the solution; its
        half-range integrals are summed onto the surfaces of ``region_map``
        (:meth:`partial_currents_from_psi`, :meth:`aggregate_partial_currents`).

        Returns (interfaces, boundaries): {(region_from, region_to): (G, 2)}
        and {region: (G, 2)} arrays of [J_out, J_in] in neutrons per unit
        height and unit source normalization of ``result.flux``. Levels engine
        only (the LU engine keeps no angular-flux buffer).
        """
        if self.adjoint:
            raise Unsupported("region_partial_currents is a forward tally; the "
                              "adjoint solve carries the reversed angular flux")
        if self.engine != "levels":
            raise Unsupported("region_partial_currents needs engine='levels'")
        xp, G = self.xp, self.G
        phi = [np.asarray(asnumpy(result.flux[g]), float).reshape(-1) for g in range(G)]
        fs = sum(self.nsf[g].reshape(-1) * phi[g] for g in range(G)) / float(result.k_eff)
        interfaces, boundaries = {}, {}
        if self._corner:
            # sources with the corner shape of the solution, not the cell averages
            self._corner_follow(phi)
            fission = self._corner_fission(fs, self.nsf)
        # Both schemes return current densities per unit edge length, so the
        # edge length h converts them to currents (checked against the global
        # balance: boundary tally = production/k - absorption in every group,
        # isotropic and P2, step and SCB).
        edge_length = None
        for g in range(G):
            q = self.chi[g].reshape(-1) * fs + self.ss_self[g].reshape(-1) * phi[g]
            for gf in range(G):
                if gf != g and self.scatter[gf][g] is not None:
                    q = q + self.scatter[gf][g].reshape(-1) * phi[gf]
            if self._corner:
                qc = (self._corner_external(g, fission, self.chi, self.scatter)
                      + self._cfield(self.ss_self[g]) * self._cphi[g])
                S = self._corner_moment_source(g, exclude_self=False) if self._aniso else None
                self._corner_sweep(g, qc, S)
            elif self._aniso:
                if self._last_moments is None:
                    raise ValueError("no anisotropic moments: solve() first")
                ang = self._expand(self._moment_source(g, self._last_moments,
                                                       exclude_self=False))
                self._sweep_aniso_dev(g, xp.asarray(q), xp.asarray(ang))
            else:
                self._sweep_dev(g, xp.asarray(q))
            self._sync()
            Jout, Jin = self.partial_currents_from_psi(g, self._bufs["psi"])
            itf, bnd = self.aggregate_partial_currents(region_map, Jout, Jin,
                                                       edge_length=edge_length)
            for store, src in ((interfaces, itf), (boundaries, bnd)):
                for key, (o, n) in src.items():
                    store.setdefault(key, np.zeros((G, 2)))[g] = (o, n)
        return interfaces, boundaries

    def aggregate_partial_currents(self, region_map, Jout, Jin, edge_length=None):
        """Aggregate per-edge partial currents onto equivalence-region surfaces.

        Discontinuity factors live on the interface between two macro-regions
        and boundary coefficients on vacuum boundaries, so the per-edge
        (J_out, J_in) of :meth:`partial_currents_from_psi` must be summed onto
        those surfaces. Returns

            interfaces : {(region_from, region_to): [J_out, J_in]}
            boundaries : {region: [J_out, J_in]}

        keyed by the ORDERED region pair, because the outgoing current from A
        into B is a different quantity from B into A -- each side of an
        interface carries its own factor. Edges interior to one region are
        skipped: they carry no discontinuity.

        ``edge_length`` scales a current density to a current; pass None to use
        the triangle edge length h, which is right for both schemes: the SCB
        fold also returns densities (its h/2 per half-edge is divided out by
        _fold_half_currents). Checked by :meth:`region_partial_currents` against
        the global balance.
        """
        reg = np.asarray(region_map).reshape(self.nr, self.nc, 2)
        Jout = np.asarray(Jout)
        Jin = np.asarray(Jin)
        L = self.h if edge_length is None else float(edge_length)
        act = (np.ones((self.nr, self.nc, 2), bool) if self.active is None
               else np.asarray(self.active, bool).reshape(self.nr, self.nc, 2))
        I, J = np.meshgrid(np.arange(self.nr), np.arange(self.nc), indexing="ij")
        interfaces, boundaries = {}, {}
        for k, (t, di, dj, tn, _n) in enumerate(_EDGES):
            ii, jj = I + di, J + dj
            inside = (ii >= 0) & (ii < self.nr) & (jj >= 0) & (jj < self.nc)
            to = np.full((self.nr, self.nc), -1, dtype=np.int64)     # -1: outer or masked
            to[inside] = np.where(act[ii[inside], jj[inside], tn],
                                  reg[ii[inside], jj[inside], tn], -1)
            use = ((Jout[k] != 0.0) | (Jin[k] != 0.0)) & (to != reg[:, :, t])
            if not use.any():
                continue
            pairs, where = np.unique(np.stack([reg[:, :, t][use], to[use]], axis=1),
                                     axis=0, return_inverse=True)
            sums = [np.bincount(where.reshape(-1), weights=v[k][use] * L, minlength=len(pairs))
                    for v in (Jout, Jin)]
            for (rs, rn), o, n in zip(pairs.tolist(), *sums):
                e = (boundaries.setdefault(rs, [0.0, 0.0]) if rn < 0
                     else interfaces.setdefault((rs, rn), [0.0, 0.0]))
                e[0] += float(o)
                e[1] += float(n)
        return interfaces, boundaries

    def _currents_from_psi_dev(self, psi):
        """``_currents_from_psi`` with the angular reduction on the backend
        (SCB): only the folded half-edge currents (K, 3, 2) leave the device,
        not the angular flux."""
        if self.scheme != "scb" or self.xp is np:
            return self._currents_from_psi(None, psi)
        xp, d, M = self.xp, self._scb, self.M
        K = d["K"]
        if getattr(self, "_oe_dev", None) is None:
            self._oe_dev = xp.asarray(self._lv_oe)                     # (M, K, 3, 2)
            nbr = d["ext_nbr"]
            self._nbr_dev = xp.asarray(np.maximum(nbr, 0))
            self._nbr_ok_dev = xp.asarray(nbr >= 0)
        psi = xp.asarray(psi).reshape(M, 3 * K)
        Jh = xp.zeros((K, 3, 2))
        for m in range(M):
            pm = psi[m]
            nbr_psi = xp.where(self._nbr_ok_dev, pm[self._nbr_dev], 0.0)
            face = xp.where(self._oe_dev[m] > 0, pm.reshape(K, 3)[:, :, None], nbr_psi)
            Jh += (self.w[m] * self.h / 2.0) * self._oe_dev[m] * face
        return self._fold_half_currents(asnumpy(Jh))

    def _step_currents_dev(self, psi):
        """Step ``_currents_from_psi`` on the backend: per edge type, the
        outflow directions take the cell's own angular flux, the inflow ones
        the neighbour's (zero at the boundary), each weighted by w_m Omega.n;
        the angular sum is one contraction per edge type. The host form moved
        the whole angular flux (M x N) off the device per group."""
        xp, M = self.xp, self.M
        if getattr(self, "_j6_dev", None) is None:
            maps = []
            for (t, tn, nic, njc, nbr_act, src_act, (nxv, nyv)) in self._nbr_maps:
                On = self.mu * nxv + self.eta * nyv
                c_out = np.where(On > 0, self.w * On, 0.0)
                c_in = np.where(On > 0, 0.0, self.w * On)
                maps.append((t, tn, xp.asarray(nic), xp.asarray(njc),
                             xp.asarray(nbr_act, dtype=float), xp.asarray(src_act, dtype=float),
                             xp.asarray(c_out), xp.asarray(c_in)))
            self._j6_dev = maps
        psi3 = xp.asarray(psi).reshape(M, self.nr, self.nc, 2)
        J6 = xp.empty((6, self.nr, self.nc))
        for k, (t, tn, nic, njc, nbr_act, src_act, c_out, c_in) in enumerate(self._j6_dev):
            own = xp.tensordot(c_out, psi3[:, :, :, t], axes=1)
            nbr = xp.tensordot(c_in, psi3[:, nic, njc, tn], axes=1) * nbr_act
            J6[k] = (own + nbr) * src_act
        return asnumpy(J6)

    def _scb_currents_dev(self, psi, chunk=131072):
        """SCB ``_currents_from_psi`` on the backend. The half-edge normal of
        a corner face depends only on (triangle type, corner, face), so per
        such family the angular sum is two contractions over the ordinates:
        outflow ordinates weight the corner's own flux, inflow ones the
        neighbour corner's (zero at the boundary), each by w_m Omega.n h/2.
        Cells are processed in chunks to bound the gathered (M, cells)
        block. Only the folded J6 leaves the device."""
        xp, d, M = self.xp, self._scb, self.M
        K = d["K"]
        if getattr(self, "_jh_dev", None) is None:
            extn, nbr, ct = d["ext_n"], d["ext_nbr"], d["ct"]
            fam = []
            for t in (0, 1):
                cells = np.flatnonzero(ct == t)
                if cells.size == 0:
                    continue
                for lc in range(3):
                    for f in range(2):
                        n = extn[cells, lc, f]
                        if not np.allclose(n, n[0], rtol=0.0, atol=1e-14):
                            self._jh_dev = False         # not a structured lattice
                            return None
                        On = self.mu * n[0, 0] + self.eta * n[0, 1]
                        a_out = np.where(On > 0, self.w * On, 0.0) * (self.h / 2.0)
                        a_in = np.where(On > 0, 0.0, self.w * On) * (self.h / 2.0)
                        nb = nbr[cells, lc, f]
                        for a in range(0, cells.size, chunk):
                            sl = slice(a, a + chunk)
                            fam.append((lc, f, xp.asarray(cells[sl]),
                                        xp.asarray(cells[sl] * 3 + lc),
                                        xp.asarray(np.maximum(nb[sl], 0)),
                                        xp.asarray((nb[sl] >= 0).astype(float)),
                                        xp.asarray(a_out), xp.asarray(a_in)))
            self._jh_dev = fam
        if self._jh_dev is False:
            return None
        psi2 = xp.asarray(psi).reshape(M, 3 * K)
        Jh = xp.zeros((K, 3, 2))
        for lc, f, cells, own, nbr, ok, a_out, a_in in self._jh_dev:
            Jh[cells, lc, f] = a_out @ psi2[:, own] + (a_in @ psi2[:, nbr]) * ok
        return self._fold_half_currents(asnumpy(Jh))

    def _currents_from_psi(self, g, psi):
        """Fold the level-swept angular fluxes into the per-cell-edge net
        currents J6 (same convention as _sweep_currents), host-side. With a
        device angular flux, step and (2-D) SCB fold on the device: only J6
        leaves it."""
        M = self.M
        if self.xp is not np and not isinstance(psi, np.ndarray):
            if self.scheme == "step":
                return self._step_currents_dev(psi)
            if self.scheme == "scb" and not self.is3d:
                J6 = self._scb_currents_dev(psi)
                if J6 is not None:
                    return J6
        psi = asnumpy(psi)
        if self.scheme == "step":
            psi3 = psi.reshape(M, self.nr, self.nc, 2)
            J6 = np.zeros((6, self.nr, self.nc))
            for k, (t, tn, nic, njc, nbr_act, src_act, (nxv, nyv)) in \
                    enumerate(self._nbr_maps):
                for m in range(M):
                    On = self.mu[m] * nxv + self.eta[m] * nyv
                    if On > 0:
                        face = psi3[m, :, :, t]
                    else:
                        face = np.where(nbr_act, psi3[m, nic, njc, tn], 0.0)
                    J6[k] += (self.w[m] * On) * np.where(src_act, face, 0.0)
            return J6
        d = self._scb
        K = d["K"]
        psi3 = psi.reshape(M, K, 3)
        nbr = d["ext_nbr"]
        Jh = np.zeros((K, 3, 2))
        for m in range(M):
            oe = (self._lv_oe[m] if self.engine == "levels"
                  else self.mu[m] * d["ext_n"][..., 0] + self.eta[m] * d["ext_n"][..., 1])
            pm = psi3[m]
            nbr_psi = np.where(nbr >= 0, psi[m * 3 * K:][np.maximum(nbr, 0)], 0.0)
            face = np.where(oe > 0, pm[:, :, None], nbr_psi)
            Jh += self.w[m] * oe * (self.h / 2.0) * face
        return self._fold_half_currents(Jh)

    def _sweep(self, g, src_flat, iface_in=None):
        """phi = Sum_m w_m L_Omega^-1 (src * area) for an isotropic source.
        iface_in (SCB only) injects a hybrid incoming flux on interface edges."""
        if self.is3d and self.engine == "lu":
            if self.scheme == "scb":
                return self._sweep_scb_3d(g, src_flat)
            return self._sweep_3d(g, src_flat)
        self._cell_form_only("a sweep with one source per cell")
        self._sweep_count += 1
        if self.engine == "levels":
            if iface_in is not None:
                raise ValueError("engine='levels' does not support the hybrid "
                                 "iface_in coupling; use engine='lu'")
            return self._sweep_levels(g, src_flat)[0]
        if self.scheme == "scb":
            return self._sweep_scb(g, src_flat, iface_in)
        rhs = src_flat * self.area
        rhs = np.where(self._act_flat, rhs, 0.0)
        self._ensure_group(g)
        phi = np.zeros(self.N)
        for m in range(self.M):
            phi += self.w[m] * self._lu(g, m)(rhs)
        return phi

    # ---- transient engine adapter -----------------------------------------
    # The transport time term (1/v) dpsi/dt acts on the *angular* flux, so
    # backward Euler adds theta = 1/(v dt) to Sigma_t (folded in at construction
    # via sigma_t_shift, see __init__) and a per-ordinate source theta*psi_old.
    # TransientSNSolver drives this through the t_* methods only and never
    # interprets psi -- which matters here because the step scheme's psi lives on
    # cells (M, N) while SCB's lives on corner sub-volumes (M, K, nc) -- nc = 3
    # on triangles, 3 or 6 on prisms (axial_corners) -- and the time source
    # must enter each corner balance with its own value.

    T_SHIFT_AT_CONSTRUCTION = True    # the operator is prefactored: shift at build

    @property
    def cmfd_aggregate(self):
        """Deprecated name of :attr:`cmfd_coarsening` (read-only)."""
        return self.cmfd_coarsening

    #: a step is accepted once its last coarse correction is below this times
    #: tol_step (garnet._step_kernel.FixedPointDriver)
    T_CMFD_CORRECTION = 5.0

    @property
    def T_CMFD_STEP(self):
        """Drift-corrected step acceleration (``t_cmfd_factor``): the
        level-scheduled engine (2-D and prisms), whose sweep returns the
        angular flux the face currents are folded from."""
        return self.engine == "levels"

    def _t_require_lu(self):
        if self._aniso:
            refuse(self.grid, "sn", "anisotropic_transient",
                   otherwise="transients with anisotropic scattering need engine='levels' "
                             "(the LU engine's transient path is isotropic)")
        if self.engine != "lu":
            raise Unsupported("this transient path needs engine='lu'")

    def _t_check(self):
        """Which transient path this engine takes: the host LU engine
        (isotropic, 2-D and prisms) or the level-scheduled sweep (2-D and
        prisms, step and SCB, isotropic or P_L, numpy or cupy)."""
        if self.adjoint:
            raise Unsupported("adjoint transients are not implemented")
        if self.engine == "levels":
            return "levels"
        self._t_require_lu()
        return "lu"

    def _sweep_ang(self, g, src_flat, q_ang=None):
        """LU-engine sweep with an optional per-ordinate additive source and the
        full angular flux returned. ``q_ang`` is in the scheme's own layout --
        (M, N) cell values for step, (M, K, 3) corner values for SCB -- so the
        backward-Euler time source enters exactly the unknowns it belongs to.
        Returns (phi (N,), psi) with psi in that same layout.

        Both schemes solve the *same* prefactored per-ordinate operators as the
        steady sweeps; only the right-hand side gains the time source. Covers 2D
        triangles and 3D prisms (``_measure`` is the cell area or prism volume).
        """
        self._t_require_lu()
        return self._lu_sweep_ang(g, src_flat, q_ang)

    def _lu_sweep_ang(self, g, src_flat, q_ang):
        self._sweep_count += 1
        meas = self._measure
        if self.scheme == "scb":
            d = self._scb
            ac, K, nco = d["ac"], d["K"], d.get("nc", 3)
            base = np.repeat(src_flat[ac] * (meas / nco), nco).reshape(K, nco)
            phi = np.zeros(self.N)
            psi = np.empty((self.M, K, nco))
            self._ensure_group(g)
            for m in range(self.M):
                rhs = base if q_ang is None else base + q_ang[m] * (meas / nco)
                p = self._lu(g, m)(rhs.ravel()).reshape(K, nco)
                psi[m] = p
                phi[ac] += self.w[m] * p.mean(1)   # cell flux = mean of corners
            return phi, psi
        self._ensure_group(g)
        phi = np.zeros(self.N)
        psi = np.empty((self.M, self.N))
        for m in range(self.M):
            s = src_flat if q_ang is None else src_flat + q_ang[m]
            p = self._lu(g, m)(np.where(self._act_flat, s * meas, 0.0))
            psi[m] = p
            phi += self.w[m] * p
        return phi, psi

    def t_setup(self, theta):
        """theta is already folded into Sigma_t (sigma_t_shift at construction),
        so only the DSA factors -- which read the shifted Sigma_t -- are built.
        The level-scheduled sweep also gets its per-ordinate time-source
        buffer: per (ordinate, corner) through the interface buffer ``IF`` for
        SCB, per (ordinate, cell) through ``rhs_ang`` for step."""
        path = self._t_check()
        if self.sigma_t_shift is None or not np.allclose(
                self.sigma_t_shift, np.asarray(theta, float).reshape(-1)):
            raise ValueError(
                "tri-S_N transient engine must be constructed with "
                "sigma_t_shift = theta (T_SHIFT_AT_CONSTRUCTION)")
        if path == "levels":
            xp = self.xp
            if self.scheme == "step":
                if "rhs_ang" not in self._bufs:
                    self._bufs["rhs_ang"] = xp.zeros(self.M * self.N)
                self._bufs["tsrc"] = xp.zeros((self.M, self.N))
                self._ang_src = True             # latched before any graph capture
            self._t_dsa = [None] * self.G        # levels: _dsa_factor, lazily
            return
        self._t_dsa = [self._dsa_factor(g) if self.acceleration == "dsa" else None
                       for g in range(self.G)]

    def t_state0(self):
        """Per-group engine state. With anisotropic scattering every group's
        entry is the SAME registry ``{"mom": [moments per group]}``: the P_L
        in-scatter of group g needs the latest moments of all groups, which the
        driver never sees (it carries only scalar fluxes and angular fluxes)."""
        if self._aniso or self._corner:         # corner form: its corner fluxes too
            reg = {"mom": [None] * self.G}
            if self._corner:
                reg["phi"] = [None] * self.G
            return [reg] * self.G
        return [None] * self.G          # vacuum/periodic fold into L_Omega

    def t_scale(self, state, factor):
        """The driver rescaled the flux iterate (critical normalization or
        whole-core rebalance): scale the engine-held moments with it."""
        if state and state[0] is not None:
            for key, held in state[0].items():
                state[0][key] = [None if m is None else m * factor for m in held]

    def t_prolong(self, state, phi_old, phi_new):
        """The driver replaced the scalar-flux iterate by a coarse (CMFD)
        solution: rescale the engine-held higher moments cell by cell with the
        scalar flux, as the steady CMFD does."""
        if not (state and state[0] is not None):
            return
        if self._corner:
            self._corner_bind(state[0])
            self._corner_follow(phi_new)
            return
        xp, reg = self.xp, state[0]
        for g, m in enumerate(reg["mom"]):
            if m is None:
                continue
            a = xp.asarray(phi_old[g]).reshape(-1)
            b = xp.asarray(phi_new[g]).reshape(-1)
            ratio = xp.where(xp.abs(a) > 1e-300, b / xp.where(xp.abs(a) > 1e-300, a, 1.0), 1.0)
            reg["mom"][g] = m * ratio[None, :]

    def t_seed_psi(self, g, src, state):
        """Angular flux of the converged steady source -- the first step's
        psi_old. Called on the *unshifted* engine (the driver builds the shifted
        marching instance afterwards), so these sweeps use the true steady
        Sigma_t; only the psi layout is shared between the two instances. With
        P_L scattering the steady solve's moments supply the anisotropic part
        of the source and seed the moment registry."""
        self._t_check()
        psi = self.steady_psi(g, src)
        if self._corner:
            state["phi"][g] = self._cphi[g].copy()
            if self._aniso:
                state["mom"][g] = self._cmom[g].copy()
        elif self._aniso:
            state["mom"][g] = self.xp.asarray(np.asarray(self._last_moments[g], float))
        return psi, state

    def steady_psi(self, g, src, other=None):
        """Angular flux of group g from one sweep of its converged steady
        source: ``src`` (N,) isotropic, plus the P_L scattering of the last
        solve's moments. Every steady engine, forward or adjoint (then
        psi~(O) = psi+(-O)), in the engine's layout: (M, N) for step, (M,
        active cells, corners) for SCB."""
        if self._corner:
            if self._cphi is None:
                raise RuntimeError("the angular flux needs a converged steady solve")
            S = self._corner_moment_source(g, exclude_self=False) if self._aniso else None
            psi = self._corner_sweep(g, self._corner_source(
                g, src, include_self=True, other=other), S)[2]
            return psi.reshape(self.M, self._scb["K"], self._nco).copy()
        S = None
        if self._aniso:
            if self._last_moments is None:
                raise RuntimeError("the angular flux needs a converged steady solve")
            S = self._moment_source(g, self._last_moments, exclude_self=False)
        if self.engine == "lu":
            ang = None if S is None else self._expand(S)
            if ang is not None and self.scheme == "scb":     # flat over the corners
                ang = ang[:, self._scb["ac"], None]
            return self._lu_sweep_ang(g, np.asarray(src).reshape(-1), ang)[1]
        xp = self.xp
        ang = None if S is None else self._expand(xp.asarray(S))
        _, psi = self._t_sweep(g, xp.asarray(src, dtype=float).reshape(-1), ang,
                               time_source=False)
        return psi.copy()

    # -- levels path --------------------------------------------------------
    def _scat_l_dev(self):
        """Device copies of the P_L scattering moment fields (lazy)."""
        if self._scat_dev is None:
            xp = self.xp
            self._scat_dev = [[[None if c is None else xp.asarray(c) for c in row]
                               for row in sl] for sl in self._scat_l]
        return self._scat_dev

    def _moment_source_dev(self, g, mom, exclude_self):
        """``_moment_source`` on the backend, from backend moments."""
        xp, sl = self.xp, self._scat_l_dev()
        S = xp.zeros((len(self._mom_l), self.N))
        for gf in range(self.G):
            if (exclude_self and gf == g) or mom[gf] is None:
                continue
            for j, l in enumerate(self._mom_l):
                c = sl[l - 1][gf][g]
                if c is not None:
                    S[j] += c * mom[gf][j]
        return S

    def _t_sweep(self, g, src_dev, ang_dev, time_source=True):
        """One level-scheduled sweep for the transient: isotropic source
        ``src_dev`` (N,), optional angular scattering source ``ang_dev`` (M, N)
        and -- when ``time_source`` -- the per-ordinate time source already
        written to the IF (SCB) or tsrc (step) buffer by ``t_solve_group``.
        Returns (phi (N,), psi) as backend arrays; psi is the (M, K, nc) corner
        (SCB; nc = 3 on triangles, 3 x axial_corners on prisms) or (M, N) cell
        (step) angular flux, a reused buffer."""
        self._sweep_count += 1
        xp, bufs, M, N = self.xp, self._bufs, self.M, self.N
        meas = self._measure
        if self.scheme == "step":
            if "rhs_ang" not in bufs:
                bufs["rhs_ang"] = xp.zeros(M * N)
            R = bufs["rhs_ang"].reshape(M, N)
            R[...] = src_dev[None, :]
            if ang_dev is not None:
                R += ang_dev
            if time_source:
                R += bufs["tsrc"]
            R *= meas
            R *= self._act_flat_dev[None, :]
            saved = self._ang_src
            self._ang_src = True
            try:
                self._levels_exec(g, False)
            finally:
                self._ang_src = saved
            return bufs["phiM"].ravel(), bufs["psi"].reshape(M, N)
        ac, K, nco = self._ac_dev, self._scb["K"], self._scb.get("nc", 3)
        if self._aniso:
            R = bufs["rhs_ang"].reshape(M, K)
            R[...] = xp.take(src_dev, ac)[None, :]
            if ang_dev is not None:
                R += xp.take(ang_dev, ac, axis=1)
            R *= (meas / nco)
        else:
            xp.take(src_dev, ac, out=bufs["rhs"])
            bufs["rhs"] *= (meas / nco)
        if not time_source:
            bufs["IF"].fill(0.0)
        self._levels_exec(g, True)
        pf = bufs["phiN"]
        pf.fill(0.0)
        pf[ac] = bufs["phk"].ravel()
        return pf, bufs["psi"].reshape(M, K, nco)

    def _t_moments(self, psi):
        """Flux moments (J, N) of a transient sweep's angular flux."""
        xp = self.xp
        if self.scheme == "step":
            return self._Rw_dev @ psi
        mom = xp.zeros((len(self._mom_l), self.N))
        mom[:, self._ac_dev] = (self._Rw_dev / self._scb.get("nc", 3)) @ self._bufs["mk"]
        return mom

    def _t_time_source(self, g, psi_old):
        """Write the backward-Euler time source theta * psi_old into the sweep's
        per-ordinate buffer: per (ordinate, cell) for step, per (ordinate,
        corner) for SCB -- each corner balance gets its own value."""
        theta = float(self.sigma_t_shift[g])
        bufs = self._bufs
        if self.scheme == "step":
            self.xp.multiply(psi_old, theta, out=bufs["tsrc"])
        else:
            nco = self._scb.get("nc", 3)                 # corner measure: cell / nc
            bufs["IF"][...] = (psi_old * (theta * self._measure / nco)).reshape(
                self.M * self._scb["K"], nco)

    def _t_solve_group_levels(self, g, qext, psi_old, tol, phi0, state):
        xp = self.xp
        self._t_time_source(g, psi_old)
        qf = xp.asarray(qext).reshape(-1)
        ss = xp.asarray(self.ss_self[g].reshape(-1))
        phi = (xp.zeros(self.N) if phi0 is None
               else xp.asarray(phi0, dtype=float).reshape(-1).copy())
        aniso = self._aniso
        if aniso:
            reg = state
            S_ext = self._moment_source_dev(g, reg["mom"], exclude_self=True)
            sl = self._scat_l_dev()
            selfl = [(j, sl[l - 1][g][g]) for j, l in enumerate(self._mom_l)
                     if sl[l - 1][g][g] is not None]
            mom = (xp.zeros((len(self._mom_l), self.N)) if reg["mom"][g] is None
                   else reg["mom"][g])

            def angular(mom):
                S = S_ext.copy()
                for j, c in selfl:
                    S[j] += c * mom[j]
                return self._expand(S)
        accelerate = self.acceleration == "dsa"
        fac = self._dsa_factor(g) if accelerate else None
        prev, bad = None, 0
        for _ in range(self.max_inner):
            half, psi = self._t_sweep(g, qf + ss * phi, angular(mom) if aniso else None)
            half = half.copy()
            new = half + fac(ss * (half - phi)) if accelerate else half
            d = float(xp.max(xp.abs(new - phi)))
            if aniso:
                mom_new = self._t_moments(psi)
                d = max(d, float(xp.max(xp.abs(mom_new - mom))))
                mom = mom_new
            scale = max(float(xp.max(xp.abs(new))), 1e-300)
            phi = new
            if d <= tol * scale:
                break
            if accelerate:                       # same watchdog as the steady solve
                if prev is not None and d > prev:
                    bad += 1
                    if bad >= 3:
                        accelerate = False
                else:
                    bad = 0
                prev = d
        # DSA moves phi off the last sweep, so re-sweep at the converged flux to
        # return an angular flux consistent with it (psi_old of the next step).
        _, psi = self._t_sweep(g, qf + ss * phi, angular(mom) if aniso else None)
        psi = psi.copy()
        if aniso:
            reg["mom"][g] = self._t_moments(psi)
        return phi.reshape(self.grid.shape), psi, state

    def t_cell_to_psi(self, field):
        """A cell field broadcast to the transient angular-flux layout: (M, N)
        cell values for step, (M, K, nc) corner values for SCB (each corner of
        an active cell takes the cell's value; broadcast over the corner
        axis); on the level engine's backend, on the host for LU."""
        xp = self.xp if self._t_check() == "levels" else np
        f = xp.asarray(field, dtype=float).reshape(-1)
        if self.scheme == "scb":
            return f[xp.asarray(self._scb["ac"])][None, :, None]
        return f[None, :]

    def t_source_psi(self, g, iso, state, other=None):
        """The isotropic emission ``iso`` (by cell) of group g at the current
        state in the layout of :meth:`t_cell_to_psi`, for the theta-method's
        restart at an event; in the corner form as every corner has it
        (``other``: :meth:`_corner_source`). The jump of P_L scattering is left
        out: it moves the current at once, which Crank-Nicolson reflects at
        every step instead of damping (no positive solution with it, 4e-4
        without, after +30 % P1 scattering in the fuel)."""
        if not self._corner:
            return self.t_cell_to_psi(iso)
        self._corner_bind(state)
        shape = (-1, self._scb["K"], self._nco)
        return self._corner_source(g, iso, include_self=True, other=other).reshape(shape)

    def t_solve_group(self, g, qext, psi_old, tol, phi0, state):
        """DSA-accelerated within-group solve for one backward-Euler step, with
        the per-ordinate time source theta*psi_old held fixed. Mirrors the
        Cartesian engine; the boundary is folded into the operator, so there is
        no boundary fixed point. On the level-scheduled engine the whole
        iteration stays on the backend, with P_L scattering if configured."""
        if self._corner:
            return self._t_solve_group_corner(g, qext, psi_old, tol, phi0, state)
        if self._t_check() == "levels":
            return self._t_solve_group_levels(g, qext, psi_old, tol, phi0, state)
        theta = float(self.sigma_t_shift[g])
        q_ang = theta * psi_old
        qf = np.asarray(qext).reshape(-1)
        ss = self.ss_self[g].reshape(-1)
        fac = self._t_dsa[g]
        phi = (np.zeros(self.N) if phi0 is None
               else np.asarray(phi0).reshape(-1).copy())
        accelerate = fac is not None
        prev, bad = None, 0
        for _ in range(self.max_inner):
            half, _ = self._sweep_ang(g, ss * phi + qf, q_ang)
            new = half + fac(ss * (half - phi)) if accelerate else half
            d = float(np.max(np.abs(new - phi)))
            scale = max(float(np.max(np.abs(new))), 1e-300)
            phi = new
            if d <= tol * scale:
                break
            if accelerate:                       # same watchdog as the steady solve
                if prev is not None and d > prev:
                    bad += 1
                    if bad >= 3:
                        accelerate = False
                else:
                    bad = 0
                prev = d
        # DSA moves phi off the last sweep, so re-sweep at the converged flux to
        # return an angular flux consistent with it (this psi is psi_old next step).
        _, psi = self._sweep_ang(g, ss * phi + qf, q_ang)
        return phi.reshape(self.grid.shape), psi, state

    def t_cmfd_factor(self, g, src, psi_old, state):
        """One transient sweep of group g -- isotropic source ``src``, the P_L
        source from the engine-held moments, the time source theta * psi_old --
        folded into the face currents and the group's drift-corrected coarse
        operator. The operator reads the theta-shifted Sigma_t of this engine,
        so it is the backward-Euler step's coarse balance (TransientSNSolver's
        ``_cmfd_step``). On prisms the currents are those of the steady prism
        CMFD (``_faces_3d``: three lateral faces and two axial caps per cell)
        and the operator is ``_cmfd_matrix_3d``."""
        if self._t_check() != "levels":
            raise Unsupported("transient CMFD needs the levels engine")
        xp = self.xp
        tm = self.t_cmfd_times = getattr(self, "t_cmfd_times", {})
        t0 = time.perf_counter()
        if self._corner:
            phi, psi = self._t_corner_sweep(g, src, psi_old, state)
        else:
            self._t_time_source(g, psi_old)
            ang = None
            if self._aniso:
                ang = self._expand(self._moment_source_dev(g, state["mom"], exclude_self=False))
            phi, psi = self._t_sweep(g, xp.asarray(src, dtype=float).reshape(-1), ang)
        p = asnumpy(phi).copy()
        t1 = time.perf_counter()
        if self.is3d:
            currents = (self._fold_currents_scb_3d(psi, xp) if self.scheme == "scb"
                        else self._fold_currents_3d(asnumpy(psi).reshape(self.M, self.N)))
            t2 = time.perf_counter()
            A = self._cmfd_matrix_3d(g, p, currents)
        else:
            J6 = self._currents_from_psi_dev(psi.reshape(-1))
            t2 = time.perf_counter()
            A = self._cmfd_matrix(g, p, J6)
        t3 = time.perf_counter()
        solve = None if self.cmfd_two_level > 1 else factorized(A.tocsc())
        t4 = time.perf_counter()
        for k, v in (("sweep", t1 - t0), ("currents", t2 - t1), ("assembly", t3 - t2),
                     ("factorization", t4 - t3)):
            tm[k] = tm.get(k, 0.0) + v
        # host LU (the driver's coarse step runs on the host) plus the matrix,
        # so the driver can solve the coupled multigroup step with GMRES
        return CoarseGroupFactor(solve, A)

    def _cmfd_aggregation(self, b=None):
        """Coarse cells for the aggregated transient CMFD, built once: b x b
        rhombus blocks (2 b^2 triangles) split, on request, by material and into connected
        pieces (the coarse faces and their currents: the shared
        :class:`garnet._coarse_cmfd.CoarseMeshCMFD`, :meth:`_t_coarse_cmfd`)."""
        b = self.cmfd_coarsening if b is None else int(b)
        cache = getattr(self, "_agg_by_b", {})
        self._agg_by_b = cache
        if b in cache:
            return cache[b]
        if self.is3d:
            # prisms (the two-grid preconditioner only; the coarse step takes
            # _coarse_fmap): the blocks of every layer apart. Lateral coupling
            # is the strong one (triangles are small against the layers), so
            # only the plane is coarsened and Jacobi smooths the axial part.
            i, j, _, k = np.indices(self.grid.shape)
            nb = -(-self.grid.shape[1] // b)
            key = (((i // b) * nb + j // b) * self.grid.shape[3] + k).ravel()
            act = np.asarray(self._act_flat)
            agg = np.full(self.N, -1)
            agg[act] = np.unique(key[act], return_inverse=True)[1]
            NC = int(agg.max()) + 1
            cache[b] = dict(agg=agg, NC=NC,
                            count=np.bincount(agg[act], minlength=NC).astype(float))
            return cache[b]
        from scipy.sparse.csgraph import connected_components
        N, nr, nc = self.N, self.nr, self.nc
        cell, act = self._cell, self._act_flat
        ii, jj, _ = np.meshgrid(np.arange(nr), np.arange(nc), np.arange(2), indexing="ij")
        block = ((ii // b) * ((nc + b - 1) // b) + (jj // b)).reshape(-1)
        # Aggregates may mix materials: the coarse coefficients are flux-
        # weighted from the iterate and the drift terms reproduce the transport
        # currents, so the fixed point is unchanged. Splitting by material (as
        # OpenSN does) shatters them in a pin-resolved core: HP-MR refine 32,
        # b = 4 gives 125 792 aggregates split against 10 849 unsplit (coarse
        # LU 500 s against about 1 s).
        mat = self._mmap0 if self.cmfd_split_material else np.zeros_like(self._mmap0)
        key = np.unique(np.stack([block, mat]), axis=1, return_inverse=True)[1].ravel()
        rows, cols = [], []
        for (t, tn, nic, njc, nbr_act, src_act, _) in self._nbr_maps:
            s_, n_ = cell[:, :, t].reshape(-1), cell[nic, njc, tn].reshape(-1)
            ok = (src_act & nbr_act).reshape(-1)
            ok &= key[s_] == key[n_]
            rows.append(s_[ok])
            cols.append(n_[ok])
        graph = sp.csr_matrix((np.ones(sum(r.size for r in rows)),
                               (np.concatenate(rows), np.concatenate(cols))), shape=(N, N))
        _, lab = connected_components(graph, directed=False)
        agg = np.full(N, -1)
        agg[act] = np.unique(lab[act], return_inverse=True)[1]
        NC = int(agg.max()) + 1
        count = np.bincount(agg[act], minlength=NC).astype(float)
        cache[b] = dict(agg=agg, NC=NC, count=count)
        return cache[b]

    def _t_coarse_cmfd(self):
        """The coarse-mesh CMFD of the transient step (built on first use,
        again after ``t_update_materials``): the step aggregation
        (:meth:`_cmfd_aggregation`: b x b rhombus blocks, split into
        connected pieces and, with ``cmfd_split_material``, by material) as a
        :class:`garnet._coarse_cmfd.CoarseMeshCMFD` over the triangle face
        families, on this engine's cell data (built with the step's collision
        shift). Always on the host: the step is one direct LU."""
        if getattr(self, "_t_ccmfd", None) is None:
            from ._cmfd_2d1d import prism_families, triangle_families
            from ._coarse_cmfd import CoarseMeshCMFD
            if self.is3d:
                # prisms: the steady coarse CMFD's blocks (b x b rhombi x
                # cmfd_coarsening_z layers), not split by material
                fmap, fam = self._coarse_fmap(), list(prism_families(self))
            else:
                fmap, fam = self._cmfd_aggregation()["agg"], list(triangle_families(self))
            self._t_ccmfd = CoarseMeshCMFD(self, self, fmap, fam, backend="host")
        return self._t_ccmfd

    def t_cmfd_coarse(self, S, phi, ctx):
        """One CMFD step on aggregated coarse cells (``cmfd_coarsening`` = b):
        a transient sweep per group (time source, P_L source) for the face
        currents, then the coarse step shared with the Cartesian engine,
        :meth:`garnet._coarse_cmfd.CoarseMeshCMFD.transient_step`
        (flux-weighted restriction, area-averaged face currents with a fitted
        drift and the thick-cell damping, one direct LU of the coupled
        multigroup coarse step, multiplicative prolongation). Returns
        (fission source, fine scalar flux (G, N)) or None (skip).

        Until 2026-12-27 the coarse operator was assembled here, with the
        face coupling over the aggregate-centroid distance (now the coarse
        class's d = (V_A + V_B) / (2 S_AB)): same fixed point; on the HP-MR
        2-D assembly (refine 4, S2x4, 3 steps of 10 ms, tol_step 1e-8) the
        same sweeps per step (b = 2: 18/18/17 against 18/17/17; b = 4:
        28/27/26 both) and powers within 2e-8."""
        xp, G = self.xp, self.G
        tm = self.t_cmfd_times = getattr(self, "t_cmfd_times", {})
        t0 = time.perf_counter()
        P, J = [], []
        for g in range(G):
            q = ctx["w_fis"][g] * S + ctx["dsrc"][g]
            for gf in range(G):
                s_ = ctx["scatter"][gf][g]
                if gf != g and s_ is not None:
                    q = q + s_ * phi[gf]
            src = xp.asarray(ctx["ss"][g] * phi[g] + q, dtype=float).reshape(-1)
            if self._corner:
                p, psi = self._t_corner_sweep(g, src, ctx["psi_old"][g], ctx["state"][g])
            else:
                self._t_time_source(g, ctx["psi_old"][g])
                ang = None
                if self._aniso:
                    ang = self._expand(self._moment_source_dev(g, ctx["state"][g]["mom"],
                                                               exclude_self=False))
                p, psi = self._t_sweep(g, src, ang)
            P.append(asnumpy(p).copy())
            if not self.is3d:
                J.append(asnumpy(self._currents_from_psi_dev(psi.reshape(-1))))
            elif self.scheme == "scb":       # prisms: the faces of t_cmfd_factor
                J.append([asnumpy(j) for j in self._fold_currents_scb_3d(psi, xp)])
            else:
                J.append(self._fold_currents_3d(asnumpy(psi).reshape(self.M, self.N)))
        t1 = time.perf_counter()
        coarse = self._t_coarse_cmfd()
        out = coarse.transient_step(P, J, ctx)
        self.t_cmfd_reject = coarse.reject
        tm["sweeps"] = tm.get("sweeps", 0.0) + t1 - t0
        tm["coarse step"] = tm.get("coarse step", 0.0) + time.perf_counter() - t1
        if out is None:
            return None
        S_new, X = out
        return xp.asarray(S_new.reshape(asnumpy(S).shape)), X

    def t_cmfd_two_level_solve(self, facs, ph, S, ctx):
        """The transient CMFD step on the triangles solved by GMRES on the
        backend, preconditioned by a two-grid cycle (``cmfd_two_level`` = b):
        damped Jacobi smoothing on the triangle system, and a correction on
        b x b aggregates by Galerkin projection with flux-shaped prolongation
        (each triangle's share of its aggregate follows the current flux
        ``ph``); the aggregated multigroup system is factorized once on the
        host. Products, smoothing and Krylov vectors stay on the device; only
        the aggregated correction (G x NC values) crosses to the host LU.
        Returns ((fission source, fine flux (G, N)) or None, iterations)."""
        from .linalg import clip_roundoff_negatives, gmres
        xp = self.xp
        if xp is np:
            spm = sp
        else:
            import cupyx.scipy.sparse as spm
        a = self._cmfd_aggregation(self.cmfd_two_level)
        agg, NC = a["agg"], a["NC"]
        cells = np.flatnonzero(self._act_flat)
        G, N = len(facs), facs[0].matrix.shape[0]
        nsf, w_fis, sc, k0 = ctx["nsf_h"], ctx["w_fis_h"], ctx["scatter_h"], ctx["k0"]
        tiny = 1e-300
        # flux-shaped piecewise-constant prolongation P_g (N x NC), host
        Pg, Pv = [], []
        for g in range(G):
            mean = np.bincount(agg[cells], weights=ph[g][cells], minlength=NC) / a["count"]
            v = ph[g][cells] / np.maximum(mean[agg[cells]], tiny)
            Pv.append(v)
            Pg.append(sp.csr_matrix((v, (cells, agg[cells])), shape=(N, NC)))
        rows, cols, vals = [], [], []
        for g in range(G):
            Ac = (Pg[g].T @ facs[g].matrix @ Pg[g]).tocoo()
            rows.append(g * NC + Ac.row)
            cols.append(g * NC + Ac.col)
            vals.append(Ac.data)
            for gp in range(G):
                d = -w_fis[g][cells] * nsf[gp][cells] / k0
                s_ = sc[gp][g]
                if gp != g and s_ is not None:
                    d = d - s_[cells]
                if not np.any(d):
                    continue
                rows.append(g * NC + np.arange(NC))
                cols.append(gp * NC + np.arange(NC))
                vals.append(np.bincount(agg[cells], weights=Pv[g] * d * Pv[gp], minlength=NC))
        lu = splu(sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                                shape=(G * NC, G * NC)).tocsc())
        # device copies
        A_d = [spm.csr_matrix(f.matrix) for f in facs]
        P_d = [spm.csr_matrix(m_) for m_ in Pg]
        PT_d = [spm.csr_matrix(m_.T.tocsr()) for m_ in Pg]
        dinv = xp.asarray(np.concatenate([1.0 / f.matrix.diagonal() for f in facs]))
        nsf_d = [xp.asarray(x) for x in nsf]
        wf_d = [xp.asarray(x) for x in w_fis]
        sc_d = [[None if (gf == g or sc[gf][g] is None) else xp.asarray(sc[gf][g])
                 for g in range(G)] for gf in range(G)]
        b = xp.asarray(np.concatenate([ctx["dsrc_h"][g] + ctx["theta"][g] * ctx["phi_old_h"][g]
                                       for g in range(G)]))
        omega = 0.7

        def matvec(x):
            X = x.reshape(G, N)
            F = nsf_d[0] * X[0]
            for g in range(1, G):
                F = F + nsf_d[g] * X[g]
            F = F / k0
            out = xp.empty_like(X)
            for g in range(G):
                y = A_d[g] @ X[g] - wf_d[g] * F
                for gf in range(G):
                    if sc_d[gf][g] is not None:
                        y = y - sc_d[gf][g] * X[gf]
                out[g] = y
            return out.reshape(-1)

        def precond(r):
            z = omega * dinv * r
            rr = (r - matvec(z)).reshape(G, N)
            rc = xp.concatenate([PT_d[g] @ rr[g] for g in range(G)])
            ec = xp.asarray(lu.solve(asnumpy(rc))).reshape(G, NC)
            z = z + xp.concatenate([P_d[g] @ ec[g] for g in range(G)])
            return z + omega * dinv * (r - matvec(z))

        x0 = xp.asarray(np.concatenate(ph))
        x, its = gmres(matvec, b, x0, dinv, xp, rtol=ctx["coarse_rtol"], maxiter=400,
                       precond=precond, restart=40, raise_on_fail=False)
        res = float(xp.linalg.norm(b - matvec(x)))
        if not res <= 10.0 * ctx["coarse_rtol"] * float(xp.linalg.norm(b)):
            return None, its
        X = asnumpy(x).reshape(G, N)
        S_new = sum(nsf[g] * X[g] for g in range(G)) / k0
        if not np.all(np.isfinite(S_new)) or np.any(S_new < 0.0):
            return None, its
        S_out = xp.asarray(S_new.reshape(asnumpy(S).shape))
        # most negative coarse flux relative to its group maximum (diagnostic:
        # a negative entry sends back the source alone, see _cmfd_step)
        self.t_cmfd_xmin = float(min(X[g].min() / max(X[g].max(), tiny) for g in range(G)))
        # round-off negatives (min X / max X ~ -1e-15 .. -1e-12) are zeroed and
        # the coarse flux is still prolonged: falling back to the source alone
        # for them cost 21 instead of 3 sweeps per step (refine 32, b = 8)
        return ((S_out, X) if clip_roundoff_negatives(X) else S_out), its

    def t_can_update(self):
        """Whether ``t_update_materials`` applies (the levels engine, 2-D and
        prisms)."""
        return self.engine == "levels" and not self.adjoint

    def t_update_materials(self, materials, material_map=None, mix_material=None,
                           mix_weight=None):
        """Replace the cross sections in place (a moving control, e.g. a
        rotating drum's absorber blend) without rebuilding the engine: the
        cell fields, the P_L tables, the sweep's per-level corner inverses
        (refreshed IN PLACE so captured CUDA graphs stay valid) and the DSA
        factors (rebuilt on next use). The level-scheduled engine only: the LU
        engine would have to refactorize every (group, ordinate) operator."""
        if self.engine != "levels":
            raise Unsupported("t_update_materials needs the levels engine")
        if self.adjoint:
            raise Unsupported("adjoint transients are not implemented")
        mats = [materials] if isinstance(materials, Material) else list(materials)
        if mats[0].n_groups != self.G:
            raise ValueError("the group count cannot change")
        mmap = (np.zeros(self.grid.shape, int) if material_map is None
                else np.asarray(material_map).reshape(self.grid.shape))
        self._set_fields(mats, mmap, mix_material, mix_weight)
        if self._aniso:
            self._set_aniso_tables(mats, mmap, mix_material, mix_weight)
        self._dsa_fac = [None] * self.G
        if hasattr(self, "_t_dsa"):
            self._t_dsa = [None] * self.G
        self._t_ccmfd = None            # the coarse step CMFD reads the fields
        if self._corner:
            self._cfield_cache.clear()
        self._refresh_lv_tables()

    # ---- simple corner balance (SCB), second-order ------------------------
    # ---- the corner form of SCB (scb_form="corner") ---------------------------
    # State: the scalar flux of every corner, _cphi[g] (K nc,), and the higher
    # flux moments _cmom[g] (J, K nc), on the sweep's backend. The cell averages
    # go to DSA, CMFD and the outer iteration, which stay on cells; whatever
    # they do to a cell's flux, its corners are scaled with (_corner_follow).
    # In a time step the state is the stepper's (t_state0: "phi", "mom"), bound
    # to these attributes at every call; the stepper itself knows cells only, and
    # _corner_source spreads its cell sources over the corners.
    _cphi = _cmom = None

    def _cell_form_only(self, what):
        if self._corner:
            raise Unsupported(f"scb_form='corner' takes a source per corner: {what} needs "
                              "scb_form='cell'")

    def _mean_faces(self, B, flow, wloc, xp):
        """Corner blocks B (..., K, nc, nc) from the average of two corners on
        the lateral internal faces to the mean of the triangle's three
        (within an axial half). The adjoint takes the transpose of the
        reversed direction's block, so that its k is the forward one: unlike
        the two-corner average the mean is not symmetric. ``flow`` (..., K, nc, 2) is Omega.n times the
        face area, ``wloc`` the corner behind each face."""
        rK = xp.arange(B.shape[-3])
        for cc in range(B.shape[-1]):
            low = 3 * (cc // 3)
            net = flow[..., cc, :].sum(-1)
            # adjoint: + net turns the outflow on the diagonal into the inflow
            B[..., cc, cc] += (0.5 if self.adjoint else -0.5) * net
            for f in range(2):
                B[..., rK, cc, xp.asarray(wloc[:, cc, f])] -= 0.5 * flow[..., cc, f]
            for other in range(low, low + 3):
                if self.adjoint:
                    B[..., cc, other] -= flow[..., other, :].sum(-1) / 3.0
                else:
                    B[..., cc, other] += net / 3.0

    def _setup_corner_form(self):
        xp = self.xp if self.engine == "levels" else np
        d = self._scb
        self._cxp, self._nco = xp, d.get("nc", 3)
        self._cac = xp.asarray(d["ac"])
        self._cw = xp.asarray(self.w)
        self._cfield_cache = {}
        size = d["K"] * self._nco
        if self.engine == "levels":
            if self._aniso:
                self._bufs["rhs_ang"] = xp.zeros(self.M * size)
            else:
                self._bufs["rhs"] = xp.zeros((d["K"], self._nco))

    def _cfield(self, values):
        """A cell field (N,) on the corners (K nc,), kept on the backend."""
        # by address: self.nsf[g] is a new view at every call (the entry keeps
        # the memory alive, so an address is not used twice)
        values = np.asarray(values)
        key = (values.__array_interface__["data"][0], values.shape, values.strides)
        if key not in self._cfield_cache:
            self._cfield_cache[key] = (values, self._cxp.repeat(
                self._cxp.asarray(values.astype(float).reshape(-1))[self._cac], self._nco))
        return self._cfield_cache[key][1]

    def _corner_mean(self, x):
        """Cell averages (N,) of a corner field."""
        out = self._cxp.zeros(self.N)
        out[self._cac] = x.reshape(-1, self._nco).mean(1)
        return out

    def _corner_spread(self, x):
        """A backend cell field (N,) repeated over the corners."""
        return self._cxp.repeat(x[self._cac], self._nco)

    def _corner_sweep(self, g, q, S=None, q_time=None):
        """One sweep with the isotropic source ``q`` (K nc,) and the moment
        source ``S`` (J, K nc), per volume: corner flux, corner moments (None
        without P_L) and the angular flux (levels: a reused buffer).
        ``q_time``: a source per ordinate and corner besides, (M, K, nc) per
        volume; levels: True for the one :meth:`_t_time_source` prepared."""
        self._sweep_count += 1
        xp, M, volume = self._cxp, self.M, self._measure / self._nco
        ang = None if S is None else self._expand(S)
        if self.engine == "levels":
            if self._aniso:
                R = self._bufs["rhs_ang"].reshape(M, -1)
                R[...] = q[None, :]
                if ang is not None:
                    R += ang
                R *= volume
            else:
                xp.multiply(q.reshape(-1, self._nco), volume, out=self._bufs["rhs"])
            self._levels_exec(g, q_time is not None)
            psi = self._bufs["psi"].reshape(M, -1)
        else:
            if q_time is not None:
                q_time = q_time.reshape(M, -1)
                ang = q_time if ang is None else ang + q_time
            self._ensure_group(g)
            psi = np.stack([self._lu(g, m)((q if ang is None else q + ang[m]) * volume)
                            for m in range(M)])
        mom = None
        if self._aniso:
            mom = (self._Rw if xp is np else self._Rw_dev) @ psi
        return self._cw @ psi, mom, psi

    def _corner_moment_source(self, g, exclude_self):
        """P_L in-scattering into group g (J, K nc) from the current moments."""
        S = self._cxp.zeros((len(self._mom_l), self._scb["K"] * self._nco))
        for gf in range(self.G):
            if (exclude_self and gf == g) or self._cmom[gf] is None:
                continue
            for j, l in enumerate(self._mom_l):
                c = self._scat_l[l - 1][gf][g]
                if c is not None:
                    S[j] += self._cfield(c) * self._cmom[gf][j]
        return S

    def _corner_start(self, phi):
        """Corner state of a cell-flux guess."""
        xp = self._cxp
        self._cphi = [self._corner_spread(xp.asarray(p, dtype=float)) for p in phi]
        self._cmom = ([xp.zeros((len(self._mom_l), p.size)) for p in self._cphi]
                      if self._aniso else None)

    def _corner_shape(self, nsf):
        """The current corner fluxes' production over its cell mean (1 where
        the cell has none), or the one a time step's source imposes
        (:meth:`t_corner_impose`)."""
        xp = self._cxp
        if self._cshape is not None:
            return self._cshape
        shape = sum(self._cfield(nsf[g]) * self._cphi[g] for g in range(self.G)
                    if self._cphi[g] is not None)
        if np.ndim(shape) == 0:                  # no corner flux yet
            return 1.0
        mean = self._corner_spread(self._corner_mean(shape))
        ok = xp.abs(mean) > 1e-300
        return xp.where(ok, shape / xp.where(ok, mean, 1.0), 1.0)

    def _corner_fission(self, fs, nsf):
        """The cell fission source ``fs`` spread over the corners with the
        shape of the current corner flux's production."""
        return (self._corner_spread(self._cxp.asarray(asnumpy(fs), dtype=float))
                * self._corner_shape(nsf))

    def _corner_bind(self, state):
        """Take a time step's corner state (:meth:`t_state0`) as the current one."""
        self._cphi, self._cmom = state["phi"], state["mom"]

    def _corner_source(self, g, src, include_self=False, other=None):
        """The cell source ``src`` (N,) of group g on the corners. The scattering
        in it (``include_self``: within the group too) is that of the current
        corner fluxes; ``other`` (K nc,) is a further corner source it contains
        the mean of. The rest is emission, prompt or delayed, and takes the
        shape of the current production: the cell mean of the result is ``src``
        whatever the corner fluxes, and at a steady state the source is the
        steady solve's."""
        known = 0.0 if other is None else other
        for gf in range(self.G):
            c = self.ss_self[g] if gf == g else self.scatter[gf][g]
            if c is None or self._cphi[gf] is None or (gf == g and not include_self):
                continue
            known = known + self._cfield(c) * self._cphi[gf]
        rest = self._cxp.asarray(src, dtype=float).reshape(-1)
        if np.ndim(known):
            rest = rest - self._corner_mean(known)
        return self._corner_spread(rest) * self._corner_shape(self.nsf) + known

    def _corner_time_source(self, g, psi_old):
        """theta psi_old as :meth:`_corner_sweep` takes it."""
        if self.engine == "levels":
            self._t_time_source(g, psi_old)
            return True
        return float(self.sigma_t_shift[g]) * psi_old

    def _t_corner_sweep(self, g, src, psi_old, state, other=None):
        """One transient sweep of the whole cell source ``src`` (scattering
        within the group in it): cell flux and angular flux, for the step CMFD."""
        self._corner_bind(state)
        S = self._corner_moment_source(g, exclude_self=False) if self._aniso else None
        phi, _, psi = self._corner_sweep(
            g, self._corner_source(g, src, include_self=True, other=other), S,
            self._corner_time_source(g, psi_old))
        return self._corner_mean(phi), psi.reshape(self.M, self._scb["K"], self._nco)

    def _t_solve_group_corner(self, g, qext, psi_old, tol, phi0, state):
        """:meth:`t_solve_group` in the corner form, both engines: DSA source
        iteration on the corners with the time source held fixed."""
        self._t_check()
        self._corner_bind(state)
        xp, aniso = self._cxp, self._aniso
        q, ss = self._corner_source(g, qext), self._cfield(self.ss_self[g])
        q_time = self._corner_time_source(g, psi_old)
        phi = self._cphi[g]
        if phi is None:
            phi = (xp.zeros(q.size) if phi0 is None else
                   self._corner_spread(xp.asarray(phi0, dtype=float).reshape(-1)))
        mom, S, S_ext, selfl = None, None, None, []
        if aniso:
            S_ext = self._corner_moment_source(g, exclude_self=True)
            selfl = [(j, self._cfield(self._scat_l[l - 1][g][g]))
                     for j, l in enumerate(self._mom_l) if self._scat_l[l - 1][g][g] is not None]
            mom = self._cmom[g]
            if mom is None:
                mom = xp.zeros((len(self._mom_l), q.size))

        def moments(mom):
            if not aniso:
                return None
            S = S_ext.copy()
            for j, c in selfl:
                S[j] += c * mom[j]
            return S
        fac = self._dsa_factor(g) if self.acceleration == "dsa" else None
        prev, bad = None, 0
        for _ in range(self.max_inner):
            half, mom_new, _ = self._corner_sweep(g, q + ss * phi, moments(mom), q_time)
            new = half
            if fac is not None:
                new = half + self._corner_spread(xp.asarray(
                    fac(self._corner_mean(ss * (half - phi)))))
            d = float(xp.max(xp.abs(new - phi)))
            if aniso:
                d = max(d, float(xp.max(xp.abs(mom_new - mom))))
            scale = max(float(xp.max(xp.abs(new))), 1e-300)
            phi, mom = new, mom_new
            if d <= tol * scale:
                break
            if fac is not None:                  # the same watchdog as the cell form
                bad = bad + 1 if prev is not None and d > prev else 0
                if bad >= 3:
                    fac = None
                prev = d
        # an angular flux consistent with the converged flux: psi_old of the next step
        _, mom, psi = self._corner_sweep(g, q + ss * phi, moments(mom), q_time)
        self._cphi[g], self._cmom[g] = phi, mom
        return (self._corner_mean(phi).reshape(self.grid.shape),
                psi.reshape(self.M, self._scb["K"], self._nco).copy(), state)

    def _corner_external(self, g, fission, chi, scat):
        q = self._cfield(chi[g]) * fission
        for gf in range(self.G):
            if gf != g and scat[gf][g] is not None:
                q = q + self._cfield(scat[gf][g]) * self._cphi[gf]
        return q

    def _solve_group_corner(self, g, fission, chi, scat, tol, extra=None):
        """Within-group solve on the corners: source iteration with DSA on the
        cell averages, or GMRES. ``extra``: another source (K nc,). Updates the corner state; returns the cell
        flux (N,), host."""
        xp, aniso = self._cxp, self._aniso
        q = self._corner_external(g, fission, chi, scat)
        if extra is not None:
            q = q + extra
        ss = self._cfield(self.ss_self[g])
        tol = min(tol, 1e-4)
        dsa = self.acceleration in ("dsa", "dsa-gmres")
        fac = self._dsa_factor(g) if dsa else None

        def correct(r):
            """DSA flux of the scattering source left by a corner residual."""
            return self._corner_spread(xp.asarray(fac(self._corner_mean(ss * r))))
        if self.acceleration in ("gmres", "dsa-gmres"):
            n = q.size
            b = asnumpy(self._corner_sweep(g, q)[0])

            def op(x):
                return x - asnumpy(self._corner_sweep(g, ss * xp.asarray(x))[0])
            P = None if fac is None else LinearOperator(
                (n, n), matvec=lambda x: x + asnumpy(correct(xp.asarray(x))), dtype=float)
            x, _ = gmres(LinearOperator((n, n), matvec=op, dtype=float), b,
                         x0=asnumpy(self._cphi[g]), M=P, rtol=tol, atol=0.0, maxiter=400)
            self._cphi[g] = xp.asarray(x)
            return asnumpy(self._corner_mean(self._cphi[g]))
        S_ext, selfl, S = None, [], None
        if aniso:
            S_ext = self._corner_moment_source(g, exclude_self=True)
            selfl = [(j, self._cfield(self._scat_l[l - 1][g][g]))
                     for j, l in enumerate(self._mom_l) if self._scat_l[l - 1][g][g] is not None]
        phi, mom = self._cphi[g], self._cmom[g] if aniso else None
        prev, bad = None, 0
        for _ in range(self.max_inner):
            if aniso:
                S = S_ext.copy()
                for j, c in selfl:
                    S[j] += c * mom[j]
            half, mom_new, _ = self._corner_sweep(g, q + ss * phi, S)
            new = half + correct(half - phi) if fac is not None else half
            d = float(xp.max(xp.abs(new - phi)))
            if aniso:
                d = max(d, float(xp.max(xp.abs(mom_new - mom))))
            scale = max(float(xp.max(xp.abs(new))), 1e-300)
            phi, mom = new, mom_new
            if d <= tol * scale:
                break
            if fac is not None:                  # the same watchdog as the cell form
                bad = bad + 1 if prev is not None and d > prev else 0
                if bad >= 3:
                    fac = None
                prev = d
        self._cphi[g] = phi
        if aniso:
            self._cmom[g] = mom
        return asnumpy(self._corner_mean(phi))

    def _corner_currents(self, fission, chi, scat):
        """One sweep per group at the converged sources, for CMFD: the cell
        fluxes and the face currents of every group. The corner state becomes
        that of the sweeps."""
        cells, currents, cphi, cmom = [], [], [], []
        for g in range(self.G):
            q = (self._corner_external(g, fission, chi, scat)
                 + self._cfield(self.ss_self[g]) * self._cphi[g])
            S = self._corner_moment_source(g, exclude_self=False) if self._aniso else None
            phi, mom, psi = self._corner_sweep(g, q, S)
            currents.append(self._fold_currents_scb_3d(psi, self._cxp) if self.is3d
                            else self._currents_from_psi(g, psi.reshape(-1)))
            cells.append(asnumpy(self._corner_mean(phi)))
            cphi.append(phi)
            cmom.append(mom)
        self._cphi = cphi
        if self._aniso:
            self._cmom = cmom
        return cells, currents

    def _corner_follow(self, phi):
        """Scale every cell's corners (and moments) to the cell fluxes ``phi``."""
        xp = self._cxp
        for g in range(self.G):
            old = self._corner_mean(self._cphi[g])
            ok = xp.abs(old) > 1e-300
            ratio = self._corner_spread(xp.where(
                ok, xp.asarray(phi[g], dtype=float).reshape(-1) / xp.where(ok, old, 1.0), 1.0))
            self._cphi[g] = self._cphi[g] * ratio
            if self._aniso:
                self._cmom[g] = self._cmom[g] * ratio[None, :]

    #: group-solve tolerance over the last outer's change when corner fluxes are
    #: mixed: the mixing takes what a looser solve leaves for a part of the map
    CORNER_SHARE = 0.005

    def _corner_mixer(self, nsf):
        """Anderson mixing of the corner fluxes from outer to outer
        (:class:`garnet._coarse_cmfd.CoarseOuterMixer`): a CMFD corrects cell
        means at best and leaves the shape inside a triangle to the outers,
        which hardly damp it in optically thick ones."""
        from ._coarse_cmfd import CoarseOuterMixer
        return CoarseOuterMixer([self._cfield(x) for x in nsf], self._cxp)

    def _corner_mix(self, mixer, before, change):
        """Mix the corner fluxes, ``before`` those the outer started from;
        returns the cell fluxes (host)."""
        xp, raw = self._cxp, self._cphi
        self._cphi = list(mixer(before, raw, change)[0])
        if self._aniso:                          # the higher moments follow
            for g, (a, b) in enumerate(zip(self._cphi, raw)):
                ok = xp.abs(b) > 1e-300
                self._cmom[g] = self._cmom[g] * xp.where(ok, a / xp.where(ok, b, 1.0), 1.0)[None]
        return [asnumpy(self._corner_mean(p)) for p in self._cphi]

    def t_corner_mix(self, mixer, state, before, change):
        """A time step's :meth:`_corner_mix` (its CMFD accepted): the cell
        fluxes and the mixer to keep. ``before``: the corner fluxes the sweep
        started from; ``mixer``: None at the step's first."""
        self._corner_bind(state[0])
        if mixer is None:
            mixer = self._corner_mixer(self.nsf)
        phi = self._corner_mix(mixer, before, change)
        state[0]["phi"][:] = self._cphi
        state[0]["mom"] = self._cmom
        return phi, mixer

    #: shape of the production inside the cells imposed by t_corner_impose
    _cshape = None

    def t_corner_source(self, state, S):
        """The cell fission source ``S`` on the corners, (K nc,), with the shape
        of the time step's corner fluxes: its cell mean is ``S``."""
        self._corner_bind(state[0])
        return (self._corner_spread(self._cxp.asarray(S, dtype=float).reshape(-1))
                * self._corner_shape(self.nsf))

    def t_corner_impose(self, S_corner):
        """Solve the next groups with the shape of ``S_corner`` inside the cells
        (None: that of the latest corner fluxes again)."""
        if S_corner is None:
            self._cshape = None
            return
        xp = self._cxp
        S_corner = xp.asarray(S_corner)
        mean = self._corner_spread(self._corner_mean(S_corner))
        ok = xp.abs(mean) > 1e-300
        self._cshape = xp.where(ok, S_corner / xp.where(ok, mean, 1.0), 1.0)

    def t_corner_cell(self, S_corner):
        """Cell means (N,) of a corner source."""
        return self._corner_mean(self._cxp.asarray(S_corner))

    def t_corner_change(self, state, before):
        """Relative change of the corner production from ``before``, both
        scaled to one total: the convergence of the shape inside the cells."""
        xp = self._cxp
        new, old = (sum(self._cfield(self.nsf[g]) * f[g] for g in range(self.G))
                    for f in (state[0]["phi"], before))
        scale = float(old.sum())
        if not scale > 0.0:
            return 0.0
        old = old * (float(new.sum()) / scale)
        return float(xp.sqrt(xp.sum((new - old)**2) / xp.sum(new**2)))

    def _build_corners(self):
        """Corner connectivity for SCB (direction-independent). Each active cell
        is split into three corner sub-volumes (one per vertex); each corner has
        two external half-edges (upwind-coupled to the neighbour cell's corner at
        the shared vertex) and two internal faces (to the cell's other corners).
        Builds, per corner, the external half-edge normals + neighbour corner ids
        and the internal face normals + same-cell corner ids."""
        s = _SQRT3_2
        # per cell type: for each edge -> (corner set, outward normal, neighbour
        # rhombus offset (di,dj,type), and this->neighbour local-corner map).
        edge_spec = {
            0: [({1, 2}, (s, 0.5), (0, 0, 1), {1: 0, 2: 1}),      # down hyp -> up(i,j)
                ({0, 1}, (0.0, -1.0), (-1, 0, 1), {0: 1, 1: 2}),  # down bot -> up(i-1,j)
                ({0, 2}, (-s, 0.5), (0, -1, 1), {0: 0, 2: 2})],   # down left -> up(i,j-1)
            1: [({0, 1}, (-s, -0.5), (0, 0, 0), {0: 1, 1: 2}),    # up hyp -> down(i,j)
                ({1, 2}, (0.0, 1.0), (1, 0, 0), {1: 0, 2: 1}),    # up top -> down(i+1,j)
                ({0, 2}, (s, -0.5), (0, 1, 0), {0: 0, 2: 2})],    # up right -> down(i,j+1)
        }
        # internal face normal from corner v toward corner w = unit(w - v).
        int_dir = {
            0: {(0, 1): (1.0, 0.0), (0, 2): (0.5, s), (1, 0): (-1.0, 0.0),
                (1, 2): (-0.5, s), (2, 0): (-0.5, -s), (2, 1): (0.5, -s)},
            1: {(0, 1): (-0.5, s), (0, 2): (0.5, s), (1, 0): (0.5, -s),
                (1, 2): (1.0, 0.0), (2, 0): (-0.5, -s), (2, 1): (-1.0, 0.0)},
        }
        ext_tab, int_tab = {}, {}
        edge_of = np.zeros((2, 3, 2), int)       # (type, corner, face) -> cell edge
        for t in (0, 1):
            for lc in (0, 1, 2):
                ext_tab[(t, lc)] = [(nrm, off, cmap[lc]) for (cs, nrm, off, cmap)
                                    in edge_spec[t] if lc in cs]
                edge_of[t, lc] = [e for e, (cs, *_ ) in enumerate(edge_spec[t])
                                  if lc in cs]
                others = [w for w in (0, 1, 2) if w != lc]
                int_tab[(t, lc)] = [(w, int_dir[t][(lc, w)]) for w in others]

        nr, nc = self.nr, self.nc
        cell = self._cell
        act = self.active
        ac = np.where(self._act_flat)[0]
        K = ac.size
        aidx = np.full(self.N, -1)
        aidx[ac] = np.arange(K)
        ext_n = np.zeros((K, 3, 2, 2))                       # [corner-cell, lc, face, xy]
        ext_nbr = np.full((K, 3, 2), -1)                    # neighbour corner global id
        ext_cell = np.full((K, 3, 2), -1)                   # full-mesh neighbour cell id
        int_n = np.zeros((K, 3, 2, 2))
        int_w = np.zeros((K, 3, 2), int)                    # same-cell corner global id
        ci, cj, ct = ac // (nc * 2), (ac // 2) % nc, ac % 2
        act_flat = act.reshape(-1)
        for t in (0, 1):
            rs = np.flatnonzero(ct == t)
            i, j = ci[rs], cj[rs]
            for lc in range(3):
                for f, (nrm, (di, dj, tn), nbr_lc) in enumerate(ext_tab[(t, lc)]):
                    ext_n[rs, lc, f] = nrm
                    ni, nj = i + di, j + dj
                    if self.bc == "periodic":
                        ni, nj = ni % nr, nj % nc
                        ok = np.ones(rs.size, bool)
                    else:
                        ok = (ni >= 0) & (ni < nr) & (nj >= 0) & (nj < nc)
                    nc_cell = cell[np.clip(ni, 0, nr - 1), np.clip(nj, 0, nc - 1), tn]
                    ext_cell[rs[ok], lc, f] = nc_cell[ok]
                    hit = ok & act_flat[nc_cell]
                    ext_nbr[rs[hit], lc, f] = aidx[nc_cell[hit]] * 3 + nbr_lc
                for f, (w, nrm) in enumerate(int_tab[(t, lc)]):
                    int_n[rs, lc, f] = nrm
                    int_w[rs, lc, f] = rs * 3 + w
        self._scb = {"ac": ac, "K": K, "ext_n": ext_n, "ext_nbr": ext_nbr,
                     "ext_cell": ext_cell, "int_n": int_n, "int_w": int_w,
                     "edge_of": edge_of, "ci": ci, "cj": cj, "ct": ct}

    def _prefactor_scb(self, groups=None):
        """Assemble and factorize the 3*K corner system per ordinate and group."""
        d = self._scb
        K = d["K"]
        h2 = self.h / 2.0                                    # external half-edge length
        hi = self.h / (2.0 * np.sqrt(3.0))                  # internal face length
        A3 = self.area / 3.0                                 # corner volume
        row = (np.arange(K)[:, None, None] * 3 + np.arange(3)[None, :, None])
        row = np.broadcast_to(row, (K, 3, 2))
        if getattr(self, "_solvers", None) is None or groups is None:
            self._solvers = [[None] * self.M for _ in range(self.G)]
        for g in (range(self.G) if groups is None else groups):
            st_c = self.st[g].reshape(-1)[d["ac"]]           # (K,)
            for m in range(self.M):
                oe = self.mu[m] * d["ext_n"][..., 0] + self.eta[m] * d["ext_n"][..., 1]
                oi = self.mu[m] * d["int_n"][..., 0] + self.eta[m] * d["int_n"][..., 1]
                # diagonal: collision + outflow external + internal self-share
                diag = st_c[:, None] * A3                    # (K, 3)
                diag = diag + (np.where(oe > 0, oe, 0.0) * h2).sum(2)
                diag = diag + (oi * hi * 0.5).sum(2)
                if self._corner:                 # the cell mean on internal faces
                    net = (oi * hi).sum(2)
                    diag = diag + (0.5 if self.adjoint else -0.5) * net
                rid = (np.arange(K)[:, None] * 3 + np.arange(3)[None, :]).ravel()
                rows = [rid]
                cols = [rid]
                vals = [diag.ravel()]
                # external inflow -> neighbour corner (skip vacuum/void boundary)
                inflow = (oe < 0) & (d["ext_nbr"] >= 0)
                rows.append(row[inflow])
                cols.append(d["ext_nbr"][inflow])
                vals.append((oe * h2)[inflow])
                # internal faces -> other-corner share
                if self._corner:
                    rows.append(np.repeat(rid, 3))
                    cols.append((np.arange(K)[:, None, None] * 3
                                 + np.broadcast_to(np.arange(3), (3, 3))[None]).ravel())
                    # the adjoint: the reversed direction's block, transposed
                    vals.append(np.repeat(-net / 3.0, 3, axis=0).ravel() if self.adjoint
                                else np.repeat(net.ravel() / 3.0, 3))
                else:
                    rows.append(row.ravel())
                    cols.append(d["int_w"].ravel())
                    vals.append((oi * hi * 0.5).ravel())
                Amat = sp.csr_matrix((np.concatenate(vals),
                                      (np.concatenate(rows), np.concatenate(cols))),
                                     shape=(3 * K, 3 * K))
                self._solvers[g][m] = factorized(Amat.tocsc())

    def _iface_rhs(self, m, iface_in):
        """Per-ordinate corner RHS contribution from a prescribed incoming flux on
        interface half-edges (hybrid coupling): an inflow interface face moves its
        known incoming to the RHS, -(Omega.n)(h/2) psi_in. Returns (K,3)."""
        d = self._scb
        psi_in, is_iface = iface_in
        oe = self.mu[m] * d["ext_n"][..., 0] + self.eta[m] * d["ext_n"][..., 1]
        contrib = np.where(is_iface & (oe < 0), -oe * (self.h / 2.0) * psi_in, 0.0)
        return contrib.sum(2), oe

    def _sweep_scb(self, g, src_flat, iface_in=None):
        d = self._scb
        ac, K = d["ac"], d["K"]
        base = np.repeat(src_flat[ac] * (self.area / 3.0), 3)  # source into each corner
        phi = np.zeros(self.N)
        for m in range(self.M):
            rhs = base if iface_in is None else base + self._iface_rhs(m, iface_in)[0].ravel()
            psi = self._lu(g, m)(rhs).reshape(K, 3)
            phi[ac] += self.w[m] * psi.mean(1)                # cell flux = mean of corners
        return phi

    def _build_corners_3d(self):
        """Corner connectivity for SCB on the prism mesh. Each active prism is
        split into nc = 3 ncz corner sub-prisms, ncz = ``axial_corners``: the
        2-D corner quad (in-plane corner lc) times the full height (ncz = 1) or
        times a lower / upper half (ncz = 2, axial index zc). Local corner index
        lc + 3 zc, global id r * nc + local. Per corner:

        * two lateral external half-faces (upwind to the neighbour prism's
          corner at the shared vertex, same axial half) and two lateral
          internal faces to the other in-plane corners of the same half;
        * external axial caps: both caps when ncz = 1 (to the same corner of
          the prism above / below), else one cap, the top of an upper corner or
          the bottom of a lower one, facing the other half of the neighbour;
        * ncz = 2: one internal axial face at mid-height to the other half of
          the same in-plane corner, carrying the average of the two."""
        s = _SQRT3_2
        edge_spec = {
            0: [({1, 2}, (s, 0.5), (0, 0, 1), {1: 0, 2: 1}),
                ({0, 1}, (0.0, -1.0), (-1, 0, 1), {0: 1, 1: 2}),
                ({0, 2}, (-s, 0.5), (0, -1, 1), {0: 0, 2: 2})],
            1: [({0, 1}, (-s, -0.5), (0, 0, 0), {0: 1, 1: 2}),
                ({1, 2}, (0.0, 1.0), (1, 0, 0), {1: 0, 2: 1}),
                ({0, 2}, (s, -0.5), (0, 1, 0), {0: 0, 2: 2})],
        }
        int_dir = {
            0: {(0, 1): (1.0, 0.0), (0, 2): (0.5, s), (1, 0): (-1.0, 0.0),
                (1, 2): (-0.5, s), (2, 0): (-0.5, -s), (2, 1): (0.5, -s)},
            1: {(0, 1): (-0.5, s), (0, 2): (0.5, s), (1, 0): (0.5, -s),
                (1, 2): (1.0, 0.0), (2, 0): (-0.5, -s), (2, 1): (-1.0, 0.0)},
        }
        ext_tab, int_tab = {}, {}
        for t in (0, 1):
            for lc in (0, 1, 2):
                ext_tab[(t, lc)] = [(nrm, off, cmap[lc]) for (cs, nrm, off, cmap)
                                    in edge_spec[t] if lc in cs]
                int_tab[(t, lc)] = [(w, int_dir[t][(lc, w)])
                                    for w in (0, 1, 2) if w != lc]
        ncz = self.axial_corners
        nco = 3 * ncz
        nr, nc, nz, N = self.nr, self.nc, self.nz, self.N
        cell, act_flat = self._cell, self._act_flat
        rad_per, ax_per = self.bc_radial == "periodic", self.bc_axial == "periodic"
        ac = np.where(act_flat)[0]
        K = ac.size
        aidx = np.full(N, -1)
        aidx[ac] = np.arange(K)
        # external axial caps per local corner: outward z sign, facing corner
        if ncz == 1:
            ax_sign = np.array([[1.0, -1.0]] * 3)                    # (3, 2)
            ax_face = np.array([[lc, lc] for lc in range(3)])
        else:
            ax_sign = np.array([[-1.0]] * 3 + [[1.0]] * 3)          # (6, 1)
            ax_face = np.array([[lc + 3] for lc in range(3)] + [[lc] for lc in range(3)])
        A = ax_sign.shape[1]
        ext_n = np.zeros((K, nco, 2, 2))
        ext_nbr = np.full((K, nco, 2), -1)
        int_n = np.zeros((K, nco, 2, 2))
        int_w = np.zeros((K, nco, 2), int)
        ax_nbr = np.full((K, nco, A), -1)
        # in-plane geometry per (cell type, local corner), vectorized over cells
        kk = ac % nz
        tt = (ac // nz) % 2
        jj = (ac // (nz * 2)) % nc
        ii = ac // (nz * 2 * nc)
        rr = np.arange(K)
        for t in (0, 1):
            sel = tt == t
            r_t, i_t, j_t, k_t = rr[sel], ii[sel], jj[sel], kk[sel]
            for zc in range(ncz):
                for lc in range(3):
                    cc = lc + 3 * zc
                    for f, (nrm, (di, dj, tn), nbr_lc) in enumerate(ext_tab[(t, lc)]):
                        ext_n[r_t, cc, f] = nrm
                        ni, nj = i_t + di, j_t + dj
                        ok = (np.ones(r_t.size, bool) if rad_per else
                              (ni >= 0) & (ni < nr) & (nj >= 0) & (nj < nc))
                        nb = cell[ni % nr, nj % nc, tn, k_t]
                        ok &= act_flat[nb]
                        ext_nbr[r_t[ok], cc, f] = aidx[nb[ok]] * nco + nbr_lc + 3 * zc
                    for f, (w, nrm) in enumerate(int_tab[(t, lc)]):
                        int_n[r_t, cc, f] = nrm
                        int_w[r_t, cc, f] = r_t * nco + w + 3 * zc
        kk3 = kk
        for cc in range(nco):
            for a in range(A):
                nk = kk3 + int(ax_sign[cc, a])
                ok = np.ones(K, bool) if ax_per else (nk >= 0) & (nk < nz)
                nb = cell[ii, jj, tt, nk % nz]
                ok &= act_flat[nb]
                ax_nbr[ok, cc, a] = aidx[nb[ok]] * nco + ax_face[cc, a]
        # ncz = 2: internal mid-height face to the other half, outward z sign
        if ncz == 2:
            axi_w = np.stack([rr * nco + (cc + 3) % 6 for cc in range(6)], 1)  # (K, 6)
            axi_sign = np.array([1.0] * 3 + [-1.0] * 3)
        else:
            axi_w, axi_sign = None, None
        # per cell edge (t, e) -> the (corner, ext-face) pairs on it, for folding
        # the corner half-face currents into the _faces_3d per-cell-face current.
        edge_corners = {}
        for t in (0, 1):
            lc_edges = {lc: [e for e, (cs, *_) in enumerate(edge_spec[t])
                             if lc in cs] for lc in range(3)}
            for e, (cs, *_) in enumerate(edge_spec[t]):
                edge_corners[(t, e)] = [(lc + 3 * zc, lc_edges[lc].index(e))
                                        for zc in range(ncz) for lc in sorted(cs)]
        self._scb = {"ac": ac, "K": K, "nc": nco, "ncz": ncz, "ext_n": ext_n,
                     "ext_nbr": ext_nbr, "int_n": int_n, "int_w": int_w,
                     "ax_nbr": ax_nbr, "ax_sign": ax_sign, "axi_w": axi_w,
                     "axi_sign": axi_sign, "edge_corners": edge_corners}

    def _scb3d_geometry(self):
        """Face areas and corner volume of the prism corners: lateral external
        half-face, lateral internal face, axial cap, corner sub-prism volume."""
        dzc = self.dz / self._scb["ncz"]
        return ((self.h / 2.0) * dzc, (self.h / (2.0 * np.sqrt(3.0))) * dzc,
                self.area / 3.0, (self.area / 3.0) * dzc)

    def _scb3d_blocks(self, g, m):
        """The within-prism corner block (K, nc, nc) of ordinate m, group g:
        collision, outflow through the external faces, and the internal
        faces (lateral, and axial at mid-height for ncz = 2) carrying the
        average of the two corners they separate."""
        d = self._scb
        K, nco = d["K"], d["nc"]
        h2, hi, Acap, Vc = self._scb3d_geometry()
        st_c = self.st[g].reshape(-1)[d["ac"]]
        oe = self.mu[m] * d["ext_n"][..., 0] + self.eta[m] * d["ext_n"][..., 1]
        oi = self.mu[m] * d["int_n"][..., 0] + self.eta[m] * d["int_n"][..., 1]
        oz = d["ax_sign"] * self.xi[m]                        # (nc, A)
        B = np.zeros((K, nco, nco))
        diag = (st_c[:, None] * Vc
                + (np.maximum(oe, 0.0) * h2).sum(2)
                + (oi * hi * 0.5).sum(2)
                + (np.maximum(oz, 0.0) * Acap).sum(1)[None, :])
        rK = np.arange(K)
        wloc = d["int_w"] - rK[:, None, None] * nco
        for cc in range(nco):
            B[:, cc, cc] = diag[:, cc]
            for f in range(2):
                B[rK, cc, wloc[:, cc, f]] += oi[:, cc, f] * hi * 0.5
        if self._corner:
            self._mean_faces(B, oi * hi, wloc, np)
        if d["ncz"] == 2:
            c_ax = d["axi_sign"] * self.xi[m] * Acap * 0.5      # (6,)
            for cc in range(nco):
                B[:, cc, cc] += c_ax[cc]
                B[:, cc, (cc + 3) % 6] += c_ax[cc]
        return B

    def _scb3d_blocks_vec(self, g, ms):
        """``_scb3d_blocks`` for a batch of ordinates ``ms`` at once, on the
        backend: (len(ms), K, nc, nc)."""
        xp = self.xp
        d = self._scb
        K, nco = d["K"], d["nc"]
        if getattr(self, "_scb_dev", None) is None:
            rK = np.arange(K)
            self._scb_dev = dict(
                ext_n=xp.asarray(d["ext_n"]), int_n=xp.asarray(d["int_n"]),
                wloc=(d["int_w"] - rK[:, None, None] * nco), ax_sign=xp.asarray(d["ax_sign"]))
        dv = self._scb_dev
        h2, hi, Acap, Vc = self._scb3d_geometry()
        st_c = xp.asarray(self.st[g].reshape(-1)[d["ac"]])
        mu, eta, xi = (xp.asarray(a[ms]) for a in (self.mu, self.eta, self.xi))
        oe = mu[:, None, None, None] * dv["ext_n"][None, ..., 0] \
            + eta[:, None, None, None] * dv["ext_n"][None, ..., 1]      # (mc,K,nc,2)
        oi = mu[:, None, None, None] * dv["int_n"][None, ..., 0] \
            + eta[:, None, None, None] * dv["int_n"][None, ..., 1]
        oz = xi[:, None, None] * dv["ax_sign"][None]                     # (mc,nc,A)
        B = xp.zeros((len(ms), K, nco, nco))
        diag = (st_c[None, :, None] * Vc
                + (xp.maximum(oe, 0.0) * h2).sum(3)
                + (oi * hi * 0.5).sum(3)
                + (xp.maximum(oz, 0.0) * Acap).sum(2)[:, None, :])
        idx = xp.arange(nco)
        B[:, :, idx, idx] = diag
        rK = xp.arange(K)
        for cc in range(nco):
            for f in range(2):
                col = dv["wloc"][:, cc, f]
                if np.all(col == col[0]):                        # same partner everywhere
                    B[:, :, cc, int(col[0])] += oi[:, :, cc, f] * hi * 0.5
                else:
                    B[:, rK, cc, xp.asarray(col)] += oi[:, :, cc, f] * hi * 0.5
        if self._corner:
            self._mean_faces(B, oi * hi, dv["wloc"], xp)
        if d["ncz"] == 2:
            c_ax = xp.asarray(d["axi_sign"])[None, :] * xi[:, None] * (Acap * 0.5)
            for cc in range(nco):
                B[:, :, cc, cc] += c_ax[:, None, cc]
                B[:, :, cc, (cc + 3) % 6] += c_ax[:, None, cc]
        return B

    def _scb3d_level_tables(self, g):
        """Corner-block inverses of group g in level order, as per-level views
        of one (M K, nc, nc) table built on the backend in ordinate chunks. With
        ``level_cache="group"`` the same table is refilled in place."""
        xp, M = self.xp, self.M
        d = self._scb
        K, nco = d["K"], d["nc"]
        t_tab = time.perf_counter()
        if getattr(self, "_lv_pos", None) is None:
            order = np.concatenate([asnumpy(lev.angular_cell_indices)
                                    for lev in self._levels])
            pos = np.empty(M * K, np.int64)
            pos[order] = np.arange(order.size)
            self._lv_pos = xp.asarray(pos)
            sizes = [int(lev.angular_cell_indices.shape[0]) for lev in self._levels]
            self._lv_bounds = np.concatenate([[0], np.cumsum(sizes)])
        T = getattr(self, "_lv_shared", None) if self.level_cache == "group" else None
        if T is None:
            T = xp.empty((M * K, nco, nco))
            if self.level_cache == "group":
                self._lv_shared = T
        chunk = max(1, int(4e8 // max(1, K * nco * nco * 8)))
        for m0 in range(0, M, chunk):
            ms = np.arange(m0, min(M, m0 + chunk))
            inv = xp.linalg.inv(self._scb3d_blocks_vec(g, ms)).reshape(-1, nco, nco)
            T[self._lv_pos[m0 * K:(ms[-1] + 1) * K]] = inv
            del inv
        b = self._lv_bounds
        self._sync()
        self.t_tables = getattr(self, "t_tables", 0.0) + time.perf_counter() - t_tab
        self.n_tables = getattr(self, "n_tables", 0) + 1
        return [T[b[i]:b[i + 1]] for i in range(len(self._levels))]

    def _prefactor_scb_3d(self, groups=None):
        """Factorize the nc K corner system per ordinate/group on prisms: the
        within-prism corner blocks (``_scb3d_blocks``) plus the upwind inflow
        couplings through the external lateral half-faces and axial caps."""
        d = self._scb
        K, nco = d["K"], d["nc"]
        h2, hi, Acap, Vc = self._scb3d_geometry()
        A = d["ax_sign"].shape[1]
        brow = np.broadcast_to((np.arange(K)[:, None] * nco + np.arange(nco))[:, :, None],
                               (K, nco, nco))
        bcol = np.broadcast_to((np.arange(K)[:, None] * nco)[:, :, None]
                               + np.arange(nco)[None, None, :], (K, nco, nco))
        row2 = np.broadcast_to((np.arange(K)[:, None] * nco + np.arange(nco))[:, :, None],
                               (K, nco, 2))
        rowA = np.broadcast_to((np.arange(K)[:, None] * nco + np.arange(nco))[:, :, None],
                               (K, nco, A))
        if getattr(self, "_solvers", None) is None or groups is None:
            self._solvers = [[None] * self.M for _ in range(self.G)]
        for g in (range(self.G) if groups is None else groups):
            for m in range(self.M):
                B = self._scb3d_blocks(g, m)
                oe = self.mu[m] * d["ext_n"][..., 0] + self.eta[m] * d["ext_n"][..., 1]
                oz = np.broadcast_to(d["ax_sign"] * self.xi[m], (K, nco, A))
                lat = (oe < 0) & (d["ext_nbr"] >= 0)
                axin = (oz < 0) & (d["ax_nbr"] >= 0)
                nzb = B != 0.0
                Amat = sp.csr_matrix(
                    (np.concatenate([B[nzb], (oe * h2)[lat], (oz * Acap)[axin]]),
                     (np.concatenate([brow[nzb], row2[lat], rowA[axin]]),
                      np.concatenate([bcol[nzb], d["ext_nbr"][lat], d["ax_nbr"][axin]]))),
                    shape=(nco * K, nco * K))
                self._solvers[g][m] = factorized(Amat.tocsc())

    def _sweep_scb_3d(self, g, src_flat):
        """One SCB prism sweep: phi = sum_m w_m mean_corner(psi_m), the corner
        source being src * corner-sub-prism-volume (vol / nc)."""
        self._sweep_count += 1
        d = self._scb
        ac, K, nco = d["ac"], d["K"], d["nc"]
        base = np.repeat(src_flat[ac] * (self.vol / nco), nco)
        phi = np.zeros(self.N)
        for m in range(self.M):
            psi = self._lu(g, m)(base).reshape(K, nco)
            phi[ac] += self.w[m] * psi.mean(1)
        return phi

    def _sweep_iface(self, g, src_flat, iface_in):
        """One SCB sweep that also accumulates the interface half-edge net
        currents from the same per-ordinate solves (the fused form of
        ``_sweep`` + ``interface_currents`` for the monolithic hybrid
        coupling). Returns (phi, J) with J shaped like interface_currents'."""
        if self.scheme != "scb":
            raise ValueError("_sweep_iface is SCB-only (hybrid drum boxes)")
        self._sweep_count += 1
        if self.engine == "levels":
            phi, psi = self._sweep_levels(g, src_flat, iface_in)
            psi3 = asnumpy(psi).reshape(self.M, self._scb["K"], 3)
            psi_in, is_iface = iface_in
            J = np.zeros((self._scb["K"], 3, 2))
            for m in range(self.M):
                oe = self._lv_oe[m]
                face = np.where(oe > 0, psi3[m][:, :, None], psi_in)
                J += self.w[m] * np.where(is_iface,
                                          oe * (self.h / 2.0) * face, 0.0)
            return phi, J
        d = self._scb
        ac, K = d["ac"], d["K"]
        base = np.repeat(src_flat[ac] * (self.area / 3.0), 3)
        psi_in, is_iface = iface_in
        phi = np.zeros(self.N)
        J = np.zeros((K, 3, 2))
        for m in range(self.M):
            add, oe = self._iface_rhs(m, iface_in)
            psi = self._lu(g, m)(base + add.ravel()).reshape(K, 3)
            phi[ac] += self.w[m] * psi.mean(1)
            face_flux = np.where(oe > 0, psi[:, :, None], psi_in)
            J += self.w[m] * np.where(is_iface, oe * (self.h / 2.0) * face_flux, 0.0)
        return phi, J

    def interface_currents(self, g, cell_source, iface_in):
        """Net current (drum -> bulk, outward-normal positive) on each interface
        half-edge, given the converged within-group source per cell (scatter +
        external) and the incoming from the bulk. Returns (K, 3, 2)."""
        self._sweep_count += 1                               # same cost as a sweep
        d = self._scb
        ac, K = d["ac"], d["K"]
        base = np.repeat(cell_source[ac] * (self.area / 3.0), 3)
        is_iface = iface_in[1]
        J = np.zeros((K, 3, 2))
        for m in range(self.M):
            add, oe = self._iface_rhs(m, iface_in)
            psi = self._lu(g, m)(base + add.ravel()).reshape(K, 3)
            # outflow face uses this corner's flux; inflow uses the incoming.
            face_flux = np.where(oe > 0, psi[:, :, None], iface_in[0])
            J += self.w[m] * np.where(is_iface, oe * (self.h / 2.0) * face_flux, 0.0)
        return J

    # ---- diffusion synthetic acceleration ---------------------------------
    def _dsa_matrix(self, g):
        """Assemble the group-g DSA diffusion operator (scipy CSR, host).

        Triangular finite-volume diffusion matching TriGroupOperator: harmonic
        face D = 1/(3 Sigma_t) with 4D/h^2 coupling, removal = Sigma_t -
        Sigma_s,gg. Faces from an active cell onto an excised/off-mesh cell get
        the Marshak-vacuum Robin term -- the within-group *error* equation has
        zero incoming flux there (any prescribed incoming, boundary or hybrid
        iface_in, is a fixed source) -- and the periodic torus wraps. Split out
        of _dsa_factor so the assembled operator can be reused (e.g. the Phase-0
        device-solver bake-off benchmarks solves on this real matrix)."""
        if self.is3d:
            return self._dsa_matrix_3d(g)
        nr, nc, N, h = self.nr, self.nc, self.N, self.h
        st = np.maximum(self.st[g].reshape(-1), 1e-12)
        ss = self.ss_self[g].reshape(-1)
        # anisotropic within-group scattering: the P1 diffusion coefficient
        Dv = 1.0 / (3.0 * (self._dsa_sigma[g] if self._aniso else st))
        kf = 4.0 / (h * h)
        alpha = face_alpha("vacuum")
        cell, act = self._cell, self.active
        diag = np.maximum(st - ss, 1e-12).astype(float)
        rows, cols, vals = [], [], []
        ii, jj = np.meshgrid(np.arange(nr), np.arange(nc), indexing="ij")
        for (t, di, dj, tn, _) in _EDGES:
            src = cell[:, :, t]
            src_act = act[:, :, t]
            ni, nj = ii + di, jj + dj
            if self.bc == "periodic":
                ni, nj = ni % nr, nj % nc
                inb = np.ones_like(ni, bool)
            else:
                inb = (ni >= 0) & (ni < nr) & (nj >= 0) & (nj < nc)
            nbr = np.where(inb, cell[np.clip(ni, 0, nr - 1),
                                     np.clip(nj, 0, nc - 1), tn], -1)
            nbr_act = np.zeros((nr, nc), bool)
            nbr_act[inb] = act[ni[inb], nj[inb], tn]
            both = src_act & nbr_act                     # interior coupled face
            if both.any():
                w = harmonic_mean(Dv[src[both]], Dv[nbr[both]]) * kf
                rows.append(src[both])
                cols.append(nbr[both])
                vals.append(-w)
                np.add.at(diag, src[both], w)
            vac = src_act & ~both                        # zero-incoming error face
            if vac.any():
                Dc = Dv[src[vac]]
                term = (8.0 * Dc * alpha
                        / (h * (h * alpha + 2.0 * np.sqrt(3.0) * Dc)))
                np.add.at(diag, src[vac], term)
        diag = np.where(self._act_flat, diag, 1.0)       # excised: unit diagonal
        rows.append(np.arange(N))
        cols.append(np.arange(N))
        vals.append(diag)
        return sp.csr_matrix((np.concatenate([np.atleast_1d(v) for v in vals]),
                             (np.concatenate([np.atleast_1d(r) for r in rows]),
                              np.concatenate([np.atleast_1d(c) for c in cols]))),
                             shape=(N, N))

    def _dsa_matrix_3d(self, g):
        """The DSA diffusion operator on the extruded prism mesh: the 2D
        in-plane tri-FV coupling per z layer (harmonic 4D/h^2, tri-edge vacuum
        Robin) plus axial cap coupling harmonic(D)/dz^2 and the perpendicular-
        face vacuum Robin 2 D alpha/(dz (dz alpha + 2 D)) on z boundaries and
        axial excised faces -- matching TriGroupOperator's 3D stencil."""
        nr, nc, nz, N = self.nr, self.nc, self.nz, self.N
        h, dz = self.h, self.dz
        st = np.maximum(self.st[g].reshape(-1), 1e-12)
        ss = self.ss_self[g].reshape(-1)
        # anisotropic within-group scattering: the P1 diffusion coefficient
        Dv = 1.0 / (3.0 * (self._dsa_sigma[g] if self._aniso else st))
        kf = 4.0 / (h * h)
        alpha = face_alpha("vacuum")
        cell, act = self._cell, self.active             # (nr, nc, 2, nz)
        diag = np.maximum(st - ss, 1e-12).astype(float)
        rows, cols, vals = [], [], []
        ii, jj = np.meshgrid(np.arange(nr), np.arange(nc), indexing="ij")
        rad_per = self.bc_radial == "periodic"
        ax_per = self.bc_axial == "periodic"
        for (t, di, dj, tn, _) in _EDGES:               # lateral, per z layer
            src = cell[:, :, t, :]
            src_act = act[:, :, t, :]
            ni, nj = ii + di, jj + dj
            if rad_per:
                inb = np.ones((nr, nc), bool)
                ni2, nj2 = ni % nr, nj % nc
            else:
                inb = (ni >= 0) & (ni < nr) & (nj >= 0) & (nj < nc)
                ni2, nj2 = np.clip(ni, 0, nr - 1), np.clip(nj, 0, nc - 1)
            nbr = np.full((nr, nc, nz), -1)
            nbr_act = np.zeros((nr, nc, nz), bool)
            nbr[inb] = cell[ni2[inb], nj2[inb], tn, :]
            nbr_act[inb] = act[ni2[inb], nj2[inb], tn, :]
            both = src_act & nbr_act
            if both.any():
                w = harmonic_mean(Dv[src[both]], Dv[nbr[both]]) * kf
                rows.append(src[both])
                cols.append(nbr[both])
                vals.append(-w)
                np.add.at(diag, src[both], w)
            vac = src_act & ~both
            if vac.any():
                Dc = Dv[src[vac]]
                np.add.at(diag, src[vac], 8.0 * Dc * alpha
                          / (h * (h * alpha + 2.0 * np.sqrt(3.0) * Dc)))
        kk = np.arange(nz)
        for dk in (+1, -1):                             # axial caps
            nk = kk + dk
            if ax_per:
                inbz = np.ones(nz, bool)
                nk2 = nk % nz
            else:
                inbz = (nk >= 0) & (nk < nz)
                nk2 = np.clip(nk, 0, nz - 1)
            nbr = np.full((nr, nc, 2, nz), -1)
            nbr_act = np.zeros((nr, nc, 2, nz), bool)
            nbr[:, :, :, inbz] = cell[:, :, :, nk2[inbz]]
            nbr_act[:, :, :, inbz] = act[:, :, :, nk2[inbz]]
            both = act & nbr_act
            if both.any():
                wz = harmonic_mean(Dv[cell[both]], Dv[nbr[both]]) / (dz * dz)
                rows.append(cell[both])
                cols.append(nbr[both])
                vals.append(-wz)
                np.add.at(diag, cell[both], wz)
            vac = act & ~both
            if vac.any():
                Dc = Dv[cell[vac]]
                np.add.at(diag, cell[vac],
                          2.0 * Dc * alpha / (dz * (dz * alpha + 2.0 * Dc)))
        diag = np.where(self._act_flat, diag, 1.0)       # excised: identity
        rows.append(np.arange(N))
        cols.append(np.arange(N))
        vals.append(diag)
        return sp.csr_matrix((np.concatenate([np.atleast_1d(v) for v in vals]),
                             (np.concatenate([np.atleast_1d(r) for r in rows]),
                              np.concatenate([np.atleast_1d(c) for c in cols]))),
                             shape=(N, N))

    def _dsa_factor(self, g):
        """Backend solver for the group-g DSA diffusion operator, built on
        first use (host: exact LU; device: capped inexact iterative)."""
        if self._dsa_fac[g] is None:
            self._dsa_fac[g] = self._make_diff_solver(self._dsa_matrix(g),
                                                      symmetric=True)
        return self._dsa_fac[g]

    # ---- CMFD outer acceleration ------------------------------------------
    def _sweep_currents(self, g, src_flat):
        """One sweep that also accumulates the per-cell-edge net currents.

        Returns (phi, J6): J6[k] (nr, nc) is the net current per unit edge
        length, outward from the type-t source cell, across edge type k of
        ``_EDGES`` (zero where the source cell is inactive). Face fluxes are
        the schemes' own: upwind cell flux for step, upwind corner flux per
        half-edge for SCB -- both make the transport cell balance exact, so
        div J + Sigma_t phi = src holds identically and CMFD's fixed point is
        the transport solution."""
        self._sweep_count += 1
        if self.engine == "levels":
            phi, psi = self._sweep_levels(g, src_flat)
            return phi, self._currents_from_psi(g, psi)
        if self.scheme == "scb":
            return self._sweep_currents_scb(g, src_flat)
        nr, nc = self.nr, self.nc
        rhs = np.where(self._act_flat, src_flat * self.area, 0.0)
        phi = np.zeros(self.N)
        J6 = np.zeros((6, nr, nc))
        for m in range(self.M):
            psi = self._lu(g, m)(rhs)
            phi += self.w[m] * psi
            psi3 = psi.reshape(nr, nc, 2)
            for k, (t, tn, nic, njc, nbr_act, src_act, (nxv, nyv)) in \
                    enumerate(self._nbr_maps):
                On = self.mu[m] * nxv + self.eta[m] * nyv
                if On > 0:                       # outflow: upwind = this cell
                    face = psi3[:, :, t]
                else:                            # inflow: upwind = neighbour (0 at bc)
                    face = np.where(nbr_act, psi3[nic, njc, tn], 0.0)
                J6[k] += (self.w[m] * On) * np.where(src_act, face, 0.0)
        return phi, J6

    def _sweep_currents_scb(self, g, src_flat):
        d = self._scb
        ac, K = d["ac"], d["K"]
        base = np.repeat(src_flat[ac] * (self.area / 3.0), 3)
        phi = np.zeros(self.N)
        Jh = np.zeros((K, 3, 2))                 # per half-edge (length h/2 folded in)
        for m in range(self.M):
            psi = self._lu(g, m)(base).reshape(K, 3)
            phi[ac] += self.w[m] * psi.mean(1)
            oe = self.mu[m] * d["ext_n"][..., 0] + self.eta[m] * d["ext_n"][..., 1]
            nbr = d["ext_nbr"]
            nbr_psi = np.where(nbr >= 0, psi.ravel()[np.clip(nbr, 0, None)], 0.0)
            face = np.where(oe > 0, psi[:, :, None], nbr_psi)
            Jh += self.w[m] * oe * (self.h / 2.0) * face
        return phi, self._fold_half_currents(Jh)

    def _fold_half_currents(self, Jh):
        """Fold per-half-edge currents (K, 3, 2; length h/2 folded in) into the
        per-cell-edge J6 (6, nr, nc), reported per unit length."""
        d = self._scb
        J6 = np.zeros((6, self.nr, self.nc))
        eo, ci, cj, ct = d["edge_of"], d["ci"], d["cj"], d["ct"]
        for t in (0, 1):
            sel = ct == t
            Je = np.zeros((int(sel.sum()), 3))
            for lc in range(3):
                for f in range(2):
                    Je[:, eo[t, lc, f]] += Jh[sel, lc, f]
            for e in range(3):
                J6[t * 3 + e][ci[sel], cj[sel]] = Je[:, e] / self.h
        return J6

    def _cmfd_factor(self, g, p, J6):
        """Solver for the group-g drift-corrected coarse operator (``_cmfd_matrix``)."""
        return self._make_cmfd_solver(self._cmfd_matrix(g, p, J6))

    def _cmfd_matrix(self, g, p, J6):
        """LU of the group-g drift-corrected triangular diffusion operator (the
        tri counterpart of the Cartesian CMFD matrix): interior face model
        J = -beta (phi_n - phi_c) + gamma (phi_n + phi_c) per unit length, with
        beta = sqrt(3) harm(D)/h (the TriGroupOperator coupling) plus the
        odCMFD-style thick-cell damping, gamma fitted to the transport current;
        faces onto inactive/off-mesh cells carry the transport leakage ratio.
        Assembled from both sides of every face (the transport currents are
        exactly antisymmetric), each side contributing its own row."""
        h, N = self.h, self.N
        s3 = np.sqrt(3.0)
        Lv = 4.0 / (s3 * h)                      # edge length / cell area
        st = self.st[g].reshape(-1)
        D = 1.0 / (3.0 * np.maximum(st, 1e-12))
        rem = st - self.ss_self[g].reshape(-1)
        cell = self._cell
        tiny = 1e-30
        diag = np.where(self._act_flat, rem, 1.0)
        rows, cols, vals = [np.arange(N)], [np.arange(N)], [diag]
        for k, (t, tn, nic, njc, nbr_act, src_act, _) in enumerate(self._nbr_maps):
            src = cell[:, :, t]
            nbr = cell[nic, njc, tn]
            both = src_act & nbr_act
            if both.any():
                s_, n_ = src[both], nbr[both]
                beta = s3 * harmonic_mean(D[s_], D[n_]) / h
                tau = np.maximum(st[s_], st[n_]) * h
                beta = beta + 0.25 * np.maximum(0.0, 1.0 - 1.0 / np.maximum(tau, tiny))
                gh = (J6[k][both] + beta * (p[n_] - p[s_])) \
                    / np.maximum(p[s_] + p[n_], tiny)
                rows.append(s_)
                cols.append(s_)
                vals.append(Lv * (beta + gh))
                rows.append(s_)
                cols.append(n_)
                vals.append(Lv * (-beta + gh))
            bnd = src_act & ~both                # vacuum / excised face
            if bnd.any():
                s_ = src[bnd]
                gb = J6[k][bnd] / np.maximum(p[s_], tiny)
                rows.append(s_)
                cols.append(s_)
                vals.append(Lv * gb)
        return sp.csr_matrix((np.concatenate(vals),
                              (np.concatenate(rows), np.concatenate(cols))),
                             shape=(N, N))

    def _faces_3d(self):
        """Directed faces of the prism mesh for CMFD, each yielded once per
        source side (currents are antisymmetric, so both sides give a row).
        Returns per face: source/neighbour flat-id + activity grids, the
        ordinate cosine Omega.n_hat(m), the face length/volume ratio Lv, the
        per-length diffusion coupling beta(Ds,Dn), and the normal-direction cell
        size (for odCMFD thick-cell damping)."""
        nr, nc, nz = self.nr, self.nc, self.nz
        h, dz, area = self.h, self.dz, self.area
        cell, act = self._cell, self.active
        ii, jj = np.meshgrid(np.arange(nr), np.arange(nc), indexing="ij")
        s3 = np.sqrt(3.0)
        Lv_lat, Lv_ax = 4.0 / (s3 * h), 1.0 / dz
        rad_per, ax_per = self.bc_radial == "periodic", self.bc_axial == "periodic"
        for (t, di, dj, tn, (nx, ny)) in _EDGES:              # lateral
            if rad_per:
                inb = np.ones((nr, nc), bool)
                ni, nj = (ii + di) % nr, (jj + dj) % nc
            else:
                inb = (ii + di >= 0) & (ii + di < nr) & (jj + dj >= 0) & (jj + dj < nc)
                ni, nj = np.clip(ii + di, 0, nr - 1), np.clip(jj + dj, 0, nc - 1)
            nbr = np.full((nr, nc, nz), -1)
            nbr_act = np.zeros((nr, nc, nz), bool)
            nbr[inb] = cell[ni[inb], nj[inb], tn, :]
            nbr_act[inb] = act[ni[inb], nj[inb], tn, :]
            yield (cell[:, :, t, :], act[:, :, t, :], nbr, nbr_act,
                   (nx, ny, 0.0), Lv_lat,
                   lambda Ds, Dn: s3 * harmonic_mean(Ds, Dn) / h, h)
        kk = np.arange(nz)
        for dk in (+1, -1):                                   # axial caps
            nk = kk + dk
            if ax_per:
                inbz = np.ones(nz, bool)
                nk2 = nk % nz
            else:
                inbz = (nk >= 0) & (nk < nz)
                nk2 = np.clip(nk, 0, nz - 1)
            nbr = np.full((nr, nc, 2, nz), -1)
            nbr_act = np.zeros((nr, nc, 2, nz), bool)
            nbr[:, :, :, inbz] = cell[:, :, :, nk2[inbz]]
            nbr_act[:, :, :, inbz] = act[:, :, :, nk2[inbz]]
            yield (cell, act, nbr, nbr_act, (0.0, 0.0, float(dk)), Lv_ax,
                   lambda Ds, Dn: harmonic_mean(Ds, Dn) / dz, dz)

    def _sweep_currents_3d(self, g, src_flat, ang=None):
        """Prism sweep that also folds the per-face net current density
        J = sum_m w_m (Omega.n_hat) psi_upwind (upwind = source cell on outflow,
        neighbour on inflow), one array per directed face of _faces_3d, so the
        transport cell balance div J + Sigma_t phi = src holds and CMFD's fixed
        point is the transport solution."""
        M, N = self.M, self.N
        if self.engine == "levels":
            if ang is not None:                       # P_L: per-ordinate source
                phi, _ = self._sweep_aniso_dev(g, self.xp.asarray(src_flat),
                                               self.xp.asarray(ang))
                phi, psi = asnumpy(phi).copy(), self._bufs["psi"]
            else:
                phi, psi = self._sweep_levels(g, src_flat)
            psi_mn = asnumpy(psi).reshape(M, N)
        else:
            self._sweep_count += 1
            psi_mn = np.stack([self._lu(g, m)(np.where(
                self._act_flat, (src_flat if ang is None else src_flat + ang[m]) * self.vol,
                0.0)) for m in range(M)])
            phi = (self.w[:, None] * psi_mn).sum(0)
        return phi, self._fold_currents_3d(psi_mn)

    def _fold_currents_3d(self, psi_mn):
        """The per-face net current densities of _sweep_currents_3d from a
        step angular flux (M, N) on the host (also the transient CMFD's)."""
        M = self.M
        currents = []
        for (src, src_act, nbr, nbr_act, (nx, ny, nz_), Lv, beta, hd) \
                in self._faces_3d():
            J = np.zeros(src.shape)
            for m in range(M):
                c = self.mu[m] * nx + self.eta[m] * ny + self.xi[m] * nz_
                if c > 0.0:
                    face = psi_mn[m][src]
                elif c < 0.0:
                    face = np.where(nbr_act, psi_mn[m][nbr], 0.0)
                else:
                    continue
                J += (self.w[m] * c) * np.where(src_act, face, 0.0)
            currents.append(J)
        return currents

    def _sweep_currents_scb_3d(self, g, src_flat, ang=None):
        """CMFD currents for the SCB prism scheme, in the same _faces_3d
        per-cell-face convention as _sweep_currents_3d. The transport current
        density across a lateral cell face is the mean of its corner half-face
        densities (two corners, or four with axial corners; each J = sum_m w_m
        (Omega.n_hat) psi_upwind, upwind = own corner on outflow, the neighbour
        prism's corner on inflow); across an axial cap it is the mean over the
        three corners on that cap. Works for the LU and levels engines."""
        M, N = self.M, self.N
        d = self._scb
        ac, K, nco = d["ac"], d["K"], d["nc"]
        if self.engine == "levels":
            if ang is not None:                       # P_L: per-ordinate source
                phi, _ = self._sweep_aniso_dev(g, self.xp.asarray(src_flat),
                                               self.xp.asarray(ang))
                phi, psi = asnumpy(phi).copy(), self._bufs["psi"]
            else:
                phi, psi = self._sweep_levels(g, src_flat)
            return phi, self._fold_currents_scb_3d(psi, self.xp)   # on the device
        self._sweep_count += 1
        psi3 = np.stack([self._lu(g, m)(np.repeat(
            (src_flat if ang is None else src_flat + ang[m])[ac] * (self.vol / nco), nco)
        ).reshape(K, nco) for m in range(M)])
        phi = np.zeros(N)
        phi[ac] = (self.w[:, None] * psi3.mean(2)).sum(0)
        return phi, self._fold_currents_scb_3d(psi3, np)

    def _fold_currents_scb_3d(self, psi, xp):
        """The per-face currents of _sweep_currents_scb_3d from an SCB corner
        angular flux (M K nc values on the backend ``xp``; also the transient
        CMFD's)."""
        N, d = self.N, self._scb
        ac, K = d["ac"], d["K"]
        t_fold = time.perf_counter()
        Jh, Ja = self._scb3d_corner_currents(psi, xp)
        aidx = np.full(N, -1)
        aidx[ac] = np.arange(K)
        cell = self._cell
        currents = []
        for i in range(6):                                   # lateral, _EDGES order
            t, e = (0, i) if i < 3 else (1, i - 3)
            r = aidx[cell[:, :, t, :]]                       # (nr,nc,nz), -1 excised
            mrk = r >= 0
            J = np.zeros(r.shape)
            pairs = d["edge_corners"][(t, e)]               # corner faces on edge e
            for lc, f in pairs:                              # (equal areas: mean)
                J[mrk] += Jh[r[mrk], lc, f] / len(pairs)
            currents.append(J)
        for sgn in (1.0, -1.0):                              # axial dk=+1, -1
            r = aidx[cell]                                   # (nr,nc,2,nz)
            mrk = r >= 0
            J = np.zeros(r.shape)
            cc, aa = np.nonzero(d["ax_sign"] == sgn)         # the 3 corners on the cap
            J[mrk] = Ja[r[mrk]][:, cc, aa].mean(1)
            currents.append(J)
        tm = self.__dict__.setdefault("t_cmfd_parts", {})
        tm["host_fold"] = tm.get("host_fold", 0.0) + time.perf_counter() - t_fold
        return currents

    def _scb3d_corner_currents(self, psi, xp):
        """Per-corner net current densities J = sum_m w_m (Omega.n) psi_upwind
        through the external lateral half-faces (K, nc, 2) and axial caps
        (K, nc, A), upwind = own corner on outflow, the neighbour's on inflow.
        Computed on the backend holding ``psi`` (levels engine: the device), in
        ordinate chunks; returned on the host."""
        d = self._scb
        K, nco, M = d["K"], d["nc"], self.M
        key = "_scb_cur_dev" if xp is not np else "_scb_cur_host"
        cache = getattr(self, key, None)
        if cache is None:
            cache = dict(extn=xp.asarray(d["ext_n"]),
                         enbr=xp.asarray(np.maximum(d["ext_nbr"], 0)),
                         evalid=xp.asarray(d["ext_nbr"] >= 0),
                         anbr=xp.asarray(np.maximum(d["ax_nbr"], 0)),
                         avalid=xp.asarray(d["ax_nbr"] >= 0),
                         axs=xp.asarray(d["ax_sign"]),
                         mu=xp.asarray(self.mu), eta=xp.asarray(self.eta),
                         xi=xp.asarray(self.xi), w=xp.asarray(self.w))
            setattr(self, key, cache)
        c = cache
        psi3 = xp.asarray(psi).reshape(M, K, nco)
        pflat = psi3.reshape(M, K * nco)
        A = d["ax_sign"].shape[1]
        Jh = xp.zeros((K, nco, 2))
        Ja = xp.zeros((K, nco, A))
        chunk = max(1, int(1.5e8 // max(1, K * nco * 2)))
        for m0 in range(0, M, chunk):
            m1 = min(M, m0 + chunk)
            ps, pf, w = psi3[m0:m1], pflat[m0:m1], c["w"][m0:m1]
            oe = (c["mu"][m0:m1, None, None, None] * c["extn"][None, ..., 0]
                  + c["eta"][m0:m1, None, None, None] * c["extn"][None, ..., 1])
            nb = xp.where(c["evalid"][None], pf[:, c["enbr"]], 0.0)
            face = xp.where(oe > 0.0, ps[..., None], nb)
            Jh += (w[:, None, None, None] * oe * face).sum(0)
            oz = c["xi"][m0:m1, None, None, None] * c["axs"][None, None]
            nb = xp.where(c["avalid"][None], pf[:, c["anbr"]], 0.0)
            face = xp.where(oz > 0.0, ps[..., None], nb)
            Ja += (w[:, None, None, None] * oz * face).sum(0)
        return asnumpy(Jh), asnumpy(Ja)

    def _cmfd_factor_3d(self, g, p, currents):
        """Solver for the group-g drift-corrected prism diffusion operator (LU,
        or multigrid when cmfd_solver='mg' -- 3D sparse LU is O(N^2)/O(N^4/3)
        fill and blows up, while AMG stays O(N))."""
        t0 = time.perf_counter()
        A = self._cmfd_matrix_3d(g, p, currents)
        dump = os.environ.get("GARNET_DUMP_CMFD")       # solver studies: one per group
        if dump and not os.path.exists(os.path.join(dump, f"cmfd_g{g}.npz")):
            os.makedirs(dump, exist_ok=True)
            sp.save_npz(os.path.join(dump, f"cmfd_g{g}.npz"), A.tocsr())
        t1 = time.perf_counter()
        if self.cmfd_reuse and getattr(self, "cmfd_solver", "lu") == "lu":
            solve = self._cmfd_reuse_solver(g, A)
        else:
            solve = self._make_cmfd_solver(A)
        tm = self.__dict__.setdefault("t_cmfd_parts", {})
        tm["assembly"] = tm.get("assembly", 0.0) + t1 - t0
        tm["lu_or_amg_setup"] = tm.get("lu_or_amg_setup", 0.0) + time.perf_counter() - t1
        return solve

    def _cmfd_matrix_3d(self, g, p, currents):
        """Assemble the drift-corrected FV diffusion operator on the prism mesh
        (scipy CSR, host): per directed face J = -beta (phi_n - phi_c) +
        gamma (phi_n + phi_c), beta the TriGroupOperator lateral/axial coupling
        with odCMFD thick-cell damping, gamma fitted to the transport current;
        excised/boundary faces carry the transport leakage ratio. Per volume
        (Lv = face length / cell volume), from both sides of every face."""
        N = self.N
        st = self.st[g].reshape(-1)
        D = 1.0 / (3.0 * np.maximum(st, 1e-12))
        rem = st - self.ss_self[g].reshape(-1)
        tiny = 1e-30
        diag = np.where(self._act_flat, rem, 1.0)
        rows, cols, vals = [np.arange(N)], [np.arange(N)], [diag]
        for (src, src_act, nbr, nbr_act, _n, Lv, beta_fn, hd), J in zip(
                self._faces_3d(), currents):
            both = src_act & nbr_act
            if both.any():
                s_, n_ = src[both], nbr[both]
                beta = beta_fn(D[s_], D[n_])
                tau = np.maximum(st[s_], st[n_]) * hd        # optical thickness
                beta = beta + 0.25 * np.maximum(0.0, 1.0 - 1.0
                                                / np.maximum(tau, tiny))
                gh = (J[both] + beta * (p[n_] - p[s_])) \
                    / np.maximum(p[s_] + p[n_], tiny)
                rows.append(s_)
                cols.append(s_)
                vals.append(Lv * (beta + gh))
                rows.append(s_)
                cols.append(n_)
                vals.append(Lv * (-beta + gh))
            bnd = src_act & ~both
            if bnd.any():
                s_ = src[bnd]
                gb = J[bnd] / np.maximum(p[s_], tiny)
                rows.append(s_)
                cols.append(s_)
                vals.append(Lv * gb)
        return sp.csr_matrix((np.concatenate(vals),
                              (np.concatenate(rows), np.concatenate(cols))),
                             shape=(N, N))

    def _cmfd_reuse_solver(self, g, A):
        """Group g's CMFD solve with a lagged factorization (``cmfd_reuse``):
        GMRES on the current drift matrix A, preconditioned by the group's last
        LU and started from that LU's solution; the LU is rebuilt when a solve
        needs more than ``cmfd_reuse`` iterations or does not converge (then
        that solve is redone with the fresh LU, so every returned x solves A)."""
        from scipy.sparse.linalg import LinearOperator, gmres
        cache = self.__dict__.setdefault("_cmfd_lu", {})
        stats = self.__dict__.setdefault("cmfd_reuse_stats",
                                         {"factorizations": 0, "gmres_solves": 0,
                                          "gmres_iterations": 0})
        ent = cache.get(g)
        Ac = A.tocsr()
        if ent is None or ent["stale"]:
            ent = {"lu": factorized(A.tocsc()), "stale": False}
            cache[g] = ent
            stats["factorizations"] += 1
            fresh = True
        else:
            fresh = False
        N = A.shape[0]

        def host_solve(b):
            lu = ent["lu"]
            if fresh and ent.get("exact_for") is Ac:
                return lu(b)
            x0 = lu(b)
            it = [0]
            M = LinearOperator((N, N), matvec=lu, dtype=float)
            x, info = gmres(Ac, b, x0=x0, M=M, rtol=1e-11, atol=0.0, restart=20,
                            maxiter=max(1, self.cmfd_reuse),
                            callback=lambda _: it.__setitem__(0, it[0] + 1),
                            callback_type="pr_norm")
            stats["gmres_solves"] += 1
            stats["gmres_iterations"] += it[0]
            if info != 0 or it[0] > self.cmfd_reuse:
                ent["lu"] = factorized(A.tocsc())          # refresh now, redo exactly
                ent["exact_for"] = Ac
                stats["factorizations"] += 1
                return ent["lu"](b)
            return x

        if fresh:
            ent["exact_for"] = Ac
        if self.xp is np:
            return host_solve
        xp = self.xp
        return lambda b: xp.asarray(host_solve(asnumpy(b)))

    def _make_cmfd_solver(self, A):
        """Solver for a CMFD drift matrix. Default: scipy sparse LU. With
        cmfd_solver='mg': smoothed-aggregation multigrid preconditioning a
        BiCGStab solve (the drift operator is non-symmetric), which stays O(N)
        where the 3D LU factorisation blows up. On the GPU the multigrid
        hierarchy (built once on the host by pyamg) is moved to the device and
        the V-cycle + BiCGStab run there, so -- with the device-resident
        _cmfd_power -- the CMFD solves never leave the GPU.

        The default LU is a *host* solver, but ``_cmfd_power`` runs on the
        solver's backend, so on GPU it hands the LU device arrays. Bridging the
        bus is therefore this function's job, not the caller's: the returned
        callable takes and returns backend arrays either way. The round trip is
        inherent to choosing a host factorization -- use cmfd_solver="mg" to
        keep the CMFD solve on the device."""
        if getattr(self, "cmfd_solver", "lu") != "mg":
            solve = factorized(A.tocsc())
            if self.xp is np:
                return solve
            xp = self.xp
            return lambda b: xp.asarray(solve(asnumpy(b)))
        from .linalg import seeded_sa_solver
        try:
            import pyamg  # noqa: F401
        except ImportError as e:                             # optional dependency
            raise ImportError("cmfd_solver='mg' needs pyamg (pip install pyamg) "
                              "-- the O(N) CMFD solve for large 3D meshes") from e
        xp = self.xp
        # seeded, global RNG untouched: bit-reproducible levels and solves
        ml = seeded_sa_solver(A.tocsr(), max_coarse=400)
        if xp is np:
            return lambda b: ml.solve(b, tol=1e-9, accel="bicgstab", maxiter=200)
        import cupyx.scipy.sparse as csp
        from .linalg import bicgstab
        levels = []
        for L in ml.levels[:-1]:
            La = L.A.tocsr()
            levels.append((csp.csr_matrix(La), xp.asarray(1.0 / La.diagonal()),
                           csp.csr_matrix(L.P.tocsr()), csp.csr_matrix(L.R.tocsr())))
        coarse = factorized(ml.levels[-1].A.tocsc())          # tiny, host
        Ad = csp.csr_matrix(A.tocsr())
        w = 0.7                                               # damped Jacobi

        def vcycle(b, i=0):
            if i == len(levels):
                return xp.asarray(coarse(asnumpy(b)))         # coarse solve on host
            La, Dinv, P, R = levels[i]
            x = xp.zeros_like(b)
            for _ in range(2):
                x = x + w * Dinv * (b - La @ x)
            x = x + P @ vcycle(R @ (b - La @ x), i + 1)
            for _ in range(2):
                x = x + w * Dinv * (b - La @ x)
            return x

        def solve(b):
            x, _ = bicgstab(lambda y: Ad @ y, b, xp.zeros_like(b), None, xp,
                            rtol=1e-9, maxiter=200, precond=vcycle)
            return x
        return solve

    def _solve_group(self, g, qext_flat, phi0, tol, iface_in=None):
        """Within-group scattering solve with the configured acceleration; the
        boundary is vacuum/periodic (folded into L_Omega), so no boundary fixed
        point is needed. iface_in injects a hybrid incoming flux on interface
        half-edges (a fixed source, so only b carries it)."""
        ss = self.ss_self[g].reshape(-1)
        b = self._sweep(g, qext_flat, iface_in)              # source-only response
        tol = min(tol, 1e-4)

        if self.acceleration in ("gmres", "dsa-gmres"):
            def op(x):                                       # (I - T) x, T = scatter sweep
                return x - self._sweep(g, ss * x)

            A = LinearOperator((self.N, self.N), matvec=op, dtype=float)
            M = None
            if self.acceleration == "dsa-gmres":
                fac = self._dsa_factor(g)

                def prec(x):                                 # M = I + F^-1 Sigma_s
                    return x + fac(ss * x)
                M = LinearOperator((self.N, self.N), matvec=prec, dtype=float)
            phi, _ = gmres(A, b, x0=phi0, M=M, rtol=tol, atol=0.0, maxiter=400)
            return phi

        # levels engine: run the whole source iteration device-resident.
        if self.engine == "levels" and iface_in is None:
            return self._solve_group_dev(g, qext_flat, phi0, tol)

        # (DSA-accelerated) source iteration, mirroring the Cartesian solver:
        # each sweep is followed by the diffusion error correction; if the
        # update norm stops contracting the acceleration is dropped.
        accelerate = self.acceleration == "dsa"
        fac = self._dsa_factor(g) if accelerate else None
        phi = np.asarray(phi0, float).copy()
        prev = None
        bad = 0
        for _ in range(self.max_inner):
            half = b + self._sweep(g, ss * phi)
            new = half + fac(ss * (half - phi)) if accelerate else half
            d = np.max(np.abs(new - phi))
            scale = max(np.max(np.abs(new)), 1e-300)
            phi = new
            if d <= tol * scale:
                break
            if accelerate:
                if prev is not None and d > prev:
                    bad += 1
                    if bad >= 3:
                        accelerate = False
                else:
                    bad = 0
                prev = d
        return phi

    def _sync(self):
        """Block until queued device work is done -- makes wall-clock timers
        honest on GPU (a no-op on NumPy)."""
        if self.xp is not np:
            self.xp.cuda.Stream.null.synchronize()

    # garnet._eigen_driver in place of the loop of ``solve``: the same iterates
    # to rounding. Private and temporary, until every method has moved.
    _shared_eigen_driver = False

    def _solve_shared(self, t0, phi, tol_k, tol_source, max_outer, verbose, drift):
        sweeps0 = self._sweep_count
        engine = _TriSNSolveEngine(self, phi, drift)
        out = EigenDriver(
            engine, np,
            tolerance=InnerTolerance(
                share=self.CORNER_SHARE if engine.corner and engine.has_coarse else 0.05,
                floor=max(0.01 * tol_k, 1e-10), with_k=True),
            stopping=StoppingTest(tol_k, tol_source,
                                  inner_limit=np.nextafter(max(1e-8, tol_k), 0.0)),
            # Anderson on the outers without an accepted CMFD
            mixing=SourceAnderson(6, np, guard="restart"),
            max_outer=max_outer, verbose=verbose).solve(engine.source(), 1.0)
        if engine.aniso:
            self._last_moments = engine.mom
        if engine.corner:
            self._cfield_cache.clear()
        return SNResult(
            k_eff=out.k, flux=np.stack([x.reshape(self.grid.shape) for x in engine.phi]),
            converged=out.converged, outer_iterations=out.outers,
            solve_seconds=time.perf_counter() - t0, n_ordinates=self.M,
            k_history=out.k_history, n_sweeps=self._sweep_count - sweeps0)

    def solve(self, tol_k: float = 1e-7, tol_source: float = 1e-6,
              max_outer: int = 500, verbose: bool = False, phi0=None) -> SNResult:
        """k-eigenvalue solve. ``phi0`` (G, *grid.shape), optional: the
        starting scalar flux (e.g. the previous coupling iterate's), in place
        of the flat guess. Only the flux is warm-started -- k still starts at
        1, so the first outer does real work on new cross sections (seeding k
        as well can stop the power iteration before the flux responds; see
        docs/coupling.md, "Warm starting")."""
        t0 = time.perf_counter()
        G, N = self.G, self.N
        sweeps0 = self._sweep_count
        self.t_groups = self.t_cmfd = self.t_power = 0.0   # component wall times
        # Moving fuel (garnet.precursor_drift): F -> per-group extra emission,
        # set by the transient that owns the flow (as the Cartesian engine)
        drift = getattr(self, "delayed_drift", None)
        if drift is not None and (self.outer_acceleration == "cmfd" or self.adjoint):
            raise Unsupported("precursor drift in the S_N eigenproblem: forward "
                              "power iteration only (no CMFD outer acceleration)")
        if phi0 is None:
            phi = [np.where(self._act_flat, 1.0, 0.0) for _ in range(G)]
        else:
            phi = [np.where(self._act_flat,
                            np.asarray(asnumpy(phi0[g]), dtype=float).reshape(-1), 0.0)
                   for g in range(G)]
        if self._shared_eigen_driver:
            return self._solve_shared(t0, phi, tol_k, tol_source, max_outer, verbose, drift)
        nsf = [self.nsf[g].reshape(-1) for g in range(G)]
        chi = [self.chi[g].reshape(-1) for g in range(G)]
        ss = [self.ss_self[g].reshape(-1) for g in range(G)]
        scat = [[None if self.scatter[gf][g] is None
                 else self.scatter[gf][g].reshape(-1) for g in range(G)]
                for gf in range(G)]
        fiss = sum(nsf[g] * phi[g] for g in range(G))
        corner = self._corner
        aniso = self._aniso and not corner      # the corner form holds its moments
        if corner:
            self._corner_start(phi)
        # Gauss-Seidel over groups in the direction the transfers run: fast to
        # thermal, and thermal to fast for the adjoint (transposed transfers).
        order = list(range(G))[::-1] if self.adjoint else list(range(G))
        if aniso:                               # higher flux moments per group
            mom = [np.zeros((len(self._mom_l), N)) for _ in range(G)]
        n_act = float(self._act_flat.sum())
        total = fiss.sum()
        k = 1.0
        prev_rel = prev_err = 1.0
        k_hist = []
        converged = False
        outer = 0
        hist = []                                            # Anderson (fsrc_in, raw)
        # outers accepted from the coarse CMFD: Anderson on the group fluxes
        mixer = None
        coarse = self.cmfd_steady_blocks > 1 or self.cmfd_coarsening_z > 1
        if self.outer_acceleration == "cmfd" and coarse:
            from ._coarse_cmfd import CoarseOuterMixer
            mixer = CoarseOuterMixer(nsf)
        share = 0.05
        if corner and self.outer_acceleration == "cmfd":
            mixer, share = self._corner_mixer(nsf), self.CORNER_SHARE
        for outer in range(1, max_outer + 1):
            fs = fiss / k
            tol = min(1e-3, max(share * prev_rel, 0.01 * tol_k, 1e-10))
            fiss_in = fiss
            phi_new = [None] * G
            mom_new = [None] * G
            tg = time.perf_counter()
            extra = None if drift is None else drift(fs)
            if corner:
                corner_in = list(self._cphi)
                corner_fs = self._corner_fission(fs, nsf)
            for g in order:
                if corner:
                    more = None
                    if extra is not None and np.ndim(extra[g]):
                        more = self._corner_fission(np.asarray(
                            asnumpy(extra[g]), dtype=float).reshape(-1), nsf)
                    phi_new[g] = self._solve_group_corner(g, corner_fs, chi, scat, tol, more)
                    continue
                q = chi[g] * fs
                if extra is not None and np.ndim(extra[g]):
                    q = q + np.asarray(asnumpy(extra[g]), dtype=float).reshape(-1)
                for gf in range(G):
                    if gf != g and scat[gf][g] is not None:
                        src = phi[gf] if phi_new[gf] is None else phi_new[gf]
                        q = q + scat[gf][g] * src
                if aniso:
                    latest = [mom[gf] if mom_new[gf] is None else mom_new[gf]
                              for gf in range(G)]
                    S_ext = self._moment_source(g, latest, exclude_self=True)
                    phi_new[g], mom_new[g] = self._solve_group_aniso(
                        g, q, S_ext, phi[g], mom[g], tol)
                else:
                    phi_new[g] = self._solve_group(g, q, phi[g], tol)
            self._sync()
            self.t_groups += time.perf_counter() - tg
            cmfd_ok = False
            if self.outer_acceleration == "cmfd":
                # one current-accumulating sweep per group with the converged
                # within-group source -> consistent (flux, current) pairs; the
                # drift-corrected diffusion eigensolve replaces the iterate.
                tc = time.perf_counter()
                phi_h, facs = [None] * G, [None] * G
                if corner:
                    phi_h, facs = self._corner_currents(corner_fs, chi, scat)
                    if not coarse:
                        factor = (self._wielandt_cmfd().matrix if self.cmfd_eigen == "wielandt"
                                  else self._cmfd_factor_3d if self.is3d else self._cmfd_factor)
                        facs = [factor(g, phi_h[g], facs[g]) for g in range(G)]
                for g in range(G) if not corner else ():
                    q = chi[g] * fs
                    for gf in range(G):
                        if gf != g and scat[gf][g] is not None:
                            q = q + scat[gf][g] * phi_new[gf]
                    wl = self.cmfd_eigen == "wielandt"
                    if aniso and self.is3d:
                        t_a = time.perf_counter()
                        ang = self._expand(self._moment_source(g, mom_new,
                                                               exclude_self=False))
                        cur_fn = (self._sweep_currents_scb_3d if self.scheme == "scb"
                                  else self._sweep_currents_3d)
                        t_b = time.perf_counter()
                        ps, cur = cur_fn(g, ss[g] * phi_new[g] + q, ang)
                        t_c = time.perf_counter()
                        facs[g] = (cur if coarse else self._wielandt_cmfd().matrix(g, ps, cur)
                                   if wl else self._cmfd_factor_3d(g, ps, cur))
                        t_d = time.perf_counter()
                        tm = self.__dict__.setdefault("t_cmfd_parts", {})
                        for key, dt in (("ang_source", t_b - t_a), ("current_sweep", t_c - t_b),
                                        ("factor", t_d - t_c)):
                            tm[key] = tm.get(key, 0.0) + dt
                    elif aniso:
                        ang = self._expand(self._moment_source(g, mom_new,
                                                               exclude_self=False))
                        ps, J6, _ = self._sweep_currents_aniso(
                            g, ss[g] * phi_new[g] + q, ang)
                        facs[g] = (J6 if coarse else self._wielandt_cmfd().matrix(g, ps, J6)
                                   if wl else self._cmfd_factor(g, ps, J6))
                    elif self.is3d:
                        cur_fn = (self._sweep_currents_scb_3d if self.scheme == "scb"
                                  else self._sweep_currents_3d)
                        ps, cur = cur_fn(g, ss[g] * phi_new[g] + q)
                        facs[g] = (cur if coarse else self._wielandt_cmfd().matrix(g, ps, cur)
                                   if wl else self._cmfd_factor_3d(g, ps, cur))
                    else:
                        ps, J6 = self._sweep_currents(g, ss[g] * phi_new[g] + q)
                        facs[g] = (J6 if coarse else self._wielandt_cmfd().matrix(g, ps, J6)
                                   if wl else self._cmfd_factor(g, ps, J6))
                    phi_h[g] = ps
                self._sync()
                tp = time.perf_counter()
                if coarse:
                    # coarse-mesh CMFD: facs holds each group's face currents
                    tol_c = min(1e-4, max(1e-10, 0.01 * prev_rel))
                    phi_c, k_c, cmfd_ok = self._coarse_cmfd().update(
                        phi_h, facs, k, tol_c, self.cmfd_shift)
                elif self.cmfd_eigen == "wielandt":
                    # inexact CMFD: tolerance tied to the outer residual
                    tol_c = min(1e-4, max(1e-10, 0.01 * prev_rel))
                    c = self._wielandt_cmfd()
                    phi_c, k_c, cmfd_ok, _ = c.eigensolve(
                        facs, [np.asarray(asnumpy(x)) for x in phi_h], k, tol_c,
                        self.cmfd_shift)
                    if not cmfd_ok:
                        self.cmfd_retries += 1
                        phi_c, k_c, cmfd_ok, _ = c.eigensolve(
                            facs, [np.asarray(asnumpy(x)) for x in phi_h], k, tol_c,
                            10.0 * self.cmfd_shift)
                else:
                    phi_c, k_c, cmfd_ok = _cmfd_power(facs, nsf, chi, scat, phi_h, k,
                                                      xp=self.xp, group_order=order)
                self.t_power += time.perf_counter() - tp
                self.t_cmfd += time.perf_counter() - tc
                if cmfd_ok:
                    if aniso:
                        # CMFD corrects the scalar flux; the higher moments
                        # follow it cell by cell
                        for g in range(G):
                            ph, pc = asnumpy(phi_h[g]), asnumpy(phi_c[g])
                            ratio = np.divide(pc, ph, out=np.ones_like(ph),
                                              where=np.abs(ph) > 1e-300)
                            mom_new[g] = mom_new[g] * ratio[None, :]
                    phi_new = phi_c
            fiss_new = sum(nsf[g] * phi_new[g] for g in range(G))
            total_new = fiss_new.sum()
            k_new = k_c if cmfd_ok else k * total_new / total
            dk = abs(k_new - k)
            rel = max(np.max(np.abs(phi_new[g] - phi[g])) /
                      max(np.max(np.abs(phi_new[g])), 1e-30) for g in range(G))
            if corner:
                self._corner_follow([asnumpy(p) for p in phi_new])
                rel = max(rel, max(
                    float(self._cxp.max(self._cxp.abs(a - b)))
                    / max(float(self._cxp.max(self._cxp.abs(a))), 1e-30)
                    for a, b in zip(self._cphi, corner_in)))
            phi_in, phi, k = phi, phi_new, k_new
            if aniso:
                mom = mom_new
                self._last_moments = mom
            k_hist.append(k)
            if verbose:
                print(f"  outer {outer:3d}  k = {k:.7f}  dk = {dk:.2e}  rel = {rel:.2e}")
            if dk < tol_k and rel < tol_source and tol < max(1e-8, tol_k):
                converged = True
                break
            if cmfd_ok:
                # CMFD already accelerated the update; Anderson would mix in
                # stale pre-CMFD pairs, so take the iterate as-is -- or, from
                # the coarse CMFD, mix it with the earlier accepted ones.
                hist = []
                fiss = fiss_new
                total = total_new
                if corner and mixer is not None and outer < max_outer:
                    phi = self._corner_mix(mixer, corner_in, rel)
                    fiss = sum(nsf[g] * phi[g] for g in range(G))
                    total = fiss.sum()
                elif mixer is not None and outer < max_outer:   # never return a mixed flux
                    raw = phi
                    phi, fiss = mixer(phi_in, [asnumpy(p) for p in phi], rel)
                    total = fiss.sum()
                    if aniso:                 # the higher moments follow cell by cell
                        for g in range(G):
                            r0 = asnumpy(raw[g])
                            ratio = np.divide(phi[g], r0, out=np.ones_like(phi[g]),
                                              where=np.abs(r0) > 1e-300)
                            mom[g] = mom[g] * ratio[None, :]
            else:
                if mixer is not None:
                    mixer.reset()
                # Anderson-accelerate the fission source (the loosely-coupled
                # core has a dominance ratio near 1, so power iteration crawls).
                raw = fiss_new * (n_act / total_new)         # mean active source = 1
                if rel > 1.1 * prev_err:
                    hist = []
                hist.append((fiss_in, raw))
                if len(hist) > 6:
                    hist.pop(0)
                fiss = _anderson(hist)
                fiss *= n_act / fiss.sum()
                total = fiss.sum()
            prev_rel = max(rel, dk)
            prev_err = rel
        flux = np.stack([phi[g].reshape(self.grid.shape) for g in range(G)])
        if corner:
            self._cfield_cache.clear()
        return SNResult(k_eff=k, flux=flux, converged=converged,
                        outer_iterations=outer,
                        solve_seconds=time.perf_counter() - t0,
                        n_ordinates=self.M, k_history=k_hist,
                        n_sweeps=self._sweep_count - sweeps0)


def sn_effective_kinetics(forward_solver, forward, adjoint_solver, adjoint, kinetics, *,
                          k0: float | None = None, rho: float = 0.0, angular: bool = True):
    """Adjoint-weighted point-kinetics parameters of a triangular S_N state.

    ``forward``/``adjoint`` are the :class:`SNResult` of ``forward_solver`` and
    of ``adjoint_solver`` (``adjoint=True``, same problem). Returns
    :class:`garnet.quasistatic.EffectiveKinetics` with

    * beta_eff,i = <phi+, chi_d,i beta_i nuSf phi> / <phi+, chi nuSf phi>, from
      the scalar fluxes (fission and delayed emission are isotropic, so this
      is the exact discrete bilinear form; with corner sources phi+ is
      weighted inside each triangle by the production, since 2026-12-29);
    * Lambda = k0 <psi+, psi / v> / <psi+, chi nuSf psi>, where the angular
      product is the exact ordinate sum of the discrete solution, W sum_m w_m
      psi+(O_m) psi(O_m) per cell (corner by corner for SCB), psi+(O) =
      psi~(-O) and W the weight sum -- the product of the quasi-static S_N
      projection, isotropic scattering included. One more sweep of each
      solve rebuilds the angular fluxes, one group at a time. It equals the
      1/v insertion (Sigma_t + eps/v). ``angular=False`` keeps the scalar
      product phi+ phi. (Until 2026-12-28 the P_L flux moments, hence the
      scalar product for isotropic scattering.)

    ``k0`` defaults to the forward k; ``rho`` is stored as given (for a
    quasi-static march, 1 - k0 / k(theta)). Global (G,) speeds only.
    """
    from .quasistatic import EffectiveKinetics

    if forward_solver.adjoint or not adjoint_solver.adjoint:
        raise ValueError("pass the forward solver first and an adjoint=True solver second")
    G = forward_solver.G
    v = np.asarray(kinetics.velocities, dtype=float)
    if v.shape != (G,):
        raise ValueError("sn_effective_kinetics needs global (G,) speeds")
    k0 = float(forward.k_eff if k0 is None else k0)
    phi = np.asarray(asnumpy(forward.flux), dtype=float).reshape(G, -1)
    adj = np.asarray(asnumpy(adjoint.flux), dtype=float).reshape(G, -1)
    nsf = np.asarray(forward_solver.nsf, dtype=float).reshape(G, -1)
    chi = np.asarray(forward_solver.chi, dtype=float).reshape(G, -1)
    V = float(forward_solver._measure)
    fission = (nsf * phi).sum(axis=0)
    fission_importance = V * float((adj * chi * fission[None]).sum())
    time_importance = V * float(((adj * phi).sum(axis=1) / v).sum())
    if angular:
        from ._qs_shapes import angular_product, corner_fluxes, eigen_psi, reversed_ordinates
        xp = forward_solver.xp
        reverse = xp.asarray(reversed_ordinates(adjoint_solver))
        pairs = zip(eigen_psi(xp, forward_solver, phi, float(forward.k_eff)),
                    eigen_psi(xp, adjoint_solver, adj, float(adjoint.k_eff)))
        time_importance, corners = 0.0, ([], [])
        for g, (psi, plus) in enumerate(pairs):
            time_importance += V * float(xp.sum(angular_product(
                xp, forward_solver, xp.asarray(plus)[reverse], xp.asarray(psi)))) / v[g]
            for held, field in zip(corners, (psi, plus)):     # the integral: O or -O
                held.extend(corner_fluxes(xp, forward_solver, [field]) or [])
        if corners[0]:                       # emission with the production's corner shape
            from ._qs_shapes import emission_weight
            adj = np.asarray(asnumpy(emission_weight(xp, forward_solver, nsf, *corners,
                                                     xp.asarray(adj)))).reshape(G, -1)
            fission_importance = V * float((adj * chi * fission[None]).sum())
    if fission_importance <= 0.0 or time_importance <= 0.0:
        raise ValueError("forward/adjoint shapes have non-positive importance")
    beta = np.asarray(kinetics.beta, dtype=float)
    if beta.ndim != 1:
        raise ValueError("sn_effective_kinetics needs global (I,) beta")
    chi_d = kinetics.chi_delayed
    beta_eff = []
    for i, b in enumerate(beta):
        if chi_d is None:
            spectrum = chi
        else:
            cd = np.asarray(chi_d, dtype=float)
            spectrum = (cd if cd.ndim == 1 else cd[i])[:, None] * np.ones_like(chi)
        beta_eff.append(V * float((adj * spectrum * b * fission[None]).sum())
                        / fission_importance)
    return EffectiveKinetics(rho=float(rho), generation_time=k0 * time_importance
                             / fission_importance, beta=np.array(beta_eff),
                             decay=np.asarray(kinetics.decay, dtype=float).copy(),
                             time_importance=time_importance,
                             fission_importance=fission_importance)
