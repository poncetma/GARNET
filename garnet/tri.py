"""Body-fitted triangular finite-volume mesh for hexagonal cores (2D or
extruded 3D prisms).

A pointy-top hexagon subdivides *exactly* into 6 r^2 equilateral triangles, so
a triangular mesh refines a hex-assembly core with no staircase at assembly or
outer boundaries (unlike a fine hex lattice, whose nearest-cell boundary
inflates surface area and over-leaks). The triangular lattice is still
structured: cells are stored on an (nrows, ncols, 2) array where the last index
selects the down (0) and up (1) triangle of each rhombus, and every interior
triangle couples to three neighbours at fixed offsets -- so the operator is
again a handful of shifted multiply-adds and reuses the power-iteration solver.

Extruded reactors (any 2D cross-section swept vertically -- the geometry of
prismatic microreactor cores) add a trailing z axis: shape (nrows, ncols, 2,
nz) with uniform layer height dz. The in-plane stencil broadcasts over z
unchanged; the z coupling is the Cartesian one (hm(D) / dz^2), and the z faces
take their boundary condition from the ``bc`` spec's z axis. Faces exposed by
an active mask (in-plane or axial, including active cells on the array edge)
take ``mask_bc``; with no mask the lattice's outer in-plane edges take the
``bc`` spec's row (axis 0) and column (axis 1) entries.

For equilateral triangles of side h: shared-edge length h, centroid spacing
h/sqrt(3), area (sqrt(3)/4) h^2, giving an interior face coupling w = 4 D / h^2
and a boundary (Robin) term 8 D alpha / (h (h alpha + 2 sqrt(3) D)) for the law
J_net = alpha * phi_surface.
"""

from __future__ import annotations

import math

import numpy as np
from dataclasses import dataclass


from .backend import asnumpy
from .cavity import StreamingCavity, cavity_groups
from .capabilities import Unsupported
from .stencil import (BC_PERIODIC, BC_VACUUM, face_alpha, harmonic_mean, normalize_bc,
                      normalize_tri_bc,
                      robin_face_term)
from .solver import (DiffusionEigenSolver, SDPNEigenSolver,
                     SPNEigenSolver)

_SQRT3 = math.sqrt(3.0)


@dataclass(frozen=True)
class TriGrid:
    """Triangular lattice: shape (nrows, ncols, 2) (2D; axis 2 = down/up
    triangle) or (nrows, ncols, 2, nz) (extruded prisms), side h. ``height``
    is the slab thickness in 2D and the total z extent in 3D."""

    shape: tuple
    side: float            # triangle edge length h, cm
    height: float = 1.0    # slab thickness (2D) / total z extent (3D), cm

    def __post_init__(self):
        if len(self.shape) not in (3, 4) or self.shape[2] != 2:
            raise ValueError("tri shape must be (nrows, ncols, 2[, nz])")
        if self.side <= 0 or self.height <= 0:
            raise ValueError("side and height must be positive")

    @property
    def nz(self) -> int:
        return self.shape[3] if len(self.shape) == 4 else 1

    @property
    def dz(self) -> float:
        return self.height / self.nz

    @property
    def n_cells(self) -> int:
        n = 1
        for s in self.shape:
            n *= s
        return n

    @property
    def cell_volume(self) -> float:
        return (_SQRT3 / 4.0) * self.side**2 * self.dz


def checked_axial_limit(limit, groups, grid):
    """``axial_diffusion_limit`` as (G, *grid.shape), or None."""
    if limit is None:
        return None
    limit = np.asarray(limit, dtype=float)
    normals = getattr(getattr(grid, "mesh", None), "face_normal", None)
    if len(grid.shape) != 4 and (normals is None or np.shape(normals)[1] != 3):
        raise ValueError("axial_diffusion_limit needs an extruded (prism) grid or a 3-D mesh")
    if not np.all(limit > 0.0):                            # NaN fails too
        raise ValueError("axial_diffusion_limit must be positive lengths in cm")
    return np.broadcast_to(limit, (groups, *grid.shape))


def _limited(xp, D, limit):
    """min(D, limit), D itself without a limit."""
    return D if limit is None else xp.minimum(D, xp.asarray(limit, dtype=D.dtype))


class TriGroupOperator:
    """Within-group triangular-FV operator A = -div(D grad .) + Sigma_r.

    Cells: down = [..., 0], up = [..., 1]. A down triangle (i, j) couples to
    up(i, j) (shared hypotenuse), up(i-1, j) (bottom edge) and up(i, j-1) (left
    edge). Same (apply, inv_diag) interface and active-mask / Robin-boundary
    handling as the Cartesian and hex operators.
    """

    #: apply() accepts out=, so block operators can write straight into a row
    #: of their state instead of allocating a temporary per moment.
    supports_out = True
    takes_axial_limit = True

    def __init__(self, xp, grid: TriGrid, D, removal, bc=BC_VACUUM, active=None,
                 mask_bc=BC_VACUUM, df=None, bcf=None, axial_limit=None, cavity=None):
        # cavity: one group of a garnet.cavity.StreamingCavity, whose cells
        # ``active`` leaves out: its walls exchange neutrons instead of taking mask_bc
        # axial_limit: (*grid.shape), the largest D of the z faces, for columns
        # of near-void (TriDiffusionEigenSolver, ``axial_diffusion_limit``).
        # z faces read bc's z axis; the lattice's outer in-plane edges (no mask)
        # its rows / columns. "periodic" wraps an axis into a torus: rows
        # (down row 0 <-> up row nr-1), columns (down col 0 <-> up col nc-1),
        # layers (0 <-> nz-1); a wrap face is an interior face, no boundary term.
        bc = normalize_tri_bc(bc)
        self.xp = xp
        self.shape = grid.shape
        extruded = len(grid.shape) == 4
        #: (rows, columns, layers) wrapped
        self.periodic = (bc[0][0] == BC_PERIODIC, bc[1][0] == BC_PERIODIC,
                         extruded and bc[2][0] == BC_PERIODIC and grid.shape[3] > 1)
        if isinstance(df, tuple) and any(self.periodic):
            raise Unsupported("per-face discontinuity factors have no wrap faces; "
                              "pass per-cell df with a periodic lattice")
        h, dz = grid.side, grid.dz
        Dz = _limited(xp, D, axial_limit)
        kf = 4.0 / (h * h)
        alpha_edge = face_alpha(mask_bc)

        # In-plane boundary term: same derivation as robin_face_term, with the
        # triangle edge length h, cell area (sqrt(3)/4) h^2 and centre-to-edge
        # distance h/(2 sqrt(3)), giving 8 D alpha / (h (h alpha + 2 sqrt(3) D)).
        def robin(Dface, alpha):
            if alpha == 0.0:
                return xp.zeros_like(Dface)
            if math.isinf(alpha):
                return 8.0 * Dface / (h * h)
            return 8.0 * Dface * alpha / (h * (h * alpha + 2.0 * _SQRT3 * Dface))

        Dd, Du = D[:, :, 0], D[:, :, 1]                # down, up sublattices

        # Face coupling. Without discontinuity factors the two directions share
        # one symmetric weight (the harmonic-mean two-point current). With them,
        # continuity of the *heterogeneous* surface flux, f_L phi_s^L =
        # f_R phi_s^R, gives
        #     J = (f_L phi_L - f_R phi_R) / (h (f_L/2D_L + f_R/2D_R))
        # so the face carries a PAIR (a, b) = (f_L C, f_R C) with
        # C = kf / (f_L/2D_L + f_R/2D_R). At f_L = f_R = 1 this collapses to
        # C = harmonic_mean(D_L, D_R) * kf, i.e. exactly the symmetric weight --
        # which is the regression test for this path. The operator becomes
        # non-symmetric, hence linear_solver must be a non-symmetric one.
        def pair(DL, DR, fL, fR):
            if df is None:
                w = harmonic_mean(DL, DR) * kf
                return w, w
            C = kf / (fL / (2.0 * DL) + fR / (2.0 * DR))
            return fL * C, fR * C

        # df may be given two ways:
        #   per CELL, an array shaped like the grid -- one factor per cell, so a
        #     region presents the SAME factor to every neighbour; or
        #   per FACE, a 6-tuple (fL, fR) x (hyp, v, h) of arrays matching each
        #     face family -- one factor per ORDERED region pair, which is what
        #     classical GET actually specifies.
        # Per-face factors provide independent unknowns for the reference
        # current on each region surface.
        if isinstance(df, tuple):
            if len(df) != 6:
                raise ValueError("per-face df must be a 6-tuple "
                                 "(fL, fR) for the hyp, v and h face families")
            fL_hyp, fR_hyp, fL_v, fR_v, fL_h, fR_h = (xp.asarray(f) for f in df)
        elif df is not None:
            df = xp.asarray(df)
            fd, fu = df[:, :, 0], df[:, :, 1]
            fL_hyp, fR_hyp = fd, fu
            fL_v, fR_v = fd[1:, :], fu[:-1, :]
            fL_h, fR_h = fd[:, 1:], fu[:, :-1]
        else:
            fL_hyp = fR_hyp = fL_v = fR_v = fL_h = fR_h = None
        a_hyp, b_hyp = pair(Dd, Du, fL_hyp, fR_hyp)
        a_v, b_v = pair(Dd[1:, :], Du[:-1, :], fL_v, fR_v)
        a_h, b_h = pair(Dd[:, 1:], Du[:, :-1], fL_h, fR_h)
        # Wrap faces (periodic): down row 0's bottom edge meets up row nr-1,
        # down column 0's left edge meets up column nc-1 -- the v and h
        # families' missing faces, with the same pair weights.
        nr_, nc_ = grid.shape[0], grid.shape[1]
        dfc = None if df is None or isinstance(df, tuple) else xp.asarray(df)
        a_vw = b_vw = a_hw = b_hw = None
        if self.periodic[0]:
            a_vw, b_vw = pair(Dd[0, :], Du[nr_ - 1, :],
                              None if dfc is None else dfc[0, :, 0],
                              None if dfc is None else dfc[nr_ - 1, :, 1])
        if self.periodic[1]:
            a_hw, b_hw = pair(Dd[:, 0], Du[:, nc_ - 1],
                              None if dfc is None else dfc[:, 0, 0],
                              None if dfc is None else dfc[:, nc_ - 1, 1])
        # Half-face transmissibilities t = 2 D kf and the per-face factors, kept
        # so tri_partial_currents can reconstruct the GET surface flux
        # phi_s^L = phi_L - J/t_L and Phi_s = f_L phi_s^L. (Check: 1/t_L + 1/t_R
        # = 1/w at f = 1, and C = 1/(f_L/t_L + f_R/t_R) reproduces `pair`.)
        one = lambda a: xp.ones_like(a)
        # Geometry needed to turn operator-space face terms into true currents.
        # w (phi_L - phi_R) is current x area / volume, so the current itself is
        # that times V/A = (sqrt3/4) h^2 / h. Without this the phi_s/4 and J/2
        # halves of J_out = phi_s/4 + J/2 are in different units.
        self.h = h
        self.alpha_edge = alpha_edge
        self.j_scale = (_SQRT3 / 4.0) * h
        # Reference currents are face-integrated, so coarse currents must
        # include this face area too.
        self.face_area = h * dz
        self.D_cell = D
        if not hasattr(self, "bcf_arr"):
            self.bcf_arr = None if bcf is None else xp.asarray(bcf)
        self.face_fac = {
            "hyp": (fL_hyp if df is not None else one(Dd),
                    fR_hyp if df is not None else one(Du),
                    2.0 * Dd * kf, 2.0 * Du * kf),
            "v": (fL_v if df is not None else one(Dd[1:, :]),
                  fR_v if df is not None else one(Du[:-1, :]),
                  2.0 * Dd[1:, :] * kf, 2.0 * Du[:-1, :] * kf),
            "h": (fL_h if df is not None else one(Dd[:, 1:]),
                  fR_h if df is not None else one(Du[:, :-1]),
                  2.0 * Dd[:, 1:] * kf, 2.0 * Du[:, :-1] * kf)}
        w_hyp, w_v, w_h = a_hyp, a_v, a_h
        wz = (harmonic_mean(Dz[..., :-1], Dz[..., 1:]) / dz**2   # axial neighbour
              if len(grid.shape) == 4 and grid.shape[3] > 1 else None)
        wzw = (harmonic_mean(Dz[..., 0], Dz[..., -1]) / dz**2    # axial wrap
               if self.periodic[2] else None)

        act = None
        if active is not None:
            act = xp.asarray(active).astype(bool)
            if act.shape != grid.shape:
                raise ValueError("active mask shape must match tri grid shape")
            ad, au = act[:, :, 0], act[:, :, 1]
            m_hyp, m_v = ad & au, ad[1:, :] & au[:-1, :]
            m_h = ad[:, 1:] & au[:, :-1]
            a_hyp = xp.where(m_hyp, a_hyp, 0.0)
            b_hyp = xp.where(m_hyp, b_hyp, 0.0)
            a_v = xp.where(m_v, a_v, 0.0)
            b_v = xp.where(m_v, b_v, 0.0)
            a_h = xp.where(m_h, a_h, 0.0)
            b_h = xp.where(m_h, b_h, 0.0)
            w_hyp, w_v, w_h = a_hyp, a_v, a_h
            if wz is not None:
                wz = xp.where(act[..., :-1] & act[..., 1:], wz, 0.0)
            if a_vw is not None:
                m = ad[0, :] & au[nr_ - 1, :]
                a_vw, b_vw = xp.where(m, a_vw, 0.0), xp.where(m, b_vw, 0.0)
            if a_hw is not None:
                m = ad[:, 0] & au[:, nc_ - 1]
                a_hw, b_hw = xp.where(m, a_hw, 0.0), xp.where(m, b_hw, 0.0)
            if wzw is not None:
                wzw = xp.where(act[..., 0] & act[..., -1], wzw, 0.0)
        self.a_vw, self.b_vw, self.a_hw, self.b_hw, self.wzw = a_vw, b_vw, a_hw, b_hw, wzw
        self.w_hyp, self.w_v, self.w_h, self.wz = w_hyp, w_v, w_h, wz
        self.a_hyp, self.b_hyp = a_hyp, b_hyp
        self.a_v, self.b_v = a_v, b_v
        self.a_h, self.b_h = a_h, b_h

        diag = removal.copy()
        diag[:, :, 0] += a_hyp
        diag[:, :, 1] += b_hyp
        diag[1:, :, 0] += a_v
        diag[:-1, :, 1] += b_v
        diag[:, 1:, 0] += a_h
        diag[:, :-1, 1] += b_h
        if wz is not None:
            diag[..., :-1] += wz
            diag[..., 1:] += wz
        if a_vw is not None:
            diag[0, :, 0] += a_vw
            diag[nr_ - 1, :, 1] += b_vw
        if a_hw is not None:
            diag[:, 0, 0] += a_hw
            diag[:, nc_ - 1, 1] += b_hw
        if wzw is not None:
            diag[..., 0] += wzw
            diag[..., -1] += wzw

        # In-plane Robin faces: an active cell whose neighbour across an edge is
        # inactive or off the array. With an active mask, every such exposed
        # edge takes mask_bc (no void border needed: an active cell on the
        # array edge is exposed there too). Without one, all cells are active
        # and only the lattice's outer edges are exposed; they take the bc
        # spec's in-plane axes -- rows (axis 0) and columns (axis 1), lo/hi --
        # just as the z faces take its z axis. (Formerly they were silently
        # reflective whatever bc said.)
        bcf_arr = None if bcf is None else xp.asarray(bcf)
        # Partial-current reconstruction must use this same boundary law to
        # keep its leakage consistent with the operator.
        self.bcf_arr = bcf_arr
        def law(face):
            return 0.0 if face == BC_PERIODIC else face_alpha(face)

        if act is None:
            edge_alpha = (law(bc[0][0]), law(bc[0][1]), law(bc[1][0]), law(bc[1][1]))
        else:
            edge_alpha = (alpha_edge,) * 4
        # a wrapped axis has no off-array edge: its exposed wrap faces (an
        # active cell facing an inactive one across the wrap) take mask_bc
        if self.periodic[0]:
            edge_alpha = (0.0, 0.0) + edge_alpha[2:]
        if self.periodic[1]:
            edge_alpha = edge_alpha[:2] + (0.0, 0.0)
        #: alpha on the off-array edges: (row lo, row hi, col lo, col hi).
        self.edge_alpha = edge_alpha
        if alpha_edge != 0.0 or any(a != 0.0 for a in edge_alpha):
            nr, nc = grid.shape[0], grid.shape[1]
            if act is None:
                ad = au = xp.ones(D[:, :, 0].shape, dtype=bool)
            else:
                ad, au = act[:, :, 0], act[:, :, 1]

            # Boundary coefficient: a generalized-equivalence BCf scales the
            # Marshak albedo on masked/outer faces so the coarse solve can match
            # the reference PARTIAL OUTGOING current there. Discontinuity
            # factors act only on interior faces, so without this the vacuum
            # boundary -- where a leaky core's equivalence error actually lives
            # -- has no free parameter at all. bcf = 1 leaves it untouched.
            def add(diag_sl, exposed, D_sl, alpha):
                if alpha == 0.0:
                    return
                if bcf_arr is None or math.isinf(alpha):
                    term = robin(D_sl, alpha)
                else:
                    a_loc = alpha * bcf_arr[diag_sl]
                    term = xp.where(
                        a_loc > 0.0,
                        8.0 * D_sl * a_loc / (h * (h * a_loc + 2.0 * _SQRT3 * D_sl)),
                        0.0)
                diag[diag_sl] += xp.where(exposed, term, 0.0)

            S = slice(None)
            if act is not None:
                # hypotenuse edge (down<->up, same rhombus)
                # no boundary term towards a streaming cavity (its walls: below)
                bd, bu = ad, au
                if cavity is not None:
                    channel = xp.asarray(cavity.mask)
                    bd, bu = ad | channel[:, :, 0], au | channel[:, :, 1]
                add((S, S, 0), ad & ~bu, Dd, alpha_edge)
                add((S, S, 1), au & ~bd, Du, alpha_edge)
                # bottom edge  down(i,j)<->up(i-1,j)
                add((slice(1, None), S, 0), ad[1:, :] & ~bu[:-1, :], Dd[1:, :], alpha_edge)
                add((slice(0, -1), S, 1), au[:-1, :] & ~bd[1:, :], Du[:-1, :], alpha_edge)
                # left edge    down(i,j)<->up(i,j-1)
                add((S, slice(1, None), 0), ad[:, 1:] & ~bu[:, :-1], Dd[:, 1:], alpha_edge)
                add((S, slice(0, -1), 1), au[:, :-1] & ~bd[:, 1:], Du[:, :-1], alpha_edge)
            # off-array edges: down's bottom (row 0) / left (col 0), up's top
            # (row nr-1) / right (col nc-1)
            add((0, S, 0), ad[0], Dd[0], edge_alpha[0])
            add((nr - 1, S, 1), au[nr - 1], Du[nr - 1], edge_alpha[1])
            add((S, 0, 0), ad[:, 0], Dd[:, 0], edge_alpha[2])
            add((S, nc - 1, 1), au[:, nc - 1], Du[:, nc - 1], edge_alpha[3])
            if act is not None and self.periodic[0]:
                add((0, S, 0), ad[0] & ~au[nr - 1], Dd[0], alpha_edge)
                add((nr - 1, S, 1), au[nr - 1] & ~ad[0], Du[nr - 1], alpha_edge)
            if act is not None and self.periodic[1]:
                add((S, 0, 0), ad[:, 0] & ~au[:, nc - 1], Dd[:, 0], alpha_edge)
                add((S, nc - 1, 1), au[:, nc - 1] & ~ad[:, 0], Du[:, nc - 1], alpha_edge)

        # z boundary faces (extruded grids) use the bc spec's z axis; an axial
        # face between an active and an inactive cell is a mask boundary and
        # takes mask_bc, like the in-plane ones (it used to act as a reflector).
        if len(grid.shape) == 4 and bc[2][0] == BC_PERIODIC:
            # wrapped layers (or one layer, whose wrap is a mirror): the end
            # faces are interior; an active/inactive pair across the wrap
            # takes mask_bc like any axial mask face
            if act is not None and alpha_edge != 0.0 and grid.shape[3] > 1:
                for a_sl, b_sl in (((Ellipsis, 0), (Ellipsis, -1)),
                                   ((Ellipsis, -1), (Ellipsis, 0))):
                    diag[a_sl] += xp.where(act[a_sl] & ~act[b_sl],
                                           robin_face_term(xp, Dz[a_sl], dz, alpha_edge), 0.0)
        elif len(grid.shape) == 4:
            for alpha, sl in ((face_alpha(bc[2][0]), (Ellipsis, 0)),
                              (face_alpha(bc[2][1]), (Ellipsis, -1))):
                if alpha == 0.0:
                    continue
                term = robin_face_term(xp, Dz[sl], dz, alpha)
                if act is not None:
                    term = xp.where(act[sl], term, 0.0)
                diag[sl] += term
            if act is not None and alpha_edge != 0.0 and grid.shape[3] > 1:
                lo, hi = (Ellipsis, slice(1, None)), (Ellipsis, slice(0, -1))
                diag[lo] += xp.where(act[lo] & ~act[hi],
                                     robin_face_term(xp, Dz[lo], dz, alpha_edge), 0.0)
                diag[hi] += xp.where(act[hi] & ~act[lo],
                                     robin_face_term(xp, Dz[hi], dz, alpha_edge), 0.0)

        if act is not None:
            diag = xp.where(act, diag, 1.0)

        self.cavity, self._cavity_terms = cavity, None
        terms = None if cavity is None else cavity.terms(xp, D)
        if terms is not None:                       # (None: a moment of SDPNGroupOperator, which adds them)
            cells, own, rest = terms
            flat = diag.reshape(-1).copy()
            flat[cells] += own.astype(flat.dtype)
            diag = flat.reshape(diag.shape)
            self._cavity_terms = cells, rest.astype(diag.dtype)
        self.diag = diag
        self.inv_diag = 1.0 / diag
        self._fused = {}            # dtype -> fused-kernel argument buffers
        self._op_dtype = None       # promoted dtype of the stencil arrays

    def _fusable(self, dtype):
        """True if A phi has dtype `dtype`, so the cached arrays can be cast to
        it losslessly. Refuses a real phi against the complex removal the noise
        solver builds, where casting down would drop the imaginary part."""
        if self._op_dtype is None:
            self._op_dtype = np.result_type(
                self.diag.dtype, self.a_hyp.dtype, self.a_v.dtype,
                self.a_h.dtype,
                *([] if self.wz is None else [self.wz.dtype]))
        return np.result_type(self._op_dtype, dtype) == dtype

    def _fused_arrays(self, dtype):
        """Contiguous, common-dtype copies of the coupling arrays for the kernel.

        Zero-size families (a grid one cell wide, so there are no v or h faces)
        become 1-element dummies: the kernel always needs a valid pointer, and
        the branches that would read them are dead in that case.
        """
        buf = self._fused.get(dtype)
        if buf is None:
            xp = self.xp

            def prep(a):
                a = xp.ascontiguousarray(a, dtype=dtype)
                return a if a.size else xp.zeros(1, dtype=dtype)

            nz = self.shape[3] if len(self.shape) == 4 else 1
            buf = (prep(self.diag), prep(self.a_hyp), prep(self.b_hyp),
                   prep(self.a_v), prep(self.b_v), prep(self.a_h),
                   prep(self.b_h),
                   None if self.wz is None else prep(self.wz),
                   self.shape[0], self.shape[1], nz)
            self._fused[dtype] = buf
        return buf

    def assemble(self):
        """Sparse CSR form of this operator.

        The solver is matrix-free, but an ILU preconditioner needs the matrix.
        Only the discontinuity-factor path really needs this: with df the face
        coupling is asymmetric (diag gets a on one side, b on the other), so the
        margin diag - sum|offdiag| is C*(f_L - f_R) and goes NEGATIVE as soon as
        a neighbour's factor is larger. The operator is then no longer an
        M-matrix, and the Jacobi (inv_diag) preconditioner the solvers default to
        has lost its premise -- measured: GMRES stalls at residual 2.7e4 against
        a 3.1e1 target. ILU does not assume diagonal dominance.
        """
        import numpy as _np
        import scipy.sparse as _sp
        shape = self.shape
        idx = _np.arange(int(_np.prod(shape))).reshape(shape)
        rows, cols, vals = [], [], []

        def add(r, c, v):
            rows.append(_np.asarray(r).ravel())
            cols.append(_np.asarray(c).ravel())
            vals.append(_np.asarray(asnumpy(v), dtype=float).ravel())

        add(idx, idx, asnumpy(self.diag))
        # Each face contributes -b to the L row and -a to the R row (a == b
        # without discontinuity factors, recovering the symmetric matrix).
        add(idx[:, :, 0], idx[:, :, 1], -asnumpy(self.b_hyp))
        add(idx[:, :, 1], idx[:, :, 0], -asnumpy(self.a_hyp))
        add(idx[1:, :, 0], idx[:-1, :, 1], -asnumpy(self.b_v))
        add(idx[:-1, :, 1], idx[1:, :, 0], -asnumpy(self.a_v))
        add(idx[:, 1:, 0], idx[:, :-1, 1], -asnumpy(self.b_h))
        add(idx[:, :-1, 1], idx[:, 1:, 0], -asnumpy(self.a_h))
        if self.wz is not None:
            wz = asnumpy(self.wz)
            add(idx[..., :-1], idx[..., 1:], -wz)
            add(idx[..., 1:], idx[..., :-1], -wz)
        if self.a_vw is not None:                      # periodic wrap faces
            add(idx[0, :, 0], idx[-1, :, 1], -asnumpy(self.b_vw))
            add(idx[-1, :, 1], idx[0, :, 0], -asnumpy(self.a_vw))
        if self.a_hw is not None:
            add(idx[:, 0, 0], idx[:, -1, 1], -asnumpy(self.b_hw))
            add(idx[:, -1, 1], idx[:, 0, 0], -asnumpy(self.a_hw))
        if self.wzw is not None:
            wzw = asnumpy(self.wzw)
            add(idx[..., 0], idx[..., -1], -wzw)
            add(idx[..., -1], idx[..., 0], -wzw)
        if self._cavity_terms is not None:
            cells, rest = (_np.asarray(asnumpy(a)) for a in self._cavity_terms)
            add(_np.repeat(cells, cells.size), _np.tile(cells, cells.size), rest)
        n = idx.size
        return _sp.csr_matrix((_np.concatenate(vals),
                               (_np.concatenate(rows), _np.concatenate(cols))),
                              shape=(n, n))

    def ilu_preconditioner(self, drop_tol=1e-4, fill_factor=10.0, transpose=False):
        """ILU(0)-style preconditioner as a callable, for the df path.

        Returns f(x) ~ A^-1 x (A^-T x with ``transpose``) with x shaped like the
        flux, suitable for the ``precond=`` argument of garnet's gmres/bicgstab.
        """
        from scipy.sparse.linalg import spilu
        A = self.assemble()
        lu = spilu((A.T if transpose else A).tocsc(), drop_tol=drop_tol,
                   fill_factor=fill_factor)
        shape = self.shape

        def apply_prec(x):
            import numpy as _np
            flat = _np.asarray(asnumpy(x), dtype=float).ravel()
            return self.xp.asarray(lu.solve(flat).reshape(shape))

        return apply_prec

    def apply(self, phi, out=None):
        """Return A phi (allocating the output unless ``out`` is given).

        The slice form below is ~15 kernel launches; on GPU it collapses into
        one hand-written kernel (see :mod:`garnet.kernels`). The NumPy path is
        what runs on CPU, when phi would have to be promoted, or with fusion
        switched off.
        """
        from . import kernels

        if (kernels.use_fused(self.xp, "stencil") and phi.flags.c_contiguous
                and self._fusable(phi.dtype)):
            dg, ah, bh, av, bv, ahh, bhh, wz, nx, ny, nz = \
                self._fused_arrays(phi.dtype)
            out = kernels.tri_stencil_apply(self.xp, phi, dg, ah, bh, av, bv,
                                            ahh, bhh, wz, nx, ny, nz, out=out)
            return self._wrap_apply(phi, out, transpose=False)
        if out is None:
            out = self.diag * phi
        else:
            self.xp.multiply(self.diag, phi, out=out)
        out[:, :, 0] -= self.b_hyp * phi[:, :, 1]
        out[:, :, 1] -= self.a_hyp * phi[:, :, 0]
        out[1:, :, 0] -= self.b_v * phi[:-1, :, 1]
        out[:-1, :, 1] -= self.a_v * phi[1:, :, 0]
        out[:, 1:, 0] -= self.b_h * phi[:, :-1, 1]
        out[:, :-1, 1] -= self.a_h * phi[:, 1:, 0]
        if self.wz is not None:
            out[..., :-1] -= self.wz * phi[..., 1:]
            out[..., 1:] -= self.wz * phi[..., :-1]
        return self._wrap_apply(phi, out, transpose=False)

    def _wrap_apply(self, phi, out, transpose):
        """The periodic wrap faces' couplings and those between the walls of a
        streaming cavity, symmetric (their diagonals are in ``diag``).
        Same convention as the interior faces: the down (L) row takes -b, the
        up (R) row -a; the transpose exchanges a and b."""
        if self.a_vw is not None:
            a, b = (self.b_vw, self.a_vw) if transpose else (self.a_vw, self.b_vw)
            out[0, :, 0] -= b * phi[-1, :, 1]
            out[-1, :, 1] -= a * phi[0, :, 0]
        if self.a_hw is not None:
            a, b = (self.b_hw, self.a_hw) if transpose else (self.a_hw, self.b_hw)
            out[:, 0, 0] -= b * phi[:, -1, 1]
            out[:, -1, 1] -= a * phi[:, 0, 0]
        if self.wzw is not None:
            out[..., 0] -= self.wzw * phi[..., -1]
            out[..., -1] -= self.wzw * phi[..., 0]
        if self._cavity_terms is not None:
            cells, rest = self._cavity_terms
            flat = out.reshape(-1)                     # a view: every caller's out is contiguous
            flat[cells] += rest.astype(phi.dtype, copy=False) @ phi.reshape(-1)[cells]
        return out

    def apply_transpose(self, phi):
        """Return A^T phi: the adjoint operator of the discontinuity-factor path.

        Each face puts -b in the down (L) row and -a in the up (R) row, so the
        transpose is the same stencil with a and b exchanged (the diagonal and
        the symmetric axial coupling are unchanged). Without df, a == b and this
        equals ``apply``.
        """
        from . import kernels

        if (kernels.use_fused(self.xp, "stencil") and phi.flags.c_contiguous
                and self._fusable(phi.dtype)):
            dg, ah, bh, av, bv, ahh, bhh, wz, nx, ny, nz = \
                self._fused_arrays(phi.dtype)
            out = kernels.tri_stencil_apply(self.xp, phi, dg, bh, ah, bv, av,
                                            bhh, ahh, wz, nx, ny, nz)
            return self._wrap_apply(phi, out, transpose=True)
        out = self.diag * phi
        out[:, :, 0] -= self.a_hyp * phi[:, :, 1]
        out[:, :, 1] -= self.b_hyp * phi[:, :, 0]
        out[1:, :, 0] -= self.a_v * phi[:-1, :, 1]
        out[:-1, :, 1] -= self.b_v * phi[1:, :, 0]
        out[:, 1:, 0] -= self.a_h * phi[:, :-1, 1]
        out[:, :-1, 1] -= self.b_h * phi[:, 1:, 0]
        if self.wz is not None:
            out[..., :-1] -= self.wz * phi[..., 1:]
            out[..., 1:] -= self.wz * phi[..., :-1]
        return self._wrap_apply(phi, out, transpose=True)


def _tri_vacuum_face_counts(grid, bc, active=None, mask_bc=None):
    """Per-cell numbers of vacuum faces, (in-plane, axial), as two integer
    arrays shaped like the grid: the faces :class:`TriGroupOperator` gives a
    vacuum Robin term with this ``bc`` / ``active`` / ``mask_bc``. With no
    mask the lattice's outer in-plane edges take the rows / columns entries
    of ``bc`` and the end layers its z entries; with a mask every face of an
    active cell that meets an excised cell or leaves the array in-plane takes
    ``mask_bc`` (the z ends still take bc's z entries), and a periodic axis
    has no outer edge, only exposed wrap faces. ``mask_bc=None``: the mask
    faces are not vacuum."""
    bc = normalize_tri_bc(bc)
    shape = tuple(grid.shape)
    extruded = len(shape) == 4
    nr, nc = shape[0], shape[1]
    masked = active is not None
    act = (np.ones(shape, dtype=bool) if not masked
           else np.asarray(asnumpy(active)).astype(bool).reshape(shape))
    mask_vac = (masked and mask_bc is not None and not isinstance(mask_bc, tuple)
                and mask_bc == BC_VACUUM)
    per = (bc[0][0] == BC_PERIODIC, bc[1][0] == BC_PERIODIC)
    plane = np.zeros(shape, dtype=np.int64)
    axial = np.zeros(shape, dtype=np.int64)
    ad, au = act[:, :, 0], act[:, :, 1]
    if mask_vac:
        # faces between an active and an excised cell
        plane[:, :, 0] += ad & ~au                         # hypotenuse
        plane[:, :, 1] += au & ~ad
        plane[1:, :, 0] += ad[1:, :] & ~au[:-1, :]         # bottom / top edge
        plane[:-1, :, 1] += au[:-1, :] & ~ad[1:, :]
        plane[:, 1:, 0] += ad[:, 1:] & ~au[:, :-1]         # left / right edge
        plane[:, :-1, 1] += au[:, :-1] & ~ad[:, 1:]
        if per[0]:                                         # across the row wrap
            plane[0, :, 0] += ad[0] & ~au[nr - 1]
            plane[nr - 1, :, 1] += au[nr - 1] & ~ad[0]
        if per[1]:
            plane[:, 0, 0] += ad[:, 0] & ~au[:, nc - 1]
            plane[:, nc - 1, 1] += au[:, nc - 1] & ~ad[:, 0]
    # off-array edges: down's bottom (row 0) / left (col 0), up's top (row
    # nr-1) / right (col nc-1); none on a wrapped axis
    if masked:
        edge = (mask_vac,) * 4
    else:
        edge = (bc[0][0] == BC_VACUUM, bc[0][1] == BC_VACUUM,
                bc[1][0] == BC_VACUUM, bc[1][1] == BC_VACUUM)
    if per[0]:
        edge = (False, False) + edge[2:]
    if per[1]:
        edge = edge[:2] + (False, False)
    if edge[0]:
        plane[0, :, 0] += ad[0]
    if edge[1]:
        plane[nr - 1, :, 1] += au[nr - 1]
    if edge[2]:
        plane[:, 0, 0] += ad[:, 0]
    if edge[3]:
        plane[:, nc - 1, 1] += au[:, nc - 1]
    if extruded:
        nz = shape[3]
        if bc[2][0] == BC_PERIODIC:
            if mask_vac and nz > 1:
                axial[..., 0] += act[..., 0] & ~act[..., -1]
                axial[..., -1] += act[..., -1] & ~act[..., 0]
        else:
            if bc[2][0] == BC_VACUUM:
                axial[..., 0] += act[..., 0]
            if bc[2][1] == BC_VACUUM:
                axial[..., -1] += act[..., -1]
            if mask_vac and nz > 1:
                axial[..., 1:] += act[..., 1:] & ~act[..., :-1]
                axial[..., :-1] += act[..., :-1] & ~act[..., 1:]
    plane[~act] = 0
    axial[~act] = 0
    return plane, axial


def tri_marshak_faces(xp, grid, bc, D_list, g, active=None, mask_bc=None, axial_limits=None):
    """The coupled Marshak vacuum term of the SP_N/SDP_N blocks on a
    triangular lattice, ``-n.D grad U = (g (x) I) U`` on every vacuum face:
    the counterpart of :func:`garnet.spn._marshak_faces` (same derivation,
    same ``[(index, K)]`` result, applied by :func:`garnet.spn._apply_marshak`).

    With the two-point current from the cell centre to the face, J_i =
    a_i (U_c,i - U_s,i), and J = g U_s, eliminating U_s gives the leakage per
    unit volume K = (A/V) g (diag(a) + g)^-1 diag(a). In-plane (edge h, centre
    to edge h/(2 sqrt3), A/V = 4/(sqrt3 h)): a_i = 2 sqrt3 D_i / h; axial
    (A/V = 1/dz): a_i = 2 D_i / dz. For one moment and g = 1/2 this is
    exactly :class:`TriGroupOperator`'s vacuum Robin term on both kinds of
    face, so SP1 with this boundary is triangular diffusion. A cell's faces
    of each kind add up (``_tri_vacuum_face_counts``), so the result is one
    ``(index, K)`` pair. ``axial_limits``: the moments' ``axial_limit``, for the
    axial faces. Its K is symmetric for the SPN family (symmetric g),
    as on Cartesian grids."""
    plane, axial = _tri_vacuum_face_counts(grid, bc, active, mask_bc)
    cells = (plane > 0) | (axial > 0)
    if not cells.any():
        return []
    M = len(D_list)
    nz_idx = np.nonzero(cells)
    index = tuple(xp.asarray(i) for i in nz_idx)
    gm = xp.asarray(g, dtype=D_list[0].dtype)
    eye = xp.eye(M, dtype=gm.dtype)
    h, dz = grid.side, grid.dz
    D = xp.stack([xp.asarray(D_list[i])[index] for i in range(M)], axis=-1)   # (n, M)

    def coupled(a, area_per_volume):
        gMinv = xp.matmul(gm, xp.linalg.inv(gm + a[..., None] * eye))
        return area_per_volume * gMinv * a[..., None, :]

    n_plane = xp.asarray(plane[nz_idx], dtype=gm.dtype)[:, None, None]
    n_axial = xp.asarray(axial[nz_idx], dtype=gm.dtype)[:, None, None]
    K = n_plane * coupled(2.0 * _SQRT3 * D / h, 4.0 / (_SQRT3 * h))
    if axial.any():
        if axial_limits is not None:
            D = xp.stack([_limited(xp, D[..., i], axial_limits[i][index]) for i in range(M)],
                         axis=-1)
        K = K + n_axial * coupled(2.0 * D / dz, 1.0 / dz)
    return [(index, K)]


def tri_has_vacuum_face(grid, bc, active=None, mask_bc=None):
    """True when :func:`tri_marshak_faces` has a face to act on."""
    plane, axial = _tri_vacuum_face_counts(grid, bc, active, mask_bc)
    return bool(plane.any() or axial.any())


# The SP_N/SDP_N blocks find the coupled Marshak term of a moment stencil here
# (garnet.spn._vacuum_blocks); the Cartesian GroupOperator uses
# garnet.spn._marshak_faces.
TriGroupOperator.marshak_faces = staticmethod(tri_marshak_faces)
TriGroupOperator.has_vacuum_face = staticmethod(tri_has_vacuum_face)


def face_df_from_pairs(region_map, df_by_pair, shape=None):
    """Per-face discontinuity-factor arrays from per-ordered-region-pair factors.

    Returns the 6-tuple (fL, fR) x (hyp, v, h) that TriGroupOperator accepts as
    its per-face ``df``. ``df_by_pair`` maps an ORDERED pair (region_from,
    region_to) to that surface's factor -- the same keying as the reference
    interfaces from TriSNTransportSolver.aggregate_partial_currents -- so each
    surface carries its own unknown, which is what GET specifies and what the
    per-cell form cannot represent.

    Faces interior to one region get 1 on both sides: there is no discontinuity
    inside a homogeneous region. (They would cancel anyway -- f_L = f_R = f
    gives weights f C = kf D -- but making it explicit keeps the interior
    stencil bit-identical to the no-DF operator.)
    """
    r = np.asarray(region_map)
    if shape is not None and tuple(r.shape) != tuple(shape):
        raise ValueError("region_map shape must match the grid")

    def lookup(ra, rb):
        """Factor each side of a face presents, as arrays over that face family."""
        fL = np.ones(ra.shape, dtype=float)
        fR = np.ones(ra.shape, dtype=float)
        for (a, b), v in df_by_pair.items():
            if a == b:
                continue
            m = (ra == a) & (rb == b)
            if m.any():
                fL[m] = v
                fR[m] = df_by_pair.get((b, a), 1.0)
        return fL, fR

    rd, ru = r[:, :, 0], r[:, :, 1]
    return (*lookup(rd, ru),
            *lookup(rd[1:, :], ru[:-1, :]),
            *lookup(rd[:, 1:], ru[:, :-1]))


def tri_partial_currents(op, phi, region_map, active=None):
    """Coarse-side partial currents on equivalence-region surfaces.

    The reference side comes from the S_N angular flux
    (TriSNTransportSolver.partial_currents_from_psi + aggregate_partial_currents);
    this is the diffusion counterpart, so the two can be equated to generate
    discontinuity factors (interior interfaces) and boundary coefficients
    (vacuum boundaries).

    Diffusion has no angular flux, so the partial currents come from the P1
    relation on each face:

        J_out = phi_s / 4 + J / 2,   J_in = phi_s / 4 - J / 2

    with the net two-point current J = w (phi_L - phi_R) taken OUTWARD from the
    source cell and the surface flux phi_s approximated by the face average.
    On a vacuum boundary the Marshak condition gives J_in = 0 and phi_s = 2 J,
    so J_out = J -- the leakage itself.

    Returns (interfaces, boundaries) in the same form as
    TriSNTransportSolver.aggregate_partial_currents.
    """
    from .tri_sn import _EDGES
    if any(op.periodic):
        raise Unsupported("partial currents on a periodic triangular lattice "
                          "(wrap faces) are not implemented")
    nr, nc = op.shape[0], op.shape[1]
    reg = np.asarray(region_map).reshape(nr, nc, 2)
    phi = np.asarray(asnumpy(phi)).reshape(nr, nc, 2)
    act = None if active is None else np.asarray(active).reshape(nr, nc, 2)
    # Face weights, per _EDGES family: hyp, bottom, left (each seen from both
    # sublattices). a is the coefficient on the SOURCE cell, b on the neighbour,
    # so entries 3-5 -- where the source is the up triangle -- must present the
    # pair REVERSED. Entries 4 and 5 previously did not, which is invisible while
    # the weights are symmetric (no df, uniform D: a == b) and breaks reciprocity
    # as soon as they are not. Likewise (f, t) come from the source side.
    ff = op.face_fac
    W = {0: (op.a_hyp, op.b_hyp, (slice(None), slice(None)), ff["hyp"][0], ff["hyp"][2]),
         1: (op.a_v, op.b_v, (slice(1, None), slice(None)), ff["v"][0], ff["v"][2]),
         2: (op.a_h, op.b_h, (slice(None), slice(1, None)), ff["h"][0], ff["h"][2]),
         3: (op.b_hyp, op.a_hyp, (slice(None), slice(None)), ff["hyp"][1], ff["hyp"][3]),
         4: (op.b_v, op.a_v, (slice(0, -1), slice(None)), ff["v"][1], ff["v"][3]),
         5: (op.b_h, op.a_h, (slice(None), slice(0, -1)), ff["h"][1], ff["h"][3])}
    interfaces, boundaries = {}, {}
    for k, (t, di, dj, tn, _n) in enumerate(_EDGES):
        a_w, b_w, sl, f_s, t_s = W[k]
        a_w = np.asarray(asnumpy(a_w))
        b_w = np.asarray(asnumpy(b_w))
        f_s = np.asarray(asnumpy(f_s))
        t_s = np.asarray(asnumpy(t_s))
        for i in range(nr):
            ii = i + di
            for j in range(nc):
                jj = j + dj
                if act is not None and not act[i, j, t]:
                    continue
                rs = int(reg[i, j, t])
                inside = (0 <= ii < nr) and (0 <= jj < nc)
                nbr_ok = inside and (act is None or bool(act[ii, jj, tn]))
                pL = float(phi[i, j, t])
                if not nbr_ok:                       # vacuum boundary (Marshak)
                    # The operator's own Robin term, so BCf actually moves this
                    # quantity: leak = 8 D a / (h (h a + 2 sqrt3 D)) * phi, with
                    # a = alpha_edge * bcf, converted to a true current by
                    # j_scale. J_in = 0 there, so J_out is the leakage itself.
                    if inside:                       # inactive neighbour: mask_bc
                        a_edge = op.alpha_edge
                    else:                            # off-array: per-side alpha
                        a_edge = op.edge_alpha[(0 if di < 0 else 1) if di else
                                               (2 if dj < 0 else 3)]
                    a_loc = a_edge * (1.0 if op.bcf_arr is None
                                      else float(asnumpy(op.bcf_arr)[i, j, t]))
                    Dc = float(asnumpy(op.D_cell)[i, j, t])
                    if math.isinf(a_loc):
                        term = 8.0 * Dc / (op.h * op.h)
                    elif a_loc > 0.0:
                        term = (8.0 * Dc * a_loc
                                / (op.h * (op.h * a_loc + 2.0 * _SQRT3 * Dc)))
                    else:
                        term = 0.0
                    b = boundaries.setdefault(rs, [0.0, 0.0])
                    b[0] += op.face_area * op.j_scale * term * pL
                    continue
                rn = int(reg[ii, jj, tn])
                if rn == rs:
                    continue
                # index the face-weight array for this (i, j) within its slice
                ri = i - (sl[0].start or 0)
                cj = j - (sl[1].start or 0)
                try:
                    wa = float(a_w[ri, cj])
                    wb = float(b_w[ri, cj])
                    fs = float(f_s[ri, cj])
                    ts = float(t_s[ri, cj])
                except (IndexError, ValueError):
                    continue
                pR = float(phi[ii, jj, tn])
                J_op = wa * pL - wb * pR             # outward, operator space
                # GET surface flux, seen from the SOURCE side. The old face
                # average 0.5 (phi_L + phi_R) is the D_L = D_R, f = 1 limit of
                # this and is wrong exactly where DFs matter -- it made the fitted
                # functional differ from the reference one, so the least squares
                # drove k away (measured: cost 1.05e-2 at k = 0.868 vs a
                # reference 0.9939).
                # phi_s^L = phi_L - J/t_L uses the OPERATOR-space current, since
                # t = 2 D kf lives in that space too; only the current entering
                # the partial-current combination below is converted.
                phi_s = fs * (pL - J_op / ts) if ts > 0.0 else 0.5 * (pL + pR)
                Jnet = op.j_scale * J_op
                e = interfaces.setdefault((rs, rn), [0.0, 0.0])
                e[0] += op.face_area * (0.25 * phi_s + 0.5 * Jnet)
                e[1] += op.face_area * (0.25 * phi_s - 0.5 * Jnet)
    return interfaces, boundaries


def tri_boundary_leakage(op, phi, region_map, n_regions, active=None):
    """Leakage through the vacuum boundary of each region, one group, (n_regions,).

    The vectorized boundary branch of :func:`tri_partial_currents`: on every
    exposed edge (off the array, or facing an inactive cell) the operator's
    own Robin term ``8 D a / (h (h a + 2 sqrt3 D))``, with ``a`` the edge's
    albedo times the boundary coefficient ``bcf``, times the cell flux, in
    true current units (face area and ``j_scale``). This is the coarse
    counterpart of the reference outgoing current on the vacuum boundary
    (``TriSNTransportSolver.region_partial_currents``) for boundary
    discontinuity factors (Laboure et al. 2019, Eq. 36).
    """
    from .tri_sn import _EDGES
    if any(op.periodic):
        raise Unsupported("boundary leakage on a periodic triangular lattice "
                          "(wrap faces) is not implemented")
    nr, nc = op.shape[0], op.shape[1]
    reg = np.asarray(region_map).reshape(nr, nc, 2)
    phi = np.asarray(asnumpy(phi), dtype=float).reshape(nr, nc, 2)
    act = (np.ones((nr, nc, 2), bool) if active is None
           else np.asarray(active, bool).reshape(nr, nc, 2))
    D = np.asarray(asnumpy(op.D_cell), dtype=float).reshape(nr, nc, 2)
    bcf = (np.ones((nr, nc, 2)) if op.bcf_arr is None
           else np.asarray(asnumpy(op.bcf_arr), dtype=float).reshape(nr, nc, 2))
    I, J = np.meshgrid(np.arange(nr), np.arange(nc), indexing="ij")
    leak = np.zeros(int(n_regions))
    h = op.h
    for (t, di, dj, tn, _n) in _EDGES:
        ii, jj = I + di, J + dj
        inside = (ii >= 0) & (ii < nr) & (jj >= 0) & (jj < nc)
        nbr_act = np.zeros((nr, nc), bool)
        nbr_act[inside] = act[ii[inside], jj[inside], tn]
        exposed = act[:, :, t] & ~nbr_act
        if not exposed.any():
            continue
        side = (0 if di < 0 else 1) if di else (2 if dj < 0 else 3)
        a = np.where(inside, op.alpha_edge, op.edge_alpha[side]) * bcf[:, :, t]
        Dc = D[:, :, t]
        with np.errstate(divide="ignore", invalid="ignore"):
            term = np.where(np.isinf(a), 8.0 * Dc / (h * h),
                            np.where(a > 0.0, 8.0 * Dc * a / (h * (h * a + 2.0 * _SQRT3 * Dc)),
                                     0.0))
        contrib = np.where(exposed, op.face_area * op.j_scale * term * phi[:, :, t], 0.0)
        leak += np.bincount(reg[:, :, t].ravel(), weights=contrib.ravel(),
                            minlength=int(n_regions))[:int(n_regions)]
    return leak


class TriDiffusionEigenSolver(DiffusionEigenSolver):
    """Multigroup triangular-FV diffusion k-eigenvalue solver.

    ``df`` optionally supplies per-group discontinuity factors, shape
    (G, *grid.shape), for generalized-equivalence (GET) homogenization: the
    face coupling then enforces continuity of the *heterogeneous* surface flux
    rather than the homogeneous one, which is the degree of freedom SPH lacks
    (SPH preserves region reaction rates but not interface leakage). Omitting it
    -- or passing all ones -- reproduces the symmetric operator exactly.

    NOTE the operator is non-symmetric once df varies across a face, so a
    non-symmetric ``linear_solver`` (gmres/bicgstab) is required; CG assumes
    symmetry and will not converge to the right answer.

    ``axial_diffusion_limit`` (prisms; default None) is the largest diffusion
    coefficient of the axial faces in cm, a number or an array that broadcasts
    to (G, *grid.shape): in columns of near-void, diffusion along z leaks far
    more than the directions of the neutrons allow. Free streaming in a long
    channel of width d has about d / 3. The in-plane coefficients stay. The
    same option as in 2D/1D (:class:`garnet.sn_2d1d.TriSN2D1DSolver`).

    ``cavity`` (prisms; default None), a :class:`garnet.cavity.StreamingCavity`:
    an empty channel whose cells are left out; its walls exchange neutrons by
    free flight instead of diffusing through it. Its flux is 0 in the result.
    """

    def __init__(self, *args, df=None, bcf=None, axial_diffusion_limit=None, cavity=None, **kwargs):
        self.axial_diffusion_limit = axial_diffusion_limit
        self.cavity = cavity
        if cavity is not None:
            if df is not None:
                raise ValueError("a streaming cavity does not combine with discontinuity factors")
            if not isinstance(cavity, StreamingCavity):
                raise TypeError("cavity must be a garnet.cavity.StreamingCavity")
            kwargs["active"] = cavity.outside(kwargs.get("active"))
        # Set before super().__init__, which calls _build_operators.
        self.df = df
        self.bcf = bcf
        super().__init__(*args, **kwargs)
        if df is not None:
            # With discontinuity factors the face coupling is asymmetric, the
            # operator is no longer an M-matrix (diag - sum|offdiag| goes
            # negative wherever a neighbour's factor is larger), and the default
            # Jacobi/Neumann preconditioner loses its premise -- GMRES stalled
            # at residual 2.7e4 against a 3.1e1 target. ILU makes no diagonal
            # dominance assumption.
            self.preconds = [op.ilu_preconditioner() for op in self.ops]
            # The adjoint must solve with A^T, not A: the forward operator is
            # non-symmetric here, so reusing it gives neither the adjoint flux
            # nor (in general) the forward k.
            self._tri_adjoint = ([op.apply_transpose for op in self.ops],
                                 [op.ilu_preconditioner(transpose=True)
                                  for op in self.ops])
        else:
            self._tri_adjoint = None

    def _linear_components(self, g, adjoint):
        if adjoint and self._tri_adjoint is not None:
            return self._tri_adjoint[0][g], self._tri_adjoint[1][g]
        return super()._linear_components(g, adjoint)

    def _build_operators(self, grid, diffusion, sigma_t, removal, bc):
        df = getattr(self, "df", None)
        bcf = getattr(self, "bcf", None)
        limit = checked_axial_limit(self.axial_diffusion_limit, self.n_groups, grid)
        walls = cavity_groups(self.cavity, self.n_groups, grid)
        self.ops = [TriGroupOperator(self.xp, grid, diffusion[g], removal[g], bc=bc,
                                     active=self.active, mask_bc=self.mask_bc,
                                     df=None if df is None else df[g],
                                     bcf=None if bcf is None else bcf[g],
                                     axial_limit=None if limit is None else limit[g], **walls[g])
                    for g in range(self.n_groups)]


class TriSDPNEigenSolver(SDPNEigenSolver):
    """Simplified double-PN (SDPN, N=2/3) solver on the triangular mesh: the
    body-fitted counterpart of :class:`~garnet.SDPNEigenSolver`, with every
    moment's in-plane leakage discretized by :class:`TriGroupOperator`.
    ``axial_diffusion_limit``: as in :class:`TriDiffusionEigenSolver`, of D_1;
    the higher moments' D_i take 3 / (4i - 1) of it."""

    _moment_op_cls = TriGroupOperator


class TriSDP1UEigenSolver(TriSDPNEigenSolver):
    """SDP1 (2-moment U-form) k-eigenvalue solver on the triangular mesh: a
    TriReactor's ``"sdp1"`` (2026-12-15), with the coupled Marshak vacuum of
    :func:`tri_marshak_faces` by default."""

    _order = 1


class TriSDP2EigenSolver(TriSDPNEigenSolver):
    """SDP2 (3-moment) k-eigenvalue solver on the triangular mesh."""

    _order = 2


class TriSDP3EigenSolver(TriSDPNEigenSolver):
    """SDP3 (4-moment) k-eigenvalue solver on the triangular mesh."""

    _order = 3


class TriSPNEigenSolver(SPNEigenSolver):
    """Standard SPN (SP5/SP7) k-eigenvalue solver on the triangular mesh."""

    _moment_op_cls = TriGroupOperator


class TriSP1EigenSolver(TriSPNEigenSolver):
    """SP1 (1-moment) k-eigenvalue solver on the triangular mesh -- equivalent
    to triangular-mesh diffusion; see :class:`garnet.solver.SP1EigenSolver`."""

    _order = 0


class TriSP3UEigenSolver(TriSPNEigenSolver):
    """SP3 (2-moment U-form) k-eigenvalue solver on the triangular mesh: a
    TriReactor's ``"sp3"`` (2026-12-15), with the coupled Marshak vacuum of
    :func:`tri_marshak_faces` by default."""

    _order = 1


class TriSP5EigenSolver(TriSPNEigenSolver):
    """SP5 (3-moment) k-eigenvalue solver on the triangular mesh."""

    _order = 2


class TriSP7EigenSolver(TriSPNEigenSolver):
    """SP7 (4-moment) k-eigenvalue solver on the triangular mesh."""

    _order = 3
