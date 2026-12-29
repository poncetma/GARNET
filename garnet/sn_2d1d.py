"""2D/1D transport on extruded triangular lattices (:class:`TriSN2D1DSolver`):
planar S_N in every axial layer, an axial diffusion / SP_N / SDP_N closure and
a 3D CMFD, with all planes in one planar S_N solver.
"""

from __future__ import annotations

from dataclasses import dataclass
import time

import numpy as np
import scipy.sparse as sp

from ._eigen_driver import (EigenDriver, InnerTolerance, SourceAnderson, StoppingTest,
                            coarse_tolerance)
from .axial_diffusion import AxialDiffusionOperator
from .backend import asnumpy, resolve_device
from .materials import Material
from .capabilities import Unsupported
from .solver import Fields
from .tri import TriGrid
from .sn import _anderson, _lattice_blocks
from .tri_sn import TriSNTransportSolver, _TriSNEngine


# ---------------------------------------------------------------------------
# CMFD-accelerated 2D/1D with all planes in one planar S_N solver
# ---------------------------------------------------------------------------

def stacked_plane_layout(radial_shape, nz):
    """Rows of a 2D triangular grid holding ``nz`` copies of a radial plane.

    Plane ``k`` occupies rows ``k*(nr+1) .. k*(nr+1)+nr-1``; the row between
    two planes is inactive. In the triangular lattice only the bottom edge of
    a down triangle and the top edge of an up triangle cross a row boundary,
    so one inactive row decouples the planes completely: each sees exactly
    its own radial vacuum boundary, and a level-scheduled sweep of the stack
    has the depth of a single plane. Returns ``(stacked_shape, index)``;
    ``index[i, j, t, k]`` is the flat stacked cell of prism ``(i, j, t, k)``.
    """
    nr, nc, two = radial_shape
    if two != 2:
        raise ValueError("radial shape must be (nr, nc, 2)")
    rows = nz * (nr + 1) - 1
    flat = np.arange(rows * nc * 2).reshape(rows, nc, 2)
    index = np.empty((nr, nc, 2, nz), np.int64)
    for k in range(nz):
        index[..., k] = flat[k * (nr + 1):k * (nr + 1) + nr]
    return (rows, nc, 2), index


@dataclass
class TriSN2D1DResult:
    """k-eigenpair of the planar S_N / axial diffusion equations.

    ``flux`` has shape ``(G, nr, nc, 2, nz)``. Over the active cells it is
    normalized like the full 3D solver's: the CMFD keeps the total fission
    source of the starting flat guess. ``transport_residual`` is the largest
    relative difference, over groups, between the last planar transport
    sweep's scalar flux and the CMFD flux that replaced it -- zero at the
    2D/1D fixed point, where the two balances coincide.
    ``negative_source_cells`` counts active cells whose isotropic planar
    source (fission, scattering and axial leakage) was negative in some group
    of the last outer iteration; the planes accept signed sources.
    ``timings`` holds wall seconds for the plane solves (``planes``), the
    current sweeps, CMFD assembly/factorization and the CMFD power iteration.
    """

    k_eff: float
    flux: np.ndarray
    converged: bool
    outer_iterations: int
    k_history: list
    n_sweeps: int
    solve_seconds: float
    transport_residual: float
    negative_source_cells: int
    cmfd_failures: int
    n_ordinates: int
    timings: dict


AXIAL_ORDER = {"diffusion": 0, "sp3": 1, "sdp1": 1, "sp5": 2, "sdp2": 2}


def axial_cross_sections(mats, st, rule, order, grid, material_map, mix_material,
                         mix_weight, cells):
    """(rule, D, sigma_l) of the axial equations. ``st``: Sigma_t of the cells
    ``cells`` (an index into fields of ``grid.shape``), (G, ...). ``rule``:
    ``axial_diffusion``, resolved when "auto"; ``order`` N gives sigma_l for
    l = 2 .. 2N + 1: Sigma_l = Sigma_t - sum_g' Sigma_s,l[g -> g'], the
    out-scatter rule of D1 carried to the higher moments when the data have them
    (and the D rule is "outscatter"), else Sigma_t."""
    G = len(st)
    if rule == "auto":
        rule = ("outscatter" if any(m.sigma_s_moments is not None and m.scattering_order >= 1
                                    for m in mats) else "total")

    def corrected(l):
        corr = np.zeros((len(mats), G))
        if rule == "outscatter":
            for i, m in enumerate(mats):
                if m.sigma_s_moments is not None and m.scattering_order >= l:
                    corr[i] = m.sigma_s_moments[l].sum(axis=1)
        if not np.any(corr):
            return st
        from .blend import MaterialBlend
        blend = MaterialBlend(np, grid.shape, material_map, len(mats),
                              mix_material=mix_material, mix_weight=mix_weight)
        return st - np.stack([np.asarray(blend.linear(corr[:, g]))[cells] for g in range(G)])
    if rule == "material":
        fields = Fields(np, grid, mats, material_map, np.float64,
                        mix_material=mix_material, mix_weight=mix_weight)
        D = np.stack([np.asarray(fields.diffusion[g])[cells] for g in range(G)])
    else:
        sigma_tr = corrected(1)
        if np.any(sigma_tr <= 0):
            raise ValueError(f"{rule!r} axial transport cross section "
                             "is not positive in some cell")
        D = 1.0 / (3.0 * sigma_tr)
    return rule, D, {l: corrected(l) for l in range(2, 2 * order + 2)}


class _LayeredEngine(_TriSNEngine):
    """The steady solve of :class:`TriSN2D1DSolver`: planar sweeps with the
    axial leakage, then the 3-D CMFD. The CMFD of every outer sets the scale;
    an outer without one is a plain power step."""

    has_coarse = True

    def __init__(self, solver, phi, relaxation, tol_source):
        super().__init__(solver, solver.planar, phi)
        s, p = solver, solver.planar
        self.relaxation, self.tol_source = relaxation, tol_source
        self.implicit = s.axial_coupling == "implicit"
        self.single = s.inner == "sweep"
        if self.corner:                 # the shape inside a triangle is left to the outers
            self.mixer = p._corner_mixer(self.nsf)
        self.lagged = None              # the flux of the lagged axial leakage
        self.chi_material = None if s._chi_drift is None else np.asarray(p.chi, dtype=float)
        self.auto = s.axial_drift_relaxation == "auto"
        self.drift_weight = 1.0 if self.auto else float(s.axial_drift_relaxation)
        self.alternations, self.k_history = 0, []
        self.failures = self.negative = 0
        self.residual, self.rejected_error = np.inf, None
        self.timing = dict(planes=0.0, current_sweeps=0.0, cmfd_assembly=0.0,
                           cmfd_power=0.0, axial_leakage=0.0, nodal=0.0)

    def timed(self, part, t0):
        self.timing[part] += time.perf_counter() - t0

    # ---- the transport half of an outer
    def _axial_source(self):
        """Per group the lagged axial leakage as a source (cells, or corners
        with the corner form), None with the implicit coupling."""
        if self.implicit:
            return [None] * self.solver.G
        now = self.corners_before if self.corner else self.before
        self.lagged = ([x.copy() for x in now] if self.lagged is None else
                       [a + self.relaxation * (b - a) for a, b in zip(self.lagged, now)])
        if self.corner:
            return [self.solver._corner_couple(g)(self.lagged[g]) for g in self.groups]
        return list(-self.solver.axial_leakage(self.lagged))

    def _steer_drift(self, k):
        """Relax the axial drift from the third alternation of k on. Takeda
        void channel, nodal SP5: no convergence unrelaxed (k 163 pcm off after
        60 outers), 14 outers at 0.65; the rodded core never triggers it (10
        outers either way)."""
        self.k_history.append(float(k))
        if not self.auto or self.drift_weight < 1.0 or len(self.k_history) < 4:
            return                      # (the first k is the start's, not an outer's)
        d0, d1 = np.diff(self.k_history[-3:])
        alternating = d1 * d0 < 0.0 and abs(d1) > 1.0 / 3.0 * abs(d0)
        self.alternations = self.alternations + 1 if alternating else 0
        if self.alternations >= 2:
            self.drift_weight = 0.65
            self.solver.drift_relaxation_switches += 1

    def sweep(self, source, k, tol):
        s, p = self.solver, self.p
        self._steer_drift(k)
        self.begin(source, k)
        if self.chi_material is not None:
            self.chi = s._apply_spectrum(s._drift_spectrum(self.chi_material, self.fission),
                                         self.chi_material)
            if self.corner:
                p._cfield_cache.clear()                 # holds the former spectrum
        t0 = time.perf_counter()
        if self.corner:
            self.begin_corners()
        self.axial = self._axial_source()
        self.timed("axial_leakage", t0)
        t0 = time.perf_counter()
        for g in self.groups if not self.single else ():
            self._solve_group(g, tol)
        p._sync()
        self.timed("planes", t0)
        # flux and radial currents in balance, from the converged sources.
        # inner="sweep": these sweeps are the transport update
        t0, low = time.perf_counter(), np.zeros(p.N, bool)
        if self.corner:
            swept = s._corner_current_sweeps(self.corner_fission, self.chi, self.scatter,
                                             self.axial, self.single)
            for *_, mask in swept:
                low |= mask
            self.swept, self.radial = [x[0] for x in swept], [x[1] for x in swept]
            if self.single:
                self.phi = list(self.swept)
        else:
            self.swept, self.radial = map(list, zip(*(
                self._current_sweeps(g, low) for g in self.groups)))
        self.negative = int((low & p._act_flat).sum())
        self.timed("current_sweeps", t0)
        return self.source()

    def _solve_group(self, g, tol):
        s, p, krylov = self.solver, self.p, self.solver.inner == "krylov"
        extra = self.axial[g]
        if self.corner:
            if krylov:
                q = p._corner_external(g, self.corner_fission, self.chi, self.scatter)
                self.phi[g] = s._solve_group_krylov_corner(
                    g, q if extra is None else q + extra, tol)
            else:
                self.phi[g] = p._solve_group_corner(g, self.corner_fission, self.chi,
                                                    self.scatter, tol, extra=extra)
            return
        q = self.external(g, self.phi, extra)
        mom = self.mom[g] if self.aniso else None
        S = p._moment_source(g, self.mom, exclude_self=True) if self.aniso else None
        if krylov:
            self.phi[g], mom = s._solve_group_krylov(g, q, S, self.phi[g], mom, tol)
        elif self.aniso:
            self.phi[g], mom = p._solve_group_aniso(g, q, S, self.phi[g], mom, tol)
        else:
            self.phi[g] = p._solve_group(g, q, self.phi[g], tol)
        if self.aniso:
            self.mom[g] = mom

    def _current_sweeps(self, g, low):
        """(cell flux, radial currents) of group g; marks the cells whose
        source is negative in ``low``."""
        s, p = self.solver, self.p
        for _ in range(s.inner_sweeps if self.single else 1):
            src = self.ss[g] * self.phi[g] + self.external(g, self.phi, self.axial[g])
            if self.implicit:
                src = src + s._neighbour_coupling(g, np)(self.phi[g])
            low |= src < 0.0
            if self.aniso:
                ang = p._expand(p._moment_source(g, self.mom, exclude_self=False))
                swept, radial, mom = p._sweep_currents_aniso(g, src, ang)
            else:
                swept, radial = p._sweep_currents(g, src)
            swept = np.asarray(swept)
            if self.single:
                self.phi[g] = swept
                if self.aniso:
                    self.mom[g] = np.asarray(mom)
        return swept, radial

    # ---- the CMFD
    def _operators(self, nodal=None, relaxed=True):
        """CMFD operator of every group with the axial drift of the swept
        fluxes, or the ``nodal`` one."""
        s, t0, out = self.solver, time.perf_counter(), []
        for g in self.groups:
            drift = s._axial_drift(g, self.swept[g]) if nodal is None else nodal[g]
            if relaxed and drift is not None:
                # same fixed point: the drift fit oscillates with period 2 on
                # optically thick layers and, nodal, in void columns
                # (near-singular column problems)
                last = s._drift_prev[g]
                if last is not None and self.drift_weight < 1.0:
                    drift = tuple(a + self.drift_weight * (b - a) for a, b in zip(last, drift))
                s._drift_prev[g] = drift
            self.inputs[g] = (self.swept[g], self.radial[g], drift)
            if nodal is not None:
                s._drift_cur[g] = drift                 # the next outer's Krylov operator
            out.append(s._assemble_cmfd(g, *self.inputs[g]))
        self.timed("cmfd_assembly", t0)
        return out

    def _nodal(self, phi, k):
        t0 = time.perf_counter()
        out = self.solver._nodal_drifts(phi, self.radial, k)
        self.timed("nodal", t0)
        return out

    def _eigen(self, operators, phi, k, tol):
        t0 = time.perf_counter()
        out = self.solver._cmfd_step(operators, phi, k, tol, self.inputs, self.nsf, self.chi,
                                     self.scatter)
        self.timed("cmfd_power", t0)
        return out

    def coarse(self, k, error):
        s = self.solver
        nodal = None if s.axial_nodal is None else self._nodal(self.swept, self.k)
        self.inputs = [None] * s.G
        operators = self._operators(nodal)
        tol = coarse_tolerance(min(error, self.residual))
        s._coarse_drift_w = self.drift_weight           # the coarse CMFD relaxes its own drift
        phi, k, ok = self._eigen(operators, self.swept, self.k, tol)
        s._coarse_drift_w = None
        self.rejected = not ok
        if not ok:
            self.failures += 1
            self.residual = np.inf
            return None
        for _ in range(s.nodal_updates - 1 if nodal is not None else 0):
            # CMFD-nodal passes on this outer's radial currents: the nodal solve
            # driven by the CMFD flux and k, its drift (not relaxed), the CMFD
            phi = [asnumpy(x) for x in phi]
            operators = self._operators(self._nodal(phi, k), relaxed=False)
            phi_n, k_n, ok = self._eigen(operators, phi, k, tol)
            if not ok:
                break
            phi, k = phi_n, k_n
        phi = [np.asarray(x) for x in phi]
        self.residual = max(float(np.max(np.abs(a - b))) / max(float(np.max(np.abs(b))), 1e-300)
                            for a, b in zip(self.swept, phi))
        self.follow(phi, self.swept)
        self.phi = phi
        return self.source(), k

    def change(self, factor):
        """Also decides ``settled``: transport and CMFD flux agree, or, with
        the CMFD rejected twice in a row, the change contracts by rho and what
        a power iteration has left, rel rho / (1 - rho), is below tol_source.
        Without the second a CMFD rejected on every outer (C5G7 full core, one
        cell per pin, 2026-12-02) ran to max_outer with rel = 0."""
        rel = super().change(factor)
        rho = rel / self.rejected_error if self.rejected and self.rejected_error else np.inf
        self.settled = (rho < 1.0 and rel * rho / (1.0 - rho) < self.tol_source
                        if self.rejected else self.residual < self.tol_source)
        self.rejected_error = rel if self.rejected else None
        self.note = f"  transport-CMFD = {self.residual:.2e}  neg = {self.negative}"
        return rel


class TriSN2D1DSolver:
    """2D/1D transport: planar S_N radially, diffusion axially, 3D CMFD outside.

    In every axial layer the radial transport equation carries the axial diffusion leakage as an isotropic source,

        Omega_xy . grad psi + Sigma_t psi = S psi + chi F phi / k - L_z phi,
        L_z phi = (J_z,top - J_z,bottom) / dz,

    and the axial currents follow the two-point diffusion law of
    :class:`~garnet.axial_diffusion.AxialDiffusionOperator`. This class solves
    them the way full-core 2D/1D codes do, and the way
    :class:`~garnet.tri_sn.TriSNTransportSolver` solves 3D transport:

    1. every outer iteration converges each group's within-group scattering in
       all planes at once (DSA source iteration), with the axial leakage of the
       current flux held fixed;
    2. one current-accumulating sweep per group fits radial drift coefficients;
    3. a 3D CMFD eigenproblem on the same prism cells -- radial faces drift-
       corrected to the transport currents, axial faces the diffusion operator
       itself (no drift term) -- updates k and the scalar flux.

    At its fixed point the transport sweep reproduces the CMFD flux, so the
    CMFD balance (S_N radial currents, diffusion axial currents) is the 2D/1D
    balance; no separate axial solve is needed because the CMFD contains it.

    All planes are solved by ONE planar :class:`~garnet.tri_sn.TriSNTransportSolver`
    on a stacked grid (:func:`stacked_plane_layout`). Everything that solver
    supports therefore carries over: step and SCB, the LU and level-scheduled
    (GPU) engines, DSA, and anisotropic scattering (``scattering_order``); a
    GPU sweep processes all planes in each wavefront level.

    Parameters beyond those of the triangular S_N solver
    ----------------------------------------------------
    axial_bc        : diffusion face spec(s) for the lower and upper z faces,
                      e.g. "vacuum" (Marshak) or ("reflective", "vacuum").
    axial_diffusion : axial diffusion coefficient.
                      "auto" (default): "outscatter" when a material carries
                      Legendre scattering moments, else "total".
                      "total": 1/(3 Sigma_t) -- right for transport-corrected
                      isotropic data.
                      "outscatter": 1/(3 (Sigma_t - sum_g' Sigma_s1[g -> g'])),
                      the out-scatter transport correction of
                      :func:`~garnet.materials.transport_corrected`, for data
                      with the true total and P_L moments.
                      "material": the materials' own diffusion coefficients.
                      Mixed cells blend Sigma_t and Sigma_s1 linearly (as the
                      transport solver does), "material" D harmonically.
    axial_solver    : "diffusion" (default), "sp3", "sp5", "sdp1" or "sdp2". "sp3" replaces the axial
                      diffusion leakage by the leakage of the 1D SP3 (= P3)
                      axial solution of each column's scalar flux
                      (:class:`~garnet.axial_sp3.AxialSP3Operator`; D1 from
                      ``axial_diffusion``, Sigma_2,3 = Sigma_t minus the
                      out-scatter l = 2, 3 moments when the data carry them),
                      still isotropic in the planes -- MPACT's production
                      2D/1D closure. The CMFD keeps the diffusion axial
                      operator plus drift terms fitted to the SP3 axial
                      currents of the transport flux; the within-group solve
                      takes the SP3 leakage implicitly, preconditioned by
                      the diffusion DSA.
                      "sp5", "sdp1", "sdp2": the U-form SP5 and simplified
                      double-P_N closures of :mod:`garnet.spn` (Carreno et
                      al. 2024), with ``axial_discretization="nodal"`` only.
    axial_discretization : "fd" (default; two-point finite differences, needs
                      layers ~1 cm on leaky cores) or "nodal": the NEM of
                      :mod:`garnet.axial_nodal` (quartic, fixed-source per
                      column, quadratic transverse leakage), coupled through
                      axial drift (D-hat) terms in the CMFD and the
                      within-group operator; 5 cm planes suffice (Takeda).
    nodal_sweeps    : Gauss-Seidel passes over the groups per nodal solve (3).
    nodal_updates   : CMFD -> nodal -> CMFD passes per outer (1).
    nodal_transverse : "quadratic" (default) or "flux": intra-node shape of
                      the radial transverse leakage.
    axial_drift_positive : one-sided drift where |Dhat| > D~ (keeps the axial
                      CMFD operator an M-matrix; same fixed point).
    inner           : within-group solve per outer. "auto" (default): "krylov"
                      for implicit axial coupling, "si" for lagged. "krylov":
                      FGMRES on all layers with the axial operator implicit,
                      to a tolerance tied to the outer residual. "sweep": no
                      within-group solve (MPACT's choice): ``inner_sweeps``
                      transport sweeps per group and outer with the
                      within-group scattering and the axial in-flow
                      (implicit coupling) or leakage (lagged) of the current
                      flux, groups Gauss-Seidel; the last sweep is the
                      CMFD's current sweep. Same fixed point.
    inner_sweeps    : sweeps per group and outer with ``inner="sweep"`` (1; more only with cell-wise sources).
    cmfd_coarsening : "auto" (default) or b: the CMFD on blocks of b x b rhombi
                      (:class:`garnet._coarse_cmfd.AggregatedCMFD`), the layers
                      not coarsened; same fixed point. "auto": the smallest
                      b = 1, 2, 4, 8, 16 with at most
                      :data:`garnet._coarse_cmfd.HOST_MAX_CELLS` coarse cells
                      and at least 100 blocks per layer; 1 with ``cmfd_eigen="power"`` or the lagged axial
                      coupling. Until 2026-12-28 the default was 1.
                      With "auto" or 1, a solve that meets a negative flux
                      sum on a face (no drift: the step would be rejected on
                      every outer) goes on by itself with blocks of
                      :attr:`CMFD_FALLBACK` cells, doubled as long as they do
                      not average it out (:attr:`cmfd_blocks`: the size it
                      ended with).
    cmfd_solver     : "lu" (default) or "mg", passed to the planar solver's
                      CMFD solver factory (the CMFD is 3D here).
    sweep           : "levels" (default) or "fused", the planar solver's
                      level-sweep implementation (levels engine only;
                      :mod:`garnet._fused_sweep`).

    scb_form        : "corner" (default) or "cell", the form of SCB on the
                      planes (:class:`~garnet.tri_sn.TriSNTransportSolver`).
                      With "corner" the axial leakage too is that of every
                      corner; its cell mean is the leakage of the cell flux.

    Radial boundaries are vacuum: the stacked layout relies on it. The active
    footprint must be the same in every layer; materials may vary by layer.
    """

    #: moving fuel: F -> per-group extra emission (garnet.precursor_drift),
    #: set by the 2D/1D transient for its t = 0 eigenproblem
    delayed_drift = None
    #: first block size after an undefined drift (None: never enlarge)
    CMFD_FALLBACK = 3
    _chi_drift = None
    last_drift_spectrum = None

    def __init__(self, grid: TriGrid, materials, material_map=None, *, active=None,
                 axial_bc="vacuum", n_polar: int = 3, n_azi: int = 12,
                 scheme: str = "scb", scb_form: str | None = None, engine: str | None = None,
                 device: str = "auto", acceleration: str = "dsa",
                 max_inner: int = 800, scattering_order: int = 0,
                 axial_diffusion: str = "auto", axial_coupling: str = "implicit",
                 inner: str = "auto", inner_sweeps: int = 1, cmfd_solver: str = "lu",
                 cmfd_eigen: str = "wielandt", cmfd_shift: float = 0.03,
                 cmfd_precond: str = "auto", cmfd_options: dict | None = None,
                 sweep: str = "levels", axial_solver: str = "diffusion",
                 axial_drift_relaxation: float | str = "auto",
                 axial_discretization: str = "fd", nodal_sweeps: int = 3,
                 nodal_updates: int = 1, nodal_transverse: str = "quadratic",
                 axial_drift_positive: bool = False, cmfd_coarsening: int | str = "auto",
                 cmfd_coarse_backend: str = "auto",
                 mix_material=None, mix_weight=None, lu_cache: str = "all",
                 graphs: bool = True, quadrature_check: str = "raise",
                 dsa_rtol: float = 1e-4, dsa_maxiter: int = 100):
        self._check_grid(grid)
        device = resolve_device(device, cpu_only=engine == "lu")
        self._axial_bc = axial_bc
        if axial_coupling not in ("implicit", "lagged"):
            raise ValueError("axial_coupling must be 'implicit' or 'lagged'")
        self.axial_coupling = axial_coupling
        if cmfd_eigen not in ("wielandt", "power"):
            raise ValueError("cmfd_eigen must be 'wielandt' or 'power'")
        if not np.isfinite(cmfd_shift) or cmfd_shift <= 0:
            raise ValueError("cmfd_shift must be positive")
        if cmfd_precond not in ("auto", "amg", "lu"):
            raise ValueError("cmfd_precond must be 'auto', 'amg' or 'lu'")
        self.cmfd_eigen, self.cmfd_shift = cmfd_eigen, float(cmfd_shift)
        if cmfd_precond == "auto":
            try:
                import pyamg  # noqa: F401
                cmfd_precond = "amg"
            except ImportError:
                cmfd_precond = "lu"
        self.cmfd_precond = cmfd_precond
        # StackedCMFD keeps FGMRES restart 20 / cap 200 and upgrades to 60 /
        # 400 for the rest of the run after the first stalled shifted solve
        # (Takeda at 5 cm planes); a fixed 60 / 400 was neutral to 14 % slower
        # on HP-MR and took up to 80 % more device memory.
        self.cmfd_options = dict(cmfd_options or {})
        if inner not in ("auto", "krylov", "si", "sweep"):
            raise ValueError("inner must be 'auto', 'krylov', 'si' or 'sweep'")
        self.inner = ("krylov" if axial_coupling == "implicit" else "si") \
            if inner == "auto" else inner
        if axial_coupling == "implicit" and self.inner == "si":
            raise ValueError("axial_coupling='implicit' couples the layers inside "
                             "the within-group solve, which needs inner='krylov' "
                             "(or 'sweep': no within-group solve)")
        if int(inner_sweeps) < 1:
            raise ValueError("inner_sweeps must be at least 1")
        self.inner_sweeps = int(inner_sweeps)
        self.inner_iterations = 0
        self.cmfd_iterations = 0
        self.cmfd_retries = 0
        self.cmfd_fallbacks = 0
        self.cmfd_group_solve_switches = 0
        self.cmfd_group_solve_failures = 0     # CMFD steps rejected: a group solve diverged
        self.cmfd_undefined_drift = 0          # CMFD steps rejected: a face flux sum <= 0
        if axial_diffusion not in ("auto", "total", "outscatter", "material"):
            raise ValueError("axial_diffusion must be 'auto', 'total', 'outscatter' "
                             "or 'material'")
        if axial_solver not in ("diffusion", "sp3", "sp5", "sdp1", "sdp2"):
            raise ValueError("axial_solver must be 'diffusion', 'sp3', 'sp5', 'sdp1' "
                             "or 'sdp2'")
        self.axial_solver = axial_solver
        if axial_discretization not in ("fd", "nodal"):
            raise ValueError("axial_discretization must be 'fd' or 'nodal'")
        if axial_discretization == "fd" and axial_solver not in ("diffusion", "sp3"):
            raise ValueError(f"axial_solver={axial_solver!r} needs "
                             "axial_discretization='nodal'")
        self.axial_discretization = axial_discretization
        if int(nodal_sweeps) < 1:
            raise ValueError("nodal_sweeps must be at least 1")
        self.nodal_sweeps = int(nodal_sweeps)
        if int(nodal_updates) < 1:
            raise ValueError("nodal_updates must be at least 1")
        self.nodal_updates = int(nodal_updates)
        if nodal_transverse not in ("flux", "quadratic"):
            raise ValueError("nodal_transverse must be 'flux' or 'quadratic'")
        self.nodal_transverse = nodal_transverse
        self.axial_drift_positive = bool(axial_drift_positive)
        # "auto": unrelaxed until the outer k alternates without contracting
        # (the lagged nodal drift's period-2 instability in void columns),
        # then 0.65 for the rest of the solve; a number fixes it throughout
        if axial_drift_relaxation != "auto" and not 0.0 < float(axial_drift_relaxation) <= 1.0:
            raise ValueError("axial_drift_relaxation must be 'auto' or in (0, 1]")
        self.axial_drift_relaxation = axial_drift_relaxation
        self.drift_relaxation_switches = 0
        self.grid = grid
        self.radial_shape = tuple(grid.shape[:-1])
        self.nz = grid.shape[-1]
        self.dz = self._layer_height(grid)
        if active is None:
            footprint = np.ones(self.radial_shape, bool)
        else:
            active = np.asarray(active, bool)
            if active.shape == self.radial_shape:
                footprint = active.copy()
            elif active.shape == grid.shape and np.all(active == active[..., :1]):
                footprint = active[..., 0].copy()
            else:
                raise ValueError("active footprint must match the grid and remain "
                                 "constant in z")
        if not footprint.any():
            raise ValueError("2D/1D needs at least one active radial cell")
        self.footprint = footprint
        mats = [materials] if isinstance(materials, Material) else list(materials)
        if not mats:
            raise ValueError("at least one material is required")
        mmap = (np.zeros(grid.shape, int) if material_map is None
                else np.asarray(material_map).reshape(grid.shape))

        # ---- stacked planar problem -------------------------------------
        stacked_shape, index = self._plane_layout()
        self.stacked_shape = stacked_shape
        self._index = index
        self._cols = index[footprint]                     # (ncol, nz) stacked cells
        n_stacked = int(np.prod(stacked_shape))

        def stack(field, fill):
            out = np.full(n_stacked, fill, dtype=np.asarray(field).dtype)
            out[index.ravel()] = np.asarray(field).reshape(grid.shape).ravel()
            return out.reshape(stacked_shape)

        s_active = stack(np.broadcast_to(footprint[..., None], grid.shape), False)
        s_map = stack(mmap, 0)
        s_mix = s_weight = None
        if mix_material is not None:
            s_mix = stack(np.asarray(mix_material).reshape(grid.shape), -1)
            s_weight = stack(np.asarray(mix_weight, float).reshape(grid.shape), 0.0)
        self._stack = stack
        # ---- axial diffusion columns -------------------------------------
        fields = Fields(np, grid, mats, mmap, np.float64,
                        mix_material=mix_material, mix_weight=mix_weight)
        self.G = G = fields.n_groups
        st = np.stack([np.asarray(fields.sigma_t[g])[footprint] for g in range(G)])
        order = AXIAL_ORDER[axial_solver]
        axial_diffusion, D, sigma_l = axial_cross_sections(
            mats, st, axial_diffusion, order, grid, mmap, mix_material, mix_weight, footprint)
        self.axial_diffusion = axial_diffusion
        removal = np.stack([np.asarray(fields.removal[g])[footprint] for g in range(G)])
        self.axial = AxialDiffusionOperator(D, np.maximum(removal, 0.0), self.dz, axial_bc)
        self.axial_sp3 = None
        if order and axial_discretization == "fd":
            from .axial_sp3 import AxialSP3Operator
            self.axial_sp3 = AxialSP3Operator(D, sigma_l[2], sigma_l[3], self.dz, axial_bc)

        # ---- stacked planar problem -------------------------------------
        self.planar = self._make_planar(
            mats, s_map, s_active, s_mix, s_weight,
            dict(n_polar=n_polar, n_azi=n_azi, scheme=scheme, scb_form=scb_form,
                 acceleration=acceleration, max_inner=max_inner, engine=engine,
                 device=device, lu_cache=lu_cache, cmfd_solver=cmfd_solver,
                 graphs=graphs, scattering_order=scattering_order,
                 quadrature_check=quadrature_check, dsa_rtol=dsa_rtol,
                 dsa_maxiter=dsa_maxiter, sweep=sweep))
        if (self.inner == "sweep" and self.inner_sweeps > 1
                and self.planar.scheme == "scb" and self.planar.scb_form == "corner"):
            # the axial leakage is explicit in a plain sweep: on thin leaky layers
            # (C5G7 minicore, 7 groups) one amplifies an error 3.3 times, the CMFD
            # corrects cell means only, and the corner shape diverged
            raise Unsupported("inner_sweeps > 1 with inner='sweep' diverges with "
                              "scb_form='corner' where the layers leak: use inner='krylov' "
                              "(the default), inner_sweeps=1 or scb_form='cell'")
        p = self.planar
        if not np.any(p.nsf[:, s_active]):
            raise ValueError("no active fissile material: k-eigenvalue is undefined")
        self._axial_matrices = [None] * self.G
        self._neighbour = [None] * self.G
        self._stacked_cmfd = None
        self._dsa3d = [None] * self.G
        self._drift_prev = [None] * self.G
        # ---- nodal axial solver (NEM), on the planar solver's cell data ------
        self.axial_nodal = None
        self._drift_cur = [None] * self.G            # drift in the Krylov operator
        if axial_discretization == "nodal":
            from .axial_nodal import AxialNodalSolver
            cols = self._cols

            def col(field):
                return np.asarray(field).reshape(-1)[cols]
            self.axial_nodal = AxialNodalSolver(
                D, np.stack([col(p.st[g] - p.ss_self[g]) for g in range(G)]), self.dz,
                axial_bc, nsf=np.stack([col(p.nsf[g]) for g in range(G)]),
                chi=np.stack([col(p.chi[g]) for g in range(G)]),
                scatter=[[None if p.scatter[gf][gt] is None else col(p.scatter[gf][gt])
                          for gt in range(G)] for gf in range(G)],
                closure=axial_solver, sigma_l=sigma_l,
                xp=p.xp if p.engine == "levels" else np)
            self._radial_families = [(np.asarray(src)[src_act], src_act, float(Lv))
                                     for (src, src_act, _n, _na, Lv, *_r)
                                     in self._face_families()]
        # ---- coarse-mesh CMFD (garnet._coarse_cmfd) ----------------------------
        self._own_blocks = cmfd_coarsening in ("auto", 1)       # the solve may enlarge them
        if cmfd_coarsening == "auto":
            cmfd_coarsening = 1
            if self.axial_coupling == "implicit" and self.cmfd_eigen == "wielandt":
                from ._coarse_cmfd import auto_block

                def columns(b):
                    return np.unique(self._coarse_aggregation(b)).size
                cmfd_coarsening = auto_block(
                    self._cols.size, lambda b: columns(b) * self._cols.shape[1], columns)
        r = int(cmfd_coarsening)
        if r < 1:
            raise ValueError("cmfd_coarsening must be >= 1")
        self.cmfd_coarsening = self.cmfd_blocks = r
        self._coarse = None
        self._coarse_backend = cmfd_coarse_backend
        if r > 1:
            # coarsened: the coarse class's own Wielandt solve, whatever
            # cmfd_eigen says (until 2026-12-27 a ValueError for "power")
            if self.axial_coupling != "implicit":
                raise ValueError("cmfd_coarsening > 1 needs axial_coupling='implicit'")
            from ._coarse_cmfd import AggregatedCMFD
            self._coarse = AggregatedCMFD(self, self._coarse_aggregation(r),
                                          backend=cmfd_coarse_backend)
        self._coarse_first = self._coarse

    def _enlarge_blocks(self):
        """Go over to larger CMFD blocks after an undefined drift (see
        ``cmfd_coarsening``); False when there are none to go to."""
        b = self.CMFD_FALLBACK if self.cmfd_blocks == 1 else 2 * self.cmfd_blocks
        if (not self._own_blocks or b is None or self.CMFD_FALLBACK is None
                or self.axial_coupling != "implicit" or 2 * b > min(self.radial_shape[:2])):
            return False
        from ._coarse_cmfd import AggregatedCMFD
        self._coarse = AggregatedCMFD(self, self._coarse_aggregation(b, whole=True),
                                      backend=self._coarse_backend)
        self.cmfd_blocks = b
        return True

    # ---- geometry hooks (triangular here; garnet.cart_2d1d for Cartesian) -----
    @staticmethod
    def _check_grid(grid):
        if not isinstance(grid, TriGrid) or len(grid.shape) != 4:
            raise ValueError("2D/1D needs an extruded TriGrid with shape (nr, nc, 2, nz)")

    @staticmethod
    def _layer_height(grid):
        return grid.dz

    def _plane_layout(self):
        """(stacked planar shape, index (radial..., nz) -> stacked flat cell)."""
        return stacked_plane_layout(self.radial_shape, self.nz)

    def _make_planar(self, mats, s_map, s_active, s_mix, s_weight, kw):
        """The planar transport solver on the stacked planes."""
        engine, device, sweep = kw.pop("engine"), kw["device"], kw.pop("sweep")
        plane_grid = TriGrid(self.stacked_shape, self.grid.side, height=self.dz)
        return TriSNTransportSolver(
            plane_grid, mats, material_map=s_map, active=s_active, bc="vacuum",
            require_fissile=False, mix_material=s_mix, mix_weight=s_weight,
            engine=engine,
            sweep=sweep if (engine or ("levels" if device != "cpu" else "lu")) == "levels"
            else "levels", **kw)

    def _coarse_aggregation(self, b, whole=False):
        """Coarse column of every active radial column for a coarse-mesh CMFD:
        blocks of b x b rhombi (the triangle pair (i, j, 0), (i, j, 1)), i.e.
        lattice parallelograms of 2 b^2 triangles; partial at the footprint
        edge. ``whole``: a partial block at the end of the lattice joins its
        neighbour (alone it can hold nothing but the negative fluxes of a
        vacuum edge)."""
        i, j, _t = np.nonzero(self.footprint)
        return _lattice_blocks(i, j, self.radial_shape, b, whole)

    def _face_families(self):
        """CMFD radial face families of the planar solver (StackedCMFD)."""
        from ._cmfd_2d1d import triangle_families
        return list(triangle_families(self.planar))

    # ---- layout helpers -----------------------------------------------------
    def to_stacked(self, field):
        """``(..., nr, nc, 2, nz)`` -> ``(..., N_stacked)`` (gap rows zero)."""
        field = np.asarray(field, float)
        lead = field.shape[:-4]
        out = np.zeros(lead + (int(np.prod(self.stacked_shape)),))
        out[..., self._index.ravel()] = field.reshape(lead + (-1,))
        return out

    def from_stacked(self, flat):
        """``(..., N_stacked)`` -> ``(..., nr, nc, 2, nz)``."""
        flat = np.asarray(flat)
        lead = flat.shape[:-1]
        return flat[..., self._index.ravel()].reshape(lead + self.grid.shape)

    def axial_leakage(self, phi):
        """Axial leakage per volume (diffusion or SP3) of stacked group fluxes
        (G, N)."""
        if self.axial_nodal is not None:
            # the drift-corrected FD operator of the last nodal solve
            return np.stack([self._axial_matrix(g, self._drift_cur[g]) @ np.asarray(phi[g])
                             for g in range(self.G)])
        cols = np.stack([np.asarray(p)[self._cols] for p in phi])
        leak = (self.axial.leakage(cols) if self.axial_sp3 is None
                else self.axial_sp3.leakage(cols))
        out = np.zeros((self.G, int(np.prod(self.stacked_shape))))
        out[:, self._cols] = leak
        return out

    def _axial_matrix(self, g, drift=None):
        """Group-g axial diffusion leakage operator L_z (no removal) on the
        stacked cells. ``drift`` = (diag, lower, upper) column arrays added to
        its three bands (same sparsity pattern, so the same CSR data order)."""
        if drift is None and self._axial_matrices[g] is not None:
            return self._axial_matrices[g]
        ax, cols = self.axial, self._cols
        n = int(np.prod(self.stacked_shape))
        dd = (0.0, 0.0, 0.0) if drift is None else drift
        rows = [cols.ravel()]
        cidx = [cols.ravel()]
        vals = [(ax.diagonal[g] - ax.removal[g] + dd[0]).ravel()]
        if self.nz > 1:
            rows += [cols[:, 1:].ravel(), cols[:, :-1].ravel()]
            cidx += [cols[:, :-1].ravel(), cols[:, 1:].ravel()]
            vals += [(ax.lower[g] + dd[1]).ravel(), (ax.upper[g] + dd[2]).ravel()]
        A = sp.csr_matrix(
            (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cidx))),
            shape=(n, n))
        if drift is None:
            self._axial_matrices[g] = A
        return A

    def _axial_drift(self, g, phi):
        """Axial CMFD drift bands for the SP3 axial solver: with them the
        diffusion operator reproduces, face by face, the SP3 axial currents
        of the stacked group-g flux ``phi`` (MPACT's axial D-hat):

            J_face = J_diff(phi) + Dhat (phi_below + phi_above),
            J_end  = J_diff(phi) + Dhat phi_cell.

        At the 2D/1D fixed point the CMFD flux equals the transport flux, so
        the CMFD axial balance is the SP3 one. Returns None for diffusion."""
        if self.axial_sp3 is None:
            return None
        tiny = 1e-300
        f = np.asarray(phi, float)[self._cols]                    # (ncol, nz)
        full = np.zeros((self.G,) + f.shape)
        full[g] = f
        Jd = self.axial.currents(full)[g]
        sp3 = self.axial_sp3
        p2 = -sp3._solve(np, tuple(a[g] for a in sp3._factors),
                         sp3._tri(np, tuple(a[g] for a in sp3.B21), f))
        Phi = f + 2.0 * p2
        Js = np.empty_like(Jd)
        Js[:, 1:-1] = sp3.c1[g] * (Phi[:, :-1] - Phi[:, 1:])
        for end, C in ((0, sp3.ends[0][g]), (-1, sp3.ends[1][g])):
            out = C[..., 0, 0] * Phi[:, end] + C[..., 0, 1] * p2[:, end]
            Js[:, end] = -out if end == 0 else out
        dJ = Js - Jd
        w = self.axial.widths
        diag = np.zeros_like(f)
        lower = np.zeros((f.shape[0], f.shape[1] - 1))
        upper = np.zeros_like(lower)
        if f.shape[1] > 1:
            dh = dJ[:, 1:-1] / np.maximum(f[:, :-1] + f[:, 1:], tiny)
            # face i+1/2 current leaves cell i (+) and enters cell i+1 (-)
            diag[:, :-1] += dh / w[:-1]
            upper += dh / w[:-1]
            diag[:, 1:] -= dh / w[1:]
            lower -= dh / w[1:]
        diag[:, 0] -= dJ[:, 0] / np.maximum(f[:, 0], tiny) / w[0]
        diag[:, -1] += dJ[:, -1] / np.maximum(f[:, -1], tiny) / w[-1]
        return diag, lower, upper

    # ---- within-group solve ---------------------------------------------------
    def _solve_group_krylov(self, g, q, S_ext, phi0, mom0, tol):
        """Within-group solve of all layers together, by flexible GMRES on

            (I - T (Sigma_s,gg - L_z)) phi = T q,

        T the stacked planar sweep, right-preconditioned by DSA with the same
        "scattering" Sigma_s,gg - L_z, i.e. by fine-mesh 3D diffusion
        (:meth:`_dsa3d_factor`). Lagging L_z instead is the classic 2D/1D
        iteration, unstable for thin layers; lagging only its neighbour part
        is stable but slows as dz shrinks, since each plane then mostly
        repeats its neighbours' old radial shape. Source iteration cannot
        take L_z implicitly: it acts as a negative within-group scattering of
        magnitude ~ D/dz^2, where DSA source iteration diverges. With
        anisotropic scattering the unknown stacks the scalar flux and the
        higher moments; DSA corrects the scalar part. Host in, host out."""
        from .backend import asnumpy
        from .linalg import fgmres
        p = self.planar
        levels = p.engine == "levels"
        xp = p.xp if levels else np
        N = p.N
        c0 = xp.asarray(p.ss_self[g].reshape(-1))
        fac = (self._dsa3d_factor(g) if p.acceleration in ("dsa", "dsa-gmres")
               else None)
        tol = min(tol, 1e-4)
        couple = self._neighbour_coupling(g, xp)       # N x, the axial in-flow
        if not p._aniso:
            def sweep(src):
                if levels:
                    return p._sweep_dev(g, src)[0].copy()
                return p._sweep(g, src)

            def apply(x):
                return x - sweep(c0 * x + couple(x))

            def precond(v):
                return v if fac is None else v + fac(c0 * v + couple(v))

            b = sweep(xp.asarray(q))
            x, its = fgmres(apply, b, xp.asarray(np.asarray(phi0, float)), None, xp,
                            rtol=tol, maxiter=p.max_inner, precond=precond,
                            restart=30, raise_on_fail=False)
            self.inner_iterations += its
            return asnumpy(x), None
        J = len(p._mom_l)
        selfl = [(j, xp.asarray(p._scat_l[l - 1][g][g]))
                 for j, l in enumerate(p._mom_l) if p._scat_l[l - 1][g][g] is not None]

        def sweep(src, ang):
            if levels:
                phi, mom = p._sweep_aniso_dev(g, src, ang)
                return phi.copy(), mom
            return p._sweep_aniso_lu(g, src, ang)

        def apply(x):
            phi, mom = x[:N], x[N:].reshape(J, N)
            S = xp.zeros((J, N))
            for j, c in selfl:
                S[j] = c * mom[j]
            ph, mo = sweep(c0 * phi + couple(phi), p._expand(S))
            return x - xp.concatenate([ph, mo.ravel()])

        def precond(v):
            if fac is None:
                return v
            out = v.copy()
            out[:N] += fac(c0 * v[:N] + couple(v[:N]))
            return out

        ph, mo = sweep(xp.asarray(q), p._expand(xp.asarray(S_ext)))
        b = xp.concatenate([ph, mo.ravel()])
        x0 = xp.asarray(np.concatenate([np.asarray(phi0, float).ravel(),
                                        np.asarray(mom0, float).ravel()]))
        x, its = fgmres(apply, b, x0, None, xp, rtol=tol, maxiter=p.max_inner,
                        precond=precond, restart=30, raise_on_fail=False)
        self.inner_iterations += its
        x = asnumpy(x)
        return x[:N].copy(), x[N:].reshape(J, N).copy()

    def _corner_couple(self, g):
        """:meth:`_neighbour_coupling` on the corner fluxes (K nc,): every
        corner of a triangle is a column of its own under the axial operator
        of its cell. The operator is linear, so the mean over the corners is
        the leakage of the cell flux, the one the CMFD holds."""
        p = self.planar
        xp, couple = p._cxp, self._neighbour_coupling(g, p._cxp)

        def apply(x):
            x = x.reshape(-1, p._nco)
            out, cell = xp.empty_like(x), xp.zeros(p.N)
            for c in range(p._nco):
                cell[p._cac] = x[:, c]
                out[:, c] = couple(cell)[p._cac]
            return out.reshape(-1)
        return apply

    def _solve_group_krylov_corner(self, g, q, tol):
        """:meth:`_solve_group_krylov` with the source of every corner
        (``scb_form="corner"``): the unknowns are the planar solver's corner
        fluxes (and moments), DSA corrects their cell means. ``q`` (K nc,)
        holds all but the within-group sources. Updates the corner state and
        returns the cell flux (host)."""
        from .backend import asnumpy
        from .linalg import fgmres
        p = self.planar
        xp, n = p._cxp, q.size
        c0, couple = p._cfield(p.ss_self[g]), self._corner_couple(g)
        fac = (self._dsa3d_factor(g) if p.acceleration in ("dsa", "dsa-gmres") else None)
        J = len(p._mom_l) if p._aniso else 0
        selfl = [(j, p._cfield(p._scat_l[l - 1][g][g])) for j, l in enumerate(p._mom_l)
                 if p._scat_l[l - 1][g][g] is not None] if J else []

        def scattering(x):
            return c0 * x[:n] + couple(x[:n])

        def sweep(src, S):
            phi, mom, _ = p._corner_sweep(g, src, S)
            return phi if not J else xp.concatenate([phi, mom.ravel()])

        def apply(x):
            S = None
            if J:
                S, mom = xp.zeros((J, n)), x[n:].reshape(J, n)
                for j, c in selfl:
                    S[j] = c * mom[j]
            return x - sweep(scattering(x), S)

        def precond(v):
            if fac is None:
                return v
            out = v.copy()
            out[:n] += p._corner_spread(xp.asarray(fac(p._corner_mean(scattering(v)))))
            return out

        S_ext = p._corner_moment_source(g, exclude_self=True) if J else None
        x0 = p._cphi[g] if not J else xp.concatenate([p._cphi[g], p._cmom[g].ravel()])
        x, its = fgmres(apply, sweep(q, S_ext), x0, None, xp, rtol=min(tol, 1e-4),
                        maxiter=p.max_inner, precond=precond, restart=30, raise_on_fail=False)
        self.inner_iterations += its
        p._cphi[g] = x[:n].copy()
        if J:
            p._cmom[g] = x[n:].reshape(J, n).copy()
        return asnumpy(p._corner_mean(p._cphi[g]))

    def _dsa3d_factor(self, g):
        """DSA for the coupled within-group operator I - T (Sigma_s,gg - L_z):
        the planar DSA diffusion operator plus the axial leakage operator --
        fine-mesh 3D diffusion on the stacked cells. Exact LU on the host,
        capped PCG on the device (symmetric for uniform layers)."""
        if self._dsa3d[g] is None:
            p = self.planar
            F = p._dsa_matrix(g) + self._axial_matrix(g)
            self._dsa3d[g] = p._make_diff_solver(F.tocsr(), symmetric=True)
        return self._dsa3d[g]

    def _neighbour_coupling(self, g, xp):
        """x -> -L_z x, the axial leakage as a source, on the array backend."""
        if self.axial_sp3 is not None:
            if self._neighbour[g] is None or self._neighbour[g][0] is not xp:
                self._neighbour[g] = (xp, xp.asarray(self._cols))
            cols, sp3 = self._neighbour[g][1], self.axial_sp3

            def couple(x):
                out = xp.zeros_like(x)
                out[cols] = -sp3.leakage(x[cols], sel=g)
                return out
            return couple
        drift = self._drift_cur[g]
        if (self._neighbour[g] is None or self._neighbour[g][0] is not xp
                or self._neighbour[g][1] is not drift):
            # nodal axial solver: the FD operator with the drift of the last
            # nodal solve (exact at the fixed point), rebuilt when it changes
            A = -self._axial_matrix(g, drift)
            if xp is not np:
                import cupyx.scipy.sparse as csp
                A = csp.csr_matrix(A)
            self._neighbour[g] = (xp, drift, A)
        A = self._neighbour[g][2]
        return lambda x: A @ x

    def radial_leakage(self, J6):
        """Net radial outflow per unit volume of every stacked cell, from the
        face currents ``J6`` of a current-accumulating sweep (one array per
        face family; the radial terms of the CMFD operator reproduce them)."""
        from .backend import asnumpy
        out = np.zeros(self.planar.N)
        for (src, src_act, Lv), J in zip(self._radial_families, J6):
            np.add.at(out, src, Lv * asnumpy(J)[src_act])
        return out

    def _nodal_drifts(self, fluxes, currents, k):
        """Nodal axial solve for the transport fluxes ``fluxes`` (G stacked
        host arrays) and radial currents ``currents`` (G lists of face-family
        arrays) at eigenvalue ``k``: per group the axial drift bands with
        which the FD diffusion operator reproduces the nodal currents for the
        nodal node averages (MPACT's axial D-hat). Fitting the drift to the
        nodal averages rather than to the transport flux keeps each
        (current, flux) pair consistent: on 1D columns that converged in 12
        CMFD-nodal iterations where the transport-flux fit took 111 or
        diverged (5 and 2.5 cm nodes)."""
        from .axial_nodal import drift_bands
        cols = self._cols
        phi = np.stack([np.asarray(f)[cols] for f in fluxes])
        tl = np.stack([self.radial_leakage(J6)[cols] for J6 in currents])
        nod = self.axial_nodal
        from .backend import asnumpy
        J = asnumpy(nod.currents(phi, k, tl, self.nodal_sweeps,
                                 tl_shape=self.nodal_transverse))
        avg = asnumpy(nod.average)
        self._last_nodal = (J, avg)            # for a coarse-mesh CMFD
        Jfd = self.axial.currents(avg)
        cond = self.axial.face_conductance
        return [drift_bands(J[g], Jfd[g], avg[g], self.axial.widths,
                            cond[g] if self.axial_drift_positive else None)
                for g in range(self.G)]

    def _cmfd_solver(self, A):
        """CMFD group solve that returns exact zeros off the active cells (the
        stacked LU leaves round-off there, which the shared power iteration
        would read as a negative flux)."""
        solve = self.planar._make_cmfd_solver(A)
        act = self.planar._act_flat
        if self.planar.xp is not np:
            act = self.planar.xp.asarray(act)
        return lambda b: solve(b) * act

    def _cmfd_eigen(self, facs, nsf, chi, scat, phi0, k0, tol):
        """Inexact CMFD eigensolve: ``_cmfd_power``'s Anderson-accelerated power
        iteration, stopped when the fission-source change falls below ``tol``
        (and dk below tol/10) instead of 1e-9. The outer iteration passes a
        tolerance tied to its own residual, so early outers do not converge a
        CMFD built on unconverged drift coefficients, and the last ones are
        tight: the fixed point is unchanged. Returns (phi, k, ok, iterations);
        ok=False on breakdown or a negative flux, as ``_cmfd_power``."""
        from .backend import asnumpy
        xp = self.planar.xp
        G = len(facs)
        phi = [xp.asarray(np.asarray(x, float).ravel()) for x in phi0]
        nsf = [xp.asarray(x) for x in nsf]
        chi = [xp.asarray(x) for x in chi]
        scat = [[None if c is None else xp.asarray(c) for c in row] for row in scat]
        fiss = sum(nsf[g] * phi[g] for g in range(G))
        total0 = float(fiss.sum())
        if not np.isfinite(total0) or total0 <= 0.0:
            return phi0, k0, False, 0
        k, tn, hist, prev_err, it = k0, total0, [], np.inf, 0
        for it in range(1, 501):
            fiss_in = fiss
            fs = fiss / k
            new = [None] * G
            for g in range(G):
                q = chi[g] * fs
                for gf in range(G):
                    if gf != g and scat[gf][g] is not None:
                        q = q + scat[gf][g] * (phi[gf] if new[gf] is None else new[gf])
                try:
                    new[g] = facs[g](q)
                except RuntimeError:
                    # an iterative group solve ("mg": BiCGStab) that does not
                    # converge on this operator: reject the step like a
                    # breakdown. C5G7 full core, one cell per pin: diamond
                    # differencing leaves negative fluxes in the vacuum
                    # corners, the drift there is unbounded and BiCGStab
                    # diverged (residual 1.7e4), ending the whole solve.
                    self.cmfd_group_solve_failures += 1
                    return phi0, k0, False, it
            fiss_new = sum(nsf[g] * new[g] for g in range(G))
            tn = float(fiss_new.sum())
            if not np.isfinite(tn) or tn <= 0.0:
                return phi0, k0, False, it
            k_new = k * tn / float(fiss.sum())
            dk = abs(k_new - k)
            raw = fiss_new * (total0 / tn)
            rel = (float(xp.max(xp.abs(raw - fiss_in)))
                   / max(float(xp.max(xp.abs(fiss_in))), 1e-30))
            phi, k = new, k_new
            if dk < 0.1 * tol and rel < tol:
                break
            if rel > 1.1 * prev_err:
                hist = []
            hist.append((fiss_in, raw))
            if len(hist) > 6:
                hist.pop(0)
            fiss = _anderson(hist, xp)
            fiss = fiss * (total0 / float(fiss.sum()))
            prev_err = rel
        phi = [x * (total0 / tn) for x in phi]
        if not all(bool(xp.isfinite(x).all()) for x in phi) or \
                min(float(x.min()) for x in phi) < 0.0:
            return phi0, k0, False, it
        self.cmfd_iterations += it
        return [asnumpy(x) for x in phi], float(k), True, it

    def _device_cmfd(self):
        """The :class:`~garnet._cmfd_2d1d.StackedCMFD` (Wielandt eigensolve,
        backend assembly), built on first use."""
        if self._stacked_cmfd is None:
            from ._cmfd_2d1d import StackedCMFD
            p, G = self.planar, self.G
            self._stacked_cmfd = StackedCMFD(
                p, [self._axial_matrix(g) for g in range(G)],
                [p.nsf[g].reshape(-1) for g in range(G)],
                [p.chi[g].reshape(-1) for g in range(G)],
                [[None if p.scatter[gf][g] is None else p.scatter[gf][g].reshape(-1)
                  for g in range(G)] for gf in range(G)],
                precond=self.cmfd_precond, families=self._face_families(),
                **self.cmfd_options)
        return self._stacked_cmfd

    def _diffusion_start(self):
        """3D diffusion eigenpair used to start the outer iteration (on the
        coarse CMFD mesh when ``cmfd_coarsening`` > 1, prolonged flat):
        the CMFD operator with no drift -- radial interior faces carry the
        flat-flux current zero, radial vacuum faces the Marshak current
        phi / (2 + d / D) with d the centroid-to-edge distance and
        D = 1/(3 Sigma_t), axial faces the diffusion operator. A flat start
        would hand the first sweeps the huge axial leakage of a flat flux at
        a vacuum end, i.e. strongly negative sources and drift coefficients
        fitted to negative fluxes."""
        if self._coarse is not None:
            return self._coarse.start()
        p = self.planar
        G, N = self.G, p.N
        ones = np.where(p._act_flat, 1.0, 0.0)
        if self.cmfd_eigen == "wielandt":
            c = self._device_cmfd()
            mats = [c.matrix(g, ones, c.marshak_currents(g)) for g in range(G)]
            phi, k, ok, _ = c.eigensolve(mats, [ones] * G, 1.0, 1e-4, self.cmfd_shift)
            if not ok:
                self.cmfd_retries += 1
                phi, k, ok, _ = c.eigensolve(mats, [ones] * G, 1.0, 1e-4,
                                             10.0 * self.cmfd_shift)
            self.cmfd_iterations += c.iterations["shifted"] if ok else 0
            return (phi, k) if ok else ([ones.copy() for _ in range(G)], 1.0)
        d = p.h / (2.0 * np.sqrt(3.0))
        facs = []
        for g in range(G):
            D = 1.0 / (3.0 * np.maximum(p.st[g], 1e-12))      # (rows, nc, 2)
            J6 = np.zeros((6, p.nr, p.nc))
            for kk, (t, _tn, _nic, _njc, nbr_act, src_act, _n) in enumerate(p._nbr_maps):
                bnd = src_act & ~nbr_act
                J6[kk][bnd] = 1.0 / (2.0 + d / D[:, :, t][bnd])
            facs.append(self._cmfd_solver(p._cmfd_matrix(g, ones, J6)
                                          + self._axial_matrix(g)))
        nsf = [p.nsf[g].reshape(-1) for g in range(G)]
        chi = [p.chi[g].reshape(-1) for g in range(G)]
        scat = [[None if p.scatter[gf][g] is None else p.scatter[gf][g].reshape(-1)
                 for g in range(G)] for gf in range(G)]
        phi, k, ok, _ = self._cmfd_eigen(facs, nsf, chi, scat, [ones] * G, 1.0, 1e-4)
        if not ok:
            return [ones.copy() for _ in range(G)], 1.0
        return [np.asarray(x) for x in phi], float(k)

    def _assemble_cmfd(self, g, ps, J6, drift):
        """Group-g CMFD operator (Wielandt: backend matrix; power: group
        solver) for the transport flux ``ps``, radial currents ``J6`` and
        axial drift bands ``drift`` (None: none)."""
        if self._coarse is not None:
            return None                         # the coarse CMFD assembles its own
        if self.cmfd_eigen == "wielandt":
            return self._device_cmfd().matrix(
                g, ps, J6, axial=None if drift is None
                else self._axial_matrix(g, drift).data)
        p = self.planar
        return self._cmfd_solver(p._cmfd_matrix(g, ps, J6) + self._axial_matrix(g, drift))

    def _cmfd_step(self, facs, phi_h, k, tol_c, cmfd_inputs, nsf, chi, scat):
        """One CMFD eigensolve with the Wielandt recovery chain (larger
        shift, BiCGStab group solves, host power iteration). Returns
        (phi, k, ok)."""
        if self._coarse is not None:
            while True:
                undefined = self.cmfd_undefined_drift
                out = self._coarse.update(phi_h, cmfd_inputs, k, tol_c, self.cmfd_shift)
                if (out[2] or self.cmfd_undefined_drift == undefined
                        or not self._enlarge_blocks()):
                    return out
        p, G = self.planar, self.G
        if self.cmfd_eigen == "wielandt":
            c = self._device_cmfd()
            if not c.drift_defined():
                # flux sums <= 0 on some face (negative diamond-difference
                # fluxes): no consistent CMFD operator, and the recovery chain
                # below would only repeat the failure (job 464846: 2 min an
                # outer on C5G7). Blocks of cells average the fluxes out; without
                # them reject the step, the outer goes on unaccelerated.
                self.cmfd_undefined_drift += 1
                if self._enlarge_blocks():
                    return self._cmfd_step(facs, phi_h, k, tol_c, cmfd_inputs, nsf, chi, scat)
                return phi_h, k, False
            before = c.iterations["shifted"]
            phi_c, k_c, ok, _ = c.eigensolve(facs, phi_h, k, tol_c, self.cmfd_shift)
            if not ok:
                # a small shift can land below the CMFD eigenvalue when the
                # outer's k lags it (early outers): the shifted operator is
                # then indefinite. Retry once with a 10 times larger shift.
                self.cmfd_retries += 1
                phi_c, k_c, ok, _ = c.eigensolve(facs, phi_h, k, tol_c,
                                                 10.0 * self.cmfd_shift)
            if not ok and c.group_solve == "vcycle":
                # one V-cycle of the no-drift AMG is too weak against
                # strong drift terms (Takeda model 1 at 5 cm layers: the
                # shifted FGMRES stalls, the eigenpair comes back
                # inconsistent): from now on BiCGStab group solves on the
                # actual matrices, V-cycle preconditioned
                c.group_solve = "bicgstab"
                self.cmfd_group_solve_switches += 1
                phi_c, k_c, ok, _ = c.eigensolve(facs, phi_h, k, tol_c, self.cmfd_shift)
            self.cmfd_iterations += c.iterations["shifted"] - before
            if not ok:
                # still no consistent eigenpair: this outer's CMFD by the
                # power iteration on exact group solves (same operator)
                self.cmfd_fallbacks += 1
                hfacs = [self._cmfd_solver(p._cmfd_matrix(g, *cmfd_inputs[g][:2])
                                           + self._axial_matrix(g, cmfd_inputs[g][2]))
                         for g in range(G)]
                phi_c, k_c, ok, _ = self._cmfd_eigen(hfacs, nsf, chi, scat, phi_h, k,
                                                     tol_c)
        else:
            phi_c, k_c, ok, _ = self._cmfd_eigen(facs, nsf, chi, scat, phi_h, k, tol_c)
        return phi_c, k_c, ok

    # ---- eigenvalue iteration -----------------------------------------------
    def solve(self, tol_k: float = 1e-7, tol_source: float = 1e-6,
              max_outer: int = 500, verbose: bool = False,
              relaxation: float = 1.0) -> TriSN2D1DResult:
        """CMFD-accelerated outer iteration (see the class docstring).

        ``relaxation`` (0 < w <= 1) under-relaxes the flux from which the
        planes' axial leakage is evaluated: phi_L <- phi_L + w (phi - phi_L).
        It changes the path, not the fixed point."""
        if not 0.0 < relaxation <= 1.0:
            raise ValueError("relaxation must be in (0, 1]")
        drift = getattr(self, "delayed_drift", None)
        self.last_drift_spectrum = None
        if drift is None:
            return self._solve(tol_k, tol_source, max_outer, verbose, relaxation)
        if self.planar._aniso:
            raise Unsupported("precursor drift in the 2D/1D eigenproblem: "
                              "isotropic scattering only")
        # Moving fuel (garnet.precursor_drift): the delayed emission of the
        # drifting precursors rides in a per-cell fission spectrum,
        #     chi_eff = chi + D(F) / F,   D(F) = sum_i chi_d,i (lambda_i C_i(F) - beta_i F),
        # refreshed from every outer's fission source F: the transport sweeps,
        # the CMFD (fine, coarse or device) and the nodal closure all see it,
        # and at the fixed point chi_eff F = chi F + D(F) exactly. Restored on
        # exit (the transient's own fields keep the material chi).
        self._chi_drift = drift
        saved = self._chi_state()
        try:
            result = self._solve(tol_k, tol_source, max_outer, verbose, relaxation)
            #: the converged chi_eff (planar layout, host): the transient's
            #: nodal refit takes it, so its t = 0 refit is this solve's
            self.last_drift_spectrum = np.array(self.planar.chi, dtype=float, copy=True)
            return result
        finally:
            self._set_chi(saved)
            self._chi_drift = None

    def _chi_state(self):
        p = self.planar
        stacked = self._stacked_cmfd
        coarse_dev = getattr(self._coarse, "_devdata", None) if self._coarse is not None else None
        return dict(planar=p.chi,
                    stacked=None if stacked is None else list(stacked.chi),
                    coarse=None if coarse_dev is None else list(coarse_dev["chi"]),
                    nodal=None if self.axial_nodal is None else self.axial_nodal.chi)

    def _set_chi(self, state):
        self.planar.chi = state["planar"]
        stacked = self._stacked_cmfd
        if stacked is not None:
            # built during the solve (from chi_eff): the material chi again
            stacked.chi = (list(state["stacked"]) if state["stacked"] is not None else
                           [stacked.xp.asarray(np.asarray(state["planar"][g]).reshape(-1))
                            for g in range(self.G)])
        dev = getattr(self._coarse, "_devdata", None) if self._coarse is not None else None
        if dev is not None:
            if state["coarse"] is not None:
                dev["chi"] = list(state["coarse"])
            else:
                self._coarse._devdata = None           # rebuilt from planar.chi
        if self.axial_nodal is not None:
            self.axial_nodal.chi = state["nodal"]

    def _drift_spectrum(self, chi_material, fs):
        """chi_eff (host, the planar layout) for the fission source fs (flat)."""
        from .backend import asnumpy
        extra = self._chi_drift(fs)
        out = np.array(chi_material, dtype=float, copy=True)
        positive = fs > 0.0
        for g in range(self.G):
            if not np.ndim(extra[g]):
                continue
            e = np.asarray(asnumpy(extra[g]), dtype=float).reshape(-1)
            stray = ~positive & (np.abs(e) > 0.0)
            if np.any(stray):
                raise ValueError("precursor drift in the 2D/1D eigenproblem: precursors "
                                 "reach cells without fission (the drift's emission rides "
                                 "in the fission spectrum)")
            ratio = np.divide(e, fs, out=np.zeros_like(e), where=positive)
            out[g] = out[g] + ratio.reshape(out[g].shape)
        return out

    def _apply_spectrum(self, chi_eff, base):
        """Install chi_eff in every consumer of the fission spectrum."""
        p = self.planar
        p.chi = chi_eff
        xp_stacked = None if self._stacked_cmfd is None else self._stacked_cmfd.xp
        if self._stacked_cmfd is not None:
            self._stacked_cmfd.chi = [xp_stacked.asarray(chi_eff[g].reshape(-1))
                                      for g in range(self.G)]
        dev = getattr(self._coarse, "_devdata", None) if self._coarse is not None else None
        if dev is not None:
            fxp = self._coarse.fxp
            dev["chi"] = [fxp.asarray(chi_eff[g].reshape(-1)) for g in range(self.G)]
        if self.axial_nodal is not None:
            cols = self._cols
            nod = self.axial_nodal
            nod.chi = nod.xp.asarray(np.stack([chi_eff[g].reshape(-1)[cols]
                                               for g in range(self.G)]))
        return [chi_eff[g].reshape(-1) for g in range(self.G)]

    def _corner_current_sweeps(self, fission, chi, scat, leak, single):
        """One planar sweep per group with the source of every corner, for the
        CMFD: per group the cell flux, the radial face currents and the cells
        whose source is negative. The corner state becomes that of the sweeps,
        group by group with ``single`` (``inner="sweep"``), else at the end."""
        from .backend import asnumpy
        p = self.planar
        out, cphi, cmom = [], list(p._cphi), list(p._cmom or [])
        for g in range(self.G):
            for _ in range(self.inner_sweeps if single else 1):
                q = (p._corner_external(g, fission, chi, scat)
                     + p._cfield(p.ss_self[g]) * p._cphi[g])
                if leak[g] is None:
                    q = q + self._corner_couple(g)(p._cphi[g])
                else:
                    q = q + leak[g]
                S = p._corner_moment_source(g, exclude_self=False) if p._aniso else None
                phi, mom, psi = p._corner_sweep(g, q, S)
                if single:
                    p._cphi[g] = phi
                    if p._aniso:
                        p._cmom[g] = mom
            cphi[g] = phi
            if p._aniso:
                cmom[g] = mom
            J6 = (p._currents_from_psi_dev(psi.reshape(-1)) if p.engine == "levels"
                  else p._currents_from_psi(g, psi.reshape(-1)))
            out.append((asnumpy(p._corner_mean(phi)), J6, asnumpy(p._corner_mean(q)) < 0.0))
        p._cphi = cphi
        if p._aniso:
            p._cmom = cmom
        return out

    # garnet._eigen_driver in place of the loop of ``_solve``: the same iterates
    # to rounding. Private and temporary, until every method has moved.
    _shared_eigen_driver = False

    def _solve_shared(self, tol_k, tol_source, max_outer, verbose, relaxation):
        t0, p = time.perf_counter(), self.planar
        sweeps0 = p._sweep_count
        if self.cmfd_blocks != self.cmfd_coarsening:      # a former solve enlarged them
            self._coarse, self.cmfd_blocks = self._coarse_first, self.cmfd_coarsening
        phi, k = self._diffusion_start()
        t1 = time.perf_counter()
        engine = _LayeredEngine(self, phi, relaxation, tol_source)
        engine.timing["diffusion_start"] = t1 - t0
        out = EigenDriver(
            engine, np,
            tolerance=InnerTolerance(share=p.CORNER_SHARE if engine.corner else 0.05,
                                     floor=max(0.01 * tol_k, 1e-10), with_k=True),
            stopping=StoppingTest(tol_k, tol_source,
                                  inner_limit=np.nextafter(max(1e-8, tol_k), 0.0)),
            mixing=SourceAnderson(1, np),
            max_outer=max_outer, verbose=verbose).solve(engine.source(), k)
        self.last_moments = ([self.from_stacked(m) for m in engine.mom]
                             if engine.aniso else None)
        return TriSN2D1DResult(
            k_eff=float(out.k), flux=np.stack([self.from_stacked(x) for x in engine.phi]),
            converged=out.converged, outer_iterations=out.outers,
            k_history=[float(x) for x in out.k_history], n_sweeps=p._sweep_count - sweeps0,
            solve_seconds=time.perf_counter() - t0, transport_residual=float(engine.residual),
            negative_source_cells=engine.negative, cmfd_failures=engine.failures,
            n_ordinates=p.M, timings=engine.timing)

    def _solve(self, tol_k, tol_source, max_outer, verbose, relaxation):
        if self._shared_eigen_driver:
            return self._solve_shared(tol_k, tol_source, max_outer, verbose, relaxation)
        t0 = time.perf_counter()
        p = self.planar
        G, N = self.G, p.N
        act = p._act_flat
        sweeps0 = p._sweep_count
        timing = dict(planes=0.0, current_sweeps=0.0, cmfd_assembly=0.0,
                      cmfd_power=0.0, axial_leakage=0.0, nodal=0.0)
        ts = time.perf_counter()
        if self.cmfd_blocks != self.cmfd_coarsening:      # a former solve enlarged them
            self._coarse, self.cmfd_blocks = self._coarse_first, self.cmfd_coarsening
        phi, k = self._diffusion_start()
        timing["diffusion_start"] = time.perf_counter() - ts
        nsf = [p.nsf[g].reshape(-1) for g in range(G)]
        chi = [p.chi[g].reshape(-1) for g in range(G)]
        ss = [p.ss_self[g].reshape(-1) for g in range(G)]
        scat = [[None if p.scatter[gf][g] is None else p.scatter[gf][g].reshape(-1)
                 for g in range(G)] for gf in range(G)]
        corner = getattr(p, "_corner", False)
        aniso = p._aniso and not corner          # the corner form holds its moments
        if corner:
            p._corner_start(phi)
        # the shape inside a triangle is left to the outers: mixed, as in 2-D
        mixer, share = (p._corner_mixer(nsf), p.CORNER_SHARE) if corner else (None, 0.05)
        if aniso:
            mom = [np.zeros((len(p._mom_l), N)) for _ in range(G)]
        fiss = sum(nsf[g] * phi[g] for g in range(G))
        total = fiss.sum()
        prev_rel = 1.0
        k_hist = []
        converged = False
        failures = 0
        residual = np.inf
        rel_rejected = None              # rel of the last outer if its CMFD was rejected
        negative = 0
        outer = 0
        w_drift = (1.0 if self.axial_drift_relaxation == "auto"
                   else float(self.axial_drift_relaxation))
        n_alt = 0
        chi_material = None if self._chi_drift is None else np.asarray(p.chi, dtype=float)
        for outer in range(1, max_outer + 1):
            fs = fiss / k
            if chi_material is not None:
                chi = self._apply_spectrum(self._drift_spectrum(chi_material, fs), chi_material)
                if corner:
                    p._cfield_cache.clear()            # holds the former spectrum
            tol = min(1e-3, max(share * prev_rel, 0.01 * tol_k, 1e-10))
            ta = time.perf_counter()
            phi_L = [x.copy() for x in phi] if outer == 1 else [
                a + relaxation * (b - a) for a, b in zip(phi_L, phi)]
            if self.axial_coupling == "implicit" or corner:
                # the whole axial operator acts inside the within-group solve
                leak = np.zeros((G, N))
            else:
                leak = self.axial_leakage(phi_L)
            timing["axial_leakage"] += time.perf_counter() - ta
            phi_new = [None] * G
            mom_new = [None] * G
            q_used = [None] * G
            tg = time.perf_counter()
            single = self.inner == "sweep"
            if corner:
                corner_in = list(p._cphi)
                corner_fs = p._corner_fission(fs, nsf)
                corner_leak = [None] * G
                if self.axial_coupling == "lagged":
                    corner_L = corner_in if outer == 1 else [
                        a + relaxation * (b - a) for a, b in zip(corner_L, corner_in)]
                    corner_leak = [self._corner_couple(g)(corner_L[g]) for g in range(G)]
            for g in range(G if not single else 0):
                if corner:
                    if self.inner == "krylov":
                        q = p._corner_external(g, corner_fs, chi, scat)
                        phi_new[g] = self._solve_group_krylov_corner(
                            g, q if corner_leak[g] is None else q + corner_leak[g], tol)
                    else:
                        phi_new[g] = p._solve_group_corner(g, corner_fs, chi, scat, tol,
                                                           extra=corner_leak[g])
                    continue
                q = chi[g] * fs - leak[g]
                for gf in range(G):
                    if gf != g and scat[gf][g] is not None:
                        src = phi[gf] if phi_new[gf] is None else phi_new[gf]
                        q = q + scat[gf][g] * src
                if aniso:
                    latest = [mom[gf] if mom_new[gf] is None else mom_new[gf]
                              for gf in range(G)]
                    S_ext = p._moment_source(g, latest, exclude_self=True)
                    if self.inner == "krylov":
                        phi_new[g], mom_new[g] = self._solve_group_krylov(
                            g, q, S_ext, phi[g], mom[g], tol)
                    else:
                        phi_new[g], mom_new[g] = p._solve_group_aniso(
                            g, q, S_ext, phi[g], mom[g], tol)
                elif self.inner == "krylov":
                    phi_new[g], _ = self._solve_group_krylov(g, q, None, phi[g], None, tol)
                else:
                    phi_new[g] = p._solve_group(g, q, phi[g], tol)
            p._sync()
            timing["planes"] += time.perf_counter() - tg
            # consistent (flux, radial current) pairs from the converged
            # within-group sources, then the 3D CMFD eigenproblem.
            # inner="sweep": these sweeps ARE the transport update, from the
            # current flux (CMFD flux of the last outer), groups Gauss-Seidel:
            # phi_new[gf] holds the swept flux of the groups already done
            if single:
                phi_new = [x for x in phi]
                if aniso:
                    mom_new = [x for x in mom]
            phi_h, facs = [None] * G, [None] * G
            cmfd_inputs = [None] * G
            negative_mask = np.zeros(N, bool)
            if corner:
                swept = self._corner_current_sweeps(corner_fs, chi, scat, corner_leak, single)
                for g, (ps, J6, low) in enumerate(swept):
                    negative_mask |= act & low
                    cmfd_inputs[g], phi_h[g] = (ps, J6, None), ps
                    if single:
                        phi_new[g] = ps
            for g in range(G) if not corner else ():
                for rep in range(self.inner_sweeps if single else 1):
                    q = chi[g] * fs - leak[g]
                    for gf in range(G):
                        if gf != g and scat[gf][g] is not None:
                            q = q + scat[gf][g] * phi_new[gf]
                    src = ss[g] * phi_new[g] + q
                    if self.axial_coupling == "implicit":
                        src = src + self._neighbour_coupling(g, np)(phi_new[g])
                    negative_mask |= act & (src < 0.0)
                    tc = time.perf_counter()
                    if aniso:
                        ang = p._expand(p._moment_source(g, mom_new, exclude_self=False))
                        ps, J6, mo = p._sweep_currents_aniso(g, src, ang)
                    else:
                        ps, J6 = p._sweep_currents(g, src)
                    ps = np.asarray(ps)
                    timing["current_sweeps"] += time.perf_counter() - tc
                    if single:
                        phi_new[g] = ps
                        if aniso:
                            mom_new[g] = np.asarray(mo)
                cmfd_inputs[g] = (ps, J6, None)
                phi_h[g] = ps
            if self.axial_nodal is not None:
                tn = time.perf_counter()
                nodal_drift = self._nodal_drifts(phi_h, [c[1] for c in cmfd_inputs], k)
                timing["nodal"] += time.perf_counter() - tn
            for g in range(G):
                ps, J6, _ = cmfd_inputs[g]
                td = time.perf_counter()
                drift = (nodal_drift[g] if self.axial_nodal is not None
                         else self._axial_drift(g, ps))
                if drift is not None:
                    # under-relaxed drift (same fixed point): the drift fit
                    # oscillates with period 2 on optically thick layers and,
                    # nodal, in void columns (near-singular column problems)
                    prev = self._drift_prev[g]
                    if prev is not None and w_drift < 1.0:
                        drift = tuple(a + w_drift * (b - a) for a, b in zip(prev, drift))
                    self._drift_prev[g] = drift
                cmfd_inputs[g] = (ps, J6, drift)
                if self.axial_nodal is not None:
                    self._drift_cur[g] = drift     # next outer's Krylov operator
                facs[g] = self._assemble_cmfd(g, ps, J6, drift)
                timing["cmfd_assembly"] += time.perf_counter() - td
            negative = int(negative_mask.sum())
            tp = time.perf_counter()
            # CMFD tolerance tied to the outer residual (inexact CMFD)
            tol_c = min(1e-4, max(1e-10, 0.01 * min(prev_rel, residual)))
            self._coarse_drift_w = w_drift          # the coarse CMFD relaxes its own drift
            phi_c, k_c, ok = self._cmfd_step(facs, phi_h, k, tol_c, cmfd_inputs,
                                             nsf, chi, scat)
            self._coarse_drift_w = None             # extra nodal passes: unrelaxed
            if ok and self.axial_nodal is not None and self.nodal_updates > 1:
                # CMFD-nodal passes on this outer's radial currents: the nodal
                # solve driven by the CMFD flux and k, its drift, the CMFD again
                from .backend import asnumpy
                Js = [ci[1] for ci in cmfd_inputs]
                phi_c = [asnumpy(x) for x in phi_c]
                for _ in range(self.nodal_updates - 1):
                    tn = time.perf_counter()
                    nodal_drift = self._nodal_drifts(phi_c, Js, k_c)
                    timing["nodal"] += time.perf_counter() - tn
                    td = time.perf_counter()
                    for g in range(G):
                        ps, J6, _ = cmfd_inputs[g]
                        cmfd_inputs[g] = (ps, J6, nodal_drift[g])
                        self._drift_cur[g] = nodal_drift[g]
                        facs[g] = self._assemble_cmfd(g, ps, J6, nodal_drift[g])
                    timing["cmfd_assembly"] += time.perf_counter() - td
                    phi_n, k_n, ok_n = self._cmfd_step(facs, phi_c, k_c, tol_c, cmfd_inputs,
                                                       nsf, chi, scat)
                    if not ok_n:
                        break
                    phi_c, k_c = phi_n, k_n
            timing["cmfd_power"] += time.perf_counter() - tp
            if ok:
                phi_c = [np.asarray(x) for x in phi_c]
                residual = max(
                    float(np.max(np.abs(phi_h[g] - phi_c[g])))
                    / max(float(np.max(np.abs(phi_c[g]))), 1e-300) for g in range(G))
                if aniso:
                    for g in range(G):
                        ratio = np.divide(phi_c[g], phi_h[g], out=np.ones(N),
                                          where=np.abs(phi_h[g]) > 1e-300)
                        mom_new[g] = mom_new[g] * ratio[None, :]
                phi_new = phi_c
                fiss_new = sum(nsf[g] * phi_new[g] for g in range(G))
                k_new = k_c
            else:
                # keep the transport iterate; plain power update
                failures += 1
                fiss_new = sum(nsf[g] * phi_new[g] for g in range(G))
                k_new = k * fiss_new.sum() / total
                residual = np.inf
            dk = abs(k_new - k)
            rel = max(float(np.max(np.abs(phi_new[g] - phi[g])))
                      / max(float(np.max(np.abs(phi_new[g]))), 1e-30) for g in range(G))
            if corner:
                p._corner_follow(phi_new)
                rel = max(rel, max(float(p._cxp.max(p._cxp.abs(a - b)))
                                   / max(float(p._cxp.max(p._cxp.abs(a))), 1e-30)
                                   for a, b in zip(p._cphi, corner_in)))
            phi, k = phi_new, k_new
            if aniso:
                mom = mom_new
            fiss, total = fiss_new, fiss_new.sum()
            k_hist.append(float(k))
            if (self.axial_drift_relaxation == "auto" and w_drift == 1.0
                    and len(k_hist) >= 3):
                d1, d0 = k_hist[-1] - k_hist[-2], k_hist[-2] - k_hist[-3]
                alternating = d1 * d0 < 0.0 and abs(d1) > 1.0 / 3.0 * abs(d0)
                n_alt = n_alt + 1 if alternating else 0
                if n_alt >= 2:
                    # Takeda void channel, nodal SP5: no convergence unrelaxed
                    # (k 163 pcm off after 60 outers), 14 outers at 0.65; the
                    # rodded core never triggers it (10 outers either way)
                    w_drift = 0.65
                    self.drift_relaxation_switches += 1
            if verbose:
                print(f"  outer {outer:3d}  k = {k:.8f}  dk = {dk:.2e}  rel = {rel:.2e}"
                      f"  transport-CMFD = {residual:.2e}  neg = {negative}", flush=True)
            # unaccelerated steps (CMFD rejected) converge on their own: two in
            # a row, the change between them contracting by rho, and the error
            # left by a power iteration contracting at rho, rel rho / (1 - rho),
            # below tol_source. Without this a CMFD rejected on every outer
            # (C5G7 full core, one cell per pin, 2026-12-02) ran to max_outer
            # with rel = 0.
            rho = rel / rel_rejected if not ok and rel_rejected else np.inf
            unaccelerated_converged = rho < 1.0 and rel * rho / (1.0 - rho) < tol_source
            rel_rejected = None if ok else rel
            if (dk < tol_k and rel < tol_source and tol < max(1e-8, tol_k)
                    and ((ok and residual < tol_source) or unaccelerated_converged)):
                converged = True
                break
            if mixer is not None and not ok:
                mixer.reset()
            elif mixer is not None and outer < max_outer:     # never return a mixed flux
                phi = p._corner_mix(mixer, corner_in, rel)
                fiss = sum(nsf[g] * phi[g] for g in range(G))
                total = fiss.sum()
            prev_rel = max(rel, dk)
        flux = np.stack([self.from_stacked(phi[g]) for g in range(G)])
        self.last_moments = ([self.from_stacked(m) for m in mom] if aniso else None)
        return TriSN2D1DResult(
            k_eff=float(k), flux=flux, converged=converged, outer_iterations=outer,
            k_history=k_hist, n_sweeps=p._sweep_count - sweeps0,
            solve_seconds=time.perf_counter() - t0, transport_residual=float(residual),
            negative_source_cells=negative, cmfd_failures=failures,
            n_ordinates=p.M, timings=timing)
