"""CPU planar S_N / axial diffusion prototype.

One axial column is retained for every active radial triangle. Existing S_N
sweeps provide radial transport; ``AxialDiffusionOperator`` supplies axial
currents with the existing diffusion boundary laws. ``solve`` handles a
prescribed source; ``solve_eigenvalue`` adds fission power iteration around it.

The default Krylov method solves ``phi - T(S phi - Lz phi) = T q``. Here T is
the plane streaming/collision inverse, S includes all scattering, and Lz is
the axial diffusion leakage operator. This eliminates the angular unknowns
without approximating the intended coupled equations. A relaxed plane/column
Picard iteration is also available for comparison. Both paths return actual
balance and flux-consistency residuals, independently of iteration histories.
"""

from __future__ import annotations

from dataclasses import dataclass
import time

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import LinearOperator, gmres

from ._sn_plane import _PlanarFixedSource
from .axial_diffusion import AxialDiffusionOperator
from .materials import Material
from .solver import Fields
from .tri import TriGrid
from .sn import _anderson, _cmfd_power
from .tri_sn import TriSNTransportSolver


@dataclass
class SN2D1DResult:
    """Owned fields from a fixed-source solve; scalar fields use ``(G, *grid.shape)``.

    ``radial_currents`` has shape ``(G, 3, nr, nc, 2, nz)`` (outward from
    each cell); ``axial_currents`` uses ``(G, nr, nc, 2, nz+1)`` (positive z).
    ``residual_history`` holds preconditioned Krylov residual norms, or Picard
    relative flux updates; the final three physical residuals govern success.
    """

    flux: np.ndarray
    radial_flux: np.ndarray
    axial_flux: np.ndarray
    radial_currents: np.ndarray
    axial_currents: np.ndarray
    radial_leakage: np.ndarray
    axial_leakage: np.ndarray
    balance_defect: np.ndarray
    converged: bool
    reason: str
    iterations: int
    n_sweeps: int
    n_axial_solves: int
    solve_seconds: float
    transport_residual: float
    balance_residual: float
    flux_disagreement: float
    negative_effective_sources: int
    minimum_effective_source: float
    residual_history: list[float]
    leakage_change_history: list[float]


@dataclass
class SN2D1DEigenResult(SN2D1DResult):
    """Eigenvalue result, with volume-integrated fission production equal to one.

    Inherited flux/current fields refer to the returned flux's own fission
    source, including when the outer iteration fails. ``iterations`` totals
    fixed-source iterations; ``outer_iterations`` counts accepted power updates.
    Histories contain one entry per accepted outer update. The inherited
    ``residual_history`` concatenates the inner fixed-source histories.
    """

    k_eff: float
    fission_source: np.ndarray
    outer_iterations: int
    k_history: list[float]
    k_change_history: list[float]
    source_change_history: list[float]
    flux_change_history: list[float]
    inner_iteration_history: list[int]


class SN2D1DSolver:
    """Transport on uniform triangular-prism extrusions, CPU only.

    ``active`` may be a radial mask or a full prism mask constant in z.
    Radial ``vacuum`` and CPU-LU ``periodic`` boundaries follow ``tri_sn``.
    ``axial_bc`` uses diffusion face specifications, independently at each end.
    Each reflective column needs positive removal somewhere for its axial
    solve. Material fields are frozen at construction; rebuild after changes.

    ``engine='levels'`` exercises existing CPU levels kernels, without adding
    GPU support or batching. Identical material planes share one transport
    instance. This experimental API is imported from ``garnet.sn_2d1d``.
    """

    def __init__(self, grid: TriGrid, materials, material_map=None, *, active=None,
                 radial_bc="vacuum", axial_bc="vacuum", n_polar=2, n_azi=8,
                 scheme="step", engine="lu", acceleration="dsa-gmres",
                 max_inner=800, mix_material=None, mix_weight=None):
        if not isinstance(grid, TriGrid) or len(grid.shape) != 4:
            raise ValueError("2D/1D needs an extruded TriGrid with shape (nr, nc, 2, nz)")
        if any(not isinstance(n, (int, np.integer)) or n < 1 for n in grid.shape):
            raise ValueError("grid dimensions must be positive integers")
        if not np.isfinite(grid.side) or not np.isfinite(grid.height):
            raise ValueError("grid dimensions must be finite")
        self.grid = grid
        self.radial_shape = grid.shape[:-1]
        self.nz = grid.nz
        if active is None:
            footprint = np.ones(self.radial_shape, bool)
        else:
            active = np.asarray(active, bool)
            if active.shape == self.radial_shape:
                footprint = active.copy()
            elif active.shape == grid.shape and np.all(active == active[..., :1]):
                footprint = active[..., 0].copy()
            else:
                raise ValueError("active footprint must match the grid and remain constant in z")
        if not footprint.any():
            raise ValueError("2D/1D needs at least one active radial cell")
        self.footprint = footprint
        self.active = np.broadcast_to(footprint[..., None], grid.shape).copy()
        materials = [materials] if isinstance(materials, Material) else list(materials)
        if not materials:
            raise ValueError("at least one material is required")
        material_map = (np.zeros(grid.shape, int) if material_map is None
                        else np.asarray(material_map))
        # Fields validates material IDs, group counts, and the existing blend
        # convention. Passing its maps to planes keeps both methods identical.
        fields = Fields(np, grid, materials, material_map, np.float64,
                        mix_material=mix_material, mix_weight=mix_weight)
        self.G = fields.n_groups
        self.shape = (self.G,) + grid.shape
        self.nu_sigma_f = np.stack(fields.nu_sigma_f)
        self.chi = np.stack(fields.chi)
        self._fission_fields = fields
        self.sigma_t = np.stack(fields.sigma_t)
        removal = np.stack(fields.removal)
        if np.any(removal > self.sigma_t * (1.0 + 1e-12)):
            raise ValueError("transport total must not be smaller than removal")
        self.self_scatter = np.maximum(self.sigma_t - removal, 0.0)
        self.removal = self.sigma_t - self.self_scatter
        self._total_columns = self._pack(self.sigma_t)
        self._self_scatter_columns = self._pack(self.self_scatter)
        self._transfers = [
            (source, target, fields.sigma_s[source][target][footprint].copy())
            for source in range(self.G) for target in range(self.G)
            if source != target and fields.sigma_s[source][target] is not None
        ]
        self.axial = AxialDiffusionOperator(
            1.0 / (3.0 * self._total_columns), self._pack(self.removal), grid.dz, axial_bc)
        # Check singular reflective columns at setup, and cache their factors.
        self.axial.solve(np.zeros(self.axial.shape))
        self.n_axial_solves = 0
        plane_grid = TriGrid(self.radial_shape, grid.side)
        mixed_materials = None if mix_material is None else np.asarray(mix_material)
        mixed_weights = None if mix_weight is None else np.asarray(mix_weight)
        plane_cache = {}
        planes = []
        for layer in range(self.nz):
            plane_map = material_map[..., layer]
            plane_mix = None if mixed_materials is None else mixed_materials[..., layer]
            plane_weight = None if mixed_weights is None else mixed_weights[..., layer]
            key = tuple(None if a is None else a.tobytes()
                        for a in (plane_map, plane_mix, plane_weight))
            if key not in plane_cache:
                transport = TriSNTransportSolver(
                    plane_grid, materials, material_map=plane_map, active=footprint,
                    mix_material=plane_mix, mix_weight=plane_weight,
                    n_polar=n_polar, n_azi=n_azi, bc=radial_bc, scheme=scheme,
                    require_fissile=False, engine=engine, device="cpu",
                    acceleration=acceleration, max_inner=max_inner)
                plane_cache[key] = _PlanarFixedSource(transport)
            planes.append(plane_cache[key])
        self.planes = tuple(planes)
        self._unique_planes = tuple(plane_cache.values())

    def _pack(self, field):
        return np.asarray(field)[:, self.footprint, :].copy()

    def _unpack(self, columns):
        field = np.zeros(self.shape)
        field[:, self.footprint, :] = columns
        return field

    def _field(self, value, name):
        try:
            field = np.broadcast_to(np.asarray(value, float), self.shape)
        except ValueError as error:
            raise ValueError(f"{name} must broadcast to {self.shape}") from error
        if not np.all(np.isfinite(field)):
            raise ValueError(f"{name} must be finite")
        return self._pack(field)

    def _scattering(self, flux, *, include_self=True):
        source = self._self_scatter_columns * flux if include_self else np.zeros_like(flux)
        for source_group, target_group, transfer in self._transfers:
            source[target_group] += transfer * flux[source_group]
        return source

    def _response(self, source):
        field = self._unpack(source)
        flux = np.empty_like(source)
        for layer, plane in enumerate(self.planes):
            for group in range(self.G):
                flux[group, :, layer] = plane.response(
                    group, field[group, ..., layer])[self.footprint]
        return flux

    def _axial_solve(self, source):
        self.n_axial_solves += 1
        return self.axial.solve(source)

    @staticmethod
    def _relative_change(new, old, scale_floor=0.0):
        scale = max(float(np.max(np.abs(new))), float(np.max(np.abs(old))),
                    scale_floor, np.finfo(float).tiny)
        return float(np.max(np.abs(new - old))) / scale

    def _reconstruct(self, flux, source):
        """Fold final currents and check the unmodified hybrid equations."""
        axial_leakage = self.axial.leakage(flux)
        effective_source = source + self._scattering(flux) - axial_leakage
        effective_field = self._unpack(effective_source)
        radial_flux = np.zeros(self.shape)
        radial_leakage = np.zeros(self.shape)
        radial_currents = np.zeros((self.G, 3) + self.grid.shape)
        for layer, plane in enumerate(self.planes):
            for group in range(self.G):
                state = plane.sweep(group, effective_field[group, ..., layer])
                radial_flux[group, ..., layer] = state.flux
                radial_leakage[group, ..., layer] = state.leakage
                radial_currents[group, ..., layer] = state.currents
        radial_columns = self._pack(radial_flux)
        radial_divergence = self._pack(radial_leakage)
        off_group_source = self._scattering(flux, include_self=False)
        axial_flux = self._axial_solve(source + off_group_source - radial_divergence)
        reactions = self._pack(self.removal) * flux
        defect = radial_divergence + axial_leakage + reactions - off_group_source - source
        balance_scale = max(float(np.max(
            np.abs(radial_divergence) + np.abs(axial_leakage) + np.abs(reactions)
            + np.abs(off_group_source) + np.abs(source))), np.finfo(float).tiny)
        currents = np.zeros((self.G,) + self.radial_shape + (self.nz + 1,))
        currents[:, self.footprint, :] = self.axial.currents(flux)
        return dict(
            flux=self._unpack(flux), radial_flux=radial_flux,
            axial_flux=self._unpack(axial_flux), radial_currents=radial_currents,
            axial_currents=currents, radial_leakage=radial_leakage,
            axial_leakage=self._unpack(axial_leakage), balance_defect=self._unpack(defect),
            transport_residual=self._relative_change(flux, radial_columns),
            balance_residual=float(np.max(np.abs(defect))) / balance_scale,
            flux_disagreement=self._relative_change(radial_columns, axial_flux),
            negative_effective_sources=int(np.count_nonzero(effective_source < 0)),
            minimum_effective_source=float(np.min(effective_source)),
        )

    def solve(self, source, *, initial_flux=None, coupling="krylov", tol=1e-9,
              maxiter=500, restart=40, relaxation=0.5):
        """Solve a prescribed group source; self/off-group scattering is implicit.

        ``source`` and ``initial_flux`` broadcast to ``(G, nr, nc, 2, nz)``.
        Inactive values are ignored. Signed sources and fluxes are preserved.
        ``maxiter`` caps inner Krylov iterations or Picard updates; exhaustion
        returns ``converged=False``. No eigenvalue/fission update is performed.
        """
        if coupling not in ("krylov", "picard"):
            raise ValueError("coupling must be 'krylov' or 'picard'")
        if not np.isfinite(tol) or tol <= 0:
            raise ValueError("tolerance must be finite and positive")
        if not isinstance(maxiter, (int, np.integer)) or maxiter < 1:
            raise ValueError("maxiter must be a positive integer")
        if not isinstance(restart, (int, np.integer)) or restart < 1:
            raise ValueError("restart must be a positive integer")
        if not np.isfinite(relaxation) or not 0 < relaxation <= 1:
            raise ValueError("relaxation must be in (0, 1]")
        started = time.perf_counter()
        sweeps_before = sum(p.n_sweeps for p in self._unique_planes)
        axial_before = self.n_axial_solves
        source = self._field(source, "source")
        flux = np.zeros_like(source) if initial_flux is None else self._field(initial_flux, "initial_flux")
        history, leakage_history = [], []
        reason = "iteration limit reached"
        if coupling == "krylov":
            shape, size = flux.shape, flux.size

            def apply(vector):
                trial = vector.reshape(shape)
                response = self._response(self._scattering(trial) - self.axial.leakage(trial))
                return (trial - response).ravel()

            def precondition(vector):
                # T is approximately 1/Sigma_t locally. Inverting the axial
                # removal operator suppresses the stiffness as dz decreases.
                return self._axial_solve(self._total_columns * vector.reshape(shape)).ravel()

            operator = LinearOperator((size, size), matvec=apply, dtype=float)
            preconditioner = LinearOperator((size, size), matvec=precondition, dtype=float)
            solution, info = gmres(
                operator, self._response(source).ravel(), x0=flux.ravel(),
                M=preconditioner, rtol=tol * 0.01, atol=0.0,
                restart=restart, maxiter=maxiter, callback=history.append,
                callback_type="legacy")
            flux = solution.reshape(shape)
            if info == 0:
                reason = "Krylov solve completed"
        else:
            for _ in range(maxiter):
                old_leakage = self.axial.leakage(flux)
                base_source = source + self._scattering(flux, include_self=False)
                plane_source = self._unpack(base_source - old_leakage)
                flux_field = self._unpack(flux)
                radial_divergence = np.zeros_like(flux)
                planes_converged = True
                for layer, plane in enumerate(self.planes):
                    for group in range(self.G):
                        state = plane.solve_group(
                            group, plane_source[group, ..., layer],
                            flux_field[group, ..., layer], tol=tol * 0.05)
                        planes_converged &= state.converged
                        radial_divergence[group, :, layer] = state.leakage[self.footprint]
                axial_flux = self._axial_solve(base_source - radial_divergence)
                updated = flux + relaxation * (axial_flux - flux)
                history.append(self._relative_change(updated, flux))
                # In the 2D limit true axial leakage is zero. Scale its update
                # by physical source/collision terms so round-off leakage does
                # not prevent an otherwise converged plane/column iteration.
                leakage_scale = max(float(np.max(np.abs(source))),
                                    float(np.max(np.abs(self._total_columns * updated))))
                leakage_history.append(self._relative_change(
                    self.axial.leakage(updated), old_leakage, leakage_scale))
                flux = updated
                if not planes_converged:
                    reason = "a planar scattering solve did not converge"
                    break
                if max(history[-1], leakage_history[-1]) <= tol * 0.05:
                    reason = "Picard updates converged"
                    break
        state = self._reconstruct(flux, source)
        physical_residual = max(state[key] for key in (
            "transport_residual", "balance_residual", "flux_disagreement"))
        iteration_finished = reason in ("Krylov solve completed", "Picard updates converged")
        converged = bool(iteration_finished and np.isfinite(physical_residual) and physical_residual <= tol)
        if converged:
            reason = "converged"
        elif iteration_finished:
            reason = "coupled balance or flux consistency exceeds tolerance"
        return SN2D1DResult(
            **state, converged=converged, reason=reason, iterations=len(history),
            n_sweeps=sum(p.n_sweeps for p in self._unique_planes) - sweeps_before,
            n_axial_solves=self.n_axial_solves - axial_before,
            solve_seconds=time.perf_counter() - started,
            residual_history=[float(value) for value in history],
            leakage_change_history=leakage_history)

    def solve_eigenvalue(self, *, initial_flux=None, initial_k=1.0,
                         tol_k=1e-7, tol_source=1e-7, tol_inner=None,
                         max_outer=500, max_inner=500, coupling="krylov",
                         restart=40, relaxation=0.5):
        """Fission power iteration using the existing coupled fixed-source solve.

        Scattering, including upscatter, is converged inside each power update.
        All returned fluxes/currents use unit volume-integrated fission
        production. The initial active flux must be non-negative and produce
        fission. Inner failure or exhausted outer iterations returns an explicit
        nonconverged result; sources and fluxes are never clipped.

        Success requires relative k, normalized fission-source and scalar-flux
        changes, plus the final hybrid-equation residuals. ``tol_inner`` defaults
        to the smaller of 1e-9 and 5% of the requested outer tolerances.
        """
        for name, value in (("tol_k", tol_k), ("tol_source", tol_source), ("initial_k", initial_k)):
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if not isinstance(max_outer, (int, np.integer)) or max_outer < 1:
            raise ValueError("max_outer must be a positive integer")
        if tol_inner is None:
            tol_inner = min(1e-9, 0.05 * min(tol_k, tol_source))
        if not np.isfinite(tol_inner) or tol_inner <= 0:
            raise ValueError("tol_inner must be finite and positive")
        if not np.any(self.nu_sigma_f[:, self.footprint, :] > 0):
            raise ValueError("no active fissile material: k-eigenvalue is undefined")
        started = time.perf_counter()
        sweeps_before = sum(plane.n_sweeps for plane in self._unique_planes)
        axial_before = self.n_axial_solves
        flux = self._unpack(self._field(1.0 if initial_flux is None else initial_flux, "initial_flux"))
        if np.any(flux < 0):
            raise ValueError("initial_flux must be non-negative on active cells")
        fission_source = self._fission_fields.fission_source(flux)
        production = float(fission_source.sum() * self.grid.cell_volume)
        if not np.isfinite(production) or production <= 0:
            raise ValueError("initial_flux must have finite positive fission production")
        flux /= production
        fission_source /= production
        k_eff = float(initial_k)
        k_history, k_changes, source_changes, flux_changes = [], [], [], []
        inner_iterations, inner_history, leakage_history = [], [], []
        iteration_count = 0
        reason = "outer iteration limit reached"
        state = None
        converged = False
        for _ in range(max_outer):
            old_source = self.chi * fission_source / k_eff
            inner = self.solve(old_source, initial_flux=flux, coupling=coupling,
                               tol=tol_inner, maxiter=max_inner,
                               restart=restart, relaxation=relaxation)
            iteration_count += inner.iterations
            inner_history.extend(inner.residual_history)
            leakage_history.extend(inner.leakage_change_history)
            if not inner.converged:
                reason = f"fixed-source solve failed: {inner.reason}"
                break
            trial_fission = self._fission_fields.fission_source(inner.flux)
            trial_production = float(trial_fission.sum() * self.grid.cell_volume)
            if not np.isfinite(trial_production) or trial_production <= 0:
                reason = "power update produced non-positive or non-finite fission production"
                break
            # The old state has unit integrated production. The usual ratio
            # k_new/k_old = production_new/production_old therefore reduces
            # to multiplication by trial_production.
            trial_k = k_eff * trial_production
            if not np.isfinite(trial_k) or trial_k <= 0:
                reason = "power update produced an invalid eigenvalue"
                break
            trial_flux = inner.flux / trial_production
            trial_fission /= trial_production
            k_changes.append(abs(trial_k-k_eff) / trial_k)
            source_changes.append(self._relative_change(trial_fission, fission_source))
            flux_changes.append(self._relative_change(trial_flux, flux))
            k_history.append(float(trial_k))
            inner_iterations.append(inner.iterations)
            flux, fission_source, k_eff = trial_flux, trial_fission, float(trial_k)
            if (k_changes[-1] <= tol_k and source_changes[-1] <= tol_source
                    and flux_changes[-1] <= tol_source):
                # Reconstruct from the NEW eigen-source, not the lagged source
                # used in the last fixed-source solve. This also puts every
                # current, leakage, and defect on the same normalized state.
                state = self._reconstruct(self._pack(flux), self._pack(self.chi*fission_source/k_eff))
                residual = max(state[key] for key in (
                    "transport_residual", "balance_residual", "flux_disagreement"))
                if np.isfinite(residual) and residual <= tol_source:
                    converged = True
                    reason = "converged"
                    break
                state = None
                reason = "eigenvalue balance or flux consistency exceeds tolerance"
        if state is None:
            state = self._reconstruct(self._pack(flux), self._pack(self.chi*fission_source/k_eff))
        return SN2D1DEigenResult(
            **state, converged=converged, reason=reason, k_eff=k_eff,
            fission_source=fission_source.copy(), outer_iterations=len(k_history),
            iterations=iteration_count,
            n_sweeps=sum(plane.n_sweeps for plane in self._unique_planes) - sweeps_before,
            n_axial_solves=self.n_axial_solves - axial_before,
            solve_seconds=time.perf_counter()-started,
            residual_history=inner_history, leakage_change_history=leakage_history,
            k_history=k_history, k_change_history=k_changes,
            source_change_history=source_changes, flux_change_history=flux_changes,
            inner_iteration_history=inner_iterations)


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


class TriSN2D1DSolver:
    """2D/1D transport: planar S_N radially, diffusion axially, 3D CMFD outside.

    The equations are those of :class:`SN2D1DSolver` (the CPU prototype, kept
    as the independent reference): in every axial layer the radial transport
    equation carries the axial diffusion leakage as an isotropic source,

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
                      isotropic data (the prototype's choice).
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
    inner_sweeps    : sweeps per group and outer with ``inner="sweep"`` (1).
    cmfd_solver     : "lu" (default) or "mg", passed to the planar solver's
                      CMFD solver factory (the CMFD is 3D here).
    sweep           : "levels" (default) or "fused", the planar solver's
                      level-sweep implementation (levels engine only;
                      :mod:`garnet._fused_sweep`).

    Radial boundaries are vacuum: the stacked layout relies on it. The active
    footprint must be the same in every layer; materials may vary by layer.
    """

    #: moving fuel: F -> per-group extra emission (garnet.precursor_drift),
    #: set by the 2D/1D transient for its t = 0 eigenproblem
    delayed_drift = None
    _chi_drift = None
    last_drift_spectrum = None

    def __init__(self, grid: TriGrid, materials, material_map=None, *, active=None,
                 axial_bc="vacuum", n_polar: int = 3, n_azi: int = 12,
                 scheme: str = "step", engine: str | None = None,
                 device: str = "cpu", acceleration: str = "dsa",
                 max_inner: int = 800, scattering_order: int = 0,
                 axial_diffusion: str = "auto", axial_coupling: str = "implicit",
                 inner: str = "auto", inner_sweeps: int = 1, cmfd_solver: str = "lu",
                 cmfd_eigen: str = "wielandt", cmfd_shift: float = 0.03,
                 cmfd_precond: str = "auto", cmfd_options: dict | None = None,
                 sweep: str = "levels", axial_solver: str = "diffusion",
                 axial_drift_relaxation: float | str = "auto",
                 axial_discretization: str = "fd", nodal_sweeps: int = 3,
                 nodal_updates: int = 1, nodal_transverse: str = "quadratic",
                 axial_drift_positive: bool = False, cmfd_coarsening: int = 1,
                 cmfd_coarse_backend: str = "auto",
                 mix_material=None, mix_weight=None, lu_cache: str = "all",
                 graphs: bool = True, quadrature_check: str = "raise",
                 dsa_rtol: float = 1e-4, dsa_maxiter: int = 100):
        self._check_grid(grid)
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
        if axial_diffusion == "auto":
            axial_diffusion = ("outscatter" if any(
                m.sigma_s_moments is not None and m.scattering_order >= 1 for m in mats)
                else "total")
        self.axial_diffusion = axial_diffusion
        if axial_diffusion == "material":
            D = np.stack([np.asarray(fields.diffusion[g])[footprint] for g in range(G)])
        else:
            sigma_tr = st
            if axial_diffusion == "outscatter":
                from .blend import MaterialBlend
                blend = MaterialBlend(np, grid.shape, mmap, len(mats),
                                      mix_material=mix_material, mix_weight=mix_weight)
                corr = np.zeros((len(mats), G))
                for i, m in enumerate(mats):
                    if m.sigma_s_moments is not None and m.scattering_order >= 1:
                        corr[i] = m.sigma_s_moments[1].sum(axis=1)
                sigma_tr = st - np.stack([np.asarray(blend.linear(corr[:, g]))[footprint]
                                          for g in range(G)])
            if np.any(sigma_tr <= 0):
                raise ValueError(f"{axial_diffusion!r} axial transport cross section "
                                 "is not positive in some cell")
            D = 1.0 / (3.0 * sigma_tr)
        removal = np.stack([np.asarray(fields.removal[g])[footprint] for g in range(G)])
        self.axial = AxialDiffusionOperator(D, np.maximum(removal, 0.0), self.dz, axial_bc)
        self.axial_sp3 = None
        order = {"diffusion": 0, "sp3": 1, "sdp1": 1, "sp5": 2, "sdp2": 2}[axial_solver]
        sigma_l = {}
        if order:
            # Sigma_l = Sigma_t - sum_g' Sigma_s,l[g -> g'] for l = 2 .. 2N + 1:
            # the out-scatter rule of D1 carried to the higher moments when
            # the data have them (and the D rule is "outscatter"), else Sigma_t.
            sig = []
            for l in range(2, 2 * order + 2):
                corr = np.zeros((len(mats), G))
                if axial_diffusion == "outscatter":
                    for i, m in enumerate(mats):
                        if m.sigma_s_moments is not None and m.scattering_order >= l:
                            corr[i] = m.sigma_s_moments[l].sum(axis=1)
                if np.any(corr):
                    from .blend import MaterialBlend
                    blend = MaterialBlend(np, grid.shape, mmap, len(mats),
                                          mix_material=mix_material, mix_weight=mix_weight)
                    sig.append(st - np.stack([np.asarray(blend.linear(corr[:, g]))[footprint]
                                              for g in range(G)]))
                else:
                    sig.append(st)
                sigma_l[l] = sig[-1]
            from .axial_sp3 import AxialSP3Operator
            if axial_discretization == "fd":
                self.axial_sp3 = AxialSP3Operator(D, sig[0], sig[1], self.dz, axial_bc)

        # ---- stacked planar problem -------------------------------------
        self.planar = self._make_planar(
            mats, s_map, s_active, s_mix, s_weight,
            dict(n_polar=n_polar, n_azi=n_azi, scheme=scheme,
                 acceleration=acceleration, max_inner=max_inner, engine=engine,
                 device=device, lu_cache=lu_cache, cmfd_solver=cmfd_solver,
                 graphs=graphs, scattering_order=scattering_order,
                 quadrature_check=quadrature_check, dsa_rtol=dsa_rtol,
                 dsa_maxiter=dsa_maxiter, sweep=sweep))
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
        r = int(cmfd_coarsening)
        if r < 1:
            raise ValueError("cmfd_coarsening must be >= 1")
        self.cmfd_coarsening = r
        self._coarse = None
        if r > 1:
            if cmfd_eigen != "wielandt":
                raise ValueError("cmfd_coarsening > 1 needs cmfd_eigen='wielandt'")
            if self.axial_coupling != "implicit":
                raise ValueError("cmfd_coarsening > 1 needs axial_coupling='implicit'")
            from ._coarse_cmfd import AggregatedCMFD
            self._coarse = AggregatedCMFD(self, self._coarse_aggregation(r),
                                          backend=cmfd_coarse_backend)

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

    def _coarse_aggregation(self, b):
        """Coarse column of every active radial column for a coarse-mesh CMFD:
        blocks of b x b rhombi (the triangle pair (i, j, 0), (i, j, 1)), i.e.
        lattice parallelograms of 2 b^2 triangles; partial at the footprint
        edge."""
        i, j, _t = np.nonzero(self.footprint)
        nb = -(-self.radial_shape[1] // b)
        return (i // b) * nb + (j // b)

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
            return self._coarse.update(phi_h, cmfd_inputs, k, tol_c, self.cmfd_shift)
        p, G = self.planar, self.G
        if self.cmfd_eigen == "wielandt":
            c = self._device_cmfd()
            if not c.drift_defined():
                # flux sums <= 0 on some face (negative diamond-difference
                # fluxes): no consistent CMFD operator, and the recovery chain
                # below would only repeat the failure (job 464846: 2 min an
                # outer on C5G7). Reject the step; the outer goes on unaccelerated.
                self.cmfd_undefined_drift += 1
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
            raise NotImplementedError("precursor drift in the 2D/1D eigenproblem: "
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

    def _solve(self, tol_k, tol_source, max_outer, verbose, relaxation):
        t0 = time.perf_counter()
        p = self.planar
        G, N = self.G, p.N
        act = p._act_flat
        sweeps0 = p._sweep_count
        timing = dict(planes=0.0, current_sweeps=0.0, cmfd_assembly=0.0,
                      cmfd_power=0.0, axial_leakage=0.0, nodal=0.0)
        ts = time.perf_counter()
        phi, k = self._diffusion_start()
        timing["diffusion_start"] = time.perf_counter() - ts
        nsf = [p.nsf[g].reshape(-1) for g in range(G)]
        chi = [p.chi[g].reshape(-1) for g in range(G)]
        ss = [p.ss_self[g].reshape(-1) for g in range(G)]
        scat = [[None if p.scatter[gf][g] is None else p.scatter[gf][g].reshape(-1)
                 for g in range(G)] for gf in range(G)]
        aniso = p._aniso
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
            tol = min(1e-3, max(0.05 * prev_rel, 0.01 * tol_k, 1e-10))
            ta = time.perf_counter()
            phi_L = [x.copy() for x in phi] if outer == 1 else [
                a + relaxation * (b - a) for a, b in zip(phi_L, phi)]
            if self.axial_coupling == "implicit":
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
            for g in range(G if not single else 0):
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
            for g in range(G):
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
            prev_rel = max(rel, dk)
        flux = np.stack([self.from_stacked(phi[g]) for g in range(G)])
        self.last_moments = ([self.from_stacked(m) for m in mom] if aniso else None)
        return TriSN2D1DResult(
            k_eff=float(k), flux=flux, converged=converged, outer_iterations=outer,
            k_history=k_hist, n_sweeps=p._sweep_count - sweeps0,
            solve_seconds=time.perf_counter() - t0, transport_residual=float(residual),
            negative_source_cells=negative, cmfd_failures=failures,
            n_ordinates=p.M, timings=timing)
