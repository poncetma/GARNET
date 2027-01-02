"""Multigroup k-eigenvalue solvers: power iteration over the fission source.

Outer loop: standard power iteration on  M phi = (1/k) F phi, where M is the
block (groups) transport-approximation operator and F the fission production
operator. Within one outer iteration the groups are swept Gauss-Seidel style
(downscatter uses the freshest fluxes), and each within-group system is solved
by matrix-free Jacobi-preconditioned CG with a warm start from the previous
outer iteration.

Two angular approximations share this machinery:

- DiffusionEigenSolver: classic diffusion; group state = scalar flux.
- SPNEigenSolver / SDPNEigenSolver: simplified P_N and double-P_N; group state
  = the moment vector U, solved as one block system per group (see
  SDPNGroupOperator).

The inner CG tolerance is adapted to the outer residual, so early outers are
cheap and the final ones are tight; combined with warm starts, late outer
iterations cost only a handful of stencil applications.

The same outer loop solves the adjoint (importance) problem via
``solve(adjoint=True)``. The fission and scattering couplings transpose; the
Cartesian ADF leakage operator and the non-symmetric SDPN blocks also use their
algebraic transpose, and the block solvers swap their source and flux-read-out
moment weights. The adjoint flux weights first-order perturbation theory and
adjoint kinetics parameters.

Everything — fluxes, coupling coefficients, sources — lives on the device for
the entire solve; only per-iteration convergence scalars cross the PCIe bus.
"""

from __future__ import annotations

import inspect
import time
import warnings
from dataclasses import dataclass, field

import numpy as np

from .backend import asnumpy, device_name, get_backend, synchronize
from .cavity import StreamingCavity, cavity_groups
from .capabilities import Unsupported
from .blend import MaterialBlend
from .grid import Grid
from . import kernels
from ._eigen_driver import (EigenDriver, EigenEngine, InnerTolerance, SourceAnderson,
                            StoppingTest, WielandtShift, coarse_tolerance, inner_floor)
from .linalg import (CoreVectors, FGMRESWorkspace, bicgstab, core_cells, fgmres, get_linear_solver,
                     gmres, neumann_preconditioner, pcg, split_solve)
from .materials import Material
from .mesh import Mesh, MeshGrid, MeshGroupOperator
from .spn import (CongruentSDPNOperator, SDPNGroupOperator, _SDPN_C, _SDPN_G,
                  _SPN_C, _SPN_G, _congruence_available, _diag_similarity,
                  _marshak_applies)
from .stencil import BC_VACUUM, BC_ZERO_FLUX, GroupOperator


@dataclass
class Result:
    k_eff: float
    flux: object  # scalar flux, (G, nx, ny, nz) array on the solve device
    converged: bool
    outer_iterations: int
    inner_iterations: int
    solve_seconds: float
    device: str
    k_history: list = field(default_factory=list)
    source_error_history: list = field(default_factory=list)
    # Wielandt-shifted solves only: FGMRES applications of the shifted
    # multigroup operator, summed over the outers (0 on the plain path).
    multigroup_iterations: int = 0
    # coarse-mesh CMFD (solve(cmfd=...)) only: shifted coarse multigroup solves.
    cmfd_iterations: int = 0
    # the Wielandt shift delta_k that ran, or None (solve(wielandt_shift="auto"))
    wielandt_shift: float | None = None

    @property
    def flux_numpy(self) -> np.ndarray:
        return asnumpy(self.flux)

    def __repr__(self):
        status = "converged" if self.converged else "NOT CONVERGED"
        mg = (f" / {self.multigroup_iterations} multigroup"
              if self.multigroup_iterations else "")
        return (
            f"Result(k_eff={self.k_eff:.6f}, {status}, "
            f"{self.outer_iterations} outers{mg} / {self.inner_iterations} inners, "
            f"{self.solve_seconds:.2f} s on {self.device})"
        )


def scatter_stack(xp, sigma_s, G, adjoint, shape, dtype):
    """Dense in-scatter fields with shape (target groups, source groups, *shape).

    The diagonal and absent couplings are zero. Forward assembly reads
    sigma_s[source][target]; adjoint assembly reads sigma_s[target][source].
    Explicit axis names make this transpose testable independently of GPU
    source contractions.
    """
    scatter_to_from = xp.zeros((G, G) + tuple(shape), dtype=dtype)
    for target_group in range(G):
        for source_group in range(G):
            scatter = (sigma_s[target_group][source_group] if adjoint
                       else sigma_s[source_group][target_group])
            if source_group != target_group and scatter is not None:
                scatter_to_from[target_group, source_group] = scatter
    return scatter_to_from


class Fields:
    """Per-cell, per-group cross-section fields on the solve device.

    Attributes (lists of (nx, ny, nz) device arrays, length G, except
    sigma_s which is a G x G nested list with None for empty couplings):
    nu_sigma_f, chi, removal, diffusion, sigma_t, sigma_a, sigma_s.

    ``xs_update`` is an optional callable ``fields -> None`` run as the LAST
    step of construction, free to modify the assembled per-cell arrays in
    place. It is the seam for state-dependent cross sections -- a temperature
    feedback is one (see :mod:`garnet.feedback`) -- expressed per CELL, which is
    something a per-material table cannot represent.

    Two consequences worth knowing before using it:

    * Operators COPY these arrays when they are built, so mutating a
      ``Fields`` after its solver exists changes nothing. A driver that varies
      the state must rebuild the solver (cheap: ~0.1% of a solve).
    * ``TransientSolver`` rebuilds its fields only when ``problem_at(t)``
      returns different *objects* (an identity check), so a hook that depends
      on state rather than on t would silently freeze at t = 0. Feeding a
      transient back needs that trigger widened first.
    """

    def __init__(self, xp, grid, materials, material_map, dtype,
                 mix_material=None, mix_weight=None, xs_update=None):
        mats = [materials] if isinstance(materials, Material) else list(materials)
        G = mats[0].n_groups
        if any(m.n_groups != G for m in mats):
            raise ValueError("all materials must have the same number of groups")
        self.n_groups = G
        self.fissile = any(m.is_fissile for m in mats)

        # Optional per-cell two-material blend on top of the base integer map:
        # cell XS = (1 - w) * base + w * mix, for a per-cell mix material and
        # weight w (sentinel mix_material < 0 = no blend). This is the volume-
        # mixing homogenization used for a partially-present material -- e.g. a
        # control-drum absorber arc that covers a fraction w of the cell, a
        # partially-inserted rod tip, or a rasterized fuel-pin rim. Cross
        # sections blend linearly (exact reaction-rate averaging under a flat
        # flux); the diffusion coefficient blends *harmonically* (i.e. its
        # transport cross section 1/(3D) volume-averages), so a trace of a
        # strong absorber correctly chokes the cell; the emission spectrum chi
        # blends by fission-production share (see below). Non-blended cells
        # stay bit-identical to the pure-index map.
        mix = mix_material is not None
        blend = MaterialBlend(xp, grid.shape, material_map, len(mats),
                              dtype=dtype, mix_material=mix_material,
                              mix_weight=mix_weight)
        self.blend = blend
        lin, harm = blend.linear, blend.harmonic

        # Per-cell lookup of an arbitrary per-material table (linear blend on
        # mixed cells) -- also used by the transient solver to map per-material
        # kinetics data (1/v, beta) onto the grid, and by the thermal solver to
        # map conductivities onto the same cells under the same rules.
        self.map_table = lin

        def per_group(attr, lookup=None):
            lookup = lookup or lin
            table = np.array([getattr(m, attr) for m in mats])  # (M, G)
            return [lookup(table[:, g]) for g in range(G)]

        self.nu_sigma_f = per_group("nu_sigma_f")
        # chi is an emission *spectrum*, not a cross section: blending it
        # linearly by volume would leave a fissile material mixed with a
        # non-fissile one emitting a spectrum that sums to w -- silently losing
        # (1 - w) of the cell's fission neutrons. The correct merge weights
        # each component's spectrum by its share of the cell's fission
        # production, w * sum_g nuSigma_f (flat-flux proxy; exact whenever at
        # most one component is fissile, e.g. a fuel pin blended with
        # moderator). Cells where neither component is fissile keep the base
        # spectrum (it multiplies a zero source).
        if mix:
            prod = np.array([np.sum(m.nu_sigma_f) for m in mats])
            fission_weighted = lambda table: blend.fission_weighted(table, prod)
        else:
            fission_weighted = lin
        # Per-cell lookup of a per-material quantity that rides on the fission
        # source (chi, delayed fraction beta): mixed cells weight each
        # component by its share of the cell's fission production, so e.g. a
        # fuel/moderator rim cell keeps the fuel's spectrum and beta exactly.
        self.map_table_fission_weighted = fission_weighted

        chi_t = np.array([m.chi for m in mats])  # (M, G)
        self.chi = [fission_weighted(chi_t[:, g]) for g in range(G)]
        # sigma_a is kept alongside removal (= sigma_a + out-scatter) because a
        # temperature feedback adds to ABSORPTION: scaling removal instead
        # would silently scale the out-scatter with it.
        self.sigma_a = per_group("sigma_a")
        self.removal = per_group("removal")
        self.diffusion = per_group("diffusion", lookup=harm)
        self.sigma_t = per_group("sigma_t")

        sig_s = np.array([m.sigma_s for m in mats])  # (M, G, G)
        self.sigma_s = [[lin(sig_s[:, gf, gt]) if np.any(sig_s[:, gf, gt]) else None
                         for gt in range(G)] for gf in range(G)]

        # The per-material tables, for xs_update hooks that evaluate each
        # material's law separately before blending (ThermalFeedback).
        self.materials = mats
        self._lin = lin
        if xs_update is not None:
            xs_update(self)

    def sigma_moment(self, order):
        """Per-group per-cell P_l removal Sigma_l = Sigma_t - Sigma_s,l[g->g]
        (:meth:`garnet.Material.sigma_moment`), linearly blended like the other
        cross sections; built on request only (anisotropic SPN solves), after
        any xs_update -- which sees, and can change, only the isotropic fields."""
        table = np.array([m.sigma_moment(order) for m in self.materials])  # (M, G)
        return [self._lin(table[:, g]) for g in range(self.n_groups)]

    def exclude_inactive(self, active):
        """Remove the group-coupling sources of excised (inactive) cells.

        The operators decouple an excised cell and give it a unit diagonal,
        which keeps its flux at zero only if nothing sources it. Whatever
        material the map assigns there, its fission production and emission
        (nu_sigma_f, chi) and in-scatter would otherwise drive an isolated
        one-cell eigenproblem phi = (nu_sigma_f / k) phi -- a fuel material
        with nu_sigma_f = 1.5 under the mask reported k = 1.5. The arrays are
        replaced (not modified in place), so shared tables stay untouched.
        """
        xp = kernels.module_of(self.nu_sigma_f[0])
        keep = xp.asarray(active).astype(bool)
        mask = lambda field: xp.where(keep, field, 0.0).astype(field.dtype)
        self.nu_sigma_f = [mask(f) for f in self.nu_sigma_f]
        self.chi = [mask(f) for f in self.chi]
        self.sigma_s = [[None if f is None else mask(f) for f in row]
                        for row in self.sigma_s]
        self.fissile = bool(any(float(xp.max(f)) > 0.0
                                for f in self.nu_sigma_f))

    def fission_source(self, phi_by_group):
        """Sum_g nuSigma_f,g * phi_g over an iterable of per-group fluxes."""
        src = self.nu_sigma_f[0] * phi_by_group[0]
        for g in range(1, self.n_groups):
            src += self.nu_sigma_f[g] * phi_by_group[g]
        return src


# Adaptive Wielandt shift (wielandt_mode="adaptive"): the offset delta of
# k_s = k + delta is steered so that each shifted solve costs about this many
# FGMRES iterations -- a solve cheaper than that affords a smaller shift (a
# faster outer contraction), a dearer one asks for a larger one. delta stays
# within [max(_ADAPTIVE_SHIFT_FLOOR, _ADAPTIVE_DK_MARGIN * |dk|),
# _ADAPTIVE_SHIFT_CEILING * wielandt_shift]; the |dk| margin keeps k_s above
# the converging estimate.
_ADAPTIVE_TARGET_ITERATIONS = 6.0
_ADAPTIVE_SHIFT_FLOOR = 1e-4
_ADAPTIVE_SHIFT_CEILING = 10.0
_ADAPTIVE_DK_MARGIN = 10.0
WIELANDT_MODES = ("fixed", "adaptive")

_MULTIGROUP_DEFAULTS = dict(scatter_sweeps=None, inner_rtol=0.1, inner_maxiter=200,
                            restart=20, maxiter=200, rtol_cap=0.1)

#: ``wielandt_shift="auto"`` with upscatter. On the 11-group HP-MR 0.3 took 10 outers and the
#: fewest inner iterations of None, 0.05 and 0.3 (2027-01-01, docs/model_api_overhaul_plan.md)
AUTO_WIELANDT_SHIFT = 0.3
_AUTO_SHIFT_MEMORY = 0.6      # share of the free GPU memory its FGMRES vectors may take
# (fewest, most) vectors of its FGMRES. A solve at 0.3 took 3 to 8 iterations on the HP-MR and C5G7, so
# 10 repeats the iteration of 20; 4 cost at most half again the inner iterations (2027-01-01)
_AUTO_SHIFT_RESTARTS = (4, 10)


def _has_upscatter(sigma_s, groups):
    return any(sigma_s[h][g] is not None for g in range(groups) for h in range(g + 1, groups))


# Below double precision, GMRES/FGMRES within-group solves ask for no less
# than this many eps of ||diag(A) x0|| / ||b||, the rounding level of the
# true residual they test (see _PowerIterationSolver.solve). That level was
# 0.41-0.58 of the ratio in all 17 float32 configurations measured, so 1.0
# leaves 1.7x. Larger costs accuracy: the residual left at this floor biases
# k (2-D, 1 cm cells, float32 vs float64: 0.1-0.3 pcm at 1.0, 1.0 pcm at 2.0,
# 2.2-2.4 pcm at 4.0; float32 CG: 0.06 pcm).
_ROUNDING_RTOL = 1.0

# In single precision the rounding of A x over the fission source,
# eps ||diag(A) x|| / ||b||, estimates the error of k: |k32 - k64| was 0.05 to
# 1.6 of it in 37 solves (slabs and the 2-D HP-MR, diffusion and SP3, with and
# without a shift, 2026-12-31), below 0.7 pcm wherever it was below 3e-5. The
# solves warn above that: they look converged, as warm-started inner solves
# that cannot improve leave the outers unchanged.
_ROUNDING_WARNING = 3e-5


class _ShiftedMultigroupSystem:
    r"""The Wielandt-shifted multigroup system of one outer iteration.

    .. math::

       (M - \lambda_s F)\,\Psi = b, \qquad \lambda_s = 1/k_s,

    over every group at once: ``M`` is the within-group operators minus the
    in-scatter coupling, ``F`` the fission coupling (rank one in energy per
    cell). The group state ``Psi`` is whatever the angular approximation
    keeps -- the scalar flux for diffusion, the moment stack for SP3/SPN/SDPN
    -- stacked to ``(G, *state)``; the scalar source enters a group's rows
    through the solver's ``_rhs`` (and cylindrical ``rhs_weight``) and the
    scalar flux is read back through ``_phi``, exactly as in the plain group
    sweep, so every subclass is covered by the same code, forward and adjoint.

    It is solved by flexible GMRES, right-preconditioned by ``scatter_sweeps``
    Gauss--Seidel sweeps over the groups of ``M`` alone (no fission), each
    within-group system solved inexactly (``inner_rtol``) by the solver's own
    Krylov method and preconditioner. Fission is left to FGMRES: near the
    shift, ``(M - lambda_s F) M^{-1}`` has one isolated eigenvalue close to
    ``1 - k/k_s`` and the rest near 1, which Krylov resolves in a few
    iterations, whereas a fission-lagged sweep would converge only at the
    rate ``k/k_s``. The same design is used by the monolithic transient step
    (:mod:`garnet.multigroup`). FGMRES stores every preconditioned vector, so
    the variable inner iteration counts are admissible.
    """

    def __init__(self, solver, adjoint, production_weights, emission_spectrum,
                 batch, options):
        unknown = set(options) - set(_MULTIGROUP_DEFAULTS)
        if unknown:
            raise ValueError(f"unknown multigroup_kwargs {sorted(unknown)}; "
                             f"use {sorted(_MULTIGROUP_DEFAULTS)}")
        opts = dict(_MULTIGROUP_DEFAULTS, **options)
        G = solver.n_groups
        # Sweep in the order the scattering mostly flows: fast to thermal for
        # the forward problem, the reverse for the adjoint (transposed
        # downscatter). One sweep then inverts the in-scatter exactly unless
        # there is upscatter, which gets a second sweep by default.
        self.order = tuple(range(G - 1, -1, -1) if adjoint else range(G))
        upscatter = _has_upscatter(solver.sigma_s, G)
        if opts["scatter_sweeps"] is None:
            opts["scatter_sweeps"] = 2 if upscatter else 1
        self.scatter_sweeps = int(opts["scatter_sweeps"])
        self.inner_rtol = float(opts["inner_rtol"])
        self.inner_maxiter = int(opts["inner_maxiter"])
        self.restart = int(opts["restart"])
        self.maxiter = int(opts["maxiter"])
        self.rtol_cap = float(opts["rtol_cap"])
        if self.scatter_sweeps < 1:
            raise ValueError("scatter_sweeps must be positive")
        if not 0.0 < self.inner_rtol < 1.0:
            raise ValueError("inner_rtol must lie in (0, 1)")
        if min(self.inner_maxiter, self.restart, self.maxiter) < 1:
            raise ValueError("inner_maxiter, restart and maxiter must be positive")
        self.solver = solver
        self.xp = solver.xp
        self.groups = solver.n_groups
        self.adjoint = bool(adjoint)
        self.production = production_weights
        self.emission = emission_spectrum
        self.batch = batch
        self.components = [solver._linear_components(g, adjoint)
                           for g in range(self.groups)]
        # A mesh's non-orthogonal correction makes the group operators nonsymmetric, and GMRES on them slow. The
        # group solves here only precondition, so they take CG on the symmetric two-point part (its own
        # transpose), as the transient step does; the outer FGMRES applies the full operator. 2-D HP-MR on the arc
        # mesh, 11 groups: forward 15.8 -> 2.5 s, adjoint 8.0 -> 2.3 s (2027-01-02).
        self.symmetric_parts = solver._symmetric_parts
        # The first sweep starts every group solve from zero; the built-in
        # Krylov solvers then skip the initial operator application.
        self.zero_start = solver._linsolve in (pcg, gmres, bicgstab)
        self.lam_s = 0.0
        self.inner_iterations = 0
        self.workspace = None
        # FGMRES keeps the cells of the core only: outside, the states are zero
        self.vectors = CoreVectors(self.xp, solver.grid.shape, core_cells(solver.active, self.xp))
        self._pack, self._unpack = self.vectors.pack, self.vectors.unpack

    # -- couplings ------------------------------------------------------------
    def _phis(self, X):
        s = self.solver
        return self.xp.stack([s._phi(X[g], self.adjoint) for g in range(self.groups)])

    def _in_scatter(self, g, phi):
        """Sum over g' != g of Sigma_s(g' -> g) phi_g' (transposed for the
        adjoint), or None when group g receives nothing."""
        xp = self.xp
        if self.batch is not None:
            q = xp.zeros_like(phi[0])
            kernels.group_accumulate(xp, q, self.batch["scatter_to_from"][g], phi)
            return q
        s, q = self.solver, None
        for h in range(self.groups):
            sig = s.sigma_s[g][h] if self.adjoint else s.sigma_s[h][g]
            if h != g and sig is not None:
                term = sig * phi[h]
                q = term if q is None else q + term
        return q

    def _production(self, phi):
        xp = self.xp
        if self.batch is not None:
            out = xp.zeros_like(phi[0])
            return kernels.group_accumulate(xp, out, self.batch["production_weights"], phi)
        out = self.production[0] * phi[0]
        for h in range(1, self.groups):
            out = out + self.production[h] * phi[h]
        return out

    def _into_rows(self, g, q):
        """Group g's block right-hand side for the isotropic source q."""
        s = self.solver
        if s._src_weight is not None:
            q = q * s._src_weight
        return s._rhs(g, _as_dtype(self.xp, q, s.dtype), self.adjoint)

    # -- operator and preconditioner -----------------------------------------
    def apply(self, packed):
        X = [self._unpack(packed[g]) for g in range(self.groups)]
        phi = self._phis(X)
        fission = self._production(phi) if self.lam_s else None
        out = self.xp.empty_like(packed)
        for g in range(self.groups):
            q = self._in_scatter(g, phi)
            if fission is not None:
                term = (self.lam_s * self.emission[g]) * fission
                q = term if q is None else q + term
            out[g] = self._pack(self.components[g][0](X[g]))
            if q is not None:
                out[g] -= self._pack(self._into_rows(g, q))
        return out

    def precondition(self, R):
        """Approximate M^{-1} R: Gauss--Seidel sweeps over the groups, the
        in-scatter from the freshest group values, fission omitted."""
        xp, s = self.xp, self.solver
        out = xp.empty_like(R)
        R = [self._unpack(R[g]) for g in range(self.groups)]
        Z = [None] * self.groups
        phi = xp.zeros((self.groups,) + tuple(s._phi(R[0], self.adjoint).shape),
                       dtype=out.dtype)
        for sweep in range(self.scatter_sweeps):
            for g in self.order:
                rhs = R[g]
                q = self._in_scatter(g, phi)
                if q is not None:
                    rhs = rhs + self._into_rows(g, q)
                if self.symmetric_parts is None:
                    (apply_A, precond), inverse, linsolve = self.components[g], s.ops[g].inv_diag, s._linsolve
                else:
                    (apply_A, inverse, precond), linsolve = self.symmetric_parts[g], pcg
                x0 = Z[g]
                if x0 is None and not self.zero_start:
                    x0 = xp.zeros_like(rhs)
                Z[g], n_it = linsolve(
                    apply_A, rhs, x0, inverse, xp,
                    rtol=self.inner_rtol, maxiter=self.inner_maxiter,
                    precond=precond, raise_on_fail=False)
                phi[g] = s._phi(Z[g], self.adjoint)
                self.inner_iterations += n_it
        for g in range(self.groups):
            out[g] = self._pack(Z[g])
        return out

    def solve(self, state, fission_source, coefficient, lam_s, rtol):
        """New group state for (M - lam_s F) Psi = coefficient * chi (x) source.

        ``state`` (the current iterate) is the initial guess. Returns the new
        per-group state list and the FGMRES iteration count.
        """
        xp = self.xp
        self.lam_s = float(lam_s)
        X0 = xp.stack([self._pack(x) for x in state])
        b = xp.stack([self._pack(self._into_rows(g, coefficient * self.emission[g] * fission_source))
                      for g in range(self.groups)])
        if self.workspace is None:
            self.workspace = FGMRESWorkspace.like(X0, restart=self.restart)
        # rtol is relative to ||b||. A tolerance relative to the unshifted
        # source (looser by lambda / (lambda - lambda_s)) was tried: the
        # noisier solves cost Anderson more outers than they saved (HP-MR
        # r2/nz20, shift 0.1: 3670 -> 11777 inner iterations).
        eps = float(np.finfo(X0.dtype).eps)
        if eps > np.finfo(np.float64).eps:      # as in the group solves: _ROUNDING_RTOL
            product = np.sqrt(sum(float(xp.linalg.norm(self._pack(x / op.inv_diag))) ** 2
                                  for x, op in zip(state, self.solver.ops)))
            rtol = max(rtol, _ROUNDING_RTOL * eps * product / float(xp.linalg.norm(b)))
        X, n_mg = fgmres(self.apply, b, X0, None, xp, precond=self.precondition,
                         rtol=rtol, restart=self.restart, maxiter=self.maxiter,
                         raise_on_fail=False, workspace=self.workspace)
        # X is the workspace's: the next solve needs it
        return [X[g].copy() if self.vectors.cells is None else self._unpack(X[g])
                for g in range(self.groups)], n_mg


def _as_dtype(xp, value, dtype):
    """``value`` as ``dtype`` without a copy when it already is (keeps an
    FP32 solve FP32 against float64 host scalars)."""
    return xp.asarray(value, dtype=dtype)


class _DiffusionEigenEngine(EigenEngine):
    """Diffusion, SP_N and SDP_N under :class:`garnet._eigen_driver.EigenDriver`:
    the group states, the Gauss-Seidel sweep over the groups, the shifted
    multigroup solve and the coarse-mesh CMFD."""

    def __init__(self, solver, state, adjoint, shifted_options=None, cmfd=None):
        self.solver, self.state, self.adjoint, self.cmfd = solver, state, adjoint, cmfd
        xp = self.xp = solver.xp
        self.groups = range(solver.n_groups)
        # Fission couples groups as F[g,g'] = chi_g * nu_sigma_f_g'. Its
        # transpose moves chi to the production weight and nu_sigma_f to the
        # emission spectrum; scattering transposes independently (sweep).
        self.production = solver.chi if adjoint else solver.nu_sigma_f
        self.emission = solver.nu_sigma_f if adjoint else solver.chi
        self.batch = solver._make_group_batch(state, adjoint, self.production)
        self.shifted = None if shifted_options is None else _ShiftedMultigroupSystem(
            solver, adjoint, self.production, self.emission, self.batch, shifted_options)
        # Grids with cell volumes integrate with them, the others sum cells.
        self.weights = solver.integration_weights
        self.measure = solver.grid.n_cells if self.weights is None else xp.sum(self.weights)
        self.inner_iterations = self.multigroup_iterations = 0
        # GMRES and FGMRES stop on the true residual, which below double
        # precision cannot fall under the rounding of A x (_ROUNDING_RTOL).
        eps = np.finfo(solver.dtype).eps
        self.rounding = (_ROUNDING_RTOL * float(eps) if solver._linsolve in (gmres, fgmres)
                         and eps > np.finfo(np.float64).eps else 0.0)

    @property
    def has_coarse(self):
        return self.cmfd is not None

    def integral(self, field):
        return self.xp.sum(field if self.weights is None else self.weights * field)

    def _phi(self, g):
        return self.solver._phi(self.state[g], self.adjoint)

    def _refresh_batch(self):
        if self.batch is not None:
            self.batch["phi"][...] = self.xp.stack([self._phi(g) for g in self.groups])

    def source(self):
        """The fission source of the present fluxes."""
        batch = self.batch
        if batch is None:
            return self.solver._fission_source(self.state, self.production, self.adjoint)
        return kernels.group_accumulate(self.xp, self.xp.zeros_like(batch["phi"][0]),
                                        batch["production_weights"], batch["phi"])

    def scale(self, factor):
        for g in self.groups:
            self.state[g] *= factor
        if self.batch is not None:
            self.batch["phi"] *= factor              # phi0 is linear in the state

    def _solve_tolerance(self, g, rhs, tol):
        """``tol``, at least the rounding level of this solve's residual."""
        if not self.rounding:
            return tol
        norm, xp = float(self.xp.linalg.norm(rhs)), self.xp
        if not norm > 0.0:
            return tol
        product = float(xp.linalg.norm(self.state[g] / self.solver.ops[g].inv_diag))
        return max(tol, self.rounding * product / norm)

    def rounding_level(self, k):
        """eps ||diag(A) x|| / ||b||, the largest of the groups, at the present
        state: see _ROUNDING_WARNING."""
        norm, source, levels = self.xp.linalg.norm, self.source(), [0.0]
        for g in self.groups:
            b = float(norm(self.solver._rhs(g, self._group_source(g, source, k, None), self.adjoint)))
            if b > 0.0:
                levels.append(float(norm(self.state[g] / self.solver.ops[g].inv_diag)) / b)
        return float(np.finfo(self.solver.dtype).eps) * max(levels)

    def warn_of_rounding(self, k, stacklevel):
        """Say so where single precision keeps k off (_ROUNDING_WARNING)."""
        if np.finfo(self.solver.dtype).eps <= np.finfo(np.float64).eps:
            return
        level = self.rounding_level(k)
        if level > _ROUNDING_WARNING:
            warnings.warn(
                "single precision limits this solve: the rounding of the operator on this mesh is "
                f"{level:.0e} of the fission source, and k may be off by up to about "
                f"{2e5 * level:.0f} pcm however well the iteration converged. Use dtype=float64, or "
                "a coarser mesh", RuntimeWarning, stacklevel=stacklevel)

    def _group_source(self, g, source, k, extra):
        s, xp, batch = self.solver, self.xp, self.batch
        # cast: a float64 k would otherwise promote a float32 solve
        q = xp.asarray((self.emission[g] / k) * source, dtype=s.dtype)
        if extra is not None and np.ndim(extra[g]):
            q = q + xp.asarray(extra[g], dtype=s.dtype)
        if batch is not None:
            # one kernel for the in-scatter row; batch["phi"] holds the new
            # flux of the groups already solved (Gauss-Seidel)
            kernels.group_accumulate(xp, q, batch["scatter_to_from"][g], batch["phi"])
        else:
            for h in self.groups:
                sigma = s.sigma_s[g][h] if self.adjoint else s.sigma_s[h][g]
                if h != g and sigma is not None:
                    q += sigma * self._phi(h)
        return q if s._src_weight is None else q * s._src_weight

    def sweep(self, source, k, tol):
        s = self.solver
        drift = getattr(s, "delayed_drift", None)
        extra = None if drift is None else drift(source / k)
        for g in self.groups:
            rhs = s._rhs(g, self._group_source(g, source, k, extra), self.adjoint)
            apply_A, precond = s._linear_components(g, self.adjoint)
            if s._symmetric_parts is None:
                self.state[g], n = s._linsolve(
                    apply_A, rhs, self.state[g], s.ops[g].inv_diag, self.xp,
                    rtol=self._solve_tolerance(g, rhs, tol), precond=precond)
            else:
                self.state[g], n = split_solve(apply_A, s._symmetric_parts[g], rhs, self.state[g],
                                               self.xp, self._solve_tolerance(g, rhs, tol))
            self.inner_iterations += n
            if self.batch is not None:
                self.batch["phi"][g] = self._phi(g)
        return self.source()

    def shifted_sweep(self, source, lam, lam_s, tol):
        self.state, cost = self.shifted.solve(self.state, source, lam - lam_s, lam_s, tol)
        self.multigroup_iterations += cost
        self._refresh_batch()
        return self.source(), cost

    def coarse(self, k, error):
        """Currents of the fine stencil, drift-corrected coarse eigensolve,
        flux-ratio prolongation (:mod:`garnet._diffusion_cmfd`)."""
        t0 = time.perf_counter()
        phi, k, ok = self.cmfd.update([self._phi(g) for g in self.groups], k,
                                       coarse_tolerance(error))
        source = None
        if ok:
            for g in self.groups:
                self.state[g] = self.xp.asarray(phi[g], dtype=self.solver.dtype)
            self._refresh_batch()
            source = self.source()
        synchronize(self.xp)
        self.solver.cmfd_seconds += time.perf_counter() - t0
        return (source, k) if ok else None


def _one_sign(xp, source, allowed=1e-3):
    """Whether an eigenvector's fission source has one sign, as only the fundamental mode's has
    (Perron-Frobenius); ``allowed``: share of the other sign, for the overshoots of a discretization."""
    size = float(xp.sum(xp.abs(source)))
    return abs(float(xp.sum(source))) >= (1.0 - 2.0 * allowed) * size


class _PowerIterationSolver:
    """Shared field construction and power-iteration outer loop.

    Subclasses set self.ops (one operator per group, exposing .apply and
    .inv_diag) in _build_operators() and define the group state layout via
    _initial_state / _rhs / _phi.

    Parameters
    ----------
    grid         : Grid
    materials    : a single Material, or a list of Materials indexed by
                   material_map.
    material_map : optional int array of shape grid.shape assigning a material
                   index to every cell (omit for a homogeneous reactor).
    bc           : "zero-flux" (default) or "reflective"; a single string
                   applies to all six faces, or pass 3 per-axis entries /
                   6 per-face values, e.g. bc=(("reflective", "zero-flux"),
                   ("reflective", "zero-flux"), "reflective") for a quarter
                   core with reflective symmetry planes, solved in 2D.
    device       : "auto" | "gpu" | "cpu"
    dtype        : floating dtype for the solve (float64 default; float32
                   roughly doubles GPU throughput at ~1e-6 k accuracy).
    precond_degree : degree of the Neumann-polynomial preconditioner for the
                   inner CG (0 = plain Jacobi, the default). Each degree adds
                   one stencil apply per CG iteration but cuts the iteration
                   count -- and with it the global reductions that are the
                   GPU's only synchronization points. On a GPU degree 3 (or 1)
                   is the setting to use: on a GH200 degree 3 was 1.21-1.31x
                   faster than degree 0 at matched accuracy on IAEA-3D (2.8e6,
                   9.5e6 cells) and HP-MR 3-D (4.3e6 cells), degree 1 1.19-1.30x,
                   degree 2 no gain (vv/studies/neumann-precond-gpu;
                   cf. E et al., NED 320 (2017)). On a CPU every degree >= 1 is
                   slower than Jacobi, hence the default 0. The splitting is damped automatically so odd degrees stay
                   SPD on the SP5/SP7 blocks too (see neumann_preconditioner).
    linear_solver : "cg" (default), "gmres", or "bicgstab" -- the within-group
                   Krylov solver. CG applies to symmetric positive definite
                   operators; nonsymmetric ADF or cylindrical divergence
                   operators require GMRES or BiCGStab.
    symmetric_operator : cylindrical grids only (True default). False builds
                   the natural divergence-form (per-unit-volume) stencil,
                   which is non-symmetric -- pair it with
                   linear_solver="gmres" or "bicgstab". Same discrete
                   solution as the default volume-weighted SPD form; exists
                   as a cross-check and a template for genuinely
                   non-symmetrizable operators. Diffusion only (the SP3
                   block symmetrization assumes SPD moment operators).
    """

    #: per group (apply, inv_diag, precond) of the symmetric part of a mesh's nonsymmetric operator, or
    #: None: see _MeshSolverMixin._split_operators
    _symmetric_parts = None

    def __init__(self, grid: Grid, materials, material_map=None,
                 bc: str = BC_ZERO_FLUX, device: str = "auto", dtype=np.float64,
                 active=None, mask_bc=BC_VACUUM, precond_degree: int = 0,
                 mix_material=None, mix_weight=None, linear_solver="cg",
                 symmetric_operator: bool = True, hybrid_mask=None,
                 hybrid_confine: bool = False, xs_update=None):
        self.grid = grid
        self.xp = xp = get_backend(device)
        self.device = device_name(xp)
        self.dtype = np.dtype(dtype)
        self.active = active
        self.mask_bc = mask_bc
        # Hybrid transport/diffusion: a per-cell bool mask marking the cells that
        # keep the full angular block (e.g. the control-drum absorber); every
        # other cell runs pure diffusion. The angular blocks restrict their
        # higher moments to this mask, so the driver must likewise zero the
        # higher-moment rows of the RHS outside it (see _rhs). None (default) =
        # the uniform angular approximation everywhere. Diffusion has no higher
        # moments, so it ignores the mask.
        self.hybrid_mask = (None if hybrid_mask is None
                            else xp.asarray(hybrid_mask).astype(self.dtype))
        self.hybrid_confine = bool(hybrid_confine)
        self.symmetric_operator = bool(symmetric_operator)
        self._linsolve = get_linear_solver(linear_solver)
        # BiCGStab's residual is non-monotone: it stops anywhere below rtol, so
        # its solve-to-solve error is irregular at the rtol level. That noise
        # is invisible to plain power iteration but poisons the Anderson
        # history of the outer loop (default SDP3 on BIBLIS stalled at
        # src_err ~3e-4 for 2000 outers); one decade of extra inner accuracy
        # restores the GMRES outer count (BIBLIS SDP3: 28 outers vs 30).
        self._inner_rtol_scale = 0.1 if self._linsolve is bicgstab else 1.0
        self._precond_degree = int(precond_degree)
        if (not self.symmetric_operator and self._linsolve is pcg
                and getattr(grid, "geometry", "cartesian") == "cylindrical"):
            raise ValueError(
                "symmetric_operator=False builds the non-symmetric divergence-"
                "form cylindrical stencil; use linear_solver='gmres' or 'bicgstab'")

        # xs_update runs inside Fields, i.e. BEFORE _build_operators and before
        # the fissile check -- so the operators and the "is this a k-eigenvalue
        # problem at all" test both see the post-feedback data. Every solver
        # that subclasses this one (Tri*, SP3, SPN, SDPN) only overrides
        # _build_operators, so they inherit the hook unchanged.
        f = Fields(xp, grid, materials, material_map, self.dtype,
                   mix_material=mix_material, mix_weight=mix_weight,
                   xs_update=xs_update)
        if active is not None:
            f.exclude_inactive(active)
        if not f.fissile:
            raise ValueError("no fissile material: k-eigenvalue problem is undefined")
        self.fields = f
        self.n_groups = f.n_groups
        self.nu_sigma_f = f.nu_sigma_f  # list of (nx,ny,nz), len G
        self.chi = f.chi
        self.sigma_s = f.sigma_s

        self._build_operators(grid, f.diffusion, f.sigma_t, f.removal, bc)
        # Cylindrical grids: the operators are volume-weighted, so the
        # isotropic source must carry the same per-cell metric factor
        # (None on Cartesian grids -- the source is used as-is).
        self._src_weight = getattr(self.ops[0], "rhs_weight", None)
        weights = getattr(grid, "integration_weights", None)
        self.integration_weights = None if weights is None else xp.asarray(weights, dtype=self.dtype)
        self.preconds = [neumann_preconditioner(op.apply, op.inv_diag,
                                                int(precond_degree))
                         for op in self.ops]

    # ---- hooks implemented by the angular approximation -------------------
    def _build_operators(self, grid, diffusion, sigma_t, removal, bc):
        raise NotImplementedError

    def _linear_components(self, g, adjoint):
        return self.ops[g].apply, self.preconds[g]

    def _initial_state(self):
        """Per-group solution state, as a list of device arrays."""
        raise NotImplementedError

    def _state_from_flux(self, flux, adjoint):
        """The group states of a scalar flux, for a start from it."""
        return [self.xp.array(self._shaped_flux(flux)[g], dtype=self.dtype)
                for g in range(self.n_groups)]

    def _shaped_flux(self, flux):
        flux = self.xp.asarray(flux)
        if flux.shape != (self.n_groups, *self.grid.shape):
            raise ValueError(f"initial_flux has shape {flux.shape}, not "
                             f"{(self.n_groups, *self.grid.shape)}")
        return flux

    def _rhs(self, g, q0, adjoint=False):
        """Within-group right-hand side from the isotropic source q0.

        The block solvers couple groups through a rank-one map: the scalar
        source enters the moment rows by one weight vector (``_rhs``) and the
        scalar flux is read back by another (``_phi``). The transposed
        (adjoint) problem exchanges the two, hence the ``adjoint`` flag.
        """
        raise NotImplementedError

    def _phi(self, state_g, adjoint=False):
        """Scalar flux phi0 of one group's state (view or expression); with
        ``adjoint`` the scalar importance read by the transposed coupling."""
        raise NotImplementedError

    # -----------------------------------------------------------------------
    def _make_group_batch(self, state, adjoint, production_weights):
        r"""Stacked group data for the batched source assembly, or None.

        The per-group Python loops in ``solve`` cost O(G^2) kernel launches per
        outer -- two per (g, g') in-scatter pair plus O(G) for the fission
        source -- which for the 11-group HP-MR library is a few hundred small
        launches per outer, independent of grid size. Stacking the scattering
        matrix into (G, G, \*grid) and the scalar fluxes into (G, \*grid) lets
        one kernel walk a whole row, taking that to O(G).

        Returned only on GPU (the launch cost is the whole point; on CPU the
        sparse loop is strictly better because it skips absent couplings rather
        than multiplying by materialized zeros) and only when the stack is worth
        its memory: G >= 3, and the (G, G, \*grid) array must fit comfortably in
        free device memory. ``S[g][gf]`` is the in-scatter coupling g' -> g with
        the diagonal zeroed, matching the ``gf != g`` skip it replaces.
        """
        xp, G = self.xp, self.n_groups
        if not kernels.use_fused(xp, "groups") or G < 3:
            return None
        phi0 = self._phi(state[0], adjoint)
        nbytes = G * G * phi0.size * phi0.dtype.itemsize
        try:
            free = xp.cuda.Device().mem_info[0]
        except Exception:
            free = 0
        if free and nbytes > free // 8:
            return None                       # not worth the footprint
        scatter_to_from = scatter_stack(xp, self.sigma_s, G, adjoint, phi0.shape, phi0.dtype)
        production_stack = xp.stack([production_weights[g] for g in range(G)])
        phi = xp.stack([self._phi(state[g], adjoint) for g in range(G)])
        return {"scatter_to_from": scatter_to_from,
                "production_weights": production_stack, "phi": phi}

    def _fission_source(self, state, weight, adjoint=False):
        """Sum_g weight[g] * phi0_g -- the field that drives the outer loop.

        Forward: weight = nu_sigma_f (fission neutron production per cell).
        Adjoint: weight = chi (the transpose of F distributes production by
        nu_sigma_f and collects it against chi, so the driving field is the
        chi-weighted importance).
        """
        src = weight[0] * self._phi(state[0], adjoint)
        for g in range(1, self.n_groups):
            src += weight[g] * self._phi(state[g], adjoint)
        return src

    @property
    def has_upscatter(self) -> bool:
        """Whether any group scatters into a faster one."""
        return _has_upscatter(self.sigma_s, self.n_groups)

    def _auto_shift(self, multigroup_kwargs):
        """(shift, multigroup_kwargs) of ``wielandt_shift="auto"`` with upscatter: a
        restart of :data:`_AUTO_SHIFT_RESTARTS` [1]. On a GPU the FGMRES workspace, 2 restart + 4
        copies of the group states on the core's cells, may take
        :data:`_AUTO_SHIFT_MEMORY` of the free memory: a longer restart than fits is
        cut, and below :data:`_AUTO_SHIFT_RESTARTS` [0] the plain iteration stays."""
        options = dict(multigroup_kwargs or {})
        if "restart" in options:
            return AUTO_WIELANDT_SHIFT, options
        fewest, restart = _AUTO_SHIFT_RESTARTS
        if self.xp is np:
            return AUTO_WIELANDT_SHIFT, dict(options, restart=restart)
        pool = self.xp.get_default_memory_pool()
        free = self.xp.cuda.Device().mem_info[0] + pool.free_bytes()
        cells = core_cells(self.active, self.xp)
        state = sum(int(s.nbytes) for s in self._initial_state())
        if cells is not None:
            state *= int(cells.size) / self.active.size
        restart = min(restart, (int(_AUTO_SHIFT_MEMORY * free / state) - 4) // 2)
        if restart < fewest:
            return None, None
        return AUTO_WIELANDT_SHIFT, dict(options, restart=restart)

    def solve(self, tol_k: float = 1e-7, tol_source: float = 1e-6,
              max_outer: int = 2000, inner_rtol_floor: float | None = None,
              k_guess: float = 1.0, verbose: bool = False,
              adjoint: bool = False, anderson_depth: int = 8,
              initial_flux=None, state0=None, wielandt_shift: float | str | None = "auto",
              wielandt_mode: str = "fixed",
              multigroup_kwargs: dict | None = None,
              cmfd: dict | None = None) -> Result:
        """Run power iteration until |dk| < tol_k and the relative L2 change of
        the normalized fission source < tol_source.

        The fission-source fixed point is Anderson-accelerated (a short history of
        source residuals, the same scheme used in the transient step and SPH
        solve): plain power iteration converges at the dominance ratio, which is
        near 1 for a loosely-coupled core (hundreds of outers), whereas Anderson
        collapses the slow modes into a handful. ``anderson_depth`` <= 1 recovers
        the plain power iteration; the converged eigenpair is identical either way.
        If Anderson keeps restarting without progress (a map made noisy by its
        inner solves) the loop first tightens the inner tolerance a decade and
        restarts Anderson; only if that stalls too does it fall back to plain
        power iteration.

        Stopping test (:class:`garnet._eigen_driver.StoppingTest`, common to
        every steady solver since 2026-12-29): both tolerances bound the error
        that is left, not the change of the last outer; they are divided by
        rho / (1 - rho), rho the contraction of the slowest error mode,
        estimated from the mixing history or, without mixing, from the src_err
        history (floored at what the dtype / inner_rtol_floor can resolve).
        Before, only the unmixed iteration made this allowance.

        initial_flux : (G, *grid.shape), a starting flux of any size, e.g. a
        former solve's; ``state0``: the whole group states instead (a
        solver's ``state``: SP_N and SDP_N keep their higher moments). Only a
        starting point: the eigenpair is the same.

        inner_rtol_floor : the tightest within-group tolerance requested; by
        default 1e-10, or tol_k / 1000 where that is tighter
        (at least 1e-12). Below
        double precision, GMRES/FGMRES within-group solves also stop at the
        rounding level of their true residual, eps ||diag(A) x|| / ||b||
        (float32, two-group PWR data: ~1e-6 on 3 cm cells, ~4e-5 on 0.5 cm
        cells), and the solve converges to what that level resolves, whatever
        tol_k asks: float32 k within 3e-6 of float64 on 1-3 cm cells, 5e-5 on
        0.5 cm cells (float32 CG: 3e-5).

        adjoint : solve the adjoint (importance) k-eigenproblem M* phi* =
        (1/k) F* phi* instead of the forward one. Fission swaps the production
        weight nu_sigma_f and the emission spectrum chi, scattering swaps its group indices
        (sigma_s[g'->g] becomes sigma_s[g->g']). The dominant eigenvalue is
        identical to the forward k; the eigenvector is the adjoint flux, used
        for adjoint-weighted kinetics and first-order perturbation theory.
        Cartesian ADF diffusion and the non-symmetric SDPN blocks (SDP3 with
        vacuum faces, any order with Marshak) also transpose the within-group
        operator, and the block solvers exchange their source and scalar-flux
        moment weights; for them the returned flux is the scalar importance
        src_weights . U*.

        wielandt_shift : "auto" (default), None for the plain power iteration
        above, or a positive ``delta_k`` for the Wielandt-shifted iteration.
        "auto" is :data:`AUTO_WIELANDT_SHIFT` where the cross sections have
        upscatter and for every adjoint, and None otherwise, with moving fuel, with ``cmfd`` and where
        the shifted solve's vectors do not fit on the GPU
        (:attr:`wielandt_shift_used`; None was the default until 2027-01-01).
        Each outer
        after the first then solves, with ``lambda = 1/k`` and a shift
        ``k_s > k``,

            (M - lambda_s F) Psi_new = (lambda - lambda_s) F Psi,

        and updates ``lambda_new = lambda_s + (lambda - lambda_s) S/S_new`` from
        the fission-source totals S. The error of the fundamental mode then
        contracts per outer by ``(lambda_0 - lambda_s)/(lambda_1 - lambda_s)``
        instead of the dominance ratio ``k_1/k_0``: a smaller shift means
        fewer outers but a shifted system closer to singular, hence more
        FGMRES iterations per outer. The shifted system couples all groups
        through fission and scattering (upscatter included) and is solved by
        FGMRES preconditioned with the group sweep (see
        :class:`_ShiftedMultigroupSystem`); its tolerance follows the outer
        residual like the plain inner tolerance. The first outer is a plain
        sweep (it supplies the first k estimate), the eigenpair is the same,
        and Anderson acceleration (``anderson_depth``) may be combined with it. An
        adjoint takes Anderson only with a shift; if its source then changes sign (a
        higher mode) the solve is repeated without.
        It pays where one group sweep per outer is a poor inner solve --
        strong upscatter (the 11-group HP-MR: 2.5-4x fewer within-group
        iterations at matched accuracy) -- and where Anderson is off (the
        adjoint); on few-group cores without upscatter, plain Anderson power
        iteration remains cheaper.

        wielandt_mode : how ``k_s`` follows the iteration.
        ``"fixed"`` (default): classic Wielandt, ``k_s = k + wielandt_shift``
        frozen after the first outer (re-anchored only if k climbs past half
        the offset). It was 9-25% faster than "adaptive" on every HP-MR mesh,
        CPU and GH200 (vv/verification/code-to-code/garnet-vs-femffusion).
        ``"adaptive"``: ``k_s = k + delta`` at every outer, with
        ``delta`` starting at ``wielandt_shift`` and steered so a shifted solve
        costs about ``_ADAPTIVE_TARGET_ITERATIONS`` FGMRES iterations (cheap
        solves afford a smaller shift), kept above ten times the latest |dk|.
        It paid on the two-group IAEA adjoint (40% fewer inner iterations
        than fixed), where cheap shifted solves let the shift shrink.

        cmfd : None (default), or a dict switching on the coarse-mesh CMFD
        of :mod:`garnet._diffusion_cmfd` (Cartesian DiffusionEigenSolver,
        forward): ``blocks`` (bx, by, bz) cells per coarse cell (required),
        ``shift`` (relative Wielandt shift of the coarse eigensolve, 0.03),
        ``backend`` ("auto"/"host"/"device"), ``precond`` ("auto"/"amg"/"lu"),
        ``options`` (StackedCMFD options). After every outer -- group sweep
        or, with ``wielandt_shift``, shifted solve -- the coarse
        drift-corrected eigenproblem replaces the iterate (flux-ratio
        prolongation) and k; Anderson mixing is off while it runs. Same
        eigenpair. ``result.cmfd_iterations`` / ``self.cmfd_seconds``.

        multigroup_kwargs : tunes the shifted solve: ``scatter_sweeps`` (2 with
        upscatter, else 1), ``inner_rtol`` (0.1), ``inner_maxiter`` (200),
        ``restart`` (20), ``maxiter`` (200) and ``rtol_cap`` (0.1, the
        loosest FGMRES tolerance; below it the tolerance is 0.1 * src_err).
        FGMRES keeps ``2*restart + 4`` copies of the multigroup state, which
        on the largest GPU meshes calls for a shorter ``restart``.
        """
        xp = self.xp
        if initial_flux is not None and state0 is not None:
            raise ValueError("initial_flux or state0, not both")
        # Moving fuel (garnet.precursor_drift): a callable F -> per-group
        # extra emission sum_i chi_d,i (lambda_i C_i(F) - beta_i F), with F
        # the fission source over k, set by the transient that owns the flow.
        drift = getattr(self, "delayed_drift", None)
        if isinstance(wielandt_shift, str):
            if wielandt_shift != "auto":
                raise ValueError('wielandt_shift must be "auto", None or a positive delta_k, '
                                 f"not {wielandt_shift!r}")
            wielandt_shift = None
            if drift is None and cmfd is None and (adjoint or self.has_upscatter):
                wielandt_shift, multigroup_kwargs = self._auto_shift(multigroup_kwargs)
            elif multigroup_kwargs:
                raise ValueError("multigroup_kwargs applies only with wielandt_shift, which "
                                 "'auto' leaves off here")
        self.wielandt_shift_used = shift_given = wielandt_shift
        if drift is not None and (adjoint or wielandt_shift is not None or cmfd is not None):
            raise Unsupported("precursor drift in the eigenproblem: forward power "
                              "iteration only (no adjoint, Wielandt shift or CMFD yet)")
        if wielandt_mode not in WIELANDT_MODES:
            raise ValueError(f"wielandt_mode must be one of {WIELANDT_MODES}")
        if wielandt_shift is not None:
            wielandt_shift = float(wielandt_shift)
            if not (np.isfinite(wielandt_shift) and wielandt_shift > 0.0):
                raise ValueError("wielandt_shift must be a positive, finite delta_k")
        elif multigroup_kwargs:
            raise ValueError("multigroup_kwargs applies only with wielandt_shift")
        if (adjoint and getattr(self.grid, "geometry", None) == "mesh"
                and not getattr(self, "_mesh_adjoint_verified", False)):
            raise ValueError("mesh adjoints require a separately verified volume inner product")
        cm = None
        if cmfd is not None:
            if adjoint:
                raise ValueError("cmfd is forward-only")
            from ._diffusion_cmfd import DiffusionCoarseCMFD
            opts = dict(cmfd)
            key = repr(sorted(opts.items()))
            if getattr(self, "_dcmfd", (None, None))[0] != key:
                blocks = opts.pop("blocks")
                self._dcmfd = (key, DiffusionCoarseCMFD(self, blocks, **opts))
            cm = self._dcmfd[1]
            anderson_depth = 1                  # the CMFD does the outer acceleration
        self.cmfd_seconds = 0.0
        cmfd_shifted0 = 0 if cm is None else cm.c.cmfd.iterations["shifted"]
        synchronize(xp)
        t0 = time.perf_counter()

        if state0 is not None:
            state = [xp.asarray(s, dtype=self.dtype).copy() for s in state0]
        elif initial_flux is not None:
            state = self._state_from_flux(initial_flux, adjoint)
        else:
            state = self._initial_state()
        if self.active is not None:
            # nothing outside the core couples to it, but the start would linger there
            inside = self.xp.asarray(self.active)          # a host mask on a GPU, too
            state = [s * inside for s in state]
        engine = _DiffusionEigenEngine(
            self, state, adjoint, cmfd=cm,
            shifted_options=None if wielandt_shift is None else dict(multigroup_kwargs or {}))
        inner_rtol_floor, resolvable = inner_floor(inner_rtol_floor, tol_k, 1e-10)
        tolerance = InnerTolerance(floor=inner_rtol_floor, scale=self._inner_rtol_scale)

        # On the adjoint (chi-weighted) source Anderson can lock onto a subdominant eigenpair. A
        # Wielandt shift makes that unlikely, and the sign of the source below tells.
        depth = 1 if adjoint and shift_given is None else anderson_depth
        mixing = SourceAnderson(depth, xp,
                                weights=self.integration_weights)
        stopping = StoppingTest(
            tol_k, tol_source, inner_limit=max(tol_source, inner_rtol_floor),
            resolvable=max(10.0 * float(np.finfo(self.dtype).eps), resolvable))
        shift = None if wielandt_shift is None else WielandtShift(
            wielandt_shift, wielandt_mode, cap=engine.shifted.rtol_cap)
        try:
            out = EigenDriver(engine, xp, tolerance=tolerance, stopping=stopping, mixing=mixing,
                              shift=shift, max_outer=max_outer, verbose=verbose
                              ).solve(engine.source(), k_guess)
        finally:
            # the FGMRES vectors, most of a solve's memory: reference cycles would keep them
            # until the next garbage collection
            if engine.shifted is not None:
                engine.shifted.workspace = None
        if adjoint and depth > 1 and not (out.converged and _one_sign(xp, engine.source())):
            return self.solve(tol_k, tol_source, max_outer, inner_rtol_floor, k_guess, verbose, True,
                              1, initial_flux, state0, shift_given, wielandt_mode, multigroup_kwargs)
        synchronize(xp)
        inner = engine.inner_iterations
        if engine.shifted is not None:
            inner += engine.shifted.inner_iterations
        self.state = engine.state              # moments included, for a transient's start
        engine.warn_of_rounding(out.k, stacklevel=3)
        return Result(
            k_eff=out.k, flux=xp.stack([engine._phi(g) for g in range(self.n_groups)]),
            converged=out.converged, outer_iterations=out.outers, inner_iterations=inner,
            solve_seconds=time.perf_counter() - t0, device=self.device,
            k_history=out.k_history, source_error_history=out.errors,
            multigroup_iterations=engine.multigroup_iterations,
            wielandt_shift=self.wielandt_shift_used,
            cmfd_iterations=(0 if cm is None
                             else cm.c.cmfd.iterations["shifted"] - cmfd_shifted0))

    def warn_of_rounding(self, flux, k, stacklevel=3):
        """The warning of :meth:`solve` where single precision keeps k off, for
        a flux and k solved elsewhere (a transient's ``initial_steady``)."""
        if np.finfo(self.dtype).eps > np.finfo(np.float64).eps:
            _DiffusionEigenEngine(self, self._state_from_flux(flux, False), False
                                  ).warn_of_rounding(k, stacklevel + 1)


def _conjugated_by_row_scale(op):
    """Transpose of a row-scaled symmetric operator diag(s) A_w: A_w diag(s)
    = diag(s)^-1 (diag(s) A_w) diag(s), applied through ``op.apply``."""
    scale = op.row_scale

    def apply_transpose(phi):
        return op.apply(phi * scale) / scale

    return apply_transpose


class DiffusionEigenSolver(_PowerIterationSolver):
    """Multigroup neutron diffusion k-eigenvalue solver (see base for args).

    ``adf`` is an optional three-tuple of (low-side, high-side) interior
    face arrays, each shaped (G, *face_shape). Factors are heterogeneous over
    homogeneous surface flux, and must already be unity on faces internal to
    a homogenized region. Only Cartesian grids are supported. Use
    GMRES or BiCGStab; supplying factors conservatively rejects CG even when
    the supplied arrays happen to produce a symmetric operator.
    """

    def __init__(self, *args, adf=None, **kwargs):
        if adf is not None and type(self) is not DiffusionEigenSolver:
            raise ValueError("Cartesian ADFs are not supported by this solver")
        self.adf = adf
        super().__init__(*args, **kwargs)
        if adf is not None and self._linsolve is pcg:
            raise ValueError("ADF may produce a nonsymmetric operator; use linear_solver='gmres' or 'bicgstab'")
        # Non-symmetric within-group operators solve the adjoint on their
        # algebraic transpose: the Cartesian ADF stencil has its own; the r-z
        # divergence form (symmetric_operator=False) is W^-1 A_w with A_w
        # symmetric, whose transpose is W (W^-1 A_w) W^-1 -- the same operator
        # conjugated by the row scale 1/W. The Jacobi diagonal is unchanged.
        self._adjoint_ops = None
        if adf is not None:
            self._adjoint_ops = [op.apply_transpose for op in self.ops]
        elif getattr(self.ops[0], "row_scale", None) is not None:
            self._adjoint_ops = [_conjugated_by_row_scale(op) for op in self.ops]
        if self._adjoint_ops is not None:
            self._adjoint_preconds = [neumann_preconditioner(
                apply_t, op.inv_diag, self._precond_degree)
                for apply_t, op in zip(self._adjoint_ops, self.ops)]

    def _linear_components(self, g, adjoint):
        if adjoint and self._adjoint_ops is not None:
            return self._adjoint_ops[g], self._adjoint_preconds[g]
        return super()._linear_components(g, adjoint)

    def _build_operators(self, grid, diffusion, sigma_t, removal, bc):
        if self.hybrid_mask is not None:
            raise ValueError("hybrid_mask has no effect on the diffusion solver "
                             "(diffusion has no higher moments); use an SP3/SDPN "
                             "solver to run transport on the masked subdomain")
        adf = self.adf
        if adf is not None:
            if len(adf) != 3 or any(len(pair) != 2 for pair in adf):
                raise ValueError("adf must contain three (low, high) face-array pairs")
            adf = tuple(tuple(self.xp.asarray(a) for a in pair) for pair in adf)
            for axis, pair in enumerate(adf):
                shape = list(grid.shape)
                shape[axis] -= 1
                expected = (self.n_groups, *shape)
                if any(a.shape != expected for a in pair):
                    raise ValueError(f"adf axis {axis} factors must have shape {expected}")
        self._bc = bc                        # for the coarse-mesh CMFD (_diffusion_cmfd)
        self.ops = [GroupOperator(self.xp, grid, diffusion[g], removal[g], bc=bc,
                                  active=self.active, mask_bc=self.mask_bc,
                                  symmetric=self.symmetric_operator,
                                  adf=None if adf is None else tuple((lo[g], hi[g]) for lo, hi in adf))
                    for g in range(self.n_groups)]

    def _initial_state(self):
        return [self.xp.ones(self.grid.shape, dtype=self.dtype)
                for _ in range(self.n_groups)]

    def _rhs(self, g, q0, adjoint=False):
        return q0

    def _phi(self, state_g, adjoint=False):
        return state_g


def _peek_base_args(args, kwargs):
    """(grid, bc, active, mask_bc) as _PowerIterationSolver.__init__ will see
    them -- for subclasses that must make per-problem decisions before calling
    super().__init__. Falls back to the defaults on a bad call signature (the
    real error is then raised by super().__init__ itself)."""
    sig = inspect.signature(_PowerIterationSolver.__init__)
    try:
        bound = sig.bind_partial(None, *args, **kwargs).arguments
    except TypeError:
        bound = {}
    return (bound.get("grid"), bound.get("bc", BC_ZERO_FLUX),
            bound.get("active"), bound.get("mask_bc", BC_VACUUM))


class SDPNEigenSolver(_PowerIterationSolver):
    """Multigroup simplified double-PN (SDPN) k-eigenvalue solver, order N in
    {1, 2, 3}, in the diffusive U-form of Carreno et al., Ann. Nucl. Energy 207
    (2024) 110675 (see :class:`~garnet.operator.SDPNGroupOperator`).

    The group state is the M = N+1 even-moment vector U; the block reaction
    matrix is non-symmetric (the double-PN closure), so the within-group solve
    runs on CG in a symmetrizing basis whenever the tables and boundary
    conditions admit one (see ``symmetrize`` below) and on GMRES otherwise. Successive orders match
    the degrees of freedom of SP3/SP5/SP7 respectively and, for strongly
    heterogeneous media, converge toward the transport solution from fewer
    moments. Order 1 is :class:`SDP1UEigenSolver`; use N = 2, 3 for the higher
    orders.
    """

    _order = 2
    _coeffs = None                 # None -> SDPN (operator default); _SPN_C -> SPN
    _g_coeffs = _SDPN_G            # Marshak boundary matrices for this family

    def __init__(self, *args, linear_solver: str | None = None,
                 marshak_vacuum: bool | None = None, symmetrize: bool | None = None,
                 spn_precondition: int | bool = 0,
                 anisotropic_scattering: bool = False, axial_diffusion_limit=None,
                 cavity=None, **kwargs):
        # cavity: a garnet.cavity.StreamingCavity (triangular prisms and extruded
        # meshes), which takes the coupled Marshak boundary
        self.cavity = cavity
        if cavity is not None:
            if not isinstance(cavity, StreamingCavity):
                raise TypeError("cavity must be a garnet.cavity.StreamingCavity")
            if marshak_vacuum is False or symmetrize:
                raise ValueError("a streaming cavity needs the coupled Marshak boundary: leave "
                                 "marshak_vacuum and symmetrize unset")
            if kwargs.get("hybrid_mask") is not None:
                raise ValueError("a streaming cavity does not combine with a hybrid mask")
            marshak_vacuum = True
            kwargs["active"] = cavity.outside(kwargs.get("active"))
        # axial_diffusion_limit: triangular prisms and 3-D meshes, see
        # garnet.tri.TriSDPNEigenSolver
        self.axial_diffusion_limit = axial_diffusion_limit
        if axial_diffusion_limit is not None and not getattr(self._moment_op_cls, "takes_axial_limit", False):
            raise ValueError("axial_diffusion_limit is for triangular prisms and meshes only")
        # anisotropic_scattering: True builds every
        # moment slot from the P_l removals Sigma_l = Sigma_t - Sigma_s,l
        # (D_0 = 1/(3 Sigma_1), D_i = 1/((4i+3) Sigma_{2i+1}), the reactions
        # from Sigma_{2m}) instead of the isotropic model (material D,
        # Sigma_l = Sigma_t for l >= 2). Valid for SPN and SDPN alike: the
        # SymPy derivation keeps a separate Sigma_l per Legendre order and
        # both families' tables come out free of them
        # (test_sdpn_derivation.py::test_tables_hold_for_per_order_cross_sections).
        # The SDP3 congruence (auto-CG) path assumes one Sigma_t field for
        # every higher moment, so anisotropic SDP3 runs the plain form.
        self._anisotropic = bool(anisotropic_scattering)
        # marshak_vacuum: vacuum-face treatment. None (default) applies the
        # exact moment-coupled Marshak condition -n.D grad U = (g (x) I) U, the
        # boundary of Carreno et al. (2024), wherever it is available and has a
        # vacuum face to act on (spn._marshak_applies: Cartesian GroupOperator
        # grids, triangular lattices since 2026-12-15 and unstructured meshes,
        # without a hybrid mask), and the per-moment Robin (alpha = 1/2)
        # term elsewhere. The coupled term breaks the symmetrizing transforms,
        # so symmetrize=True where it would apply raises unless
        # marshak_vacuum=False is passed explicitly (before 2026-12-15 it
        # silently switched to Robin: -315 pcm on a 24 cm two-group SDP2
        # core). False selects per-moment
        # Robin everywhere, the default before 2026-10-30, kept for comparison:
        # it is 52-73 pcm low on the leaky Brantley-Larsen core and depends on
        # the moment variables it is applied to
        # (vv/validation/carreno2024-sdpn). True requires Marshak.
        # Marshak makes every SDPN block non-symmetric (GMRES), which costs
        # SDP2 its CG path (about 6x slower on Brantley-Larsen); the SPN
        # family's Marshak g is symmetric and keeps CG.
        #
        # symmetrize (default auto): put the block in a symmetric basis so
        # the within-group solve runs on CG. Auto turns on the *diagonal
        # similarity* whenever the tables admit one (SDP1/SDP2; works with
        # every boundary type except Marshak). SDP3 admits no diagonal
        # similarity, so auto falls back to the full symmetrizing *congruence*
        # (CongruentSDPNOperator) whenever this problem's boundaries allow it
        # -- every face (and the active-mask boundary, if any) reflective or
        # zero-flux, e.g. C5G7; vacuum-Robin faces are moment-dependent and
        # break the symmetry, so those problems keep the plain non-symmetric
        # form. The SPN family is symmetric as-is -- including its Marshak g
        # -- and takes CG without any transform. linear_solver=None resolves
        # to "cg" for a symmetric block and "gmres" otherwise: GMRES's
        # monotone true-residual stop gives the Anderson-accelerated outer loop
        # a smooth map, whereas BiCGStab's irregular error stalled it (default
        # SDP3 on vacuum-bounded BIBLIS: NOT converged after 2000 outers with
        # BiCGStab, 30 outers with GMRES). An explicit "bicgstab" still works
        # (the outer loop then tightens its inner tolerance a decade).
        #
        # spn_precondition: for the blocks that stay non-symmetric (SDP3 with
        # vacuum faces, any SDPN order with Marshak), precondition BiCGStab/
        # GMRES with `spn_precondition` Neumann (damped-Jacobi) sweeps of the
        # matched-order standard-SPN block -- the symmetric operator that
        # differs from SDPN only in the closure rows of the c tables (same
        # D_i, same boundary structure; with Marshak it carries SPN's own
        # symmetric g). The sweeps are a fixed linear operator, so both
        # BiCGStab and right-preconditioned GMRES remain valid. 0/False = off
        # (plain Jacobi, the default); True = 2 sweeps. The block's moment
        # coupling makes undamped Jacobi non-contractive (lambda_max(D^-1 A)
        # > 2), which made odd sweep counts indefinite (degree 1 was 10x
        # WORSE than plain Jacobi); the sweeps are now damped automatically
        # (see linalg.neumann_preconditioner), so every count helps. 1-3
        # sweeps cut the Krylov applies by 40-60% (Brantley-Larsen SDP3/vacuum
        # and SDP2/Marshak, GMRES: 568 -> 347/328/264) but each sweep costs one
        # block apply, so on CPU it is roughly break-even with Jacobi; it is
        # aimed at GPU runs, where applies are
        # streaming kernels and the saved iterations remove global reductions
        # (cf. the same trade-off for precond_degree / Neumann-PCG).
        # Meaningless on a path that already runs symmetric/CG (the companion
        # lives in the untransformed basis), so that combination raises.
        hybrid = kwargs.get("hybrid_mask") is not None
        grid, bc, active, mask_bc = _peek_base_args(args, kwargs)
        if marshak_vacuum is None:
            marshak_vacuum = _marshak_applies(grid, bc, active, mask_bc,
                                              self._moment_op_cls, hybrid)
            if marshak_vacuum and symmetrize:
                raise ValueError(
                    "symmetrize=True cannot carry the coupled Marshak vacuum this "
                    "problem gets by default; pass marshak_vacuum=False as well for "
                    "the per-moment Robin vacuum on the symmetrized path, or leave "
                    "symmetrize unset to keep the Marshak vacuum")
        self.marshak_vacuum = bool(marshak_vacuum)
        coeffs = self._coeffs if self._coeffs is not None else _SDPN_C
        r = _diag_similarity(coeffs[self._order])
        identity = r is not None and all(abs(x - 1.0) < 1e-12 for x in r)
        # The symmetrizing congruence (SDP3 CG path) mixes the moments over the
        # whole domain, so it cannot carry a per-moment hybrid mask; the plain
        # non-symmetric block can. Diagonal-similarity symmetrization (SDP1/SDP2)
        # keeps the moments separable and stays compatible.
        if symmetrize is None:
            if r is not None:
                symmetrize = not identity and not self.marshak_vacuum
            elif hybrid or axial_diffusion_limit is not None:
                symmetrize = False              # the congruence mixes the moments' D
            else:
                symmetrize = (not self.marshak_vacuum and not self._anisotropic
                              and _congruence_available(self._order, grid, bc,
                                                        active, mask_bc,
                                                        coeffs=self._coeffs))
        if symmetrize and r is None and self._anisotropic:
            raise ValueError("the symmetrizing-congruence path assumes one "
                             "Sigma_t for every higher moment; anisotropic "
                             "scattering needs symmetrize=False")
        if axial_diffusion_limit is not None and symmetrize and r is None:
            raise ValueError("axial_diffusion_limit cannot use the symmetrizing-congruence "
                             "path (it mixes the moments' D); pass symmetrize=False")
        if hybrid and symmetrize and r is None:
            raise ValueError("hybrid_mask cannot use the symmetrizing-congruence "
                             "path (it mixes moments across the whole domain); "
                             "pass symmetrize=False for a hybrid SDP3 solve")
        self._symmetrize = bool(symmetrize)
        self._diag_sym = r is not None                # similarity vs congruence
        if self._symmetrize and self.marshak_vacuum:
            raise ValueError("symmetrize is incompatible with marshak_vacuum")
        symmetric = identity or self._symmetrize
        self._spn_precond = 2 if spn_precondition is True else int(spn_precondition)
        if self._spn_precond < 0:
            raise ValueError("spn_precondition must be a non-negative sweep count")
        if self._spn_precond and symmetric:
            raise ValueError("spn_precondition applies only to the "
                             "non-symmetric SDPN path; this block is "
                             "symmetric(-ized) and already runs CG")
        if linear_solver is None:
            linear_solver = "cg" if symmetric else "gmres"
        super().__init__(*args, linear_solver=linear_solver, **kwargs)
        if self._spn_precond:
            self.preconds = [neumann_preconditioner(op.apply, op.inv_diag,
                                                    self._spn_precond)
                             for op in self._precond_ops]
        # Adjoint solve of a non-symmetric block runs on its algebraic
        # transpose, so the Neumann preconditioner must sweep the transpose
        # too (the Jacobi diagonal is shared). The SPN companion is symmetric,
        # hence equally close to the SDPN block and to its transpose: reuse it.
        self._adjoint_preconds = None
        if not all(op.symmetric for op in self.ops):
            self._adjoint_preconds = (self.preconds if self._spn_precond else [
                neumann_preconditioner(op.apply_transpose, op.inv_diag,
                                       self._precond_degree)
                for op in self.ops])

    def _linear_components(self, g, adjoint):
        if adjoint and not self.ops[g].symmetric:
            return self.ops[g].apply_transpose, self._adjoint_preconds[g]
        return super()._linear_components(g, adjoint)

    def _build_operators(self, grid, diffusion, sigma_t, removal, bc):
        if not self.symmetric_operator:
            raise ValueError("symmetric_operator=False is diffusion-only")
        if self._symmetrize and not self._diag_sym:
            self.ops = [CongruentSDPNOperator(
                self.xp, grid, diffusion[g], sigma_t[g], removal[g],
                order=self._order, bc=bc, active=self.active,
                mask_bc=self.mask_bc, op_cls=self._moment_op_cls,
                coeffs=self._coeffs) for g in range(self.n_groups)]
            return
        bg = self._g_coeffs[self._order] if self.marshak_vacuum else None
        diffusion, sig_m = self._spn_moment_data(diffusion)
        limit = [None] * self.n_groups
        if self.axial_diffusion_limit is not None:
            from .tri import checked_axial_limit
            limit = checked_axial_limit(self.axial_diffusion_limit, self.n_groups, grid)
        walls = cavity_groups(self.cavity, self.n_groups, grid)
        self.ops = [SDPNGroupOperator(self.xp, grid, diffusion[g], sigma_t[g],
                                      removal[g], order=self._order, bc=bc,
                                      active=self.active, mask_bc=self.mask_bc,
                                      op_cls=self._moment_op_cls,
                                      coeffs=self._coeffs, boundary_g=bg,
                                      symmetrize=self._symmetrize,
                                      hybrid_mask=self.hybrid_mask,
                                      hybrid_confine=self.hybrid_confine,
                                      sigma_moments=sig_m[g], axial_limit=limit[g], **walls[g])
                    for g in range(self.n_groups)]
        if self._spn_precond:
            # Matched-order standard-SPN companion blocks (symmetric tables,
            # same D_i and boundary treatment) for the Neumann preconditioner.
            bg_spn = _SPN_G[self._order] if self.marshak_vacuum else None
            self._precond_ops = [SDPNGroupOperator(
                self.xp, grid, diffusion[g], sigma_t[g], removal[g],
                order=self._order, bc=bc, active=self.active,
                mask_bc=self.mask_bc, op_cls=self._moment_op_cls,
                coeffs=_SPN_C, boundary_g=bg_spn,
                hybrid_mask=self.hybrid_mask,
                hybrid_confine=self.hybrid_confine, sigma_moments=sig_m[g],
                axial_limit=limit[g], **walls[g])
                for g in range(self.n_groups)]

    def _spn_moment_data(self, diffusion):
        """(D_0 per group, {l: Sigma_l} per group) -- (diffusion, None) in the
        isotropic data model, else D_0 = 1/(3 Sigma_1) and the P_l removals
        l = 2 .. 2N+1 of :meth:`Fields.sigma_moment`."""
        G = self.n_groups
        if not self._anisotropic:
            return diffusion, [None] * G
        f = self.fields
        orders = range(2, 2 * (self._order + 1))
        tables = {l: f.sigma_moment(l) for l in orders}
        s1 = f.sigma_moment(1)
        return ([1.0 / (3.0 * s1[g]) for g in range(G)],
                [{l: tables[l][g] for l in orders} for g in range(G)])

    # Spatial stencil for each moment (overridden by the triangular solver).
    _moment_op_cls = None

    def _initial_state(self):
        M = self._order + 1
        state = []
        for _ in range(self.n_groups):
            u = self.xp.zeros((M,) + self.grid.shape, dtype=self.dtype)
            u[0] = 1.0
            state.append(u)
        return state

    def _state_from_flux(self, flux, adjoint):
        """The smallest moments whose scalar flux is ``flux``."""
        flux, state = self._shaped_flux(flux), []
        for g in range(self.n_groups):
            _, w = self._moment_weights(g, adjoint)
            size = sum(x * x for x in w)
            state.append(self.xp.stack([(x / size) * flux[g] for x in w]).astype(self.dtype))
        return state

    def _moment_weights(self, g, adjoint):
        """(source weights, flux read-out weights) of group g's block.

        Group coupling enters the block as the rank-one map src (x) phi0; its
        transpose is phi0 (x) src, so the adjoint swaps the two. For SDPN they
        genuinely differ (SDP2: src = c1[:, 0], phi0 = c1[0, :]).
        """
        op = self.ops[g]
        if adjoint:
            return op.phi0_weights, op.src_weights
        return op.src_weights, op.phi0_weights

    def _rhs(self, g, q0, adjoint=False):
        # Isotropic source (fission/k + in-scatter into phi0) distributed over
        # the moment rows by the first column of c^(1).
        w, _ = self._moment_weights(g, adjoint)
        M = self._order + 1
        rhs = self.xp.empty((M,) + self.grid.shape, dtype=self.dtype)
        for i in range(M):
            rhs[i] = w[i] * q0
            # Hybrid: confine the higher-moment source to the subdomain so those
            # moments stay exactly zero (pure diffusion) outside it. The
            # adjoint carries this mask on the read-out instead (transpose).
            if i > 0 and self.hybrid_mask is not None and not adjoint:
                rhs[i] = rhs[i] * self.hybrid_mask
        return rhs

    def _phi(self, state_g, adjoint=False):
        _, w = self._moment_weights(0, adjoint)
        phi = w[0] * state_g[0]
        for j in range(1, len(w)):
            if w[j] != 0.0:
                u = state_g[j]
                if adjoint and self.hybrid_mask is not None:
                    u = self.hybrid_mask * u
                phi = phi + w[j] * u
        return phi


class SDP1UEigenSolver(SDPNEigenSolver):
    """SDP1 k-eigenvalue solver in the unified U-form (2-moment block): the
    order-1 member of the SDP_N family and a model's ``"sdp1"`` (2026-12-15).
    It carries the coupled Marshak vacuum by default wherever it is available
    (non-symmetric there, GMRES)."""

    _order = 1


class SDP2EigenSolver(SDPNEigenSolver):
    """Simplified double-P2 (SDP2) k-eigenvalue solver -- 3-moment block, the
    degrees of freedom of SP5. See :class:`SDPNEigenSolver`."""

    _order = 2


class SDP3EigenSolver(SDPNEigenSolver):
    """Simplified double-P3 (SDP3) k-eigenvalue solver -- 4-moment block, the
    degrees of freedom of SP7. See :class:`SDPNEigenSolver`."""

    _order = 3


class SPNEigenSolver(SDPNEigenSolver):
    """Standard simplified-PN (SPN) k-eigenvalue solver in the unified U-form,
    order N in {1, 2, 3} = SP3/SP5/SP7. Same block machinery as
    :class:`SDPNEigenSolver` with the standard SPN coefficient matrices, so SP5
    and SP7 -- which garnet otherwise lacks -- come for free and enable the
    matched-DoF SPN-vs-SDPN comparison of Carreno et al. (2024): SP3/SDP1,
    SP5/SDP2, SP7/SDP3."""

    _coeffs = _SPN_C
    _g_coeffs = _SPN_G


class SP1EigenSolver(SPNEigenSolver):
    """Standard SP1 k-eigenvalue solver (1-moment block) -- the P1/diffusion
    equation run through the general U-form machinery, so it must reproduce
    :class:`DiffusionEigenSolver` exactly (same D = 1/(3 Sigma_1), removal and
    boundary law; with marshak_vacuum=True the coupled condition degenerates
    to the same alpha = 1/2 Robin term). Exists as the order-0 member of the
    SPN family for like-for-like hierarchy comparisons and as an end-to-end
    consistency check of the block machinery."""

    _order = 0


class SP3UEigenSolver(SPNEigenSolver):
    """Standard SP3 k-eigenvalue solver in the unified U-form (2-moment block):
    the order-1 member of the SPN family and a model's ``"sp3"`` (Cartesian
    and triangular, 2026-12-15), with the coupled Marshak vacuum by default
    wherever it is available."""

    _order = 1


class SP5EigenSolver(SPNEigenSolver):
    """Standard SP5 k-eigenvalue solver (3-moment block)."""

    _order = 2


class SP7EigenSolver(SPNEigenSolver):
    """Standard SP7 k-eigenvalue solver (4-moment block)."""

    _order = 3


def _moment_block_matrix(op):
    """The within-group block of a mesh SP_N/SDP_N operator as a sparse matrix,
    unknowns moment by moment: two-point leakage, removal, moment coupling and
    the coupled vacuum. The non-orthogonal correction is left out."""
    import scipy.sparse as sp
    M, n = op.M, op.moments[0]._tpfa.diag.size
    rows, cols, vals = [], [], []

    def add(i, j, r, c, v):
        rows.append(i * n + r)
        cols.append(j * n + c)
        vals.append(np.asarray(asnumpy(v), float).ravel())
    cells = np.arange(n)
    for i, moment in enumerate(op.moments):
        t = moment._tpfa
        nbr = asnumpy(t.nbr)
        add(i, i, cells, cells, t.diag)
        add(i, i, np.tile(cells, len(nbr)), nbr.ravel(), -t.w_ell)
    for (i, j), a in op.coupling.items():
        add(i, j, cells, cells, a)
    for index, K in op.marshak or ():
        c = cells.reshape(op.moments[0].shape)[tuple(
            asnumpy(k) if hasattr(k, "shape") else k for k in index)
            if isinstance(index, tuple) else asnumpy(index)].ravel()
        for i in range(M):
            for j in range(M):
                add(i, j, c, c, K[:, i, j])
    return sp.csc_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                         shape=(M * n, M * n))


def _lu_preconditioners(op):
    """(forward, transposed) application of the LU of :func:`_moment_block_matrix`,
    factorized and solved on the host."""
    from scipy.sparse.linalg import splu
    lu = splu(_moment_block_matrix(op), permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.01,
              options=dict(SymmetricMode=True))
    xp = op.xp

    def make(trans):
        def apply(r, out=None, scratch=None):
            z = lu.solve(np.asarray(asnumpy(r), float).reshape(-1), trans=trans)
            z = xp.asarray(z.reshape(r.shape), dtype=r.dtype)
            if out is None:
                return z
            out[...] = z
            return out
        return apply
    return make("N"), make("T")


class _MeshSolverMixin:
    """Mesh setup and explicit capability gates for the shared drivers.

    ``block_preconditioner`` (SP_N/SDP_N): "jacobi", or "lu", a sparse LU per
    group of the block without its non-orthogonal correction, on the host.
    "auto" (default): "lu" on 2-D meshes up to :attr:`LU_MAX_UNKNOWNS`
    unknowns per group, "jacobi" with a ``precond_degree``. With thin cells
    next to large ones (0.02 cm rings in B4C, HP-MR) Jacobi does not converge.
    On a GPU too the LU, on the host, is the faster one: 5 to 18 times on the
    2-D HP-MR with 7,000 to 44,000 cells (GH200, 2026-12-31). Same answer either way."""

    LU_MAX_UNKNOWNS = 1_000_000

    def _split_operators(self, parts):
        """Group solves by :func:`garnet.linalg.split_solve`, forward and adjoint, with ``parts`` the
        operators without the non-orthogonal correction (None or nonsymmetric ones: not)."""
        if parts is not None and all(getattr(part, "symmetric", False) for part in parts):
            self._symmetric_parts = [(part.apply, part.inv_diag, neumann_preconditioner(
                part.apply, part.inv_diag, self._precond_degree)) for part in parts]

    def _use_block_lu(self, choice, grid):
        if choice not in ("auto", "jacobi", "lu"):
            raise ValueError("block_preconditioner must be 'auto', 'jacobi' or 'lu'")
        if not isinstance(self, SDPNEigenSolver) or not hasattr(self.ops[0], "moments"):
            if choice == "lu":
                raise ValueError("block_preconditioner='lu' is for mesh SP_N/SDP_N")
            return False
        if choice != "auto":
            return choice == "lu"
        return (np.shape(grid.mesh.centroid)[-1] == 2 and self._precond_degree == 0
                and self.ops[0].M * grid.n_cells <= self.LU_MAX_UNKNOWNS)

    def __init__(self, mesh, materials, cell_material=None, *,
                 boundary_conditions=None, bc=None, material_map=None,
                 block_preconditioner="auto", **kwargs):
        face_df = kwargs.pop("face_df", None)
        boundary_df = kwargs.pop("boundary_df", None)
        if (face_df is not None or boundary_df is not None) and not isinstance(self, DiffusionEigenSolver):
            raise ValueError("mesh moment discontinuity factors are unsupported; scalar DF is diffusion-only")
        if kwargs.get("active") is not None or kwargs.get("hybrid_mask") is not None or kwargs.get("hybrid_confine", False):
            raise ValueError("mesh active/hybrid masks are unsupported; classify exposed faces explicitly")
        if kwargs.pop("df", None) is not None or kwargs.pop("bcf", None) is not None:
            raise ValueError("mesh moment discontinuity factors are unsupported (DF-off only)")
        if kwargs.get("spn_precondition", 0):
            raise ValueError("mesh SPN companion preconditioning is not yet verified")
        if boundary_conditions is not None and bc is not None:
            raise ValueError("pass boundary_conditions or bc, not both")
        specs = boundary_conditions if boundary_conditions is not None else bc
        # A MeshGrid keeps its own non-orthogonal correction setting; a bare
        # Mesh gets the correction, as UnstructuredDiffusionSolver (the plain
        # two-point scheme is inconsistent on a skewed mesh: -1813 pcm on a
        # jittered triangulation); MeshGrid(..., nonorthogonal_correction=False)
        # is the explicit opt-in to the plain scheme.
        if isinstance(mesh, MeshGrid):
            grid = (mesh if specs is None else
                    MeshGrid(mesh.mesh, specs, mesh.nonorthogonal_correction))
        elif isinstance(mesh, Mesh):
            grid = MeshGrid(mesh, "vacuum" if specs is None else specs,
                            nonorthogonal_correction=True)
        else:
            raise TypeError("mesh solver expects a Mesh or MeshGrid")
        split = None
        if (grid.nonorthogonal and not isinstance(self, DiffusionEigenSolver)
                and kwargs.get("linear_solver") in (None, "gmres")):
            kwargs["linear_solver"] = "gmres"          # the correction is nonsymmetric
            split = []                                 # ... and CG on the rest preconditions it
        self._two_point = split
        if cell_material is not None and material_map is not None:
            raise ValueError("pass cell_material or material_map, not both")
        mapping = cell_material if cell_material is not None else material_map
        if mapping is not None:
            mapping = np.asarray(mapping)
            if mapping.size != grid.n_cells:
                raise ValueError("cell_material must have one entry per mesh cell")
            mapping = mapping.reshape(grid.shape)
        if isinstance(self, SDPNEigenSolver):
            coeffs = self._coeffs if self._coeffs is not None else _SDPN_C
            if self._order not in coeffs:
                raise ValueError(f"order must be one of {sorted(coeffs)}")
            if kwargs.get("symmetrize") and _diag_similarity(coeffs[self._order]) is None:
                raise ValueError("mesh symmetrizing congruence lacks integrated reaction/source weighting")
        super().__init__(grid, materials, material_map=mapping,
                         bc=grid.boundary_conditions, **kwargs)
        if self._linsolve is pcg and any(not op.symmetric for op in self.ops):
            raise ValueError("CG cannot solve a nonsymmetric mesh operator (unequal face factors "
                             "or the non-orthogonal correction); use linear_solver='gmres' "
                             "or 'bicgstab'")
        self.block_preconditioner = "jacobi"
        if self._use_block_lu(block_preconditioner, grid):
            self.block_preconditioner = "lu"
            pairs = [_lu_preconditioners(op) for op in self.ops]
            self.preconds = [p[0] for p in pairs]
            if self._adjoint_preconds is not None:
                self._adjoint_preconds = [p[1] for p in pairs]
        elif block_preconditioner == "auto" and self._two_point:
            self._split_operators(self._two_point)
        del self._two_point
        # Adjoints solve the exact algebraic transpose. The volume weights are
        # cell-diagonal and commute with the cell-local fission and scattering
        # blocks, so the transposed source needs no extra weight.
        self._mesh_adjoint_verified = True


class MeshDiffusionEigenSolver(_MeshSolverMixin, DiffusionEigenSolver):
    """Integrated mesh diffusion; flux shape is ``(G, n_cells)``.

    The mesh runs in the structured-solver framework: material maps, per-cell
    blends (``mix_material``, ``mix_weight``: linear cross sections, harmonic
    D), ``xs_update``, and the initial state of
    :class:`garnet.transient.TransientSolver` (with
    ``group_operator=MeshGroupOperator``).

    ``face_df`` has shape ``(G,n_interior_faces,2)`` in face i/j order;
    ``boundary_df`` has shape ``(G,n_boundary_faces)``. Both default to ones.
    Factors are finite and positive. Unequal face factors, or the
    non-orthogonal correction, make the operator nonsymmetric; the default
    linear solver is then GMRES, otherwise CG.
    ``bcf`` (G, n_cells) multiplies the Robin coefficient of every boundary
    face by its owner cell's value (the boundary factors of
    :func:`garnet.sph.sph_bcf_correct`); it and ``boundary_df`` multiply.

    A bare :class:`~garnet.mesh.Mesh` gets the non-orthogonal correction, as
    :class:`~garnet.mesh.UnstructuredDiffusionSolver`; a
    :class:`~garnet.mesh.MeshGrid` keeps its own setting
    (``nonorthogonal_correction=False`` is the plain two-point scheme). On a
    non-orthogonal mesh the implicit correction makes the operator
    nonsymmetric, and the default linear solver is GMRES ("gmres": flexible, preconditioned by
    CG on the symmetric part, :func:`garnet.linalg.split_solve`; the function
    :func:`garnet.linalg.gmres` itself gives the plain one). The adjoint solves with
    the exact transpose of every nonsymmetric operator. For steady solves
    :class:`~garnet.mesh.UnstructuredDiffusionSolver` is the faster path
    (lagged correction, CG).
    """

    def __init__(self, mesh, materials, cell_material=None, *, face_df=None,
                 boundary_df=None, linear_solver=None, bcf=None, axial_diffusion_limit=None,
                 cavity=None, **kwargs):
        from .mesh import _mesh_df
        self.cavity = cavity                                    # a garnet.cavity.StreamingCavity
        self.axial_diffusion_limit = axial_diffusion_limit      # as TriDiffusionEigenSolver's
        raw_mesh = mesh.mesh if isinstance(mesh, MeshGrid) else mesh
        if not isinstance(raw_mesh, Mesh):
            raise TypeError("mesh solver expects a Mesh or MeshGrid")
        G = materials.n_groups if isinstance(materials, Material) else materials[0].n_groups
        self.face_df = _mesh_df(face_df, (G, len(raw_mesh.faces), 2), "face_df")
        self.boundary_df = _mesh_df(boundary_df, (G, len(raw_mesh.bfaces)), "boundary_df")
        if bcf is not None:
            bcf = np.asarray(asnumpy(bcf), dtype=float)
            if bcf.shape != (G, raw_mesh.n_cells):
                raise ValueError(f"bcf must be (G, n_cells) = {(G, raw_mesh.n_cells)}, "
                                 f"got {np.shape(bcf)}")
            if np.any(bcf < 0) or not np.all(np.isfinite(bcf)):
                raise ValueError("bcf must be finite and non-negative")
        self.bcf = bcf
        if not isinstance(mesh, MeshGrid):
            # a bare Mesh: the corrected grid now (the default solver depends
            # on whether it is non-orthogonal), with the boundary given
            specs, bc_given = kwargs.pop("boundary_conditions", None), kwargs.pop("bc", None)
            if specs is not None and bc_given is not None:
                raise ValueError("pass boundary_conditions or bc, not both")
            specs = specs if specs is not None else bc_given
            mesh = MeshGrid(raw_mesh, "vacuum" if specs is None else specs,
                            nonorthogonal_correction=True)
        nonsymmetric = (bool(np.any(self.face_df[..., 0] != self.face_df[..., 1]))
                        or mesh.nonorthogonal)
        default = linear_solver is None or linear_solver == "gmres"
        if linear_solver is None:
            # GMRES for a nonsymmetric operator: BiCGSTAB stalled the
            # Anderson outer loop on the SDP_N path (SDP3, BIBLIS)
            linear_solver = "gmres" if nonsymmetric else "cg"
        if nonsymmetric and get_linear_solver(linear_solver) is pcg:
            raise ValueError("CG cannot solve a nonsymmetric mesh diffusion operator (unequal face "
                             "factors or the non-orthogonal correction); use gmres or bicgstab")
        super().__init__(mesh, materials, cell_material, linear_solver=linear_solver, **kwargs)
        if default and mesh.nonorthogonal:
            self._split_operators([getattr(op, "symmetric_part", None) for op in self.ops])
        # TPFA adjoints solve the exact algebraic transpose. The volume weights
        # are cell-diagonal and commute with the cell-local fission and
        # scattering blocks, so the transposed source needs no extra weight.
        self._mesh_adjoint_verified = True

    def _build_operators(self, grid, diffusion, sigma_t, removal, bc):
        from .tri import checked_axial_limit
        bcf = self.bcf
        limit = checked_axial_limit(self.axial_diffusion_limit, self.n_groups, grid)
        self._transpose_preconds = None
        walls = cavity_groups(self.cavity, self.n_groups, grid)
        self.ops = [MeshGroupOperator(self.xp, grid, diffusion[g], removal[g], bc=bc,
                                      symmetric=self.symmetric_operator,
                                      face_df=self.face_df[g], boundary_df=self.boundary_df[g],
                                      bcf=None if bcf is None else bcf[g],
                                      axial_limit=None if limit is None else limit[g], **walls[g])
                    for g in range(self.n_groups)]

    def _linear_components(self, g, adjoint):
        op = self.ops[g]
        if adjoint and not op.symmetric:
            if getattr(self, "_transpose_preconds", None) is None:
                self._transpose_preconds = [neumann_preconditioner(
                    o.apply_transpose, o.inv_diag, self._precond_degree) for o in self.ops]
            return op.apply_transpose, self._transpose_preconds[g]
        return super()._linear_components(g, adjoint)

    def boundary_leakage(self, g, phi, region_map, n_regions):
        """Leakage of group g through the boundary faces of each region, (n_regions,), as
        :meth:`garnet.mesh.UnstructuredDiffusionSolver.boundary_leakage`."""
        from .backend import asnumpy as host
        phi, own = np.asarray(host(phi), dtype=float).reshape(-1), self.grid.boundary_owner
        return np.bincount(np.asarray(region_map).reshape(-1)[own], minlength=int(n_regions),
                           weights=np.asarray(host(self.ops[g].boundary_weight)).reshape(-1) * phi[own]).astype(float)


class _TwoPointOperator(MeshGroupOperator):
    """The mesh operator without its non-orthogonal correction."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **dict(kwargs, nonorthogonal_correction=False))


class MeshSDPNEigenSolver(_MeshSolverMixin, SDPNEigenSolver):
    """General integrated mesh SDPN using the existing coefficient tables.

    ``order=1`` is SDP1, ``order=2`` SDP2 and ``order=3`` SDP3. The last
    supports only the plain nonsymmetric path. The coupled Marshak vacuum is
    the default on a mesh (``marshak_vacuum=None``, as on the other grids);
    ``marshak_vacuum=False`` selects the per-moment Robin term.
    """

    _moment_op_cls = MeshGroupOperator

    def __init__(self, *args, order=1, **kwargs):
        self._order = order
        super().__init__(*args, **kwargs)

    def _build_operators(self, *args):
        if self._two_point is not None and np.shape(args[0].mesh.centroid)[-1] == 3:   # in 2-D a block LU
            self._moment_op_cls = _TwoPointOperator
            super()._build_operators(*args)
            self._two_point = self.ops
            del self._moment_op_cls                    # the class's own again
        super()._build_operators(*args)


class MeshSPNEigenSolver(MeshSDPNEigenSolver):
    """General integrated mesh SPN: order 0/1/2/3 gives SP1/SP3/SP5/SP7."""

    _coeffs = _SPN_C
    _g_coeffs = _SPN_G


class MeshSP1EigenSolver(MeshSPNEigenSolver):
    """One-moment mesh SP1, equivalent to integrated mesh diffusion."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, order=0, **kwargs)


class MeshSP3EigenSolver(MeshSPNEigenSolver):
    """Mesh SP3 through the general order-1 SPN block (coupled Marshak ready)."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, order=1, **kwargs)


class MeshSDP1EigenSolver(MeshSDPNEigenSolver):
    """Mesh SDP1 through the general order-1 SDPN block."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, order=1, **kwargs)
