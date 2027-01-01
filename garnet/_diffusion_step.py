"""Implicit multigroup endpoint solve, separate from time-step acceptance."""

from dataclasses import dataclass

import numpy as np

from . import kernels
from .linalg import CoreVectors, FGMRESWorkspace, core_cells
from .multigroup import (AdjointCoarseCorrectionPreconditioner,
                         EnergyGroupGaussSeidelPreconditioner,
                         MultigroupStepOperator)


def map_kinetic_fields(fields, kinetics, step_width, dtype):
    """Map family fractions and inverse speeds through the material geometry."""
    scalar = dtype.type
    if kinetics.beta.ndim == 2:
        # Delayed fractions follow fission production in a mixed cell.
        beta = [fields.map_table_fission_weighted(kinetics.beta[:, family])
                for family in range(kinetics.n_families)]
    else:
        beta = [scalar(value) for value in kinetics.beta]
    if kinetics.velocities.ndim == 2:
        inverse_velocity_dt = [fields.map_table(
            1.0 / (kinetics.velocities[:, group] * step_width))
            for group in range(kinetics.velocities.shape[-1])]
    else:
        inverse_velocity_dt = [scalar(1.0 / (velocity * step_width))
                               for velocity in kinetics.velocities]
    return beta, inverse_velocity_dt


def time_weights(scheme, step, inverse_velocity_dt, *, transformed):
    """Diagonal time shift and the matching carried-history source weight."""
    diagonal = [scheme.a0(step) * inverse for inverse in inverse_velocity_dt]
    history = ([scheme.history_factor(step) * inverse
                for inverse in inverse_velocity_dt] if transformed else diagonal)
    return diagonal, history


@dataclass
class EndpointSolution:
    flux: object
    outer_iterations: int
    inner_iterations: int
    workspace: FGMRESWorkspace

    @property
    def workspace_bytes(self):
        return sum(array.nbytes for array in (
            self.workspace.x, self.workspace.r, self.workspace.w,
            self.workspace.V, self.workspace.Z))


class MonolithicDiffusionStep:
    """Loss, scattering and implicit fission for one set of step coefficients.

    Precursor elimination makes the endpoint equation linear. Accepted flux
    and precursor history enter only through the fixed RHS; the block and
    group preconditioner can be reused until coefficients change.
    """

    ROUNDING = 4.0

    def __init__(self, operators, fields, emission_weights, k0, *, rhs_weight,
                 group_batch, options, precond_degree, drift=None, run=None, active=None):
        self.run = self if run is None else run     # lives as long as the run: warns once
        self.options = options
        # Moving precursors: drift(S) -> per-group D(S) - D(0), the delayed
        # emission linear in the fission source S, eliminated into the
        # operator (the step stays linear, now non-symmetric); the diffusion
        # blocks remain the preconditioner.
        self.drift = drift
        self.rhs_weight = rhs_weight
        self.active = active                # the core's cells: the Krylov vectors hold no others
        self.vectors = None
        self.block = MultigroupStepOperator(
            operators, fields.sigma_s, fields.nu_sigma_f, emission_weights, k0,
            rhs_weight=rhs_weight, group_batch=group_batch)
        self.preconditioner = EnergyGroupGaussSeidelPreconditioner(
            self.block,
            scatter_sweeps=int(options.get("scatter_sweeps", 3)),
            include_fission=False,
            inner_rtol=float(options.get("inner_rtol", 1e-3)),
            inner_atol=float(options.get("inner_atol", 0.0)),
            inner_maxiter=int(options.get("inner_maxiter", 300)),
            anderson_depth=int(options.get("energy_anderson", 0)),
            inner_fixed_relaxations=int(options.get("inner_fixed_relaxations", 0)),
            precond_degree=int(options.get("precond_degree", precond_degree)))

    def solve(self, flux, carried_flux, history_weights, delayed_sources, *,
              tolerance, t=None, workspace=None, coarse_adjoint=None):
        """The endpoint flux at time ``t``. Raises
        :class:`~garnet.transient.StepNotConverged` when FGMRES runs out of
        iterations, which an adaptive march retries narrower."""
        from .transient import (StepNotConverged, _single_precision_hint,
                                _warn_of_step_rounding)
        options = self.options
        maxiter = int(options.get("maxiter", 300))
        restart = int(options.get("restart", 30))
        if self.vectors is None:
            self.vectors = CoreVectors(self.block.xp, flux.shape[1:],
                                       core_cells(self.active, self.block.xp))
        if not self.vectors.fits(workspace, flux, restart):
            workspace = self.vectors.workspace(flux, restart, operator_out=True)
        rhs = self.block.fixed_rhs(history_weights, carried_flux, delayed_sources)
        self.preconditioner.reset_stats()
        preconditioner = self.preconditioner
        if coarse_adjoint is not None:
            # Recalibrate the amplitude correction to the latest forward shape.
            preconditioner = AdjointCoarseCorrectionPreconditioner(
                self.block, preconditioner, flux, coarse_adjoint)
        # No solve gets below the rounding of the operator's own product,
        # eps |D| |x| to a small factor: a tolerance tighter than that
        # (tol_step below about 1e-11) ran out of iterations at up to 8 times
        # its target.
        xp = self.block.xp
        product = float(xp.sqrt(xp.sum((flux / self.block.inv_diag) ** 2)))
        rounding = self.ROUNDING * float(np.finfo(flux.dtype).eps) * product
        if flux.dtype != np.float64:
            _warn_of_step_rounding(self.run, flux.dtype, product, float(xp.linalg.norm(rhs)),
                                   0.0 if t is None else t)
        try:
            solved, iterations = self.vectors.fgmres(
                self.block.apply if self.drift is None else self._apply_with_drift,
                rhs, flux, self.block.inv_diag, precond=preconditioner,
                rtol=float(options.get("rtol", max(0.1 * tolerance, 1e-12))),
                atol=max(float(options.get("atol", 0.0)), rounding),
                restart=restart, maxiter=maxiter, workspace=workspace)
        except RuntimeError as error:
            at = "" if t is None else f" at t={t:g} s"
            raise StepNotConverged(f"time step{at}: {error}{_single_precision_hint(flux.dtype)}",
                                   t=t, sweeps=maxiter) from error
        return EndpointSolution(solved, iterations,
                                self.preconditioner.stats.inner_iterations,
                                workspace)

    def _apply_with_drift(self, value, out=None):
        """The block product minus the drift's emission linear in S(value)."""
        out = self.block.apply(value, out=out)
        source = self.block.fission_source(value).copy()      # may be a buffer
        for g, extra in enumerate(self.drift(source)):
            if np.ndim(extra):
                out[g] -= extra if self.rhs_weight is None else self.rhs_weight * extra
        return out


class FixedPointOwner:
    """What :class:`garnet._step_kernel.FixedPointDriver` reads from and counts
    on its stepper, for the diffusion step (whose march is not a
    KineticsStepper): the same constants, and the safeguards that acted."""

    def __init__(self):
        from .kinetics_stepper import KineticsStepper as shared
        self.CYCLE_SWEEPS = shared.CYCLE_SWEEPS
        self.REFLECT_RATIO = shared.REFLECT_RATIO
        self.FALLBACK_CLAMPS = shared.FALLBACK_CLAMPS
        self._relaxed_rebalance = shared._relaxed_rebalance
        self.cycle_switches = self.rebalance_relaxations = 0
        self.anderson_restarts = self.rebalance_fallbacks = 0

    def counts(self):
        return dict(cycle_switches=self.cycle_switches,
                    rebalance_relaxations=self.rebalance_relaxations,
                    rebalance_fallbacks=self.rebalance_fallbacks,
                    anderson_restarts=self.anderson_restarts)


class DiffusionStepAdapter:
    """One fixed-point diffusion step: the sweep, the whole-core emission and
    the rescaling, for the loop of ``TransientSolver`` and for the shared
    :class:`~garnet._step_kernel.FixedPointDriver` alike (its adapter and,
    with ``refresh``/``dsrc``, its source). A sweep is ``n_sub`` Gauss-Seidel
    passes over the groups with the fission source held fixed; ``phi`` (the
    march's own list, or the views of the batch's stack) is updated in place.
    Built per step; holds the step's operators and sources."""

    def __init__(self, solver, phi, ops, preconds, fallback_preconds, workspaces, lin_kw, *,
                 carried_flux, time_history_weight, fission_weights, emission_weight,
                 rhs_weight, sigma_s, batch, n_sub, fission_source, delayed, count_inner):
        self.solver, self.xp, self.phi = solver, solver.xp, phi
        self.ops, self.preconds = ops, preconds
        self.lin_kw, self.batch, self.n_sub = lin_kw, batch, n_sub
        self.carried_flux, self.time_history_weight = carried_flux, time_history_weight
        self.fission_weights, self.emission_weight = fission_weights, emission_weight
        self.rhs_weight = rhs_weight
        self.rhs_scale = rhs_weight if rhs_weight is not None else 1.0
        self.sigma_s = sigma_s
        self._fission_source, self._delayed, self._count = fission_source, delayed, count_inner
        self.dsrc = None
        self.group_kw = []
        for g in range(len(phi)):
            kw = {} if workspaces is None else {"workspace": workspaces[g]}
            if fallback_preconds is not None:
                kw.update(fallback_precond=fallback_preconds[g], residual_replace_every=32)
            kw.update(lin_kw)      # an expert override in linsolve_kwargs wins
            self.group_kw.append(kw)

    def refresh(self, S):
        """The delayed source per group for the iterate S (constant within
        the step unless the fuel moves)."""
        self.dsrc = self._delayed(S)

    def sweep(self, S, dsrc, rtol):
        """Every group with the fission source S; returns G(S) = nuSigma_f
        phi / k0 of the swept flux."""
        xp, phi, batch, G = self.xp, self.phi, self.batch, len(self.phi)
        for _ in range(self.n_sub):
            for g in range(G):
                q = xp.asarray(self.time_history_weight[g] * self.carried_flux[g]
                               + self.fission_weights[g] * S + dsrc[g],
                               dtype=self.solver.dtype)
                if batch is not None:
                    # One kernel for the whole in-scatter row. The flux
                    # stack is updated in place group by group below, so
                    # this reads the new flux for g' < g and the old one
                    # for g' > g -- the same Gauss-Seidel sweep.
                    kernels.group_accumulate(xp, q, batch["scatter_to_from"][g], batch["phi"])
                else:
                    for source_group in range(G):
                        s = self.sigma_s[source_group][g]
                        if source_group != g and s is not None:
                            q += s * phi[source_group]
                if self.rhs_weight is not None:
                    q = q * self.rhs_weight
                op = self.ops[g]
                sol, n_it = self.solver._linsolve(op.apply, q, phi[g], op.inv_diag, xp,
                                                  rtol=rtol, precond=self.preconds[g],
                                                  **self.group_kw[g])
                if batch is None:
                    phi[g] = sol
                else:
                    phi[g][...] = sol       # write back into the stack
                self._count(n_it)
        return self._fission_source()

    def emission(self, x):
        return float(self.xp.sum(self.emission_weight * x * self.rhs_scale))

    def rescale(self, factor):
        for g in range(len(self.phi)):
            self.phi[g] *= factor

    def coarse(self, G_S, change):
        return None

    def trace(self, sweep, change, amplitude, t0):
        pass
