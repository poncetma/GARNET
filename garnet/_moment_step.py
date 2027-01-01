"""The SP_N/SDP_N time step solved as one linear system.

With the precursors eliminated the end-of-step equations are linear in the
moment state U (groups, moment rows, cells):

    (A_g + a0 theta T) U_g - w_src [sum_g' Sigma_s(g'->g) phi0_g' + w_fis,g F U / k0] = b_g,

b the carried time source and the decay of the carried precursors (moving fuel:
the delayed emission has a part linear in F U besides, taken into the operator).
:func:`solve_moment_step` runs flexible GMRES on it, preconditioned by
Gauss-Seidel passes over the groups' moment blocks (scattering only) and a
rank-one correction of the whole-core amplitude. The fixed point
(garnet._step_kernel.FixedPointDriver) iterates on the fission source instead
and contracts like the prompt multiplication factor, near 1.
"""

from __future__ import annotations

import numpy as np

from .linalg import CoreVectors, core_cells

OPTIONS = {"scatter_sweeps", "inner_rtol", "inner_maxiter", "rtol", "restart", "maxiter",
           "coarse_correction"}


def checked_options(options):
    options = dict(options or {})
    unknown = sorted(set(options) - OPTIONS)
    if unknown:
        raise ValueError(f"unknown multigroup_kwargs: {unknown} (SP_N/SDP_N take "
                         f"{sorted(OPTIONS)})")
    return options


class MomentStepSystem:
    """Operator, right-hand side and preconditioner of one step, from the
    stepper's adapter (``garnet.spn_stepper._SDPNStepAdapter``)."""

    def __init__(self, adapter, source, options):
        self.a, self.source, self.st, self.xp = adapter, source, adapter.stepper, adapter.xp
        self.sweeps = int(options.get("scatter_sweeps", 3))
        self.inner_rtol = float(options.get("inner_rtol", 1e-2))
        self.inner_maxiter = int(options.get("inner_maxiter", 300))
        self.row = np.asarray(self.st._p0_row, dtype=float)
        self.fixed = [d for d in source.dsrc]             # moving fuel: D(0)
        self.mode = None

    def _spread(self, q):
        """An isotropic source on the moment rows."""
        st = self.st
        if st._src_w is not None:
            q = q * st._src_w
        return self.xp.stack([w * q for w in st._w_src])

    def _scatter(self, g, phi0, groups):
        q = None
        for gf in groups:
            s = self.a.fields.sigma_s[gf][g]
            if gf != g and s is not None:
                q = s * phi0[gf] if q is None else q + s * phi0[gf]
        return q

    def fission(self, U):
        st = self.st
        return self.a.fields.fission_source([st._phi0_of(u) for u in U]) / st.k0

    def rhs(self):
        """The fixed source: carried time source and precursor decay."""
        xp, st = self.xp, self.st
        out = xp.zeros_like(xp.stack(list(st._U)))
        for g in range(st.G):
            if np.ndim(self.fixed[g]):
                out[g] = self._spread(self.fixed[g])
            for i, row in enumerate(self.a.tsrc[g]):
                if row is not None:
                    out[g][i] += row
        return out

    def apply(self, U):
        xp, st, a = self.xp, self.st, self.a
        phi0 = [st._phi0_of(u) for u in U]
        S = a.fields.fission_source(phi0) / st.k0
        moving = None
        if self.source.drift_now:
            self.source.refresh(S)                        # D(S)
            moving = self.source.dsrc
        out = xp.empty_like(U)
        for g in range(st.G):
            q = a.w_fis[g] * S
            s = self._scatter(g, phi0, range(st.G))
            if s is not None:
                q = q + s
            if moving is not None and np.ndim(moving[g]):
                q = q + (moving[g] - self.fixed[g])
            out[g] = a.ops[g].apply(U[g]) - self._spread(q)
        return out

    def group_sweeps(self, r):
        """Gauss-Seidel over the groups for loss plus scattering, from zero."""
        xp, st, a = self.xp, self.st, self.a
        U, phi0 = xp.zeros_like(r), [None] * st.G
        for _ in range(self.sweeps):
            before = list(phi0)
            for g in range(st.G):
                s = self._scatter(g, phi0, [f for f in range(st.G) if phi0[f] is not None])
                b = r[g] if s is None else r[g] + self._spread(s)
                U[g], n_it = st.solver._linsolve(
                    a.ops[g].apply, b, U[g].copy(), a.ops[g].inv_diag, xp,
                    rtol=self.inner_rtol, precond=a.preconds[g], maxiter=self.inner_maxiter)
                st.inner_total += n_it
                phi0[g] = st._phi0_of(U[g])
            if before[0] is None and not self.upscatter():
                break                                     # one ordered pass is exact
        return U

    def upscatter(self):
        G, s = self.st.G, self.a.fields.sigma_s
        return any(s[f][g] is not None for g in range(G) for f in range(g + 1, G))

    def balance(self, r):
        """The whole-core balance functional of a residual (the P0 combination
        of the moment rows, summed over cells and groups): divided by the fixed
        source it is the relative error of the amplitude."""
        return sum(float(c) * float(self.xp.sum(r[:, i]))
                   for i, c in enumerate(self.row) if c != 0.0)

    def set_mode(self, U):
        """The coarse correction makes the preconditioned operator exact on
        the present shape U, judged by the whole-core balance."""
        applied = self.apply(U)
        gain, size = self.balance(applied), float(self.xp.sum(self.xp.abs(applied)))
        if np.isfinite(gain) and abs(gain) > 1e-14 * size:
            self.mode = (gain, U - self.group_sweeps(applied))

    def precondition(self, r):
        out = self.group_sweeps(r)
        if self.mode is not None:
            gain, direction = self.mode
            out += (self.balance(r) / gain) * direction
        return out


def solve_moment_step(t, adapter, source, options, *, tol_step, fixed_total, amplitude_tol,
                      workspace=None):
    """The step's flux moments (into the stepper's state) and fission source.
    Returns (S, GMRES iterations, workspace). Stops at a relative residual of
    ``rtol`` (0.1 ``tol_step``) with the amplitude error, the residual's
    whole-core balance over the fixed source, below ``amplitude_tol``."""
    from ._diffusion_step import MonolithicDiffusionStep
    from .transient import (StepNotConverged, _non_physical_step, _single_precision_hint,
                            _warn_of_step_rounding)
    system, xp, st = MomentStepSystem(adapter, source, options), adapter.xp, adapter.stepper
    U, b = xp.stack(list(st._U)), system.rhs()
    restart, maxiter = int(options.get("restart", 20)), int(options.get("maxiter", 300))
    active = getattr(st.solver, "active", None)
    vectors = CoreVectors(xp, st.solver.grid.shape, core_cells(active, xp))
    if not vectors.fits(workspace, U, restart):
        workspace = vectors.workspace(U, restart)
    if options.get("coarse_correction", True):
        system.set_mode(U)
    rtol, floor = float(options.get("rtol", max(0.1 * tol_step, 1e-12))), 1e-14
    total = 0
    # as the diffusion step: no solve gets below the rounding of A x, which
    # single precision puts far above rtol
    product = np.sqrt(sum(float(xp.linalg.norm(u / op.inv_diag)) ** 2
                          for u, op in zip(U, adapter.ops)))
    rounding = MonolithicDiffusionStep.ROUNDING * float(np.finfo(U.dtype).eps) * product
    size = float(xp.linalg.norm(b))
    _warn_of_step_rounding(st, U.dtype, product, size, t)
    while True:
        try:
            x, n = vectors.fgmres(system.apply, b, U, None, rtol=rtol, atol=rounding,
                                  maxiter=max(maxiter - total, 1), precond=system.precondition,
                                  restart=restart, workspace=workspace)
        except RuntimeError as error:
            raise StepNotConverged(f"time step at t={t:g} s: {error}"
                                   f"{_single_precision_hint(U.dtype)}", t=t,
                                   sweeps=maxiter) from error
        U, total = x.copy(), total + n
        amplitude = (abs(system.balance(b - system.apply(U))) / fixed_total
                     if fixed_total > 0.0 else 0.0)
        if amplitude < amplitude_tol or rtol <= floor or rtol * size <= rounding:
            break
        rtol = max(rtol * min(0.1, 0.5 * amplitude_tol / amplitude), floor)
    S = system.fission(U)
    refusal = _non_physical_step(t, total, "GMRES iterations", st._total_power(S))
    if refusal is not None:
        raise refusal
    for g in range(st.G):
        st._U[g] = U[g].copy()
    source.refresh(S)
    return S, max(total, 1), workspace
