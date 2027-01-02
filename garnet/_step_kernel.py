"""The step kernel the transport transients share (refactor Stage 2).

One time step of the SP_N/SDP_N (:mod:`garnet.spn_stepper`), S_N
(:mod:`garnet.sn_stepper`) and 2D/1D (:mod:`garnet.sn2d1d_stepper`) steppers
is the same computation on different discretizations: the precursors are
eliminated from the step, the delayed (precursor) source and the
time-history source are formed, the end-of-step fission source is found by
a fixed point over group solves, and the precursors are advanced. Until
2026-12-16 each stepper carried its own copy of all of it (see
results/code-review-2026-12-15/stage2/DESIGN.md, section 1). This module
holds the shared parts:

* :class:`StepSource`: the precursor elimination weights, the delayed source
  (with or without moving fuel) and the end-of-step precursor update, every
  delayed spectrum through :class:`~garnet._kinetics.DelayedEmission` (none,
  one shared or one per family);
* :class:`FixedPointDriver`: the within-step fixed point on the end-of-step
  fission source with every safeguard any of the former copies had
  (Anderson with restart-on-growth and a confirming Picard sweep, the
  clamped whole-core rebalance and its relaxation on an overshoot, the
  switch to Anderson out of a Picard 2-cycle, an optional coarse step),
  driving a per-method adapter (``sweep``, ``emission``, ``rescale``,
  ``coarse``, ``trace``).

What stays with each stepper: its operators or engine, the time-history
source (moment rows vs angular flux) and the whole-core balance functional
(P0 row weights vs plain cell sums), the BDF width preparation (SP_N takes
the variable-coefficient formula every step, S_N the exact table while the
widths are equal) and its checkpoint keys.
"""

from __future__ import annotations

import time
import warnings

import numpy as np

from .timescheme import BDF


class StepSource:
    """The sources of one transport stepper's steps that do not depend on
    the discretization.

    emission : the stepper's :class:`~garnet._kinetics.DelayedEmission`.
    beta, lam : the delayed fractions and decay constants per family, as the
        stepper passes them to its time scheme (their types are the
        stepper's: the scheme's arithmetic sees what it saw before).
    drift : the stepper's :class:`~garnet.precursor_drift.DriftCoupling`
        (moving fuel), or None.

    Per step: :meth:`weights` (the precursor elimination weights, which SP_N
    caches with its operators), :meth:`begin` (the delayed source and the
    total emission weight), :meth:`refresh` once per sweep (moving fuel: the
    delayed source depends on the iterate), :meth:`finish` (the end-of-step
    precursors). Nothing here is part of a checkpoint: :meth:`begin`
    rebuilds every per-step field."""

    def __init__(self, emission, beta, lam, drift=None):
        self.emission = emission
        self.beta, self.lam = beta, lam
        self.drift = drift
        self.drift_now = False
        self.dsrc = None
        self.w_tot = None
        self.chi = None

    def weights(self, scheme, n, dt, chi):
        """``(removed, w_fis)`` of step ``n`` of width ``dt``: the fraction
        of each family's new-time production not emitted within the step
        (``scheme.precursor_bcoef``, as floats) and the per-group fission
        emission weights after eliminating it,
        ``chi - sum_i chi_d,i removed_i`` (``chi``: the materials' total
        spectrum per group)."""
        removed = [float(b) for b in scheme.precursor_bcoef(n, self.beta, self.lam, dt)]
        return removed, self.emission.fission_weights(removed, chi)

    def begin(self, t, n, dt, scheme, C_hist, S_prev, chi, *, removed, w_fis,
              theta_method, rhs_weight=None):
        """Set up the step ending at ``t``: :attr:`drift_now` (the moving
        fuel's precursor transport is solved in this step), :attr:`dsrc`
        (the per-group delayed source: the decay of the carried precursors,
        or with moving fuel its part independent of the step's fission
        source) and :attr:`w_tot` (the total emission weight, the moving
        fuel's linear part included). ``rhs_weight``: the operator's source
        weight (the r-z metric of SP_N; None: 1)."""
        drift = self.drift
        self.chi = chi
        self.drift_now = drift_now = drift is not None and drift.needed(t, theta_method)
        w_tot = sum(w_fis)
        if drift_now:
            # D(S) = lambda C(S) - (beta - bcoef) S, as in the diffusion step:
            # D(0) here, the whole D(S) at every sweep (refresh)
            if theta_method:
                drift.prepare_step(t, None, dt, C_hist[0], self.beta, removed, rhs_weight,
                                   theta=scheme.w, previous=(S_prev, self.beta))
            else:
                history = (scheme._history(C_hist, n) if isinstance(scheme, BDF)
                           else scheme._history(C_hist))
                drift.prepare_step(t, scheme.a0(n), dt, history, self.beta, removed,
                                   rhs_weight)
            self.dsrc = drift.delayed(None, chi, self.emission)
            w_tot = w_tot + drift.emission_weight
        else:
            self.dsrc = self.emission.project(
                scheme.precursor_decayed(n, C_hist, S_prev, self.beta, self.lam, dt), chi)
        self.w_tot = w_tot

    def refresh(self, S):
        """The delayed source for the fission-source iterate ``S`` (moving
        fuel only; otherwise it is fixed within the step)."""
        if self.drift_now:
            self.dsrc = self.drift.delayed(S, self.chi, self.emission)

    def local_emission(self, S, C, chi, *, factored=False):
        """The per-group neutron emission of the fission source ``S`` and the
        precursors ``C`` (one field per family) at one instant: prompt
        fission and precursor decay,
        ``(chi - sum_i chi_d,i beta_i) S + sum_i chi_d,i lambda_i C_i``, every
        delayed spectrum (none, shared, per family) through
        :class:`~garnet._kinetics.DelayedEmission`. The local terms of the
        adaptive start-up rates, of the theta-method re-seed at an event and
        of the S_N quasi-static corrector's end-shape loss.

        ``factored``: with no delayed spectrum (the materials' chi for the
        delayed emission too) form it as ``chi ((1 - beta) S + sum_i lambda_i
        C_i)``, the S_N stepper's arithmetic; the expanded form differs from
        it in the last bit (both kept, so each stepper's numbers stay as they
        were; refactor Stage 2)."""
        emission = self.emission
        beta = [float(b) for b in self.beta]
        decay = [float(lam) * c for lam, c in zip(self.lam, C)]
        if factored and emission.spectra is None:
            beta_total, delayed = sum(beta), sum(decay)
            return [chi[g] * ((1.0 - beta_total) * S + delayed)
                    for g in range(emission.groups)]
        prompt = emission.fission_weights(beta, chi)
        delayed = emission.project(decay, chi)
        return [prompt[g] * S + delayed[g] for g in range(emission.groups)]

    def finish(self, t, n, dt, scheme, C_hist, S, S_prev, history_limit):
        """The precursor history after the step: the end-of-step families
        for the converged source ``S`` (with the step index the flux solve
        used), prepended to ``C_hist`` and cut to ``history_limit``."""
        drift = self.drift
        if self.drift_now:
            C = drift.update(S)
            drift.commit(t)
        else:
            C = scheme.precursor_update(n, C_hist, S, S_prev, self.beta, self.lam, dt)
            if drift is not None:            # a field at rest: the local path
                drift.commit_static(t, C)
        return [C] + C_hist[:history_limit - 1]


class FixedPointDriver:
    """The within-step fixed point of a transport step on the end-of-step
    fission source S: S -> G(S) (one sweep: every group solved with the
    fission source S and the step's fixed sources), Anderson-accelerated,
    until the source change and the amplitude error are both below their
    targets.

    owner : the stepper. Its class constants ``CYCLE_SWEEPS`` and
        ``REFLECT_RATIO`` and its ``_relaxed_rebalance`` are read at every
        step and its diagnostics ``cycle_switches``,
        ``rebalance_relaxations`` and ``anderson_restarts`` incremented
        (:class:`~garnet.kinetics_stepper.KineticsStepper` defines them).
    tol_step, max_sweeps, anderson_depth : the stepper's settings.

    Every safeguard applies to every method (refactor Stage 2: the SP_N/SDP_N
    loop gained the restart-on-growth, the 2-cycle switch and the rebalance
    relaxation, with the S_N constants).

    The helpers live in :mod:`garnet.transient` (the diffusion step uses
    them too) and are looked up there at every step, so a test or a probe
    that replaces one (``_amplitude_error``) sees every call."""

    def __init__(self, owner, *, tol_step, max_sweeps, anderson_depth):
        self.owner = owner
        self.tol_step = tol_step
        self.max_sweeps = max_sweeps
        self.anderson_depth = anderson_depth

    def solve(self, t, S, adapter, source, *, fixed_total, emission_total, amplitude_tol,
              rtol_floor, rebalancing, rebalance_fallback=False,
              rebalance_warning=False):
        """The converged end-of-step fission source and the sweeps it took.

        ``S``: the warm start (the previous step's source). ``adapter``: the
        method's step (``xp``, ``sweep(S, dsrc, rtol) -> G(S)``, which also
        keeps the swept flux as the iterate, ``emission(x)``: the whole-core
        emission W(x) under the step's balance functional, ``rescale(f)``,
        ``coarse(G_S, change)``: an accelerated source or None,
        ``trace(sweep, change, amplitude, t0)``). ``source``: the step's
        :class:`StepSource` (refreshed every sweep: moving fuel).
        ``fixed_total``: the step's fixed source Fx (delayed + time) under
        the balance functional; ``emission_total``, ``amplitude_tol``,
        ``rtol_floor``: as :func:`garnet.transient._amplitude_tolerance` and
        :func:`~garnet.transient._step_inner_floor` give them.
        ``rebalancing``: the whole-core rebalance of every iterate (each
        method's own default, the stepper resolves it).
        ``rebalance_fallback``: give the rebalance up for the rest of the
        step, with a fresh Anderson history, where it does not apply: a
        sweep with Fx - W(delta) <= 0 (the step's prompt map does not lose
        emission, so no factor f = Fx / (Fx - W(delta)) exists), or
        ``owner.FALLBACK_CLAMPS`` sweeps in a row with f at its clamp. SP_N/
        SDP_N pass it for their default rebalance (2026-12-26): on a
        prompt-supercritical step (+1 and +2 % thermal nu-Sigma_f on an 8x8
        2-group core, BE 10 ms) Anderson over clamped, rebalanced iterates
        stalled (StepNotConverged at 3000 sweeps, amplitude error 5e-3 and
        0.4) where the plain Anderson step converges in 15-21 sweeps.
        Counted in ``owner.rebalance_fallbacks``. The SP_N/SDP_N stepper
        arms it whenever its rebalance is on (default or explicit) with
        ``anderson_depth > 1`` (maintainer rule, 2026-12-26); the S_N and
        2D/1D steppers never do.
        ``rebalance_warning``: on the same triggers keep the rebalance and
        issue one RuntimeWarning for the step instead (SP_N/SDP_N with the
        rebalance on and ``anderson_depth=1``: under plain Picard the
        rebalance is what converges the HP-MR steps, and it is kept).
        Raises :class:`~garnet.transient.StepNotConverged` after
        ``max_sweeps``, or when the converged end-of-step fission source
        has a non-positive or non-finite total (below)."""
        from . import transient as tr
        owner, xp, tol_step = self.owner, adapter.xp, self.tol_step
        change = 1.0
        amplitude = np.inf
        change_prev = np.inf
        confirming = False
        anderson_used = False
        hist: list = []
        # The plain sweep's change understates the error of a step whose coarse
        # corrections are still large (2D/1D, SCB, W / Fx = 111: 1e-8 off at
        # tol_step 1e-9): an adapter with a ``correction_limit`` is not done
        # before its last coarse correction is below limit * tol_step, or the
        # corrections stop falling (round-off of the coarse operator).
        limit = getattr(adapter, "correction_limit", None)
        move, move_prev = 0.0, np.inf
        depth = self.anderson_depth
        watch = depth < 2   # plain Picard: watch for a 2-cycle (below)
        prev_delta, reversals, changes = None, 0, []
        omega, prev_w_delta, reflected = 1.0, None, []   # rebalance relaxation (below)
        clamped, warned = 0, False                        # rebalance fallback (below)
        for sweep in range(1, self.max_sweeps + 1):
            sweep_t0 = time.perf_counter()
            # Solve well below both the current change and the step tolerance;
            # the first sweep has no change to scale by and must resolve the
            # step's own source change (audit O12, O13)
            first, share, cap = getattr(adapter, "inner_accuracy", None) or (0.0, 1e-3, 1e-6)
            rtol = (max(rtol_floor, first) if sweep == 1
                    else min(cap, max(share * change, rtol_floor)))
            source.refresh(S)
            G_S = adapter.sweep(S, source.dsrc, rtol)
            delta = G_S - S
            change = max(float(xp.sqrt(xp.sum(delta * delta) / xp.sum(G_S**2))),
                         getattr(adapter, "shape_change", 0.0))
            w_delta = adapter.emission(delta)
            amplitude = tr._amplitude_error(fixed_total, w_delta)
            denom = fixed_total - w_delta
            if rebalancing and fixed_total > 0.0 and denom > 0.0:
                # whole-core balance pins the amplitude (TransientSolver):
                # f = Fx / (Fx - W(delta)), clamped; omega < 1 once the step
                # has detected an overshoot (below)
                f = fixed_total / denom
                if omega != 1.0:
                    f = 1.0 + omega * (f - 1.0)
                f_clamped = min(max(f, 0.5), 2.0)
                clamped = clamped + 1 if f_clamped != f else 0
                f = f_clamped
            trigger = None
            if rebalancing and fixed_total > 0.0 and (rebalance_fallback or rebalance_warning):
                if denom <= 0.0:
                    trigger = "Fx - W(delta) <= 0: the step's prompt map gains emission"
                elif clamped >= owner.FALLBACK_CLAMPS:
                    trigger = f"rebalance factor at its clamp {clamped} sweeps in a row"
            if trigger is not None and rebalance_fallback:
                # The rebalance does not apply to this step: with Fx - W(delta)
                # <= 0 the prompt map does not lose emission (a
                # prompt-supercritical step), and a factor pinned at its clamp
                # sweep after sweep is the same step seen from the other side.
                # Anderson over the clamped iterates finds a fixed point of the
                # clamped map, not of the step (+2 % nu-Sigma_f, 8x8 2-group,
                # BE 10 ms: f at 2 two sweeps out of five, amplitude error 0.4
                # after 3000 sweeps). Give it up for the rest of the step,
                # this sweep unscaled, and restart Anderson from it.
                rebalancing = False
                owner.rebalance_fallbacks += 1
                hist, omega, reflected = [], 1.0, []
            else:
                if trigger is not None and not warned:
                    # plain Picard keeps the rebalance (rebalance_warning):
                    # say once per step that it does not apply here
                    warned = True
                    warnings.warn(
                        f"SP_N/SDP_N step at t={t:g} s: the whole-core rebalance does not "
                        f"apply ({trigger}, sweep {sweep}) and stays on under plain Picard "
                        f"(anderson_depth=1); the step may stall. Take a smaller dt, or "
                        f"anderson_depth > 1 (the rebalance then falls back to the plain "
                        f"Anderson step).", RuntimeWarning, stacklevel=3)
                if rebalancing and fixed_total > 0.0 and denom > 0.0:
                    G_S = G_S * f
                    adapter.rescale(f)
                    delta = G_S - S
            adapter.trace(sweep, change, amplitude, sweep_t0)
            correcting = (limit is not None and move > limit * tol_step
                          and move < 0.5 * move_prev)
            if change < tol_step and amplitude < amplitude_tol and not correcting:
                if anderson_used and not confirming:
                    # Confirm with a clean Picard sweep, as in
                    # TransientSolver.solve: an Anderson iterate can dip
                    # W(delta) through or near zero while the step is
                    # unconverged (bl20 S_N, dt 10 ms, tol_step 1e-8:
                    # W(delta)/Fx -1.2e-7 then -3.7e-9 against a target of
                    # 5e-9, -1.1e-8 on the next clean sweep; SDP3 bl20, dt
                    # 1 ms: +3.7e-8, -4.2e-10, then -1.7e-8). A failed
                    # confirmation keeps the Anderson history, as in all the
                    # step loops (study 2026-12-05): restarting from Picard
                    # after each failed confirmation cycled for 300+ sweeps
                    # at tol_step 1e-10 on the same core. Ported from main
                    # ed10404.
                    confirming = True
                    S = G_S
                    continue
                S = G_S
                break
            confirming = False
            # The coarse solve (the S_N step CMFD) collapses the slow fission
            # modes; None (no coarse step, or a fallback: non-finite or
            # negative flux, a stalled coarse fixed point) leaves the plain
            # Anderson iterate
            S_c = adapter.coarse(G_S, change)
            if S_c is not None:
                if limit is not None:
                    move_prev, move = move or np.inf, float(
                        xp.sqrt(xp.sum((S_c - G_S)**2) / xp.sum(G_S**2)))
                S = S_c
                anderson_used = anderson_used or getattr(adapter, "mixed_iterate", False)   # to be confirmed
                hist = []      # stale pairs: the map just changed
                change_prev = change
                continue
            # no coarse correction this sweep: an earlier one no longer says how
            # far off the iterate is (a rejected coarse step after a large
            # correction kept a converged step going to max_sweeps, 2026-12-28)
            move, move_prev = 0.0, np.inf
            if watch:
                # Picard (depth 1) caught in a 2-cycle: each update reverses
                # the last. On a small leaky prism core (2D/1D, the clamped
                # rebalance, dt <= 1.25 ms) it never converged (200 sweeps,
                # amplitude error 1.1); Anderson over two pairs converges in
                # 10-11 sweeps. Depth 2 for every step instead doubled the
                # sweeps of a near-critical 24-layer core (339 -> 765 over 6
                # steps; depth 3 did not converge), whose Picard updates keep
                # their direction, so it is switched on only for a step
                # whose updates reverse CYCLE_SWEEPS sweeps in a row
                # (2026-12-16).
                # A reversing update that still contracts over a period is a
                # converging oscillation, left to Picard: switching those
                # (a top-half insertion on a 4-layer 2D/1D core, tol_step
                # 1e-9) stalled Anderson at the amplitude noise level.
                changes.append(change)
                if prev_delta is not None:
                    dot = float(xp.sum(delta * prev_delta))
                    norms = float(xp.sqrt(xp.sum(delta * delta)
                                          * xp.sum(prev_delta * prev_delta)))
                    cycling = (dot < -0.5 * norms and len(changes) >= 3
                               and change > 0.9 * changes[-3])
                    reversals = reversals + 1 if cycling else 0
                    if reversals >= owner.CYCLE_SWEEPS:
                        depth, watch = 2, False
                        owner.cycle_switches += 1
                    # The converging oscillation of the clamped rebalance
                    # itself: W(delta) / Fx flips sign every sweep with a
                    # ratio d near -1 (the 2-cycle above is d <= -1).
                    # Measured on the 2D/1D prism core (2026-12-16): d -0.93
                    # to -0.96 at BE dt 1.25 ms from t = 12.5 ms (118-181
                    # sweeps a step at tol_step 1e-6, 200 and
                    # StepNotConverged at 1e-7 to 1e-9), -0.90 to -0.98 for
                    # CN at 2.5 ms, -0.63 to -1.1 for BE, BDF2, BDF3 at
                    # 2.5 ms (22-183 sweeps; BDF3 failed at the default
                    # 1e-6); the inner solves met their rtol throughout.
                    # The weight 1 overshoots (_relaxed_rebalance: why, and
                    # the measured cure): CYCLE_SWEEPS such sweeps in a row
                    # lower it, and these steps take 9-17 sweeps. Only a
                    # reversal that contracts (not cycling) counts, so a
                    # step that reaches the 2-cycle switch and every step
                    # whose amplitude keeps its sign (24-layer FD core 339
                    # sweeps, 12-layer nodal 350, the 4-layer test core) is
                    # unchanged bit for bit (2026-12-16).
                    ratio = (w_delta / prev_w_delta
                             if prev_w_delta is not None and prev_w_delta != 0.0 else 0.0)
                    if (rebalancing and watch and len(changes) >= 3 and not cycling
                            and ratio < owner.REFLECT_RATIO):
                        reflected.append(ratio)
                    else:
                        reflected = []
                    if len(reflected) >= owner.CYCLE_SWEEPS:
                        if omega == 1.0:
                            owner.rebalance_relaxations += 1
                        omega = owner._relaxed_rebalance(omega, reflected[-2:])
                        reflected = []
                prev_delta = delta
                prev_w_delta = w_delta
            if change > tr._ANDERSON_RESTART_GROWTH * change_prev:
                # A growing change means the stored sweeps no longer
                # describe the current fixed-point map (a sweep is a
                # stateful function of the flux iterate with upscatter or
                # after a large Anderson jump; mixing across inconsistent
                # pairs diverged on C5G7's 7-group water): restart from
                # plain Picard (TransientSolver.solve)
                if hist and depth >= 2:
                    owner.anderson_restarts += 1
                hist = []
            change_prev = change
            hist.append((S, G_S))
            hist = hist[-depth:]
            S = G_S
            if len(hist) >= 2:
                S = tr._anderson_mix(hist, S, xp)
                anderson_used = True
        else:
            error = tr._step_not_converged(t, self.max_sweeps, change, amplitude, amplitude_tol,
                                           tol_step, fixed_total, emission_total, S.dtype)
            error.args = (error.args[0] + getattr(adapter, "remedy", ""),)
            raise error
        total = float(xp.sum(S))
        if not (np.isfinite(total) and total > 0.0):
            # The fixed point converged, but to a non-physical source: the
            # step equations themselves have no positive solution at this
            # width. A prompt-supercritical step (growth rate alpha) under
            # backward Euler amplifies by 1 / (1 - alpha dt), negative once
            # alpha dt > 1: +2.55 $ on an 8x8 2-group core at BE 10 ms gave
            # P = -2.70 (the same to 1e-6 at tol_step 1e-11), then 1.90,
            # -3.79, 3.25, where 5 ms steps give 16.8, 182, 1906 (rb-0,
            # 2026-12-26). Refused as unconverged, so the adaptive march
            # retries narrower and a fixed-width march stops.
            raise tr.StepNotConverged(
                f"time step at t={t:g} s converged in {sweep} sweeps to a non-physical "
                f"fission source (total {total:.3e}, not positive): the step equations "
                f"have no positive solution at this width (a prompt-supercritical step "
                f"too wide for the time scheme); take a narrower step",
                t=t, sweeps=sweep)
        return S, sweep
