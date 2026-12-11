"""The method-independent time march of the transport transients.

Every step-wise transient (:class:`~garnet.spn_stepper.SDPNTransientStepper`,
:class:`~garnet.sn_stepper.SNTransientStepper`) does one thing: advance one
step of a given width with its time scheme (:mod:`garnet.timescheme`), and
discard its multistep history on :meth:`restart`. What a whole transient adds
around that -- which widths, where the discontinuities are, how the steps
start -- is the same for every method and lives here:

* the schedule: a constant width (``t_end`` an integer multiple), an
  explicit list of widths summing to ``t_end``, or the graded BDF3/BDF4
  start (:func:`~garnet.timescheme.graded_bdf_widths`);
* restarts: each ``restart_times`` entry must be a step end; the history is
  discarded before the step *leaving* it (``problem_at(t_e)`` is the
  pre-event state), the convention of the diffusion transient.

The rules are those of :meth:`garnet.transient.TransientSolver.solve`, whose
helpers are used directly, so a schedule means the same thing for every
method. The diffusion transient keeps its own loop for now (plan, "one set of
time-integration schemes for every method"); it is the reference this march
is checked against.
"""

from __future__ import annotations

import numpy as np


def fixed_schedule(t_end, dt, *, scheme=None, restart_times=None, startup="uniform",
                   with_targets=False, align_times=None):
    """The widths and the restart step indices of a fixed-step march (and,
    ``with_targets``, the step end times of the schedule).

    Returns ``(widths, restart_before)``: ``widths`` a float array summing to
    ``t_end``; ``restart_before`` the set of zero-based step indices whose
    step leaves a restart time (call ``stepper.restart()`` before them).
    ``startup="graded"`` grades the start of each segment for BDF3/BDF4 (a
    scalar ``dt`` only), as ``bdf_startup="graded"`` does for diffusion.
    ``align_times`` (``step_alignment_times``) must be step ends; a fixed
    schedule already ends steps there, so they are only checked.
    """
    from .timescheme import BDF, graded_bdf_widths
    from .transient import _step_schedule

    restarts = (np.empty(0) if restart_times is None
                else np.asarray(restart_times, dtype=float))
    if restarts.ndim != 1 or not np.all(np.isfinite(restarts)):
        raise ValueError("restart times must be a finite 1D sequence")
    if startup not in ("uniform", "graded"):
        raise ValueError("startup must be 'uniform' or 'graded'")
    schedule = dt
    if startup == "graded":
        if not isinstance(scheme, BDF):
            raise ValueError("a graded start-up needs a BDF time scheme")
        if scheme.max_order > 4:
            raise ValueError("a graded start-up is unstable for BDF5 and BDF6")
        if np.ndim(dt) != 0:
            raise ValueError("a graded start-up needs a scalar dt; an explicit "
                             "schedule is used as given")
        if scheme.max_order > 2:
            schedule = graded_bdf_widths(t_end, float(dt), scheme.max_order,
                                         restart_times=tuple(restarts))
    targets, widths = _step_schedule(t_end, schedule)
    if align_times is not None:
        aligns = np.asarray(align_times, dtype=float)
        if aligns.ndim != 1 or not np.all(np.isfinite(aligns)):
            raise ValueError("step_alignment_times must be a finite 1D sequence")
        if np.any(aligns <= 0.0) or np.any(aligns >= t_end):
            raise ValueError("step_alignment_times must lie inside (0, t_end)")
        if startup == "graded":
            raise NotImplementedError("bdf_startup='graded' does not combine with "
                                      "step_alignment_times")
        for event in np.unique(aligns):
            if not np.any(np.isclose(targets, event, rtol=1e-12,
                                     atol=1e-14 * max(1.0, abs(event)))):
                raise ValueError(f"step alignment time {event:g} must coincide "
                                 "with a step end")
    restart_before = set()
    for event in restarts:
        matches = np.flatnonzero(np.isclose(targets, event, rtol=1e-12,
                                            atol=1e-14 * max(1.0, abs(event))))
        if matches.size != 1:
            raise ValueError(f"restart time {event:g} must coincide with a step end")
        if matches[0] + 1 < widths.size:
            restart_before.add(int(matches[0]) + 1)
    if with_targets:
        return np.asarray(widths, dtype=float), restart_before, np.asarray(targets, float)
    return np.asarray(widths, dtype=float), restart_before


def march(stepper, t_end, dt, *, restart_times=None, startup="uniform", align_times=None):
    """Initialize ``stepper`` and march it over the fixed schedule of
    :func:`fixed_schedule`; returns ``stepper.result()``."""
    widths, restart_before = fixed_schedule(
        t_end, dt, scheme=stepper.scheme, restart_times=restart_times, startup=startup,
        align_times=align_times)
    if hasattr(stepper, "variable_dt") and np.unique(widths).size > 1:
        # S_N keeps the exact constant-width coefficient tables unless told
        # the widths vary (a uniform march stays bit for bit as it was)
        stepper.variable_dt = True
    stepper.initialize(float(widths[0]) if widths.size else float(np.ravel(dt)[0]))
    # a stepper that asks for them gets the schedule's exact step ends (the
    # diffusion loop's own targets, not sums of widths)
    targets = (fixed_schedule(t_end, dt, scheme=stepper.scheme, restart_times=restart_times,
                              startup=startup, with_targets=True)[2]
               if getattr(stepper, "exact_targets", False) else None)
    for i, width in enumerate(widths):
        if i in restart_before:
            stepper.restart()
        if targets is None:
            stepper.advance(float(width))
        else:
            stepper.advance(float(width), to=float(targets[i]))
    result = stepper.result()
    # the per-step record of the diffusion loop's fixed march: the widths and
    # the order each step used (the adaptive march fills its own). The
    # schedule's widths exactly (a stepper's own record differences its step
    # times, which can differ from the widths in the last bit)
    result.step_widths = [float(w) for w in widths]
    if not len(getattr(result, "time_orders", []) or []) and hasattr(stepper, "_step_orders"):
        result.time_orders = list(stepper._step_orders)
    return result


def _external_pair(extra, name):
    """A coupled driver's ``(corrected, predicted)`` as two lists of equal
    length (garnet.transient._external_error_pair)."""
    if not isinstance(extra, (tuple, list)) or len(extra) != 2:
        raise ValueError(f"{name} must return (corrected, predicted)")
    corrected, predicted = map(list, extra)
    if len(corrected) != len(predicted):
        raise ValueError(f"{name} corrected/predicted lengths differ")
    return corrected, predicted


_ADAPTIVE_BDF_CONTROLS = {
    "rtol", "atol", "min_dt", "max_dt", "safety", "floor", "min_factor", "max_factor",
    "max_rejections", "automatic_order", "order_hysteresis", "rejection_strategy",
    "reject_max_factor", "error_norm",
}


def adaptive_march(stepper, t_end, dt, adaptive, *, restart_times=None, align_times=None):
    """March ``stepper`` with the adaptive BDF controller of the diffusion
    transient (``adaptive_bdf``, the controls of :class:`garnet.AdaptiveBDF`).

    Each step is saved, advanced, and its end state (:meth:`error_state`:
    scalar flux and precursors) compared with the BDF predictor of the
    accepted history -- or, with no history (t = 0, a restart), with the
    explicit-Euler prediction from the right-limit rates
    (:meth:`startup_rates`). An error above one restores the saved state and
    retries narrower; an accepted step proposes the next width (and, with
    ``automatic_order``, the next order). Steps end exactly on the restart
    times and on ``t_end``. The algorithm, the defaults and the diagnostics
    are those of :meth:`garnet.transient.TransientSolver.solve`, so SP1 on
    this march and diffusion on its own loop take the same steps.

    The march itself is :class:`AdaptiveMarch`, run to ``t_end`` here and
    window by window in :class:`AdaptiveWindowStepper`. ``align_times``:
    steps end exactly on them too, without a restart (``step_alignment_times``
    of the diffusion transient).

    A stepper may offer the coupled-driver hooks of the diffusion transient
    (:class:`~garnet.diffusion_stepper.DiffusionDriverStepper`):
    ``external_error_state(t, h)`` -> ``(corrected, predicted)`` appended to
    the error norm, ``external_order_error_state(t, h, order)`` for the
    candidate orders, ``order_selected(order)`` after an accepted step.
    """
    march = AdaptiveMarch(stepper, t_end, dt, adaptive, restart_times=restart_times,
                          align_times=align_times)
    march.advance_to(march.t_end)
    return march.result()


class AdaptiveMarch:
    """The adaptive BDF march of :func:`adaptive_march` as an object: it
    stops at any time (:meth:`advance_to`, the time becomes one more stop,
    like a restart time) and resumes, and its own state -- the next width,
    the rejection streak, the predictor histories, the cached start-up
    rates, the events already restarted, the diagnostics -- is checkpointed
    with the stepper's (:meth:`save_state`). :func:`adaptive_march` runs it
    to ``t_end`` in one call: the same decisions as before, step for step.

    ``initialize`` is called on ``stepper`` here, at the first width.
    """

    # min_dt / max_dt: their defaults follow the initial width, so a restore
    # onto a march initialized at another width keeps the saved ones
    _STATE = ("flux_hist", "prec_hist", "diag", "restarted", "streak", "startup",
              "next_width", "min_dt", "max_dt")

    def __init__(self, stepper, t_end, dt, adaptive, *, restart_times=None, align_times=None):
        from .timescheme import BDF, BDFStepController

        adaptive = dict(adaptive)
        unknown = sorted(set(adaptive) - _ADAPTIVE_BDF_CONTROLS)
        if unknown:
            raise ValueError(f"unknown adaptive_bdf controls: {unknown}")
        scheme = stepper.scheme
        if not isinstance(scheme, BDF):
            raise ValueError("adaptive_bdf currently requires bdf1..bdf6")
        if np.ndim(dt) != 0:
            raise ValueError("adaptive_bdf requires a scalar initial dt")
        t_end, initial_dt = float(t_end), float(dt)
        if (not np.isfinite(t_end) or t_end < 0.0 or not np.isfinite(initial_dt)
                or initial_dt <= 0.0):
            raise ValueError("adaptive t_end/dt must be finite and positive")
        self.rtol = float(adaptive.get("rtol", 1e-3))
        self.atol = float(adaptive.get("atol", 0.0))
        self.norm = adaptive.get("error_norm", "blockwise")
        if self.norm not in BDF.error_norms:
            raise ValueError(f"adaptive_bdf error_norm must be one of {BDF.error_norms}")
        if not np.isfinite(self.rtol) or self.rtol <= 0.0:
            raise ValueError("adaptive_bdf rtol must be finite and positive")
        if not np.isfinite(self.atol) or self.atol < 0.0:
            raise ValueError("adaptive_bdf atol must be finite and non-negative")
        self.min_dt = float(adaptive.get("min_dt", max(1e-12, initial_dt * 1e-4)))
        self.max_dt = float(adaptive.get("max_dt", max(initial_dt,
                                                       t_end if t_end > 0.0 else initial_dt)))
        if (not np.isfinite(self.min_dt) or self.min_dt <= 0.0
                or not np.isfinite(self.max_dt) or self.max_dt < self.min_dt):
            raise ValueError("adaptive_bdf min_dt/max_dt are invalid")
        self.max_rejections = int(adaptive.get("max_rejections", 20))
        if self.max_rejections < 1:
            raise ValueError("adaptive_bdf max_rejections must be positive")
        self.controller = BDFStepController(
            safety=adaptive.get("safety", 1.25), floor=adaptive.get("floor", 1e-6),
            min_factor=adaptive.get("min_factor", 0.2),
            max_factor=adaptive.get("max_factor", 5.0),
            rejection_strategy=adaptive.get("rejection_strategy", "half"),
            reject_max_factor=adaptive.get("reject_max_factor", 0.5))
        self.automatic = bool(adaptive.get("automatic_order", False))
        self.hysteresis = float(adaptive.get("order_hysteresis", 1.05))
        if not np.isfinite(self.hysteresis) or self.hysteresis < 1.0:
            raise ValueError("adaptive_bdf order_hysteresis must be finite and >= 1")
        restarts = (np.empty(0) if restart_times is None
                    else np.unique(np.asarray(restart_times, dtype=float)))
        if restarts.ndim != 1 or not np.all(np.isfinite(restarts)):
            raise ValueError("restart times must be a finite 1D sequence")
        if np.any(restarts <= 0.0) or np.any(restarts >= t_end):
            raise ValueError("adaptive BDF restart times must lie inside (0, t_end)")
        aligns = (np.empty(0) if align_times is None
                  else np.unique(np.asarray(align_times, dtype=float)))
        if aligns.ndim != 1 or not np.all(np.isfinite(aligns)):
            raise ValueError("step alignment times must be a finite 1D sequence")
        if np.any(aligns <= 0.0) or np.any(aligns >= t_end):
            raise ValueError("step alignment times must lie inside (0, t_end)")
        # the coupled-driver hooks (the diffusion transient's), when offered
        self._ext_error = getattr(stepper, "external_error_state", None)
        self._ext_order_error = getattr(stepper, "external_order_error_state", None)
        self._order_selected = getattr(stepper, "order_selected", None)
        if self.automatic and self._ext_error is not None and self._ext_order_error is None:
            raise ValueError("automatic_order with external adaptive_error_state "
                             "requires adaptive_order_error_state")
        self.restarts, self.t_end, self.stepper = restarts, t_end, stepper
        # every stop: the restart times and the alignment times (no restart)
        self._stops = np.unique(np.concatenate((restarts, aligns)))
        self._horizon = None                 # advance_to's target: one more stop

        if hasattr(stepper, "variable_dt"):
            stepper.variable_dt = True
        if self.automatic:
            stepper.enable_order_selection()
        width = min(initial_dt, self.max_dt, t_end if t_end > 0.0 else initial_dt)
        stepper.initialize(width)

        self._own_startup = getattr(stepper, "startup_prediction", None)
        if self._own_startup is None:
            # the generic start-up prediction: global kinetics (a stepper with
            # per-material tables brings its own, as the diffusion one does)
            self._beta = [float(b) for b in stepper.beta]
            self._lam = [float(x) for x in stepper.lam]
            self._velocities = [float(v) for v in stepper.solver.kinetics.velocities]
        self._keep = scheme.max_order + 1    # the degree-q predictor needs q+1 states
        self._G = stepper.G
        state = self._copies(stepper.error_state())
        self.flux_hist, self.prec_hist = [state[:self._G]], [state[self._G:]]
        self.diag = dict(time_orders=[], step_widths=[], local_errors=[],
                         order_candidate_errors=[], next_time_orders=[], rejected_errors=[],
                         rejected_times=[], rejected_step_widths=[], rejected_time_orders=[],
                         rejected_step_iterations=[], rejected_feedback_iterations=[])
        self.restarted, self.streak, self.startup = set(), 0, None
        self.next_width = width

    @staticmethod
    def _copies(fields):
        return [f.copy() for f in fields]

    def _next_stop(self, after):
        """The next stop beyond ``after``: a restart time, ``t_end``, or the
        target of the current :meth:`advance_to`."""
        later = self._stops[self._stops > after + 1e-14]
        limit = min(self.t_end, float(later[0])) if later.size else self.t_end
        if self._horizon is not None and self._horizon > after + 1e-14:
            limit = min(limit, self._horizon)
        return limit

    def restart_now(self):
        """Discard the multistep history at the current time (an event, or a
        coupling window whose cross sections jump): the stepper restarts, and
        the predictor starts again from the current state."""
        self.stepper.restart()
        state = self._copies(self.stepper.error_state())
        self.flux_hist, self.prec_hist = [state[:self._G]], [state[self._G:]]

    def advance_to(self, t_target):
        """March until the time reaches ``t_target`` (<= ``t_end``), a stop:
        the last step ends on it. ``on_step`` sees accepted steps only -- each
        trial's call is held and passed on when the step is accepted (a
        rejected trial is restored and never reaches it)."""
        t_target = float(t_target)
        if t_target > self.t_end * (1 + 1e-12) + 1e-14:
            raise ValueError(f"target {t_target:g} beyond t_end = {self.t_end:g}")
        self._horizon = t_target
        solver = self.stepper.solver
        observer = getattr(solver, "on_step", None)
        held = []
        if observer is not None:
            solver.on_step = lambda t, flux, power: held.append((t, flux, power))
        try:
            while self.stepper.time < t_target:
                self._step(observer, held)
        finally:
            if observer is not None:
                solver.on_step = observer
            self._horizon = None

    def _step(self, observer, held):
        """One trial: accepted (the history and the next width advance) or
        rejected (the stepper restored, a narrower width proposed)."""
        from .timescheme import BDF

        stepper, controller, diag = self.stepper, self.controller, self.diag
        rtol, atol, norm = self.rtol, self.atol, self.norm
        min_dt, max_dt, G = self.min_dt, self.max_dt, self._G
        # restore_state installs a copy of the checkpointed scheme: fetch it anew
        scheme = stepper.scheme
        t_start = stepper.time
        for event in self.restarts:
            if event not in self.restarted and np.isclose(t_start, event, rtol=1e-12,
                                                          atol=1e-14 * max(1.0, abs(event))):
                self.restart_now()
                self.restarted.add(float(event))
        flux_hist, prec_hist = self.flux_hist, self.prec_hist
        limit = self._next_stop(t_start)
        h = min(self.next_width, max_dt, limit - t_start)
        if h <= 0.0 or t_start + h == t_start:
            raise RuntimeError("adaptive integration produced a non-positive step")
        t = min(t_start + h, limit)
        n = stepper.step_count + 1
        q = int(scheme.order_at(n))
        # The predictions use the accepted history only, so they are formed
        # before the step (which pushes the new state into the scheme).
        if len(flux_hist) == 1 and self._own_startup is not None:
            # the stepper's own arithmetic (diffusion: its loop's, bit for bit)
            predicted = self._own_startup(h)
        elif len(flux_hist) == 1:
            if self.startup is None or self.startup[0] != t_start:
                self.startup = (t_start, stepper.startup_rates(h))
            rates, source = self.startup[1]
            predicted = ([u + (h * self._velocities[g]) * rates[g]
                          for g, u in enumerate(flux_hist[0])]
                         + [c + h * (self._beta[i] * source - self._lam[i] * c)
                            for i, c in enumerate(prec_hist[0])])
        else:
            degree = q if self.automatic else None
            predicted = (scheme.predict_history(flux_hist, h, max_degree=degree)
                         + scheme.predict_history(prec_hist, h, max_degree=degree))
        candidates = {}
        if self.automatic:
            orders = {max(1, q - 1), q}
            higher = q + 1
            if higher <= scheme.max_order and scheme.history_length >= higher + 1:
                orders.add(higher)
            for c in sorted(orders - {q}):
                candidates[c] = dict(
                    predicted=(scheme.predict_history(flux_hist, h, max_degree=c)
                               + scheme.predict_history(prec_hist, h, max_degree=c)),
                    constants=scheme.error_constants(h, c))
            constants_q = (scheme.error_constants(h, q)
                           if any(c > q for c in candidates) else None)
        snapshot = stepper.save_state()
        info = stepper.advance(h, to=t)
        neutron = stepper.error_state()            # the history keeps these alone
        corrected, predicted = list(neutron), list(predicted)
        if self._ext_error is not None:
            # a coupled driver's state in the error test (the loop's
            # adaptive_error_state): appended to both sides of the norm
            extra_c, extra_p = _external_pair(self._ext_error(t, h), "adaptive_error_state")
            corrected += extra_c
            predicted += extra_p
        error = BDF.error_norm(corrected, predicted, rtol=rtol, atol=atol, norm=norm)
        if error > 1.0:
            diag["rejected_errors"].append(error)
            diag["rejected_times"].append(t)
            diag["rejected_step_widths"].append(h)
            diag["rejected_time_orders"].append(q)
            diag["rejected_step_iterations"].append(info.sweeps)
            if info.feedback_iterations is not None:
                # read before the restore below discards the trial's count
                # (setdefault: a checkpoint written before the key existed)
                diag.setdefault("rejected_feedback_iterations", []).append(
                    info.feedback_iterations)
            self.streak += 1
            if self.streak > self.max_rejections:
                raise RuntimeError(f"adaptive BDF exceeded {self.max_rejections} consecutive "
                                   f"rejections at t={t_start:g} s")
            if h <= min_dt * (1.0 + 1e-12):
                raise RuntimeError(f"adaptive BDF error {error:.3e} exceeds one at "
                                   f"min_dt={min_dt:g} s")
            stepper.restore_state(snapshot)
            held.clear()                  # the rejected trial never reaches on_step
            self.next_width = max(min_dt, controller.propose(h, error, q, accepted=False))
            return
        next_q = q
        if self.automatic:
            errors = {q: error}
            for c, cand in candidates.items():
                cand_pred = list(cand["predicted"])
                cand_corr = list(neutron)
                if self._ext_order_error is not None:
                    extra_c, extra_p = _external_pair(self._ext_order_error(t, h, c),
                                                      "adaptive_order_error_state")
                    cand_corr += extra_c
                    cand_pred += extra_p
                if c > q:
                    # exact ~ corrected - K_c Y_{q+1}, Y_{q+1} = (corrected -
                    # predicted_q)/(K_p + K_c), as in the diffusion transient
                    k_p_q, k_c_q = constants_q
                    w = k_c_q / (k_p_q + k_c_q)
                    cand_pred = [p + w * (u - p_q)
                                 for p, u, p_q in zip(cand_pred, corrected, predicted)]
                k_p, k_c = cand["constants"]
                errors[c] = (1.0 + k_c / k_p) * BDF.error_norm(
                    cand_corr, cand_pred, rtol=rtol, atol=atol, norm=norm)
            next_q, proposed = controller.choose_order(
                h, errors, q, hysteresis=self.hysteresis,
                max_width=max(min(max_dt, self._next_stop(t) - t), min_dt))
            higher = q + 1
            if higher <= scheme.max_order and higher not in errors and next_q == q:
                next_q = higher           # too little history to score q+1: ramp
            diag["order_candidate_errors"].append(errors)
            diag["next_time_orders"].append(next_q)
            stepper.select_order(next_q)
        else:
            proposed = controller.propose(h, error, q, accepted=True)
        diag["local_errors"].append(error)
        diag["step_widths"].append(h)
        diag["time_orders"].append(q)
        self.next_width = min(max_dt, max(min_dt, proposed))
        self.streak = 0
        for call in held:                 # the accepted step's on_step
            observer(*call)
        held.clear()
        if self.automatic and self._order_selected is not None:
            self._order_selected(next_q)  # the loop's adaptive_order_callback
        state = self._copies(neutron)
        flux_hist.insert(0, state[:G])
        prec_hist.insert(0, state[G:])
        del flux_hist[self._keep:], prec_hist[self._keep:]

    def result(self):
        """The stepper's transient result with the controller's diagnostics."""
        import dataclasses
        result = self.stepper.result()
        return dataclasses.replace(
            result, time_scheme=self.stepper.scheme.name,
            rejected_steps=len(self.diag["rejected_errors"]),
            **{k: list(v) for k, v in self.diag.items()})

    def save_state(self) -> dict:
        """The stepper's checkpoint and the march's own state (deep copies)."""
        import copy
        return dict(stepper=self.stepper.save_state(),
                    march=copy.deepcopy({k: getattr(self, k) for k in self._STATE}))

    def restore_state(self, snapshot: dict) -> None:
        """Back to a checkpoint (not consumed: it serves any number of retries)."""
        import copy
        self.stepper.restore_state(snapshot["stepper"])
        for k, v in copy.deepcopy(snapshot["march"]).items():
            setattr(self, k, v)


class AdaptiveWindowStepper:
    """A transport stepper (:class:`~garnet.spn_stepper.SDPNTransientStepper`,
    :class:`~garnet.sn_stepper.SNTransientStepper`, the 2D/1D one) under the
    adaptive BDF controller, advanced one coupling window per
    :meth:`advance`: the counterpart of the diffusion stepper's adaptive mode
    (:class:`~garnet.diffusion_stepper.DiffusionTransientStepper`). The
    controller chooses the steps inside a window, rejections included, and
    lands exactly on its end; window ends are anchored like the fixed steps
    (anchor + m width at a constant width).

    ``restart_windows`` (default on, as for diffusion): the multistep history
    restarts at every window start -- partner fields held per window make the
    cross sections jump there, and a BDF error estimate across a jump fails
    at any width. A windowed march then equals :func:`adaptive_march` with
    restart times at the window ends; without restarts, with stops there.

    Checkpoints hold the stepper's march state and the controller's (the
    next width, the rejection streak, the predictor histories, the
    diagnostics) and the window clock. Everything else -- ``set_input``,
    ``inputs``, ``flux``, ``fission_rate_density``, ``solver`` -- is the
    stepper's.
    """

    def __init__(self, stepper, *, t_end, adaptive, restart_windows=True, restart_times=None,
                 align_times=None):
        self.inner = stepper
        self.t_end = float(t_end)
        self.adaptive = dict(adaptive)
        self.restart_windows = bool(restart_windows)
        # restarts and stops inside the run, besides the window ends
        self.restart_times, self.align_times = restart_times, align_times
        self._march = None

    def __getattr__(self, name):
        # set_input, inputs, flux, fission_rate_density, solver, xp, ...
        if name == "inner":                     # (not yet set: unpickling)
            raise AttributeError(name)
        return getattr(self.inner, name)

    def initialize(self, dt: float) -> None:
        self._march = AdaptiveMarch(self.inner, self.t_end, dt, self.adaptive,
                                    restart_times=self.restart_times,
                                    align_times=self.align_times)
        self._t_anchor, self._n_anchor, self._dt_anchor = 0.0, 0, float(dt)
        self._windows = 0

    @property
    def time(self) -> float:
        return float(self.inner.time)

    @property
    def power(self) -> float:
        return float(self.inner.power)

    def advance(self, dt: float) -> float:
        """One coupling window of width ``dt``: adaptive steps to its end."""
        if self._march is None:
            raise RuntimeError("call initialize() first")
        dt = float(dt)
        if not np.isfinite(dt) or dt <= 0.0:
            raise ValueError("dt must be finite and positive")
        if dt != self._dt_anchor:
            end, reanchor = self.time + dt, True
        else:
            end, reanchor = self._t_anchor + (self._windows - self._n_anchor + 1) * dt, False
        if end > self.t_end * (1 + 1e-12) + 1e-14:
            raise ValueError(f"window end {end:g} beyond the horizon t_end = {self.t_end:g}")
        t_before, n_before = self.time, self._windows
        if self.restart_windows and self._windows > 0:
            self._march.restart_now()
        self._march.advance_to(min(end, self.t_end))
        self._windows += 1
        if reanchor:
            self._t_anchor, self._n_anchor, self._dt_anchor = t_before, n_before, dt
        return self.time

    def restart(self) -> None:
        """A discontinuity at the current time: the history restarts now."""
        self._march.restart_now()

    def result(self):
        return self._march.result()

    def save_state(self) -> dict:
        if self._march is None:
            raise RuntimeError("call initialize() first")
        return dict(march=self._march.save_state(),
                    clock=(self._t_anchor, self._n_anchor, self._dt_anchor, self._windows))

    def restore_state(self, snapshot: dict) -> None:
        self._march.restore_state(snapshot["march"])
        self._t_anchor, self._n_anchor, self._dt_anchor, self._windows = snapshot["clock"]

    def checkpoint_fingerprint(self) -> dict:
        return dict(self.inner.checkpoint_fingerprint(), adaptive=True)

    def state_to_bytes(self, snapshot: dict | None = None) -> bytes:
        """The checkpoint with its header (garnet.rollback.checkpoint_to_bytes).
        Only load bytes you wrote: the format is a pickle."""
        from .rollback import checkpoint_to_bytes
        snapshot = self.save_state() if snapshot is None else snapshot
        return checkpoint_to_bytes(snapshot, self.checkpoint_fingerprint())

    def state_from_bytes(self, data: bytes) -> dict:
        from .rollback import checkpoint_from_bytes
        return checkpoint_from_bytes(data, self.checkpoint_fingerprint(),
                                     getattr(self.inner, "xp", np))
