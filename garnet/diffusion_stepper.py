"""The diffusion transient (:class:`~garnet.transient.TransientSolver`) as a
step-wise, checkpointable solver for coupling hosts (:mod:`garnet.rollback`,
:mod:`garnet.coupling_backends`).

``TransientSolver.solve`` runs its march as closures over one shared state
(``step_once`` = one pass of the former loop body, ``capture`` / ``restore`` =
the march state, ``set_target`` = the end of the next step); ``solve`` loops
over ``step_once`` itself, so the stepper and ``solve`` are the same code path
(a fixed-width march through the stepper is bit-identical to ``solve``).

Two modes:

* fixed steps (the default): one step per :meth:`advance`, every time scheme
  -- backward Euler, BDF (any width: variable coefficients), the
  theta-method / Crank-Nicolson (any width), FTM / FTM2 / FTM-BDF2 --
  both step solvers (fixed point, monolithic with implicit feedback),
  batching, meshes;
* adaptive (``adaptive_bdf`` or ``adaptive_ftm``, with the coupled run's
  horizon ``t_end``): :meth:`advance` is a coupling WINDOW -- the controller
  chooses the steps inside it (rejections included) and lands exactly on
  the window end, which it treats as one more stop like an alignment time.
  So a windowed march equals ``solve`` with ``step_alignment_times`` at the
  window ends -- or, with ``restart_windows`` (the default for adaptive BDF),
  with ``bdf_restart_times`` there: partner fields held per window make the
  cross sections jump at window starts, and a BDF error estimate across a
  jump fails at any width, so the history restarts there like at an event
  (adaptive FTM's step doubling needs no restart). Restarts and alignment
  times inside (0, t_end) work as in ``solve``. The controller state
  (proposed width, rejection streak, order) is part of the checkpoint.
  Both run on garnet.time_march (AdaptiveWindowStepper over
  DiffusionDriverStepper: the loop's step body, the shared controllers --
  the loop's own were retired on 2026-12-11 and 2026-12-29).

Graded startup drives the widths itself and stays with ``solve``; fixed-step
restarts / alignment (indexed on a precomputed schedule) too.

March state (checkpointed, :meth:`save_state`): the step count, the flux (restored
in place: it aliases the batch stack and the Krylov workspaces), fission
source, precursors and their history, the time-scheme object (its history),
controller state and all result traces, plus this stepper's clock anchoring
and inputs -- and what initialize() derived that the march uses: k0 (the t = 0
eigenvalue every step divides the fission source by), the coarse adjoint and
the adaptive width limits. So a checkpoint restores onto a fresh stepper of
the same problem initialized from other inputs (a disk restart whose
replacement solver started at another temperature) and continues the saved
march, not one with another k0. Not checkpointed: fields, operators,
workspaces -- a restore invalidates the field key, so the next step rebuilds
them -- the work counters, and the t = 0 steady result ``result().steady``
(the replacement's own). ``state_to_bytes`` writes a header (format number,
problem fingerprint); ``state_from_bytes`` refuses another format or problem.
"""

from __future__ import annotations

import copy

import numpy as np

from .backend import asnumpy
from .capabilities import Unsupported, refuse
from .rollback import backend_name, checkpoint_from_bytes, checkpoint_to_bytes

_FIXED_ONLY_REFUSED = ("bdf_restart_times", "step_alignment_times")


class DiffusionTransientStepper:
    """One diffusion transient, advanced step by step, with checkpoints.

    solver : a :class:`~garnet.transient.TransientSolver`.
    solve_options : keyword arguments of :meth:`TransientSolver.solve`
        (tol_step, time_scheme, step_solver, rebalance, ...), except the
        schedule-driving ones (adaptive_bdf, adaptive_ftm, bdf_restart_times,
        step_alignment_times, a graded bdf_startup), refused here.
    """

    def __init__(self, solver, *, t_end: float | None = None,
                 restart_windows: bool | None = None, **solve_options):
        self.adaptive = (solve_options.get("adaptive_bdf") is not None
                         or solve_options.get("adaptive_ftm") is not None)
        if self.adaptive and t_end is None:
            raise ValueError("adaptive stepping needs the coupled run's horizon t_end")
        if not self.adaptive:
            for key in _FIXED_ONLY_REFUSED:
                if solve_options.get(key) is not None:
                    raise Unsupported(f"{key} with fixed steps is not supported by the "
                                      f"stepper (use solve, or adaptive)")
        if solve_options.get("bdf_startup", "uniform") != "uniform":
            refuse(getattr(solver, "grid", None), "diffusion", "stepper_graded",
                   otherwise="a graded bdf_startup drives the widths: use solve")
        self.solver = solver
        self.t_end = None if t_end is None else float(t_end)
        #: adaptive BDF: restart the history at every window start (default):
        #: with partner fields held per window the cross sections jump there,
        #: and a BDF error estimate across a jump cannot pass at any width.
        #: Adaptive FTM (step doubling) needs no restart.
        self.restart_windows = (solve_options.get("adaptive_bdf") is not None
                                if restart_windows is None else bool(restart_windows))
        self.options = solve_options
        self.xp = solver.xp
        self.inputs: dict = {}
        self._provider = None
        self._march = None
        #: adaptive windows run on garnet.time_march (AdaptiveWindowStepper
        #: over DiffusionDriverStepper: the loop's step body under the shared
        #: controllers, adaptive BDF or step doubling); the loop's own
        #: controllers are retired (2026-12-11, 2026-12-29).
        self._bdf_adaptive = solve_options.get("adaptive_bdf") is not None
        from .transient import _check_adaptive_ftm, _default_step_solver
        step_solver = _default_step_solver(solver, solve_options.get("step_solver"), **{
            k: v for k, v in solve_options.items() if k != "step_solver"})
        if self._bdf_adaptive and step_solver != "monolithic":
            raise ValueError("adaptive_bdf currently requires step_solver='monolithic'")
        if self.adaptive and not self._bdf_adaptive:
            _check_adaptive_ftm(solver, step_solver,
                                solve_options.get("time_scheme", "backward-euler"),
                                solve_options.get("time_weight"),
                                solve_options.get("ftm_kwargs"))
        self._window = None

    # ---- external fields ----------------------------------------------------------
    def set_problem(self, problem_at, *, with_inputs: bool = False) -> None:
        """``problem_at(t)`` or, with ``with_inputs``, ``problem_at(t, inputs)``
        (cross sections from external fields, :meth:`set_input`). Return the
        SAME objects while nothing changed (the solver rebuilds on identity)."""
        if with_inputs:
            self._provider = problem_at
            self.solver.problem_at = lambda t: self._provider(t, self.inputs)
        else:
            self.solver.problem_at = problem_at

    def set_input(self, name: str, values) -> None:
        self.inputs[name] = np.array(asnumpy(values), dtype=float, copy=True)

    # ---- march ----------------------------------------------------------------------
    def initialize(self, dt: float) -> None:
        """Steady state at t = 0 (critically adjusted, P(0) = 1, precursors at
        equilibrium) and the step operators for the first width ``dt``."""
        dt = float(dt)
        self._t_anchor, self._n_anchor, self._dt_anchor = 0.0, 0, dt
        if self.adaptive:
            from .time_march import AdaptiveDoublingMarch, AdaptiveMarch, AdaptiveWindowStepper
            schedule = ("adaptive_bdf", "adaptive_ftm", "bdf_restart_times", "step_alignment_times",
                        "bdf_startup")
            driver = DiffusionDriverStepper(
                self.solver, {k: v for k, v in self.options.items() if k not in schedule})
            self._window = AdaptiveWindowStepper(
                driver, t_end=self.t_end, adaptive=self.options["adaptive_bdf" if self._bdf_adaptive
                                                                   else "adaptive_ftm"],
                march=AdaptiveMarch if self._bdf_adaptive else AdaptiveDoublingMarch,
                restart_windows=self.restart_windows,
                restart_times=self.options.get("bdf_restart_times"),
                align_times=self.options.get("step_alignment_times"))
            self._window.initialize(dt)
            self._march = driver._march          # the closures: time, flux, ...
            return
        self._march = self.solver.solve(t_end=dt, dt=dt, _march_only=True, **self.options)

    @property
    def time(self) -> float:
        return float(self._march.time())

    @property
    def step_count(self) -> int:
        return int(self._march.step_count()) - 1

    @property
    def power(self) -> float:
        return float(self._march.power())

    @property
    def flux(self):
        return self._march.flux()

    def fission_rate_density(self):
        """sum_g nu Sigma_f,g phi_g / k0 per cell (backend array): the source
        whose (volume-weighted) sum is :attr:`power`."""
        return self._march.fission_source()

    def _target_time(self, dt):
        """End of the next fixed step: anchor + m dt at a constant width (a fixed march hits n dt exactly, as solve does); a
        width change re-anchors at the current time."""
        if dt != self._dt_anchor:
            return self.time + dt, True
        return self._t_anchor + (self.step_count - self._n_anchor + 1) * dt, False

    def advance(self, dt: float):
        """One step of width ``dt`` to ``time + dt``. Every scheme accepts any
        width: the theta-method / Crank-Nicolson rescales the (1 - w) half it
        carries to the new width (ThetaMethod.prepare_step)."""
        if self._march is None:
            raise RuntimeError("call initialize() first")
        dt = float(dt)
        if not np.isfinite(dt) or dt <= 0.0:
            raise ValueError("dt must be finite and positive")
        if self.adaptive:
            return self._window.advance(dt)
        # No theta-method refusal of a width change (removed 2026-12-16): the
        # loop's ThetaMethod.prepare_step rescales the carried (1 - w) v h F^n
        # half to the new width, and CN stays second order on alternating
        # 0.6h/1.4h widths (observed order 2.01, review wave 2 A; see
        # tests/verification/test_review_cn_widths.py).
        t, reanchor = self._target_time(dt)
        t_before, n_before = self.time, self.step_count
        self._march.set_target(t, dt)
        while self.step_count == n_before:
            self._march.step_once()
        if reanchor:
            self._t_anchor, self._n_anchor, self._dt_anchor = t_before, n_before, dt
        return self.time

    def restart(self) -> None:
        """The next step leaves a discontinuity: restart the multistep history
        there, as a ``bdf_restart_times`` event of :meth:`TransientSolver.solve`
        (the other steppers' ``restart()``; Model.stepper's docstring has
        promised it since T7, issue raised with PR #8). Fixed steps mark the
        next step; adaptive BDF restarts its window controller now; adaptive
        FTM (step doubling) carries no multistep history."""
        if self._march is None:
            raise RuntimeError("call initialize() first")
        if self._bdf_adaptive:
            self._window.restart()
        elif not self.adaptive:
            self._march.restart_next()

    # ---- checkpoints ------------------------------------------------------------------
    def save_state(self) -> dict:
        if self._march is None:
            raise RuntimeError("call initialize() first")
        if self.adaptive:      # the march, the controller and the window clock
            return dict(window=self._window.save_state(), inputs=copy.deepcopy(self.inputs))
        return dict(march=self._march.capture(), inputs=copy.deepcopy(self.inputs),
                    clock=(self._t_anchor, self._n_anchor, self._dt_anchor, 0))

    def restore_state(self, snapshot: dict) -> None:
        if self.adaptive:
            self._window.restore_state(snapshot["window"])
            self.inputs = copy.deepcopy(snapshot["inputs"])
            return
        self._march.restore(snapshot["march"])
        self.inputs = copy.deepcopy(snapshot["inputs"])
        self._t_anchor, self._n_anchor, self._dt_anchor = snapshot["clock"][:3]

    def state_to_bytes(self, snapshot: dict | None = None) -> bytes:
        """The checkpoint with its format number and problem fingerprint
        (garnet.rollback.checkpoint_to_bytes). Self-contained: it carries
        k0 and the other initialize()-derived state the march uses, so it
        restores onto a fresh stepper of the same problem initialized from
        other inputs."""
        snapshot = self.save_state() if snapshot is None else snapshot
        return checkpoint_to_bytes(snapshot, self.checkpoint_fingerprint())

    def state_from_bytes(self, data: bytes) -> dict:
        """Refused, naming the field, if written for another problem."""
        return checkpoint_from_bytes(data, self.checkpoint_fingerprint(), self.xp)

    def checkpoint_fingerprint(self) -> dict:
        march = self._march
        return dict(stepper=type(self).__name__, solver=type(self.solver).__name__,
                    grid=tuple(int(n) for n in self.solver.grid.shape),
                    groups=len(march.flux()) if march is not None else None,
                    families=int(self.solver.kinetics.n_families),
                    scheme=march.scheme().name if march is not None else None,
                    adaptive=self.adaptive, backend=backend_name(self.xp),
                    # adaptive: the shared controllers' state (2026-12-11, FTM
                    # 2026-12-29), not the retired loop's -- refused by name
                    **(dict(controller="time_march") if self.adaptive else {}),
                    # moving fuel: the checkpoint carries the loop's delay line
                    **(dict(precursor_drift=True)
                       if getattr(self.solver, "precursor_flow", None) is not None else {}))

    def result(self):
        """The :class:`~garnet.transient.TransientResult` of the march so far."""
        if self.adaptive:
            return self._window.result()        # with the controller's diagnostics
        return self._march.result()


class DiffusionDriverStepper:
    """The diffusion transient on the stepper protocol of
    :mod:`garnet.time_march` (``initialize``, ``advance(h, to=)``,
    ``restart``, ``scheme``, ``error_state``, ``startup_rates``, checkpoints,
    ``result``): one step of the given width per :meth:`advance`, through the
    body of :meth:`TransientSolver.solve`'s march (its closures,
    ``_march_only``), the schedule, events and graded start from the shared
    driver. ``options``: the solve keywords other than the schedule-driving
    ones (``bdf_restart_times``, ``bdf_startup``, the adaptive controllers,
    ``step_alignment_times``)."""

    #: garnet.time_march.march passes the schedule's step ends (``to=``), as
    #: the loop's own schedule hits them
    exact_targets = True

    def __init__(self, solver, options):
        self.solver = solver
        self.options = dict(options)
        self.xp = solver.xp
        self._march = None
        self._order_selection = False
        self.variable_dt = False                 # (set by the drivers; widths may vary)
        kin = solver.kinetics
        self.beta = np.asarray(kin.beta, dtype=float)   # (I,) or per material (M, I)
        self.lam = np.asarray(kin.decay, dtype=float)
        # A coupled driver's hooks, for garnet.time_march.AdaptiveMarch, only
        # when given (the loop's adaptive_error_state & co., same contract):
        # its state in the error norm, its candidate-order defects, the order
        # chosen after an accepted step.
        for hook, name in (("adaptive_error_state", "external_error_state"),
                           ("adaptive_order_error_state", "external_order_error_state"),
                           ("adaptive_order_callback", "order_selected")):
            if getattr(solver, hook, None) is not None:
                setattr(self, name, getattr(solver, hook))

    @property
    def G(self) -> int:
        return len(self._march.flux())

    def initialize(self, dt: float) -> None:
        dt = float(dt)
        self._march = self.solver._loop_solve(t_end=dt, dt=dt, _march_only=True,
                                              **self.options)
        self._t_anchor, self._n_anchor, self._dt_anchor = 0.0, 0, dt
        if self._order_selection:          # asked for before the march existed
            self._march.scheme().enable_order_selection()

    @property
    def scheme(self):
        if self._march is None:          # the schedule is built before initialize
            from .timescheme import make_time_scheme
            return make_time_scheme(self.options.get("time_scheme", "backward-euler"),
                                    self.options.get("time_weight"))
        return self._march.scheme()

    @property
    def time(self) -> float:
        return float(self._march.time())

    @property
    def step_count(self) -> int:
        return int(self._march.step_count()) - 1

    @property
    def power(self) -> float:
        return float(self._march.power())

    def advance(self, dt: float, *, to: float | None = None):
        """One step of width ``dt``, to ``time + dt`` (anchored: n dt exactly
        at a constant width, as the loop's own schedule) or to ``to``. Every
        scheme accepts any width (the theta-method rescales its carried half;
        the refusal was removed 2026-12-16)."""
        dt = float(dt)
        t_before, n_before = self.time, self.step_count
        if to is not None:
            t, reanchor = float(to), True
        elif dt != self._dt_anchor:
            t, reanchor = t_before + dt, True
        else:
            t, reanchor = self._t_anchor + (n_before - self._n_anchor + 1) * dt, False
        import time as _time
        from .kinetics_stepper import StepInfo
        t0 = _time.perf_counter()
        self._march.set_target(t, dt)
        while self.step_count == n_before:
            self._march.step_once()
        if reanchor:
            self._t_anchor, self._n_anchor, self._dt_anchor = t_before, n_before, dt
        its = self._march.step_iterations()
        feedback = self._march.feedback_iterations()
        return StepInfo(time=self.time, dt=dt, power=self.power,
                        sweeps=int(its[-1]) if its else 0,
                        seconds=_time.perf_counter() - t0,
                        feedback_iterations=int(feedback[-1]) if feedback else None)

    def restart(self) -> None:
        self._march.restart_next()

    # ---- step doubling (garnet.time_march.AdaptiveDoublingMarch) ------------------
    def set_provisional(self, on: bool) -> None:
        """Trial steps: a non-positive end state is the controller's to reject."""
        self._march.set_provisional(on)

    def merge_steps(self, count: int, width: float) -> None:
        self._march.merge_steps(count, width)
        self._t_anchor, self._n_anchor = self.time, self.step_count

    @property
    def step_order(self) -> int:
        return int(self._march.time_orders()[-1])

    def population(self) -> float:
        return float(self._march.population())

    def error_weights(self):
        return self._march.volume_weights()

    def error_state(self):
        return self._march.error_state()

    def startup_rates(self, h):
        return self._march.startup_rates(h)

    def startup_prediction(self, h):
        """The loop's own startup prediction (flux + precursors): the shared
        driver uses it instead of its generic formula, bit for bit the loop."""
        return self._march.startup_prediction(h)

    def enable_order_selection(self):
        self._order_selection = True
        if self._march is not None:
            self._march.scheme().enable_order_selection()

    def select_order(self, order):
        self.scheme.select_order(order)

    def save_state(self) -> dict:
        return dict(march=self._march.capture(),
                    clock=(self._t_anchor, self._n_anchor, self._dt_anchor))

    def restore_state(self, snapshot: dict) -> None:
        self._march.restore(snapshot["march"])
        self._t_anchor, self._n_anchor, self._dt_anchor = snapshot["clock"]

    def result(self):
        return self._march.result()
