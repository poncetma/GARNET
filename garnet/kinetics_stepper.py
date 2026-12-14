"""The common skeleton of the step-wise, checkpointable transient solvers.

A coupling host (preCICE, MOOSE; see :mod:`garnet.rollback`) drives a
transient one step at a time and rolls it back to a saved state. The physics
of a step differs per solver family -- S_N sweeps with an angular flux
(:class:`~garnet.sn_stepper.SNTransientStepper`), the SPN / SDPN moment block
(:class:`~garnet.spn_stepper.SDPNTransientStepper`) -- but the bookkeeping
around it is the same, and lives here:

* the clock: step count, end time of the next step, and the *anchoring* that
  makes a fixed-width march hit ``n * dt`` exactly (as the former fixed-step
  loops did) while a width change re-anchors at the current time;
* the external inputs (``set_input``) and the problem provider
  (``set_problem``: ``problem_at(t)`` or ``problem_at(t, inputs)``);
* the traces (times, power, iterations per step);
* the checkpoint: ``_STATE_KEYS`` = the base keys + the subclass's
  ``_MARCH_KEYS`` (everything the march carries from one step to the next),
  deep-copied by :class:`~garnet.rollback.StateCheckpointMixin`. Operators
  and engines are NOT checkpointed: a subclass compares what they hold with
  what the next step needs and rebuilds / reloads lazily.

A subclass implements ``initialize`` (calling :meth:`_start_clock` once the
initial state is set), ``_step(t, n, dt)`` (one step to time ``t``; returns
(power, iterations)) and ``_accepts_width(dt)``; optionally ``_after_step``
and ``_after_restore``.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from .backend import asnumpy
from .rollback import StateCheckpointMixin


@dataclass
class StepInfo:
    """What one ``advance`` did."""
    time: float              # end of the step
    dt: float
    power: float             # total fission source, P(0) = 1
    sweeps: int              # within-step fixed-point iterations
    seconds: float
    # coupled feedback iterations of the step (the diffusion march with
    # feedback_iteration); None where the stepper has no such loop
    feedback_iterations: int | None = None


class KineticsStepper(StateCheckpointMixin):
    _BASE_KEYS = ("_t", "_n", "_t_anchor", "_n_anchor", "_dt_anchor", "inputs",
                  "_times", "_power", "_step_its", "_step_orders")
    _MARCH_KEYS: tuple = ()
    _WIDTH_HINT = "this stepper accepts no width change"

    def __init_subclass__(cls, **kw):
        super().__init_subclass__(**kw)
        cls._STATE_KEYS = KineticsStepper._BASE_KEYS + tuple(cls._MARCH_KEYS)

    def __init__(self, solver):
        self.solver = solver
        self._step_orders = []        # the time order of every accepted step
        self.xp = solver.xp
        self.problem_at = solver.problem_at
        self._with_inputs = False
        self.inputs: dict = {}
        self._initialized = False

    # ---- properties ---------------------------------------------------------------
    @property
    def time(self) -> float:
        return self._t

    @property
    def step_count(self) -> int:
        return self._n

    @property
    def power(self) -> float:
        return self._power[-1]

    # ---- external fields ------------------------------------------------------------
    def set_problem(self, problem_at, *, with_inputs: bool = False) -> None:
        """Replace the problem provider. ``with_inputs``: it is called as
        ``problem_at(t, inputs)`` with the external fields of
        :meth:`set_input` (a coupled run: cross sections from a temperature),
        else as ``problem_at(t)``. Return the SAME objects while nothing
        changed, or the operators are rebuilt every step."""
        self.problem_at = problem_at
        self._with_inputs = bool(with_inputs)

    def set_input(self, name: str, values) -> None:
        """Store an external field (e.g. a temperature from the thermal side)
        for the problem provider. Copied to the host; part of a checkpoint."""
        self.inputs[name] = np.array(asnumpy(values), dtype=float, copy=True)

    def _raw_problem(self, t):
        if self._with_inputs:
            return self.problem_at(t, self.inputs)
        return self.problem_at(t)

    # ---- clock ------------------------------------------------------------------------
    def _start_clock(self, dt):
        self._initialized = True
        self._t, self._n = 0.0, 0
        self._t_anchor, self._n_anchor = 0.0, 0
        self._dt_anchor = None if dt is None else float(dt)

    def _target_time(self, dt):
        """End time of the next step. At a constant width it is anchor + m dt
        (so a fixed-width march hits n dt exactly); a width change re-anchors
        at the current time."""
        if self._dt_anchor is None or dt != self._dt_anchor:
            return self._t + dt, True
        return self._t_anchor + (self._n - self._n_anchor + 1) * dt, False

    def _accepts_width(self, dt) -> bool:
        return True

    # ---- one step ---------------------------------------------------------------------
    def advance(self, dt: float, *, to: float | None = None) -> StepInfo:
        """Advance one step of width ``dt`` to ``time + dt``.

        ``to``: the exact end time instead (a step aligned to an event or to
        the end of the run, which ``time + dt`` can miss by the last bit).

        On failure (the within-step fixed point does not converge) a
        RuntimeError is raised and the state is undefined: restore a
        checkpoint (the coupling controllers do) before stepping again."""
        if not self._initialized:
            raise RuntimeError("call initialize() first")
        dt = float(dt)
        if not np.isfinite(dt) or dt <= 0.0:
            raise ValueError("dt must be finite and positive")
        if self._dt_anchor is not None and dt != self._dt_anchor and not self._accepts_width(dt):
            raise ValueError(f"step width changed ({self._dt_anchor:g} -> {dt:g}): "
                             f"{self._WIDTH_HINT}")
        if to is None:
            t, reanchor = self._target_time(dt)
        else:
            t, reanchor = float(to), True
        n = self._n + 1
        step_t0 = time.perf_counter()
        if len(self._times) <= 1:                    # a fresh march
            self._step_orders = []
        # the order the step uses: the scheme's for step n, read BEFORE the
        # step (a BDF order follows the history the step then extends), unless
        # the stepper records its own (a theta restart step is backward Euler)
        scheme = getattr(self, "scheme", None)
        self._order_used = None
        order = (None if scheme is None
                 else int(getattr(scheme, "order_at", lambda _n: scheme.order)(n)))
        P, sweeps = self._step(t, n, dt)
        if self._order_used is not None:
            order = self._order_used
        self._step_orders.append(order)
        if reanchor:
            self._t_anchor, self._n_anchor, self._dt_anchor = self._t, self._n, dt
        self._t, self._n = t, n
        self._times.append(t)
        self._power.append(P)
        self._step_its.append(sweeps)
        self._after_step(t, P, sweeps, step_t0)
        return StepInfo(time=t, dt=dt, power=P, sweeps=sweeps,
                        seconds=time.perf_counter() - step_t0)

    def _step(self, t, n, dt):
        raise NotImplementedError

    def _after_step(self, t, P, sweeps, step_t0):
        pass

    # ---- checkpoints ------------------------------------------------------------------
    def save_state(self) -> dict:
        """An in-memory checkpoint of the march state (deep copy: device
        arrays are copied on the device). Restorable any number of times."""
        if not self._initialized:
            raise RuntimeError("call initialize() first")
        return super().save_state()

    def restore_state(self, snapshot: dict) -> None:
        """Return to a checkpoint. The snapshot is not consumed (it is copied
        again), so one checkpoint serves every coupling iteration. Operators
        are re-synchronized lazily by the next :meth:`advance`."""
        if not self._initialized:
            raise RuntimeError("call initialize() first")
        super().restore_state(snapshot)
        self._after_restore()

    # ---- moving fuel (garnet.precursor_drift) ----------------------------------------
    _drift = None

    def _make_drift(self, field_shape=None, index=None):
        """The solver's ``precursor_flow`` as a DriftCoupling (None without
        one); its delay line joins this instance's checkpoint.
        ``field_shape``/``index``: the solver's cell layout
        (:meth:`DriftCoupling.set_layout`)."""
        solver = self.solver
        if getattr(solver, "precursor_flow", None) is None:
            return
        from .grid import Grid
        from .precursor_drift import DriftCoupling
        from .tri import TriGrid
        if solver.kinetics.chi_delayed is None:
            raise ValueError("precursor drift needs kinetics.chi_delayed: precursors "
                             "carried out of the fuel emit with it, not a material chi")
        if not isinstance(solver.grid, (Grid, TriGrid)):
            raise NotImplementedError("precursor drift: structured and triangular grids only")
        self._drift = DriftCoupling(solver.precursor_flow, solver.grid,
                                    getattr(solver, "active", None), solver.kinetics,
                                    self.xp, solver.dtype, field_shape=field_shape,
                                    index=index)
        self._STATE_KEYS = type(self)._STATE_KEYS + ("_drift_snapshot",)

    @property
    def _drift_snapshot(self):
        return self._drift.state()

    @_drift_snapshot.setter
    def _drift_snapshot(self, state):
        self._drift.set_state(state)

    def precursor_transport_rates(self):
        """Per family U C - b_in C_in now (garnet.time_march's start-up
        predictor subtracts it); None without a moving field."""
        if self._drift is None or not self._drift.moving(self._t):
            return None
        return self._drift.transport_rates(self._t, self._C_hist[0])

    def _drift_traces(self) -> dict:
        drift = self._drift
        return dict(precursor_inlet=[] if drift is None else list(drift.inlet_trace),
                    precursor_outlet=[] if drift is None else list(drift.outlet_trace))

    def _march_record(self) -> dict:
        """The per-step record every method's TransientResult carries, as the
        diffusion transient's (T7, 2026-12-11): the time scheme, the order and
        the width of each accepted step. Before, a transport stepper's result
        said "backward-euler" for any scheme and left both lists empty unless
        garnet.time_march.march filled them afterwards."""
        scheme = getattr(self, "scheme", None)
        return dict(time_scheme=getattr(scheme, "name", "backward-euler"),
                    time_orders=list(self._step_orders),
                    step_widths=[float(w) for w in np.diff(np.asarray(self._times, float))])

    def checkpoint_fingerprint(self) -> dict:
        """What :meth:`state_from_bytes` requires to match: the stepper, the
        grid, the groups, the precursor families, the time scheme and the
        array backend (garnet.rollback.checkpoint_from_bytes)."""
        from .rollback import backend_name
        scheme = getattr(self, "scheme", None)
        return dict(stepper=type(self).__name__, solver=type(self.solver).__name__,
                    order=getattr(self.solver, "order", None),
                    grid=tuple(int(n) for n in self.solver.grid.shape),
                    groups=int(getattr(self, "G", 0) or 0),
                    families=int(self.solver.kinetics.n_families),
                    scheme=getattr(scheme, "name", None),
                    backend=backend_name(self.xp),
                    # moving fuel: the checkpoint carries the loop's delay line
                    **(dict(precursor_drift=True)
                       if getattr(self.solver, "precursor_flow", None) is not None else {}))

    def _after_restore(self):
        pass
