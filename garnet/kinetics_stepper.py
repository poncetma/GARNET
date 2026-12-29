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
from .capabilities import Unsupported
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

    # ---- the within-step fixed point (garnet._step_kernel.FixedPointDriver) ----------
    #: with anderson_depth 1 (plain Picard), the sweeps in a row whose
    #: fission-source update reverses the previous one (cosine < -1/2) with
    #: no contraction over the period (change > 0.9 x two sweeps before),
    #: after which the step switches to Anderson over two pairs
    CYCLE_SWEEPS = 3
    #: steps that made that switch (a diagnostic, not checkpointed)
    cycle_switches = 0
    #: with the whole-core rebalance on and plain Picard, a sweep whose
    #: amplitude error W(delta) / Fx reverses sign with at least this ratio to
    #: the previous one (and contracts over the period, else it is the 2-cycle
    #: above) is a rebalance overshoot; CYCLE_SWEEPS of them in a row relax
    #: the rebalance (_relaxed_rebalance)
    REFLECT_RATIO = -0.5
    #: steps whose rebalance was relaxed (a diagnostic, not checkpointed)
    rebalance_relaxations = 0
    #: sweeps whose growing source change dropped the Anderson history (a
    #: diagnostic, not checkpointed; 2026-12-16)
    anderson_restarts = 0
    #: SP_N/SDP_N with the rebalance on (default or explicit): the sweeps in a
    #: row whose rebalance factor sits at its clamp (0.5 or 2) after which
    #: the step gives the rebalance up if anderson_depth > 1, or warns once
    #: under plain Picard (FixedPointDriver)
    FALLBACK_CLAMPS = 3
    #: steps that gave the rebalance up: Fx - W(delta) <= 0, or
    #: FALLBACK_CLAMPS clamped factors in a row, with anderson_depth > 1 (a
    #: diagnostic, not checkpointed; 2026-12-26)
    rebalance_fallbacks = 0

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
        # the stepper records its own (a theta restart step is backward Euler;
        # an FTM step may fall back to it)
        scheme = getattr(self, "scheme", None)
        self._order_used = None
        order = (None if scheme is None or getattr(self, "_ftm", False)    # known after it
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

    @staticmethod
    def _relaxed_rebalance(omega, ratios):
        """The rebalance weight omega (f -> 1 + omega (f - 1)) after sweeps
        whose amplitude error W(delta) / Fx changed by the per-sweep ratios
        ``ratios`` (negative: an overshoot) under the weight ``omega``.

        Why the rebalance overshoots. f = Fx / (Fx - W(delta)) gives the
        swept iterate the whole-core balance of a source in which every
        emitted neutron, fission or fixed (delayed plus the time source
        theta psi_old), yields the same fission. In the one-mode picture
        G(S) = rho_s S + rho_f Fx (emission units) the rebalanced Picard map
        has the amplitude ratio d = rho_s - omega rho_f (omega = 1: the plain
        rebalance; omega = 0: no rebalance, d = rho_s), exact (d = 0) only
        where rho_f = rho_s / omega. On the 2D/1D prism core the fixed source
        is mostly the thermal time source theta_2 phi_2 (theta_2 = 1/(v_2 dt)
        = 4e-3 at 1.25 ms), and a thermal neutron yields about twice the
        fission of a fission neutron born fast in that leaky 20 cm core.
        Measured 2026-12-16 (BE, dt 1.25 ms, t = 12.5 ms, tol_step 1e-8):
        without rebalance d = 0.961 (= rho_s), with it -0.943, so rho_f =
        1.90; omega = 0.515 below predicts d = 0.961 - 0.515 x 1.90 = -0.02,
        measured -0.022, after which the step converged in 10 more sweeps
        at the next mode's ratio (+0.26). At dt 2.5 ms (step 2): rho_s 0.975,
        d -0.74, omega 0.573, predicted -0.01, measured -0.03. d <= -1 is the
        Picard 2-cycle (CYCLE_SWEEPS, left to Anderson); -1 < d < -1/2 took
        22 to 200+ sweeps a step (_step).

        The cure. Taking rho_s = 1 (the time shift and beta take a few
        percent off the prompt multiplication), d = 1 - omega rho_f gives
        omega' = omega / (1 - d) (the Aitken weight); for rho_s < 1 the new
        ratio is (1 - rho_s) d / (1 - d) from omega = 1, still small.
        ``ratios``: the last two, whose geometric mean is the per-sweep d
        (consecutive ratios alternate, e.g. -0.926 / -0.958, a second mode
        beating with the first). Kept in [1/4, 1]: an overshoot only lowers
        the weight, and d < -3 is far outside what was measured."""
        d = -float(np.sqrt(ratios[-1] * ratios[-2])) if len(ratios) > 1 else float(ratios[-1])
        return min(max(omega / (1.0 - d), 0.25), 1.0)

    # ---- the step's sources (garnet._step_kernel) -------------------------------------
    _source = None

    def _step_source(self):
        """The stepper's :class:`~garnet._step_kernel.StepSource` (built on
        first use, once the group count is known; not part of a checkpoint:
        every step rebuilds its per-step fields)."""
        source = self._source
        if source is None:
            from ._kinetics import DelayedEmission
            from ._step_kernel import StepSource
            self._source = source = StepSource(DelayedEmission(self.solver.kinetics, self.G),
                                               self.beta, self.lam, self._drift)
        return source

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
            raise Unsupported("precursor drift: structured and triangular grids only")
        # symmetry planes a flow must not cross (the Cartesian 2D/1D
        # transient's reflective radial sides)
        self._drift = DriftCoupling(solver.precursor_flow, solver.grid,
                                    getattr(solver, "active", None), solver.kinetics,
                                    self.xp, solver.dtype, field_shape=field_shape,
                                    index=index,
                                    symmetry=getattr(solver, "drift_symmetry_faces", ()))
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
