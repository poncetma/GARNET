"""Step-wise time-dependent S_N transport with checkpoint / rollback.

:class:`SNTransientStepper` is the time loop of
:class:`~garnet.transient.TransientSNSolver` turned inside out: instead of one
``solve(t_end, dt)`` call that owns every piece of state in local variables,
the stepper keeps the march state on the object and advances it one step at a
time,

    stepper = SNTransientStepper(solver, time_scheme="backward-euler")
    stepper.initialize()                 # steady S_N state at t = 0
    stepper.advance(dt)                  # one step, to stepper.time
    snap = stepper.save_state()          # in-memory checkpoint
    stepper.advance(dt)
    stepper.restore_state(snap)          # back to the checkpoint, bit-exact

so that an *external* driver -- a preCICE participant loop or a MOOSE
``ExternalProblem`` -- can own the time loop, repeat a coupling window
(implicit coupling, fixed-point iterations) and cut a failed step. See
:mod:`garnet.rollback` for the generic controller and
:mod:`garnet.coupling_backends` for the preCICE and MOOSE adapters.

``TransientSNSolver.solve`` itself runs on this class, so the two share one
implementation: the stepper reproduces the former ``solve`` bit for bit at a
fixed step (checked on twelve configurations -- Cartesian and triangular
engines, BE/BDF2/BDF3/Crank-Nicolson, CMFD, P2, in-place material updates,
rebalance -- before and after the refactor, 2026-12-02).

What a checkpoint holds (:meth:`save_state`): the time and step counters, the
scalar and angular fluxes, the fission source, the precursor history, the
time scheme's carried-field history, the engine-held boundary/moment state,
the external input fields, and the output traces. Everything is deep-copied
(on the GPU: device copies), so a checkpoint is independent of later steps.
What it does *not* hold is the transport engine itself (operators, sweep
schedules, factorizations): those are a function of the materials and the
time-step shift, and the stepper re-synchronizes the engine to the restored
state before the next step (see :meth:`_sync_engine`).
"""

from __future__ import annotations

import copy
import time

import numpy as np

from .backend import asnumpy, synchronize
from .kinetics_stepper import KineticsStepper, StepInfo  # noqa: F401 (StepInfo re-exported)
from .timescheme import ThetaMethod, TimeScheme


class SNTransientStepper(KineticsStepper):
    """One S_N transient, advanced step by step, with checkpoints.

    Parameters
    ----------
    solver : a :class:`~garnet.transient.TransientSNSolver` -- the grid,
        kinetics, engine class and options. Its ``problem_at`` is used unless
        :attr:`problem_at` is replaced (a coupled run makes the materials a
        function of external fields, see :meth:`set_input`).
    tol_step, max_sweeps, anderson_depth, steady_kwargs, time_scheme,
    time_weight, verbose, rebalance, update_in_place : as for
        :meth:`TransientSNSolver.solve`.
    variable_dt : allow the step width to change between steps for BDF
        (variable-coefficient BDF, :meth:`BDF.prepare_step`) and the
        theta-method (its carried explicit half rescaled to the new width,
        :meth:`ThetaMethod.prepare_step`). Backward Euler accepts any width
        without it (its only dt dependence is the collision shift). Off by
        default because the fixed-width path uses the exact coefficient
        tables, which the variable-coefficient formula reproduces only to
        round-off.
    """

    # k0: the t = 0 eigenvalue every step divides the fission source by --
    # checkpointed, so a restore onto a stepper initialized from other inputs
    # continues the saved march (plan, round item 6)
    _MARCH_KEYS = ("_phi", "_psi", "_S", "_S_prev", "_C_hist", "_state", "_sch_psi",
                   "_sch_phi", "_restart_pending", "_rate_end", "_rate_end_psi", "k0")
    _WIDTH_HINT = "only backward Euler, or any scheme with variable_dt=True, accepts variable widths"

    def __init__(self, solver, *, tol_step: float = 1e-6, max_sweeps: int = 200,
                 anderson_depth: int = 5, steady_kwargs: dict | None = None,
                 time_scheme: str = "backward-euler", time_weight: float | None = None,
                 verbose: int = 0, rebalance: bool = False,
                 update_in_place: bool = True, variable_dt: bool = False,
                 initial_steady=None):
        from .timescheme import BDF, FrequencyTransform, make_time_scheme
        super().__init__(solver)
        self.tol_step = tol_step
        self.max_sweeps = max_sweeps
        self.anderson_depth = anderson_depth
        self.steady_kwargs = steady_kwargs
        # a converged steady result of the same discretization (``solver``,
        # ``raw``; see SDPNTransientStepper): no eigen solve of its own
        self.initial_steady = initial_steady
        self.verbose = verbose
        self.rebalance = rebalance
        self.update_in_place = update_in_place
        self.variable_dt = bool(variable_dt)
        kin = solver.kinetics
        self.beta = [float(b) for b in kin.beta]
        self.lam = [float(l) for l in kin.decay]
        scheme = make_time_scheme(time_scheme, time_weight)
        if isinstance(scheme, FrequencyTransform):
            raise NotImplementedError("FTM currently supports diffusion only, not S_N")
        if not scheme.is_bdf and any(b != 0.0 for b in self.beta):
            # The precursor substitution is of BDF form (see timescheme.py);
            # the theta-method carries F^n instead of past states and has no
            # matching treatment, so refuse rather than silently run a
            # mismatched-order scheme.
            raise NotImplementedError(
                f"{scheme.name} is prompt-only: its precursor treatment has "
                f"not been derived. Use time_scheme='backward-euler' or 'bdf2' "
                f"with delayed neutrons (beta != 0).")
        self.scheme = scheme
        # width changes: backward Euler always, any other scheme with variable_dt
        self._be = type(scheme) is TimeScheme
        self._bdf = isinstance(scheme, BDF)
        # Moving fuel (garnet.precursor_drift), in the engine's cell layout:
        # (nx, ny) on the 2-D Cartesian engine (an nz = 1 grid), the grid's
        # shape on the triangular engines; an engine with another layout
        # (the 2D/1D stacked planes) gives it once built (t_drift_layout)
        if getattr(solver, "precursor_flow", None) is not None:
            self._make_drift(field_shape=self._drift_field_shape(solver.grid))

    def _drift_field_shape(self, grid):
        from .grid import Grid
        if isinstance(grid, Grid):
            if tuple(grid.shape)[-1] != 1:
                raise NotImplementedError(
                    "precursor drift with S_N on a Cartesian grid: the 2-D engine (a Grid "
                    "with nz = 1), or the 2D/1D transient (method='sn-2d1d') in 3-D")
            return tuple(grid.shape[:2])
        return None

    def _accepts_width(self, dt) -> bool:
        return self._be or self.variable_dt

    def restart(self) -> None:
        """A discontinuity before the next step (an event: the materials jump
        there). BDF discards its history (next step at order one); the
        theta-method re-seeds its explicit half at the event's right side, as
        the diffusion transient (:meth:`_reseed_theta`)."""
        if not self._initialized:
            raise RuntimeError("call initialize() first")
        self._C_hist = self._C_hist[:1]
        if isinstance(self.scheme, ThetaMethod):
            self._restart_pending = True       # re-seed F^n on the next step
        else:
            self._sch_psi.start(self._psi)
            self._sch_phi.start([p.copy() for p in self._phi])

    # ---- adaptive control (garnet.time_march) -----------------------------------------
    def error_state(self):
        """The fields of the adaptive error estimate, as in the diffusion
        transient: the scalar flux per group, then the precursors per family."""
        return list(self._phi) + list(self._C_hist[0])

    @staticmethod
    def _adopt_steady(eng, initial):
        """The steady engine and result of ``initial`` in place of ``eng``'s
        own solve, after checking they are the same discretization: the same
        engine class and device, quadrature, spatial scheme and cross-section
        fields (the engine-held flux moments of a P_L solve come with it)."""
        given, raw = getattr(initial, "solver", None), getattr(initial, "raw", None)
        if given is None or raw is None:
            raise TypeError("initial_steady must be a steady result with its eigen solver "
                            "(``solver``) and result (``raw``): a model's "
                            "steady(method, keep_solver=True)")
        if not getattr(raw, "converged", False):
            raise ValueError("initial_steady must be a converged steady result")
        if type(given) is not type(eng) or getattr(given, "xp", None) is not eng.xp:
            raise ValueError("initial_steady was solved by another S_N engine or device")
        same = (getattr(given, "scheme", None) == getattr(eng, "scheme", None)
                and getattr(given, "_aniso", False) == getattr(eng, "_aniso", False))
        for name in ("mu", "eta", "xi", "w"):
            a, b = getattr(given, name, None), getattr(eng, name, None)
            same = same and ((a is None and b is None)
                             or (a is not None and b is not None
                                 and np.array_equal(np.asarray(asnumpy(a)),
                                                    np.asarray(asnumpy(b)))))
        for name in ("st", "ss_self", "nsf", "chi"):
            same = same and all(
                np.array_equal(np.asarray(asnumpy(x)), np.asarray(asnumpy(y)))
                for x, y in zip(getattr(given, name), getattr(eng, name)))
        if not same:
            raise ValueError("initial_steady is another discretization or problem: its "
                             "quadrature, scheme or cross sections differ from the "
                             "transient's at t = 0")
        return given, raw

    def _local_rates(self, eng, phi, C):
        """The local part of (1/v) dphi_g/dt with an engine's materials:
        -sigma_t phi + self-scatter + in-scatter + prompt fission + delayed
        emission, and the fission source. Streaming (-div J) is not in it:
        it does not depend on the materials."""
        iso, st, source = self._local_terms(eng, phi, C)
        return [iso[g] - st[g] * phi[g] for g in range(self.G)], source

    def _local_terms(self, eng, phi, C):
        """(isotropic source, Sigma_t, fission source) of an engine's
        materials at the flux ``phi`` and precursors ``C``: the isotropic part
        is self-scatter + in-scatter + prompt fission + delayed emission, the
        same on every ordinate; Sigma_t without the engine's time shift."""
        xp, G, kin = self.xp, self.G, self.solver.kinetics
        st = [xp.asarray(eng.st[g]) for g in range(G)]
        shift = getattr(eng, "sigma_t_shift", None)
        if shift is not None:        # the tri engine folds the time shift into st
            st = [st[g] - float(shift[g]) for g in range(G)]
        ss = [xp.asarray(eng.ss_self[g]) for g in range(G)]
        nsf = [xp.asarray(eng.nsf[g]) for g in range(G)]
        chi = [xp.asarray(eng.chi[g]) for g in range(G)]
        source = sum(nsf[g] * phi[g] for g in range(G)) / self.k0
        beta_total = sum(self.beta)
        delayed = sum(lam * c for lam, c in zip(self.lam, C))
        rates = []
        for g in range(G):
            if kin.chi_delayed is not None:
                cd = float(kin.chi_delayed[g])
                emission = (chi[g] - cd * beta_total) * source + cd * delayed
            else:
                emission = chi[g] * ((1.0 - beta_total) * source + delayed)
            r = emission + ss[g] * phi[g]
            for gf in range(G):
                sc = eng.scatter[gf][g]
                if gf != g and sc is not None:
                    r = r + xp.asarray(sc) * phi[gf]
            extra = getattr(eng, "t_local_source", None)
            if extra is not None:         # e.g. the 2D/1D axial leakage -L_z phi
                r = r + extra(g, phi[g])
            rates.append(r)
        return rates, st, source

    def _reseed_theta(self, eng, before, dt):
        """Re-seed the theta-method at an event, as the diffusion transient:
        F^n at the event's right side, from this step's (end-of-step)
        materials -- an O(h) approximation of problem_at(t_e+), so the step
        stays second order. With no streaming apply: at fixed psi only the
        local terms jump, so per ordinate
        (1/v) dpsi_m/dt(t_e+) = (1/v) dpsi_m/dt(t_e-) + d(q_iso) - d(Sigma_t) psi_m,
        the left limit from the last step's identity a0 theta (psi - Psi)
        (0 at the steady state), and the scalar flux likewise; the increment
        over the step is v dt times that. ``before``: the local terms of the
        pre-event engine."""
        G, kin = self.G, self.solver.kinetics
        phi, psi = self._phi, self._psi
        iso_a, st_a, source = self._local_terms(eng, phi, self._C_hist[0])
        iso_b, st_b, _ = before
        inc_phi, inc_psi = [], []
        for g in range(G):
            d_iso, d_st = iso_a[g] - iso_b[g], st_a[g] - st_b[g]
            vdt = float(kin.velocities[g]) * dt
            inc_phi.append(vdt * (self._rate_end[g] + d_iso - d_st * phi[g]))
            rate = eng.t_cell_to_psi(d_iso) - eng.t_cell_to_psi(d_st) * psi[g]
            if self._rate_end_psi is not None:
                rate = rate + self._rate_end_psi[g]
            inc_psi.append(vdt * rate)
        self._sch_psi.start(list(psi), increment=inc_psi)
        self._sch_phi.start([p.copy() for p in phi], increment=inc_phi)
        self._S_prev = source

    def startup_rates(self, h):
        """``(rates, source)`` for the explicit-Euler prediction of a step of
        width ``h`` with no history (t = 0, a restart), as the diffusion
        transient's ``startup_rates``: ``rates[g]`` = (1/v_g) dphi_g/dt at the
        right limit, with the materials probed just after the current time,
        and the fission source there. S_N has no streaming apply, and
        needs none: across a material jump at fixed psi only the local terms
        change, so (1/v) dphi/dt at the right limit is the left-limit rate
        (0 at the critical steady state, else the last step's identity
        a0 theta (phi - Phi)) plus the local terms with the new materials
        minus those with the old."""
        s, xp, G, kin = self.solver, self.xp, self.G, self.solver.kinetics
        phi, C = self._phi, self._C_hist[0]
        engines = {}

        def engine(spec):
            if all(a is b for a, b in zip(spec, self._eng_prob)):
                return self._eng
            key = tuple(id(a) for a in spec)
            if key not in engines:
                engines[key] = s._engine(spec)
            return engines[key]

        before = self._problem_spec(self._t)
        after = self._problem_spec(self._t + 1e-6 * h)
        rates_after, source = self._local_rates(engine(after), phi, C)
        if all(a is b for a, b in zip(after, before)):
            jump = [0.0] * G
        else:
            rates_before, _ = self._local_rates(engine(before), phi, C)
            jump = [a - b for a, b in zip(rates_after, rates_before)]
        return [self._rate_end[g] + jump[g] for g in range(G)], source

    def enable_order_selection(self):
        """Let the adaptive controller choose the BDF order (BDF schemes)."""
        self._sch_psi.enable_order_selection()
        self._sch_phi.enable_order_selection()

    def select_order(self, order):
        self._sch_psi.select_order(order)
        self._sch_phi.select_order(order)

    # ---- properties ---------------------------------------------------------
    @property
    def flux(self):
        """Scalar flux per group (backend arrays, the engine's cell layout)."""
        return list(self._phi)

    # ---- external fields ----------------------------------------------------
    def _problem_spec(self, t):
        return self.solver._problem(self._raw_problem(t))

    def fission_rate_density(self):
        """sum_g nu Sigma_f,g phi_g / k0 per cell (backend array, engine cell
        layout): the fission source the power trace integrates, so its sum is
        :attr:`power`."""
        return self._S

    # ---- start ----------------------------------------------------------------
    def initialize(self, dt: float | None = None) -> None:
        """Steady S_N state at t = 0, critically adjusted (k0) and normalized
        to P(0) = 1, precursors at equilibrium. ``dt``: configure the marching
        engine for this first width now (as ``TransientSNSolver.solve`` does);
        otherwise the first :meth:`advance` does it."""
        s, xp = self.solver, self.xp
        synchronize(xp)
        self._t_start = time.perf_counter()
        prob = self._problem_spec(0.0)
        eng = s._engine(prob)
        G = self.G = eng.G
        kin = s.kinetics
        layout = getattr(eng, "t_drift_layout", None)
        if self._drift is not None and layout is not None:
            self._drift.set_layout(*layout())
        if kin.velocities.shape[-1] != G:
            raise ValueError("kinetics.velocities must have one entry per group")
        # CMFD needs face currents, which only the wavefront sweep accumulates.
        # Resolved before the (expensive) steady solve so misuse fails fast.
        can_cmfd = (getattr(eng, "T_CMFD_STEP", False)
                    and getattr(eng, "sweep_mode", "wavefront") == "wavefront")
        accel = s.step_acceleration
        if accel == "auto":
            accel = "cmfd" if can_cmfd else "none"
        elif accel == "cmfd" and not can_cmfd:
            raise ValueError(
                "step_acceleration='cmfd' needs an engine that accumulates face "
                "currents in its transient sweep (the Cartesian wavefront sweep; "
                "transient CMFD on the tri/prism mesh is Phase 3b)")
        drift = self._drift
        if drift is not None and s.step_acceleration == "cmfd":
            # the step CMFD's coarse balance carries a fixed delayed source;
            # "auto" keeps it for the steps whose field is at rest
            raise NotImplementedError("precursor drift does not combine with "
                                      "step_acceleration='cmfd' yet")
        self.accel = accel
        drift_hook = None
        if drift is not None and drift.moving(0.0):
            from ._kinetics import DelayedEmission
            drift_hook = drift.eigen_hook(self.beta, None, DelayedEmission(kin, G))
        if self.initial_steady is not None and drift_hook is not None:
            raise NotImplementedError(
                "initial_steady with a moving precursor field: a steady result does not "
                "carry the drift; let the stepper solve its own t = 0 state")
        if self.initial_steady is not None:
            adopt = getattr(eng, "t_adopt_steady", None)
            if adopt is not None:                       # the 2D/1D engine
                steady = adopt(self.initial_steady)
            else:
                eng, steady = self._adopt_steady(eng, self.initial_steady)
        elif drift_hook is not None:
            # The eigenproblem emits the drifting families' decay. Its CMFD
            # outer acceleration solves a coarse problem without the drift
            # (a wrong eigenpair), so this solve is plain power iteration.
            # (An engine whose acceleration carries the drift keeps it: the
            # 2D/1D engine, whose CMFD is its axial coupling.)
            keep = getattr(eng, "T_DRIFT_IN_ACCELERATION", False)
            eng.delayed_drift = drift_hook
            if not keep:
                outer, eng.outer_acceleration = eng.outer_acceleration, "power"
            try:
                from .precursor_drift import DRIFT_STEADY_TOLERANCE
                steady = eng.solve(**(self.steady_kwargs or DRIFT_STEADY_TOLERANCE))
            finally:
                if not keep:
                    eng.outer_acceleration = outer
                eng.delayed_drift = None
        else:
            steady = eng.solve(**(self.steady_kwargs or dict(tol_k=1e-8, tol_source=1e-7)))
        if not steady.converged:
            raise RuntimeError(f"initial steady state did not converge: {steady}")
        self.steady = steady
        self.k0 = k0 = steady.k_eff
        self._eng, self._eng_prob, self._eng_theta = eng, prob, None
        self._sweeps_done, self._sweeps0 = 0, eng._sweep_count
        self._load_fields()
        ss, chi, scatter = self._ss, self._chi, self._scatter

        # Steady scalar flux, and its angular flux from one clean sweep of the
        # converged steady source. This psi seeds the very first time source
        # theta*psi_old; the engine owns its layout (per-cell on a Cartesian or
        # step-differenced mesh, per corner sub-volume for tri SCB) -- the
        # stepper only carries and scales it.
        phi = [xp.asarray(steady.flux[g]) for g in range(G)]
        S = self._fission_source(phi) / k0
        state = eng.t_state0()
        psi = []
        # moving fuel: the steady source also carries the drift's emission
        extra = None if drift_hook is None else drift_hook(S)
        for g in range(G):
            qext = chi[g] * S
            if extra is not None and np.ndim(extra[g]):
                qext = qext + extra[g]
            for gf in range(G):
                sc = scatter[gf][g]
                if gf != g and sc is not None:
                    qext = qext + sc * phi[gf]
            psi_g, state[g] = eng.t_seed_psi(g, ss[g] * phi[g] + qext, state[g])
            psi.append(psi_g)
        self._phi, self._psi, self._state = phi, psi, state

        if dt is not None:
            self._dt_anchor = float(dt)
            self._configure(self._theta_for(1, float(dt)))

        scale = 1.0 / float(xp.sum(S))                  # P(0) = 1
        self._rescale(scale)
        S = S * scale
        self._S = S
        # inner-iteration count of the march only (the former loop started it
        # here, after the steady solve and the seeding sweeps)
        self._sweeps_done, self._sweeps0 = 0, self._eng._sweep_count
        self._start_clock(dt)
        if s.on_step is not None:
            s.on_step(0.0, self._phi, 1.0)
        # equilibrium precursors (moving fuel: the drifting equilibrium)
        if drift is not None and drift.moving(0.0):
            self._C_hist = [drift.initial(self.beta, S)]
        else:
            self._C_hist = [[(self.beta[i] / self.lam[i]) * S
                             for i in range(kin.n_families)]]
            if drift is not None:            # at rest: the local equilibrium
                drift.start_from(self._C_hist[0])
        self._history_limit = int(getattr(self.scheme, "max_order", 1))
        self._S_prev = S
        # Carried fields Psi (angular and its scalar integral), seeded from the
        # steady state; the scheme owns how they advance. One scheme instance
        # per field so each keeps its own history.
        self._sch_psi, self._sch_phi = self.scheme, copy.deepcopy(self.scheme)
        self._sch_psi.start(self._psi)
        self._sch_phi.start([p.copy() for p in self._phi])
        self._restart_pending = False
        # (1/v) dphi/dt per group at the current state: 0 at the critical
        # steady state; after a step, the step's own identity a0 theta (phi -
        # Phi_carried) (see startup_prediction)
        self._rate_end = [0.0] * G
        self._rate_end_psi = None                      # 0: the steady state
        self._times, self._power, self._step_its = [0.0], [1.0], []

    # ---- engine bookkeeping -----------------------------------------------------
    def _load_fields(self):
        eng, xp, G = self._eng, self.xp, self.G
        self._ss = [xp.asarray(eng.ss_self[g]) for g in range(G)]
        self._nsf = [xp.asarray(eng.nsf[g]) for g in range(G)]
        self._chi = [xp.asarray(eng.chi[g]) for g in range(G)]
        self._scatter = [[None if sc is None else xp.asarray(sc) for sc in row]
                         for row in eng.scatter]

    def _fission_source(self, phi):
        return sum(self._nsf[g] * phi[g] for g in range(self.G))

    def _rescale(self, factor):
        for g in range(self.G):
            self._phi[g] = self._phi[g] * factor
            self._psi[g] = self._psi[g] * factor
        if hasattr(self._eng, "t_scale"):
            self._eng.t_scale(self._state, factor)

    def _shift_at_construction(self):
        return getattr(self.solver.engine_cls, "T_SHIFT_AT_CONSTRUCTION", False)

    def _rebuild(self, prob, theta):
        """A fresh marching engine for ``prob`` (with the collision shift baked
        in when the engine needs it at construction)."""
        self._sweeps_done += self._eng._sweep_count - self._sweeps0
        shift = dict(sigma_t_shift=theta) if self._shift_at_construction() else {}
        self._eng = self.solver._engine(prob, **shift)
        self._sweeps0 = self._eng._sweep_count
        self._eng_prob = prob
        self._eng_theta = None

    def _configure(self, theta):
        """Make the marching engine use the collision shift ``theta``."""
        if self._eng_theta == theta:
            return
        if self._shift_at_construction():
            self._rebuild(self._eng_prob, theta)
            self._load_fields()
        self._eng.t_setup(theta)
        self._eng_theta = list(theta)

    def _sync_engine(self, prob, theta):
        """Bring the engine to the materials ``prob`` and shift ``theta`` --
        the same sequence as the former fixed-step loop: materials first (in
        place when the engine can, else a rebuild), then the shift.

        The engine is compared with what it actually holds (``_eng_prob``,
        ``_eng_theta``), not with the previous step's problem: after a
        rollback the engine still holds the discarded step's materials, and
        comparing with the restored state's problem would skip the reload."""
        if any(a is not b for a, b in zip(prob, self._eng_prob)):
            if self.update_in_place and getattr(self._eng, "t_can_update", lambda: False)():
                self._eng.t_update_materials(*prob)
                self._eng_prob = prob
            else:
                # rebuilt with the shift it had (the former loop did the
                # same), or with the new one if it never had any
                held = self._eng_theta if self._eng_theta is not None else theta
                self._rebuild(prob, held)
                self._eng.t_setup(held)
                self._eng_theta = list(held)
            self._load_fields()
        self._configure(theta)

    def _theta_for(self, n, dt, scheme=None):
        """a0 theta_g, theta_g = 1/(v_g dt), in the former loop's operation
        order (a0 * (1/(v dt)), not a0/(v dt): they differ in the last bit)."""
        kin = self.solver.kinetics
        a0 = (self.scheme if scheme is None else scheme).a0(n)
        return [a0 * (1.0 / (float(kin.velocities[g]) * dt)) for g in range(self.G)]

    # ---- one step ------------------------------------------------------------------
    def _target_time(self, dt):
        """End time of the next step. At a constant width it is anchor + m dt
        (so a fixed-step march hits n dt exactly, as the former loop did); a
        width change re-anchors at the current time."""
        if self._dt_anchor is None or dt != self._dt_anchor:
            return self._t + dt, True
        return self._t_anchor + (self._n - self._n_anchor + 1) * dt, False

    def _step(self, t, n, dt):
        """One step of width ``dt`` to time ``t`` (step index ``n``)."""
        s, xp, G = self.solver, self.xp, self.G
        s._cmfd_events = []
        # A restart (event) discards the multistep history; the theta-method
        # re-seeds its explicit half at the event's right side (restart()):
        # the pre-event local terms come from the engine as it stands, before
        # it is brought to this step's materials (possibly in place).
        reseed, self._restart_pending = self._restart_pending, False
        before = (self._local_terms(self._eng, self._phi, self._C_hist[0])
                  if reseed else None)
        sch_psi, sch_phi = self._sch_psi, self._sch_phi
        scheme = sch_psi                          # precursors use the psi scheme
        if self.variable_dt:
            sch_psi.prepare_step(n, dt)
            sch_phi.prepare_step(n, dt)
        theta = self._theta_for(n, dt, scheme)
        bcoef_sum = sum(scheme.precursor_bcoef(n, self.beta, self.lam, dt))
        prob = self._problem_spec(t)
        self._sync_engine(prob, theta)
        eng = self._eng
        if reseed:
            self._reseed_theta(eng, before, dt)
        ss, nsf, scatter = self._ss, self._nsf, self._scatter
        kin = s.kinetics
        if kin.chi_delayed is not None:
            w_fis = [self._chi[g] - float(kin.chi_delayed[g]) * bcoef_sum for g in range(G)]
        else:
            w_fis = [self._chi[g] * (1.0 - bcoef_sum) for g in range(G)]

        # The carried Psi is fixed within the step; the time source is
        # a0*theta*Psi (its angular integral is the CMFD-level source).
        # For backward Euler these are just the previous step's psi/phi.
        psi_old = sch_psi.carried(n)
        phi_old = sch_phi.carried(n)
        drift = self._drift
        drift_now = drift is not None and drift.needed(t, isinstance(scheme, ThetaMethod))
        if drift_now:
            # D(S) = lambda C(S) - (beta - bcoef) S, as in the diffusion step:
            # D(0) here, the whole D(S) at every sweep
            from ._kinetics import DelayedEmission
            from .timescheme import BDF
            emission = DelayedEmission(kin, G)
            removed = scheme.precursor_bcoef(n, self.beta, self.lam, dt)
            if isinstance(scheme, ThetaMethod):
                drift.prepare_step(t, None, dt, self._C_hist[0], self.beta, removed, None,
                                   theta=scheme.w, previous=(self._S_prev, self.beta))
            else:
                history = (scheme._history(self._C_hist, n) if isinstance(scheme, BDF)
                           else scheme._history(self._C_hist))
                drift.prepare_step(t, scheme.a0(n), dt, history, self.beta, removed, None)
            dsrc_g = drift.delayed(None, self._chi, emission)
        else:
            decayed = scheme.precursor_decayed(n, self._C_hist, self._S_prev,
                                               self.beta, self.lam, dt)
            dsum = decayed[0]
            for d in decayed[1:]:
                dsum = dsum + d
            if kin.chi_delayed is not None:
                dsrc_g = [float(kin.chi_delayed[g]) * dsum for g in range(G)]
            else:
                dsrc_g = [self._chi[g] * dsum for g in range(G)]
        state = self._state
        tol_step = self.tol_step
        accel = "none" if drift_now else self.accel   # (moving fuel: no step CMFD)
        if accel == "cmfd":
            ctx = dict(G=G, k0=self.k0, theta=theta, ss=ss, scatter=scatter,
                       tol=min(1e-10, 0.1 * tol_step),
                       w_fis=w_fis, dsrc=dsrc_g, psi_old=psi_old,
                       state=state,
                       nsf_h=[asnumpy(nsf[g]).ravel() for g in range(G)],
                       w_fis_h=[asnumpy(w_fis[g]).ravel() for g in range(G)],
                       dsrc_h=[asnumpy(dsrc_g[g]).ravel() for g in range(G)],
                       phi_old_h=[asnumpy(p).ravel() for p in phi_old],
                       scatter_h=[[None if sc is None else asnumpy(sc).ravel()
                                   for sc in row] for row in scatter])

        from .transient import _ANDERSON_RESTART_GROWTH, _amplitude_error, _anderson_mix
        from .transient import _amplitude_tolerance, _step_inner_floor, _step_not_converged
        # Whole-core balance for the amplitude half of the stopping test
        # (see TransientSolver.solve; audit O13). Integrated over angle the
        # per-ordinate time source theta * Psi becomes theta * phi_old, as
        # in the CMFD balance, so the sum over cells and groups needs no
        # angular flux.
        w_tot = sum(w_fis)
        if drift_now:              # the drift's linear part in the rebalance
            w_tot = w_tot + drift.emission_weight
        fixed_total = sum(float(xp.sum(dsrc_g[g] + theta[g] * phi_old[g]))
                          for g in range(G))
        S = self._S
        # Amplitude target in units of the delayed source, as in
        # TransientSolver.solve (_amplitude_tolerance; V&V 2026-12).
        # Ported from main eac961a (TransientSNSolver.solve).
        delayed_total = sum(float(xp.sum(dsrc_g[g])) for g in range(G)
                            if np.ndim(dsrc_g[g]))
        emission_total = float(xp.sum(w_tot * S))
        amplitude_tol = _amplitude_tolerance(
            tol_step, fixed_total, delayed_total, emission_total, S.dtype)
        rtol_floor = _step_inner_floor(
            fixed_total, emission_total, tol_step, amplitude_tol)

        change = 1.0
        amplitude = np.inf
        change_prev = np.inf
        confirming = False
        anderson_used = False
        hist: list = []
        for sweep in range(1, self.max_sweeps + 1):
            sweep_t0 = time.perf_counter()
            rtol = (rtol_floor if sweep == 1
                    else min(1e-6, max(1e-3 * change, rtol_floor)))
            phi = self._phi
            phi_new = [None] * G
            psi_new = [None] * G
            if drift_now:
                dsrc_g = drift.delayed(S, self._chi, emission)
            for g in range(G):
                qext = w_fis[g] * S + dsrc_g[g]
                for gf in range(G):
                    sc = scatter[gf][g]
                    if gf != g and sc is not None:
                        src = phi_new[gf] if gf < g else phi[gf]  # Gauss-Seidel
                        qext = qext + sc * src
                p, ps, state[g] = eng.t_solve_group(
                    g, qext, psi_old[g], rtol, phi[g], state[g])
                phi_new[g] = xp.asarray(p)
                psi_new[g] = ps
            G_S = self._fission_source(phi_new) / self.k0
            delta = G_S - S
            change = float(xp.sqrt(xp.sum(delta * delta) / xp.sum(G_S**2)))
            w_delta = float(xp.sum(w_tot * delta))
            amplitude = _amplitude_error(fixed_total, w_delta)
            self._phi, self._psi = phi_new, psi_new
            denom = fixed_total - w_delta
            if (self.rebalance or drift_now) and fixed_total > 0.0 and denom > 0.0:
                # whole-core balance pins the amplitude (TransientSolver; with
                # drift always, as the diffusion step's default)
                f = min(max(fixed_total / denom, 0.5), 2.0)
                G_S = G_S * f
                self._rescale(f)
                delta = G_S - S
            if self.verbose and self.verbose > 1:
                print(f"    sweep {sweep:3d}: change {change:.2e}, amplitude "
                      f"{amplitude:.2e} [{time.perf_counter() - sweep_t0:.1f} s]",
                      flush=True)
            if change < tol_step and amplitude < amplitude_tol:
                if anderson_used and not confirming:
                    # Confirm with a clean Picard sweep, as in
                    # TransientSolver.solve and the SDP1/SDPN loops: an
                    # Anderson iterate can dip W(delta) through or near
                    # zero while the step is unconverged (bl20 S_N, dt
                    # 10 ms, tol_step 1e-8: W(delta)/Fx -1.2e-7 then
                    # -3.7e-9 against a target of 5e-9, -1.1e-8 on the
                    # next clean sweep; power error 3.7 x tol_step).
                    # A failed confirmation keeps the Anderson history,
                    # as in all the step loops (study 2026-12-05):
                    # restarting from Picard after each failed
                    # confirmation cycled for 300+ sweeps at tol_step
                    # 1e-10 on the same core.
                    # Ported from main ed10404 (TransientSNSolver.solve).
                    confirming = True
                    S = G_S
                    continue
                S = G_S
                break
            confirming = False
            if accel == "cmfd":
                # The coarse solve collapses the slow fission modes; on
                # fallback (non-finite/negative flux or a stalled coarse
                # fixed point) the plain Anderson iterate is used instead.
                cmfd_t0 = time.perf_counter()
                # coarse accuracy well below the current transport change
                ctx["coarse_rtol"] = max(1e-12, min(1e-6, 1e-3 * change))
                S_c = s._cmfd_step(eng, G_S, self._phi, ctx)
                if self.verbose and self.verbose > 1 and s._cmfd_events:
                    tm = getattr(eng, "t_cmfd_times", {})
                    parts = ", ".join(f"{k} {v:.1f}" for k, v in tm.items())
                    print(f"      CMFD {s._cmfd_events[-1]} "
                          f"[{time.perf_counter() - cmfd_t0:.1f} s: {parts}, gmres "
                          f"{getattr(s, '_gmres_seconds', 0.0):.1f}]", flush=True)
                    if tm:
                        tm.clear()
                if isinstance(S_c, tuple):
                    S_c, X = S_c
                    new_phi = [xp.asarray(X[g].reshape(self._phi[g].shape))
                               for g in range(G)]
                    if hasattr(eng, "t_prolong"):
                        eng.t_prolong(state, self._phi, new_phi)
                    self._phi = new_phi
                if S_c is not None:
                    S = S_c
                    hist = []      # stale pairs: the map just changed
                    change_prev = change
                    continue
            if change > _ANDERSON_RESTART_GROWTH * change_prev:
                hist = []
            change_prev = change
            hist.append((S, G_S))
            hist = hist[-self.anderson_depth:]
            S = G_S
            if len(hist) >= 2:
                S = _anderson_mix(hist, S, xp)
                anderson_used = True
        else:
            raise _step_not_converged(t, self.max_sweeps, change, amplitude, amplitude_tol,
                                      tol_step, fixed_total, emission_total, S.dtype)

        # Precursors first: they must see the same step index (hence the
        # same a0) the flux solve just used. Then advance the carried fields.
        if drift_now:
            C = drift.update(S)
            drift.commit(t)
        else:
            C = scheme.precursor_update(n, self._C_hist, S, self._S_prev,
                                        self.beta, self.lam, dt)
            if drift is not None:            # a field at rest: the local path
                drift.commit_static(t, C)
        self._C_hist = [C] + self._C_hist[:self._history_limit - 1]
        self._S_prev = S
        self._S = S
        self._rate_end = [theta[g] * (self._phi[g] - phi_old[g]) for g in range(G)]
        # per ordinate too, for a theta re-seed at a later event
        self._rate_end_psi = ([theta[g] * (self._psi[g] - psi_old[g]) for g in range(G)]
                              if isinstance(self.scheme, ThetaMethod) else None)
        self._sch_psi.push(self._psi)
        self._sch_phi.push(self._phi)
        return float(xp.sum(S)), sweep

    def _after_step(self, t, P, sweep, step_t0):
        s, xp = self.solver, self.xp
        if s.on_step is not None:
            s.on_step(t, self._phi, P)
        if self.verbose:
            synchronize(xp)
            ev = ""
            if s._cmfd_events:
                kinds = [e[0] for e in s._cmfd_events]
                ev = (f", CMFD {kinds.count('ok')} ok / {kinds.count('source-only')} "
                      f"source-only / {kinds.count('stalled')} stalled"
                      f" / {kinds.count('negative')} negative, last {s._cmfd_events[-1]}")
            print(f"  t = {t:8.4f} s   P/P0 = {P:.6f}   ({sweep} sweeps, "
                  f"{time.perf_counter() - step_t0:.1f} s{ev})", flush=True)

    # ---- checkpoints -------------------------------------------------------------
    def _after_restore(self):
        self.scheme = self._sch_psi             # precursors use the psi scheme

    # ---- results ---------------------------------------------------------------------
    def result(self):
        """The :class:`~garnet.transient.TransientResult` of the march so far."""
        from .transient import TransientResult
        xp = self.xp
        synchronize(xp)
        inner = self._sweeps_done + self._eng._sweep_count - self._sweeps0
        return TransientResult(
            times=np.array(self._times), power=np.array(self._power), k0=self.k0,
            steady=self.steady, flux=xp.stack(self._phi),
            precursors=xp.stack(self._C_hist[0]),
            total_inner_iterations=inner,
            solve_seconds=time.perf_counter() - self._t_start, device=self.solver.device,
            step_iterations=list(self._step_its),
            # the per-step record every method's result carries (T7, 2026-12-11)
            **self._march_record(), **self._drift_traces(),
        )
