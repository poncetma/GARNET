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

The step's shared parts live in :mod:`garnet._step_kernel` (refactor Stage
2, 2026-12-16): the precursor elimination weights, the delayed source (one
delayed spectrum per family included), the local emission of the start-up
rates and the theta re-seed, and the precursor update
(:class:`~garnet._step_kernel.StepSource`), and the within-step fixed point
(:class:`~garnet._step_kernel.FixedPointDriver`, driven through
:class:`_SNStepAdapter`), which the SP_N/SDP_N stepper shares.
"""

from __future__ import annotations

import copy
import time

import numpy as np

from .backend import asnumpy, synchronize
from .capabilities import Unsupported, refuse
from ._step_kernel import FixedPointDriver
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
    variable_dt : use the variable-coefficient BDF formula
        (:meth:`BDF.prepare_step`) on every step, equal widths included.
        Every scheme accepts a width change without it (since 2026-12-16):
        BDF takes the variable-coefficient formula on the steps whose
        history holds another width and the exact coefficient table while
        the widths are equal (so a constant-width march is bit for bit what
        it was); the theta-method rescales its carried explicit half to the
        new width (:meth:`ThetaMethod.prepare_step`). The two differ only in
        round-off at equal widths (BDF3 and higher; BDF1 and BDF2 agree bit
        for bit). :func:`garnet.time_march.march` sets it on a list of
        widths, as before.
    """

    # k0: the t = 0 eigenvalue every step divides the fission source by --
    # checkpointed, so a restore onto a stepper initialized from other inputs
    # continues the saved march (plan, round item 6)
    _MARCH_KEYS = ("_phi", "_psi", "_S", "_S_prev", "_C_hist", "_state", "_sch_psi",
                   "_sch_phi", "_restart_pending", "_rate_end", "_rate_end_psi", "k0",
                   "_krylov_groups")
    #: keep (1/v) dpsi/dt per ordinate at every step end (``_rate_end_psi``);
    #: without it only the theta method does (its re-seed at events needs it)
    keep_rate_psi = False
    #: garnet.time_march.march passes the schedule's step ends (``advance(h,
    #: to=t)``), as to the diffusion stepper: the step ends exactly there, and
    #: problem_at is evaluated there (review 2.1, 2026-12-16)
    exact_targets = True
    # CYCLE_SWEEPS, REFLECT_RATIO, _relaxed_rebalance and the diagnostics
    # cycle_switches, rebalance_relaxations, anderson_restarts: on
    # KineticsStepper since 2026-12-16 (the shared FixedPointDriver of
    # garnet._step_kernel reads them from the stepper; SNTransientStepper.X
    # still resolves)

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
            refuse(getattr(solver, "grid", None), getattr(solver, "_capability_method", None),
                   "scheme_ftm", otherwise="FTM currently supports diffusion only, not S_N")
        self.scheme = scheme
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
                raise Unsupported(
                    "precursor drift with S_N on a Cartesian grid: the 2-D engine (a Grid "
                    "with nz = 1), or the 2D/1D transient (method='sn-2d1d') in 3-D")
            return tuple(grid.shape[:2])
        return None

    def _accepts_width(self, dt) -> bool:
        # Every scheme takes any width (_prepare_widths). Until 2026-12-16
        # only backward Euler did unless variable_dt was set, and model
        # steppers could not set it: a MOOSE cut-back, a rollback retry or a
        # preCICE remainder sub-step raised under BDF2 and Crank-Nicolson
        # (review 1.8).
        return True

    def _prepare_widths(self, n, dt):
        """Make both scheme copies (psi and phi) ready for step ``n`` of width
        ``dt``. ``variable_dt``: the variable-coefficient formula on every step
        (BDF.prepare_step). Otherwise BDF keeps the exact coefficient table
        while the widths the step's order reaches back over all equal ``dt``,
        and takes the variable-coefficient formula when one differs. The
        width is recorded either way (BDF.push files the prepared width), so a
        later change knows the history. The theta-method's prepare_step is
        a no-op at an unchanged width and rescales its carried half at a new
        one; backward Euler has nothing to prepare."""
        from .timescheme import BDF
        for sch in (self._sch_psi, self._sch_phi):
            if self.variable_dt or not isinstance(sch, BDF):
                sch.prepare_step(n, dt)
                continue
            if len(sch.width_history) < sch.order_at(n) - 1:
                # a history without widths: a checkpoint written before
                # 2026-12-16, when the fixed-width path filed none. Its steps
                # had the anchored width, the only one it then accepted.
                if self._dt_anchor is not None and dt != self._dt_anchor:
                    raise ValueError(
                        f"step width changed ({self._dt_anchor:g} -> {dt:g}) on a "
                        "checkpoint without step-width history (written before "
                        "2026-12-16): restore it on a stepper with variable_dt=True "
                        "and the same width, or march at its width")
                sch.prepare_uniform(n, dt)
            else:
                # equal widths: the exact table, bit for bit the former
                # fixed-width path; after a width change, the formula
                sch.prepare_step(n, dt, exact_uniform=True)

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
                and getattr(given, "_corner", False) == getattr(eng, "_corner", False)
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
        xp, G = self.xp, self.G
        st = [xp.asarray(eng.st[g]) for g in range(G)]
        shift = getattr(eng, "sigma_t_shift", None)
        if shift is not None:        # the tri engine folds the time shift into st
            st = [st[g] - float(shift[g]) for g in range(G)]
        ss = [xp.asarray(eng.ss_self[g]) for g in range(G)]
        nsf = [xp.asarray(eng.nsf[g]) for g in range(G)]
        chi = [xp.asarray(eng.chi[g]) for g in range(G)]
        source = sum(nsf[g] * phi[g] for g in range(G)) / self.k0
        # prompt fission + precursor decay, every delayed spectrum (one per
        # family included) through the step source; with no delayed spectrum
        # in the factored form this stepper always used
        emission = self._step_source().local_emission(source, C, chi, factored=True)
        rates = []
        for g in range(G):
            r = emission[g] + ss[g] * phi[g]
            for gf in range(G):
                sc = eng.scatter[gf][g]
                if gf != g and sc is not None:
                    r = r + xp.asarray(sc) * phi[gf]
            extra = getattr(eng, "t_local_source", None)
            if extra is not None:         # e.g. the 2D/1D axial leakage -L_z phi
                r = r + extra(g, phi[g])
            rates.append(r)
        return rates, st, source

    def _event_terms(self, eng):
        """:meth:`_local_terms` at the current state, and the emission in the
        layout of psi: by corner in the corner form (one value per cell for
        all three put Crank-Nicolson, which does not damp a wrong shape inside
        a cell, 36 % off after a jump of Sigma_t)."""
        iso, st, source = self._local_terms(eng, self._phi, self._C_hist[0])
        spread = getattr(eng, "t_source_psi", None)
        return iso, st, source, [
            eng.t_cell_to_psi(iso[g]) if spread is None else spread(g, iso[g], self._state[g])
            for g in range(self.G)]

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
        iso_a, st_a, source, src_a = self._event_terms(eng)
        iso_b, st_b, _, src_b = before
        inc_phi, inc_psi = [], []
        for g in range(G):
            d_iso, d_st = iso_a[g] - iso_b[g], st_a[g] - st_b[g]
            vdt = float(kin.velocities[g]) * dt
            inc_phi.append(vdt * (self._rate_end[g] + d_iso - d_st * phi[g]))
            rate = src_a[g] - src_b[g] - eng.t_cell_to_psi(d_st) * psi[g]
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
                "currents in its transient sweep (the Cartesian wavefront sweep, or "
                "the triangular/prism engine='levels'; the LU engine has no step CMFD)")
        drift = self._drift
        if drift is not None and s.step_acceleration == "cmfd":
            # the step CMFD's coarse balance carries a fixed delayed source;
            # "auto" keeps it for the steps whose field is at rest
            raise Unsupported("precursor drift does not combine with "
                              "step_acceleration='cmfd' yet")
        self.accel = accel
        drift_hook = None
        if drift is not None and drift.moving(0.0):
            from ._kinetics import DelayedEmission
            drift_hook = drift.eigen_hook(self.beta, None, DelayedEmission(kin, G))
        if self.initial_steady is not None and drift_hook is not None:
            raise Unsupported(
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
        self._seed(phi, psi, state, S, dt)
        # no on_step here: it sees accepted steps only, never the initial
        # state, as the diffusion transient (docs/transient_api.md; until
        # 2026-12-16 the S_N and 2D/1D steppers also called it at t = 0)

    def _seed(self, phi, psi, state, S, dt, precursors=None):
        """Start the march at t = 0 from the scalar flux ``phi``, the angular
        flux ``psi`` (the engine's layout), the engine ``state`` and their
        fission source ``S`` = F phi / k0 (the engine loaded, k0 set):
        configure the engine for the first width ``dt`` (None: the first
        :meth:`advance` does), normalize to P(0) = 1, then the precursors --
        at equilibrium with S (moving fuel: the drifting equilibrium), or
        ``precursors`` (one field per family, the engine's cell layout)
        scaled with the flux -- the carried fields, the clock and the
        records. Returns the scale. :meth:`initialize` and the IQS
        corrector's started stepper (``garnet._qs_shapes.started_sn_stepper``)
        share it (refactor Stage 2; the corrector carried a copy)."""
        xp, drift = self.xp, self._drift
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
        if precursors is not None:
            self._C_hist = [[c * scale for c in precursors]]
        # equilibrium precursors (moving fuel: the drifting equilibrium)
        elif drift is not None and drift.moving(0.0):
            self._C_hist = [drift.initial(self.beta, S)]
        else:
            self._C_hist = [[(self.beta[i] / self.lam[i]) * S
                             for i in range(self.solver.kinetics.n_families)]]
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
        self._rate_end = [0.0] * self.G
        self._rate_end_psi = None                      # 0: the steady state
        self._times, self._power, self._step_its = [0.0], [1.0], []
        # groups the triangular engine solves by GMRES from the start; the march
        # keeps them, not the engine, so that a restored one takes the same path
        self._krylov_groups = set()
        return scale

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
    def _step(self, t, n, dt):
        """One step of width ``dt`` to time ``t`` (step index ``n``)."""
        s, xp, G = self.solver, self.xp, self.G
        s._cmfd_events = []
        # A restart (event) discards the multistep history; the theta-method
        # re-seeds its explicit half at the event's right side (restart()):
        # the pre-event local terms come from the engine as it stands, before
        # it is brought to this step's materials (possibly in place).
        reseed, self._restart_pending = self._restart_pending, False
        before = self._event_terms(self._eng) if reseed else None
        sch_psi, sch_phi = self._sch_psi, self._sch_phi
        scheme = sch_psi                          # precursors use the psi scheme
        self._prepare_widths(n, dt)
        theta = self._theta_for(n, dt, scheme)
        prob = self._problem_spec(t)
        self._sync_engine(prob, theta)
        eng = self._eng
        eng._krylov_groups = self._krylov_groups
        if reseed:
            self._reseed_theta(eng, before, dt)
        ss, nsf, scatter = self._ss, self._nsf, self._scatter
        # The step's sources (garnet._step_kernel.StepSource, shared with the
        # SP_N/SDP_N stepper): the fission emission weights after eliminating
        # the new precursors, chi - sum_i chi_d,i bcoef_i, and the delayed
        # source, each spectrum through DelayedEmission (until 2026-12-16
        # written out here for one shared chi_d, the same arithmetic)
        source = self._step_source()
        removed, w_fis = source.weights(scheme, n, dt, self._chi)

        # The carried Psi is fixed within the step; the time source is
        # a0*theta*Psi (its angular integral is the CMFD-level source).
        # For backward Euler these are just the previous step's psi/phi.
        psi_old = sch_psi.carried(n)
        phi_old = sch_phi.carried(n)
        source.begin(t, n, dt, scheme, self._C_hist, self._S_prev, self._chi,
                     removed=removed, w_fis=w_fis,
                     theta_method=isinstance(scheme, ThetaMethod), rhs_weight=None)
        drift_now = source.drift_now
        dsrc_g = source.dsrc
        state = self._state
        tol_step = self.tol_step
        accel = "none" if drift_now else self.accel   # (moving fuel: no step CMFD)
        ctx = None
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

        from .transient import _amplitude_tolerance, _step_inner_floor
        # Whole-core balance for the amplitude half of the stopping test
        # (see TransientSolver.solve; audit O13). Integrated over angle the
        # per-ordinate time source theta * Psi becomes theta * phi_old, as
        # in the CMFD balance, so the sum over cells and groups needs no
        # angular flux. w_tot: with moving fuel, the drift's linear part too.
        w_tot = source.w_tot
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

        # The fixed point on the end-of-step fission source, with every
        # safeguard (garnet._step_kernel.FixedPointDriver, shared with the
        # SP_N/SDP_N stepper since 2026-12-16; this loop was its model). The
        # rebalance with moving fuel is always on here, whatever rebalance
        # says (SP_N/SDP_N: only while rebalance is None) -- each method
        # keeps its default (refactor Stage 2, coordinator 2026-12-16).
        rebalancing = bool(self.rebalance or drift_now)
        adapter = _SNStepAdapter(self, eng, w_fis, w_tot, psi_old, accel, ctx)
        driver = FixedPointDriver(self, tol_step=tol_step, max_sweeps=self.max_sweeps,
                                  anderson_depth=self.anderson_depth)
        corners = None
        if accel != "cmfd" and hasattr(eng, "t_corner_source") and getattr(
                eng, "corner", getattr(eng, "_corner", False)):
            corners = _CornerStep(adapter, source)
            adapter, source_view, S = corners, corners, corners.start(S)
        else:
            source_view = source
        S, sweep = driver.solve(t, S, adapter, source_view, fixed_total=fixed_total,
                                emission_total=emission_total, amplitude_tol=amplitude_tol,
                                rtol_floor=rtol_floor, rebalancing=rebalancing,
                                # the drift's rebalance is not the user's choice: a
                                # step it does not apply to goes on without it
                                rebalance_fallback=(drift_now and not self.rebalance
                                                    and self.anderson_depth > 1))
        if corners is not None:
            S = corners.cell(S)

        # Precursors first: they must see the same step index (hence the
        # same a0) the flux solve just used. Then advance the carried fields.
        self._C_hist = source.finish(t, n, dt, scheme, self._C_hist, S, self._S_prev,
                                     self._history_limit)
        self._S_prev = S
        self._S = S
        self._rate_end = [theta[g] * (self._phi[g] - phi_old[g]) for g in range(G)]
        # per ordinate too, for a theta re-seed at a later event
        self._rate_end_psi = ([theta[g] * (self._psi[g] - psi_old[g]) for g in range(G)]
                              if self.keep_rate_psi or isinstance(self.scheme, ThetaMethod)
                              else None)
        self._sch_psi.push(self._psi)
        self._sch_phi.push(self._phi)
        return float(xp.sum(S)), sweep

    def _on_step_flux(self):
        """The scalar flux handed to ``on_step``: a private copy per group
        (the march's own arrays are the BDF history: editing them in place
        made the next Cartesian step diverge, review 2.15), in the grid
        layout as documented, (nx, ny, 1) per group for the 2-D Cartesian
        engine whose march runs on (nx, ny)."""
        shape = tuple(int(n) for n in self.solver.grid.shape)
        size = int(np.prod(shape))
        return [p.reshape(shape).copy() if p.size == size else p.copy()
                for p in self._phi]

    def _after_step(self, t, P, sweep, step_t0):
        s, xp = self.solver, self.xp
        if s.on_step is not None:
            s.on_step(t, self._on_step_flux(), P)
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


class _CornerStep:
    """An S_N step whose fission source is iterated per corner of the triangles
    (corner SCB without a step CMFD, 2026-12-29).

    The cell source alone leaves the shape inside the cells to a lag of one
    sweep that the Anderson mixing cannot see: 46 sweeps for a step that takes
    14 in the cell form, 123 with moving fuel. Same fixed point. Wraps the
    step's adapter and its :class:`~garnet._step_kernel.StepSource` for
    :meth:`~garnet._step_kernel.FixedPointDriver.solve`; ``start`` and ``cell``
    convert the source."""

    def __init__(self, adapter, source):
        self.adapter, self.source, self.xp = adapter, source, adapter.xp
        self.eng, self.stepper = adapter.eng, adapter.stepper

    def start(self, S):
        self.shape = S.shape
        return self._mine(self.eng.t_corner_source(self.stepper._state, S))

    def _mine(self, x):
        """``x`` on the stepper's backend (the engine's may differ)."""
        return asnumpy(x) if self.xp is np else self.xp.asarray(x)

    def cell(self, S):
        return self._mine(self.eng.t_corner_cell(S)).reshape(self.shape)

    # ---- the source's side
    @property
    def dsrc(self):
        return self.source.dsrc

    def refresh(self, S):
        self.source.refresh(self.cell(S))

    # ---- the adapter's side
    def sweep(self, S, dsrc, rtol):
        self.eng.t_corner_impose(S)
        try:
            new = self.adapter.sweep(self.cell(S), dsrc, rtol)
        finally:
            self.eng.t_corner_impose(None)
        return self.start(new)

    def emission(self, x):
        return self.adapter.emission(self.cell(x))

    def rescale(self, factor):
        self.adapter.rescale(factor)

    def coarse(self, G_S, change):
        return None

    def trace(self, *args):
        self.adapter.trace(*args)


class _SNStepAdapter:
    """One S_N / 2D/1D step's side of the shared
    :class:`~garnet._step_kernel.FixedPointDriver`: a sweep is one
    Gauss-Seidel pass over the groups through the engine's ``t_solve_group``
    (the per-ordinate time source ``a0 theta psi_old`` inside), the balance
    functional the plain cell sum, the coarse step the Cartesian step CMFD.
    Built per step; holds the step's engine, weights and carried field."""

    def __init__(self, stepper, eng, w_fis, w_tot, psi_old, accel, ctx):
        self.stepper, self.eng, self.xp = stepper, eng, stepper.xp
        self.w_fis, self.w_tot, self.psi_old = w_fis, w_tot, psi_old
        self.accel, self.ctx = accel, ctx
        self.scatter = stepper._scatter
        self._amplitudes = []            # per sweep (trace), for coarse()
        self.correction_limit = getattr(eng, "T_CMFD_CORRECTION", None)
        # corner form with the step CMFD: the CMFD corrects cell means only,
        # the shape inside a triangle is mixed from sweep to sweep (2026-12-29)
        self._corners = (accel == "cmfd" and hasattr(eng, "t_corner_mix")
                         and bool(getattr(eng, "corner", getattr(eng, "_corner", False))))
        if self._corners and self.correction_limit is not None:
            # 5 tol_step let steps end up to 18 tol_step off (2D/1D, tol_step 1e-5
            # to 1e-7), 1 at most 6.2, for 0-4 sweeps more
            self.correction_limit = min(self.correction_limit, 1.0)
        self._mixer = self._before = None
        self.shape_change = 0.0
        #: (rtol of the first sweep, share of the change, cap) of the group solves; None: the driver's
        self.inner_accuracy = getattr(eng, "T_INNER_ACCURACY", None)
        # an engine with ``t_mix_weights`` has its CMFD-corrected sweeps mixed, as its steady outers are
        self._mixed = accel == "cmfd" and hasattr(eng, "t_mix_weights")
        self._pairs, self._last = [], np.inf
        self.mixed_iterate = False       # a mixed iterate went into the last sweep: the driver confirms the end

    def sweep(self, S, dsrc, rtol):
        """Every group with the fission source S (Gauss-Seidel over the
        in-scatter); the new scalar and angular fluxes become the iterate.
        Returns G(S) = nuSigma_f phi / k0."""
        st, xp, eng, G = self.stepper, self.xp, self.eng, self.stepper.G
        w_fis, scatter, psi_old, state = self.w_fis, self.scatter, self.psi_old, st._state
        phi = st._phi
        if self._mixed:
            self._start = xp.stack([xp.asarray(f) for f in phi])
        if self._corners:
            self._before = list(state[0]["phi"])
            if any(f is None for f in self._before):
                self._before = None
        phi_new = [None] * G
        psi_new = [None] * G
        for g in range(G):
            qext = w_fis[g] * S + dsrc[g]
            for gf in range(G):
                sc = scatter[gf][g]
                if gf != g and sc is not None:
                    src = phi_new[gf] if gf < g else phi[gf]  # Gauss-Seidel
                    qext = qext + sc * src
            p, ps, state[g] = eng.t_solve_group(g, qext, psi_old[g], rtol, phi[g], state[g])
            phi_new[g] = xp.asarray(p)
            psi_new[g] = ps
        st._phi, st._psi = phi_new, psi_new
        if self._corners:
            self.shape_change = (np.inf if self._before is None
                                 else eng.t_corner_change(state, self._before))
        return st._fission_source(phi_new) / st.k0

    def emission(self, x):
        return float(self.xp.sum(self.w_tot * x))

    def rescale(self, factor):
        self.stepper._rescale(factor)

    def coarse(self, G_S, change):
        """The step CMFD (TransientSNSolver._cmfd_step) on the swept
        iterate: the accelerated fission source, its coarse scalar flux taken
        as the iterate when the engine gives one; None without CMFD or on a
        fallback."""
        if self.accel != "cmfd":
            return None
        st, xp, eng, G = self.stepper, self.xp, self.eng, self.stepper.G
        s = st.solver
        amp = self._amplitudes
        # not where the fluxes are mixed as well (unstructured S_N): its CMFD solves for a correction, without that bias, and
        # a source without its fluxes leaves the upscatter on the old amplitude. Every such step raised the error up to
        # 100 times: 33 sweeps instead of 14 in 2-D, 3-D HP-MR not converged in 200 (11 groups, 2027-01-02)
        finishing = (not self._mixed and change < st.tol_step
                     and len(amp) >= 2 and amp[-1] > 0.5 * amp[-2])
        cmfd_t0 = time.perf_counter()
        # coarse accuracy well below the current transport change
        self.ctx["coarse_rtol"] = max(1e-12, min(1e-6, 1e-3 * change))
        S_c = s._cmfd_step(eng, G_S, st._phi, self.ctx)
        if st.verbose and st.verbose > 1 and s._cmfd_events:
            tm = getattr(eng, "t_cmfd_times", {})
            parts = ", ".join(f"{k} {v:.1f}" for k, v in tm.items())
            print(f"      CMFD {s._cmfd_events[-1]} "
                  f"[{time.perf_counter() - cmfd_t0:.1f} s: {parts}, gmres "
                  f"{getattr(s, '_gmres_seconds', 0.0):.1f}]", flush=True)
            if tm:
                tm.clear()
        if isinstance(S_c, tuple):
            S_c, X = S_c
            if finishing:
                # Finishing: the change test already passes and the amplitude
                # error has stopped falling. The coarse flux reproduces the
                # transport balance only to round-off of the drift fit (~1e-11
                # relative), and as the iterate that bias reaches the
                # amplitude test magnified by W / Fx: the 2-group Cartesian
                # step at tol_step 1e-10 (W / Fx = 129) sat at an amplitude
                # error of 8e-10 for 200 sweeps once its step CMFD took the
                # GMRES path (cc-1, 2026-12-27; a tighter coarse solve and the
                # angular integral of psi_old as the time source did not
                # move it). The fission source alone is damped by the
                # transport sweep that follows (1 - k_prompt), so the step
                # finishes on the transport flux, with a coarse source held
                # to the core balance (_cmfd_krylov). (Dropping the coarse
                # flux as soon as change < tol_step cost 8 -> 20 sweeps per
                # step with cmfd_coarsening = 2 on a 7-group core; skipping
                # the coarse step instead failed bl20 at tol_step 1e-11.)
                return S_c
            new_phi = [xp.asarray(X[g].reshape(st._phi[g].shape)) for g in range(G)]
            if hasattr(eng, "t_prolong"):
                eng.t_prolong(st._state, st._phi, new_phi)
            st._phi = new_phi
            if self._mixed:
                return self._mix(xp.stack(new_phi), change)
            if self._corners and self._before is not None:
                mixed, self._mixer = eng.t_corner_mix(self._mixer, st._state, self._before,
                                                      max(change, self.shape_change))
                st._phi = [xp.asarray(p).reshape(q.shape) for p, q in zip(mixed, new_phi)]
                return st._fission_source(st._phi) / st.k0
        self._mixer = None                       # another map: a fresh history
        self._pairs = []
        return S_c

    #: pairs of multigroup fluxes the mixing keeps, and the growth of the change that empties it
    MIX_DEPTH, MIX_GROWTH = 6, 1.5

    def _mix(self, new, change):
        """Anderson mixing of the sweep with its CMFD, a fixed-point map of the group fluxes, amplitude
        included: the CMFD leaves the shape inside its cells, and what its closure misses, to the
        sweeps (3-D HP-MR on prisms: a factor of 0.75 a sweep). Returns the fission source."""
        from .linalg import mix_source_history
        st, xp = self.stepper, self.xp
        if change > self.MIX_GROWTH * self._last:
            self._pairs = []
        self._last = change
        self._pairs = (self._pairs + [(self._start, new)])[-self.MIX_DEPTH:]
        mixed = mix_source_history(self._pairs, new, xp, copy_raw=True, weights=self.eng.t_mix_weights())
        phi = list(mixed)
        S = st._fission_source(phi) / st.k0
        if not bool(xp.all(xp.isfinite(S))) or bool(xp.any(S < -1e-10 * xp.max(xp.abs(S)))):
            self._pairs, phi = [], list(new)
            S = st._fission_source(phi) / st.k0
        self.mixed_iterate = self.mixed_iterate or len(self._pairs) > 1
        if len(self._pairs) > 1 and hasattr(self.eng, "t_prolong"):
            self.eng.t_prolong(st._state, st._phi, phi)
        st._phi = phi
        return S

    def trace(self, sweep, change, amplitude, t0):
        self._amplitudes.append(amplitude)
        verbose = self.stepper.verbose
        if verbose and verbose > 1:
            print(f"    sweep {sweep:3d}: change {change:.2e}, amplitude "
                  f"{amplitude:.2e} [{time.perf_counter() - t0:.1f} s]", flush=True)
