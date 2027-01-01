"""The SPN / SDPN transient as a step-wise, checkpointable solver.

:class:`SDPNTransientStepper` is ``TransientSDPNSolver.solve``'s loop (also
``TransientSPNSolver``, and ``TransientSPNSolver(order=0)`` = SP1, i.e. P1 /
diffusion kinetics through the moment-block machinery) as an object a coupling
host advances step by step and rolls back (:mod:`garnet.rollback`,
:mod:`garnet.coupling_backends`). The solvers' ``solve`` delegates to it.

March state (checkpointed): the moment state U per group, the fission source
S, the precursors C, plus the clock / inputs / traces of
:class:`~garnet.kinetics_stepper.KineticsStepper`. The operators (fields,
the theta-shifted moment blocks, preconditioners, precursor elimination
weights) depend only on the materials and the step width: they are not
checkpointed but rebuilt when what they hold differs from what the next step
needs -- other materials (identity, as the former loop compared), another
width or another time shift. Backward Euler: any width is accepted (the
former fixed-step loop is the constant-width special case, reproduced bit for
bit).

Time schemes (:mod:`garnet.timescheme`, the same objects as the diffusion and
S_N transients): the step is written in the backward-Euler shape

    (A + a0 theta T) U^{n+1} = S^{n+1} + a0 theta T Psi^n,   theta = 1/(v dt)

with T the exact even-moment time matrix (``time_weights``), so a scheme only
changes the shift multiplier ``a0`` and the carried moment state ``Psi``
(BDFq: the weighted U history; theta-method: U plus the explicit half), and
supplies the matching precursor formulas. Backward Euler has a0 = 1 and
Psi = U^n, and reduces to the former loop operation for operation. BDF
coefficients come from :meth:`BDF.prepare_step` on every step (variable
widths), as in the diffusion transient; the theta-method rescales its carried
explicit half to a new width (:meth:`ThetaMethod.prepare_step`).

The frequency-transform family (FTM, FTM2, FTM-BDF2; 2026-12-29) removes
exp(omega (t - t_old)), one frequency for the whole state, so every moment is
transformed alike: the history carries its own multiplier
(``history_factor``) and the frequency follows the neutron population, sum
over groups of phi0 / v. FTM2 also carries the physical moment derivative.
With frequency refinement the step is solved again at the refitted frequency
before anything is accepted.

The step's shared parts live in :mod:`garnet._step_kernel` (refactor Stage
2, 2026-12-16): the precursor elimination weights, the delayed source and
the precursor update (:class:`~garnet._step_kernel.StepSource`), and the
within-step fixed point with every safeguard of the S_N loop
(:class:`~garnet._step_kernel.FixedPointDriver`, driven through
:class:`_SDPNStepAdapter`). What stays here: the moment-block operators, the
time source per moment row, the P0 row balance functional and the BDF width
preparation.
"""

from __future__ import annotations

import time

import numpy as np

from ._kinetics import DelayedEmission
from .backend import asnumpy, synchronize
from .capabilities import Unsupported
from .kinetics_stepper import KineticsStepper
from .linalg import bicgstab, gmres
from ._step_kernel import FixedPointDriver
from .problem_state import normalize_problem
from .timescheme import TimeScheme


def problem_arrays(spec):
    """``(materials, material_map, mix_material, mix_weight)`` of what a
    ``problem_at(t)`` returned: two arrays, or four with the per-cell volume
    mix (a drum's absorber arc, :class:`~garnet.HexLattice`), as for the
    diffusion transient. A fifth entry (diffusion's boundary-condition
    factors) must be None: the SP_N/SDP_N step has no bcf.

    Until 2026-12-16 the model wrapper passed two arrays only and refused
    the mix, so every drum core (review 1.1) was out of reach of the SP_N/SDP_N
    transients although the steady solvers (Fields) take the mix."""
    return normalize_problem(spec, bcf="none", who="SP_N/SDP_N").arrays


class SDPNTransientStepper(KineticsStepper):
    """One SPN / SDPN transient, advanced step by step, with checkpoints.

    solver : a :class:`~garnet.transient.TransientSDPNSolver` (or SPN / SDP3
        subclass) -- grid, kinetics, order, boundary conditions, linear solver.
    tol_step, max_sweeps, anderson_depth, steady_kwargs, verbose,
    scatter_subsweeps, rebalance : as for :meth:`TransientSDPNSolver.solve`
        (``rebalance``: the whole-core rebalance of every iterate, on by
        default -- None -- with or without moving fuel since 2026-12-26;
        False turns it off).
    step_solver, multigroup_kwargs : "fixed-point" iterates on the
        fission source; "monolithic" solves the step as one linear system by
        GMRES (:mod:`garnet._moment_step`; its settings: ``scatter_sweeps``,
        ``inner_rtol``, ``inner_maxiter``, ``rtol``, ``restart``, ``maxiter``,
        ``coarse_correction``). ``step_iterations`` then counts GMRES
        iterations; the basis takes 2 ``restart`` moment states of memory.
        None (default): monolithic, unless one of the fixed point's own
        settings is given (``max_sweeps``, ``anderson_depth``,
        ``scatter_subsweeps``, ``rebalance``).
    time_scheme, time_weight : the scheme, as for
        :func:`~garnet.timescheme.make_time_scheme` ("backward-euler",
        "bdf1".."bdf6", "crank-nicolson", "theta" with ``time_weight``).
        "ftm", "ftm2" and "ftm-bdf2" take ``ftm_kwargs``
        (:class:`~garnet.timescheme.FrequencyTransform`); not with moving fuel.
    """

    # k0 checkpointed: see SNTransientStepper._MARCH_KEYS
    _MARCH_KEYS = ("_U", "_S", "_S_prev", "_C_hist", "_scheme", "_restart_pending", "k0",
                   "_ftm_trace")
    #: garnet.time_march.march passes the schedule's step ends (``advance(h,
    #: to=t)``), as to the diffusion stepper: the step ends exactly there, and
    #: problem_at is evaluated there (review 2.1, 2026-12-16)
    exact_targets = True

    def __init__(self, solver, *, tol_step: float = 1e-6, max_sweeps: int | None = None,
                 anderson_depth: int | None = None, steady_kwargs: dict | None = None,
                 verbose: bool = False, time_scheme: str = "backward-euler",
                 time_weight: float | None = None, initial_steady=None,
                 scatter_subsweeps: int | None = None, rebalance: bool | None = None,
                 step_solver: str | None = None, multigroup_kwargs: dict | None = None,
                 ftm_kwargs: dict | None = None):
        from ._moment_step import checked_options
        from .timescheme import (ExponentialTheta, FrequencyTransform, ThetaMethod,
                                 make_time_scheme)
        super().__init__(solver)
        self.tol_step = tol_step
        if step_solver is None:
            fixed_point = (max_sweeps, anderson_depth, scatter_subsweeps, rebalance)
            step_solver = ("monolithic" if all(x is None for x in fixed_point)
                           else "fixed-point")
        self.max_sweeps = 200 if max_sweeps is None else max_sweeps
        self.anderson_depth = 5 if anderson_depth is None else anderson_depth
        self.scatter_subsweeps = scatter_subsweeps
        self.step_solver = str(step_solver).lower()
        if self.step_solver not in ("fixed-point", "monolithic"):
            raise ValueError("step_solver must be 'fixed-point' or 'monolithic'")
        if multigroup_kwargs and self.step_solver != "monolithic":
            raise ValueError("multigroup_kwargs needs step_solver='monolithic'")
        self.multigroup_kwargs = checked_options(multigroup_kwargs)
        self._workspace = None               # the monolithic solve's Krylov basis
        self.rebalance = None if rebalance is None else bool(rebalance)
        self.steady_kwargs = steady_kwargs
        # a converged steady result of the same discretization (``solver``: its
        # eigen solver, ``raw``: its result; a garnet ModelResult has both):
        # the march starts from it instead of its own eigen solve
        self.initial_steady = initial_steady
        self.verbose = verbose
        kin = solver.kinetics
        self.beta, self.lam = kin.beta, kin.decay
        self.inner_total = 0                 # all work, rolled-back steps included
        scheme = make_time_scheme(time_scheme, time_weight, ftm_kwargs=ftm_kwargs)
        self._ftm = isinstance(scheme, FrequencyTransform)
        self._ftm2 = isinstance(scheme, ExponentialTheta)
        self._ftm_trace = []                 # one record per accepted FTM step
        if self._ftm and getattr(solver, "precursor_flow", None) is not None:
            raise Unsupported("precursor drift (precursor_flow) does not support the FTM "
                              "schemes: use backward Euler, BDF or the theta-method")
        self._scheme = scheme
        self._theta = isinstance(scheme, ThetaMethod)
        self._history_limit = int(getattr(scheme, "max_order", 1))
        # Moving fuel (garnet.precursor_drift), as in the diffusion transient:
        # the precursor transport is solved inside the fission-source sweep.
        self._make_drift()

    @property
    def scheme(self):
        """The time scheme (it carries the U history; part of a checkpoint)."""
        return self._scheme

    @property
    def _C(self):
        """The current precursor concentrations, one array per family."""
        return self._C_hist[0]

    def restart(self) -> None:
        """A discontinuity before the next step (an event: the materials jump
        there). BDF discards its history, so the next step runs at order one,
        as in the diffusion transient. The theta-method re-seeds its explicit
        half F^n at the event's right side, as the diffusion transient does:
        on the next step, from that step's (post-event) operator applied to
        the moment state (:meth:`_reseed`). Backward Euler has no
        history to discard. The FTM schemes discard the population history (the
        next step runs at frequency zero); FTM2 re-seeds its derivative like
        the theta-method."""
        if not self._initialized:
            raise RuntimeError("call initialize() first")
        self._C_hist = self._C_hist[:1]
        if self._theta:
            self._restart_pending = True       # re-seed F^n on the next step
        else:
            self._scheme.start([u.copy() for u in self._U])
            if self._ftm:
                self._scheme.observe_population(self.population())
                self._restart_pending = self._ftm2

    # ---- step doubling (garnet.time_march.AdaptiveDoublingMarch) ----------------------
    def population(self) -> float:
        """The neutron population, sum_g phi0_g / v_g over the core (a constant
        cell volume left out, as in :attr:`power`)."""
        velocities = self.solver.kinetics.velocities
        total = 0.0
        for g, u in enumerate(self._U):
            total = total + self._phi0_of(u) / float(velocities[g])
        return self._total_power(total)

    @property
    def step_order(self) -> int:
        return int(self._step_orders[-1])

    def error_weights(self):
        """Cell volumes, zero outside the core: the flux there is round-off,
        which a relative error norm would take for an error."""
        active = getattr(self.solver, "active", None)
        if active is None:
            return self._vol_w
        w = self.xp.asarray(asnumpy(active), dtype=self.solver.dtype)
        return w if self._vol_w is None else w * self._vol_w

    def merge_steps(self, count: int, width: float) -> None:
        """The last ``count`` recorded steps are one accepted step of ``width``
        (a step-doubling macro step): its end stays, the interior goes."""
        for trace in (self._times, self._power, self._step_its, self._step_orders,
                      self._ftm_trace):
            if len(trace) >= count:
                del trace[-count:-1]
        if self._ftm_trace:
            self._ftm_trace[-1]["source_weight"] = float(width)
        self._n -= count - 1
        self._t_anchor, self._n_anchor = self._t, self._n

    # ---- adaptive control (garnet.time_march) -----------------------------------------
    def error_state(self):
        """The fields of the adaptive error estimate, as in the diffusion
        transient: the scalar flux per group, then the precursors per family."""
        return [self._phi0_of(u) for u in self._U] + list(self._C_hist[0])

    def startup_rates(self, h):
        """``(rates, source)`` for the explicit-Euler prediction of a step of
        width ``h`` with no history (t = 0, a restart), as the diffusion
        transient's ``startup_rates``: ``rates[g]`` = (1/v_g) dphi0_g/dt and
        the fission source, at the right limit -- the materials probed just
        after the current time (``problem_at`` at an event time is the
        pre-event state; F = 0 at t = 0 otherwise). The P0 rate of the moment
        block is p0_row . (row residual) / weight with operators built for
        those materials (p0_row^T T = w_phi, see :meth:`initialize`)."""
        from .transient import _masked_fields
        s, xp, G, M = self.solver, self.xp, self.G, self.M
        kin = s.kinetics
        mats, mmap, mix, mix_w = problem_arrays(self._raw_problem(self._t + 1e-6 * h))
        fields = _masked_fields(xp, s.grid, mats, mmap, s.dtype, s.active,
                                mix_material=mix, mix_weight=mix_w)
        shift = [1.0 / (float(kin.velocities[g]) * h) for g in range(G)]
        ops, _ = s._build_ops(xp, fields, shift, G)
        weight = getattr(ops[0], "rhs_weight", None)
        phi0 = [self._phi0_of(u) for u in self._U]
        C = self._C_hist[0]
        source = fields.fission_source(phi0) / self.k0
        prompt = self._delayed.fission_weights([float(b) for b in self.beta], fields.chi)
        delayed = self._delayed.project(
            [float(self.lam[i]) * C[i] for i in range(kin.n_families)], fields.chi)
        tw, w_src, p0_row = self._tw, self._w_src, self._p0_row
        rates = []
        for g in range(G):
            q = prompt[g] * source + delayed[g]
            for gf in range(G):
                sg = fields.sigma_s[gf][g]
                if gf != g and sg is not None:
                    q = q + sg * phi0[gf]
            U = self._U[g]
            applied = ops[g].apply(U)
            rate = 0.0
            for i in range(M):
                if p0_row[i] == 0.0:
                    continue
                tu = 0.0
                for j in range(M):
                    if tw[i][j] != 0.0:
                        tu = tu + tw[i][j] * U[j]
                row = w_src[i] * q + shift[g] * tu
                if weight is not None:
                    row = row * weight
                rate = rate + float(p0_row[i]) * (row - applied[i])
            if weight is not None:
                rate = rate / weight
            rates.append(rate)
        return rates, source

    def _moment_increments(self, dt, probe=None):
        """``(increments, source)``: dt dU/dt per group of the current state under
        the held operators (built for the width ``dt``) or those of ``probe`` =
        (fields, operators, their time shift), and its fission source. Per moment row the time-free residual is
        R = w_src q + a0 theta T U - A U (A the step operator, its time term
        a0 theta T U included, T the time matrix), T (1/v) dU/dt = R, so
        dt dU/dt = T^-1 R / theta (theta = 1/(v dt)); q = prompt fission +
        delayed emission + in-scatter of the current state."""
        xp, G, M = self.xp, self.G, self.M
        kin = self.solver.kinetics
        fields, ops, shifts = (self._fields, self._ops, self._inv_vdt) if probe is None else probe
        weight = self._src_w
        tw, w_src = self._tw, self._w_src
        tw_inv = np.linalg.inv(np.array(tw, dtype=float))
        U = self._U
        phi0 = [self._phi0_of(u) for u in U]
        C = self._C_hist[0]
        source = fields.fission_source(phi0) / self.k0
        prompt = self._delayed.fission_weights([float(b) for b in self.beta], fields.chi)
        delayed = self._delayed.project(
            [float(self.lam[i]) * C[i] for i in range(kin.n_families)], fields.chi)
        increments = []
        for g in range(G):
            q = prompt[g] * source + delayed[g]
            for gf in range(G):
                sg = fields.sigma_s[gf][g]
                if gf != g and sg is not None:
                    q = q + sg * phi0[gf]
            shift = shifts[g]                              # a0 theta of the step
            applied = ops[g].apply(U[g])
            R = []
            for i in range(M):
                tu = 0.0
                for j in range(M):
                    if tw[i][j] != 0.0:
                        tu = tu + tw[i][j] * U[g][j]
                row = w_src[i] * q + shift * tu
                if weight is not None:
                    row = row * weight
                row = row - applied[i]
                R.append(row if weight is None else row / weight)
            theta = 1.0 / (float(kin.velocities[g]) * dt)
            inc = xp.empty_like(U[g])
            for j in range(M):
                acc = 0.0
                for i in range(M):
                    if tw_inv[j][i] != 0.0:
                        acc = acc + float(tw_inv[j][i]) * R[i]
                inc[j] = acc / theta
            increments.append(inc)
        return increments, source

    def _reseed(self, dt):
        """Re-seed the theta-method at an event, as the diffusion transient:
        F^n and S^n at the event's right side, from this step's end-of-step
        fields (an O(h) approximation of problem_at(t_e+), so the step stays
        second order; :meth:`_moment_increments`). FTM2 takes the rates just
        after the event as its physical derivative (the materials probed there,
        as :meth:`startup_rates`): a restart on a smooth path changes nothing."""
        if self._ftm2:
            from .transient import _masked_fields
            s, kin = self.solver, self.solver.kinetics
            mats, mmap, mix, mix_w = problem_arrays(self._raw_problem(self._t + 1e-6 * dt))
            fields = _masked_fields(self.xp, s.grid, mats, mmap, s.dtype, s.active,
                                    mix_material=mix, mix_weight=mix_w)
            shift = [1.0 / (float(kin.velocities[g]) * dt) for g in range(self.G)]
            ops, _ = s._build_ops(self.xp, fields, shift, self.G)
            increments, self._S_prev = self._moment_increments(dt, (fields, ops, shift))
            self._scheme.seed_derivative([inc / dt for inc in increments],
                                         [float(b) for b in self.beta])
            return
        increments, self._S_prev = self._moment_increments(dt)
        self._scheme.start([u.copy() for u in self._U], increment=increments)
        # the carried state changed: the step's time source is formed after
        # this, from scheme.carried(n)
        self._scheme.prepare_step(self._n + 1, dt)

    def enable_order_selection(self):
        """Let the adaptive controller choose the BDF order (BDF schemes)."""
        self._scheme.enable_order_selection()

    def select_order(self, order):
        self._scheme.select_order(order)

    # ---- start ----------------------------------------------------------------
    def initialize(self, dt: float | None = None) -> None:
        """Steady SDPN state at t = 0 (critically adjusted, P(0) = 1, equilibrium
        precursors). ``dt``: build the step operators for this width now (as
        the former fixed-step loop did); otherwise the first advance does."""
        from .solver import SDPNEigenSolver, _MeshSolverMixin
        s, xp, kin = self.solver, self.xp, self.solver.kinetics
        beta = self.beta
        synchronize(xp)
        self._t_start = time.perf_counter()
        prob = problem_arrays(self._raw_problem(0.0))
        mats, mmap, mix, weight = prob
        mesh = getattr(s.grid, "geometry", None) == "mesh"
        eig_cls = type(f"_SDPN{s.order}Eig",
                       (_MeshSolverMixin, SDPNEigenSolver) if mesh else (SDPNEigenSolver,),
                       {"_order": s.order, "_coeffs": s._coeffs,
                        "_g_coeffs": s._g_coeffs,
                        # TriGroupOperator on a triangular lattice,
                        # MeshGroupOperator on a mesh
                        "_moment_op_cls": getattr(s, "_op_cls", None)})
        # The steady state seeds the marching state, so it must live in the
        # same (possibly symmetrized) moment basis as the transient operators.
        eig = eig_cls(s.grid, mats, mmap, bc=s.bc,
                      device="cpu" if xp is np else "gpu", dtype=s.dtype,
                      active=s.active, mask_bc=s.mask_bc,
                      symmetrize=s._symmetrize, marshak_vacuum=s.marshak_vacuum,
                      mix_material=mix, mix_weight=weight,
                      axial_diffusion_limit=s.axial_diffusion_limit, cavity=s.cavity)
        G = self.G = eig.n_groups
        self.M = s.order + 1
        if len(kin.velocities) != G:
            raise ValueError("kinetics.velocities must have one entry per group")
        drift = self._drift
        if drift is not None and drift.moving(0.0):
            # the eigenproblem emits the drifting families' decay
            eig.delayed_drift = drift.eigen_hook(
                [float(b) for b in beta], eig.fields.chi, DelayedEmission(kin, G))
        if self.initial_steady is not None:
            eig, steady = self._adopt_steady(eig, self.initial_steady)
        else:
            from .transient import _start_tolerance
            steady = eig.solve(**(self.steady_kwargs or _start_tolerance(
                eig.dtype, drift is not None and drift.moving(0.0))))
        if not steady.converged:
            raise RuntimeError(f"initial steady state did not converge: {steady}")
        self._seed(eig, prob, [x.copy() for x in eig.state], steady.k_eff, steady, dt)
        # no on_step here: it sees accepted steps only, never the initial
        # state, as the diffusion transient (docs/transient_api.md; until
        # 2026-12-16 this stepper also called it at t = 0)

    def _seed(self, eig, prob, state, k0, steady, dt, precursors=None):
        """Start the march at t = 0 from the eigen solver ``eig`` of the
        problem ``prob`` (its fields and moment weights), the moment state
        ``state`` (G, M, *grid; scaled in place), the critical adjustment
        ``k0`` and the steady result ``steady`` reported for the march:
        normalize to P(0) = 1, then the precursors -- at equilibrium (moving
        fuel: the drifting equilibrium), or ``precursors`` (I, *grid) scaled
        with the flux -- the scheme, the operators for the first width ``dt``
        (None: the first :meth:`advance` builds them) and the clock. Returns
        the scale. :meth:`initialize` and the IQS corrector's started
        stepper (``garnet._qs_shapes.started_sdpn_stepper``) share it
        (refactor Stage 2; the corrector carried a copy). ``self.G`` and
        ``self.M`` are set by the caller."""
        from .transient import _volume_weights
        s, xp, kin = self.solver, self.xp, self.solver.kinetics
        beta, lam, G = self.beta, self.lam, self.G
        drift = self._drift
        self.steady = steady
        self.k0 = k0
        self._vol_w = _volume_weights(s.grid, xp, s.dtype)

        fields = eig.fields
        weights = (eig.ops[0].phi0_weights, eig.ops[0].src_weights,
                   eig.ops[0].time_weights)
        self._w_phi = weights[0]                       # phi0 = w_phi . U
        self._w_src = weights[1]                       # isotropic source row weights
        tw = self._tw = weights[2]                     # exact time matrix / theta
        # The P0 neutron balance as a combination of the moment rows:
        # p0_row^T tw = w_phi gives it the time term theta * phi0, and in every
        # basis (plain U-form, diagonal similarity, congruence) it then carries
        # the isotropic source at weight p0_row . w_src = 1. Its whole-core sum
        # drives the amplitude half of the stopping test (audit O13).
        self._p0_row = np.linalg.solve(np.array(tw, dtype=float).T,
                                       np.array(self._w_phi, dtype=float))
        self._p0_src = float(self._p0_row @ np.array(self._w_src, dtype=float))

        phi0 = [self._phi0_of(state[g]) for g in range(G)]     # state: (M, *grid) per group
        S = fields.fission_source(phi0) / k0
        scale = 1.0 / self._total_power(S)            # P(0) = 1
        for g in range(G):
            state[g] *= scale
        S = S * scale
        self._U, self._S, self._S_prev = state, S, S
        if precursors is not None:
            self._C_hist = [[xp.asarray(precursors[i], dtype=s.dtype) * scale
                             for i in range(kin.n_families)]]
        elif drift is not None and drift.moving(0.0):
            self._C_hist = [drift.initial([float(b) for b in beta], S)]
        else:
            self._C_hist = [[(beta[i] / lam[i]) * S for i in range(kin.n_families)]]
            if drift is not None:            # at rest: the local equilibrium
                drift.start_from(self._C_hist[0])
        self._scheme.start([u.copy() for u in state])
        # FTM2's derivative at t = 0: of the initial state under the initial
        # materials (zero from a steady state), on the first step
        self._restart_pending = False
        self._ftm_trace = []
        if self._ftm:
            self._scheme.observe_population(self.population())

        # Precursor elimination with the delayed spectrum, as in
        # TransientSolver (chi is the total spectrum).
        self._delayed = DelayedEmission(kin, G)
        self._fields, self._ops_prob, self._ops_key = fields, prob, None
        if dt is not None or self._ftm2:
            width = 1.0 if dt is None else float(dt)      # FTM2: any width will do
            self._scheme.prepare_step(1, width)
            self._build(width, 1, self._scheme)
        if self._ftm2:
            increments, _ = self._moment_increments(width)
            self._scheme.seed_derivative([inc / width for inc in increments],
                                         [float(b) for b in beta])
        self._start_clock(dt)
        self._times, self._power, self._step_its = [0.0], [1.0], []
        return scale

    @staticmethod
    def _adopt_steady(eig, initial):
        """The eigen solver and result of ``initial`` in place of ``eig``'s
        own solve, after checking they are the same discretization: on the
        given steady state the operators of both solvers must agree group by
        group (same materials, grid, boundaries, order, tables and moment
        basis), and the result must be converged."""
        given, raw = getattr(initial, "solver", None), getattr(initial, "raw", None)
        if given is None or raw is None:
            raise TypeError("initial_steady must be a steady result with its eigen solver "
                            "(``solver``) and result (``raw``): a model's "
                            "steady(method, keep_solver=True)")
        if not getattr(raw, "converged", False):
            raise ValueError("initial_steady must be a converged steady result")
        if (getattr(given, "n_groups", None) != eig.n_groups
                or len(getattr(given, "ops", ())) != len(eig.ops)
                or not hasattr(given, "state")):
            raise ValueError("initial_steady has another group count or no solved state")
        xp = eig.xp
        if getattr(given, "xp", xp) is not xp:
            raise ValueError("initial_steady was solved on another device")
        for g in range(eig.n_groups):
            u = given.state[g]
            try:
                a, b = given.ops[g].apply(u), eig.ops[g].apply(u)
            except (ValueError, IndexError) as error:   # another moment count or grid
                raise ValueError("initial_steady is another discretization or problem: "
                                 "its operator differs from the transient's at t = 0"
                                 ) from error
            scale = float(xp.max(xp.abs(b))) or 1.0
            if float(xp.max(xp.abs(a - b))) > 1e-12 * scale:
                raise ValueError("initial_steady is another discretization or problem: "
                                 "its operator differs from the transient's at t = 0")
        return given, raw

    # ---- helpers ---------------------------------------------------------------
    def _total_power(self, src):
        xp, vol_w = self.xp, self._vol_w
        return float(xp.sum(src if vol_w is None else src * vol_w))

    def _phi0_of(self, state_g):
        w_phi = self._w_phi
        p = w_phi[0] * state_g[0]
        for j in range(1, self.M):
            if w_phi[j] != 0.0:
                p = p + w_phi[j] * state_g[j]
        return p

    def fission_rate_density(self):
        """sum_g nu Sigma_f,g phi0_g / k0 per cell (backend array): the source
        whose (volume-weighted) sum is :attr:`power`."""
        return self._S

    @property
    def flux(self):
        """Scalar flux phi0 per group (backend arrays)."""
        return [self._phi0_of(u) for u in self._U]

    def _build(self, dt, n, scheme):
        """Step operators for the held fields at width ``dt`` and step ``n``:
        the moment blocks shifted by a0 theta (a0 = ``scheme``'s multiplier
        at this step: a BDF startup or a width change moves it) and the
        precursor elimination weights."""
        s, kin, G = self.solver, self.solver.kinetics, self.G
        a0 = scheme.a0(n)
        # the elimination weights (garnet._step_kernel.StepSource, shared with
        # the S_N stepper), cached with the operators by (dt, a0)
        self._removed, self._w_fis = self._step_source().weights(scheme, n, dt,
                                                                 self._fields.chi)
        # a0 * (1/(v dt)), as the S_N stepper and the former loop (a0 = 1)
        self._inv_vdt = [a0 * (1.0 / (kin.velocities[g] * dt)) for g in range(G)]
        # the carried history's multiplier: a0 again, its own one under FTM
        self._hist_vdt = (self._inv_vdt if not self._ftm else
                          [scheme.history_factor(n) * (1.0 / (kin.velocities[g] * dt))
                           for g in range(G)])
        self._ops, self._preconds = s._build_ops(self.xp, self._fields, self._inv_vdt, G)
        self._src_w = getattr(self._ops[0], "rhs_weight", None)
        self._ops_key = (dt, a0, getattr(scheme, "coefficient_key", None))

    def _sync(self, prob, dt, n, scheme):
        """Bring the operators to the materials ``prob``, the width ``dt`` and
        step ``n``'s shift under ``scheme``, comparing with what they hold
        (after a rollback they may hold a discarded step's materials)."""
        from .transient import _masked_fields
        s = self.solver
        prob = problem_arrays(prob)
        # identity of all four arrays, as the diffusion transient: a drum
        # rotation changes only the mix weight (a new array), not the materials
        if any(a is not b for a, b in zip(prob, self._ops_prob)):
            mats, mmap, mix, weight = prob
            self._fields = _masked_fields(self.xp, s.grid, mats, mmap, s.dtype, s.active,
                                          mix_material=mix, mix_weight=weight)
            self._ops_prob = prob
            self._build(dt, n, scheme)
        elif self._ops_key != (dt, scheme.a0(n), getattr(scheme, "coefficient_key", None)):
            self._build(dt, n, scheme)

    # ---- one step ------------------------------------------------------------------
    def _step(self, t, n, dt):
        # A restart (event) discards the multistep history; the theta-method
        # re-seeds its explicit half at the event's right side (restart()).
        reseed, self._restart_pending = self._restart_pending, False
        scheme = self._scheme
        scheme.prepare_step(n, dt)
        self._sync(self._raw_problem(t), dt, n, scheme)
        if reseed:
            self._reseed(dt)
        S, iterations, source = self._solve_step(t, n, dt, scheme, self._S)
        while self._ftm and scheme.refine_frequency(self.population()):
            # refitted coefficients, the accepted histories untouched: solve the
            # same end of step again from the latest iterate
            self._build(dt, n, scheme)
            S, more, source = self._solve_step(t, n, dt, scheme, S)
            iterations += more
        if self._ftm:                        # a fallback runs at order one
            self._order_used = int(getattr(scheme, "order_at", lambda _n: scheme.order)(n))

        # Precursors with the step index the flux solve used (same a0), then
        # the carried state.
        self._C_hist = source.finish(t, n, dt, scheme, self._C_hist, S, self._S_prev,
                                     self._history_limit)
        self._S_prev = S
        self._S = S
        scheme.push([u.copy() for u in self._U])
        if self._ftm:
            population = self.population()
            if not np.isfinite(population) or population <= 0.0:
                from .transient import StepNotConverged
                raise StepNotConverged(f"{scheme.name}: the neutron population at t={t:g} s is "
                                       "not positive; reduce the step width", t=t,
                                       sweeps=iterations)
            scheme.observe_population(population)
            self._ftm_trace.append(dict(
                source_weight=scheme.source_integral_weight(dt), frequency=scheme.frequency,
                refinements=scheme.frequency_refinements,
                log_defect=scheme.frequency_log_defect, fallback=scheme.fallback_reason,
                production=getattr(scheme, "step_production", None)))
        return self._total_power(S), iterations

    def _solve_step(self, t, n, dt, scheme, S):
        """The end-of-step moment state for the held operators and coefficients,
        from the source iterate ``S`` and the state ``U`` (updated in place).
        Returns ``(S, iterations, source)``; nothing is accepted here."""
        from .transient import _UPSCATTER_SUBSWEEPS, _amplitude_tolerance, _step_inner_floor
        xp, G, M = self.xp, self.G, self.M
        tol_step = self.tol_step
        fields, ops, preconds = self._fields, self._ops, self._preconds
        w_fis, src_w = self._w_fis, self._src_w
        tw, p0_row, p0_src = self._tw, self._p0_row, self._p0_src

        # The carried moment state Psi (backward Euler: U^n), fixed in the step.
        carried = scheme.carried(n)
        # The delayed source and the total emission weight (moving fuel: its
        # linear part included), garnet._step_kernel.StepSource; the drift
        # weighs its sources with the operator's (r-z) source weight
        source = self._step_source()
        source.begin(t, n, dt, scheme, self._C_hist, self._S_prev, fields.chi,
                     removed=self._removed, w_fis=w_fis, theta_method=self._theta,
                     rhs_weight=self._src_w)
        dsrc, w_tot = source.dsrc, source.w_tot
        # Exact time source a0 theta * time_weights . Psi per moment row
        # (FTM: its history factor in place of a0), metric-weighted on r-z grids like the
        # operator's time term and q.
        tsrc = []
        for g in range(G):
            theta = self._hist_vdt[g]
            rows = []
            for i in range(M):
                r = None
                for j in range(M):
                    if tw[i][j] != 0.0:
                        term = (theta * tw[i][j]) * carried[g][j]
                        r = term if r is None else r + term
                if r is not None and src_w is not None:
                    r = r * src_w
                rows.append(r)
            tsrc.append(rows)

        # Whole-core P0 balance (see p0_row): rs weights the isotropic
        # source in it, so the delayed source and the emission take rs.
        rs = p0_src if src_w is None else p0_src * src_w
        fixed_total = 0.0
        delayed_total = 0.0
        for g in range(G):
            if np.ndim(dsrc[g]):     # a group with no delayed emission is 0.0
                delayed_total += float(xp.sum(dsrc[g] * rs))
            fixed_total += float(xp.sum(dsrc[g] * rs))
            for i in range(M):
                if tsrc[g][i] is not None and p0_row[i] != 0.0:
                    fixed_total += float(p0_row[i]) * float(xp.sum(tsrc[g][i]))
        # Amplitude target in units of the delayed source, as in
        # TransientSolver.solve (_amplitude_tolerance; V&V 2026-12).
        # Ported from main 8832b1f / eac961a (TransientSDPNSolver.solve).
        emission_total = float(xp.sum(w_tot * S * rs))
        amplitude_tol = _amplitude_tolerance(
            tol_step, fixed_total, delayed_total, emission_total, S.dtype)
        rtol_floor = _step_inner_floor(
            fixed_total, emission_total, tol_step, amplitude_tol)

        # Gauss-Seidel passes over the groups per sweep, as in
        # TransientSolver.solve: with upscatter one ordered pass leaves the
        # sweep a function of the incoming flux iterate, not of S alone, and
        # Anderson on S loses its acceleration (11-group HP-MR, SP1, dt
        # 0.1 s: not converged to 1e-8 in 4000 sweeps with one pass)
        has_upscatter = any(fields.sigma_s[gf][g] is not None
                            for g in range(G) for gf in range(g + 1, G))
        n_sub = (int(self.scatter_subsweeps) if self.scatter_subsweeps
                 else (_UPSCATTER_SUBSWEEPS if has_upscatter else 1))
        # The rebalance (whole-core balance of every iterate): on by default
        # (rebalance None), with or without moving fuel, and never when
        # rebalance=False -- unlike the S_N stepper, where moving fuel forces
        # it on. Until 2026-12-26 the default was moving fuel only, as the
        # diffusion step (the lagged transport slows the amplitude mode); the
        # 11-group HP-MR SP3/SDP3 drum transients and the coupled SP3 stepper
        # (GPU review, dt 10 ms) then stopped at 200 sweeps with an amplitude
        # error of 5e-5 / 2e-4 against a target of ~3.8e-7, and converge in
        # 25-54 sweeps a step rebalanced (maintainer decision 2026-12-26).
        # Where the rebalance does not apply (a prompt-supercritical step:
        # Anderson over the clamped, rebalanced iterates stalled) it falls
        # back to the plain step if anderson_depth > 1, whether it is on by
        # default or by rebalance=True; under plain Picard (anderson_depth 1)
        # it stays on and the step warns once (maintainer rule, 2026-12-26).
        rebalancing = True if self.rebalance is None else self.rebalance
        # The fixed point on the end-of-step fission source
        # (garnet._step_kernel.FixedPointDriver, shared with the S_N stepper
        # since 2026-12-16) with every safeguard of the S_N loop, which the
        # SP_N loop lacked: Anderson's restart on a growing change, and with
        # anderson_depth 1 the 2-cycle switch to Anderson(2) and the rebalance
        # relaxation (refactor Stage 2, steps 7-8).
        adapter = _SDPNStepAdapter(self, fields, ops, preconds, w_fis, w_tot, rs, tsrc,
                                   n_sub)
        if self.step_solver == "monolithic":
            from ._moment_step import solve_moment_step
            S, sweep, self._workspace = solve_moment_step(
                t, adapter, source, self.multigroup_kwargs, tol_step=tol_step,
                fixed_total=fixed_total, amplitude_tol=amplitude_tol,
                workspace=self._workspace)
        else:
            driver = FixedPointDriver(self, tol_step=tol_step, max_sweeps=self.max_sweeps,
                                      anderson_depth=self.anderson_depth)
            S, sweep = driver.solve(t, S, adapter, source, fixed_total=fixed_total,
                                    emission_total=emission_total, amplitude_tol=amplitude_tol,
                                    rtol_floor=rtol_floor, rebalancing=rebalancing,
                                    rebalance_fallback=rebalancing and self.anderson_depth > 1,
                                    rebalance_warning=rebalancing and self.anderson_depth <= 1)

        return S, sweep, source

    def _after_step(self, t, P, sweep, step_t0):
        on_step = getattr(self.solver, "on_step", None)
        if on_step is not None:
            # self.flux forms phi0 = w . U anew: private arrays, (*grid) each
            on_step(t, self.flux, P)
        if self.verbose:
            print(f"  t = {t:8.4f} s   P/P0 = {P:.5f}   ({sweep} sweeps)")

    def _ftm_record(self) -> dict:
        """The FTM diagnostics per accepted step, as the diffusion transient's."""
        if not self._ftm:
            return {}
        def column(key):
            return [row[key] for row in self._ftm_trace]
        return dict(step_source_weights=column("source_weight"),
                    step_frequencies=column("frequency"),
                    step_frequency_refinements=column("refinements"),
                    step_frequency_log_defects=column("log_defect"),
                    ftm_fallback_reasons=column("fallback"),
                    step_precursor_productions=column("production"))

    # ---- results -----------------------------------------------------------------
    def result(self):
        """The :class:`~garnet.transient.TransientResult` of the march so far."""
        from .transient import TransientResult
        xp = self.xp
        synchronize(xp)
        return TransientResult(
            times=np.array(self._times), power=np.array(self._power), k0=self.k0,
            steady=self.steady, flux=xp.stack([self._phi0_of(u) for u in self._U]),
            precursors=xp.stack(self._C), total_inner_iterations=self.inner_total,
            # one sweep count per accepted step (main ed10404)
            step_iterations=list(self._step_its),
            solve_seconds=time.perf_counter() - self._t_start, device=self.solver.device,
            # the per-step record every method's result carries (T7, 2026-12-11)
            **self._march_record(), **self._drift_traces(), **self._ftm_record(),
        )


class _SDPNStepAdapter:
    """One SP_N/SDP_N step's side of the shared
    :class:`~garnet._step_kernel.FixedPointDriver`: a sweep is ``n_sub``
    Gauss-Seidel passes over the groups, each group's moment block solved
    with the isotropic source distributed over the moment rows and the exact
    time source ``a0 theta T . Psi`` per row; the balance functional the P0
    combination of the moment rows (``rs``); no coarse step. Built per step;
    holds the step's operators and sources."""

    #: added to the error of a step out of sweeps
    remedy = '; step_solver="monolithic" solves the step without this iteration'

    def __init__(self, stepper, fields, ops, preconds, w_fis, w_tot, rs, tsrc, n_sub):
        self.stepper, self.xp = stepper, stepper.xp
        self.fields, self.ops, self.preconds = fields, ops, preconds
        self.w_fis, self.w_tot, self.rs, self.tsrc, self.n_sub = w_fis, w_tot, rs, tsrc, n_sub
        self.sweeps = 0

    def sweep(self, S, dsrc, rtol):
        """Every group with the fission source S; the moment state U is
        updated in place (the iterate). Returns G(S) = nuSigma_f phi0 / k0."""
        st, xp, G, M = self.stepper, self.xp, self.stepper.G, self.stepper.M
        fields, ops, preconds, tsrc = self.fields, self.ops, self.preconds, self.tsrc
        w_fis, src_w, w_src = self.w_fis, st._src_w, st._w_src
        state, phi0_of = st._U, st._phi0_of
        self.sweeps += 1
        linsolve = st.solver._linsolve
        if linsolve is bicgstab:
            # BiCGStab's error at a given rtol is irregular, which spoils the Anderson
            # mixing: the 11-group HP-MR (SDP3, drums turning, W / Fx = 54) stalled from
            # three of four starting states that differ at 1e-9. GMRES takes 78 to 86
            # sweeps there and the least time; an explicit BiCGStab solves a decade
            # tighter, as in the steady solver: 98 sweeps (2027-01-01)
            if st.solver._default_linsolve:
                linsolve = gmres
                if rtol <= 1e-12:
                    # _step_inner_floor's clamp: GMRES stops right at it, and W / Fx = 88
                    # times that kept the amplitude error at 8e-10 for tol_step 1e-10
                    rtol = 3e-13
            else:
                rtol = max(0.1 * rtol, 1e-12)
        phi0 = [phi0_of(state[g]) for g in range(G)]
        for _ in range(self.n_sub):
            for g in range(G):
                # Isotropic external source into phi0 (fission + delayed +
                # in-scatter), distributed over the moment rows by the
                # first column of c^(1); each row also carries its exact
                # backward-Euler time source theta * time_weights . U_old.
                q = w_fis[g] * S + dsrc[g]
                for gf in range(G):
                    sg = fields.sigma_s[gf][g]
                    if gf != g and sg is not None:
                        q += sg * phi0[gf]
                if src_w is not None:
                    q = q * src_w
                rhs = xp.empty_like(state[g])
                for i in range(M):
                    rhs[i] = w_src[i] * q
                    if tsrc[g][i] is not None:
                        rhs[i] += tsrc[g][i]
                state[g], n_it = linsolve(
                    ops[g].apply, rhs, state[g], ops[g].inv_diag, xp,
                    rtol=rtol, precond=preconds[g])
                st.inner_total += n_it
                phi0[g] = phi0_of(state[g])
        return fields.fission_source(phi0) / st.k0

    def emission(self, x):
        return float(self.xp.sum(self.w_tot * x * self.rs))

    def rescale(self, factor):
        state = self.stepper._U
        for g in range(self.stepper.G):
            state[g] *= factor

    def coarse(self, G_S, change):
        return None

    def trace(self, sweep, change, amplitude, t0):
        pass
