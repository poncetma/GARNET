"""Shape families of the quasi-static (IQS) driver: the operations
:mod:`garnet.quasistatic` needs from the method that supplies the flux shape
(plan T5b, "IQS with transport shapes"; notes in results/time-unify/T5B_NOTES.md).

Work in progress, not wired into the driver yet. A family supplies, for the
shape state of its method:

* ``scalar(shape)``: the scalar flux (G, *grid) the fission source and the
  power edits read;
* ``project(solver, forward, adjoint, kinetics, k0)``: the effective kinetics
  rho, Lambda, beta_eff by adjoint weighting;
* ``time_importance(solver, forward, adjoint, kinetics)``: <shape*, V^-1 shape>;
* ``source_importance(solver, adjoint)``: the adjoint seen by an isotropic
  source (diffusion: phi*; SP_N/SDP_N: the adjoint read-out sum_i w_src[i] U*_i),
  which carries the fission, delayed and precursor projections;
* ``forward_shape(solver, result)`` / ``adjoint_shape(solver, result)``: the
  shape state of an eigen solve.

``DiffusionShapes`` wraps the existing diffusion helpers, so the diffusion
driver is unchanged. ``SDPNShapes`` works in the moment form of the SP_N/SDP_N
eigen solvers: the shape is the moment state U (G, M, *grid); the loss is
<U*, A U> with the block operators (in-scatter through the isotropic source
rows), the time term <U*, W T U>/v with the exact even-moment time matrix T.
With one moment (T = 1, unit weights) every expression is the diffusion one.
"""

from __future__ import annotations

from collections import OrderedDict

import numpy as np

from .backend import asnumpy

from .materials import Kinetics


def _spectrum(kinetics, chi, family, group):
    """Delayed emission spectrum of a family in a group (the material chi
    when the kinetics gives none)."""
    if kinetics.chi_delayed is None:
        return chi[group]
    if kinetics.chi_delayed.ndim == 1:
        return float(kinetics.chi_delayed[group])
    return float(kinetics.chi_delayed[family, group])


def _effective_kinetics(solver, scalar_forward, source_adjoint, loss_importance,
                        time_importance, kinetics, k0):
    """rho, Lambda, beta_eff from the importances (the common tail of every
    family's projection, the arithmetic of
    :func:`garnet.quasistatic.project_effective_kinetics`)."""
    from .quasistatic import EffectiveKinetics, _mapped_kinetics, _source_weight

    xp, groups = solver.xp, solver.n_groups
    weight = _source_weight(solver)
    _, beta_fields = _mapped_kinetics(solver, kinetics)
    fission_source = solver.nu_sigma_f[0] * scalar_forward[0]
    for g in range(1, groups):
        fission_source = fission_source + solver.nu_sigma_f[g] * scalar_forward[g]
    fission_importance = 0.0
    for g in range(groups):
        fission_importance = fission_importance + xp.sum(
            source_adjoint[g] * weight * solver.chi[g] * fission_source)
    fission_importance = float(fission_importance)
    time_importance = float(time_importance)
    if fission_importance <= 0.0 or time_importance <= 0.0:
        raise ValueError("forward/adjoint shapes have non-positive importance")
    beta_eff = []
    for i, beta_i in enumerate(beta_fields):
        delayed = 0.0
        for g in range(groups):
            delayed = delayed + xp.sum(source_adjoint[g] * weight
                                       * _spectrum(kinetics, solver.chi, i, g)
                                       * beta_i * fission_source)
        beta_eff.append(float(delayed) / fission_importance)
    rho = 1.0 - k0 * float(loss_importance) / fission_importance
    return EffectiveKinetics(
        rho=float(rho), generation_time=float(k0 * time_importance / fission_importance),
        beta=np.asarray(beta_eff), decay=kinetics.decay.copy(),
        time_importance=time_importance, fission_importance=fission_importance)


class DiffusionShapes:
    """The diffusion family: the shape is the scalar flux; the existing
    helpers of :mod:`garnet.quasistatic`."""

    name = "diffusion"

    @staticmethod
    def scalar(shape):
        return shape

    @staticmethod
    def forward_shape(solver, result):
        return result.flux

    @staticmethod
    def adjoint_shape(solver, result):
        return result.flux

    @staticmethod
    def source_importance(solver, adjoint):
        return adjoint

    @staticmethod
    def project(solver, forward, adjoint, kinetics, k0):
        from .quasistatic import project_effective_kinetics
        return project_effective_kinetics(solver, forward, adjoint, kinetics, k0=k0)

    @staticmethod
    def time_importance(solver, forward, adjoint, kinetics):
        from .quasistatic import _shape_time_importance
        return _shape_time_importance(solver, forward, adjoint, kinetics)


class SDPNShapes:
    """The SP_N/SDP_N family: the shape is the moment state U (G, M, *grid)
    of an :class:`~garnet.solver.SDPNEigenSolver` (or SP_N) solve; the
    adjoint shape is the adjoint moment state U*."""

    name = "sdpn"

    @staticmethod
    def _stack(solver, state):
        return solver.xp.stack([solver.xp.asarray(u) for u in state])

    @classmethod
    def forward_shape(cls, solver, result):
        """U of the last solve (``solver.state``), scaled to the result's
        flux normalization: phi0(U) equals ``result.flux``."""
        U = cls._stack(solver, solver.state)
        phi = cls.scalar_of(solver, U)
        scale = float(solver.xp.sum(result.flux)) / float(solver.xp.sum(phi))
        return U * scale

    @classmethod
    def adjoint_shape(cls, solver, result):
        """U* of the last adjoint solve, scaled so its isotropic-source
        read-out equals ``result.flux``."""
        U = cls._stack(solver, solver.state)
        a = cls.source_importance(solver, U)
        scale = float(solver.xp.sum(result.flux)) / float(solver.xp.sum(a))
        return U * scale

    @staticmethod
    def scalar_of(solver, U):
        """phi0 = w_phi . U per group (the forward read-out)."""
        out = []
        for g in range(solver.n_groups):
            w = solver.ops[g].phi0_weights
            p = w[0] * U[g][0]
            for j in range(1, len(w)):
                if w[j] != 0.0:
                    p = p + w[j] * U[g][j]
            out.append(p)
        return solver.xp.stack(out)

    @classmethod
    def scalar(cls, solver, shape):
        return cls.scalar_of(solver, shape)

    @staticmethod
    def source_importance(solver, adjoint):
        """sum_i w_src[i] U*_i per group: the adjoint read-out, the importance
        of an isotropic source (fission, in-scatter, delayed emission)."""
        out = []
        for g in range(solver.n_groups):
            w = solver.ops[g].src_weights
            a = w[0] * adjoint[g][0]
            for j in range(1, len(w)):
                if w[j] != 0.0:
                    a = a + w[j] * adjoint[g][j]
            out.append(a)
        return solver.xp.stack(out)

    @classmethod
    def loss_importance(cls, solver, forward, adjoint):
        """<U*, A U> - <a, W sum_g' sigma_s(g'->g) phi0_g'>: the block
        operators (removal, leakage, within-group scatter) and the in-scatter,
        which enters through the isotropic source rows."""
        from .quasistatic import _source_weight
        xp, G = solver.xp, solver.n_groups
        weight = _source_weight(solver)
        phi = cls.scalar_of(solver, forward)
        a = cls.source_importance(solver, adjoint)
        total = 0.0
        for g in range(G):
            apply_A, _ = solver._linear_components(g, False)
            total = total + xp.sum(adjoint[g] * apply_A(forward[g]))
            for gf in range(G):
                scatter = solver.sigma_s[gf][g]
                if gf != g and scatter is not None:
                    total = total - xp.sum(a[g] * weight * scatter * phi[gf])
        return float(total)

    @staticmethod
    def time_importance(solver, forward, adjoint, kinetics):
        """sum_g (1/v_g) <U*_g, W T U_g> with the exact even-moment time
        matrix T of the transient (``time_weights``)."""
        from .quasistatic import _mapped_kinetics, _source_weight
        xp, G = solver.xp, solver.n_groups
        weight = _source_weight(solver)
        inv_velocity, _ = _mapped_kinetics(solver, kinetics)
        total = 0.0
        for g in range(G):
            tw = solver.ops[g].time_weights
            M = len(tw)
            for i in range(M):
                for j in range(M):
                    if tw[i][j] != 0.0:
                        total = total + xp.sum(adjoint[g][i] * weight * inv_velocity[g]
                                               * tw[i][j] * forward[g][j])
        value = float(total)
        if not np.isfinite(value) or value <= 0.0:
            raise ValueError("forward/adjoint shapes have non-positive time importance")
        return value

    @classmethod
    def project(cls, solver, forward, adjoint, kinetics, k0):
        if not isinstance(kinetics, Kinetics):
            raise TypeError("kinetics must be a Kinetics object")
        return _effective_kinetics(
            solver, cls.scalar_of(solver, forward), cls.source_importance(solver, adjoint),
            cls.loss_importance(solver, forward, adjoint),
            cls.time_importance(solver, forward, adjoint, kinetics), kinetics, float(k0))


# ---- the SP_N/SDP_N corrector: a stepper started from a given state ---------------------
def sdpn_eigen_solver(transient, materials, material_map):
    """The SP_N/SDP_N eigen solver a transient solver's march lives with: the
    same order class, coefficient tables, (symmetrized) basis and vacuum
    treatment as :meth:`SDPNTransientStepper.initialize` builds, so shapes
    from it can seed the march."""
    from .solver import SDPNEigenSolver
    eig_cls = type(f"_SDPN{transient.order}Eig", (SDPNEigenSolver,),
                   {"_order": transient.order, "_coeffs": transient._coeffs,
                    "_g_coeffs": transient._g_coeffs,
                    "_moment_op_cls": getattr(transient, "_op_cls", None)})
    return eig_cls(transient.grid, materials, material_map, bc=transient.bc,
                   device="cpu" if transient.xp is np else "gpu", dtype=transient.dtype,
                   active=transient.active, mask_bc=transient.mask_bc,
                   symmetrize=transient._symmetrize, marshak_vacuum=transient.marshak_vacuum)


def started_sdpn_stepper(transient, U, precursors, k0, steady, dt=None, **stepper_kwargs):
    """An :class:`~garnet.spn_stepper.SDPNTransientStepper` on ``transient``
    whose march starts from the moment state ``U`` (G, M, *grid) and the
    spatial precursors (I, *grid) instead of its own steady solve -- the IQS
    corrector over one interval. ``k0`` is the critical adjustment of the
    run (fission source / k0) and ``steady`` the eigen Result reported as the
    march's steady state. Both fields are scaled together so that P = 1 at
    the start, as the diffusion corrector (TransientSolver with
    ``initial_steady`` / ``initial_precursors``) does; the scale is
    ``stepper.start_scale``.

    Started from the eigenstate with equilibrium precursors it is the
    ordinary ``initialize`` march (tested bit for bit)."""
    from .spn_stepper import SDPNTransientStepper

    class _Started(SDPNTransientStepper):
        def initialize(self, dt=None):
            from ._kinetics import DelayedEmission
            from .backend import synchronize
            from .transient import _volume_weights
            import time
            s, xp, kin = self.solver, self.xp, self.solver.kinetics
            synchronize(xp)
            self._t_start = time.perf_counter()
            mats, mmap = self._raw_problem(0.0)
            eig = sdpn_eigen_solver(s, mats, mmap)
            G = self.G = eig.n_groups
            self.M = s.order + 1
            self.steady, self.k0 = steady, float(k0)
            self._vol_w = _volume_weights(s.grid, xp, s.dtype)
            fields = eig.fields
            self._w_phi = eig.ops[0].phi0_weights
            self._w_src = eig.ops[0].src_weights
            tw = self._tw = eig.ops[0].time_weights
            self._p0_row = np.linalg.solve(np.array(tw, dtype=float).T,
                                           np.array(self._w_phi, dtype=float))
            self._p0_src = float(self._p0_row @ np.array(self._w_src, dtype=float))
            state = [xp.asarray(U[g], dtype=s.dtype).copy() for g in range(G)]
            S = fields.fission_source([self._phi0_of(state[g]) for g in range(G)]) / self.k0
            scale = self.start_scale = 1.0 / self._total_power(S)
            for g in range(G):
                state[g] *= scale
            S = S * scale
            self._U, self._S, self._S_prev = state, S, S
            self._C_hist = [[xp.asarray(precursors[i], dtype=s.dtype) * scale
                             for i in range(kin.n_families)]]
            self._scheme.start([u.copy() for u in state])
            self._restart_pending = False
            self._delayed = DelayedEmission(kin, G)
            self._fields, self._ops_prob, self._ops_key = fields, (mats, mmap), None
            if dt is not None:
                self._scheme.prepare_step(1, float(dt))
                self._build(float(dt), 1, self._scheme)
            self._start_clock(dt)
            self._times, self._power, self._step_its = [0.0], [1.0], []

    stepper = _Started(transient, **stepper_kwargs)
    stepper.initialize(dt)
    return stepper


class SDPNShapeFamily(SDPNShapes):
    """The SP_N/SDP_N family bound to a method: builds the eigen solvers of the
    quasi-static driver (``build``) and marches its IQS corrector
    (``corrector``) on that method's transient. ``transient_cls`` is
    :class:`~garnet.transient.TransientSPNSolver` or
    :class:`~garnet.transient.TransientSDPNSolver`; ``options`` its
    constructor settings (order, bc, device, active, mask_bc, ...);
    ``corrector_options`` the stepper's (tol_step, time_scheme, ...)."""

    def __init__(self, transient_cls, options, corrector_options=None):
        self.transient_cls = transient_cls
        self.options = dict(options)
        self.corrector_options = dict(corrector_options or {})
        self.prototype = None

    @classmethod
    def from_solver(cls, prototype, corrector_options=None):
        """The family of an existing SP_N/SDP_N transient solver: every
        setting (order, tables, basis, boundaries, device) is the solver's."""
        family = cls(type(prototype), {}, corrector_options)
        family.prototype = prototype
        return family

    def transient(self, grid, problem_at, kinetics):
        if self.prototype is not None:
            import copy
            solver = copy.copy(self.prototype)
            solver.problem_at, solver.kinetics = problem_at, kinetics
            return solver
        return self.transient_cls(grid, problem_at, kinetics, **self.options)

    def build(self, ctx, spec, hook):
        mats, mmap, mix, _weight = spec
        if mix is not None or hook is not None:
            raise NotImplementedError("SP_N/SDP_N quasi-static shapes have no volume mixing "
                                      "and no thermal feedback yet")
        return sdpn_eigen_solver(self.transient(ctx.grid, None, ctx.kinetics), mats, mmap)

    def corrector(self, ctx, local_problem, width, substeps, start_shape, start_precursors,
                  k0, steady, **scheme):
        """One IQS interval: the SP_N/SDP_N march over ``width`` in
        ``substeps`` steps from the shape and the precursors, with P = 1 at
        the start as the diffusion corrector. Returns (result, end shape /
        P, end precursors / P, P)."""
        def two_arrays(t):
            mats, mmap, mix, _w = local_problem(t)
            if mix is not None:
                raise NotImplementedError("SP_N/SDP_N quasi-static shapes have no volume mixing")
            return mats, mmap

        transient = self.transient(ctx.grid, two_arrays, ctx.kinetics)
        dt = width / substeps
        # the diffusion corrector's step settings beyond two groups (rebalanced
        # Picard, 6 scatter passes): with upscatter the default Anderson step
        # needs about 35x the sweeps (11-group HP-MR, SP1 and diffusion alike)
        tuned = ({"rebalance": True, "anderson_depth": 1, "max_sweeps": 4000,
                  "scatter_subsweeps": 6} if ctx.materials[0].n_groups > 2 else {})
        stepper = started_sdpn_stepper(transient, start_shape, start_precursors, k0, steady,
                                       dt=dt, **{**tuned, **self.corrector_options, **scheme})
        for _ in range(substeps):
            stepper.advance(dt)
        result = stepper.result()
        predicted = float(result.power[-1])
        if not np.isfinite(predicted) or predicted <= 0.0:
            raise RuntimeError("IQS corrector produced invalid amplitude")
        xp = stepper.xp
        return (result, xp.stack(stepper._U) / predicted,
                xp.stack(stepper._C) / predicted, predicted)


# ---- S_N shapes ------------------------------------------------------------------------
class SNShape:
    """An S_N shape of the quasi-static driver: the scalar flux ``phi``
    (G, *grid), the angular flux ``psi`` (per group, the engine's layout --
    the IQS corrector restarts the angular march from it) and its loss
    ``loss`` = int L psi dOmega per cell (G, *grid), L the transport operator
    (streaming, collision, all scattering) of ``op`` (the problem spec the
    shape belongs to). All three are linear in the shape, so scaling scales
    them together. Indexing gives the scalar flux of a group (the driver's
    warm starts)."""

    def __init__(self, phi, psi, loss, op):
        self.phi, self.psi, self.loss, self.op = phi, list(psi), loss, op

    def _scaled(self, factor):
        return SNShape(self.phi * factor, [p * factor for p in self.psi], self.loss * factor,
                       self.op)

    def __mul__(self, factor):
        return self._scaled(factor)

    __rmul__ = __mul__

    def __truediv__(self, factor):
        return self._scaled(1.0 / factor)

    def __getitem__(self, g):
        return self.phi[g]


def _transposed_engine(eng):
    """The adjoint problem on a copy of a forward S_N engine (for an engine
    without an adjoint mode): the total and within-group cross sections stay,
    the transfer matrix is transposed (g -> g' becomes g' -> g) and, per
    cell, the rank-one fission matrix chi nuSf^T becomes nuSf chi^T (chi' =
    nuSf / s, nuSf' = s chi, s = sum_g nuSf_g). Done on the engine's own
    fields, after it derived them from the materials: transposing the
    material scattering instead changes the removal the engine derives from
    its row sums (a wrong eigenvalue: 0.460 against 0.388). With angle
    reversal psi+(O) = psi~(-O), its scalar flux is the adjoint one."""
    import copy as _copy
    out = _copy.copy(eng)
    G = eng.G
    nsf = [np.asarray(eng.nsf[g], float) for g in range(G)]
    chi = [np.asarray(eng.chi[g], float) for g in range(G)]
    total = sum(nsf)
    safe = np.where(total > 0.0, total, 1.0)
    new_chi = [np.where(total > 0.0, nsf[g] / safe, 0.0) for g in range(G)]
    new_nsf = [total * chi[g] for g in range(G)]
    as_array = isinstance(eng.nsf, np.ndarray)
    out.nsf = np.stack(new_nsf) if as_array else new_nsf
    out.chi = np.stack(new_chi) if isinstance(eng.chi, np.ndarray) else new_chi
    out.scatter = [[eng.scatter[gt][gf] for gt in range(G)] for gf in range(G)]
    return out


class _SNShapeSolver:
    """The quasi-static driver's view of one S_N operator (a problem spec):
    forward solves return the scalar flux and keep the :class:`SNShape`
    (angular flux from one sweep of the converged steady source, loss
    chi F phi / k by the eigen equation); adjoint solves return the scalar
    adjoint, the isotropic weight of every projection."""

    def __init__(self, family, ctx, spec):
        from .solver import Fields
        self.family, self.spec = family, spec
        mats, mmap, mix, weight = spec
        self.prob = family.transient._problem((mats, mmap, mix, weight))
        self.eng = family.engine(self.prob)
        self.xp = family.transient.xp
        self.grid, self.dtype = ctx.grid, np.dtype(np.float64)
        self.n_groups = self.eng.G
        self.fields = Fields(self.xp, ctx.grid, mats, mmap, self.dtype,
                             mix_material=mix, mix_weight=weight)
        grid = self.grid.shape
        self.nu_sigma_f = [self.xp.asarray(self.eng.nsf[g]).reshape(grid)
                           for g in range(self.n_groups)]
        self.chi = [self.xp.asarray(self.eng.chi[g]).reshape(grid) for g in range(self.n_groups)]
        self._src_weight = None
        self.state = None

    def solve(self, adjoint=False, state0=None, **options):
        from types import SimpleNamespace
        xp, G, grid = self.xp, self.n_groups, self.grid.shape
        eng = self.family.adjoint_engine(self.prob) if adjoint else self.eng
        options = {k: v for k, v in options.items() if k in ("tol_k", "tol_source", "max_outer")}
        if adjoint:
            # the adjoint is only the projection weight (the projection stays
            # consistent with the march whatever it is), and the transposed
            # Cartesian problem stalls at round-off below ~1e-11 (500 outers);
            # 1e-9 changes the IQS power by far less than the IQS error
            options["tol_k"] = max(float(options.get("tol_k", 1e-10)), 1e-10)
            options["tol_source"] = max(float(options.get("tol_source", 1e-9)), 1e-9)
        result = eng.solve(**options)
        phi = xp.stack([xp.asarray(result.flux[g]).reshape(grid) for g in range(G)])
        if adjoint:
            self.state = phi
        else:
            self.state = self.family.eigen_shape(eng, phi, result.k_eff, self.prob)
        sweeps = getattr(result, "n_sweeps", None)
        return SimpleNamespace(flux=phi, k_eff=result.k_eff, converged=result.converged,
                               outer_iterations=getattr(result, "outer_iterations", 0),
                               inner_iterations=int(sweeps or 0), sweeps=sweeps,
                               solve_seconds=getattr(result, "solve_seconds", 0.0),
                               device=self.family.transient.device,
                               flux_numpy=np.asarray(asnumpy(phi)), sn=result)


class SNShapeFamily:
    """The S_N family of the quasi-static driver, bound to an S_N transient
    solver (:class:`~garnet.transient.TransientSNSolver`, Cartesian or
    triangular engine).

    The projection weight is the scalar adjoint phi* -- angle independent --
    so every angular inner product is a scalar one exactly: <phi*, psi/v> =
    sum phi* phi / v, and <phi*, L psi> = sum phi* loss, with the loss of the
    shape (its eigen equation, or the step identity of the corrector march)
    carried to another operator by the local terms only (collision and
    scattering differences: the streaming does not depend on the materials).
    The projection is then exactly consistent with the march, which is what
    the shape_dt == dt identity tests; the adjoint sets only how good the
    first-order weighting is (an isotropic weight, as in flux-weighted IQS).
    """

    name = "sn"

    #: Engines kept per cache (forward, adjoint): the most recently used.
    #: The driver works with the anchor's, the current shape's and the
    #: current step's operators; a spec that returns after its engine was
    #: dropped gets a new one (a construction, no solve is lost). Unbounded,
    #: a ramp whose materials are new objects at every time kept one or two
    #: forward engines per fine step and an adjoint one per shape update for
    #: the whole transient (16 MiB each on 2048 triangles, level engine).
    ENGINE_CACHE = 4

    def __init__(self, transient, corrector_options=None):
        self.transient = transient
        self.corrector_options = dict(corrector_options or {})
        self._engines, self._adjoints = OrderedDict(), OrderedDict()

    # ---- engines (cached by the identity of the problem spec) -----------------
    def _cached(self, cache, prob, build):
        key = tuple(id(a) for a in prob)
        if key in cache:
            cache.move_to_end(key)
        else:
            # prob is kept with its engine: the ids stay unique while cached
            cache[key] = (prob, build(prob))
            while len(cache) > self.ENGINE_CACHE:
                cache.popitem(last=False)
        return cache[key][1]

    def engine(self, prob):
        return self._cached(self._engines, prob, self.transient._engine)

    def adjoint_engine(self, prob):
        def build(prob):
            from .tri_sn import TriSNTransportSolver
            if issubclass(self.transient.engine_cls, TriSNTransportSolver):
                return self.transient._engine(prob, adjoint=True)
            return _transposed_engine(self.transient._engine(prob))
        return self._cached(self._adjoints, prob, build)

    def build(self, ctx, spec, hook):
        if hook is not None:
            raise NotImplementedError("S_N quasi-static shapes have no thermal feedback yet")
        return _SNShapeSolver(self, ctx, spec)

    # ---- shapes -------------------------------------------------------------------
    def _fields_of(self, eng, grid):
        xp, G = self.transient.xp, eng.G

        def f(a):
            return xp.asarray(a).reshape(grid)
        st = [f(eng.st[g]) for g in range(G)]
        shift = getattr(eng, "sigma_t_shift", None)
        if shift is not None:
            st = [st[g] - float(shift[g]) for g in range(G)]
        return dict(st=st, ss=[f(eng.ss_self[g]) for g in range(G)],
                    nsf=[f(eng.nsf[g]) for g in range(G)], chi=[f(eng.chi[g]) for g in range(G)],
                    scatter=[[None if s is None else f(s) for s in row] for row in eng.scatter])

    def _local_loss(self, eng, phi, grid):
        """(Sigma_t - Sigma_s,gg) phi_g - sum_g' Sigma_s(g'->g) phi_g' per group:
        the material-dependent part of int L psi dOmega."""
        F = self._fields_of(eng, grid)
        out = []
        for g in range(eng.G):
            r = (F["st"][g] - F["ss"][g]) * phi[g]
            for gf in range(eng.G):
                sc = F["scatter"][gf][g]
                if gf != g and sc is not None:
                    r = r - sc * phi[gf]
            out.append(r)
        return self.transient.xp.stack(out)

    def eigen_shape(self, eng, phi, k, prob):
        """The shape of an eigen solve: psi from one sweep of the converged
        source (as the S_N stepper seeds its march), loss chi F phi / k."""
        xp, G = self.transient.xp, eng.G
        layout = np.shape(eng.st[0])
        F = self._fields_of(eng, layout)
        ph = [xp.asarray(phi[g]).reshape(layout) for g in range(G)]
        S = sum(F["nsf"][g] * ph[g] for g in range(G)) / k
        state = eng.t_state0()
        psi = []
        for g in range(G):
            q = F["chi"][g] * S
            for gf in range(G):
                sc = F["scatter"][gf][g]
                if gf != g and sc is not None:
                    q = q + sc * ph[gf]
            psi_g, state[g] = eng.t_seed_psi(g, F["ss"][g] * ph[g] + q, state[g])
            psi.append(psi_g)
        grid = phi.shape[1:]
        loss = xp.stack([(F["chi"][g] * S).reshape(grid) for g in range(G)])
        return SNShape(phi, psi, loss, prob)

    @staticmethod
    def forward_shape(solver, result):
        return solver.state

    @staticmethod
    def adjoint_shape(solver, result):
        return result.flux

    @staticmethod
    def scalar(solver, shape):
        return shape.phi

    @staticmethod
    def source_importance(solver, adjoint):
        return adjoint

    @staticmethod
    def time_importance(solver, forward, adjoint, kinetics):
        from .quasistatic import _mapped_kinetics
        xp = solver.xp
        inv_velocity, _ = _mapped_kinetics(solver, kinetics)
        value = float(sum(xp.sum(adjoint[g] * inv_velocity[g] * forward.phi[g])
                          for g in range(solver.n_groups)))
        if not np.isfinite(value) or value <= 0.0:
            raise ValueError("forward/adjoint shapes have non-positive time importance")
        return value

    def loss_importance(self, solver, forward, adjoint):
        """<phi*, L_t psi>: the shape's loss carried to ``solver``'s operator
        by the local terms (the streaming is the same)."""
        grid = solver.grid.shape
        loss = forward.loss
        if tuple(id(a) for a in forward.op) != tuple(id(a) for a in solver.prob):
            loss = (loss + self._local_loss(solver.eng, forward.phi, grid)
                    - self._local_loss(self.engine(forward.op), forward.phi, grid))
        return float(solver.xp.sum(adjoint * loss))

    def project(self, solver, forward, adjoint, kinetics, k0):
        return _effective_kinetics(
            solver, forward.phi, adjoint, self.loss_importance(solver, forward, adjoint),
            self.time_importance(solver, forward, adjoint, kinetics), kinetics, float(k0))

    # ---- the corrector: an S_N march started from a shape -------------------------
    def corrector(self, ctx, local_problem, width, substeps, start_shape, start_precursors,
                  k0, steady, **scheme):
        """One IQS interval on the S_N transient from ``start_shape`` (its
        angular flux) and the spatial precursors, P = 1 at the start as the
        diffusion corrector. The end shape's loss follows from the last
        step's identity: int L psi = chi_p S + sum_i lambda_i chi_d C_i -
        (1/v) dphi/dt, with (1/v) dphi/dt = a0 theta (phi - Phi) (the
        stepper's ``_rate_end``). Returns (result, end shape / P, end
        precursors / P, P)."""
        import copy as _copy

        transient = _copy.copy(self.transient)
        transient.problem_at, transient.kinetics = local_problem, ctx.kinetics
        transient.on_step = None
        dt = width / substeps
        stepper = started_sn_stepper(transient, start_shape, start_precursors, k0, steady,
                                     dt=dt, **{**self.corrector_options, **scheme})
        for _ in range(substeps):
            stepper.advance(dt)
        result = stepper.result()
        predicted = float(result.power[-1])
        if not np.isfinite(predicted) or predicted <= 0.0:
            raise RuntimeError("IQS corrector produced invalid amplitude")
        xp, G, grid = stepper.xp, stepper.G, ctx.grid.shape
        kin = ctx.kinetics
        eng = stepper._eng
        F = self._fields_of(eng, grid)
        phi = xp.stack([xp.asarray(p).reshape(grid) for p in stepper._phi])
        S = xp.asarray(stepper._S).reshape(grid)
        C = [xp.asarray(c).reshape(grid) for c in stepper._C_hist[0]]
        beta_total = float(sum(stepper.beta))
        delayed = sum(lam * c for lam, c in zip(stepper.lam, C))
        loss = []
        for g in range(G):
            if kin.chi_delayed is not None:
                cd = float(kin.chi_delayed[g])
                emission = (F["chi"][g] - cd * beta_total) * S + cd * delayed
            else:
                emission = F["chi"][g] * ((1.0 - beta_total) * S + delayed)
            loss.append(emission - xp.asarray(stepper._rate_end[g]).reshape(grid))
        shape = SNShape(phi, [p.copy() for p in stepper._psi], xp.stack(loss),
                        stepper._eng_prob)
        return (result, shape / predicted, xp.stack(C) / predicted, predicted)


def started_sn_stepper(transient, shape, precursors, k0, steady, dt=None, **stepper_kwargs):
    """An :class:`~garnet.sn_stepper.SNTransientStepper` on ``transient`` whose
    march starts from an :class:`SNShape` (scalar and angular flux) and the
    spatial precursors (I, *grid) instead of its own steady solve: the S_N
    IQS corrector over one interval. Flux and precursors are scaled together
    to P = 1 (``stepper.start_scale``); the engine state starts fresh (it is a
    warm start only)."""
    import time as _time

    from .backend import synchronize
    from .sn_stepper import SNTransientStepper

    class _Started(SNTransientStepper):
        def initialize(self, dt=None):
            s, xp = self.solver, self.xp
            synchronize(xp)
            self._t_start = _time.perf_counter()
            prob = self._problem_spec(0.0)
            eng = s._engine(prob)
            G = self.G = eng.G
            kin = s.kinetics
            self.accel = "none" if s.step_acceleration == "auto" else s.step_acceleration
            self.steady, self.k0 = steady, float(k0)
            self._eng, self._eng_prob, self._eng_theta = eng, prob, None
            self._sweeps_done, self._sweeps0 = 0, eng._sweep_count
            self._load_fields()
            layout = np.shape(eng.st[0])
            self._phi = [xp.asarray(shape.phi[g]).reshape(layout).copy() for g in range(G)]
            self._psi = [xp.asarray(p).copy() for p in shape.psi]
            self._state = eng.t_state0()
            if dt is not None:
                self._dt_anchor = float(dt)
                self._configure(self._theta_for(1, float(dt)))
            S = self._fission_source(self._phi) / self.k0
            scale = self.start_scale = 1.0 / float(xp.sum(S))
            self._rescale(scale)
            S = S * scale
            self._S = S
            self._sweeps_done, self._sweeps0 = 0, self._eng._sweep_count
            self._start_clock(dt)
            self._C_hist = [[xp.asarray(precursors[i]).reshape(layout) * scale
                             for i in range(kin.n_families)]]
            self._history_limit = int(getattr(self.scheme, "max_order", 1))
            self._S_prev = S
            self._sch_psi, self._sch_phi = self.scheme, _copy_scheme(self.scheme)
            self._sch_psi.start(self._psi)
            self._sch_phi.start([p.copy() for p in self._phi])
            self._restart_pending = False
            self._rate_end = [0.0] * G
            self._rate_end_psi = None
            self._times, self._power, self._step_its = [0.0], [1.0], []

    stepper = _Started(transient, **stepper_kwargs)
    stepper.initialize(dt)
    return stepper


def _copy_scheme(scheme):
    import copy as _copy
    return _copy.deepcopy(scheme)
