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
from .capabilities import Unsupported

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
    def source_importance(solver, adjoint, forward=None):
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
    def source_importance(solver, adjoint, forward=None):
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
def sdpn_eigen_solver(transient, materials, material_map, mix_material=None,
                      mix_weight=None):
    """The SP_N/SDP_N eigen solver a transient solver's march lives with: the
    same order class, coefficient tables, (symmetrized) basis and vacuum
    treatment as :meth:`SDPNTransientStepper.initialize` builds, so shapes
    from it can seed the march; ``mix_material``/``mix_weight`` the per-cell
    volume mix (drum cores), as there."""
    from .solver import SDPNEigenSolver, _MeshSolverMixin
    mesh = getattr(transient.grid, "geometry", None) == "mesh"
    eig_cls = type(f"_SDPN{transient.order}Eig",
                   (_MeshSolverMixin, SDPNEigenSolver) if mesh else (SDPNEigenSolver,),
                   {"_order": transient.order, "_coeffs": transient._coeffs,
                    "_g_coeffs": transient._g_coeffs,
                    "_moment_op_cls": getattr(transient, "_op_cls", None)})
    return eig_cls(transient.grid, materials, material_map, bc=transient.bc,
                   device="cpu" if transient.xp is np else "gpu", dtype=transient.dtype,
                   active=transient.active, mask_bc=transient.mask_bc,
                   symmetrize=transient._symmetrize, marshak_vacuum=transient.marshak_vacuum,
                   mix_material=mix_material, mix_weight=mix_weight,
                   axial_diffusion_limit=transient.axial_diffusion_limit, cavity=transient.cavity)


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
    from .spn_stepper import SDPNTransientStepper, problem_arrays

    class _Started(SDPNTransientStepper):
        def initialize(self, dt=None):
            from .backend import synchronize
            import time
            s, xp = self.solver, self.xp
            synchronize(xp)
            self._t_start = time.perf_counter()
            prob = problem_arrays(self._raw_problem(0.0))
            eig = sdpn_eigen_solver(s, *prob)
            G = self.G = eig.n_groups
            self.M = s.order + 1
            state = [xp.asarray(U[g], dtype=s.dtype).copy() for g in range(G)]
            # the rest as SDPNTransientStepper.initialize, with these precursors
            self.start_scale = self._seed(eig, prob, state, float(k0), steady, dt,
                                          precursors=precursors)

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
        # the volume mix (drum cores) goes to the eigen solver as in the
        # steady SP_N solve; refused until 2026-12-16 (review 1.1)
        mats, mmap, mix, weight = spec
        if hook is not None:
            raise Unsupported("SP_N/SDP_N quasi-static shapes have no thermal "
                              "feedback yet")
        return sdpn_eigen_solver(self.transient(ctx.grid, None, ctx.kinetics), mats, mmap,
                                 mix, weight)

    def corrector(self, ctx, local_problem, width, substeps, start_shape, start_precursors,
                  k0, steady, **scheme):
        """One IQS interval: the SP_N/SDP_N march over ``width`` in
        ``substeps`` steps from the shape and the precursors, with P = 1 at
        the start as the diffusion corrector. Returns (result, end shape /
        P, end precursors / P, P)."""
        # local_problem gives the four arrays (the mix included), which the
        # stepper takes as they are (spn_stepper.problem_arrays)
        transient = self.transient(ctx.grid, local_problem, ctx.kinetics)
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
    shape belongs to). ``rate`` is (1/v) dpsi/dt per ordinate (per group, the
    layout of psi) for a shape that ends a march, None for an eigen shape: L
    psi is the isotropic emission minus it. All are linear in the shape, so
    scaling scales them together. Indexing gives the scalar flux of a group
    (the driver's warm starts)."""

    def __init__(self, phi, psi, loss, op, rate=None):
        self.phi, self.psi, self.loss, self.op = phi, list(psi), loss, op
        self.rate = None if rate is None else list(rate)
        self.paired = None                # (adjoint, SNPairing) last used

    def _scaled(self, factor):
        rate = None if self.rate is None else [r * factor for r in self.rate]
        return SNShape(self.phi * factor, [p * factor for p in self.psi], self.loss * factor,
                       self.op, rate)

    def __mul__(self, factor):
        return self._scaled(factor)

    __rmul__ = __mul__

    def __truediv__(self, factor):
        return self._scaled(1.0 / factor)

    def __getitem__(self, g):
        return self.phi[g]


class SNAdjoint:
    """The angular adjoint of the quasi-static S_N projection: ``psi[g]`` is
    psi+(O_m) = psi~(-O_m), the solve of the transposed problem read at the
    reversed direction, in the engine's angular layout; ``phi`` (G, *grid) is
    its angular integral, the weight every isotropic source sees."""

    def __init__(self, phi, psi):
        self.phi, self.psi = phi, list(psi)

    def __mul__(self, factor):
        return SNAdjoint(self.phi * factor, [p * factor for p in self.psi])

    __rmul__ = __mul__

    def __truediv__(self, factor):
        return self * (1.0 / factor)

    def __getitem__(self, g):
        return self.phi[g]


def reversed_ordinates(eng):
    """Index of -O_m for every ordinate m (2-D sets keep one hemisphere: the
    axial cosine enters no equation there, only (mu, eta) reverses)."""
    axes = [np.asarray(asnumpy(eng.mu), float), np.asarray(asnumpy(eng.eta), float)]
    if getattr(eng, "is3d", False):
        axes.append(np.asarray(asnumpy(eng.xi), float))
    points, w = np.stack(axes, axis=1), np.asarray(asnumpy(eng.w), float)
    # 2-D: directions of different polar levels can share neither (mu, eta)
    # nor the weight, so position and weight identify the partner
    distance = np.abs(points[:, None, :] + points[None, :, :]).max(axis=2)
    distance = distance + np.abs(w[:, None] - w[None, :])
    partner = distance.argmin(axis=1)
    if distance[np.arange(len(w)), partner].max() > 1e-10:
        raise ValueError("the angular adjoint needs an ordinate set that contains the reverse "
                         "of every direction, with the same weight")
    return partner


def _cell_ordinates(eng, psi):
    """An angular field of an S_N engine as (M, cells, corners), and the flat
    indices of those cells (None: all)."""
    M = len(eng.w)
    if getattr(eng, "scheme", None) == "scb":          # (M, active cells, corners)
        return psi.reshape(M, -1, psi.shape[-1]), eng._scb["ac"]
    return psi.reshape(M, -1, 1), None


def _angular_integral(xp, eng, field):
    """int f dOmega per cell (corner mean), flat over the whole grid, of an
    angular field in the engine's layout."""
    f, cells = _cell_ordinates(eng, field)
    M, n, corners = f.shape
    values = (xp.asarray(eng.w) @ f.reshape(M, -1)).reshape(n, corners).mean(axis=1)
    if cells is None:
        return values
    out = xp.zeros(int(np.prod(eng.grid.shape)), dtype=values.dtype)
    out[xp.asarray(cells)] = values
    return out


def corner_fluxes(xp, eng, psi):
    """int psi dOmega per corner, (active cells, corners) per group, for an
    engine whose emission and scattering vary over a cell's corners
    (``scb_form="corner"``); None for the others, whose sources are per cell."""
    if not getattr(eng, "_corner", False):
        return None
    out = []
    for p in psi:
        f, _ = _cell_ordinates(eng, xp.asarray(p))
        out.append((xp.asarray(eng.w) @ f.reshape(f.shape[0], -1)).reshape(f.shape[1:]))
    return out


def emission_weight(xp, eng, nsf, forward, plus, scalar):
    """The adjoint an isotropic emission given per cell sees, (G, cells).

    ``scalar`` (the adjoint's scalar flux) where sources are constant over a
    cell. With corner sources every emission, prompt or delayed, has the
    corner shape of the production F phi (tri_sn._corner_source), so the
    weight is the corner mean of phi+ times that shape: weight * (cell
    emission) is then the discrete bilinear form exactly. ``forward`` and
    ``plus``: :func:`corner_fluxes`; ``nsf``: per group, flat over the cells."""
    if forward is None:
        return scalar
    cells = xp.asarray(eng._scb["ac"])
    production = sum(xp.asarray(nsf[g]).reshape(-1)[cells][:, None] * forward[g]
                     for g in range(eng.G))
    mean = production.mean(axis=1, keepdims=True)
    ok = xp.abs(mean) > 1e-300
    shape = xp.where(ok, production / xp.where(ok, mean, 1.0), 1.0)
    out = xp.array(scalar, dtype=float)
    for g in range(eng.G):
        out[g].reshape(-1)[cells] = (plus[g] * shape).mean(axis=1)
    return out


def angular_product(xp, eng, plus, psi):
    """<<psi+, psi>> = W sum_m w_m psi+_m psi_m per cell (W the weight sum, so
    that isotropic fields pair as the product of their scalar fluxes)."""
    return float(np.sum(asnumpy(eng.w))) * _angular_integral(xp, eng, plus * psi)


def _isotropic_sources(xp, eng, phi, k):
    """Per group, flat over the cells: the fission emission chi F phi / k and
    the whole isotropic source (with the P0 scattering) of an eigen solve."""
    def f(a):
        return xp.asarray(a).reshape(-1)
    phi = [f(phi[g]) for g in range(eng.G)]
    fission = sum(f(eng.nsf[g]) * phi[g] for g in range(eng.G)) / k
    for g in range(eng.G):
        emission = f(eng.chi[g]) * fission
        source = emission + f(eng.ss_self[g]) * phi[g]
        for gf in range(eng.G):
            if gf != g and eng.scatter[gf][g] is not None:
                source = source + f(eng.scatter[gf][g]) * phi[gf]
        yield emission, source


def eigen_psi(xp, eng, phi, k):
    """The angular flux of an eigen solve, one group after the other: one
    sweep of its converged source (P_L part included), in the layout of the
    engine. An adjoint engine gives psi~(O) = psi+(-O)."""
    seed = getattr(eng, "steady_psi", None)             # the triangular engines
    state = None if seed is not None else eng.t_state0()
    for g, (_, source) in enumerate(_isotropic_sources(xp, eng, phi, k)):
        if seed is not None:
            yield seed(g, source if eng.engine == "levels" else asnumpy(source))
        else:
            yield eng.t_seed_psi(g, source.reshape(np.shape(eng.st[0])), state[g])[0]


class SNPairing:
    """The angular products of one forward shape with one adjoint, reduced to
    cell fields once so that every fine step's projection is a cell sum.

    <<a, b>> = W sum_m w_m a_m b_m (W the weight sum), so that an isotropic
    field pairs as the product of the scalar fluxes:

    * ``product[g]``: <<psi+_g, psi_g>> per cell (the time term);
    * ``weight[g]``: the adjoint seen by the shape's own emission
      (:func:`emission_weight`; phi+ but for corner sources);
    * ``excess[g]``: product - weight phi, what a scalar weight misses;
    * ``corners``: the corner fluxes of the shape and of the adjoint (corner
      sources only), for a change of the isotropic scattering;
    * ``rate_excess``: the same for (1/v) dpsi/dt, summed over the core;
    * ``moments``: the P_L moments of psi+ (times W (2 l + 1)) and of psi,
      for a change of the anisotropic scattering (None when isotropic)."""

    def __init__(self, xp, eng, forward, adjoint):
        G = eng.G
        self.product, self.excess, self.rate_excess = [], [], 0.0
        a, b = corner_fluxes(xp, eng, forward.psi), corner_fluxes(xp, eng, adjoint.psi)
        self.corners = None if a is None else (a, b)
        # ``eng``: an engine of the shape's own problem (its production)
        self.weight = emission_weight(
            xp, eng, eng.nsf, a, b, xp.stack([xp.asarray(p).reshape(-1) for p in adjoint.phi]))
        for g in range(G):
            plus = adjoint.psi[g]
            scalar = self.weight[g]
            product = angular_product(xp, eng, plus, forward.psi[g])
            self.product.append(product)
            self.excess.append(product
                               - scalar * _angular_integral(xp, eng, forward.psi[g]))
            if forward.rate is not None:
                rate = forward.rate[g]
                self.rate_excess += float(
                    xp.sum(angular_product(xp, eng, plus, rate)
                           - scalar * _angular_integral(xp, eng, rate)))
        self.moments = None
        if getattr(eng, "_aniso", False):
            factor = float(np.sum(asnumpy(eng.w))) * (2.0 * np.asarray(eng._mom_l) + 1.0)
            self.moments = ([(factor * self._moments(xp, eng, p).T).T for p in adjoint.psi],
                            [self._moments(xp, eng, p) for p in forward.psi])

    @staticmethod
    def _moments(xp, eng, psi):
        """P_L moments (J, cells) on the host, corner means as the sweeps;
        (J, cells, corners) where the sweeps scatter corner by corner."""
        f, cells = _cell_ordinates(eng, psi)
        if getattr(eng, "_corner", False):
            values = np.asarray(asnumpy(xp.asarray(eng._Rw) @ f.reshape(f.shape[0], -1)))
            out = np.zeros((values.shape[0], int(np.prod(eng.grid.shape)), f.shape[2]))
            out[:, np.asarray(asnumpy(cells))] = values.reshape((-1,) + f.shape[1:])
            return out
        values = np.asarray(asnumpy(xp.asarray(eng._Rw) @ f.mean(axis=2)))
        if cells is None:
            return values
        out = np.zeros((values.shape[0], int(np.prod(eng.grid.shape))))
        out[:, np.asarray(asnumpy(cells))] = values
        return out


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
    adjoint as the flux and keep the :class:`SNAdjoint`, the angular weight of
    every projection (``shape`` of the result)."""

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
        weight = None
        if adjoint:
            weight = self.family.angular_adjoint(eng, phi, result.k_eff)
            self.state = phi
        else:
            self.state = self.family.eigen_shape(eng, phi, result.k_eff, self.prob)
        sweeps = getattr(result, "n_sweeps", None)
        return SimpleNamespace(flux=phi, k_eff=result.k_eff, converged=result.converged,
                               outer_iterations=getattr(result, "outer_iterations", 0),
                               inner_iterations=int(sweeps or 0), sweeps=sweeps,
                               solve_seconds=getattr(result, "solve_seconds", 0.0),
                               device=self.family.transient.device,
                               flux_numpy=np.asarray(asnumpy(phi)), sn=result,
                               shape=weight)


class SNShapeFamily:
    """The S_N family of the quasi-static driver, bound to an S_N transient
    solver (:class:`~garnet.transient.TransientSNSolver`, Cartesian or
    triangular engine).

    The projection weight is the angular adjoint psi+ (since 2026-12-28; the
    scalar adjoint phi+ before), in rho, Lambda and beta alike:

    * isotropic sources (fission, delayed emission) see its integral phi+;
    * the time term is <<psi+, psi / v>>;
    * the loss is <<psi+, L psi>>, where L psi of the shape is its isotropic
      emission, minus (1/v) dpsi/dt per ordinate at the end of a march,
      carried to another operator by the local terms only (Sigma_t and
      scattering differences, P_L moments included: the streaming does not
      depend on the materials).

    One weight in all three keeps the projection exactly consistent with the
    march, which the shape_dt == dt identity tests: an angular Lambda with a
    scalar-weighted rho misses it by 2e-3 to 3e-3. The reversed sweeps are the
    discrete transpose of the forward ones, so the error of rho is second
    order in the shape error for every material change; the scalar weight had
    that for changes of isotropic sources only, not of Sigma_t.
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
            raise Unsupported("S_N quasi-static shapes have no thermal feedback yet")
        return _SNShapeSolver(self, ctx, spec)

    # ---- shapes -------------------------------------------------------------------
    def _sigma_t(self, eng, grid):
        """The engine's total cross section per group, without a time shift."""
        st = [self.transient.xp.asarray(eng.st[g]).reshape(grid) for g in range(eng.G)]
        shift = getattr(eng, "sigma_t_shift", None)
        return st if shift is None else [st[g] - float(shift[g]) for g in range(eng.G)]

    def _fields_of(self, eng, grid):
        xp, G = self.transient.xp, eng.G

        def f(a):
            return xp.asarray(a).reshape(grid)
        return dict(st=self._sigma_t(eng, grid), ss=[f(eng.ss_self[g]) for g in range(G)],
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
        """The shape of an eigen solve; its loss is chi F phi / k."""
        xp, grid = self.transient.xp, phi.shape[1:]
        loss = xp.stack([emission.reshape(grid)
                         for emission, _ in _isotropic_sources(xp, eng, phi, k)])
        return SNShape(phi, eigen_psi(xp, eng, phi, k), loss, prob)

    def angular_adjoint(self, eng, phi, k):
        """The :class:`SNAdjoint` of an eigen solve of the adjoint engine. Its
        scalar flux is the integral of psi+ itself, so that isotropic fields
        are weighted alike in every term."""
        xp = self.transient.xp
        reverse = xp.asarray(reversed_ordinates(eng))
        psi = [p[reverse] for p in eigen_psi(xp, eng, phi, k)]
        return SNAdjoint(xp.stack([_angular_integral(xp, eng, p).reshape(phi.shape[1:])
                                   for p in psi]), psi)

    def _pairing(self, solver, forward, adjoint):
        """The angular products of a shape and an adjoint (kept on the shape)."""
        if forward.paired is None or forward.paired[0] is not adjoint:
            eng = self.engine(forward.op) if getattr(solver.eng, "_corner", False) else solver.eng
            forward.paired = (adjoint, SNPairing(self.transient.xp, eng, forward, adjoint))
        return forward.paired[1]

    def _emission_weight(self, solver, forward, adjoint):
        """The adjoint seen by an emission with the production shape of
        ``forward`` under ``solver``'s cross sections, (G, *grid)."""
        corners = self._pairing(solver, forward, adjoint).corners
        if corners is None:
            return adjoint.phi
        return emission_weight(solver.xp, solver.eng, solver.eng.nsf, *corners, adjoint.phi)

    @staticmethod
    def forward_shape(solver, result):
        return solver.state

    @staticmethod
    def adjoint_shape(solver, result):
        return result.shape

    @staticmethod
    def scalar(solver, shape):
        return shape.phi

    @staticmethod
    def emission_weight_moves(solver):
        """Whether the adjoint seen by an emission depends on the shape."""
        return bool(getattr(solver.eng, "_corner", False))

    def source_importance(self, solver, adjoint, forward=None):
        """The adjoint seen by the emission of ``forward`` (None: its scalar
        flux, which it is unless sources vary over a cell's corners)."""
        return (adjoint.phi if forward is None
                else self._emission_weight(solver, forward, adjoint))

    def time_importance(self, solver, forward, adjoint, kinetics):
        from .quasistatic import _mapped_kinetics
        xp = solver.xp
        inv_velocity, _ = _mapped_kinetics(solver, kinetics)
        product = self._pairing(solver, forward, adjoint).product
        value = float(sum(xp.sum(inv_velocity[g] * product[g].reshape(solver.grid.shape))
                          for g in range(solver.n_groups)))
        if not np.isfinite(value) or value <= 0.0:
            raise ValueError("forward/adjoint shapes have non-positive time importance")
        return value

    def loss_importance(self, solver, forward, adjoint):
        """<<psi+, L_t psi>>: the shape's loss carried to ``solver``'s operator
        by the local terms (the streaming is the same). The scalar products
        first, then what the angular dependence adds to them."""
        xp, grid = solver.xp, solver.grid.shape
        pairing = self._pairing(solver, forward, adjoint)
        loss, extra = forward.loss, -pairing.rate_excess
        if tuple(id(a) for a in forward.op) != tuple(id(a) for a in solver.prob):
            old = self.engine(forward.op)
            loss = (loss + self._local_loss(solver.eng, forward.phi, grid)
                    - self._local_loss(old, forward.phi, grid))
            new_st, old_st = self._sigma_t(solver.eng, (-1,)), self._sigma_t(old, (-1,))
            for g in range(solver.n_groups):
                extra += float(xp.sum((new_st[g] - old_st[g]) * pairing.excess[g]))
            if pairing.corners is not None:
                extra -= self._corner_scattering_change(xp, solver.eng, old, forward, pairing)
            if pairing.moments is not None:
                extra -= self._moment_scattering_change(solver.eng, old, *pairing.moments)
        weight = adjoint.phi if pairing.corners is None else pairing.weight.reshape(loss.shape)
        return float(xp.sum(weight * loss)) + extra

    @staticmethod
    def _corner_scattering_change(xp, new, old, forward, pairing):
        """<<psi+, (S_new - S_old) psi>> of the isotropic scattering, corner by
        corner, less the ``weight`` phi part the caller has taken."""
        def f(a):
            return 0.0 if a is None else xp.asarray(a).reshape(-1)
        cells, total = xp.asarray(new._scb["ac"]), 0.0
        phi_c, plus_c = pairing.corners
        for to in range(new.G):
            for source in range(new.G):
                a, b = ((e.ss_self[to] if source == to else e.scatter[source][to])
                        for e in (new, old))
                if a is b:
                    continue
                change = xp.zeros(pairing.weight.shape[1]) + f(a) - f(b)
                exact = (plus_c[to] * phi_c[source]).mean(axis=1)
                taken = pairing.weight[to] * xp.asarray(forward.phi[source]).reshape(-1)
                total += float(xp.sum(change[cells] * (exact - taken[cells])))
        return total

    @staticmethod
    def _moment_scattering_change(new, old, plus, moments):
        """<<psi+, (S_new - S_old) psi>> of the P_1..P_L scattering sources."""
        total = 0.0
        for to in range(new.G):
            for source in range(new.G):
                for j, l in enumerate(new._mom_l):
                    a, b = new._scat_l[l - 1][source][to], old._scat_l[l - 1][source][to]
                    if a is b:
                        continue
                    change = (0.0 if a is None else a) - (0.0 if b is None else b)
                    pair = plus[to][j] * moments[source][j]
                    total += float(np.sum(change * (pair if pair.ndim == 1
                                                    else pair.mean(axis=1))))
        return total

    def project(self, solver, forward, adjoint, kinetics, k0):
        return _effective_kinetics(
            solver, forward.phi, self._emission_weight(solver, forward, adjoint),
            self.loss_importance(solver, forward, adjoint),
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
        eng = stepper._eng
        F = self._fields_of(eng, grid)
        phi = xp.stack([xp.asarray(p).reshape(grid) for p in stepper._phi])
        S = xp.asarray(stepper._S).reshape(grid)
        C = [xp.asarray(c).reshape(grid) for c in stepper._C_hist[0]]
        # prompt fission + precursor decay (every delayed spectrum, one per
        # family included), in the S_N stepper's own arithmetic
        emission = stepper._step_source().local_emission(S, C, F["chi"], factored=True)
        loss = []
        for g in range(G):
            loss.append(emission[g] - xp.asarray(stepper._rate_end[g]).reshape(grid))
        shape = SNShape(phi, [p.copy() for p in stepper._psi], xp.stack(loss),
                        stepper._eng_prob, stepper._rate_end_psi)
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
        keep_rate_psi = True              # the end shape's loss needs it

        def initialize(self, dt=None):
            s, xp = self.solver, self.xp
            synchronize(xp)
            self._t_start = _time.perf_counter()
            prob = self._problem_spec(0.0)
            eng = s._engine(prob)
            G = self.G = eng.G
            kin = s.kinetics
            self.accel = "none" if s.step_acceleration == "auto" else s.step_acceleration
            if (s.step_acceleration == "auto" and getattr(eng, "_corner", False)
                    and getattr(eng, "T_CMFD_STEP", False)):
                # corner sources: the plain step did not converge in 200 sweeps
                # (W / Fx 244, dt 10 ms); accelerated as SNTransientStepper
                self.accel = "cmfd"
            self.steady, self.k0 = steady, float(k0)
            self._eng, self._eng_prob, self._eng_theta = eng, prob, None
            self._sweeps_done, self._sweeps0 = 0, eng._sweep_count
            self._load_fields()
            layout = np.shape(eng.st[0])
            phi = [xp.asarray(shape.phi[g]).reshape(layout).copy() for g in range(G)]
            psi = [xp.asarray(p).copy() for p in shape.psi]
            S = self._fission_source(phi) / self.k0
            # the rest as SNTransientStepper.initialize, with these precursors
            self.start_scale = self._seed(
                phi, psi, eng.t_state0(), S, dt,
                precursors=[xp.asarray(precursors[i]).reshape(layout)
                            for i in range(kin.n_families)])

    stepper = _Started(transient, **stepper_kwargs)
    stepper.initialize(dt)
    return stepper
