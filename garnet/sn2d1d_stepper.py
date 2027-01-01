"""The 2D/1D transient (plan T6; design in results/time-unify/T6_NOTES.md).

:class:`~garnet.sn_2d1d.TriSN2D1DSolver` and
:class:`~garnet.cart_2d1d.CartSN2D1DSolver` solve planar S_N on all axial
layers at once (one planar solver on the stacked planes) with the axial
leakage as an isotropic source,

    Omega_xy . grad psi + Sigma_t psi = S psi + chi F phi / k - L_z phi.

The transient puts the time term where the 2D/1D closure has it, in the
planar transport equation; the axial law stays the steady leakage operator:

    (1/v) d psi/dt + Omega_xy . grad psi + Sigma_t psi = S psi + Q(t) - L_z phi.

The march is :class:`~garnet.sn_stepper.SNTransientStepper`'s -- every time
scheme, the schedules, events and adaptive BDF of :mod:`garnet.time_march` --
on :class:`_Engine2D1D`, which gives the stacked planar solver the transient
interface the stepper drives. Each group solve takes the axial leakage
IMPLICITLY, as the steady solver's Krylov inner does: flexible GMRES on

    (I - T (Sigma_s,gg - L_z)) phi = T (q + theta psi_old),

T the time-shifted planar sweep (Sigma_t + theta), right-preconditioned by
fine-mesh 3-D diffusion (the shifted planar DSA plus the axial operator). The
whole solve stays on the array backend (NumPy or CuPy). Lagging L_z by a sweep
instead is a Jacobi iteration on the axial coupling and diverges on thin
layers (1.5 cm, the tests).

Axial closures: finite-difference diffusion or SP3, and the nodal (NEM)
closures (``axial_discretization="nodal"``), whose leakage is the FD operator
plus the drift fitted to the nodal currents. In the transient the drift is
refitted once per step, at its start, from the latest flux (the previous
step's, also after an adaptive rejection or a checkpoint restore: the
closure's state is part of the checkpoint), with the
steady nodal source (fission at k0, in-scatter, nodal source moments) and the
effective transverse leakage

    TL = chi F phi / k0 + sum_g' Sigma_s(g' -> g) phi_g' - Sigma_0 phi - L_z phi,

the steady-form residual at the current flux: the radial leakage plus every
transient term (prompt and delayed emission minus chi F phi / k0, the time
terms), which the planar balance of the step folds into one node-average
source; the nodal solve gives it the quadratic intra-node shape of a
transverse leakage. At equilibrium it is the steady radial leakage, so an
unperturbed core stays at P = 1. The drift and the nodal source moments
carry over from the steady solve and from step to step; with the flux of
the last group solves they are the closure's carried state, which
:class:`SN2D1DTransientStepper` checkpoints with the march.

Grids: an extruded :class:`~garnet.tri.TriGrid` (step or SCB, LU or level
engine) or a Cartesian :class:`~garnet.grid.Grid` (diamond difference: on
the GPU the fused one-launch sweep of all planes,
:meth:`~garnet.cart_2d1d.CartesianPlanes._sweep_wavefront_fused`, when
``CartesianPlanes.WAVEFRONT_ENGINE`` resolves to "fused" -- the GPU default
since cs-2 --, else the vectorized wavefront). Isotropic scattering only.
With ``scb_form="corner"`` the group solve above is one on the corner fluxes,
time source, in-scatter and axial leakage by corner; the nodal closure and the
CMFD see their cell means.
The Cartesian planes' reflective radial sides (``radial_bc``, at most one per
axis: a symmetry quarter) carry into the transient: its sweeps are the
planes' staged reflective sweeps with the time source and the angular flux,
and the shifted planar DSA keeps the reflective sides.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from .backend import asnumpy, get_backend, resolve_device
from .capabilities import Unsupported, refuse
from .materials import Kinetics
from .sn_stepper import SNTransientStepper
from .transient import TransientSNSolver, _time_typed
from .tri_sn import TriSNTransportSolver

_PLANAR_DEFAULTS = dict(n_polar=3, n_azi=12, scheme="scb", acceleration="dsa",
                        max_inner=800, engine=None, device="auto", lu_cache="all",
                        cmfd_solver="lu", graphs=True, scattering_order=0,
                        quadrature_check="raise", dsa_rtol=1e-4, dsa_maxiter=100,
                        dsa_solver="auto",
                        sweep="auto", scb_form=None)


class _SteadyResult:
    """The 2D/1D eigenpair in the planar engine's stacked cell layout."""

    def __init__(self, result, flux):
        self.k_eff, self.flux, self.converged = result.k_eff, flux, result.converged
        self.raw = result

    def __getattr__(self, name):            # the solver result's other fields
        if name == "raw":
            raise AttributeError(name)
        return getattr(self.raw, name)

    def __repr__(self):
        return f"2D/1D steady: k = {self.k_eff:.8f}, converged {self.converged}"


def _cartesian_sweep(p, g, q, q_ang=None, want_psi=True):
    """Diamond-difference sweep of the Cartesian planes with an optional
    per-ordinate source ``q_ang`` and the angular flux returned, both in the
    sweep's own layout (4 quadrants, M/4 directions, nz planes, nx ny cells in
    swept coordinates): the transient form of ``CartesianPlanes._sweep_planes``
    (vectorized wavefront, NumPy or CuPy). Returns (phi (N,), psi).
    Reflective radial sides (``radial_bc``): the planes' staged sweep
    (:meth:`~garnet.cart_2d1d.CartesianPlanes._sweep_batched_ang`), the same
    layouts."""
    if p.reflective:
        return p._sweep_batched_ang(g, q, q_ang, want_psi)
    xp, nx, ny, nz = p.xp, p.nx, p.ny, p.nz
    p._sweep_count += 1
    Mq = p.M // 4
    src = xp.asarray(q).reshape(nz, nx * ny)
    stg = p._st_dev[g]
    phi_sw = xp.zeros((4, nz, nx * ny))
    psi_sw = xp.empty((4, Mq, nz, nx * ny)) if want_psi else None
    xe = xp.zeros((4, Mq, nz, ny))
    ye = xp.zeros((4, Mq, nz, nx))
    a, b, w = p._aq, p._bq, p._wq
    for isw, jsw, swf, fph in p._diags:
        s = src[:, fph].transpose(1, 0, 2)[:, None]               # (4, 1, nz, nd)
        if q_ang is not None:
            s = s + q_ang[:, :, :, swf]
        t = stg[:, fph].transpose(1, 0, 2)[:, None]
        xin = xe[:, :, :, jsw]
        yin = ye[:, :, :, isw]
        psi = (s + a * xin + b * yin) / (t + a + b)              # (4, Mq, nz, nd)
        xe[:, :, :, jsw] = 2.0 * psi - xin
        ye[:, :, :, isw] = 2.0 * psi - yin
        phi_sw[:, :, swf] = (w * psi).sum(axis=1)
        if want_psi:
            psi_sw[:, :, :, swf] = psi
    from .sn import _QUADS
    phi = xp.zeros((nz, nx, ny))
    pq = phi_sw.reshape(4, nz, nx, ny)
    for qd, (fx, fy) in enumerate(_QUADS):
        phi = phi + pq[qd][:, ::(1 if fx else -1), ::(1 if fy else -1)]
    return phi.reshape(-1), psi_sw


def _cartesian_sweep_fused(p, g, q, q_ang=None, want_psi=True):
    """:func:`_cartesian_sweep` as one launch of the fused wavefront kernel
    (+ the phi sum): psi and ``q_ang`` in the kernel's physical layout
    (M, nz, nx ny), ordinates in quadrature order; a cell field (nz, nx ny)
    is a ``q_ang`` too. Returns (phi (N,), psi or None)."""
    p._sweep_count += 1
    phi, _, psi = p._sweep_wavefront_fused(g, q, q_ang=q_ang, want_psi=want_psi)
    return phi, psi


class _Engine2D1D:
    """The stacked planar S_N solver of a 2D/1D problem with the transient
    interface of :class:`~garnet.sn_stepper.SNTransientStepper` and the axial
    leakage implicit in every group solve. ``sigma_t_shift``: the marching
    engine (the planar Sigma_t shifted by theta = a0 / (v dt) at
    construction)."""

    T_SHIFT_AT_CONSTRUCTION = True
    #: a step CMFD (:meth:`t_cmfd_factor`), on every planar engine
    T_CMFD_STEP = True
    #: ... whose last correction must be below this times tol_step
    T_CMFD_CORRECTION = 5.0
    #: the steady solve keeps its CMFD with precursor drift (the drift rides
    #: in the CMFD's fission spectrum, TriSN2D1DSolver.solve)
    T_DRIFT_IN_ACCELERATION = True
    #: moving fuel: F -> per-group extra emission, set by the stepper for the
    #: t = 0 eigenproblem (stacked layout)
    delayed_drift = None

    def __init__(self, transient, prob, sigma_t_shift=None):
        from .cart_2d1d import CartSN2D1DSolver
        from .sn_2d1d import TriSN2D1DSolver
        mats, mmap, mix, weight = prob
        self.transient = transient
        self.cartesian = transient.cartesian
        cls = CartSN2D1DSolver if self.cartesian else TriSN2D1DSolver
        kw = dict(transient.solver_kwargs)
        self.s2d = s2d = cls(transient.grid, mats, mmap, mix_material=mix, mix_weight=weight,
                             **kw)
        self.G = s2d.G
        self.base = s2d.planar
        if sigma_t_shift is None:
            self.planar = s2d.planar
            self.sigma_t_shift = None
        else:
            shift = np.asarray(sigma_t_shift, float).reshape(-1)
            self.sigma_t_shift = shift
            if self.cartesian:
                import copy
                p = copy.copy(s2d.planar)          # same planes, Sigma_t + theta
                p.st = s2d.planar.st + shift[:, None, None, None]
                p._st_dev = [p.xp.asarray(p.st[g].reshape(p.nz, p.nx * p.ny))
                             for g in range(self.G)]
                self.planar = p
            else:
                planar_kw = {k: kw.get(k, v) for k, v in _PLANAR_DEFAULTS.items()}
                footprint = np.broadcast_to(s2d.footprint[..., None], transient.grid.shape)
                s_active = s2d._stack(footprint, False)
                s_map = s2d._stack(np.asarray(mmap).reshape(transient.grid.shape), 0)
                s_mix = s_weight = None
                if mix is not None:
                    s_mix = s2d._stack(np.asarray(mix).reshape(transient.grid.shape), -1)
                    s_weight = s2d._stack(np.asarray(weight, float).reshape(
                        transient.grid.shape), 0.0)
                self.planar = s2d._make_planar(mats, s_map, s_active, s_mix, s_weight,
                                               dict(planar_kw, sigma_t_shift=shift))
        p = self.planar
        if getattr(p, "_aniso", False):
            refuse(transient.grid, "sn-2d1d", "anisotropic_transient",
                   otherwise="the 2D/1D transient takes isotropic scattering only")
        self.xp = p.xp if p.engine == "levels" else np
        self.levels = p.engine == "levels" and not self.cartesian
        # the corner form of SCB: sources and axial leakage by corner, the
        # corner fluxes in the stepper's state (TriSNTransportSolver.t_state0)
        self.corner = getattr(p, "_corner", False)
        # Cartesian: the fused one-launch sweep (cs-2) or the batched
        # wavefront, fixed here for the engine's life: the angular flux the
        # stepper carries is in that sweep's layout (physical (M, nz, nx ny)
        # or swept (4, M/4, nz, nx ny))
        self.fused_sweep = (self.cartesian
                            and s2d.planar._wavefront_engine() == "fused")
        # the stepper's fields: the UNSHIFTED cross sections (the stepper
        # subtracts sigma_t_shift where it needs the true total)
        b = self.base
        self.st = b.st if sigma_t_shift is None else p.st
        self.ss_self, self.nsf, self.chi, self.scatter = b.ss_self, b.nsf, b.chi, b.scatter
        self.layout = np.shape(b.st[0])
        if transient._index is None:                  # stacked -> grid cell order
            transient._index = np.asarray(s2d._index).ravel()
        self._dsa = [None] * self.G
        self.N, self._act_flat = p.N, np.asarray(p._act_flat).ravel()
        self.cmfd_two_level = self._two_level_block(transient.cmfd_two_level)
        self._cmfd_ops = None
        self._step_marker = None
        self.inner_products = 0
        state = transient._nodal_state
        if s2d.axial_nodal is not None and state is not None:
            s2d._drift_cur = list(state["drift"])
            s2d.axial_nodal.moments[...] = s2d.axial_nodal.xp.asarray(state["moments"])
        self._phi_now = None if state is None else state.get("phi")
        #: the flux amplitude (:meth:`_amplitude`) the nodal source moments
        #: belong to
        self._moment_norm = None if state is None else state.get("norm")

    @property
    def _sweep_count(self):
        return self.planar._sweep_count

    # ---- the planar transient sweep, per engine ------------------------------------
    def _time_source(self, g, psi_old):
        """Prepare the per-ordinate time source theta psi_old of group g."""
        theta = float(self.sigma_t_shift[g])
        if self.levels:
            self.planar._t_time_source(g, psi_old)
            return None
        return theta * psi_old

    def _sweep(self, g, src, q_ang, with_time, planar=None, want_psi=False):
        """One planar sweep of the isotropic source ``src`` (backend (N,)),
        with the prepared time source when ``with_time``. Returns (phi, psi)."""
        p = self.planar if planar is None else planar
        if self.cartesian:
            sweep = _cartesian_sweep_fused if self.fused_sweep else _cartesian_sweep
            return sweep(p, g, src, q_ang if with_time else None, want_psi)
        if self.levels:
            phi, psi = p._t_sweep(g, src, None, time_source=with_time)
            return phi.copy(), (psi.copy() if want_psi else None)
        phi, psi = p._sweep_ang(g, np.asarray(src), q_ang if with_time else None)
        return phi, psi

    def _dsa3d(self, g):
        """3-D diffusion DSA of the coupled step operator: the shifted planar
        DSA (Sigma_t + theta) plus the axial leakage operator (FD, no drift)."""
        if self._dsa[g] is None:
            p = self.planar
            if p.acceleration not in ("dsa", "dsa-gmres"):
                self._dsa[g] = False
            else:
                F = p._dsa_matrix(g) + self.s2d._axial_matrix(g)
                self._dsa[g] = p._make_diff_solver(F.tocsr(), symmetric=True, three_d=True)
        return self._dsa[g] or None

    # ---- the step CMFD ------------------------------------------------------------
    def _two_level_block(self, b):
        """The rhombus (cell) block of the two-grid step CMFD, 0: group LUs."""
        if b != "auto":
            return int(b)
        from ._coarse_cmfd import auto_block
        cols = self.s2d._cols
        b = auto_block(cols.size, lambda b: self.G * cols.shape[1] * np.unique(
            self.s2d._coarse_aggregation(b)).size, otherwise_largest=True)
        return b if b > 1 else 0

    def _cmfd_aggregation(self, b):
        """Blocks of b x b rhombi (cells) of each layer apart, for the
        two-grid cycle (the layout of the triangular engine's)."""
        cols = self.s2d._cols
        column = np.unique(self.s2d._coarse_aggregation(b), return_inverse=True)[1].ravel()
        nz = cols.shape[1]
        agg = np.full(self.N, -1)
        agg[cols] = column[:, None] * nz + np.arange(nz)
        NC = (int(column.max()) + 1) * nz
        return dict(agg=agg, NC=NC, count=np.bincount(agg[cols.ravel()],
                                                      minlength=NC).astype(float))

    t_cmfd_two_level_solve = TriSNTransportSolver.t_cmfd_two_level_solve

    def t_cmfd_factor(self, g, src, psi_old, state):
        """The step's coarse operator of group g on the transport cells: one
        planar transient sweep of the isotropic source ``src`` (minus the
        axial leakage included: :meth:`t_local_source`) and the time source
        gives the radial face currents; the matrix is the steady 2D/1D CMFD's
        (radial faces drift-corrected to them, the axial operator with the
        drift this step's group solves use), with Sigma_t + theta. At the
        step's solution it holds for the transport flux, so the CMFD changes
        the number of sweeps only. None (the step goes on without it):
        undefined radial drift or a singular matrix."""
        from scipy.sparse.linalg import factorized
        from ._cmfd_2d1d import StackedCMFD
        from ._coarse_cmfd import CoarseGroupFactor
        p, s2d, xp = self.planar, self.s2d, self.xp
        q = xp.asarray(src, dtype=float).reshape(-1)
        q_ang = self._time_source(g, psi_old)
        if self.cartesian:
            phi, J = p.sweep_currents_ang(g, q, q_ang)
        else:
            if self.corner:
                p._corner_bind(state)
                phi, psi = p._t_corner_sweep(g, q, psi_old, state,
                                             other=self._corner_leakage(g, state["phi"][g]))
            else:
                phi, psi = self._sweep(g, q, q_ang, True, want_psi=True)
            J = (p._currents_from_psi_dev(psi.reshape(-1)) if self.levels
                 else p._currents_from_psi(g, psi.reshape(-1)))
        phi = asnumpy(phi).reshape(-1)
        if self._cmfd_ops is None:
            shim = SimpleNamespace(xp=np, G=self.G, N=self.N, _act_flat=self._act_flat,
                                   st=p.st, ss_self=p.ss_self)
            none = [np.zeros(0)] * self.G                # assembly only, no eigensolve
            self._cmfd_ops = StackedCMFD(
                shim, [s2d._axial_matrix(h) for h in range(self.G)], none, none,
                [[None] * self.G for _ in range(self.G)], families=list(s2d._face_families()))
        ops = self._cmfd_ops
        drift = (s2d._drift_cur[g] if s2d.axial_nodal is not None else s2d._axial_drift(g, phi))
        A = ops.matrix(g, phi, [asnumpy(j) for j in J],
                       axial=None if drift is None else s2d._axial_matrix(g, drift).data)
        if ops._undefined[g]:
            return None
        if self.cmfd_two_level > 1:
            return CoarseGroupFactor(None, A)
        try:
            return CoarseGroupFactor(factorized(A.tocsc()), A)
        except RuntimeError:                             # "exactly singular"
            return None

    # ---- steady -----------------------------------------------------------------
    def solve(self, **kwargs):
        self.s2d.delayed_drift = self.delayed_drift
        try:
            return self._steady(self.s2d.solve(**kwargs))
        finally:
            self.s2d.delayed_drift = None

    def t_drift_layout(self):
        """The stepper's cell layout for precursor drift: the stacked planes
        and the stacked position of every grid cell."""
        return self.layout, np.asarray(self.transient._index).ravel()

    def t_adopt_steady(self, initial):
        """A converged steady 2D/1D solve (``initial.solver``, ``initial.raw``)
        in place of this engine's own: the same solver class, device, planar
        quadrature and cross sections, axial operators and closure (FD or
        nodal) are checked; its planar engine, drift and nodal state are
        taken over (the steady solver of the transient's own discretization)."""
        given, raw = getattr(initial, "solver", None), getattr(initial, "raw", None)
        if given is None or raw is None:
            raise TypeError("initial_steady must be a steady result with its 2D/1D solver "
                            "(``solver``) and result (``raw``): a model's "
                            "steady('sn-2d1d', keep_solver=True)")
        if not getattr(raw, "converged", False):
            raise ValueError("initial_steady must be a converged steady result")
        mine = self.s2d
        same = (type(given) is type(mine) and given.G == mine.G
                and (given.axial_nodal is None) == (mine.axial_nodal is None)
                and (getattr(given, "axial_sp3", None) is None)
                == (getattr(mine, "axial_sp3", None) is None)
                and getattr(given.planar, "xp", None) is getattr(mine.planar, "xp", None))
        if same:
            p, q = given.planar, mine.planar
            same = getattr(p, "_corner", False) == getattr(q, "_corner", False)
            for name in ("w", "mu", "eta"):
                same = same and np.array_equal(np.asarray(asnumpy(getattr(p, name))),
                                               np.asarray(asnumpy(getattr(q, name))))
            for name in ("st", "ss_self", "nsf", "chi"):
                same = same and all(np.array_equal(np.asarray(asnumpy(x)),
                                                   np.asarray(asnumpy(y)))
                                    for x, y in zip(getattr(p, name), getattr(q, name)))
            same = same and all((given._axial_matrix(g) != mine._axial_matrix(g)).nnz == 0
                                for g in range(mine.G))
        if not same:
            raise ValueError("initial_steady is another 2D/1D discretization or problem: "
                             "its solver, quadrature, cross sections or axial operator "
                             "differ from the transient's at t = 0")
        self.s2d = given
        self.base = self.planar = given.planar
        return self._steady(raw)

    def _steady(self, result):
        flux = [np.asarray(self.s2d.to_stacked(result.flux[g])).reshape(self.layout)
                for g in range(self.G)]
        self.transient._k0 = float(result.k_eff)
        # moving fuel: the steady solve's fission spectrum chi_eff (the
        # drift's emission in it), for the nodal refit; None at rest
        self.transient._chi_refit = getattr(self.s2d, "last_drift_spectrum", None)
        self._phi_now = [f.reshape(-1).copy() for f in flux]
        self._moment_norm = self._amplitude()
        self._save_nodal()
        return _SteadyResult(result, [self.xp.asarray(f) for f in flux])

    # ---- the transient interface (garnet.sn_stepper) ----------------------------
    def t_setup(self, theta):
        if self.levels:
            self.planar.t_setup(theta)

    def t_state0(self):
        return self.planar.t_state0() if self.corner else [None] * self.G

    def _corner_leakage(self, g, phi):
        """Minus the axial leakage of the corner fluxes ``phi`` (None: none yet)."""
        return None if phi is None else self.s2d._corner_couple(g)(phi)

    def t_seed_psi(self, g, src, state):
        """The steady seed: one sweep of the converged steady source, axial
        leakage included, on the unshifted planes."""
        xp = self.xp
        flat = xp.asarray(src, dtype=float).reshape(-1)
        couple = self.s2d._neighbour_coupling(g, xp)
        phi = xp.asarray(self._phi_now[g])
        if self.cartesian:
            sweep = _cartesian_sweep_fused if self.fused_sweep else _cartesian_sweep
            _, psi = sweep(self.base, g, flat + couple(phi), None, True)
            return psi, state
        if self.corner:
            b = self.base
            state["phi"][g] = b._cphi[g].copy()
            return b.steady_psi(g, flat + couple(phi),
                                other=self._corner_leakage(g, b._cphi[g])), state
        psi, state = self.base.t_seed_psi(g, flat + couple(phi), state)
        return psi, state

    def _solve_group_corner(self, g, q, psi_old, rtol, phi0, state):
        """:meth:`t_solve_group` on the corner fluxes: the same Krylov solve,
        DSA on the cell means."""
        from .linalg import fgmres
        p, xp = self.planar, self.xp
        p._corner_bind(state)
        c0, couple, fac = p._cfield(p.ss_self[g]), self.s2d._corner_couple(g), self._dsa3d(g)
        q = p._corner_source(g, q)

        def sweep(src, timed):
            q_time = p._corner_time_source(g, psi_old) if timed else None
            phi, _, psi = p._corner_sweep(g, src, None, q_time)
            return phi, psi

        def apply(x):
            self.inner_products += 1
            return x - sweep(c0 * x + couple(x), False)[0]

        def precond(v):
            if fac is None:
                return v
            return v + p._corner_spread(xp.asarray(fac(p._corner_mean(c0 * v + couple(v)))))
        b = sweep(q, True)[0]
        x0 = state["phi"][g]
        if x0 is None:
            x0 = b if phi0 is None else p._corner_spread(
                xp.asarray(phi0, dtype=float).reshape(-1))
        x, _ = fgmres(apply, b, x0, None, xp, rtol=max(min(rtol, 1e-4) * 1e-2, 1e-14),
                      maxiter=p.max_inner, precond=precond, restart=30, raise_on_fail=False)
        _, psi = sweep(q + c0 * x + couple(x), True)
        state["phi"][g] = x
        return p._corner_mean(x), psi.reshape(p.M, p._scb["K"], p._nco).copy()

    def t_solve_group(self, g, qext, psi_old, rtol, phi0, state):
        """One group's within-step solve, axial leakage implicit (module
        docstring). Returns the scalar flux, the angular flux consistent with
        it (a last sweep at the solution, psi_old of the next step) and the
        state."""
        from .linalg import fgmres
        xp = self.xp
        if (g == 0 and self.s2d.axial_nodal is not None and self._phi_now is not None
                and psi_old is not self._step_marker):
            # once per step (the stepper hands the same psi_old to every sweep
            # of a step): refitting every sweep oscillated and diverged on
            # 6 cm nodes, where the steady solver has a CMFD between refits
            self._step_marker = psi_old
            self._refit_nodal_drift()
        q = xp.asarray(qext, dtype=float).reshape(-1)
        if self.corner:
            x, psi = self._solve_group_corner(g, q, psi_old, rtol, phi0, state)
            return self._keep_flux(g, x), psi, state
        c0 = xp.asarray(self.planar.ss_self[g]).reshape(-1)
        couple = self.s2d._neighbour_coupling(g, xp)
        fac = self._dsa3d(g)
        q_ang = self._time_source(g, psi_old)
        b, _ = self._sweep(g, q, q_ang, True)

        def apply(x):
            self.inner_products += 1
            return x - self._sweep(g, c0 * x + couple(x), q_ang, False)[0]

        def precond(v):
            return v if fac is None else v + fac(c0 * v + couple(v))

        x0 = b if phi0 is None else xp.asarray(phi0, dtype=float).reshape(-1)
        x, _ = fgmres(apply, b, x0, None, xp, rtol=max(min(rtol, 1e-4) * 1e-2, 1e-14),
                      maxiter=self.planar.max_inner, precond=precond, restart=30,
                      raise_on_fail=False)
        q_ang = self._time_source(g, psi_old)            # (the level sweeps reuse a buffer)
        _, psi = self._sweep(g, q + c0 * x + couple(x), q_ang, True, want_psi=True)
        return self._keep_flux(g, x), psi, state

    def _keep_flux(self, g, x):
        """Record the group's new flux for the nodal closure; in the layout."""
        if self._phi_now is None:
            self._phi_now = [None] * self.G
        self._phi_now[g] = asnumpy(x).copy()
        if self.s2d.axial_nodal is not None:
            self.transient._nodal_state["phi"] = list(self._phi_now)
        return x.reshape(self.layout)

    def t_local_source(self, g, phi_g):
        """-L_z phi_g with this engine's axial operator: material-dependent
        (D) and isotropic, so part of the local terms the stepper's startup
        rates and theta re-seed take the jump of across an event."""
        xp = self.xp
        couple = self.s2d._neighbour_coupling(g, xp)
        return couple(xp.asarray(phi_g, dtype=float).reshape(-1)).reshape(self.layout)

    def t_cell_to_psi(self, field):
        """A stacked cell field in the angular-flux layout of the marching
        planes: the triangular planar engine's own map; for the Cartesian
        planes the swept layout (4 quadrants, M/4, nz, nx ny), each quadrant's
        cells in its sweep order; with the fused sweep the physical one: the
        field itself as (nz, nx ny), broadcast over the ordinates."""
        if not self.cartesian:
            return self.planar.t_cell_to_psi(field)
        p, xp = self.planar, self.xp
        if self.fused_sweep:
            return xp.array(field, dtype=float).reshape(p.nz, p.nx * p.ny)
        if getattr(self, "_swept_perm", None) is None:
            perm = np.zeros((4, p.nx * p.ny), dtype=np.int64)
            for _isw, _jsw, swf, fph in p._diags:
                perm[:, asnumpy(swf)] = asnumpy(fph)
            self._swept_perm = xp.asarray(perm)
        f = xp.asarray(field, dtype=float).reshape(p.nz, p.nx * p.ny)
        return xp.stack([f[:, self._swept_perm[q]] for q in range(4)])[:, None]

    def t_source_psi(self, g, iso, state):
        """:meth:`TriSNTransportSolver.t_source_psi`; ``iso`` holds minus the
        axial leakage (:meth:`t_local_source`), in the corner form by corner."""
        if not self.corner:
            return self.t_cell_to_psi(iso)
        return self.planar.t_source_psi(g, iso, state,
                                        other=self._corner_leakage(g, state["phi"][g]))

    def t_scale(self, state, factor):
        """The stepper rescaled the flux (critical normalization, or a sweep's
        whole-core rebalance): the flux copy follows. The nodal source moments
        stay those of the last refit, with its amplitude; the next refit
        rescales them. (Until 2026-12-28 they were multiplied here by every
        sweep's rebalance factor, so the closure depended on the iteration
        path: 7e-4 in power between runs with and without the rebalance, on a
        +9 % step, whatever tol_step.)"""
        if self._phi_now is not None:
            self._phi_now = [None if f is None else f * factor for f in self._phi_now]
        if self.corner:
            self.planar.t_scale(state, factor)
        self._save_nodal()

    def t_prolong(self, state, phi_old, phi_new):
        """The step CMFD changed the cell fluxes: the corner fluxes follow."""
        if self.corner:
            self.planar.t_prolong(state, phi_old, phi_new)

    def t_corner_mix(self, mixer, state, before, change):
        return self.planar.t_corner_mix(mixer, state, before, change)

    def t_corner_source(self, state, S):
        return self.planar.t_corner_source(state, S)

    def t_corner_impose(self, S_corner):
        self.planar.t_corner_impose(S_corner)

    def t_corner_cell(self, S_corner):
        return self.planar.t_corner_cell(S_corner)

    def t_corner_change(self, state, before):
        return self.planar.t_corner_change(state, before)

    def _amplitude(self):
        """Sum of the scalar flux over cells and groups."""
        return float(sum(np.sum(np.asarray(f, float)) for f in self._phi_now))

    def t_can_update(self):
        return False

    # ---- the nodal closure in the transient -------------------------------------
    def _refit_nodal_drift(self):
        """Refit every group's axial drift to the nodal currents of the
        current flux (module docstring): the steady nodal solve with the
        effective transverse leakage TL = steady-form source - Sigma_0 phi -
        L_z phi. Unshifted cross sections (the time terms are in TL)."""
        from .axial_nodal import drift_bands
        s2d, b, G = self.s2d, self.base, self.G
        if any(f is None for f in self._phi_now):
            return
        k0 = self.transient._k0
        # the lagged source moments, brought to the present flux amplitude
        amplitude = self._amplitude()
        if self._moment_norm:
            s2d.axial_nodal.moments[...] = (s2d.axial_nodal.moments
                                            * (amplitude / self._moment_norm))
        self._moment_norm = amplitude
        phi = [np.asarray(f, float).reshape(-1) for f in self._phi_now]
        st = [np.asarray(b.st[g], float).reshape(-1) for g in range(G)]
        ss = [np.asarray(b.ss_self[g], float).reshape(-1) for g in range(G)]
        nsf = [np.asarray(b.nsf[g], float).reshape(-1) for g in range(G)]
        # Moving fuel: the t = 0 solve's chi_eff (TriSN2D1DSolver.solve), in
        # TL and in the nodal solve alike -- at equilibrium the refit is then
        # that solve's nodal problem (with the material chi the drift's
        # emission took TL's quadratic shape instead of the fission source's,
        # and a null transient drifted 7e-3)
        chi_eff = self.transient._chi_refit
        spectrum = b.chi if chi_eff is None else chi_eff
        chi = [np.asarray(spectrum[g], float).reshape(-1) for g in range(G)]
        fission = sum(nsf[g] * phi[g] for g in range(G)) / k0
        leak = s2d.axial_leakage(phi)
        tl = []
        for g in range(G):
            r = chi[g] * fission - (st[g] - ss[g]) * phi[g] - leak[g]
            for gf in range(G):
                sc = b.scatter[gf][g]
                if gf != g and sc is not None:
                    r = r + np.asarray(sc, float).reshape(-1) * phi[gf]
            tl.append(r)
        cols = s2d._cols
        nod = s2d.axial_nodal
        material_chi = nod.chi
        if chi_eff is not None:
            nod.chi = nod.xp.asarray(np.stack([c[cols] for c in chi]))
        try:
            J = asnumpy(nod.currents(np.stack([f[cols] for f in phi]), k0,
                                     np.stack([t[cols] for t in tl]), s2d.nodal_sweeps,
                                     tl_shape=s2d.nodal_transverse))
        finally:
            nod.chi = material_chi
        avg = asnumpy(nod.average)
        Jfd = s2d.axial.currents(avg)
        cond = s2d.axial.face_conductance
        for g in range(G):
            s2d._drift_cur[g] = drift_bands(J[g], Jfd[g], avg[g], s2d.axial.widths,
                                            cond[g] if s2d.axial_drift_positive else None)
        self._save_nodal()

    def _restore_nodal(self, state):
        """Put a checkpoint's closure state (:meth:`_save_nodal`) back into
        this engine. The next step refits the drift from it, as the step
        after the checkpoint did."""
        nod = self.s2d.axial_nodal
        if nod is None or state is None:
            return
        self.s2d._drift_cur = list(state["drift"])
        nod.moments[...] = nod.xp.asarray(state["moments"])
        self._phi_now = None if state.get("phi") is None else list(state["phi"])
        self._moment_norm = state.get("norm")
        self._step_marker = None

    def _save_nodal(self):
        nod = self.s2d.axial_nodal
        if nod is None:
            return
        self.transient._nodal_state = dict(
            drift=list(self.s2d._drift_cur), moments=np.array(asnumpy(nod.moments)),
            norm=self._moment_norm,
            phi=None if self._phi_now is None else list(self._phi_now))


class SN2D1DTransientStepper(SNTransientStepper):
    """:class:`~garnet.sn_stepper.SNTransientStepper` on a
    :class:`TransientSN2D1DSolver`, whose march runs in the stacked-plane
    layout of the 2D/1D engine (triangular stacking with gap rows). The
    public fields are in the grid layout instead, as ``transient()`` returns
    them: :attr:`flux`, :meth:`fission_rate_density` and :meth:`result`. A
    coupling map (``CellFieldMap``) indexes the grid's cells, so the stacked
    layout would be refused (triangular: another size) or, worse, read in
    another cell order (Cartesian). The checkpoint stays in the engine
    layout (it is restored into the same stepper type).

    The checkpoint also holds the nodal axial closure's carried state
    (``_nodal``: the drift, the nodal source moments and the flux of the last
    group solves; None with a finite-difference closure). It lives on the
    solver and its engine, not in the stepper's own march arrays, and every
    step's drift refit starts from it: without it a restore after discarded
    steps, or onto a fresh stepper, refitted from the other march's closure
    (power off by 2e-4 to 7e-3 on the first steps after the restore)."""

    _MARCH_KEYS = SNTransientStepper._MARCH_KEYS + ("_nodal",)

    @property
    def _nodal(self):
        return self.solver._nodal_state

    @_nodal.setter
    def _nodal(self, state):
        # restore_state: back on the solver (an engine built later loads it
        # in its constructor) and into the live engine
        self.solver._nodal_state = state
        engine = getattr(self, "_eng", None)
        if engine is not None:
            engine._restore_nodal(state)

    @property
    def flux(self):
        """Scalar flux per group, grid layout (backend arrays)."""
        return list(self.solver.to_grid(self._phi))

    def fission_rate_density(self):
        """sum_g nu Sigma_f,g phi_g / k0 per cell, grid layout (its sum is
        :attr:`power`)."""
        return self.solver.to_grid([self._S])[0]

    def _drift_field_shape(self, grid):
        # the stacked planes: set once the engine exists (t_drift_layout)
        return None

    def _on_step_flux(self):
        # copies in the stacked-plane layout: the solver's on_step wrapper
        # maps them to the grid layout (TransientSN2D1DSolver.to_grid); a
        # callable set on solver.on_step directly gets them as they are
        return [p.copy() for p in self._phi]

    def _after_restore(self):
        # the 2D/1D engine reads k0 from its transient (the nodal axial
        # currents): the restored one, not the replacement's own
        super()._after_restore()
        self.solver._k0 = float(self.k0)

    def result(self):
        result = super().result()
        result.flux = self.solver.to_grid(result.flux)
        result.precursors = self.solver.to_grid(result.precursors)
        return result


class TransientSN2D1DSolver:
    """Time-dependent 2D/1D transport -- planar S_N, axial diffusion, SP3 or
    a nodal closure -- on an extruded :class:`~garnet.tri.TriGrid` or a
    Cartesian :class:`~garnet.grid.Grid`: the transient counterpart of
    :class:`~garnet.sn_2d1d.TriSN2D1DSolver` /
    :class:`~garnet.cart_2d1d.CartSN2D1DSolver`, whose keywords it takes
    (``n_polar``, ``n_azi``, ``scheme``, ``axial_bc``, ``axial_solver``,
    ``axial_discretization``, ``device``, ...).

    ``problem_at(t)`` returns ``(materials, material_map)``,
    ``(materials, material_map, mix_material, mix_weight)``, the same with a
    fifth entry ``None`` (no bcf) or a :class:`~garnet.ProblemState`; the same
    ``Kinetics`` and ``TransientResult`` as the other transients.

    ``step_acceleration``: "auto" (default; "cmfd", except on steps with
    moving fuel), "cmfd" or "none" -- the within-step fixed point accelerated
    by a CMFD on the transport cells (:meth:`_Engine2D1D.t_cmfd_factor`; since
    2026-12-28, "none" before): the same step, in about a fifth to a third of
    the sweeps. ``cmfd_two_level``: how that coarse system is solved, "auto"
    (group LUs up to 5000 cells, a two-grid cycle above), 0 or a block size,
    as :class:`~garnet.tri_sn.TriSNTransportSolver`'s. ``cmfd_coarsening``
    concerns the steady solve only.
    """

    #: the capability-registry method (garnet.capabilities)
    _capability_method = "sn-2d1d"

    def __init__(self, grid, problem_at, kinetics: Kinetics, *, on_step=None,
                 precursor_flow=None, step_acceleration: str = "auto",
                 cmfd_two_level: int | str = "auto", **solver_kwargs):
        from .grid import Grid
        from .precursor_drift import PrecursorFlow
        from .transient import _require_global_kinetics
        if precursor_flow is not None and not callable(precursor_flow) \
                and not isinstance(precursor_flow, PrecursorFlow):
            raise TypeError("precursor_flow must be a PrecursorFlow or a callable "
                            "t -> PrecursorFlow")
        #: moving fuel (garnet.precursor_drift), on ``grid``
        self.precursor_flow = precursor_flow
        # the march is SNTransientStepper's: one beta per family, chi_delayed
        # shared or per family (as TransientSNSolver)
        _require_global_kinetics(kinetics, "TransientSN2D1DSolver",
                                 per_family_chi_delayed=True, grid=grid, method="sn-2d1d")
        if solver_kwargs.get("scattering_order", 0):
            refuse(grid, "sn-2d1d", "anisotropic_transient",
                   otherwise="the 2D/1D transient takes isotropic scattering only")
        self.grid = grid
        self.cartesian = isinstance(grid, Grid)
        self.problem_at = problem_at
        self.kinetics = kinetics
        self._index = None
        # the stepper hands on_step its stacked-plane flux: give the caller
        # the grid layout, as the result
        self.on_step = (None if on_step is None
                        else lambda t, phi, power: on_step(t, self.to_grid(phi), power))
        self.solver_kwargs = dict(solver_kwargs)
        # float64 only, as TransientSNSolver: refuse another precision (the
        # 2D/1D engine takes no dtype); an explicit float64 is accepted
        dtype = np.dtype(self.solver_kwargs.pop("dtype", np.float64))
        if dtype != np.float64:
            raise Unsupported(f"the 2D/1D transients run in float64 only; dtype={dtype} "
                              "was requested")
        if step_acceleration not in TransientSNSolver.STEP_ACCELERATIONS:
            raise ValueError("step_acceleration must be one of "
                             f"{TransientSNSolver.STEP_ACCELERATIONS}")
        self.step_acceleration = step_acceleration
        self.cmfd_two_level = cmfd_two_level
        self.engine_cls = _Engine2D1D
        # one definite device for the driver and every engine it builds
        self.device_arg = resolve_device(self.solver_kwargs.get("device", "auto"),
                                         cpu_only=self.solver_kwargs.get("engine") == "lu")
        self.solver_kwargs["device"] = self.device_arg
        self.xp = get_backend(self.device_arg)
        self.device = "cpu" if self.xp is np else "gpu"
        self.dtype = np.dtype(np.float64)
        self._cmfd_events = []
        self._nodal_state = None
        self._k0 = None
        self._chi_refit = None

    # the step CMFD's coarse solve, shared with the S_N transient
    _cmfd_step = TransientSNSolver._cmfd_step
    _cmfd_krylov = TransientSNSolver._cmfd_krylov

    @property
    def drift_symmetry_faces(self):
        """The domain faces a precursor flow must not cross
        (:class:`~garnet.precursor_drift.DriftCoupling`): the Cartesian
        planes' reflective radial sides, symmetry planes by construction (at
        most one per axis; a flow through one would be an inlet or outlet
        that the full core does not have). The axial ends are not: a
        reflective z end is also an infinite-layer idealization."""
        if not self.cartesian:
            return ()
        from .cart_2d1d import _radial_reflection
        refl = _radial_reflection(self.solver_kwargs.get("radial_bc", "vacuum"))
        names = {"x0": "x_lo", "x1": "x_hi", "y0": "y_lo", "y1": "y_hi"}
        return tuple(names[side] for side, on in refl.items() if on)

    def to_grid(self, fields):
        """Stacked-plane fields (..., *planar layout) -> the grid layout
        (..., *grid.shape), on the array backend (the gap rows of the
        triangular stacking dropped)."""
        xp = self.xp
        if isinstance(fields, (list, tuple)):
            fields = xp.stack([xp.asarray(f) for f in fields])
        fields = xp.asarray(fields)
        lead = fields.shape[:1]
        flat = fields.reshape(lead + (-1,))
        return flat[:, xp.asarray(self._index)].reshape(lead + tuple(self.grid.shape))

    @staticmethod
    def _problem(spec):
        from .problem_state import normalize_problem
        # 2, 4 or 5 entries (bcf None) or a ProblemState; a non-None bcf is
        # refused (until 2026-12-16 any 5-entry return was)
        return normalize_problem(spec, bcf="none", who="2D/1D").arrays

    def _engine(self, prob, **extra):
        return _Engine2D1D(self, prob, sigma_t_shift=extra.get("sigma_t_shift"))

    def stepper(self, *, tol_step: float = 1e-6, max_sweeps: int = 200, anderson_depth: int = 1,
                steady_kwargs: dict | None = None, time_scheme: str = "backward-euler",
                time_weight: float | None = None, verbose: int = 0, rebalance: bool = True,
                initial_steady=None):
        """A :class:`~garnet.sn_stepper.SNTransientStepper` on this transient.

        Defaults differ from the S_N stepper's: ``rebalance`` (whole-core
        rebalance of every sweep's iterate) on and ``anderson_depth`` 1. The
        step CMFD (``step_acceleration``) does most of the work; the rest of
        this note is about the iteration without it (moving fuel,
        ``step_acceleration="none"``). That is slow near criticality: 116-182 sweeps
        per step on a k0 = 1.002 core (results/time-unify/t6_reference.py,
        24 layers), 120 falling to 12 with these defaults (depth 5 with
        rebalance: 196 to 35; depth 2: 189 to 81, 2026-12-16). A step whose
        Picard updates fall into a 2-cycle switches to Anderson over two
        pairs (``SNTransientStepper.CYCLE_SWEEPS``): small leaky prism cores
        at dt <= 1.25 ms never converged before (200 sweeps), and take 10-11
        sweeps now; the core above and the 4-layer test cores never switch
        and are unchanged bit for bit. A step whose amplitude error flips
        sign every sweep while it contracts (the rebalance overshooting: its
        fixed source, mostly the thermal time source, yields about twice the
        fission of a fast fission neutron; ``SNTransientStepper.
        _relaxed_rebalance``) lowers the rebalance weight
        (``SNTransientStepper.REFLECT_RATIO``): the same prism core at
        1.25-5 ms took 22-200+ sweeps a step (StepNotConverged at tol_step
        1e-7 and below, BDF3 at T/8 at the default) and takes 9-17 now; the
        cores above are unchanged bit for bit (2026-12-16)."""
        self._nodal_state = None
        self._chi_refit = None
        return SN2D1DTransientStepper(
            self, tol_step=tol_step, max_sweeps=max_sweeps, anderson_depth=anderson_depth,
            steady_kwargs=steady_kwargs, time_scheme=time_scheme, time_weight=time_weight,
            verbose=verbose, update_in_place=False, rebalance=rebalance,
            initial_steady=initial_steady)

    @_time_typed(deprecate_loose=True)
    def solve(self, t_end, dt, tol_step: float = 1e-6, max_sweeps: int = 200,
              anderson_depth: int = 1, steady_kwargs: dict | None = None,
              time_scheme: str = "backward-euler", time_weight: float | None = None,
              verbose: int = 0, bdf_restart_times=None, bdf_startup: str = "uniform",
              adaptive_bdf: dict | None = None, rebalance: bool = True,
              initial_steady=None):
        """March from the 2D/1D eigenstate at t = 0 (the schedule, schemes and
        controls of :meth:`garnet.transient.TransientSNSolver.solve`, its
        refusals included: a graded ``bdf_startup`` does not combine with
        ``adaptive_bdf``, whose error control sets the start-up widths)."""
        from .time_march import adaptive_march, march
        stepper = self.stepper(tol_step=tol_step, max_sweeps=max_sweeps,
                               anderson_depth=anderson_depth, steady_kwargs=steady_kwargs,
                               time_scheme=time_scheme, time_weight=time_weight,
                               verbose=verbose, rebalance=rebalance,
                               initial_steady=initial_steady)
        if adaptive_bdf is not None:
            if bdf_startup != "uniform":
                # as the other transients (garnet.transient): refused, not ignored
                from .transient import _refuse_graded_adaptive
                _refuse_graded_adaptive(self)
            result = adaptive_march(stepper, t_end, dt, adaptive_bdf,
                                    restart_times=bdf_restart_times)
        else:
            result = march(stepper, t_end, dt, restart_times=bdf_restart_times,
                           startup=bdf_startup)
        return result               # grid layout: SN2D1DTransientStepper.result
