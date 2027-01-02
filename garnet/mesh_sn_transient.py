"""S_N transients on unstructured meshes: the ``t_*`` engine of
:class:`~garnet.transient.TransientSNSolver` for
:class:`~garnet.mesh_sn.MeshSNTransportSolver`, and its driver.

The shared stepper sums its fields plainly (power, whole-core balance), which
is a volume integral on equal cells only. Here every field it carries is the
*content* of a source point (a cell for step, a corner for SCB): density times
volume over the mean cell volume. Everything the stepper does with a field is
linear point by point, so its sums are the volume integrals, and fission source
and precursors are kept corner by corner, as the steady solver has the source.
Results are cell densities again (:class:`MeshSNStepper`).
"""

from __future__ import annotations

import copy
import dataclasses

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import LinearOperator, gmres, splu

from .backend import asnumpy
from .mesh_sn import MeshSNTransportSolver
from .sn_stepper import SNTransientStepper
from .transient import TransientSNSolver


class MeshSNEngine:
    """The steady solver (:attr:`steady`), and with the collision shift of the
    time step its copy :attr:`march`, behind the transient driver's calls."""

    T_SHIFT_AT_CONSTRUCTION = False
    T_CMFD_STEP = True
    T_CMFD_CORRECTION = 5.0
    cmfd_coarsening = 2              # the driver then takes t_cmfd_coarse
    sigma_t_shift = None

    def __init__(self, steady):
        if steady.adjoint:
            raise ValueError("a transient needs a forward solver")
        if steady.tri_engine_scb:
            raise ValueError("tri_engine_scb is a steady comparison form, not a transient one")
        self.xp, self.G, self.march, self.theta = steady.xp, steady.G, None, None
        self.mean = float(steady.grid.cell_volume.mean())
        self.part = steady.point_volume / self.mean            # density -> content
        self.home, self._counted = steady.home, 0
        self.t_cmfd_reject = None
        self._take(steady)

    def _take(self, steady):
        G, home = self.G, steady.home
        self.steady = steady
        self.st, self.ss_self, self.nsf, self.chi = (
            [np.asarray(field[g]).reshape(-1)[home] for g in range(G)]
            for field in (steady.st, steady.ss_self, steady.nsf, steady.chi))
        self.scatter = [[None if s is None else s.reshape(-1)[home] for s in row]
                        for row in steady.scatter]

    @property
    def _sweep_count(self):
        return (self._counted + self.steady._sweep_count
                + (self.march._sweep_count if self.march else 0))

    def with_materials(self, materials, cells, mix_material=None, mix_weight=None):
        """A new engine on the same mesh, ordinates and sweep order."""
        return type(self)(self.steady.with_materials(materials, cells, mix_material, mix_weight))

    def density(self, content):
        return asnumpy(content).reshape(-1) / self.part

    def to_cells(self, content):
        """Cell densities of a content field."""
        return np.bincount(self.home, weights=asnumpy(content).reshape(-1),
                           minlength=self.steady.N) * self.mean / self.steady.grid.cell_volume

    # ---- the driver's calls ------------------------------------------------
    def solve(self, **kw):
        return self._start(self.steady.solve(**kw), self.steady)

    def t_adopt_steady(self, initial):
        given, raw = SNTransientStepper._adopt_steady(self.steady, initial)
        self.steady._incoming = [x.copy() for x in given._incoming]
        return self._start(raw, given)

    def _start(self, result, solver):
        out = copy.copy(result)
        out.cells, out.flux = result, solver.point_flux * self.part
        return out

    def t_setup(self, theta):
        self.theta = [float(t) for t in theta]
        if self.march is not None:
            self._counted += self.march._sweep_count
        self.march = self.steady.shifted(self.theta)

    def t_can_update(self):
        return True

    def t_update_materials(self, materials, cells, mix_material=None, mix_weight=None):
        self._counted += self.steady._sweep_count
        self._take(self.steady.with_materials(materials, cells, mix_material, mix_weight))
        if self.theta is not None:
            self.t_setup(self.theta)

    def t_state0(self):
        """The reflective faces' incoming flux per group."""
        return [x.copy() for x in self.steady._incoming]

    def t_scale(self, state, factor):
        for g in range(self.G):
            state[g] = state[g] * factor

    def t_prolong(self, state, phi_old, phi_new):
        s = self.steady
        wall = s.bd_a[s._ref_link]
        if wall.size:
            for g in range(self.G):
                state[g] = state[g] * (asnumpy(phi_new[g])[wall] / asnumpy(phi_old[g])[wall])

    def t_cell_to_psi(self, field):
        return self.steady.angular_layout(field)[None]

    def _angular(self, g, psi_old):
        """The time source per ordinate and unknown, integrated."""
        return self.theta[g] * self.mean * psi_old

    def t_seed_psi(self, g, src, state):
        s, q = self.steady, self.density(src)
        for _ in range(200):
            _, new, psi = s._sweep(g, q, state, keep_psi=True)
            done = (not new.size
                    or np.max(np.abs(new - state)) < 1e-12 * max(1.0, np.max(np.abs(new))))
            state = new
            if done:
                break
        return psi * s.angular_volume() / self.mean, state

    #: group solves of a step: to 0.03 of the last change (0.1 misled the stopping test; 1e-3 until
    #: 2027-01-02: twice the sweeps for the same number of iterations)
    T_INNER_ACCURACY = (1e-6, 0.03, 1e-4)

    def t_mix_weights(self):
        """Weights of the mixing's inner products for fluxes times volumes."""
        return self.xp.asarray(1.0 / self.part)

    def t_solve_group(self, g, qext, psi_old, tol, phi0, state):
        s = self.march
        s._incoming[g] = state
        phi, psi = s._solve_group(g, self.density(qext), self.density(phi0), tol,
                                  angular=self._angular(g, psi_old), keep_psi=True)
        return (self.xp.asarray(phi * self.part), psi * s.angular_volume() / self.mean,
                s._incoming[g])

    def t_cmfd_coarse(self, S, phi, ctx):
        """The step CMFD on the steady solver's CMFD cells: one sweep per group
        for fluxes and currents, then the coarse multigroup step by GMRES
        (preconditioned by one downscatter pass of the groups' LU). Returns
        (fission source, flux) or None, with the reason in ``t_cmfd_reject``."""
        s, G, k0 = self.march, self.G, float(ctx["k0"])
        phi = [self.density(p) for p in phi]
        S = self.density(S)
        weight = [np.asarray(w, float) * np.ones(S.size) for w in ctx["w_fis_h"]]
        fixed = [np.asarray(d, float) * np.ones(S.size) for d in ctx["dsrc_h"]]     # content
        swept, currents = [], []
        for g in range(G):
            q = weight[g] * S + fixed[g] / self.part + s._within(g, phi[g])
            for gf in range(G):
                if gf != g and self.scatter[gf][g] is not None:
                    q = q + self.scatter[gf][g] * phi[gf]
            p, _, J, Jb = s._sweep(g, q, ctx["state"][g], currents=True,
                                   angular=self._angular(g, ctx["psi_old"][g]))
            swept.append(p)
            currents.append((J, Jb))
        found = s._positive([s._cell_average(p) for p in swept])
        self.t_cmfd_reject = "undefined"
        if found is None:
            return None
        average, signs = found
        s._finish_currents(average, currents, k0)
        c = s._cmfd_system(average, currents, signs)
        n, volume = c.phi[0].size, c.volume
        block = c.block[self.home]
        made = sum(self.nsf[g] * swept[g] for g in range(G)) * s.point_volume
        total = np.bincount(block, weights=made, minlength=n)
        emit = [volume * np.bincount(block, weights=w * made, minlength=n)
                / np.where(total > 0.0, total, 1.0) / k0 for w in weight]
        rhs = np.concatenate([self.mean * np.bincount(
            block, weights=fixed[g] + float(ctx["theta"][g]) * ctx["phi_old_h"][g],
            minlength=n) for g in range(G)])
        scatter = [[None if x is None else volume * x for x in row] for row in c.scatter]
        self.t_cmfd_reject = "singular"
        try:
            solve = [splu(A).solve for A in c.matrices]
        except RuntimeError:
            return None

        def apply(x):
            x = x.reshape(G, n)
            fission = sum(c.nsf[g] * x[g] for g in range(G))
            out = np.stack([c.matrices[g] @ x[g] - emit[g] * fission for g in range(G)])
            for gf in range(G):
                for g in range(G):
                    if gf != g and scatter[gf][g] is not None:
                        out[g] -= scatter[gf][g] * x[gf]
            return out.ravel()

        def precondition(r):
            r, y = r.reshape(G, n), np.empty((G, n))
            for g in range(G):
                q = r[g].copy()
                for gf in range(g):
                    if scatter[gf][g] is not None:
                        q += scatter[gf][g] * y[gf]
                y[g] = solve[g](q)
            return y.ravel()
        shape = (G * n, G * n)
        # solve for the correction of the swept flux: it shrinks with the
        # step's own convergence, so a fixed relative tolerance is enough and
        # the last steps do not ask for a residual below round-off
        x = np.concatenate(c.phi)
        dx, info = gmres(LinearOperator(shape, matvec=apply, dtype=float), rhs - apply(x),
                         rtol=1e-4, restart=40, maxiter=10,
                         M=LinearOperator(shape, matvec=precondition, dtype=float))
        self.t_cmfd_reject = "stalled"
        if info != 0:
            return None
        x = (x + dx).reshape(G, n)
        self.t_cmfd_reject = "negative"
        if not np.all(np.isfinite(x)) or np.any(x <= 0.0):
            return None
        self.t_cmfd_reject = None
        new = np.stack([swept[g] * (x[g] / c.phi[g])[block] * self.part for g in range(G)])
        return self.xp.asarray(sum(self.nsf[g] * new[g] for g in range(G)) / k0), new


class MeshSNStepper(SNTransientStepper):
    """The S_N stepper with fluxes and precursors handed out per mesh cell."""

    def _cells(self, fields):
        return self.xp.stack([self.xp.asarray(self._eng.to_cells(x)) for x in fields])

    def _on_step_flux(self):
        return list(self._cells(self._phi))

    def result(self):
        out = super().result()
        return dataclasses.replace(out, flux=self._cells(self._phi), steady=self.steady.cells,
                                   precursors=self._cells(self._C_hist[0]))


class TransientMeshSNSolver(TransientSNSolver):
    """:class:`~garnet.transient.TransientSNSolver` on a
    :class:`~garnet.mesh.MeshGrid`, which carries the boundary laws ("vacuum" or
    "reflective"). ``engine_kwargs`` are those of
    :class:`~garnet.mesh_sn.MeshSNTransportSolver`. The mesh, its links and the
    sweep order are built once for all materials."""

    _stepper_cls = MeshSNStepper
    _steady_cls, _mesh_engine_cls = MeshSNTransportSolver, MeshSNEngine

    def __init__(self, grid, problem_at, kinetics, *, device="auto", **kwargs):
        if kwargs.get("precursor_flow") is not None:
            raise ValueError("precursor drift is not available on unstructured meshes")
        super().__init__(grid, problem_at, kinetics, engine_cls=self._mesh_engine_cls, bc=None,
                         device=device, **kwargs)
        self._first = None

    def _engine(self, prob):
        if self._first is None:
            materials, cells, mix_material, mix_weight = prob
            self._first = self._mesh_engine_cls(self._steady_cls(
                self.grid, materials, cells, mix_material=mix_material, mix_weight=mix_weight,
                device=self.device_arg, **self.engine_kwargs))
            return self._first
        return self._first.with_materials(*prob)
