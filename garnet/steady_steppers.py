"""Steady-state solvers as checkpointable pseudo-time steppers, for coupling.

A steady coupled state (neutronics <-> conduction) through preCICE or MOOSE is
run in *pseudo time*: every "step" is one solve of the steady problem with the
partner's latest field. Two ways of driving it reach the same fixed point:

* **tight (implicit)**: one time window, iterated to convergence. Each
  iteration starts from the window checkpoint (``requires_reading_checkpoint``),
  so the solver must be :class:`~garnet.rollback.Checkpointable`;
* **loose (explicit)**: many windows, one solve each, no rollback.

With the same relaxation the two are the same Picard iteration, iterate by
iterate. These classes give the eigenvalue S_N solve and the conduction solve
the :class:`~garnet.rollback.Steppable` protocol, so they plug into the same
:class:`~garnet.coupling_backends.PreciceAdapter` /
:class:`~garnet.coupling_backends.MooseExternalApp` as the S_N transient.

What is checkpointed, and what is not
-------------------------------------
The checkpoint holds the pseudo-time clock, the inputs and the solution
(k, flux / temperature): after a restore the solver is exactly where the window
began. The *starting guess* of the next solve (``warm_start=True``: the latest
solution, whichever iteration produced it) is deliberately NOT rolled back.
In a steady problem the solution does not depend on it (beyond the solve
tolerance), and restoring it would restart every coupling iteration from the
cold initial guess. A transient is different: there the time-step solution
depends on the state at the window start, and
:class:`~garnet.sn_stepper.SNTransientStepper` checkpoints all of it.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable

import numpy as np

from .backend import asnumpy
from .power import power_density
from .rollback import StateCheckpointMixin


@dataclass
class SteadyStepInfo:
    time: float              # pseudo time after the step
    dt: float
    k_eff: float | None      # eigenvalue solves; None for conduction
    iterations: int          # outer (eigen) or linear-solver iterations
    seconds: float


class EigenStepper(StateCheckpointMixin):
    """A k-eigenvalue problem with external inputs, one solve per step --
    S_N, diffusion, SPN / SDPN alike.

    problem_at(inputs) -> (materials, material_map): the cross sections at the
        current inputs (e.g. ``{"temperature": T}``); called at every step.
    make_solver(materials, material_map) -> an eigen solver whose ``solve``
        returns a result with ``k_eff``, ``flux`` (G, *grid.shape),
        ``converged`` and ``outer_iterations`` (e.g. a
        :class:`~garnet.tri_sn.TriSNTransportSolver`, a
        :class:`~garnet.solver.DiffusionEigenSolver` or SPN eigen solver
        factory). Rebuilt every step: the operators copy their coefficients at
        construction.
    total_power, cell_volume, active : the power normalization of
        :func:`garnet.power.power_density` (W/cm^3 output, integrating to
        ``total_power`` over ``cell_volume``).
    warm_start : start each solve from the latest solution (not rolled back;
        see the module docstring) -- through ``state0=solver.state`` when the
        solver keeps a state (diffusion, SPN: the flux moments), else
        ``initial_flux=flux`` (S_N). Only the flux: k starts at its default.
    """

    _STATE_KEYS = ("_t", "_n", "inputs", "_k", "_flux", "_materials", "_material_map",
                   "k_history", "outer_history")

    def __init__(self, problem_at: Callable, make_solver: Callable, *,
                 eigen_kwargs: dict | None = None, total_power: float | None = None,
                 cell_volume=1.0, active=None, warm_start: bool = True):
        self.problem_at, self.make_solver = problem_at, make_solver
        self.eigen_kwargs = dict(eigen_kwargs or {"tol_k": 1e-10, "tol_source": 1e-9})
        self.total_power, self.cell_volume, self.active = total_power, cell_volume, active
        self.warm_start = warm_start
        self.xp = np
        self._t, self._n = 0.0, 0
        self.inputs: dict = {}
        self._k = self._flux = self._materials = self._material_map = None
        self.k_history: list = []
        self.outer_history: list = []
        self._guess = None                       # (keyword, value); not checkpointed
        #: every solve's k, rolled-back iterations included (not checkpointed;
        #: k_history is, so it holds the accepted solves only)
        self.solve_log: list = []

    # ---- Steppable ---------------------------------------------------------------
    @property
    def time(self) -> float:
        return self._t

    @property
    def step_count(self) -> int:
        return self._n

    def set_input(self, name: str, values) -> None:
        self.inputs[name] = np.array(asnumpy(values), dtype=float, copy=True)

    def advance(self, dt: float) -> SteadyStepInfo:
        t0 = time.perf_counter()
        mats, mmap = self.problem_at(self.inputs)
        solver = self.make_solver(mats, mmap)
        kw = dict(self.eigen_kwargs)
        if self.warm_start and self._guess is not None:
            kw[self._guess[0]] = self._guess[1]
        res = solver.solve(**kw)
        if not res.converged:
            raise RuntimeError(f"eigenvalue solve did not converge at pseudo time "
                               f"{self._t + dt:g}: {res}")
        self._k, self._flux = float(res.k_eff), np.asarray(asnumpy(res.flux))
        self._materials, self._material_map = mats, mmap
        if self.warm_start:
            held = getattr(solver, "state", None)
            self._guess = (("state0", [x.copy() for x in held]) if held is not None
                           else ("initial_flux", self._flux))
        self._t += float(dt)
        self._n += 1
        self.k_history.append(self._k)
        self.outer_history.append(int(res.outer_iterations))
        self.solve_log.append(self._k)
        return SteadyStepInfo(self._t, float(dt), self._k, int(res.outer_iterations),
                              time.perf_counter() - t0)

    # ---- outputs -----------------------------------------------------------------
    @property
    def k_eff(self) -> float | None:
        return self._k

    @property
    def flux(self):
        return self._flux

    def power_density(self) -> np.ndarray:
        """W/cm^3 per cell (``total_power`` given) from the last solve's flux
        and the cross sections it was solved with."""
        if self._flux is None:
            raise RuntimeError("no solution yet: advance() first")
        return power_density(self._flux, self._materials, self._material_map,
                             total_power=self.total_power, cell_volume=self.cell_volume,
                             active=self.active)


class ConductionStepper(StateCheckpointMixin):
    """Steady conduction (:class:`~garnet.thermal.ConductionSolver`) with the
    power density as input, one solve per step. ``initial_temperature`` is the
    field written before the first solve (preCICE initial data).
    ``warm_start``: start CG from the latest temperature (not rolled back)."""

    _STATE_KEYS = ("_t", "_n", "inputs", "_T", "iteration_history")

    def __init__(self, solver, initial_temperature, *, rtol: float = 1e-12,
                 warm_start: bool = True):
        self.solver = solver
        self.xp = getattr(solver, "xp", np)
        self.rtol, self.warm_start = rtol, warm_start
        self._t, self._n = 0.0, 0
        self.inputs: dict = {}
        self._T = np.array(asnumpy(initial_temperature), dtype=float, copy=True)
        self.iteration_history: list = []
        self._guess = None

    @property
    def time(self) -> float:
        return self._t

    @property
    def step_count(self) -> int:
        return self._n

    @property
    def temperature(self) -> np.ndarray:
        return self._T

    def set_input(self, name: str, values) -> None:
        self.inputs[name] = np.array(asnumpy(values), dtype=float, copy=True)

    def advance(self, dt: float) -> SteadyStepInfo:
        t0 = time.perf_counter()
        guess = self._guess if self.warm_start else None
        res = self.solver.solve(self.inputs["power"], rtol=self.rtol, t0=guess)
        self._T = np.asarray(asnumpy(res.temperature), dtype=float)
        self._guess = self._T
        self._t += float(dt)
        self._n += 1
        its = int(getattr(res, "iterations", 0) or 0)
        self.iteration_history.append(its)
        return SteadyStepInfo(self._t, float(dt), None, its, time.perf_counter() - t0)


class ConductionTransientStepper(StateCheckpointMixin):
    """Transient conduction (backward Euler, ``rho cp dT/dt``) with the power
    density as input, one step per call. Unlike the steady steppers the step
    starts from the previous temperature, so the temperature IS march state:
    it is checkpointed and rolled back.

    make_solver(dt) -> a :class:`~garnet.thermal.ConductionSolver` built with
    ``time_step=dt`` (cached per width: the capacity term is assembled at
    construction)."""

    _STATE_KEYS = ("_t", "_n", "inputs", "_T", "iteration_history")

    def __init__(self, make_solver: Callable, initial_temperature, *, rtol: float = 1e-12):
        self.make_solver, self.rtol = make_solver, rtol
        self._solvers: dict = {}
        self.xp = np
        self._t, self._n = 0.0, 0
        self.inputs: dict = {}
        self._T = np.array(asnumpy(initial_temperature), dtype=float, copy=True)
        self.iteration_history: list = []

    @property
    def time(self) -> float:
        return self._t

    @property
    def step_count(self) -> int:
        return self._n

    @property
    def temperature(self) -> np.ndarray:
        return self._T

    def set_input(self, name: str, values) -> None:
        self.inputs[name] = np.array(asnumpy(values), dtype=float, copy=True)

    def advance(self, dt: float) -> SteadyStepInfo:
        t0 = time.perf_counter()
        key = float(dt)
        if key not in self._solvers:
            self._solvers[key] = self.make_solver(key)
        res = self._solvers[key].step(self.inputs["power"], self._T, rtol=self.rtol)
        self._T = np.asarray(asnumpy(res.temperature), dtype=float)
        self._t += key
        self._n += 1
        its = int(getattr(res, "iterations", 0) or 0)
        self.iteration_history.append(its)
        return SteadyStepInfo(self._t, key, None, its, time.perf_counter() - t0)


def temperature_field(stepper):
    """Writer for the coupling adapters: the conduction temperature."""
    return stepper.temperature


#: the S_N name it was introduced under
SNEigenStepper = EigenStepper


def power_density_field(stepper: EigenStepper):
    """Writer for the coupling adapters: W/cm^3 from the S_N solve."""
    return stepper.power_density()
