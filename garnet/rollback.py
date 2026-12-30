"""Generic time rollback: checkpoint interface and controller for coupled runs.

A partitioned multiphysics coupling repeats time. Two hosts are planned for
GARNET's transport solvers, and both need the same two operations from the
neutronics side, *save the state at the start of a time window* and *go back
to it*:

* **preCICE, implicit coupling** (``serial-implicit`` / ``parallel-implicit``):
  every time window is iterated to a fixed point between the participants.
  preCICE tells each participant when to write a checkpoint
  (``requires_writing_checkpoint``, first step of a window) and when to read
  it (``requires_reading_checkpoint``, after a non-converged iteration). The
  participant owns its state; preCICE only signals.
* **MOOSE / Cardinal** (GARNET as a MultiApp sub-application next to NekRS):
  fixed-point (Picard) iterations between the parent and its sub-apps, and a
  failed time step that the parent retries with a smaller dt. MOOSE calls
  ``backup()`` at the start of the parent time step and ``restore()`` before
  every repeated fixed-point iteration and after a failed solve; the backup is
  an opaque byte stream it stores itself (``Backup`` / restartable data).

Both reduce to :class:`Checkpointable` -- in-memory snapshots for the fast,
same-process case (preCICE) and byte serialization for the host-stored case
(MOOSE backups, restart files) -- and to :class:`RollbackController`, which
keeps named checkpoints and the *time window* state machine on top of it. The
adapters in :mod:`garnet.coupling_backends` talk to the solver only through
the controller, so a new solver (diffusion, 2D/1D) joins both couplings by
implementing the protocol, and a new host (another coupling library) by
driving the controller.

The S_N transient implements the protocol in
:class:`garnet.sn_stepper.SNTransientStepper`.

Invariant the tests check: advancing, rolling back and advancing again gives
the *bit-identical* state of never having advanced the discarded steps --
for in-memory and for serialized checkpoints, across engine rebuilds,
in-place material updates and multistep (BDF) history.
"""

from __future__ import annotations

import copy
import io
import pickle
import time
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

import numpy as np

from .backend import asnumpy


@runtime_checkable
class Checkpointable(Protocol):
    """What a solver offers a coupling host.

    ``save_state`` returns an opaque snapshot that ``restore_state`` can
    return to any number of times (it must not be consumed or aliased by
    later steps). ``state_to_bytes`` / ``state_from_bytes`` serialize a
    snapshot for hosts that store it themselves."""

    @property
    def time(self) -> float: ...

    def save_state(self) -> Any: ...

    def restore_state(self, snapshot: Any) -> None: ...

    def state_to_bytes(self, snapshot: Any = None) -> bytes: ...

    def state_from_bytes(self, data: bytes) -> Any: ...


@runtime_checkable
class Steppable(Checkpointable, Protocol):
    """A Checkpointable solver that marches in time, one step per call."""

    def advance(self, dt: float) -> Any: ...


@dataclass
class Checkpoint:
    label: str
    time: float
    snapshot: Any


@dataclass
class WindowRecord:
    """One completed time window (the controller's history)."""
    t_start: float
    t_end: float
    iterations: int          # passes over the window (1 = no rollback)
    steps: int               # solver steps in the accepted pass


@dataclass
class RollbackStats:
    saves: int = 0
    restores: int = 0
    save_seconds: float = 0.0
    restore_seconds: float = 0.0
    bytes_exported: int = 0
    windows: list = field(default_factory=list)

    @property
    def rollbacks(self) -> int:
        return self.restores


class RollbackController:
    """Named checkpoints and time windows for a :class:`Steppable` solver.

    Low level -- what the preCICE adapter maps its signals onto::

        ctl.save("window")        # requires_writing_checkpoint
        ctl.restore("window")     # requires_reading_checkpoint
        ctl.discard("window")     # window converged

    Window level -- what a host that iterates windows itself uses::

        ctl.begin_window(dt)      # checkpoint at t0, target t0 + dt
        ctl.advance_window()      # step to t0 + dt (sub-steps of max_step)
        ctl.retry_window()        # back to t0 for the next iteration
        ctl.accept_window()       # done: drop the checkpoint, record it

    Serialized -- what the MOOSE adapter hands to MOOSE::

        data = ctl.export_bytes() # the current state as bytes
        ctl.import_bytes(data)    # and back

    ``max_step``: the solver's own step limit inside a window (sub-cycling);
    None takes the whole window as one step.
    """

    WINDOW = "window"

    def __init__(self, solver: Steppable, *, max_step: float | None = None):
        if not isinstance(solver, Steppable):
            raise TypeError(f"{type(solver).__name__} does not implement "
                            f"garnet.rollback.Steppable")
        self.solver = solver
        self.max_step = max_step
        self._checkpoints: dict[str, Checkpoint] = {}
        self._window: dict | None = None
        self.stats = RollbackStats()

    # ---- named checkpoints ----------------------------------------------------
    def save(self, label: str = WINDOW) -> Checkpoint:
        t0 = time.perf_counter()
        cp = Checkpoint(label, self.solver.time, self.solver.save_state())
        self._checkpoints[label] = cp
        self.stats.saves += 1
        self.stats.save_seconds += time.perf_counter() - t0
        return cp

    def restore(self, label: str = WINDOW) -> Checkpoint:
        if label not in self._checkpoints:
            raise KeyError(f"no checkpoint {label!r} to restore")
        t0 = time.perf_counter()
        cp = self._checkpoints[label]
        self.solver.restore_state(cp.snapshot)
        self.stats.restores += 1
        self.stats.restore_seconds += time.perf_counter() - t0
        return cp

    def discard(self, label: str = WINDOW) -> None:
        self._checkpoints.pop(label, None)

    def has(self, label: str = WINDOW) -> bool:
        return label in self._checkpoints

    # ---- serialized state (host-stored backups) ------------------------------
    def export_bytes(self) -> bytes:
        """The solver's current state as bytes (MOOSE ``backup``)."""
        data = self.solver.state_to_bytes()
        self.stats.bytes_exported += len(data)
        return data

    def import_bytes(self, data: bytes) -> None:
        """Return to a state exported by :meth:`export_bytes` (MOOSE
        ``restore``), possibly by another instance of the same solver set-up
        (a restart)."""
        t0 = time.perf_counter()
        self.solver.restore_state(self.solver.state_from_bytes(data))
        self.stats.restores += 1
        self.stats.restore_seconds += time.perf_counter() - t0

    # ---- time windows -----------------------------------------------------------
    def begin_window(self, dt: float) -> None:
        if self._window is not None:
            raise RuntimeError("a window is already open: accept or abort it first")
        if not dt > 0.0:
            raise ValueError("window width must be positive")
        t0 = self.solver.time
        self.save(self.WINDOW)
        self._window = dict(t_start=t0, t_end=t0 + dt, dt=dt, iterations=0, steps=0)

    def advance_window(self) -> list:
        """Step the solver from the window start to its end (sub-cycled by
        ``max_step``); returns the solver's per-step results."""
        w = self._require_window()
        if abs(self.solver.time - w["t_start"]) > 1e-12 * max(1.0, abs(w["t_end"])):
            raise RuntimeError(
                f"the solver is at t = {self.solver.time!r}, not at the window start "
                f"{w['t_start']!r}: call retry_window() before advancing it again")
        w["iterations"] += 1
        out = []
        for dt in self.substeps(w["dt"]):
            out.append(self.solver.advance(dt))
        w["steps"] = len(out)
        return out

    def substeps(self, width: float) -> list:
        """Step widths covering ``width``: equal steps no wider than
        ``max_step`` (equal, so a constant-width multistep scheme stays on
        its fixed-width path within a window)."""
        if self.max_step is None or width <= self.max_step:
            return [width]
        import math
        n = math.ceil(width / self.max_step * (1.0 - 1e-12))
        return [width / n] * n

    def retry_window(self) -> None:
        """Back to the window start for another coupling iteration."""
        self._require_window()
        self.restore(self.WINDOW)

    def accept_window(self) -> WindowRecord:
        w = self._require_window()
        rec = WindowRecord(w["t_start"], w["t_end"], w["iterations"], w["steps"])
        self.stats.windows.append(rec)
        self.discard(self.WINDOW)
        self._window = None
        return rec

    def abort_window(self) -> None:
        """Back to the window start and close it (a failed window the host
        will retry with another width)."""
        self._require_window()
        self.restore(self.WINDOW)
        self.discard(self.WINDOW)
        self._window = None

    def _require_window(self) -> dict:
        if self._window is None:
            raise RuntimeError("no open window: call begin_window(dt) first")
        return self._window

class StateCheckpointMixin:
    """:class:`Checkpointable` for a solver whose march state is a fixed set
    of attributes, ``_STATE_KEYS``: deep-copied in one call (aliasing inside
    the state survives the copy), restored by a second copy (so one snapshot
    serves any number of retries), serialized with device arrays tagged for
    the way back. The class sets ``xp`` (its array backend)."""

    _STATE_KEYS: tuple = ()

    def save_state(self) -> dict:
        return copy.deepcopy({k: getattr(self, k) for k in self._STATE_KEYS})

    def restore_state(self, snapshot: dict) -> None:
        snap = copy.deepcopy(snapshot)
        for k in self._STATE_KEYS:
            setattr(self, k, snap[k])

    def state_to_bytes(self, snapshot: dict | None = None) -> bytes:
        """The checkpoint as bytes (:func:`checkpoint_to_bytes`). Only load
        bytes you wrote: the format is a pickle."""
        snap = self.save_state() if snapshot is None else snapshot
        return checkpoint_to_bytes(snap, self.checkpoint_fingerprint())

    def state_from_bytes(self, data: bytes) -> dict:
        """A checkpoint back from :meth:`state_to_bytes`, refused if it was
        written by another format or for another problem
        (:func:`checkpoint_from_bytes`)."""
        return checkpoint_from_bytes(data, self.checkpoint_fingerprint(),
                                     getattr(self, "xp", np))

    def checkpoint_fingerprint(self) -> dict:
        """What a restore requires to match (overridden by the steppers):
        here the class and the array backend."""
        return dict(stepper=type(self).__name__, backend=backend_name(getattr(self, "xp", np)))


# ---- serialized checkpoints: a format number and a problem fingerprint ---------------
#: Bumped whenever the content of a checkpoint changes (format 1, 2026-12-10:
#: the steppers' checkpoints carry k0 and the other initialize()-derived state
#: their march uses, so they restore onto a fresh stepper of the same problem
#: initialized from other inputs; format 2, 2026-12-11: the 2D/1D stepper's
#: checkpoint carries the nodal axial closure's state, the diffusion march's
#: the steps marked for a history restart; format 3, 2026-12-30: the S_N
#: steppers' the groups solved by GMRES).
CHECKPOINT_FORMAT = 3


def backend_name(xp) -> str:
    return "cpu" if xp is np else "gpu"


def checkpoint_to_bytes(snapshot, fingerprint: dict) -> bytes:
    """A checkpoint with its header -- the format number, the GARNET version
    and the problem fingerprint (stepper, grid, groups, precursor families,
    time scheme, backend, ...) -- as bytes. Device arrays are tagged so that
    :func:`checkpoint_from_bytes` puts them back on the device."""
    from . import __version__
    payload = dict(format=CHECKPOINT_FORMAT, garnet=__version__,
                   fingerprint=dict(fingerprint), state=to_host(snapshot))
    buf = io.BytesIO()
    pickle.dump(payload, buf, protocol=pickle.HIGHEST_PROTOCOL)
    return buf.getvalue()


def checkpoint_from_bytes(data: bytes, fingerprint: dict, xp):
    """The snapshot of :func:`checkpoint_to_bytes`, refused with a message
    naming the field when the format or any fingerprint field differs (a
    checkpoint of another problem, discretization, scheme or backend would
    otherwise restore silently into the wrong march). What it does not
    check stays the caller's: the same materials and kinetics data, the
    same solver options, the same GARNET version."""
    payload = pickle.loads(data)
    if not isinstance(payload, dict) or "format" not in payload:
        raise ValueError("not a GARNET checkpoint with a header (written before checkpoint "
                         f"format {CHECKPOINT_FORMAT}, 2026-12-10, or not by state_to_bytes)")
    if payload["format"] != CHECKPOINT_FORMAT:
        raise ValueError(f"checkpoint format {payload['format']}, this GARNET reads format "
                         f"{CHECKPOINT_FORMAT} (written by GARNET {payload.get('garnet')})")
    saved, here = payload["fingerprint"], dict(fingerprint)
    for key in sorted(set(saved) | set(here)):
        if saved.get(key) != here.get(key):
            raise ValueError(f"checkpoint of another problem: {key} is {saved.get(key)!r} in "
                             f"the checkpoint, {here.get(key)!r} here")
    return to_backend(payload["state"], xp)


# ---- host <-> backend conversion of nested checkpoint structures -------------------
def _is_device_array(x):
    return type(x).__module__.split(".")[0] == "cupy"


class _DeviceArray:
    """A device array copied to the host for serialization. Tagged so that
    :func:`to_backend` puts it back on the device and leaves the arrays the
    engine itself keeps on the host (e.g. the Cartesian sweep's incoming
    boundary fluxes) as NumPy arrays."""
    __slots__ = ("host",)

    def __init__(self, host):
        self.host = host

    def __getstate__(self):
        return self.host

    def __setstate__(self, host):
        self.host = host


def to_host(obj, memo=None):
    """Deep copy with every CuPy array replaced by a tagged NumPy copy."""
    memo = {} if memo is None else memo
    if id(obj) in memo:
        return memo[id(obj)]
    if _is_device_array(obj):
        out = _DeviceArray(asnumpy(obj))
    elif isinstance(obj, np.ndarray):
        out = obj.copy()
    elif isinstance(obj, dict):
        out = {}
        memo[id(obj)] = out
        for k, v in obj.items():
            out[k] = to_host(v, memo)
        return out
    elif isinstance(obj, list):
        out = []
        memo[id(obj)] = out
        out.extend(to_host(v, memo) for v in obj)
        return out
    elif isinstance(obj, tuple):
        out = tuple(to_host(v, memo) for v in obj)
    elif hasattr(obj, "__dict__") and not isinstance(obj, type):
        out = copy.copy(obj)
        memo[id(obj)] = out
        out.__dict__.update({k: to_host(v, memo) for k, v in vars(obj).items()})
        return out
    else:
        out = obj
    memo[id(obj)] = out
    return out


def to_backend(obj, xp, memo=None):
    """Inverse of :func:`to_host`: tagged arrays go to backend ``xp`` (NumPy
    on a CPU solver), every other array stays where it was saved."""
    memo = {} if memo is None else memo
    if id(obj) in memo:
        return memo[id(obj)]
    if isinstance(obj, _DeviceArray):
        out = xp.asarray(obj.host)
    elif isinstance(obj, np.ndarray):
        out = obj
    elif isinstance(obj, dict):
        out = {}
        memo[id(obj)] = out
        for k, v in obj.items():
            out[k] = to_backend(v, xp, memo)
        return out
    elif isinstance(obj, list):
        out = []
        memo[id(obj)] = out
        out.extend(to_backend(v, xp, memo) for v in obj)
        return out
    elif isinstance(obj, tuple):
        out = tuple(to_backend(v, xp, memo) for v in obj)
    elif hasattr(obj, "__dict__") and not isinstance(obj, type):
        out = copy.copy(obj)
        memo[id(obj)] = out
        out.__dict__.update({k: to_backend(v, xp, memo) for k, v in vars(obj).items()})
        return out
    else:
        out = obj
    memo[id(obj)] = out
    return out
