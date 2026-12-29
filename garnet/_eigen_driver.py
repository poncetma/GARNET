"""The outer iteration of the steady k-eigenvalue solves.

Every method iterates on the fission source,

    source -> transport or diffusion sweep over the groups -> new source, k,

and wraps the same parts around it: a tolerance for the inner solves, a coarse
correction (CMFD), a Wielandt shift, Anderson mixing, a normalization and a
stopping test. :class:`EigenDriver` holds that loop and these parts; an
:class:`EigenEngine` knows the unknowns (scalar fluxes, moments, corners) and
the operators. The driver never sees more than the fission source, so it runs
on the engine's own array backend.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .linalg import mix_source_history

WIELANDT_MODES = ("fixed", "adaptive")
# Adaptive Wielandt shift: FGMRES iterations a shifted solve should cost, the
# smallest offset, its largest multiple of the requested one, and the margin
# over the last change of k.
ADAPTIVE_TARGET_ITERATIONS = 6.0
ADAPTIVE_SHIFT_FLOOR = 1e-4
ADAPTIVE_SHIFT_CEILING = 10.0
ADAPTIVE_DK_MARGIN = 10.0


@dataclass
class InnerTolerance:
    """Tolerance of the inner solves: ``share`` of the last source error, at
    most ``cap`` and at least ``floor``: loose early, tight late. It follows
    the error and not the requested tolerance: tied to a loose tolerance it
    left k stalled and Anderson drifting. ``scale`` tightens it; ``with_k``
    takes the larger of the error and the last change of k."""

    share: float = 0.1
    cap: float = 1e-3
    floor: float = 1e-10
    scale: float = 1.0
    with_k: bool = False

    def __call__(self, error, dk, cap=None):
        cap = self.cap if cap is None else cap
        if self.with_k:
            error = max(error, dk)
        return max(self.scale * min(cap, self.share * error), self.floor)


class SourceAnderson:
    """Anderson mixing of the fission source, with a safeguard.

    The history restarts when the error grows by more than ``GROWTH``: the
    last mix overshot. Restarts that make no progress (the error at a restart
    not at least halved since the previous one) mean that the map is too noisy
    to extrapolate. The first time ``STALLED`` of them pile up, ``tighten`` is
    called (tighter inner solves) and the count starts again; the second time
    the mixing is switched off (``depth`` 1), and plain power iteration
    converges. Going straight to plain power cost IAEA-3D SDP3 (albedo faces,
    inner GMRES errors of about 1.2x every third outer) 877 outers, against 51
    with the tighter inner solves. ``guard``: "full" (all of it), "restart"
    (the restarts only) or None."""

    GROWTH = 1.1
    STALLED = 3

    def __init__(self, depth, xp, weights=None, tighten=None, guard="full"):
        self.depth, self.xp, self.weights, self.tighten = int(depth), xp, weights, tighten
        self.guard = guard
        self.history = []
        self._last_error = 1.0
        self._restart_error, self._stalled = None, 0

    @property
    def active(self):
        return self.depth > 1

    def reset(self):
        """Forget the history: the map has changed."""
        self.history = []

    def _guard(self, error):
        if self.guard is None or error <= self.GROWTH * self._last_error:
            return
        self.history = []
        if self.guard == "restart":
            return
        no_progress = self._restart_error is not None and error > 0.5 * self._restart_error
        self._stalled = self._stalled + 1 if no_progress else 0
        self._restart_error = error
        if self._stalled < self.STALLED:
            return
        if self.tighten is not None:
            self.tighten()
            self.tighten = None
            self._restart_error, self._stalled = None, 0
        else:
            self.depth = 1

    def __call__(self, source, raw, error):
        """The next source, from this outer's input and output (not scaled)."""
        if self.active:
            self._guard(error)
        if self.active:
            self.history.append((source, raw))
            if len(self.history) > self.depth:
                self.history.pop(0)
            raw = mix_source_history(self.history, raw, self.xp, weights=self.weights)
        self._last_error = error
        return raw


class WielandtShift:
    """The shift k_s of the next outer.

    ``"fixed"``: k_s = k + shift, held from the second outer, and set again
    only if k climbs past half the offset (a poor first estimate).
    ``"adaptive"``: k_s = k + delta at every outer, delta steered so that a
    shifted solve costs about ``ADAPTIVE_TARGET_ITERATIONS`` iterations."""

    def __init__(self, shift, mode="fixed", cap=0.1):
        if mode not in WIELANDT_MODES:
            raise ValueError(f"wielandt_mode must be one of {WIELANDT_MODES}")
        shift = float(shift)
        if not (np.isfinite(shift) and shift > 0.0):
            raise ValueError("wielandt_shift must be a positive, finite delta_k")
        self.shift, self.mode, self.cap = shift, mode, cap
        self.k_s = self.delta = self.cost = None

    def next(self, k, dk):
        if self.mode == "fixed":
            if self.k_s is None or k > self.k_s - 0.5 * self.shift:
                self.k_s = k + self.shift
            return self.k_s
        if self.delta is None:
            self.delta = self.shift
        else:
            ratio = max(self.cost, 1) / ADAPTIVE_TARGET_ITERATIONS
            self.delta = min(ADAPTIVE_SHIFT_CEILING * self.shift,
                             max(ADAPTIVE_SHIFT_FLOOR, ADAPTIVE_DK_MARGIN * dk,
                                 self.delta * ratio ** 0.5))
        self.k_s = k + self.delta
        return self.k_s


class StoppingTest:
    """|dk| < tol_k and source error < tol_source, on tight inner solves.

    Without Anderson mixing the error falls by the dominance ratio rho per
    outer, so what is left after a step of size e is about e rho / (1 - rho):
    the step alone overstates the convergence (100x on a 400 cm PWR). Both
    tolerances are then scaled by 1 - rho, rho estimated from the ratio of
    successive three-outer sums of the error; a window that does not contract
    keeps the last estimate. Until there are four outers rho is taken at
    ``RHO_CAP``: a warm start close to the solution otherwise stopped on its
    first small steps (360 cm slab, 2 outers, shape error 23x tol_source; now
    255 outers and 1x). The scaled tolerances never go below ``resolvable``.
    Anderson's error is no geometric sequence: its test is the plain one.

    The inner solves must have been as tight as ``inner_limit``: a loose,
    warm-started one can return without iterating, and then nothing changes.
    ``resolvable=None`` leaves the dominance ratio out; ``min_outers`` are
    done in any case."""

    RHO_CAP = 0.999

    def __init__(self, tol_k, tol_source, resolvable=None, inner_limit=np.inf, min_outers=0):
        self.tol_k, self.tol_source = tol_k, tol_source
        self.resolvable, self.inner_limit = resolvable, inner_limit
        self.min_outers = min_outers
        self._rho = 0.0

    def __call__(self, dk, errors, tol, accelerated):
        tol_k, tol_source = self.tol_k, self.tol_source
        if not accelerated and self.resolvable is not None:
            rho = self.RHO_CAP
            if len(errors) >= 4:
                num, den = sum(errors[-3:]), sum(errors[-4:-1])
                if 0.0 < num < den:
                    self._rho = min(num / den, self.RHO_CAP)
                rho = self._rho
            tol_k = max(tol_k * (1.0 - rho), min(tol_k, self.resolvable))
            tol_source = max(tol_source * (1.0 - rho), min(tol_source, self.resolvable))
        return (dk < tol_k and errors[-1] < tol_source and tol <= self.inner_limit
                and len(errors) > self.min_outers)


class StallGuard:
    """Switches a coarse correction off after ``limit`` accepted outers in a
    row without a new smallest error (5 % smaller). CMFD on optically thick
    diamond-difference cells can cycle (10 x 10 cells of tau = 10, c = 0.9: k
    swinging by 4e-4 for 300 outers, 2026-12-16)."""

    def __init__(self, limit):
        self.limit, self._best, self._count = limit, np.inf, 0

    def __call__(self, error):
        if error < 0.95 * self._best:
            self._best, self._count = error, 0
        else:
            self._count += 1
        return self._count >= self.limit


class EigenEngine:
    """What a method provides to :class:`EigenDriver`."""

    has_coarse = False
    #: integral of 1: the driver scales the sources to mean one. None: it
    #: leaves them as they are (read at every outer)
    measure = None
    #: a condition of the method for stopping, besides the StoppingTest
    settled = True
    #: added to the line of every outer (verbose)
    note = ""

    def integral(self, field):
        raise NotImplementedError

    def sweep(self, source, k, tol):
        """Solve the groups for ``source`` / k; the new fission source, not
        normalized. The fluxes stay in the engine."""
        raise NotImplementedError

    def shifted_sweep(self, source, lam, lam_s, tol):
        """With a :class:`WielandtShift`: solve (M - lam_s F) x = (lam -
        lam_s) source. The new source and the solver iterations it took."""
        raise NotImplementedError

    def coarse(self, k, error):
        """The coarse correction of the swept fluxes: (source, k), or None if
        it is rejected and the swept fluxes stay. ``k`` is the power
        estimate, ``error`` the last outer's (see :func:`coarse_tolerance`)."""
        raise NotImplementedError

    def change(self, factor):
        """The error of this outer, or None for the relative L2 change of the
        normalized source. Called before ``scale(factor)``."""
        return None

    def scale(self, factor):
        """Scale the fluxes, as the driver scales the source."""

    def mix_coarse(self, source, error):
        """The next source after an accepted coarse correction, on the scale
        of ``source``."""
        return source

    def coarse_rejected(self):
        """An outer without accepted correction: another map."""

    def coarse_switched_off(self, outer):
        """The :class:`StallGuard` ended the coarse corrections."""


def coarse_tolerance(error):
    """Tolerance of an iterative coarse eigensolve."""
    return min(1e-4, max(1e-10, 0.01 * error))


@dataclass
class EigenOutcome:
    k: float
    source: object
    converged: bool
    outers: int
    k_history: list = field(default_factory=list)
    errors: list = field(default_factory=list)


class EigenDriver:
    """The loop. ``tolerance``, ``stopping``, ``mixing`` and the optional
    ``shift`` and ``stall`` are the parts above."""

    def __init__(self, engine, xp, *, tolerance, stopping, mixing, shift=None, stall=None,
                 max_outer=2000, verbose=False):
        self.stall = stall
        self.engine, self.xp = engine, xp
        self.tolerance, self.stopping, self.mixing = tolerance, stopping, mixing
        self.shift, self.max_outer, self.verbose = shift, max_outer, verbose

    def _sweep(self, outer, source, total, k, dk, error):
        """One outer without its coarse correction: (raw source, its total, k,
        tolerance used)."""
        engine, shift = self.engine, self.shift
        if shift is None or outer == 1:             # the first outer supplies k
            tol = self.tolerance(error, dk)
            raw = engine.sweep(source, k, tol)
            new_total = engine.integral(raw)
            return raw, new_total, k * float(new_total / total), tol
        if outer == 2:
            self.mixing.reset()                     # another map from here on
        lam, lam_s = 1.0 / k, 1.0 / shift.next(k, dk)
        tol = self.tolerance(error, dk, cap=shift.cap)
        raw, shift.cost = engine.shifted_sweep(source, lam, lam_s, tol)
        if self.verbose:
            print(f"  outer {outer:4d}  shifted solve: k_s = {shift.k_s:.6f}, "
                  f"{shift.cost} FGMRES iterations, rtol {tol:.1e}")
        new_total = engine.integral(raw)
        return raw, new_total, 1.0 / (lam_s + (lam - lam_s) * float(total / new_total)), tol

    def solve(self, source, k) -> EigenOutcome:
        engine, xp = self.engine, self.xp
        total = engine.integral(source)
        if float(total) <= 0:
            raise RuntimeError("initial fission source is zero")
        k, dk, error = float(k), 1.0, 1.0
        k_history, errors, converged, outer = [], [], False, 0
        has_coarse = engine.has_coarse
        for outer in range(1, self.max_outer + 1):
            raw, new_total, k_new, tol = self._sweep(outer, source, total, k, dk, error)
            corrected = None
            if has_coarse:
                last = max(error, dk) if self.tolerance.with_k else error
                corrected = engine.coarse(k_new, last)
                if corrected is not None:
                    raw, k_new = corrected
                    new_total = engine.integral(raw)

            # mean source 1: no drift
            factor = 1.0 if engine.measure is None else engine.measure / new_total
            dk, k = abs(k_new - k), k_new
            error = engine.change(factor)
            if error is None:
                shape = raw / new_total
                change = shape - source / total
                error = float(xp.sqrt(engine.integral(change * change)
                                      / engine.integral(shape ** 2)))
            engine.scale(factor)
            raw = raw * factor
            k_history.append(k)
            errors.append(error)
            if self.verbose:
                print(f"  outer {outer:4d}  k = {k:.8f}  dk = {dk:.2e}  src_err = {error:.2e}"
                      + engine.note, flush=True)
            if self.stopping(dk, errors, tol, self.mixing.active) and engine.settled:
                source, converged = raw, True
                break
            if corrected is not None and self.stall is not None and self.stall(error):
                has_coarse = False
                engine.coarse_switched_off(outer)
            if corrected is not None:
                self.mixing.reset()                 # the correction moved the iterate
                if outer < self.max_outer:          # never return a mixed flux
                    raw = engine.mix_coarse(raw, error)
                source, total = raw, engine.integral(raw)
                continue
            engine.coarse_rejected()
            source = self.mixing(source, raw, error)
            if self.mixing.active:
                source = source * (engine.measure / float(engine.integral(source)))
            total = engine.integral(source)
        return EigenOutcome(k, source, converged, outer, k_history, errors)
