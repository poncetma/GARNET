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

    def tighten(self):
        self.scale *= 0.1

    def __call__(self, error, dk, cap=None):
        cap = self.cap if cap is None else cap
        if self.with_k:
            error = max(error, dk)
        return max(self.scale * min(cap, self.share * error), self.floor)


def inner_floor(requested, tol_k, usual):
    """The tightest inner tolerance of a solve and the ``resolvable`` of its
    :class:`StoppingTest`: from ``requested``, or by default from ``usual`` and
    ``tol_k``, k not converging below the error of the inner solves. The floor
    is ``tol_k`` / 1000 where that is below ``usual``, but at least 1e-12: at
    1e-13 GMRES met its rounding error (SDP2 and SDP3 slabs, 5000 iterations).
    The allowance for slow modes may go to ``tol_k`` / 100."""
    if requested is not None:
        return requested, 10.0 * requested
    return (min(usual, max(1e-3 * tol_k, 1e-12)),
            min(10.0 * usual, max(1e-2 * tol_k, 1e-12)))


class SourceAnderson:
    """Anderson mixing of the fission source, with a safeguard.

    The history restarts when the error grows by more than ``GROWTH``: the
    last mix overshot. Restarts that make no progress (the error at a restart
    not at least halved since the previous one) mean that the map is too noisy
    to extrapolate. When ``STALLED`` of them pile up, ``tighten`` is called
    (tighter inner solves). Going straight to plain power cost IAEA-3D SDP3
    (albedo faces, inner GMRES errors of about 1.2x every third outer) 877
    outers, against 51 with the tighter inner solves.

    From then on an overshoot keeps the history up to ``TIGHT_GROWTH``: with
    many modes close to 1 the mix amplifies the fast ones (10x), and they die
    out in a few outers, while a restart loses the slow ones. ``PATIENCE``
    outers without a new smallest error pause the mixing (``depth`` 1) until
    plain outers have halved the error. Ending it for good, as before
    2026-12-30, left 6 x 6 cells of tau = 20 at 0.9988 per outer."""

    GROWTH = 1.1
    STALLED = 3
    TIGHT_GROWTH = 30.0
    PATIENCE = 20

    def __init__(self, depth, xp, weights=None, tighten=None):
        self.depth, self.xp, self.weights, self.tighten = int(depth), xp, weights, tighten
        self.history = []
        self._last_error = 1.0
        self._restart_error, self._stalled = None, 0
        self._stall = StallGuard(self.PATIENCE)
        self._paused = None             # (depth, error to resume at)
        self._rho = 0.0

    @property
    def active(self):
        return self.depth > 1

    def reset(self):
        """Forget the history: the map has changed."""
        self.history, self._rho = [], 0.0

    def _guard(self, error):
        if self.tighten is None:                    # on tight inner solves
            if error > self.TIGHT_GROWTH * self._last_error:
                self.history = []
            if self._stall(error):      # plain outers until the error has halved
                self.history = []
                self._paused = self.depth, 0.5 * error
                self.depth = 1
            return
        if error <= self.GROWTH * self._last_error:
            return
        self.history = []
        no_progress = self._restart_error is not None and error > 0.5 * self._restart_error
        self._stalled = self._stalled + 1 if no_progress else 0
        self._restart_error = error
        if self._stalled >= self.STALLED:
            self.tighten()
            self.tighten = None

    def __call__(self, source, raw, error):
        """The next source, from this outer's input and output (not scaled)."""
        if self._paused is not None and error < self._paused[1]:
            self.depth, self._paused = self._paused[0], None
            self._stall, self._last_error = StallGuard(self.PATIENCE), error
        if self.active:
            self._guard(error)
        if self.active:
            self.history.append((source, raw))
            if len(self.history) > self.depth:
                self.history.pop(0)
            raw = mix_source_history(self.history, raw, self.xp, weights=self.weights)
        self._last_error = error
        return raw

    def slowest(self):
        """The contraction per outer of the slowest error mode in the history:
        the largest eigenvalue of the outer map projected on it (Rayleigh-Ritz
        on the differences to the last pair). None with fewer than two pairs.
        The mixing removes this mode, but only as far as it knows it: what is
        left behind falls by this factor per sweep, not by the mixed rate.
        Two pairs see one direction only (0.1 to 0.45 after restarts, for
        0.990): the last estimate from more pairs stands if it is larger."""
        if len(self.history) < 2:
            return None
        xp, w = self.xp, self.weights
        last_in, last_out = self.history[-1]
        ins = [s - last_in for s, _ in self.history[:-1]]
        outs = [g - last_out for _, g in self.history[:-1]]

        def inner(a, b):
            return float(xp.sum(a * b if w is None else a * b * w))
        size = np.array([max(inner(a, a), 1e-300) ** 0.5 for a in ins])
        scale = np.outer(size, size)
        gram = np.array([[inner(a, b) for b in ins] for a in ins]) / scale
        cross = np.array([[inner(a, b) for b in outs] for a in ins]) / scale
        if not (np.isfinite(gram).all() and np.isfinite(cross).all()):
            return None
        values, vectors = np.linalg.eigh(gram)
        keep = values > 1e-8 * values[-1]           # nearly dependent differences
        basis = vectors[:, keep] / np.sqrt(values[keep])
        if not basis.shape[1]:                  # the iterates repeat exactly
            return None
        rho = float(np.linalg.eigvals(basis.T @ cross @ basis).real.max())
        if len(self.history) == 2:
            return max(rho, self._rho)
        self._rho = rho
        return rho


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
    """|dk| and the source error below their tolerances, with allowance for
    what is left, on tight inner solves.

    An error mode that contracts by rho per outer has e rho / (1 - rho) left
    after a change of e: near rho = 1 the change alone overstates the
    convergence (100x on a 400 cm PWR). Both tolerances are divided by that
    factor. rho is the slowest mode, estimated

    * while the source is mixed (Anderson), from the mixing history
      (:meth:`SourceAnderson.slowest`; the larger of the last two, since one
      history can miss the mode);
    * otherwise from the ratio of successive three-outer sums of the error,
      over outers of the same kind only: mixed errors fall faster than the
      mode (mesh S_N, mixing switched off by its safeguard 5 outers before
      the end: 0.30 for 0.986, 35x tol_source off). A window that does not
      contract keeps the last estimate.

    Without an estimate yet rho is ``RHO_CAP``: a warm start close to the
    solution otherwise stops on its first small steps (360 cm slab, 2 outers,
    shape error 23x tol_source; now 255 outers and 1x). Not so after an
    accepted coarse correction, which leaves no slow mode of the core: there
    the tolerances stand until the errors say otherwise, and rho below 1/2
    never loosens them. The scaled tolerances never go below ``resolvable``.

    The inner solves must have been as tight as ``inner_limit``: a loose,
    warm-started one can return without iterating, and then nothing changes
    (Gmsh diffusion without this limit, restarted after a change of 1e-4 in the
    absorption: 1 outer, 54000x tol_source off).

    Largest flux error over tol_source where the solves stop, 14 cores of one
    and three groups (S_N, Gmsh, diffusion, SP3; dominance ratio up to 0.99),
    2026-12-29: with mixing up to 77 without the allowance, 3 with it; plain
    outers 54 and 1; with the CMFD 5 and 5, at the same outers."""

    RHO_CAP = 0.999

    def __init__(self, tol_k, tol_source, *, inner_limit, resolvable=1e-9):
        self.tol_k, self.tol_source = tol_k, tol_source
        self.resolvable, self.inner_limit = resolvable, inner_limit
        self._rho, self._mixed = None, (None, None)
        self._kind, self._outers = None, 0

    def _slowest(self, errors, mixing, corrected):
        mixed = mixing is not None and mixing.active and not corrected
        if mixed:
            rho = mixing.slowest()
            if rho is not None:
                self._mixed = (self._mixed[1], rho)
        known = max((r for r in self._mixed if r is not None), default=None)
        if (mixed, corrected) != self._kind:
            self._kind, self._outers = (mixed, corrected), 0    # its errors start here
            self._rho = None
        self._outers += 1
        if mixed:
            return self.RHO_CAP if known is None else known
        if self._outers >= 4:
            num, den = sum(errors[-3:]), sum(errors[-4:-1])
            if 0.0 < num < den:
                self._rho = num / den
        if corrected:
            return self._rho or 0.0
        # outers that go on without the mixing still have the mode it found,
        # behind the noise that falls first
        return max((r for r in (self._rho, known) if r is not None), default=self.RHO_CAP)

    def __call__(self, dk, errors, tol, mixing=None, corrected=False):
        """``errors``: of every outer so far; ``tol``: this outer's inner
        tolerance; ``mixing``: the :class:`SourceAnderson`, this outer in its
        history; ``corrected``: by an accepted coarse correction."""
        rho = min(max(self._slowest(errors, mixing, corrected), 0.0), self.RHO_CAP)
        factor = min(1.0, (1.0 - rho) / max(rho, 0.5))
        tol_k = max(self.tol_k * factor, min(self.tol_k, self.resolvable))
        tol_source = max(self.tol_source * factor, min(self.tol_source, self.resolvable))
        return dk < tol_k and errors[-1] < tol_source and tol <= self.inner_limit


class StallGuard:
    """Switches a coarse correction off after ``limit`` accepted outers in a
    row without a new smallest error (5 % smaller). CMFD on optically thick
    diamond-difference cells can cycle (10 x 10 cells of tau = 10, c = 0.9: k
    swinging by 4e-4 for 300 outers, 2026-12-16)."""

    def __init__(self, limit=5):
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
    #: the outers reach the same answer without the coarse correction, so one
    #: that stalls may be switched off
    converges_alone = True
    #: the fission source is what the outers must mix; False: once the coarse
    #: correction is switched off, ``mix_coarse`` goes on mixing the fluxes
    source_is_state = True
    #: integral of 1: the driver scales the sources to mean one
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
        """Scale the fluxes, as the driver scales the source. Everything that
        is linear in them: with the source alone the upscatter source has the
        wrong size, and the outers converge at the rate of the upscatter."""
        raise NotImplementedError

    def mix_coarse(self, source, error):
        """The next source after an accepted coarse correction, on the scale
        of ``source`` (see also ``source_is_state``)."""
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
    ``shift`` are the parts above."""

    def __init__(self, engine, xp, *, tolerance, stopping, mixing, shift=None,
                 max_outer=2000, verbose=False):
        self.engine, self.xp = engine, xp
        self.tolerance, self.stopping, self.mixing = tolerance, stopping, mixing
        # the tolerance's method, not one of the driver's: that made the driver, its engine and
        # the whole solver outlive a solve until a garbage collection
        self.mixing.tighten = tolerance.tighten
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
        if not float(total) > 0:
            raise RuntimeError("initial fission source is zero")
        factor = engine.measure / total             # a warm start may have any size
        engine.scale(factor)
        source = source * factor
        total = engine.integral(source)
        stall = StallGuard()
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
            factor = engine.measure / new_total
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
            if corrected is None:
                mixed = self.mixing(source, raw, error)
            if (self.stopping(dk, errors, tol, self.mixing, corrected is not None)
                    and engine.settled):
                source, converged = raw, True       # never a mixed iterate
                break
            if corrected is not None and engine.converges_alone and stall(error):
                has_coarse = False
                engine.coarse_switched_off(outer)
            if corrected is not None:
                self.mixing.reset()                 # the correction moved the iterate
                if outer < self.max_outer:          # never return a mixed flux
                    raw = engine.mix_coarse(raw, error)
                source, total = raw, engine.integral(raw)
                continue
            if engine.has_coarse and not has_coarse and not engine.source_is_state:
                source = engine.mix_coarse(raw, error) if outer < self.max_outer else raw
                total = engine.integral(source)
                continue
            engine.coarse_rejected()
            source = mixed
            if self.mixing.active:
                source = source * (engine.measure / float(engine.integral(source)))
            total = engine.integral(source)
        return EigenOutcome(k, source, converged, outer, k_history, errors)
