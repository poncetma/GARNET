"""Time-dependent multigroup diffusion with delayed-neutron precursors.

For energy group g and precursor family i:

    (1/v_g) dphi_g/dt = -A_g phi_g + inscatter_g
        + (chi_g - sum_i beta_i chi_d,ig) S
        + sum_i chi_d,ig lambda_i C_i
    dC_i/dt = beta_i S - lambda_i C_i

Here chi is the total equilibrium fission spectrum stored in Material.chi;
chi_d is the delayed spectrum, shared by all families or distinct per family.
Omitting chi_d uses each material's chi. The source
S = sum_g nuSigma_f,g phi_g / k0 uses the initial eigenvalue as a critical
adjustment, so the time-zero steady state is also a kinetic equilibrium.

Each time scheme eliminates the new precursor inventory from the neutron
solve. For backward Euler the resulting emission weight is

    chi_g - sum_i chi_d,ig beta_i / (1 + lambda_i dt),

and the fixed delayed source is
sum_i chi_d,ig lambda_i C_i^n / (1 + lambda_i dt). BDF and exponential
schemes supply their own history and elimination coefficients through the
same delayed-spectrum projection. These terms keep prompt and delayed
emission distinct throughout the solve.

The shifted spatial group operators are solved by the configured Krylov
method; scattering and fission couple groups through fixed-point sweeps or
one monolithic block solve. problem_at(t) supplies cached materials/maps;
operators rebuild when those objects or temporal coefficients change.
"""

from __future__ import annotations

import copy
import time
import types
import warnings
from contextlib import nullcontext
from dataclasses import dataclass, field

import numpy as np

from .backend import (asnumpy, device_name, get_backend, resolve_device,
                      synchronize)
from .capabilities import Unsupported, refuse
from .cavity import cavity_groups
from .grid import Grid
from .linalg import (clip_roundoff_negatives, get_linear_solver,
                     mixed_precision_preconditioner, neumann_preconditioner,
                     pcg, pcg_workspaces, mix_source_history as _anderson_mix)
from .materials import Kinetics
from .precursor_drift import DRIFT_STEADY_TOLERANCE
from ._kinetics import DelayedEmission
from ._diffusion_step import (DiffusionStepAdapter, FixedPointOwner,
                              MonolithicDiffusionStep, map_kinetic_fields,
                              time_weights)
from .sn import SNTransportSolver
from .spn import SDPNGroupOperator, _SDPN_G, _SPN_C, _SPN_G, _marshak_applies
from .problem_state import normalize_problem
from .timescheme import (BDF, BDFStepController, ExponentialBDF2, ExponentialTheta,
                         FrequencyTransform, ThetaMethod, TimeScheme, graded_bdf_widths,
                         make_time_scheme, physical_state_errors,
                         physical_history_prediction)
from .stencil import BC_VACUUM, BC_ZERO_FLUX, GroupOperator
from .solver import (DiffusionEigenSolver, Fields, Result,
                     SDPNEigenSolver, scatter_stack)
from . import kernels


# Anderson safeguard: a sweep residual growing past this factor means the
# stored history no longer describes the fixed-point map (see the restart
# comment in TransientSolver.solve); the history is then dropped. 1.5 tolerates
# the mild non-monotonicity of healthy Anderson steps (1.0 restarts so often it
# degenerates to Picard and stalls on C5G7's upscatter; >= 5 lets divergent
# oscillations run).
_ANDERSON_RESTART_GROWTH = 1.5

# Extra group sweeps settle the spectral distribution before amplitude
# rebalance. Six is the measured default for upscattering libraries; historical
# comparisons are retained in docs/numerical_implementation_notes.md.
_UPSCATTER_SUBSWEEPS = 6


def _step_inner_floor(fixed_total: float, emission_total: float,
                      tol_step: float, amplitude_tol: float | None = None) -> float:
    """Inner-solve rtol floor of a within-step fission-source fixed point.

    The amplitude estimate W(delta)/Fx (:func:`_amplitude_error`) magnifies
    inner-solve noise by W/Fx, so on a core this close to critical
    (Fx < 1e-2 W) the floor drops to hold that noise near 0.1 of the
    amplitude target (``amplitude_tol``, default tol_step). A step's first
    sweep solves at this floor: it has no change to scale by and must resolve
    the step's own source change, which in a slow phase is 1e-6 of the group
    source or less (audit O12, O13). The floor is not tied to the amplitude
    target beyond that noise bound: on the 12^3 point-kinetics core at
    dt = 25 us, 1e-3 * amplitude_tol doubled the inner iterations for the
    same power to 3 digits.
    """
    if amplitude_tol is None:
        amplitude_tol = tol_step
    fixed_fraction = (fixed_total / emission_total
                      if fixed_total > 0.0 and emission_total > 0.0 else 1.0)
    return max(min(1e-3 * tol_step, 0.1 * fixed_fraction * amplitude_tol), 1e-12)


def _amplitude_error(fixed_total: float, w_delta: float) -> float:
    """Relative amplitude error |f - 1| of a within-step fission-source iterate.

    f = Fx / (Fx - W(delta)) rescales the swept solution into whole-core
    balance with the source it implies (see the rebalance in
    :meth:`TransientSolver.solve`); Fx is the step's fixed source (delayed +
    time) and W(delta) the emission of the sweep's source change, both under
    one linear functional of the step's right-hand side. Near criticality the
    source change understates this error by 1 / (1 - k_prompt).
    """
    if fixed_total <= 0.0:
        return 0.0   # no fixed source, no estimate
    denom = fixed_total - w_delta
    return abs(w_delta) / denom if denom > 0.0 else np.inf


# Smallest amplitude target the time-step scaling below may impose, in units
# of max(1, W / Fx). The inner solves bottom out at rtol 1e-12, and the
# estimate W(delta) / Fx magnifies their noise by W / Fx, so a tighter target
# could not be met.
_AMPLITUDE_TOL_FLOOR = 1e-11
# Round-off floor of the amplitude estimate, in units of eps * W / Fx of the
# working dtype (W the fission emission, Fx the fixed source). The estimate
# W(delta) / Fx sums a source difference held to eps * W, so it cannot settle
# below ~eps * W / Fx. Transients do run in float32 (dtype=np.float32 on
# TransientSolver/IQS correctors, CPU or GPU), where a 1e-11 target is out of
# reach: on the 4^3 and 12^3 point-kinetics cores (+0.5 $, BE, dt 50 us to
# 5 ms) the fp32 amplitude stalled at 0.03-0.19 eps * W / Fx, and with the
# 1e-11 floor every fp32 run with dt <= 5 ms raised "did not converge"
# (V&V 2026-12, M2). 10x the largest stall leaves a 50x margin; in float64
# this floor is 2.2e-15 W / Fx, far below _AMPLITUDE_TOL_FLOOR * W / Fx.
_AMPLITUDE_ROUNDOFF_FACTOR = 10.0


def _amplitude_tolerance(tol_step: float, fixed_total: float,
                         delayed_total: float, emission_total: float = 0.0,
                         dtype=np.float64) -> float:
    """Amplitude-error target of a within-step fixed point: tol_step * D / Fx.

    An accepted step keeps a relative amplitude error e, always on the side of
    the warm start. Through the time-history term the next step inherits it as
    a missing fixed source e * Fx, with Fx the step's fixed source (delayed D
    plus time history). Below prompt critical the power is held up by D, so
    the power settles off by about e * Fx / D * beta / (beta - rho). For
    dt well below the prompt time Lambda / beta, Fx / D ~ Lambda / (beta dt)
    grows as dt shrinks, while the per-step change, and so the e a fixed
    tol_step leaves, only falls like dt. A plain |f - 1| < tol_step test
    therefore put a floor under the error that rose when dt was halved: on
    the 12^3 point-kinetics core at +0.5 $ (Fx / D ~ 400 at dt = 50 us), the
    0.5 s power error went from 6e-7 at dt 0.1 ms to 2.7e-4 at 50 us and
    3.1e-4 at 12.5 us (V&V review 2026-12, item 1). Measuring e in units of
    the delayed source bounds the power error by about tol_step instead. For
    dt >> Lambda / beta, Fx ~ D and the target is tol_step, as before.

    The scaled target is floored at the noise level of the estimate,
    max(_AMPLITUDE_TOL_FLOOR, _AMPLITUDE_ROUNDOFF_FACTOR * eps) *
    max(1, emission_total / Fx), and never raised above tol_step. Both parts
    carry the W / Fx factor because the estimate W(delta) / Fx magnifies any
    source noise by it: the inner solves' (rtol 1e-12) as well as round-off
    in ``dtype``. Without the factor on the inner part, the S_N slab of
    tests/verification/test_sn_rollback.py (W / Fx = 6.3 at dt = 1 ms,
    tol_step 1e-10) settled at an amplitude error of 1.02e-11 against a
    1.0e-11 target and raised "did not converge" after 200 sweeps (post-merge
    check 2026-12-07). In float32 at small dt the round-off part binds, so
    the scaling buys less there than in float64 (power error 1.8e-4 at 50 us
    on the 4^3 core, as with the plain test, instead of a raised step).
    """
    if not (fixed_total > 0.0 and delayed_total > 0.0):
        return tol_step
    target = tol_step * min(1.0, delayed_total / fixed_total)
    return max(target, min(tol_step, _amplitude_noise(fixed_total, emission_total, dtype)))


def _amplitude_noise(fixed_total: float, emission_total: float, dtype=np.float64) -> float:
    """Noise level of the amplitude estimate W(delta) / Fx (see
    :func:`_amplitude_tolerance`): max(_AMPLITUDE_TOL_FLOOR,
    _AMPLITUDE_ROUNDOFF_FACTOR * eps) * max(1, W / Fx)."""
    eps = float(np.finfo(np.dtype(dtype)).eps)
    ratio = emission_total / fixed_total if fixed_total > 0.0 else 1.0
    return max(_AMPLITUDE_TOL_FLOOR, _AMPLITUDE_ROUNDOFF_FACTOR * eps) * max(1.0, ratio)


class StepNotConverged(RuntimeError):
    """A time step whose within-step fixed point (or implicit feedback loop)
    ran out of iterations. A RuntimeError, as before; the adaptive BDF march
    (:class:`garnet.time_march.AdaptiveMarch`) catches this class alone and
    retries the step narrower, where the time shift 1/(v dt) damps the fixed
    point more. ``t``: the step's end; ``sweeps`` / ``feedback_iterations``:
    what the step spent (None where not counted)."""

    def __init__(self, message, *, t=None, sweeps=None, feedback_iterations=None):
        super().__init__(message)
        self.t, self.sweeps, self.feedback_iterations = t, sweeps, feedback_iterations


def _single_precision_hint(dtype):
    """For the error of a step in single precision, which often cannot reach
    its tolerance whatever the iterations: empty in double precision."""
    if np.finfo(dtype).eps <= np.finfo(np.float64).eps:
        return ""
    return ("; the solve is in single precision, whose rounding may be the limit: use "
            "dtype=float64, or a looser tol_step")


def _start_tolerance(dtype, moving_fuel=False):
    """The default tolerances of the steady state a transient starts from. In
    single precision 1e-8 / 1e-7 is below what the outer iteration resolves:
    SP3 on the 3-D HP-MR ran all 2000 outers and failed, where 1e-7 / 1e-6
    takes 23 (2026-12-31)."""
    if np.finfo(dtype).eps > np.finfo(np.float64).eps:
        return dict(tol_k=1e-7, tol_source=1e-6)
    return DRIFT_STEADY_TOLERANCE if moving_fuel else dict(tol_k=1e-8, tol_source=1e-7)


def _warn_of_step_rounding(run, dtype, product, source, t):
    """Once per run: single precision limits the power of a monolithic step.
    eps ||diag(A) x|| / ||b||, ``product`` over ``source``, is the relative
    error a step can keep, b its fixed source: near criticality that is far
    below the fission source, so a step suffers more than the steady state.
    20 steps after a kick, diffusion and SP3 slabs, 2026-12-31: P within 6e-5
    of float64 below the limit; 7e-4 to 7e-2 off above it."""
    from .solver import _ROUNDING_WARNING
    eps = float(np.finfo(dtype).eps)
    if (eps <= np.finfo(np.float64).eps or not source > 0.0
            or getattr(run, "_step_rounding_warned", False)):
        return
    level = eps * product / source
    if level > _ROUNDING_WARNING:
        run._step_rounding_warned = True
        warnings.warn(
            f"single precision limits this transient: at t={t:g} s the rounding of the operator is "
            f"{level:.0e} of the step's fixed source, an error of the power that each step can "
            "add. Use dtype=float64, a coarser mesh or narrower steps", RuntimeWarning, stacklevel=2)


def _step_not_converged(t, sweeps, change, amplitude, amplitude_tol, tol_step,
                        fixed_total, emission_total, dtype=np.float64) -> RuntimeError:
    """The error of a within-step fixed point that ran out of sweeps. The
    amplitude target is capped at tol_step, so a tol_step below the
    estimate's noise level cannot be met by more sweeps (issue #5: W / Fx
    = 132 to 244 put the noise at 1.3e-9 to 2.4e-9 under tol_step 1e-10);
    the message then says so and names the smallest tol_step that can."""
    message = (f"time step at t={t:g} s did not converge ({sweeps} sweeps, source change "
               f"{change:.2e}, amplitude error {amplitude:.2e} vs target {amplitude_tol:.1e})")
    noise = _amplitude_noise(fixed_total, emission_total, dtype)
    if fixed_total > 0.0 and noise > amplitude_tol:
        message += (f"; the amplitude estimate's noise level on this step is {noise:.1e} "
                    f"(W / Fx = {emission_total / fixed_total:.0f}), above the target: "
                    f"tol_step={tol_step:g} cannot be resolved here, use tol_step >= "
                    f"{noise:.1e}")
    return StepNotConverged(message + _single_precision_hint(dtype), t=t, sweeps=sweeps)


def _non_physical_step(t, iterations, unit, total) -> StepNotConverged | None:
    """The refusal of a diffusion step whose end-of-step fission source
    (``total``: the power it implies) is not positive or not finite, else
    None. The step equations then have no positive solution at this width: a
    prompt-supercritical step under backward Euler amplifies by
    1 / (1 - alpha dt), negative once alpha dt > 1. +2.55 $ on the 8x8
    2-group core at BE 10 ms gave P = -2.714, 1.93, -3.84, 3.33 with the
    fixed point (rebalance off, the default) and the same to 1e-6 with the
    monolithic solve (the linear BE system's own solution), where 5 ms steps
    give 16.4, 174, 1793 (rb-2, 2026-12-26; the transport steppers since
    rb-0, garnet._step_kernel.FixedPointDriver.solve). Refused as
    unconverged, so the adaptive BDF march retries narrower and a
    fixed-width march stops; the message is rb-0's."""
    if np.isfinite(total) and total > 0.0:
        return None
    return StepNotConverged(
        f"time step at t={t:g} s converged in {iterations} {unit} to a non-physical "
        f"fission source (total {total:.3e}, not positive): the step equations "
        f"have no positive solution at this width (a prompt-supercritical step "
        f"too wide for the time scheme); take a narrower step",
        t=t, sweeps=iterations)


def _n_steps(t_end: float, dt: float) -> int:
    """Return the exact number of constant-width steps requested.

    Rounding a non-integral horizon silently changes the requested physical
    problem. Refuse it rather than report a result at a different final time.
    """
    if not np.isfinite(t_end) or not np.isfinite(dt) or t_end < 0.0 or dt <= 0.0:
        raise ValueError("t_end must be finite and non-negative, and dt must be finite and positive")
    n_steps = int(round(t_end / dt))
    if not np.isclose(n_steps * dt, t_end, rtol=1e-12,
                      atol=1e-14 * max(1.0, t_end)):
        raise ValueError("t_end must be an integer multiple of dt for a constant-step transient")
    return n_steps


def _step_schedule(t_end: float, dt):
    """Return target times and widths for scalar or explicit-step input."""
    if np.ndim(dt) == 0:
        width = float(dt)
        count = _n_steps(t_end, width)
        widths = np.full(count, width)
        return np.arange(1, count + 1, dtype=float) * width, widths
    widths = np.asarray(dt, dtype=float)
    if widths.ndim != 1 or widths.size == 0:
        raise ValueError("an explicit dt schedule must be a non-empty 1D sequence")
    if (not np.all(np.isfinite(widths))) or np.any(widths <= 0.0):
        raise ValueError("every explicit step width must be finite and positive")
    times = np.cumsum(widths)
    if not np.isfinite(t_end) or t_end < 0.0 or not np.isclose(
            times[-1], t_end, rtol=1e-12, atol=1e-14 * max(1.0, t_end)):
        raise ValueError("explicit step widths must sum to t_end")
    # The march ends on t_end exactly, not on the widths' rounded sum
    # ([0.1] * 3 ended at 0.30000000000000004, graded schedules alike, for
    # every method; 2026-12-16). Only the last step end moves, by the last
    # bits; the widths (the schemes' coefficients) stay as given.
    times[-1] = float(t_end)
    return times, widths


def _require_global_kinetics(kin: Kinetics, who: str, *,
                             per_family_chi_delayed: bool = False, grid=None, method=None):
    """Per-material kinetics (2D velocities/beta) are implemented only by the
    diffusion TransientSolver. Per-family (2D) chi_delayed additionally needs
    the DelayedEmission projection, which every transport transient takes
    since 2026-12-16 (SP_N/SDP_N, S_N and 2D/1D through
    garnet._step_kernel.StepSource); ``per_family_chi_delayed=False`` refuses
    it for a solver without. Refused through the capability registry
    (``grid`` and the registry ``method`` of the solver ``who``)."""
    if kin.per_material:
        refuse(grid, method, "per_material_kinetics",
               otherwise=f"{who} supports only global kinetics data; per-material "
                         f"velocities/beta need TransientSolver (diffusion)")
    if (not per_family_chi_delayed and kin.chi_delayed is not None
            and kin.chi_delayed.ndim == 2):
        refuse(grid, method, "chi_per_family",
               otherwise=f"{who} supports a single shared chi_delayed only; per-family "
                         f"chi_delayed needs TransientSolver or the SP_N/SDP_N solvers")


def _spn_method(cls, order):
    """The capability-registry method of an SP_N/SDP_N transient class and
    order (``"sp3"``, ``"sdp2"``, ...), None for an order outside them."""
    try:
        order = int(order)
    except (TypeError, ValueError):
        return None
    return f"sp{2 * order + 1}" if cls._coeffs is _SPN_C else f"sdp{order}"


def _refuse_graded_adaptive(solver):
    """A graded start-up with adaptive control: refused through the registry
    (the solver's grid and ``_capability_method``)."""
    refuse(solver.grid, solver._capability_method, "graded_adaptive",
           otherwise="bdf_startup='graded' does not combine with adaptive_bdf")


_CURRENT = object()   # sentinel: TransientSolver._step_operators uses the current bcf


def _volume_weights(grid, xp, dtype):
    """Per-cell volume weights of the power integral, or None when all cells
    are equal: the cell areas of a mesh (``grid.cell_weights()``), the radial
    metric of a cylindrical grid."""
    weights = getattr(grid, "cell_weights", None)
    if weights is not None:
        return xp.asarray(weights(), dtype=dtype)
    met = getattr(grid, "cylindrical_metrics", lambda: None)()
    return None if met is None else xp.asarray(met[0], dtype=dtype)


def _axial_limits(limit, groups, grid):
    """Per group the ``axial_limit`` keyword of the leakage operators, or none."""
    if limit is None:
        return [{}] * groups
    from .tri import checked_axial_limit
    return [dict(axial_limit=x) for x in checked_axial_limit(limit, groups, grid)]


def _moment_operator(grid):
    """The per-moment stencil of the SP_N/SDP_N transients: TriGroupOperator
    on a triangular lattice, MeshGroupOperator on an unstructured mesh, None
    (the structured GroupOperator) otherwise."""
    if getattr(grid, "geometry", None) == "mesh":
        from .mesh import MeshGroupOperator
        return MeshGroupOperator
    from .tri import TriGrid, TriGroupOperator
    return TriGroupOperator if isinstance(grid, TriGrid) else None


def _masked_fields(xp, grid, materials, material_map, dtype, active, **kwargs):
    """Fields for a rebuilt step, with excised cells' sources removed.

    The time-zero fields come from the eigen solver, which applies
    ``Fields.exclude_inactive``; every later rebuild must match them, or an
    unperturbed problem with fissile material under the mask would jump.
    """
    fields = Fields(xp, grid, materials, material_map, dtype, **kwargs)
    if active is not None:
        fields.exclude_inactive(active)
    return fields


def _external_error_pair(extra, name):
    """Validate an external error-state callback's ``(corrected, predicted)``
    and return the two as lists."""
    if not isinstance(extra, (tuple, list)) or len(extra) != 2:
        raise ValueError(f"{name} must return (corrected, predicted)")
    corrected, predicted = map(list, extra)
    if len(corrected) != len(predicted):
        raise ValueError(f"{name} corrected/predicted lengths differ")
    return corrected, predicted


def _time_typed(*, deprecate_loose):
    """Decorator of a transient ``solve(t_end, dt, ...)``: the typed spelling
    ``time=TimeControl(...)`` of its time controls (T7, 2026-12-11), expanded
    into the loose keywords it takes (time_scheme, time_weight, bdf_startup,
    adaptive_bdf, adaptive_ftm, ftm_kwargs). Both at once raise.
    ``deprecate_loose``: the loose keywords warn (the transport solvers; the
    diffusion transient keeps them as the reference layer). The signature
    shows ``time`` (the model checks keywords against it)."""
    import functools
    import inspect
    import warnings

    def deco(fn):
        @functools.wraps(fn)
        def solve(self, t_end, dt, *args, time=None, **options):
            from .options import LOOSE_TIME_KEYWORDS, TimeControl
            loose = [k for k in LOOSE_TIME_KEYWORDS if k in options]
            if time is not None:
                if not isinstance(time, TimeControl):
                    raise TypeError(f"time must be a garnet.TimeControl, got "
                                    f"{type(time).__name__}")
                if loose:
                    raise TypeError(f"give the time controls through time= or {loose}, "
                                    "not both")
                options = dict(options, **time.solve_options())
            elif loose and deprecate_loose:
                warnings.warn(f"{type(self).__name__}.solve({', '.join(k + '=' for k in loose)}) "
                              "is deprecated; use time=TimeControl(...)",
                              DeprecationWarning, stacklevel=2)
            return fn(self, t_end, dt, *args, **options)
        signature = inspect.signature(fn)
        solve.__signature__ = signature.replace(parameters=list(signature.parameters.values()) + [
            inspect.Parameter("time", inspect.Parameter.KEYWORD_ONLY, default=None)])
        return solve
    return deco


def _default_step_solver(solver, step_solver, *, max_sweeps=None, anderson_depth=None,
                         scatter_subsweeps=None, rebalance=None, linsolve_kwargs=None,
                         reuse_krylov_workspaces=None, step_driver=None, **_):
    """The within-step solver of a diffusion transient. None: monolithic,
    except where a setting of the fixed point is given or the solver has
    something monolithic steps do not take (mixed-precision preconditioning,
    ``symmetric_operator=False``) or a single-precision state, in which they
    cannot reach the usual tolerances."""
    if step_solver is not None:
        return str(step_solver).lower()
    settings = (max_sweeps, anderson_depth, scatter_subsweeps, rebalance, linsolve_kwargs or None,
                reuse_krylov_workspaces, step_driver)
    if (any(x is not None for x in settings) or solver.precond_dtype is not None
            or not solver.symmetric_operator or solver.dtype != np.float64):
        return "fixed-point"
    return "monolithic"


def _shared_step_driver(step_driver, step_solver, adaptive_bdf, adaptive_ftm):
    """Whether the steps run on the shared within-step driver
    (:class:`garnet._step_kernel.FixedPointDriver`): every fixed-point step
    unless ``step_driver="own"``. An explicit ``"shared"`` refuses what has no
    fixed-point step for it to run."""
    if step_driver not in (None, "own", "shared"):
        raise ValueError(f"step_driver must be 'own' or 'shared', not {step_driver!r}")
    if step_driver is None:
        return str(step_solver).lower() != "monolithic"
    if step_driver == "own":
        return False
    if str(step_solver).lower() == "monolithic":
        raise Unsupported("step_driver='shared' is the fixed-point step's: a monolithic step "
                          "(step_solver='monolithic') does not iterate on the fission source")
    for name, given in (("adaptive_bdf", adaptive_bdf), ("adaptive_ftm", adaptive_ftm)):
        if given is not None:
            raise Unsupported(f"step_driver='shared' does not support {name}, which needs "
                              f"step_solver='monolithic'")
    return True


def _check_adaptive_ftm(solver, step_solver, time_scheme, time_weight, ftm_kwargs,
                        bdf_startup="uniform"):
    """What the step-doubling controller needs of a diffusion solve."""
    if str(step_solver).lower() != "monolithic":
        raise ValueError("adaptive_ftm currently requires step_solver='monolithic'")
    _check_doubling_scheme(solver, make_time_scheme(time_scheme, time_weight,
                                                    ftm_kwargs=ftm_kwargs), bdf_startup)


def _check_doubling_scheme(solver, scheme, bdf_startup="uniform"):
    """The schemes the step-doubling controller takes (every method)."""
    if not isinstance(scheme, (ExponentialTheta, ExponentialBDF2)):
        raise ValueError("adaptive_ftm requires ftm2 or ftm-bdf2")
    if bdf_startup != "uniform":
        _refuse_graded_adaptive(solver)


def _requests_ftm(time_scheme, time_weight, ftm_kwargs, adaptive_ftm):
    """Whether a diffusion solve asks for the FTM family (frequency-transform
    schemes, their controls, adaptive FTM)."""
    if adaptive_ftm is not None or ftm_kwargs is not None:
        return True
    return isinstance(make_time_scheme(time_scheme, time_weight), FrequencyTransform)


@dataclass
class _DiffusionMarch:
    """The closures of one diffusion march (TransientSolver.solve with
    ``_march_only=True``): what :class:`DiffusionTransientStepper` drives."""
    step_once: object
    capture: object
    restore: object
    set_target: object
    result: object
    step_count: object
    time: object
    power: object
    flux: object
    fission_source: object
    scheme: object
    restart_next: object = None      # the next step leaves a discontinuity
    error_state: object = None       # flux + precursors (adaptive error fields)
    startup_rates: object = None     # startup_rates(h): explicit-Euler start rates
    step_iterations: object = None   # the accepted steps' iteration counts
    feedback_iterations: object = None  # ... and their feedback iteration counts
    startup_prediction: object = None  # startup_prediction(h): flux + precursors
    set_provisional: object = None   # a controller's trial steps (no refusal)
    merge_steps: object = None       # merge_steps(count, width): one record
    population: object = None        # the neutron population of the current flux
    volume_weights: object = None    # cell weights of an error norm
    time_orders: object = None       # the accepted steps' orders


@dataclass
class TransientResult:
    times: np.ndarray        # (n_steps + 1,)
    power: np.ndarray        # (n_steps + 1,), relative to the initial power
    k0: float                # initial eigenvalue used for critical adjustment
    steady: Result           # the initial steady-state solve
    flux: object             # final scalar flux (G, nx, ny, nz), device array
    precursors: object       # final precursor fields (I, nx, ny, nz)
    total_inner_iterations: int
    solve_seconds: float
    device: str
    # Outer iterations per time step: fission-source sweeps for the default
    # method, FGMRES operator applications for a monolithic step.
    step_iterations: list = field(default_factory=list)
    step_method: str = "fixed-point"
    # True when the caller supplied the compatible time-zero eigenpair instead
    # of asking this solve to repeat the initial critical calculation.
    initial_state_reused: bool = False
    # Number of unsafe low-precision setups or failed mixed PCG attempts that
    # automatically returned to the native FP64 preconditioner.
    mixed_precision_fallbacks: int = 0
    cuda_graph_captures: int = 0
    cuda_graph_replays: int = 0
    cuda_graph_errors: list = field(default_factory=list)
    adjoint_coarse_setups: int = 0
    group_batch_active: bool = False
    fgmres_workspace_bytes: int = 0
    time_scheme: str = "backward-euler"
    time_orders: list = field(default_factory=list)
    # Number of endpoint neutronics/feedback constituent solves performed for
    # each accepted step. One means no nonlinear feedback repeat was needed.
    feedback_iterations: list = field(default_factory=list)
    # Accepted adaptive-step diagnostics. Empty for a fixed schedule.
    step_widths: list = field(default_factory=list)
    local_errors: list = field(default_factory=list)
    order_candidate_errors: list = field(default_factory=list)
    next_time_orders: list = field(default_factory=list)
    rejected_steps: int = 0
    rejected_errors: list = field(default_factory=list)
    rejected_times: list = field(default_factory=list)
    rejected_step_widths: list = field(default_factory=list)
    rejected_time_orders: list = field(default_factory=list)
    rejected_step_iterations: list = field(default_factory=list)
    rejected_feedback_iterations: list = field(default_factory=list)
    # Adaptive FTM: flux-group then precursor-family errors, and all three
    # trial solves (full, first half, second half) for each macro attempt.
    local_error_blocks: list = field(default_factory=list)
    rejected_error_blocks: list = field(default_factory=list)
    # Optional linear-output midpoint defects: flux groups, precursor families,
    # then relative power. Empty unless adaptive_ftm['output_rtol'] is set.
    output_error_blocks: list = field(default_factory=list)
    rejected_output_error_blocks: list = field(default_factory=list)
    ftm_trial_diagnostics: list = field(default_factory=list)
    rejected_ftm_trial_diagnostics: list = field(default_factory=list)
    # Opt-in history estimator: per-attempt method/reason and same-trial
    # history defects. Audit mode retains step-doubling acceptance decisions.
    ftm_estimator_diagnostics: list = field(default_factory=list)
    rejected_ftm_estimator_diagnostics: list = field(default_factory=list)
    # Temporal quadrature weights for endpoint fission heat sources. BE/BDF
    # retain endpoint rectangles; FTM integrates its exponential source model.
    step_source_weights: list = field(default_factory=list)
    step_frequencies: list = field(default_factory=list)
    step_frequency_refinements: list = field(default_factory=list)
    step_frequency_log_defects: list = field(default_factory=list)
    ftm_fallback_reasons: list = field(default_factory=list)
    # FTM2 precursor production model of each committed endpoint solve:
    # linear-transformed, linear-physical, quadratic-physical or BE fallback.
    step_precursor_productions: list = field(default_factory=list)
    operator_rebuilds: int = 0
    # Moving fuel (precursor_flow): per family, the inlet and the outlet
    # (flow-weighted mean) concentrations at t = 0 and every accepted step.
    precursor_inlet: list = field(default_factory=list)
    precursor_outlet: list = field(default_factory=list)
    # Diffusion on the shared step driver (its default): the safeguards that acted (cycle_switches,
    # rebalance_relaxations, rebalance_fallbacks, anderson_restarts); empty with
    # step_driver="own" and with monolithic steps.
    step_driver_counts: dict = field(default_factory=dict)

    @property
    def flux_numpy(self) -> np.ndarray:
        return asnumpy(self.flux)

    def __repr__(self):
        return (
            f"TransientResult(t = 0..{self.times[-1]:g} s in {len(self.times) - 1} steps, "
            f"k0={self.k0:.6f}, P(end)={self.power[-1]:.4f} P0, "
            f"{self.total_inner_iterations} inners, {self.solve_seconds:.2f} s on {self.device})"
        )


def _refuse_steady_only_options(bcf, face_df, boundary_df):
    """Refuse the steady eigen solvers' boundary/discontinuity-factor options
    as transient constructor options.

    ``bcf`` is time data: it reaches the step operators and the t = 0 eigen
    solve as the 5th element of ``problem_at``'s return (``MeshModel.transient``:
    an ``at(t)`` returning ``(materials, cell_material, mix, weight, bcf)``), so
    a static constructor copy would be a second, conflicting source. The mesh
    ``face_df``/``boundary_df`` are not carried by the step operators at all
    (:func:`garnet.mesh.refuse_transient_discontinuity_factors`); unit factors
    change nothing and pass."""
    if bcf is not None:
        raise Unsupported(
            "bcf is not a transient solver option: return it as the 5th element of "
            "problem_at(t) -- (materials, material_map, mix_material, mix_weight, bcf); "
            "with MeshModel.transient, an at(t) returning (materials, cell_material, "
            "mix, weight, bcf) -- so the t = 0 eigen solve and every step use it")
    if face_df is not None or boundary_df is not None:
        from types import SimpleNamespace
        from .mesh import refuse_transient_discontinuity_factors
        refuse_transient_discontinuity_factors(
            SimpleNamespace(face_df=face_df, boundary_df=boundary_df))


class TransientSolver:
    """Time-dependent multigroup diffusion solver.

    Parameters
    ----------
    grid       : Grid
    problem_at : callable t -> (materials, material_map), or
                 (materials, material_map, mix_material, mix_weight) to move
                 the volume blend in time as well -- which is what a rotating
                 control drum is, since its absorber arc sweeps a different
                 area fraction of each cell at every angle. material_map may be
                 None for a homogeneous reactor. Return cached objects while
                 nothing changes — operators are rebuilt only on identity
                 change of any returned element, so a driver that hands back
                 the same arrays costs nothing. Per-material kinetics are
                 remapped whenever the material or blend geometry changes.
    xs_update_at : optional callable t -> (fields -> None) | None, the seam for
                 STATE-dependent cross sections: a temperature feedback closes
                 over the current temperature field and returns the per-cell
                 update (see :mod:`garnet.feedback`). Supplying it forces an
                 operator rebuild every step, because the data really does
                 change every step.
    on_step    : optional callable (t, flux, power) -> None, invoked after each
                 converged step. This is what lets an external solver march
                 alongside: it receives the end-of-step flux and P(t)/P(0), and
                 whatever it computes there can be fed back through
                 ``xs_update_at`` on the next step (operator splitting). The
                 flux is a private copy (a (G, *grid) device array on the
                 batched GPU path, else a list of per-group arrays), so it may
                 be retained across steps; writing to it does not affect the
                 solver.
    feedback_iteration : optional callable ``(t, flux, power, iteration) ->
                 bool`` for fully implicit endpoint feedback. It is called
                 after a monolithic neutron solve; False asks the solver to
                 call ``xs_update_at(t)`` again and repeat the SAME time step.
                 The callback should update only provisional feedback state;
                 ``on_step`` is the accepted-step commit hook. Flux, precursor,
                 and BDF histories are committed only after True, providing
                 rollback between constituent iterations and a clean seam for
                 the adaptive-step error test.
    adaptive_error_state : optional callable ``(t, dt) -> (corrected,
                 predicted)``. Each returned item is an iterable of arrays
                 appended to the adaptive BDF error norm after an implicit
                 constituent solve. Coupled drivers use this for temperature
                 or other accepted state owned outside the neutron solver.
    adaptive_order_error_state : optional callable ``(t, dt, order) ->
                 (corrected, predicted)`` for candidate-order defects of that
                 same external state. It is used only when
                 ``adaptive_bdf['automatic_order']`` is enabled.
    adaptive_order_callback : optional callable ``(next_order)`` invoked after
                 an accepted step selects the following BDF order. Coupled
                 drivers use it to keep external multistep histories on the
                 same order as the neutron/precursor solve.
    kinetics   : Kinetics (velocities, delayed families). Per-material tables
                 (2D velocities/beta, rows indexing the problem_at materials
                 list) and per-family chi_delayed (I, G) are supported: the
                 solver maps them onto the grid through the material map
                 (mixed cells blend linearly) and the arithmetic proceeds
                 elementwise.
    mix_material, mix_weight : optional per-cell two-material blend on top of
                 the integer material map, as for DiffusionEigenSolver. Static
                 in time -- time dependence belongs in the *values* of the
                 materials returned by problem_at, not in the maps.
    bc, device, dtype, linear_solver, symmetric_operator : as for
                 DiffusionEigenSolver (symmetric_operator=False needs a
                 non-symmetric linear_solver and the default group_operator).
                 A :class:`garnet.mesh.MeshGrid` carries its own boundary
                 classes, so ``bc`` is ignored on it.
    precursor_flow : optional :class:`garnet.precursor_drift.PrecursorFlow`
                 (or a callable t -> PrecursorFlow, the field at the end of
                 each step) carrying the precursors with a liquid fuel. The
                 t = 0 steady state then includes the drift (the eigenproblem
                 emits chi_d lambda (lambda + U)^-1 beta nuSigma_f phi); each
                 step solves the precursor transport inside the fission-source
                 sweep (fixed point) or eliminates it into the FGMRES operator
                 (monolithic). Backward Euler, BDF and the theta-method, fixed
                 or adaptive steps, structured grids; not FTM. Needs
                 ``kinetics.chi_delayed``. See docs/precursor_drift.md.
    bcf, face_df, boundary_df : refused (NotImplementedError) when given, so
                 that a model passing a steady solve's options fails before
                 any solve: ``bcf`` goes through ``problem_at`` (5th element);
                 mesh discontinuity factors other than 1 are steady-only.
    """

    #: the capability-registry method (garnet.capabilities)
    _capability_method = "diffusion"

    def __init__(self, grid: Grid, problem_at, kinetics: Kinetics,
                 bc=BC_ZERO_FLUX, device: str = "auto", dtype=np.float64,
                 active=None, mask_bc=BC_VACUUM,
                 group_operator=GroupOperator, eig_solver=DiffusionEigenSolver,
                 precond_degree: int = 0, linear_solver="cg",
                 precond_dtype=None,
                 symmetric_operator: bool = True,
                 mix_material=None, mix_weight=None,
                 xs_update_at=None, on_step=None, feedback_iteration=None,
                 adaptive_error_state=None, adaptive_order_error_state=None,
                 adaptive_order_callback=None,
                 phase_context=None, precursor_flow=None, *,
                 bcf=None, face_df=None, boundary_df=None, axial_diffusion_limit=None,
                 cavity=None):
        # Steady-solver options are refused here, before any solve, with the
        # route that works (review of 2026-12-15, Wave 3 E, 2026-12-16):
        # MeshModel.transient(solver_kwargs={"bcf"|"face_df"|"boundary_df": ...})
        # used to stop with "unexpected keyword argument" from this signature.
        _refuse_steady_only_options(bcf, face_df, boundary_df)
        self.grid = grid
        self.problem_at = problem_at
        # Moving fuel (garnet.precursor_drift): a PrecursorFlow, or a callable
        # t -> PrecursorFlow returning the SAME object while it is unchanged.
        if precursor_flow is not None and not callable(precursor_flow):
            from .precursor_drift import PrecursorFlow
            if not isinstance(precursor_flow, PrecursorFlow):
                raise TypeError("precursor_flow must be a PrecursorFlow or a callable "
                                "t -> PrecursorFlow")
        self.precursor_flow = precursor_flow
        self.xs_update_at = xs_update_at
        self.on_step = on_step
        self.feedback_iteration = feedback_iteration
        self.adaptive_error_state = adaptive_error_state
        self.adaptive_order_error_state = adaptive_order_error_state
        self.adaptive_order_callback = adaptive_order_callback
        # Optional driver instrumentation: callable(name) -> context manager.
        # Keeping it outside the numerical result avoids timing overhead unless
        # a coupled/benchmark driver explicitly opts in.
        self.phase_context = phase_context
        # Current trial's heat-source integral weight, available to endpoint
        # feedback callbacks and to on_step after acceptance. No state is
        # committed by reading this scalar.
        self.step_source_weight = 0.0
        self.kinetics = kinetics
        # A mesh grid classifies its own boundary faces; its operators and
        # eigenvalue solver take bc=None as "the grid's boundary".
        self.bc = None if getattr(grid, "geometry", None) == "mesh" else bc
        #: a garnet.cavity.StreamingCavity (TriDiffusionEigenSolver), of the
        #: steady state and of every step
        self.cavity = cavity
        self.active = active if cavity is None else cavity.outside(active)
        self.mask_bc = mask_bc
        self.mix_material = mix_material
        self.mix_weight = mix_weight
        self._bcf_now = None      # boundary coefficients of the current problem_at state
        # the largest axial D (garnet.tri.TriDiffusionEigenSolver), of the
        # steady state and of every step
        self.axial_diffusion_limit = axial_diffusion_limit
        # Geometry is pluggable: the Cartesian (GroupOperator/DiffusionEigenSolver)
        # and triangular (TriGroupOperator/TriDiffusionEigenSolver) pairs share
        # signatures.
        self.group_operator = group_operator
        self.eig_solver = eig_solver
        self.precond_degree = int(precond_degree)
        self.linear_solver = linear_solver
        self.symmetric_operator = bool(symmetric_operator)
        # Only the structured GroupOperator knows the kwarg; pluggable
        # geometries (hex, ...) never see it in the default (True) case.
        self._op_kwargs = {} if self.symmetric_operator else {"symmetric": False}
        self._linsolve = get_linear_solver(linear_solver)
        self.xp = get_backend(device)
        self.device = device_name(self.xp)
        self.dtype = np.dtype(dtype)
        self.precond_dtype = (None if precond_dtype is None
                              else np.dtype(precond_dtype))
        if self.precond_dtype is not None:
            if self._linsolve is not pcg:
                raise ValueError("mixed preconditioning currently requires PCG")
            if self.precond_dtype != np.dtype(np.float32):
                raise ValueError("precond_dtype currently supports only float32")
            if self.precond_dtype.itemsize >= self.dtype.itemsize:
                raise ValueError(
                    "precond_dtype must be a floating dtype narrower than dtype")

    def _step_operators(self, fields, inv_vdt, groups, bcf=_CURRENT):
        """Build physical FP64 operators and optional FP32 preconditioners.

        ``bcf`` (G, *grid) boundary coefficients reach the group operators as
        ``bcf=bcf[g]``; by default those of the problem_at state the fields
        were last built from."""
        xp = self.xp
        if bcf is _CURRENT:
            bcf = self._bcf_now
        limits = [{**limit, **wall} for limit, wall in zip(
            _axial_limits(self.axial_diffusion_limit, groups, self.grid),
            cavity_groups(self.cavity, groups, self.grid))]
        ops = [self.group_operator(
            xp, self.grid, fields.diffusion[g],
            fields.removal[g] + inv_vdt[g], bc=self.bc,
            active=self.active, mask_bc=self.mask_bc, **self._op_kwargs,
            **({} if bcf is None else {"bcf": bcf[g]}), **limits[g])
            for g in range(groups)]
        if (getattr(ops[0], "symmetric", True) is False
                and self._linsolve is pcg):
            raise ValueError(f"{type(ops[0]).__name__} is not symmetric here "
                             "(e.g. a non-orthogonal mesh): use linear_solver='gmres'")
        full = [neumann_preconditioner(
            op.apply, op.inv_diag, self.precond_degree) for op in ops]
        if self.precond_dtype is None:
            return ops, full, None, 0

        low_ops = [self.group_operator(
            xp, self.grid,
            xp.asarray(fields.diffusion[g], dtype=self.precond_dtype),
            xp.asarray(fields.removal[g] + inv_vdt[g],
                       dtype=self.precond_dtype),
            bc=self.bc, active=self.active, mask_bc=self.mask_bc,
            **self._op_kwargs, **({} if bcf is None else {"bcf": bcf[g]}), **limits[g])
            for g in range(groups)]
        safe = all(bool(xp.all(xp.isfinite(op.inv_diag)))
                   and bool(xp.all(op.inv_diag > 0.0)) for op in low_ops)
        if not safe:
            # Coefficients outside the low dtype's range must never poison the
            # FP64 recurrence. Retain the physical preconditioner instead.
            return ops, full, None, 1
        mixed = [mixed_precision_preconditioner(
            op.apply, op.inv_diag, self.precond_degree, self.dtype)
            for op in low_ops]
        return ops, mixed, full, 0

    def _group_batch(self, fields, phi, G):
        r"""Stacked group data for the batched source assembly, or None.

        The same trade ``_PowerIterationSolver._make_group_batch`` makes for the
        steady outer loop, applied to the *step* fixed point -- which needs it
        more, because it assembles a right-hand side per group per Gauss-Seidel
        subsweep per sweep, and a step near criticality takes many sweeps. The
        per-(g, g') in-scatter loop is two kernels and a full-size temporary per
        pair, i.e. O(G^2) launches per subsweep; stacking the scattering matrix
        into (G, G, \*grid) and the fluxes into (G, \*grid) lets one kernel walk
        a whole row, taking that to O(G).

        Returned only on GPU and only for G >= 3 with room for the stack, for
        the reasons given there: on CPU the sparse loop is strictly better
        because it skips absent couplings instead of multiplying materialized
        zeros. The returned ``phi`` is the flux array the caller must then work
        through -- group entries are *views* into it, so the batched kernel sees
        each group solve's result without a restack.
        """
        xp = self.xp
        if not kernels.use_fused(xp, "groups") or G < 3:
            return None
        ref = phi[0]
        nbytes = G * G * ref.size * ref.dtype.itemsize
        try:
            free = xp.cuda.Device().mem_info[0]
        except Exception:
            free = 0
        if free and nbytes > free // 8:
            return None                       # not worth the footprint
        return {"phi": xp.stack(phi), "fsrc": xp.zeros_like(ref),
                **self._batch_fields(fields, G, ref)}

    def _batch_fields(self, fields, G, ref):
        """The cross-section half of the batch -- rebuilt whenever Fields is."""
        xp = self.xp
        return {"scatter_to_from": scatter_stack(xp, fields.sigma_s, G, False,
                                   ref.shape, ref.dtype),
                "production_weights": xp.stack([fields.nu_sigma_f[g] for g in range(G)])}

    def _unpack(self, spec):
        """problem_at's return as a :class:`~garnet.problem_state.ProblemState`
        (materials, material_map, mix_material, mix_weight, bcf): the blend
        defaults to the static one, the boundary coefficients to None, a
        given bcf must be (G, *grid.shape)."""
        return normalize_problem(spec, default_mix=(self.mix_material, self.mix_weight),
                                 grid_shape=tuple(self.grid.shape))

    def _loop_solve(self, t_end: float, dt: float, tol_step: float = 1e-6,
              max_sweeps: int | None = None, anderson_depth: int | None = None,
              scatter_subsweeps: int | None = None,
              steady_kwargs: dict | None = None,
              initial_steady: Result | None = None,
              initial_precursors=None,
              rebalance: bool | None = None,
              linsolve_kwargs: dict | None = None,
              reuse_krylov_workspaces: bool | None = None,
              step_solver: str | None = None,
              multigroup_kwargs: dict | None = None,
              time_scheme: str = "backward-euler",
              time_weight: float | None = None,
              ftm_kwargs: dict | None = None,
              bdf_restart_times=None,
              bdf_startup: str = "uniform",
              step_alignment_times=None,
              adaptive_bdf: dict | None = None,
              max_feedback_iterations: int = 12,
              verbose: bool = False,
              adaptive_ftm: dict | None = None,
              step_driver: str | None = None,
              _march_only: bool = False) -> TransientResult:
        """March from the steady state at t=0 to ``t_end``.

        dt : one constant step width, or an explicit sequence of positive
            widths summing to ``t_end``. A sequence activates nonuniform BDF
            coefficients and supports event-aligned CPU studies.

        tol_step : stopping tolerance of the within-step fixed point. A step is
            accepted when the RELATIVE CHANGE between successive fission-source
            iterates and the relative AMPLITUDE error estimated by whole-core
            balance (``|f - 1|`` of the rebalance) are both below it. The
            second test matters near criticality, where the source change
            understates the amplitude error by 1 / (1 - k_prompt), ~150x on
            the HP-MR. Measured on the 11-group HP-MR (2D refine 2, the
            ``hpmr_transient_bench`` absorption step, 6 steps of dt = 0.02 s,
            rebalanced Picard), the P(end) error against tol_step 1e-10 at
            tol_step 1e-5 / 1e-6 / 1e-7 / 1e-8 is 4.7e-5 / 8.3e-6 / 8.0e-7 /
            8.0e-8, about 8 x tol_step, at 12 / 20 / 30 / 40 sweeps a step.

            Before 2026-10-30 the change test stood alone and the rebalance
            stopped below ``10 * tol_step``. The same ladder then gave errors
            of ~300 x tol_step at up to 220 sweeps a step, and a slow step
            could be accepted unchanged at any tol_step, because the first
            sweep's group solves returned the warm start untouched (audit O12).

            The amplitude error is measured against the delayed source D
            rather than the whole fixed source Fx: the step stops when
            ``|f - 1| < tol_step * D / Fx`` (see ``_amplitude_tolerance``).
            For dt well below the prompt time Lambda / beta, Fx / D grows
            like 1 / dt, and so does the power error a fixed amplitude
            tolerance leaves. Before 2026-12 the error at the default
            tol_step then ROSE as dt was halved (12^3 point-kinetics core,
            +0.5 $, 0.5 s, backward Euler: 2.9e-4 / 2.7e-4 / 3.1e-4 at
            dt 0.1 / 0.05 / 0.0125 ms); it now halves with dt (2.86e-4 /
            1.43e-4 / 7.2e-5 at 0.1 / 0.05 / 0.025 ms) for 1.1-1.9x the
            sweeps. For dt >> Lambda / beta, Fx ~ D and nothing changes.

        anderson_depth : number of past fission-source iterates retained by the
            Anderson acceleration of the within-step fixed point (window m+1 for
            m residual differences). Depth 1 disables it (plain Picard).

            On a stiff, stateful group sweep its iterate change can be smaller
            than the true fixed-point residual. Before accepting convergence,
            the solver therefore performs one unaccelerated confirmation sweep;
            after a failed confirmation the Anderson history is kept (the
            confirmation pair is appended to it) rather than restarted.

        rebalance : enforce whole-core neutron balance on each iterate by
            rescaling the fission source (see the derivation at the call site).
            Removes the fundamental AMPLITUDE error, which is the slow mode
            near criticality: 4.5x fewer iterations than plain Picard at an
            answer that agrees to 1.2e-6. Does NOT combine with Anderson -- the
            correction is a rational function of S, so the map stops being
            affine and Anderson's premise fails. Default (None): off, except
            with ``precursor_flow``, where the drift's lagged transport slows
            the amplitude mode and the rebalance (which carries the drift's
            linear part in its emission weight) halved the sweeps (372
            against 784 on the 1-D salt slab, 2026-12-11).
        linsolve_kwargs : extra keyword arguments forwarded to every inner
            linear solve. The one that matters on GPU is ``check_every``: PCG's
            convergence test is a device->host reduction, i.e. a full pipeline
            stall, and at the default of 1 there is one per CG iteration. The
            group solves here run at a *loose*, sweep-adaptive rtol and so take
            few iterations, which makes that stall a large fraction of each
            solve -- see ``examples/hpmr_transient_bench.py``. Costs at most
            ``check_every - 1`` extra iterations per solve, so keep it well
            below the typical iteration count.
        reuse_krylov_workspaces : keep one persistent PCG vector workspace per
            energy group. This removes repeated solver-vector allocation and
            lets garnet operators write ``A p`` directly into stable storage,
            which is required by the CUDA-graph path. It does not change the
            equations, stopping rule, or iteration count. Disable it for an
            allocationful A/B comparison. Non-CG solvers ignore this option.
        step_solver : ``"monolithic"`` or ``"fixed-point"``. The former forms
            the precursor-eliminated implicit equations of the step as one
            matrix-free multigroup system and solves them with flexible GMRES,
            using inexact energy-group PCG sweeps as a right preconditioner;
            the latter iterates on the fission source. None (default since
            2026-12-29): monolithic, unless a setting of the fixed point is
            given (``max_sweeps`` (200), ``anderson_depth`` (5),
            ``scatter_subsweeps``, ``rebalance``, ``linsolve_kwargs``,
            ``reuse_krylov_workspaces``, ``step_driver``), or the solver has a
            ``precond_dtype`` or ``symmetric_operator=False``, which
            monolithic steps do not take, or a single-precision ``dtype``. On 133 runs of 5 steps (named and random
            cores, step widths from 1e-5 to 10 s) every monolithic step
            converged, in at most 86 iterations; the fixed point with
            default settings failed in 22 runs. It keeps up to
            ``2 restart`` multigroup fluxes in memory.
        multigroup_kwargs : expert controls for ``step_solver="monolithic"``:
            ``scatter_sweeps`` (default 3), ``inner_rtol`` (1e-3),
            ``inner_maxiter`` (300), ``precond_degree`` (the solver setting),
            ``rtol`` (default ``0.1*tol_step``), ``restart`` (30), and
            ``maxiter`` (300). ``energy_anderson=1`` applies a depth-one
            Anderson update between energy-group subsweeps; this dynamically
            removes the dominant group-coupling error mode without an extra
            fine operator application. ``inner_fixed_relaxations=1`` replaces
            tolerance-based group PCG by deterministic polynomial corrections
            without reduction synchronizations; it is a GPU experiment, not a
            CPU recommendation. ``coarse_correction=True`` computes one initial
            adjoint and adds an adjoint-weighted rank-one amplitude correction;
            this has startup cost and is intended for longer runs. Advanced
            coupled/IQS drivers that already own a compatible adjoint may pass
            it as ``coarse_adjoint`` and avoid the extra eigen solve. Lagged
            fission is intentionally not exposed:
            CPU HP-MR gates found that it reduced outer iterations but raised
            total PCG work and wall time.
        time_scheme : ``"backward-euler"`` (default), ``"bdf2"`` through
            ``"bdf6"``, ``"ftm"`` (first order), ``"ftm2"`` (transformed
            trapezoidal neutrons), ``"ftm-bdf2"`` (transformed BDF2 for
            neutrons and precursors), or ``"crank-nicolson"``. BDF ramps from
            order one as history becomes available. Orders above two are
            opt-in because they are A(alpha)-stable rather than A-stable.
            With a constant ``dt``, BDF3--BDF6 are globally only second
            order: the BDF1/BDF2 startup steps (at t=0 and after each
            restart) run at full width and their local errors persist. Use
            ``bdf_startup="graded"``, ``adaptive_bdf``, or an explicit ``dt``
            schedule (e.g. from :func:`~garnet.timescheme.graded_bdf_widths`)
            to observe the scheme's order.
            Crank--Nicolson is first order for a perturbation applied at
            t=0: its first trapezoid half evaluates ``problem_at(0)``, the
            pre-step material from which the steady state was computed. Its
            second order applies to data continuous at t=0, and is kept
            across ``bdf_restart_times`` (the restart re-seeds F^n from the
            post-event fields). The theta-method takes any widths, as for
            the other schemes (2026-12-16: one rule for every method; the
            carried explicit half is rescaled to each width; observed CN
            order 2.01 on widths alternating 0.6 h / 1.4 h).
        time_weight : legacy theta-method weight; it cannot be combined with a
            named BDF scheme.
        ftm_kwargs : experimental frequency-transform controls (SP_N/SDP_N too):
            ``frequency=None`` estimates one shared rate from accepted neutron
            populations; a finite prescribed rate enables verification and
            zero-frequency controls. ``max_exponent=0.5`` bounds abs(omega*dt);
            unsafe estimates use actual BE for that step. FTM accepts fixed or
            explicit nonuniform schedules, but not ``adaptive_bdf``. Its heat
            source weight is available as ``solver.step_source_weight`` during
            feedback/on_step callbacks and in ``result.step_source_weights``.
            FTM2 preserves ordinary endpoint heat quadrature and does not
            transform the heat-transfer equation. Its research control
            ``precursor_production`` selects ``"linear-transformed"``
            (default), ``"linear-physical"`` or PARCS-style
            ``"quadratic-physical"`` production integration; the last starts
            and restarts as linear-physical and is reported per step in
            ``result.step_precursor_productions``. FTM-BDF2 also uses endpoint
            heat weights; its precursor update is a rational recurrence.
            It starts at order one and guards both historical exponents and
            abrupt width growth, reporting actual-BE fallbacks in the result.
        bdf_restart_times : known material/control discontinuities, each at a
            step end. The event endpoint belongs to the old smooth segment:
            ``problem_at(t_e)`` must return the pre-event (left-limit) state,
            as ``problem_at(0)`` does for a step at t=0. Flux and precursor
            history is discarded before the step *leaving* the event, which
            then uses BDF1 and ramps again (fixed and adaptive steps alike).
            Use this for abrupt drum frames, rod events, and feedback-law
            corners.
        bdf_startup : ``"uniform"`` (default) keeps the constant ``dt``.
            ``"graded"`` replaces it, for BDF3 and BDF4, by
            :func:`~garnet.timescheme.graded_bdf_widths`: steps from
            ``dt*(dt/t_end)**((q-1)/2)`` growing by 1.5 to ``dt`` at t=0 and
            after each ``bdf_restart_times`` event, so the order-ramping
            startup no longer caps the global order at two (smooth ramp:
            observed orders 2.97 and 4.19, against 2.09 and 2.00). Every
            graded step is an ordinary step, reported in ``result.times`` and
            to ``on_step``; ``t_end`` need not then be a multiple of ``dt``.
            BDF1 and BDF2 are refused (they keep their order at a constant
            ``dt``); BDF5 and BDF6 are refused,
            because they diverge on growing steps. It needs a scalar ``dt``
            and does not combine with ``adaptive_bdf`` (which grades by its
            error control) or ``step_alignment_times``. The model API's
            ``event_times`` reach it as ``bdf_restart_times`` with the
            scalar ``dt`` (2026-12-16), so it regrades after each event.
        adaptive_bdf : experimental BDF local-error controller. A dictionary
            with ``rtol`` (required in production; default 1e-3), optional
            ``atol``, ``min_dt``, ``max_dt``, ``safety``, ``min_factor``,
            ``max_factor``, ``max_rejections``, ``automatic_order``, and
            ``order_hysteresis``. ``rejection_strategy='half'`` reproduces the
            paper's factor-two retry; ``'error'`` scales rejected widths by
            the measured defect, capped by ``reject_max_factor``.
            ``error_norm='blockwise'`` (default) applies the predictor defect
            test to each flux group, precursor family and external field
            against its own scale and keeps the largest; ``'concatenated'``
            is the paper's Eq. (44) over the joined state, where the field
            with the largest values in its own units decides (audit O11). It uses
            ``dt`` as the
            initial width, aligns steps to ``bdf_restart_times`` and ``t_end``,
            and currently supports only scalar ``dt``, BDF1--BDF6, and the
            monolithic diffusion step. Rejected attempts do not advance flux,
            precursor, BDF, or ``on_step`` state. Flux and precursor fields
            are included in the error norm. A step with no accepted history
            (t=0 and after each restart) is tested against an explicit-Euler
            predictor using ``problem_at`` just after the start (the
            post-event right limit), an O(h**2) defect
            like later steps', so a fast prompt jump is resolved rather than
            rejected down to ``min_dt``. External ``adaptive_error_state``
            predictions are the caller's: a constant startup prediction
            there is still an O(h) defect. With automatic order enabled,
            candidate orders ``q-1/q/q+1`` compete by safe proposed width,
            each scored by the defect an order-k step of this width would
            show (``BDF.error_constants``); the q+1 score removes the order-q
            corrector's own error first. Candidates that reach the largest
            width the next step may take (``max_dt`` or the next stop) are
            ranked by their defect at that width, and while the history is
            too short to score q+1 (t=0 and after each restart) the order
            ramps as with a fixed maximum (audit O15). A coupled driver may
            add its state through
            ``adaptive_error_state`` and ``adaptive_order_error_state``.
        adaptive_ftm : experimental physical-state step-doubling controller
            for ``ftm2`` and ``ftm-bdf2``. Supports the width/tolerance controls
            above, excluding automatic order selection. Defaults to rtol=1e-3,
            max_factor=1.2 and error-based rejection. One full step and two
            half steps compare each physical flux group and precursor family
            in an active-volume weighted RMS norm, taking the maximum block
            error with no Richardson divisor. The two-half-step state is
            committed once per macro endpoint; all three solves are counted.
            Rejections restore physical, frequency and recurrence history.
            Scalar dt and monolithic stepping are required. External feedback
            and thermal integration are not supported by this controller.
            Optional ``output_rtol`` and ``output_atol`` (default zero) also
            test the first half-step state and power against the macro-endpoint
            chord. This restricts widths for linear output using an O(h**2)
            defect, without another solve. These local checks do not bound
            accumulated error or certify every point inside the interval.
            ``estimator='history'`` experimentally skips the full step on
            smooth second-order histories, comparing the fine endpoint with
            a quadratic physical-history prediction. Startup, event resets,
            guarded width ratios and BE fallbacks retain step doubling.
            ``'history-audit'`` records this prediction on step-doubling
            trials while retaining the reference acceptance decisions.
            The default remains ``'step-doubling'``.
        step_alignment_times : optional interior endpoints that an adaptive
            schedule must hit exactly without discarding BDF history. Use
            ``bdf_restart_times`` instead when the solution or coefficients
            are discontinuous and history must also be reset.
        scatter_subsweeps : Gauss-Seidel passes over the groups per fixed-point
            evaluation (fission source held fixed). With downscatter only, one
            ordered pass is exact, so extra passes are pointless; with
            *upscatter* a single pass leaves the evaluation dependent on the
            incoming flux iterate, and Anderson -- which assumes the sweeps it
            mixes sample a fixed map G(S) -- loses most of its acceleration
            (C5G7's 7-group water: ~450 sweeps instead of ~10). A few passes
            restore an (almost) pure G(S). None (default) auto-selects: 3 when
            any upscatter coupling exists, else 1.

            **On a strongly-upscattering multigroup core the auto-selected 3 is
            far too few, and this is the dominant cost knob in the whole solver.**
            Measured on the 11-group HP-MR (+0.5 $ step, dt = 0.02 s,
            rebalance=True), sweeps and total CG for one step:

                subsweeps   3      4      5      6      8
                refine 2  248/35689 144/23421 43/7661 27/5285 25/5536
                refine 3  247/52864 144/34609 30/8068 26/7583 25/8254

            Going from 3 to 6 is **~7x fewer CG iterations and ~3x less wall
            time, at roughly half the error** -- the optimum sits at 6 with a
            5-8 plateau, identically at both mesh sizes. Note the 4->5
            transition is a cliff, not a gradient: below a threshold the group
            cascade cannot propagate within one fixed-point evaluation and the
            outer iteration is left to carry it, which is what produces the
            hundreds of sweeps the auto default has been paying.

            The auto rule is deliberately left at 3 because it is shared with
            the C5G7-TD and TWIGL validations, which have not been re-measured;
            the HP-MR benchmark harness passes 6 explicitly. Raising the default
            is the right change once those are checked.
        step_driver : who iterates the fixed-point step. ``"shared"`` (the
            default, 2026-12-29): the transport steppers' driver
            (:class:`garnet._step_kernel.FixedPointDriver`). ``"own"``: this
            loop's iteration, the default until then, kept for one release;
            the FTM schemes then run on the frozen loop. The two are the same
            iteration, except where the driver's safeguards act
            (``result.step_driver_counts``): with ``anderson_depth=1`` it
            switches a Picard 2-cycle to Anderson over two pairs and relaxes
            an overshooting rebalance; with ``anderson_depth >= 2`` it gives
            up, for the rest of the step, a rebalance that does not apply (a
            prompt-supercritical step). A monolithic step has no such
            iteration: naming ``"shared"`` with it is refused.
        """
        xp, kin = self.xp, self.kinetics
        beta, lam = kin.beta, kin.decay
        scheme = make_time_scheme(time_scheme, time_weight, ftm_kwargs=ftm_kwargs)
        is_ftm = isinstance(scheme, FrequencyTransform)
        step_solver = _default_step_solver(
            self, step_solver, max_sweeps=max_sweeps, anderson_depth=anderson_depth,
            scatter_subsweeps=scatter_subsweeps, rebalance=rebalance,
            linsolve_kwargs=linsolve_kwargs, step_driver=step_driver,
            reuse_krylov_workspaces=reuse_krylov_workspaces)
        if step_solver not in ("fixed-point", "monolithic"):
            raise ValueError("step_solver must be 'fixed-point' or 'monolithic'")
        max_sweeps = 200 if max_sweeps is None else max_sweeps
        anderson_depth = 5 if anderson_depth is None else anderson_depth
        reuse_krylov_workspaces = reuse_krylov_workspaces in (None, True)
        drift = None
        if getattr(self, "precursor_flow", None) is not None:
            # Moving fuel (garnet.precursor_drift; plan: "Future: moving
            # precursors"): the BDF-form and theta-method precursor
            # recursions, inside the fixed-point sweep or eliminated into the
            # monolithic operator. FTM integrates a local precursor ODE.
            if not (type(scheme) is TimeScheme
                    or isinstance(scheme, (BDF, ThetaMethod))):
                raise Unsupported(
                    f"precursor drift supports backward Euler, BDF and the theta-method, "
                    f"not {scheme.name!r}")
            if adaptive_ftm is not None:
                raise Unsupported("precursor drift does not support adaptive_ftm")
            if kin.chi_delayed is None:
                raise ValueError("precursor drift needs kinetics.chi_delayed: precursors "
                                 "carried out of the fuel emit with it, not a material chi")
            from .tri import TriGrid
            if not isinstance(self.grid, (Grid, TriGrid)):
                raise Unsupported("precursor drift: structured and triangular grids only")
            from .precursor_drift import DriftCoupling
            drift = DriftCoupling(self.precursor_flow, self.grid, self.active, kin,
                                  xp, self.dtype)
        # None: rebalance the steps whose field moves (precursor drift) only
        rebalance = None if rebalance is None else bool(rebalance)
        step_owner = step_iteration = None
        if _shared_step_driver(step_driver, step_solver, adaptive_bdf, adaptive_ftm):
            from ._step_kernel import FixedPointDriver
            step_owner = FixedPointOwner()
            step_iteration = FixedPointDriver(step_owner, tol_step=tol_step,
                                              max_sweeps=max_sweeps,
                                              anderson_depth=anderson_depth)
        if is_ftm and scheme.frequency_iterations:
            if step_solver != "monolithic" and step_iteration is None:
                raise ValueError("frequency refinement currently requires monolithic steps "
                                 "or step_driver='shared'")
            if self.feedback_iteration is not None:
                raise ValueError("frequency refinement with implicit feedback is not yet supported")
        if step_solver == "monolithic" and not self.symmetric_operator:
            raise ValueError("monolithic group preconditioning currently needs "
                             "symmetric within-group diffusion operators")
        if step_solver == "monolithic" and self.precond_dtype is not None:
            raise ValueError("monolithic steps do not yet use precond_dtype; "
                             "leave mixed preconditioning disabled")
        if self.feedback_iteration is not None:
            if step_solver != "monolithic":
                raise ValueError("implicit feedback_iteration currently requires "
                                 "step_solver='monolithic'")
            if self.xs_update_at is None:
                raise ValueError("feedback_iteration requires xs_update_at so "
                                 "each constituent iterate can rebuild fields")
            if int(max_feedback_iterations) < 1:
                raise ValueError("max_feedback_iterations must be positive")
        lin_kw = dict(linsolve_kwargs or {})
        if "workspace" in lin_kw:
            raise ValueError(
                "linsolve_kwargs['workspace'] is managed per energy group; "
                "use reuse_krylov_workspaces instead")
        if step_solver == "monolithic" and lin_kw:
            raise ValueError("linsolve_kwargs controls fixed-point group solves; "
                             "use multigroup_kwargs with step_solver='monolithic'")
        mg_kw = dict(multigroup_kwargs or {})
        allowed_mg = {"scatter_sweeps", "inner_rtol", "inner_atol",
                      "inner_maxiter", "precond_degree", "rtol", "atol",
                      "restart", "maxiter", "coarse_correction",
                      "coarse_adjoint", "energy_anderson",
                      "inner_fixed_relaxations"}
        unknown_mg = sorted(set(mg_kw) - allowed_mg)
        if unknown_mg:
            raise ValueError(f"unknown multigroup_kwargs: {unknown_mg}")
        # The schedule and the adaptive BDF controller are garnet.time_march's
        # (2026-12-11: the loop's own were retired; TransientSolver.solve and
        # DiffusionTransientStepper drive this step body from there), and since
        # 2026-12-29 the FTM family's step-doubling controller too.
        if adaptive_bdf is not None:
            raise ValueError("adaptive_bdf runs on garnet.time_march (TransientSolver.solve, "
                             "DiffusionTransientStepper): the loop's own BDF controller "
                             "is retired")
        if bdf_startup != "uniform":
            raise ValueError("bdf_startup is garnet.time_march's schedule: this step body "
                             "takes the widths it is given")
        if adaptive_ftm is not None:
            raise ValueError("adaptive_ftm runs on garnet.time_march (TransientSolver.solve, "
                             "DiffusionTransientStepper): AdaptiveDoublingMarch")
        target_times, step_widths = _step_schedule(t_end, dt)
        n_steps = len(step_widths)
        dt_step = (float(step_widths[0]) if n_steps else float(dt))
        # (2026-12-16: no refusal of the theta-method on explicit widths here:
        # ThetaMethod.prepare_step rescales its carried explicit half to a new
        # width, as the SP_N and S_N steppers use it; one width rule for every
        # method, review 2026-12-15 section 5)
        restart_steps = set()
        # those whose history restart_next has restarted already: not again in
        # the step, which after a restore would seed FTM2's derivative (and
        # the FTM population) from the discarded trial's fields and width
        history_restarted = set()
        if bdf_restart_times is not None:
            restart_times = np.asarray(bdf_restart_times, dtype=float)
            if restart_times.ndim != 1 or not np.all(np.isfinite(restart_times)):
                raise ValueError("bdf_restart_times must be a finite 1D sequence")
            for event in restart_times:
                matches = np.flatnonzero(np.isclose(
                    target_times, event, rtol=1e-12,
                    atol=1e-14 * max(1.0, abs(event))))
                if matches.size != 1:
                    raise ValueError(
                        f"BDF restart time {event:g} must coincide with a step end")
                # The event endpoint belongs to the old smooth segment
                # (problem_at(t_e) is its left limit), so history is
                # discarded before the step LEAVING it -- the adaptive
                # convention. Restarting the step that ends at the event
                # instead let the next BDF difference across the kink
                # (first order). Step numbers are one-based.
                restart_steps.add(int(matches[0]) + 2)
        if step_alignment_times is not None:
            alignment_times = np.asarray(step_alignment_times, dtype=float)
            if (alignment_times.ndim != 1
                    or not np.all(np.isfinite(alignment_times))):
                raise ValueError(
                    "step_alignment_times must be a finite 1D sequence")
            if np.any(alignment_times <= 0.0) or np.any(alignment_times >= t_end):
                raise ValueError(
                    "step_alignment_times must lie inside (0, t_end)")
            alignment_times = np.unique(np.sort(alignment_times))
            for event in alignment_times:
                if not np.any(np.isclose(
                        target_times, event, rtol=1e-12,
                        atol=1e-14 * max(1.0, abs(event)))):
                    raise ValueError(
                        f"step alignment time {event:g} must coincide "
                        "with a step end")
        scheme.prepare_step(1, dt_step)
        synchronize(xp)
        t0 = time.perf_counter()

        # --- initial condition: steady state, critically adjusted ------------
        mats, mmap, mix_m0, mix_w0, bcf0 = self._unpack(self.problem_at(0.0))
        self._bcf_now = bcf0
        # Mix arrays only reach solvers that were given them: pluggable
        # geometries (hex, ...) never see the kwargs in the default case.
        mix_kwargs = ({} if mix_m0 is None else
                      dict(mix_material=mix_m0, mix_weight=mix_w0))
        if bcf0 is not None:
            mix_kwargs["bcf"] = bcf0
        if self.axial_diffusion_limit is not None:
            mix_kwargs["axial_diffusion_limit"] = self.axial_diffusion_limit
        if self.cavity is not None:
            mix_kwargs["cavity"] = self.cavity
        # The t=0 steady state must be built with the SAME state-dependent
        # cross sections the first step will see, or the transient starts from
        # an equilibrium of a different problem and shows a spurious jump.
        upd0 = self.xs_update_at(0.0) if self.xs_update_at is not None else None
        initial_phase = (nullcontext() if self.phase_context is None else
                         self.phase_context("initial_eigen_solve"))
        with initial_phase:
            eig = self.eig_solver(self.grid, mats, mmap, bc=self.bc,
                                  device="cpu" if xp is np else "gpu",
                                  dtype=self.dtype,
                                  active=self.active, mask_bc=self.mask_bc,
                                  linear_solver=self.linear_solver,
                                  symmetric_operator=self.symmetric_operator,
                                  xs_update=upd0,
                                  **mix_kwargs)
            from .mesh import refuse_transient_discontinuity_factors
            refuse_transient_discontinuity_factors(eig)
            G = eig.n_groups
            delayed_emission = DelayedEmission(kin, G)
            if kin.velocities.shape[-1] != G:
                raise ValueError("kinetics.velocities must have one entry per group")
            n_mats = len(mats) if isinstance(mats, (list, tuple)) else 1
            for name, table in (("velocities", kin.velocities), ("beta", kin.beta)):
                if table.ndim == 2 and len(table) != n_mats:
                    raise ValueError(f"per-material kinetics.{name} must have one "
                                     f"row per entry of the materials list")
            drift_at_start = drift is not None and drift.moving(0.0)
            if drift_at_start:
                # the eigenproblem emits the drifting families' decay
                eig.delayed_drift = drift.eigen_hook(
                    map_kinetic_fields(eig.fields, kin, dt_step, self.dtype)[0],
                    eig.fields.chi, delayed_emission)
            if initial_steady is None:
                steady = eig.solve(
                    **(steady_kwargs or _start_tolerance(self.dtype, drift_at_start)))
            else:
                if not isinstance(initial_steady, Result):
                    raise TypeError("initial_steady must be a solver Result")
                if not initial_steady.converged:
                    raise ValueError("initial_steady must be converged")
                if (not np.isfinite(initial_steady.k_eff)
                        or initial_steady.k_eff <= 0.0):
                    raise ValueError("initial_steady.k_eff must be finite and positive")
                initial_flux = xp.asarray(initial_steady.flux, dtype=self.dtype)
                expected = (G,) + tuple(self.grid.shape)
                if initial_flux.shape != expected:
                    raise ValueError(
                        f"initial_steady flux shape {initial_flux.shape} != {expected}")
                if not bool(xp.all(xp.isfinite(initial_flux))):
                    raise ValueError("initial_steady flux must be finite")
                steady = copy.copy(initial_steady)
                steady.flux = initial_flux.copy()
                eig.warn_of_rounding(initial_flux, steady.k_eff, stacklevel=4)
        if not steady.converged:
            raise RuntimeError(f"initial steady state did not converge: {steady}")
        k0 = steady.k_eff
        coarse_adjoint = None
        supplied_coarse_adjoint = mg_kw.get("coarse_adjoint")
        use_coarse = (bool(mg_kw.get("coarse_correction", False))
                      or supplied_coarse_adjoint is not None)
        if step_solver == "monolithic" and supplied_coarse_adjoint is not None:
            coarse_adjoint = xp.asarray(supplied_coarse_adjoint, dtype=self.dtype)
            expected = (G,) + tuple(self.grid.shape)
            if coarse_adjoint.shape != expected:
                raise ValueError(
                    f"coarse_adjoint shape {coarse_adjoint.shape} != {expected}")
            if not bool(xp.all(xp.isfinite(coarse_adjoint))):
                raise ValueError("coarse_adjoint must be finite")
        elif step_solver == "monolithic" and use_coarse:
            adjoint_phase = (nullcontext() if self.phase_context is None else
                             self.phase_context("initial_adjoint_solve"))
            with adjoint_phase:
                adjoint_kw = dict(steady_kwargs or
                                  {"tol_k": 1e-8, "tol_source": 1e-7})
                adjoint_kw.pop("adjoint", None)
                adjoint = eig.solve(adjoint=True, **adjoint_kw)
            if not adjoint.converged:
                raise RuntimeError("initial adjoint state did not converge")
            coarse_adjoint = xp.asarray(adjoint.flux, dtype=self.dtype)

        # Cylindrical grids: the power integral is always the metric-weighted
        # sum (physics, independent of the operator form), while the source
        # weight fed to the operators follows the operator itself -- the
        # volume-weighted SPD form wants a weighted source (.rhs_weight),
        # the divergence form and Cartesian grids take the source as-is.
        vol_w = _volume_weights(self.grid, xp, self.dtype)

        def total_power(src):
            return float(xp.sum(src if vol_w is None else src * vol_w))

        fields = eig.fields
        # the steady solver's operators are not needed again; the run's own marker
        # remembers that a step has warned of its rounding
        eig, run = None, types.SimpleNamespace()
        scalar = self.dtype.type

        beta, inverse_velocity_dt = map_kinetic_fields(fields, kin, dt_step, self.dtype)
        a0 = scheme.a0(1)
        time_diagonal, time_history_weight = time_weights(
            scheme, 1, inverse_velocity_dt, transformed=is_ftm)
        population_mass = [dt_step * theta for theta in inverse_velocity_dt] if is_ftm else None

        phi = [steady.flux[g].copy() for g in range(G)]
        ftm_active = (xp.asarray(self.active, dtype=bool)
                      if is_ftm and self.active is not None else None)
        if ftm_active is not None:
            for p in phi:
                p[~ftm_active] = 0.0
        # On GPU the group loops below collapse into one kernel per row; `phi`
        # then aliases the rows of a single (G, *grid) array so the batched
        # kernel always reads the current Gauss-Seidel iterate.
        batch = self._group_batch(fields, phi, G)
        if batch is not None:
            phi = [batch["phi"][g] for g in range(G)]

        def compute_fission_source(phi_by_group):
            """Sum_g nuSigma_f,g phi_g, batched into one kernel when available."""
            if batch is None:
                return fields.fission_source(phi_by_group)
            # The batched kernel reads the STACK, not the argument -- they are
            # the same storage only for the solver's own `phi`, whose entries
            # are views into it. Called with any other flux list it would
            # silently return the wrong field, so refuse instead.
            if phi_by_group is not phi:
                raise AssertionError("batched fission_source takes the aliased "
                                     "flux list; got a different one")
            # Accumulated into a persistent buffer; every caller divides by k0
            # straight away, which allocates, so the buffer is never aliased.
            out = batch["fsrc"]
            out.fill(0)
            return kernels.group_accumulate(xp, out, batch["production_weights"], batch["phi"])

        fission_source = compute_fission_source(phi) / k0
        scale = 1.0 / total_power(fission_source)            # P(0) = 1
        for g in range(G):
            phi[g] *= scale
        fission_source = fission_source * scale
        if initial_precursors is None and drift is not None and drift.moving(0.0):
            # the drifting equilibrium (lambda + U) C = beta S, loop closed
            precursors = drift.initial(beta, fission_source)
        elif initial_precursors is None:
            # Per-material beta is a mapped device field: a host scalar cast
            # would fail on CuPy (and a NumPy-scalar decay would promote FP32).
            precursors = [(beta[i] / float(lam[i]) if kin.beta.ndim == 2
                           else scalar(beta[i] / lam[i])) * fission_source
                          for i in range(kin.n_families)]  # equilibrium
        else:
            supplied = xp.asarray(initial_precursors, dtype=self.dtype)
            expected = (kin.n_families,) + tuple(self.grid.shape)
            if supplied.shape != expected:
                raise ValueError(
                    f"initial_precursors shape {supplied.shape} != {expected}")
            if not bool(xp.all(xp.isfinite(supplied))):
                raise ValueError("initial_precursors must be finite")
            if bool(xp.any(supplied < 0.0)):
                raise ValueError("initial_precursors must be non-negative")
            precursors = [supplied[i].copy() for i in range(kin.n_families)]
        if drift is not None and drift.delay is None and not drift.inlet_trace:
            # supplied precursors, or a field at rest at t = 0 (the local
            # equilibrium, bit for bit): the loop starts from their outlet
            drift.start_from(precursors)
        if ftm_active is not None:
            for c in precursors:
                c[~ftm_active] = 0.0

        # Retain independent flux snapshots: the batched group path updates
        # its stack in place, so views would overwrite the BDF history.
        flux_scheme = scheme
        flux_scheme.start([p.copy() for p in phi])

        def neutron_population():
            # One host scalar transfer for FTM only. Constant cell volumes
            # cancel from the logarithmic rate; cylindrical radial metrics
            # remain necessary, just as for the physical power integral.
            population = population_mass[0] * phi[0]
            for g in range(1, G):
                population = population + population_mass[g] * phi[g]
            if ftm_active is not None:
                population = xp.where(ftm_active, population, 0.0)
            return total_power(population)

        if is_ftm:
            scheme.observe_population(neutron_population())
        precursor_history = [precursors]
        previous_fission_source = fission_source
        # The recurrence consumes q precursor states, while its degree-q LTE
        # predictor consumes q+1. Keep the same one-extra-state convention as
        # BDF's flux history.
        history_limit = int(getattr(scheme, "max_order", 1)) + 1

        removed_delayed_fractions = scheme.precursor_bcoef(1, beta, lam, dt_step)

        def fission_weights():
            return delayed_emission.fission_weights(
                removed_delayed_fractions, fields.chi)

        fission_emission_weights = fission_weights()
        total_emission_weight = sum(fission_emission_weights)

        def delayed_source_by_group(step, step_width):
            family_sources = scheme.precursor_decayed(
                step, precursor_history, previous_fission_source, beta, lam,
                step_width)
            return delayed_emission.project(family_sources, fields.chi)

        ops, preconds, fallback_preconds, setup_fallbacks = \
            self._step_operators(fields, time_diagonal, G)
        if (step_solver == "monolithic" and getattr(ops[0], "symmetric", True) is False
                and not hasattr(ops[0], "symmetric_part")):
            raise ValueError("monolithic steps with non-symmetric group operators need "
                             "their symmetric_part for the preconditioner")
        operator_rebuilds = 1
        time_coefficient_key = getattr(scheme, "coefficient_key", None)
        workspaces = (pcg_workspaces(ops, phi)
                      if (step_solver == "fixed-point"
                          and reuse_krylov_workspaces and self._linsolve is pcg)
                      else None)
        rhs_weight = getattr(ops[0], "rhs_weight", None)

        def neutron_rates(source, probe=None):
            """Physical neutron RHS F_g(u^n, C^n) with the current fields.

            Subtract the time shift from the existing spatial operators rather
            than building another set. This also handles non-equilibrium
            supplied precursors and geometric RHS weights at a restart.
            ``probe`` = (fields, operators, time shift, beta) evaluates the
            same state with other materials.
            """
            data, operators, shift, delayed = ((fields, ops, time_diagonal, beta)
                                               if probe is None else probe)
            weight = getattr(operators[0], "rhs_weight", None)
            rates = []
            for g in range(G):
                rhs = data.chi[g] * source
                for i in range(kin.n_families):
                    spectrum = delayed_emission.spectrum(i, g, data.chi)
                    rhs = rhs + spectrum * (float(lam[i])*precursors[i] - delayed[i]*source)
                for source_group in range(G):
                    scatter = data.sigma_s[source_group][g]
                    if source_group != g and scatter is not None:
                        rhs = rhs + scatter * phi[source_group]
                loss = operators[g].apply(phi[g])
                if weight is not None:
                    loss = loss / weight
                rates.append(rhs - loss + shift[g]*phi[g])
            return rates

        def physical_derivative(rates, inverse_speed):
            """du/dt per group from the neutron rates (1/v) du/dt."""
            derivatives = [rate / inverse for rate, inverse in zip(rates, inverse_speed)]
            if ftm_active is not None:
                derivatives = [xp.where(ftm_active, d, 0.0) for d in derivatives]
            return derivatives

        def seed_exponential_derivative():
            """Seed FTM2's physical neutron derivative from accepted fields."""
            if not isinstance(scheme, ExponentialTheta):
                return
            scheme.seed_derivative(physical_derivative(neutron_rates(fission_source),
                                                       population_mass), beta)

        def startup_rates(t_start, step_width):
            """Right-limit rates at an accepted state with no BDF history.

            A single accepted state supports only a constant predictor, whose
            defect u^{n+1} - u^n is O(h): at t=0 and after every restart the
            controller rejected fast-neutron steps down to min_dt. Explicit
            Euler restores an O(h**2) defect, comparable with later BDF
            predictor defects, but needs F(t_start+, u^n): problem_at(t_start)
            is the pre-event state (F = 0 at t=0), while the endpoint
            operator misses dF/dt on a ramp. The materials are therefore
            probed just after t_start, with the accepted feedback state. This
            costs one field/operator setup per startup, not per attempt.
            """
            probe_time = t_start + 1e-6 * step_width
            p_mats, p_map, p_mix, p_weight, p_bcf = self._unpack(self.problem_at(probe_time))
            data = _masked_fields(xp, self.grid, p_mats, p_map, self.dtype,
                                  self.active, mix_material=p_mix,
                                  mix_weight=p_weight, xs_update=last_upd)
            delayed, shift = map_kinetic_fields(data, kin, step_width, self.dtype)
            operators = self._step_operators(data, shift, G, bcf=p_bcf)[0]
            source = data.fission_source(list(phi)) / k0
            return dict(
                time=t_start, source=source, beta=delayed,
                rates=neutron_rates(source, (data, operators, shift, delayed)),
                inverse_speed=[theta * step_width for theta in shift],
                precursors=list(precursors), flux=[p.copy() for p in phi])

        def startup_prediction(start, step_width):
            """Explicit-Euler flux/precursor prediction from startup_rates."""
            predicted_flux = [u + (step_width * rate) / inverse
                              for u, rate, inverse in zip(
                                  start["flux"], start["rates"], start["inverse_speed"])]
            predicted_precursors = [
                c + step_width * (start["beta"][i] * start["source"]
                                  - float(lam[i]) * c)
                for i, c in enumerate(start["precursors"])]
            if drift is not None and drift.moving(start["time"]):
                # the drift's share of dC/dt: -(U C - b_in C_in)
                rates = drift.transport_rates(start["time"], start["precursors"])
                predicted_precursors = [c - step_width * r
                                        for c, r in zip(predicted_precursors, rates)]
            return predicted_flux, predicted_precursors

        def drift_delayed_sources():
            """Moving fuel: set the drift up for the step ending at t and
            return its source-free delayed source D(0); the part linear in S
            joins the sweep (fixed point) or the operator (monolithic)."""
            if isinstance(scheme, ThetaMethod):
                drift.prepare_step(t, None, dt_step, precursor_history[0], beta,
                                   removed_delayed_fractions, rhs_weight, theta=scheme.w,
                                   previous=(previous_fission_source, beta))
            else:
                drift.prepare_step(
                    t, scheme.a0(n), dt_step,
                    (scheme._history(precursor_history, n) if isinstance(scheme, BDF)
                     else scheme._history(precursor_history)),
                    beta, removed_delayed_fractions, rhs_weight)
            return drift.delayed(None, fields.chi, delayed_emission)

        def drift_linear(source):
            return drift.linear(source, fields.chi, delayed_emission)

        seed_exponential_derivative()
        startup = None
        monolithic_step = None
        monolithic_workspace = None
        monolithic_workspace_bytes = 0
        coarse_setups = 0
        last = (mats, mmap, mix_m0, mix_w0, bcf0)
        last_upd = upd0

        # sigma_s is indexed [g_from][g_to]: any coupling above the diagonal
        # is upscatter, which one ordered Gauss-Seidel pass cannot resolve.
        has_upscatter = any(fields.sigma_s[source_group][target_group] is not None
                            for target_group in range(G) for source_group in range(target_group + 1, G))
        n_sub = (int(scatter_subsweeps) if scatter_subsweeps
                 else (_UPSCATTER_SUBSWEEPS if has_upscatter else 1))

        times = [0.0]
        power = [1.0]
        inner_total = 0
        step_its: list[int] = []
        time_orders: list[int] = []
        feedback_its: list[int] = []
        accepted_widths: list[float] = []
        source_weights: list[float] = []
        frequencies: list[float] = []
        frequency_refinements: list[int] = []
        frequency_log_defects: list[float | None] = []
        ftm_fallback_reasons: list[str] = []
        precursor_productions: list[str | None] = []
        def accepted_flux_copy():
            """Snapshot handed to on_step; the solver overwrites its flux next step.

            The GPU multigroup path owns one contiguous (G, *grid) stack, so one
            array copy suffices. A leading-axis array remains iterable exactly
            like the legacy list, so ``for p in flux`` callbacks keep working.
            """
            if batch is not None:
                return batch["phi"].copy()
            return [p.copy() for p in phi]

        def commit_time_diagnostics():
            source_weights.append(self.step_source_weight)
            if is_ftm:
                frequencies.append(scheme.frequency)
                frequency_refinements.append(scheme.frequency_refinements)
                frequency_log_defects.append(scheme.frequency_log_defect)
                ftm_fallback_reasons.append(scheme.fallback_reason)
                precursor_productions.append(getattr(scheme, "step_production", None))
                population = neutron_population()
                if not provisional and (not np.isfinite(population) or population <= 0.0):
                    raise RuntimeError(
                        "FTM produced a non-positive or non-finite neutron population; "
                        "reduce the step width")
                scheme.observe_population(population)

        # ---- per-step rebuilds (one copy each; called from the main loop, the
        # FTM frequency refinement and the implicit-feedback repeats) --------
        def load_fields(mats, mmap, mix_m, mix_w, upd):
            """New Fields for this material spec and feedback update; the
            batch's cross-section half follows (its flux stack is state and
            survives)."""
            nonlocal fields
            fields = _masked_fields(xp, self.grid, mats, mmap, self.dtype,
                                    self.active, mix_material=mix_m,
                                    mix_weight=mix_w, xs_update=upd)
            if batch is not None:
                batch.update(self._batch_fields(fields, G, batch["fsrc"]))

        def map_kinetics():
            """Kinetics mapped onto the fields at the current width dt_step."""
            nonlocal beta, inverse_velocity_dt, population_mass
            beta, inverse_velocity_dt = map_kinetic_fields(fields, kin, dt_step, self.dtype)
            if is_ftm:
                population_mass = [dt_step * theta for theta in inverse_velocity_dt]

        def rebuild_step_operators():
            """Time weights, the time-shifted group operators and the
            precursor-elimination emission weights of step n."""
            nonlocal time_diagonal, time_history_weight, ops, preconds
            nonlocal fallback_preconds, operator_rebuilds, setup_fallbacks
            nonlocal rhs_weight, monolithic_step, removed_delayed_fractions
            nonlocal fission_emission_weights, total_emission_weight
            time_diagonal, time_history_weight = time_weights(
                scheme, n, inverse_velocity_dt, transformed=is_ftm)
            (ops, preconds, fallback_preconds,
             setup_count) = self._step_operators(fields, time_diagonal, G)
            operator_rebuilds += 1
            setup_fallbacks += setup_count
            rhs_weight = getattr(ops[0], "rhs_weight", None)
            monolithic_step = None
            removed_delayed_fractions = scheme.precursor_bcoef(n, beta, lam, dt_step)
            fission_emission_weights = fission_weights()
            total_emission_weight = fission_emission_weights[0]
            for gw in range(1, G):
                total_emission_weight = total_emission_weight + fission_emission_weights[gw]

        def restart_history():
            """Discard the multistep history before the first step leaving a
            discontinuity: restart the carried field from the accepted flux
            (FTM: population and, for FTM2, the physical derivative)."""
            nonlocal precursor_history, previous_fission_source
            flux_scheme.start([p.copy() for p in phi])
            if is_ftm:
                scheme.observe_population(neutron_population())
            seed_exponential_derivative()       # FTM2 only (returns otherwise)
            precursor_history = [precursors]
            previous_fission_source = fission_source

        def commit_march(new_precursors):
            """Accept the step's march state: precursors into the history,
            the source for the next step's theta / FTM terms, the flux into
            the time scheme's history."""
            nonlocal precursors, previous_fission_source
            precursors = new_precursors
            precursor_history.insert(0, precursors)
            del precursor_history[history_limit:]
            previous_fission_source = fission_source
            flux_scheme.push([p.copy() for p in phi])

        def record_step(iterations, feedback_iterations):
            """Traces of an accepted step, then the on_step observer -- the
            seam an external physics marches through: it sees the converged
            end-of-step flux and P(t)/P(0), and what it computes reaches the
            neutronics on the NEXT step via xs_update_at (operator splitting)."""
            step_its.append(iterations)
            feedback_its.append(feedback_iterations)
            time_orders.append(time_order_n)
            times.append(t)
            power.append(total_power(fission_source))
            if self.on_step is not None:
                self.on_step(t, accepted_flux_copy(), power[-1])

        n = 1
        external_target = None
        provisional = False                  # a controller's trial (set_provisional)
        # The march loop's body is step_once (one pass: one accepted step, or a
        # rejected / half-step trial). It runs in solve's scope -- every name it
        # binds is solve's (nonlocal), exactly as when it was the loop body.
        G_S = None
        _ = None
        a0_n = None
        accepted = None
        accepted_source = None
        amplitude = None
        anderson_used = None
        callback_phi = None
        carried_flux = None
        change = None
        change_prev = None
        coefficient_key = None
        confirming = None
        coupled_it = None
        delayed_sources = None
        delta = None
        denom = None
        dt_changed = None
        emission_total = None
        endpoint = None
        f = None
        fields_changed = None
        fixed_total = None
        hist = None
        mix_m = None
        mix_w = None
        next_dt = None
        order_changed = None
        outer_total = None
        phase = None
        phi_stack = None
        population = None
        predicted_precursors = None
        probe = None
        rtol = None
        rtol_floor = None
        spec = None
        start_source = None
        sweep = None
        t = None
        t_start = None
        theta_restart = None
        time_order_n = None
        trial_precursors = None
        upd = None
        w_delta = None

        def step_once():
            nonlocal G_S, _, a0, a0_n, accepted, accepted_source, amplitude
            nonlocal anderson_used, callback_phi, carried_flux, change, change_prev
            nonlocal coarse_setups, coefficient_key, confirming, coupled_it
            nonlocal delayed_sources, delta, denom, dt_changed, dt_step
            nonlocal emission_total, endpoint, f, fields_changed, fission_source
            nonlocal fixed_total, g, hist, inner_total, last, last_upd, mats, mix_m
            nonlocal mix_w, mmap, monolithic_step, monolithic_workspace
            nonlocal monolithic_workspace_bytes, n, next_dt, order_changed
            nonlocal outer_total, phase, phi_stack, previous_fission_source, rtol
            nonlocal rtol_floor, spec, start_source, sweep, t, theta_restart
            nonlocal time_coefficient_key, time_order_n, trial_precursors, upd
            nonlocal w_delta
            if external_target is not None:   # a stepper sets each step's end
                t, next_dt = external_target
            else:
                t = float(target_times[n - 1])
                next_dt = float(step_widths[n - 1])
            dt_changed = next_dt != dt_step
            dt_step = next_dt
            theta_restart = (n in restart_steps
                             and isinstance(flux_scheme, ThetaMethod))
            if n in restart_steps and n not in history_restarted:
                restart_history()
            scheme.prepare_step(n, dt_step)
            self.step_source_weight = scheme.source_integral_weight(dt_step)
            accepted_source = fission_source
            time_order_n = int(getattr(
                scheme, "order_at", lambda _n: scheme.order)(n))
            spec = self._unpack(self.problem_at(t))
            mats, mmap, mix_m, mix_w, _ = spec
            upd = self.xs_update_at(t) if self.xs_update_at is not None else None
            a0_n = scheme.a0(n)
            coefficient_key = getattr(scheme, "coefficient_key", None)
            order_changed = a0_n != a0 or coefficient_key != time_coefficient_key
            if order_changed:
                a0 = a0_n
                time_coefficient_key = coefficient_key
            # Rebuild on identity change of anything the fields depend on --
            # including the update itself, so a driver whose state has not moved
            # can hand back the SAME closure and skip the rebuild. That matters:
            # with a thermal step coarser than the neutronics step the
            # temperature (and hence the cross sections) is unchanged for most
            # steps, and rebuilding G operators for identical data is pure cost.
            fields_changed = (upd is not last_upd
                              or any(a is not b for a, b in zip(spec, last)))
            if fields_changed:
                phase = (nullcontext() if self.phase_context is None else
                         self.phase_context("operator_rebuild"))
                with phase:
                    load_fields(mats, mmap, mix_m, mix_w, upd)
                    last, last_upd = spec, upd
                    self._bcf_now = spec[4]

            # A BDF startup transition changes the time shift and precursor
            # elimination even if the spatial material fields are unchanged.
            if fields_changed or dt_changed:
                map_kinetics()
            if fields_changed or order_changed or dt_changed:
                rebuild_step_operators()

            if theta_restart:
                # The theta method has no multistep history, but its carried
                # field holds the (1-w) F^n half of the trapezoid. Re-seed it
                # with F^n and S^n evaluated at the event's right side, using
                # this step's endpoint fields (an O(h) approximation of
                # problem_at(t_e+), so the step stays second order). Psi = u
                # alone halved the step's increment (first order).
                start_source = compute_fission_source(phi) / k0
                flux_scheme.start(
                    [p.copy() for p in phi],
                    increment=[rate / inverse_velocity_dt[g] for g, rate in
                               enumerate(neutron_rates(start_source))])
                previous_fission_source = start_source

            if n in restart_steps and isinstance(scheme, ExponentialTheta):
                # FTM2 likewise: its derivative and production just after the
                # event. Those of the left side (until 2026-12-29) left every step
                # after a jump of the cross sections with a first-order error.
                start = startup_rates(times[-1], dt_step)
                previous_fission_source = start["source"]
                scheme.seed_derivative(physical_derivative(start["rates"],
                                                           start["inverse_speed"]), start["beta"])

            # Carried flux is the scheme's weighted history, fixed during this solve.
            carried_flux = flux_scheme.carried(n)
            # Delayed emission from decayed precursors, constant within the step
            # (moving fuel: the source-free part, see drift_delayed_sources).
            drift_now = drift is not None and drift.needed(t, isinstance(scheme, ThetaMethod))
            delayed_sources = (drift_delayed_sources() if drift_now
                               else delayed_source_by_group(n, dt_step))

            def refit_frequency():
                """FTM frequency refinement at a converged endpoint: True when
                the frequency was refitted and the step must be solved again.
                Refits only provisional coefficients. Accepted flux,
                precursor and population histories remain untouched."""
                nonlocal a0, time_coefficient_key, time_order_n, carried_flux
                nonlocal delayed_sources
                if not (is_ftm and scheme.frequency_iterations):
                    return False
                endpoint_population = neutron_population()
                if provisional and not (np.isfinite(endpoint_population)
                                         and endpoint_population > 0.0):
                    return False
                if not scheme.refine_frequency(endpoint_population):
                    return False
                a0 = scheme.a0(n)
                time_coefficient_key = scheme.coefficient_key
                time_order_n = int(getattr(
                    scheme, "order_at", lambda _n: scheme.order)(n))
                self.step_source_weight = scheme.source_integral_weight(dt_step)
                rebuild_step_operators()            # is_ftm: transformed
                carried_flux = scheme.carried(n)
                delayed_sources = delayed_source_by_group(n, dt_step)
                return True

            if step_solver == "monolithic":
                # The precursor substitution above makes the end-of-step
                # equations linear. Rebuild this block only when its spatial
                # operators/fields change; changing precursor history changes
                # the fixed RHS, not the operator.
                coupled_it = 0
                outer_total = 0
                while True:
                    if (monolithic_step is not None
                            and (monolithic_step.drift is not None) != drift_now):
                        monolithic_step = None       # the fuel started or stopped
                    if monolithic_step is None:
                        monolithic_step = MonolithicDiffusionStep(
                            ops, fields, fission_emission_weights, k0,
                            rhs_weight=rhs_weight, group_batch=batch,
                            options=mg_kw, precond_degree=self.precond_degree,
                            drift=drift_linear if drift_now else None, run=run, active=self.active)
                    phi_stack = batch["phi"] if batch is not None else xp.stack(phi)
                    endpoint = monolithic_step.solve(
                        phi_stack, carried_flux, time_history_weight, delayed_sources,
                        tolerance=tol_step, t=t, workspace=monolithic_workspace,
                        coarse_adjoint=coarse_adjoint)
                    monolithic_workspace = endpoint.workspace
                    monolithic_workspace_bytes = endpoint.workspace_bytes
                    coarse_setups += int(coarse_adjoint is not None)
                    for g in range(G):
                        phi[g][...] = endpoint.flux[g]
                    fission_source = compute_fission_source(phi) / k0
                    inner_total += endpoint.inner_iterations
                    outer_total += endpoint.outer_iterations
                    coupled_it += 1

                    if refit_frequency():
                        continue

                    if self.feedback_iteration is None:
                        break
                    callback_phi = (batch["phi"] if batch is not None else phi)
                    accepted = bool(self.feedback_iteration(
                        t, callback_phi, total_power(fission_source), coupled_it))
                    if accepted:
                        break
                    if coupled_it >= int(max_feedback_iterations):
                        raise StepNotConverged(
                            f"implicit feedback at t={t:g} s did not converge "
                            f"in {max_feedback_iterations} iterations",
                            t=t, sweeps=outer_total, feedback_iterations=coupled_it)

                    # Roll back the neutron/precursor/BDF acceptance (none of
                    # it has been pushed yet), rebuild at the callback's new
                    # trial state, and solve this same endpoint again. The
                    # current flux is retained only as a Krylov warm start.
                    upd = self.xs_update_at(t)
                    load_fields(mats, mmap, mix_m, mix_w, upd)
                    map_kinetics()
                    rebuild_step_operators()
                    delayed_sources = (drift_delayed_sources() if drift_now
                                       else delayed_source_by_group(n, dt_step))
                    last_upd = upd

                # A non-positive endpoint is the BE system's own solution on
                # a too-wide prompt-supercritical step: refused (rb-2). Not
                # for a controller's trial (step doubling), which rejects a
                # trial with a non-positive population (error inf).
                refusal = (None if provisional else _non_physical_step(
                    t, outer_total, "FGMRES applies", total_power(fission_source)))
                if refusal is not None:
                    raise refusal
                trial_precursors = (drift.update(fission_source) if drift_now else
                                    [xp.asarray(c, dtype=self.dtype) for c in
                                     scheme.precursor_update(
                                         n, precursor_history, fission_source,
                                         previous_fission_source, beta, lam, dt_step)])
                accepted_widths.append(dt_step)
                commit_march(trial_precursors)
                if drift_now:
                    drift.commit(t)
                elif drift is not None:        # a field at rest: the local path
                    drift.commit_static(t, precursors)
                commit_time_diagnostics()
                record_step(outer_total, coupled_it)
                if verbose and (n % max(1, n_steps // 20) == 0 or n == n_steps):
                    print(f"  t = {t:8.4f} s   P/P0 = {power[-1]:.5f}   "
                          f"({outer_total} FGMRES applies, "
                          f"{coupled_it} feedback iterations)")
                n += 1
                return                  # (was: continue the march loop)

            def count_inner(iterations):
                nonlocal inner_total
                inner_total += iterations

            def refresh_delayed(S):
                """Moving fuel: the delayed source of the current iterate."""
                nonlocal delayed_sources
                if drift_now:
                    delayed_sources = drift.delayed(S, fields.chi, delayed_emission)
                return delayed_sources

            def fixed_point_problem():
                """The step's adapter and stopping targets under its current
                coefficients (formed again after a frequency refit)."""
                # The step's FIXED source -- everything on the right-hand side that
                # does not scale with the flux. Loss and fission both scale with a
                # trial amplitude f, the delayed and time sources do not, so
                # whole-core balance has a unique solution for f. That balance
                # drives the rebalance and the amplitude half of the stopping test.
                rhs_scale = rhs_weight if rhs_weight is not None else 1.0
                emission_weight_n = total_emission_weight
                if drift_now:
                    # Moving fuel: the delayed source is D(S) = lambda C(S) -
                    # (beta - bcoef) S, re-evaluated every sweep. Its source-free
                    # part D(0) (above) is the step's fixed delayed source; its
                    # part linear in S joins the emission weight of the rebalance.
                    emission_weight_n = total_emission_weight + drift.emission_weight
                fixed_total = 0.0
                delayed_total = 0.0
                for g in range(G):
                    term = delayed_sources[g] + time_history_weight[g] * carried_flux[g]
                    fixed_total += float(xp.sum(term * rhs_scale))
                    if np.ndim(delayed_sources[g]):   # a group with no delayed emission is 0.0
                        delayed_total += float(xp.sum(delayed_sources[g] * rhs_scale))
                emission_total = float(xp.sum(emission_weight_n * fission_source * rhs_scale))
                # The amplitude test is scaled to the delayed source, which holds
                # the power up; see _amplitude_tolerance (V&V 2026-12, item 1).
                amplitude_tol = _amplitude_tolerance(
                    tol_step, fixed_total, delayed_total, emission_total,
                    fission_source.dtype)
                rtol_floor = _step_inner_floor(fixed_total, emission_total, tol_step,
                                               amplitude_tol)

                adapter = DiffusionStepAdapter(
                    self, phi, ops, preconds, fallback_preconds, workspaces, lin_kw,
                    carried_flux=carried_flux, time_history_weight=time_history_weight,
                    fission_weights=fission_emission_weights,
                    emission_weight=emission_weight_n, rhs_weight=rhs_weight,
                    sigma_s=fields.sigma_s, batch=batch, n_sub=n_sub,
                    fission_source=lambda: compute_fission_source(phi) / k0,
                    delayed=refresh_delayed, count_inner=count_inner)
                return adapter, dict(fixed_total=fixed_total, emission_total=emission_total,
                                     amplitude_tol=amplitude_tol, rtol_floor=rtol_floor)

            rebalancing = bool(drift_now if rebalance is None else rebalance)
            if step_iteration is not None:
                sweep = 0
                while True:
                    adapter, targets = fixed_point_problem()
                    fission_source, solve_sweeps = step_iteration.solve(
                        t, fission_source, adapter, adapter, rebalancing=rebalancing,
                        rebalance_fallback=rebalancing and anderson_depth > 1, **targets)
                    sweep += solve_sweeps
                    if not refit_frequency():
                        break
            else:
                adapter, targets = fixed_point_problem()
                fixed_total, emission_total = targets["fixed_total"], targets["emission_total"]
                amplitude_tol, rtol_floor = targets["amplitude_tol"], targets["rtol_floor"]
                # Fixed point on the end-of-step fission source (Gauss-Seidel over
                # groups, warm-started from the previous step). Near criticality
                # the plain iteration contracts like the prompt multiplication
                # factor (arbitrarily close to 1), so it is Anderson-accelerated:
                # the next iterate is the residual-minimizing affine combination
                # of the last few sweeps, which collapses the handful of slow
                # error modes (one per perturbed region) in a few sweeps.
                change = 1.0
                amplitude = np.inf
                change_prev = np.inf
                confirming = False
                anderson_used = False
                hist = []  # (S_j, G(S_j)) pairs, oldest first
                for sweep in range(1, max_sweeps + 1):
                    adapter.refresh(fission_source)
                    # Solve well below both the current sweep change and the step
                    # tolerance, so CG noise never becomes the fixed point's floor.
                    # The first sweep has no change to scale by and must resolve
                    # the step's own source change, which in a slow phase is 1e-6
                    # of the group source or less: a looser solve returns the warm
                    # start untouched and the step is accepted unchanged.
                    rtol = (rtol_floor if sweep == 1
                            else min(1e-6, max(1e-3 * change, rtol_floor)))
                    G_S = adapter.sweep(fission_source, adapter.dsrc, rtol)

                    delta = G_S - fission_source
                    change = float(xp.sqrt(xp.sum(delta * delta) / xp.sum(G_S**2)))

                    # ---- whole-core rebalance -------------------------------
                    # The swept flux satisfies the balance with the source it was
                    # GIVEN (S), not with the one it implies (G_S). Rescaling the
                    # whole solution by f and demanding balance against the implied
                    # source pins the fundamental AMPLITUDE in one shot:
                    #
                    #     f = Fx / (Fx + W(S) - W(G_S)) = Fx / (Fx - W(delta))
                    #
                    # with W(.) the total weighted fission emission and Fx the
                    # step's fixed source (delayed + time). Loss and fission both
                    # scale with f while Fx does not, which is what makes f
                    # determinate; and f -> 1 as delta -> 0, so the fixed point is
                    # untouched and only the path changes.
                    #
                    # W(S) - W(G_S) is evaluated as a SINGLE reduction over delta,
                    # never as two reductions subtracted. Near criticality Fx is
                    # ~0.1% of either, so forming them separately loses the answer
                    # to cancellation: that version diverged outright (source change
                    # stuck at 5e-1 after 6000 sweeps), and an earlier variant that
                    # also mis-stated the sweep's balance gave a negative power.
                    #
                    # f - 1 = W(delta) / (Fx - W(delta)) is also the iterate's
                    # relative amplitude error, and that is what the stopping test
                    # needs: near criticality the source change understates it by
                    # 1 / (1 - k_prompt), ~150x on the HP-MR, so a step whose true
                    # change is that small passed the change test on its first
                    # sweep and was accepted unchanged. The rebalance therefore
                    # runs on every sweep; switching it off below 10 tol_step left
                    # that last stretch to unaccelerated Picard.
                    w_delta = adapter.emission(delta)
                    denom = fixed_total - w_delta
                    amplitude = _amplitude_error(fixed_total, w_delta)
                    if rebalancing and fixed_total > 0.0 and denom > 0.0:
                        # Far from 1 means the balance is being asked to
                        # extrapolate through the critical pole; clamp and let
                        # the sweeps carry the rest.
                        f = min(max(fixed_total / denom, 0.5), 2.0)
                        G_S = G_S * f
                        adapter.rescale(f)
                        delta = G_S - fission_source

                    if change < tol_step and amplitude < amplitude_tol:
                        if anderson_used and not confirming:
                            # Anderson can make the change between mixed iterates
                            # look converged while the stateful Gauss-Seidel map is
                            # not. Confirm using a clean Picard sweep. If it fails,
                            # the Anderson history is KEPT and the confirmation pair
                            # joins it on the normal path below: the pair is a
                            # genuine map evaluation, and restarting from Picard
                            # instead cost up to 16 % more applies (SDP3) and 2.2x
                            # the sweeps (S_N, tol_step 1e-10), never saving more
                            # than 1.1 % (vv/studies/transient-step-convergence,
                            # 2026-12-05). The restart-on-growth
                            # safeguard below still applies to that sweep.
                            confirming = True
                            fission_source = G_S
                            continue
                        fission_source = G_S
                        break
                    confirming = False
                    if change > _ANDERSON_RESTART_GROWTH * change_prev:
                        # A growing residual means the stored sweeps no longer
                        # describe the current fixed-point map: with upscatter
                        # (or a large Anderson jump) one Gauss-Seidel sweep is a
                        # *stateful* function of the flux iterate, not of S alone,
                        # and mixing across inconsistent pairs diverges (seen on
                        # C5G7's 7-group water). Restart from plain Picard.
                        hist = []
                    change_prev = change
                    hist.append((fission_source, G_S))
                    hist = hist[-anderson_depth:]
                    fission_source = G_S
                    if len(hist) >= 2:
                        fission_source = _anderson_mix(hist, fission_source, xp)
                        anderson_used = True
                else:
                    raise _step_not_converged(t, max_sweeps, change, amplitude, amplitude_tol,
                                              tol_step, fixed_total, emission_total,
                                              fission_source.dtype)
            # converged, but possibly to a non-positive source (rb-2)
            refusal = (None if provisional else
                       _non_physical_step(t, sweep, "sweeps", total_power(fission_source)))
            if refusal is not None:
                raise refusal

            accepted_widths.append(dt_step)
            if drift_now:
                commit_march(drift.update(fission_source))
                drift.commit(t)
            else:
                commit_march([xp.asarray(c, dtype=self.dtype) for c in
                              scheme.precursor_update(
                                  n, precursor_history, fission_source,
                                  previous_fission_source, beta, lam, dt_step)])
                if drift is not None:          # a field at rest: the local path
                    drift.commit_static(t, precursors)
            commit_time_diagnostics()
            record_step(sweep, 1)
            if verbose and (n % max(1, n_steps // 20) == 0 or n == n_steps):
                print(f"  t = {t:8.4f} s   P/P0 = {power[-1]:.5f}   ({sweep} sweeps)")
            n += 1

        def capture():
            """The march state (deep copy): what a rollback restores. Operators,
            fields, workspaces and caches are not in it -- a restore invalidates
            the field key, so the next step rebuilds them; counters (inner
            iterations, rebuilds) keep counting all work."""
            return copy.deepcopy(dict(
                # what initialize() derived and every step uses: the t = 0
                # eigenvalue the fission source is divided by, the coarse
                # adjoint (monolithic coarse correction) -- so a checkpoint
                # restores onto a stepper initialized from other inputs
                # (plan, round item 6; MOOSE disk restart, 2026-12-10)
                k0=k0,
                coarse_adjoint=coarse_adjoint,
                phi=[p.copy() for p in phi],
                step_source_weight=self.step_source_weight,
                # the accepted step's feedback hook: the adaptive startup
                # predictor evaluates it (functions keep their identity)
                last_upd=last_upd,
                n=n,
                fission_source=fission_source,
                precursors=precursors,
                precursor_history=precursor_history,
                previous_fission_source=previous_fission_source,
                scheme=scheme,
                startup=startup,
                # the shared driver's start-up rates (march_startup_prediction),
                # keyed on the time alone: a restore to an earlier state must
                # bring back the cache of then, or a coupling host's retry at
                # the same time with other inputs reuses the discarded rates
                startup_cache=dict(startup_cache),
                times=times,
                power=power,
                step_its=step_its,
                time_orders=time_orders,
                feedback_its=feedback_its,
                accepted_widths=accepted_widths,
                source_weights=source_weights,
                frequencies=frequencies,
                frequency_refinements=frequency_refinements,
                frequency_log_defects=frequency_log_defects,
                ftm_fallback_reasons=ftm_fallback_reasons,
                precursor_productions=precursor_productions,
                # the steps marked to restart the multistep history
                # (restart_next, bdf_restart_times): step indices repeat
                # after a restore, so a mark set by a discarded branch
                # would fire on another step of the re-march
                restart_steps=restart_steps,
                history_restarted=history_restarted,
                # moving fuel: the delay line (the loop's outlet history)
                drift=None if drift is None else drift.state()))

        def restore(snapshot):
            """Return to a captured march state (the snapshot is not consumed).
            The flux is written IN PLACE: phi aliases the batch stack and the
            Krylov workspaces."""
            nonlocal n, fission_source, precursors, precursor_history
            nonlocal previous_fission_source, scheme, startup, times, power, step_its
            nonlocal time_orders, feedback_its, accepted_widths, source_weights
            nonlocal frequencies, frequency_refinements, frequency_log_defects
            nonlocal ftm_fallback_reasons, precursor_productions, flux_scheme
            nonlocal last_upd, last, monolithic_step, k0, coarse_adjoint
            snap = copy.deepcopy(snapshot)
            k0 = snap["k0"]
            coarse_adjoint = snap["coarse_adjoint"]
            for g in range(G):
                phi[g][...] = snap["phi"][g]
            self.step_source_weight = snap["step_source_weight"]
            n = snap['n']
            fission_source = snap['fission_source']
            precursors = snap['precursors']
            precursor_history = snap['precursor_history']
            previous_fission_source = snap['previous_fission_source']
            scheme = snap['scheme']
            startup = snap['startup']
            startup_cache.clear()
            startup_cache.update(snap.get('startup_cache', {}))
            restart_steps.clear()               # in place: the closures hold the set
            restart_steps.update(snap['restart_steps'])
            history_restarted.clear()
            history_restarted.update(snap.get('history_restarted', ()))
            times = snap['times']
            power = snap['power']
            step_its = snap['step_its']
            time_orders = snap['time_orders']
            feedback_its = snap['feedback_its']
            accepted_widths = snap['accepted_widths']
            source_weights = snap['source_weights']
            frequencies = snap['frequencies']
            frequency_refinements = snap['frequency_refinements']
            frequency_log_defects = snap['frequency_log_defects']
            ftm_fallback_reasons = snap['ftm_fallback_reasons']
            precursor_productions = snap['precursor_productions']
            if drift is not None:
                drift.set_state(snap["drift"])
            flux_scheme = scheme                # the alias the flux recursion uses
            last_upd = snap["last_upd"]
            # rebuild fields + operators next step: the held ones may belong
            # to a discarded attempt (the spec key never matches a sentinel)
            last = tuple(object() for _ in range(5))
            monolithic_step = None

        def volume_weights():
            weights = xp.ones(self.grid.shape, dtype=self.dtype)
            if vol_w is not None:
                weights *= vol_w
            if self.active is not None:
                weights *= xp.asarray(self.active)
            return weights

        def set_provisional(on):
            nonlocal provisional
            provisional = bool(on)

        def merge_steps(count, width):
            """The last ``count`` recorded steps are one accepted step (a
            step-doubling macro step): its end stays, the interior goes."""
            nonlocal n
            for trace in (times, power, step_its, feedback_its, time_orders,
                          accepted_widths, source_weights, frequencies,
                          frequency_refinements, frequency_log_defects,
                          ftm_fallback_reasons, precursor_productions):
                if len(trace) >= count:
                    del trace[-count:-1]
            if drift is not None:
                raise Unsupported("precursor drift does not support merged steps")
            accepted_widths[-1] = source_weights[-1] = self.step_source_weight = width
            n -= count - 1

        def set_target(t_target, width):
            nonlocal external_target
            external_target = (float(t_target), float(width))

        def restart_next():
            """The next step leaves a discontinuity (garnet.time_march's
            restart): its index joins restart_steps, so the step restarts the
            multistep history and re-seeds the theta-method exactly as a
            bdf_restart_times event of the loop's own schedule. The history
            is discarded now, once: a
            controller reads the BDF order and builds its predictor before
            the step, and must see order one, as the loop's adaptive restart."""
            restart_history()
            restart_steps.add(n)       # n: the index of the step to come
            history_restarted.add(n)

        def march_error_state():
            return [p for p in phi] + list(precursors)

        def march_startup_rates(width):
            """(rates, source) as garnet.time_march wants them: (1/v) dphi/dt
            per group and the fission source at the right limit."""
            start = startup_rates(times[-1], width)
            return start["rates"], start["source"]

        startup_cache = {}

        def march_startup_prediction(width):
            """The explicit-Euler startup prediction (flux, then precursors)
            with the loop's own arithmetic, so garnet.time_march's controller
            takes the loop's steps to the last bit (its generic formula
            rounds differently: (h v) rate against (h rate) / (1/v)). The
            start is computed once per accepted time, as the loop does."""
            if startup_cache.get("time") != times[-1]:
                startup_cache.clear()
                startup_cache.update(time=times[-1], start=startup_rates(times[-1], width))
            flux, prec = startup_prediction(startup_cache["start"], width)
            return list(flux) + list(prec)

        def result():
            synchronize(xp)
            return TransientResult(
                times=np.array(times),
                power=np.array(power),
                k0=k0,
                steady=steady,
                flux=xp.stack(phi),
                precursors=xp.stack(precursors),
                total_inner_iterations=inner_total,
                step_iterations=step_its,
                step_method=step_solver,
                initial_state_reused=initial_steady is not None,
                mixed_precision_fallbacks=(setup_fallbacks + sum(
                    workspace.fallback_count for workspace in (workspaces or []))),
                cuda_graph_captures=sum(
                    workspace.graph_captures for workspace in (workspaces or [])),
                cuda_graph_replays=sum(
                    workspace.graph_replays for workspace in (workspaces or [])),
                cuda_graph_errors=list(dict.fromkeys(
                    workspace.graph_error for workspace in (workspaces or [])
                    if workspace.graph_error)),
                adjoint_coarse_setups=coarse_setups,
                group_batch_active=batch is not None,
                fgmres_workspace_bytes=monolithic_workspace_bytes,
                time_scheme=scheme.name,
                time_orders=time_orders,
                feedback_iterations=feedback_its,
                step_widths=accepted_widths,
                step_source_weights=source_weights,
                step_frequencies=frequencies,
                step_frequency_refinements=frequency_refinements,
                step_frequency_log_defects=frequency_log_defects,
                ftm_fallback_reasons=ftm_fallback_reasons,
                step_precursor_productions=precursor_productions,
                operator_rebuilds=operator_rebuilds,
                precursor_inlet=[] if drift is None else list(drift.inlet_trace),
                precursor_outlet=[] if drift is None else list(drift.outlet_trace),
                step_driver_counts={} if step_owner is None else step_owner.counts(),
                solve_seconds=time.perf_counter() - t0,
                device=self.device,
            )

        march = _DiffusionMarch(step_once=step_once, capture=capture,
                                restore=restore, set_target=set_target, result=result,
                                restart_next=restart_next, set_provisional=set_provisional,
                                merge_steps=merge_steps, population=neutron_population,
                                volume_weights=volume_weights,
                                time_orders=lambda: time_orders, error_state=march_error_state,
                                startup_rates=march_startup_rates,
                                startup_prediction=march_startup_prediction,
                                step_iterations=lambda: step_its,
                                feedback_iterations=lambda: feedback_its,
                                step_count=lambda: n, time=lambda: times[-1],
                                power=lambda: power[-1], flux=lambda: phi,
                                fission_source=lambda: fission_source, scheme=lambda: scheme)
        # The march is driven from outside: garnet.time_march's schedule and
        # adaptive BDF controller (DiffusionDriverStepper), or a coupling host
        # (DiffusionTransientStepper). The
        # loop's own full run is retired (2026-12-11).
        if not _march_only:
            raise RuntimeError("_loop_solve builds the march for a stepper "
                               "(_march_only=True); TransientSolver.solve runs it")
        return march


    @_time_typed(deprecate_loose=False)
    def solve(self, t_end: float, dt: float, tol_step: float = 1e-6,
              max_sweeps: int | None = None, anderson_depth: int | None = None,
              scatter_subsweeps: int | None = None,
              steady_kwargs: dict | None = None,
              initial_steady: Result | None = None,
              initial_precursors=None,
              rebalance: bool | None = None,
              linsolve_kwargs: dict | None = None,
              reuse_krylov_workspaces: bool | None = None,
              step_solver: str | None = None,
              multigroup_kwargs: dict | None = None,
              time_scheme: str = "backward-euler",
              time_weight: float | None = None,
              ftm_kwargs: dict | None = None,
              bdf_restart_times=None,
              bdf_startup: str = "uniform",
              step_alignment_times=None,
              adaptive_bdf: dict | None = None,
              max_feedback_iterations: int = 12,
              verbose: bool = False,
              adaptive_ftm: dict | None = None,
              step_driver: str | None = None,
              _march_only: bool = False) -> TransientResult:
        options = dict(tol_step=tol_step, max_sweeps=max_sweeps, anderson_depth=anderson_depth,
                       scatter_subsweeps=scatter_subsweeps, steady_kwargs=steady_kwargs,
                       initial_steady=initial_steady, initial_precursors=initial_precursors,
                       rebalance=rebalance, linsolve_kwargs=linsolve_kwargs,
                       reuse_krylov_workspaces=reuse_krylov_workspaces,
                       step_solver=step_solver, multigroup_kwargs=multigroup_kwargs,
                       time_scheme=time_scheme, time_weight=time_weight,
                       ftm_kwargs=ftm_kwargs, max_feedback_iterations=max_feedback_iterations,
                       verbose=verbose, step_driver=step_driver)
        step_solver = options["step_solver"] = _default_step_solver(self, **options)
        _shared_step_driver(step_driver, step_solver, adaptive_bdf, adaptive_ftm)
        schedule = dict(bdf_restart_times=bdf_restart_times, bdf_startup=bdf_startup,
                        step_alignment_times=step_alignment_times,
                        adaptive_bdf=adaptive_bdf, adaptive_ftm=adaptive_ftm)
        if _march_only:                       # garnet.diffusion_stepper's entry
            return self._loop_solve(t_end, dt, _march_only=True, **options, **schedule)
        if (getattr(self, "precursor_flow", None) is not None
                and _requests_ftm(time_scheme, time_weight, ftm_kwargs, adaptive_ftm)):
            raise Unsupported("precursor drift does not support the FTM family (its analytic "
                              "precursor integration assumes a local ODE)")
        from .diffusion_stepper import DiffusionDriverStepper
        from .time_march import adaptive_doubling_march, adaptive_march, march
        if adaptive_ftm is not None:
            # garnet.time_march's step-doubling controller (this loop's own
            # until 2026-12-29) over the step body, monolithic steps
            _check_adaptive_ftm(self, step_solver, time_scheme, time_weight, ftm_kwargs,
                                bdf_startup)
            return adaptive_doubling_march(
                DiffusionDriverStepper(self, options), t_end, dt, adaptive_ftm,
                restart_times=bdf_restart_times, align_times=step_alignment_times)
        if _requests_ftm(time_scheme, time_weight, ftm_kwargs, adaptive_ftm) and step_driver == "own":
            # With step_driver="own" the FTM family runs where it did: the frozen loop
            # (garnet.reference.diffusion_loop, transient.py at ddf4523) runs
            # it, unchanged, on this solver's state.
            if bdf_restart_times and isinstance(
                    make_time_scheme(time_scheme, time_weight, ftm_kwargs=ftm_kwargs),
                    ExponentialTheta):
                raise Unsupported("ftm2 with events on step_driver='own': that loop takes the "
                                  "derivative of an event from before it (first order after a "
                                  "jump); use the shared driver, the default")
            from .reference.diffusion_loop import TransientSolver as _FrozenLoop
            frozen = _FrozenLoop.__new__(_FrozenLoop)
            frozen.__dict__ = self.__dict__
            options["rebalance"] = bool(rebalance)    # None: off, as there
            options.update(max_sweeps=200 if max_sweeps is None else max_sweeps,
                           anderson_depth=5 if anderson_depth is None else anderson_depth,
                           reuse_krylov_workspaces=reuse_krylov_workspaces in (None, True))
            del options["step_driver"]                # "own", which that loop is
            return _FrozenLoop.solve(frozen, t_end, dt, **options, **schedule)
        if adaptive_bdf is not None:
            if step_solver != "monolithic":
                # the loop's own refusal, first as there
                raise ValueError("adaptive_bdf currently requires step_solver='monolithic'")
            if bdf_startup != "uniform":
                _refuse_graded_adaptive(self)
            # garnet.time_march's adaptive BDF controller (the port of this
            # loop's, which is retired) over the loop's step body: per-material
            # kinetics through the step body's own start-up prediction, a
            # coupled driver's error-state / order hooks through the stepper,
            # alignment times as stops without a restart
            return adaptive_march(DiffusionDriverStepper(self, options), t_end, dt, adaptive_bdf,
                                  restart_times=bdf_restart_times,
                                  align_times=step_alignment_times)
        # Fixed steps: the shared driver (garnet.time_march) -- its schedule,
        # events, graded start and alignment checks -- over this loop's step body.
        # The theta-method / Crank-Nicolson takes any widths, as for SP_N and
        # S_N (2026-12-16, one width rule): ThetaMethod.prepare_step rescales
        # its carried (1 - w) v h F^n half to the new width.
        return march(DiffusionDriverStepper(self, options), t_end, dt,
                     restart_times=bdf_restart_times, startup=bdf_startup,
                     align_times=step_alignment_times)

    solve.__doc__ = ((_loop_solve.__doc__ or "") + """
        Routing (2026-12-09, one time driver for every method): fixed steps
        march on :func:`garnet.time_march.march` over this loop's step body
        (:class:`garnet.diffusion_stepper.DiffusionDriverStepper`); the FTM
        schemes too (2026-12-29; with ``step_driver="own"`` they run the frozen
        loop :mod:`garnet.reference.diffusion_loop`); ``adaptive_ftm`` runs
        :func:`garnet.time_march.adaptive_doubling_march` and adaptive BDF runs
        :func:`garnet.time_march.adaptive_march` over the same step body --
        per-material kinetics, the coupled-driver hooks
        (``adaptive_error_state``, ``adaptive_order_error_state``,
        ``adaptive_order_callback``) and ``step_alignment_times`` included
        (2026-12-11: the loop's own BDF controller and schedule are retired;
        2026-12-29: its step-doubling controller too).""")

class TransientSDPNSolver:
    """Time-dependent multigroup SDPN solver in the diffusive U-form, order N
    in {1, 2, 3} (M = N+1 moments) -- the transient counterpart of
    :class:`~garnet.SDPNEigenSolver` and its SDP2/SDP3 subclasses.

    Backward Euler with the exact even-moment time coupling: in the U-form a
    time derivative transforms exactly like a cross section that is equal in
    every even moment, so the time matrix is theta * sum_m c^(m) (theta =
    1/(v dt); ``SDPNGroupOperator.time_weights``), and the step source adds
    the matching theta * time_weights . U_old per moment row. Odd-moment time
    derivatives are neglected -- the standard quasi-static closure of
    time-SPN kinetics. Same
    ``problem_at`` / ``Kinetics`` interface, delayed-precursor treatment and
    :class:`TransientResult` as :class:`TransientSolver`; the within-step
    block is non-symmetric (double-PN closure), so it is solved with CG in a
    symmetrizing basis when the tables and boundary conditions admit one (same
    auto-selection as the steady solver) and with BiCGStab otherwise, GMRES in
    ``step_solver="fixed-point"`` steps.
    ``linear_solver`` ("cg", "gmres", "bicgstab" or a callable with
    :func:`~garnet.linalg.pcg`'s signature) overrides that choice.
    """

    _coeffs = None                 # None -> SDPN tables (operator default)

    @property
    def _capability_method(self):
        """The capability-registry method (garnet.capabilities)."""
        return _spn_method(type(self), self.order)
    _g_coeffs = _SDPN_G            # Marshak boundary matrices for this family

    def __init__(self, grid: Grid, problem_at, kinetics: Kinetics,
                 order: int = 3, bc=BC_ZERO_FLUX, device: str = "auto",
                 dtype=np.float64, active=None, mask_bc=BC_VACUUM,
                 precond_degree: int = 0, symmetrize: bool | None = None,
                 linear_solver=None, marshak_vacuum: bool | None = None, on_step=None,
                 precursor_flow=None, axial_diffusion_limit=None, cavity=None):
        # as the steady solvers' (garnet.solver.SDPNEigenSolver)
        self.cavity = cavity
        if cavity is not None:
            if marshak_vacuum is False or symmetrize:
                raise ValueError("a streaming cavity needs the coupled Marshak boundary: leave "
                                 "marshak_vacuum and symmetrize unset")
            marshak_vacuum, active = True, cavity.outside(active)
        # as the steady solvers' (garnet.tri.TriSDPNEigenSolver)
        self.axial_diffusion_limit = axial_diffusion_limit
        _require_global_kinetics(kinetics, "TransientSDPNSolver",
                                 per_family_chi_delayed=True, grid=grid,
                                 method=_spn_method(type(self), order))
        if on_step is not None and not callable(on_step):
            raise TypeError("on_step must be callable")
        if precursor_flow is not None and not callable(precursor_flow):
            from .precursor_drift import PrecursorFlow
            if not isinstance(precursor_flow, PrecursorFlow):
                raise TypeError("precursor_flow must be a PrecursorFlow or a callable "
                                "t -> PrecursorFlow")
        # moving fuel (garnet.precursor_drift), carried by the stepper
        self.precursor_flow = precursor_flow
        self.grid = grid
        self.problem_at = problem_at
        self.kinetics = kinetics
        self.on_step = on_step      # on_step(t, scalar flux per group, power), as S_N
        self.order = int(order)
        if getattr(grid, "geometry", None) == "mesh":
            if bc != BC_ZERO_FLUX:
                raise ValueError("a MeshGrid carries its own boundary_conditions; "
                                 "leave bc unset")
            bc = None                       # one class per face, from the grid
        self.bc = bc
        self.active = active
        self.mask_bc = mask_bc
        self.precond_degree = int(precond_degree)
        # the per-moment stencil: TriGroupOperator on a triangular lattice (as
        # the steady TriSDPN/TriSPN solvers), MeshGroupOperator on a mesh, the
        # structured one otherwise
        self._op_cls = _moment_operator(grid)
        # Symmetrize like the steady solver (the exact time matrix
        # theta * sum_m c^(m) transforms along with A, so the transient block
        # is symmetric exactly when the steady one is) and run CG; otherwise
        # BiCGStab. Auto = the diagonal similarity when the tables admit one
        # (SDP1/SDP2; SPN tables are symmetric as-is); on order 3 (no
        # similarity) auto falls back to the congruence basis whenever the
        # boundary conditions allow it (reflective/zero-flux faces only, see
        # CongruentSDPNOperator).
        #
        # marshak_vacuum follows the steady solver (see SDPNEigenSolver): None
        # applies the coupled Marshak vacuum wherever it is available, False
        # the per-moment Robin term. The steady state is solved with the same
        # choice, so an unperturbed core starts in equilibrium.
        from .spn import _SDPN_C, _congruence_available, _diag_similarity
        # symmetrize=True where the Marshak term applies by default raises, as
        # in the steady SDPNEigenSolver (before 2026-12-16 the transient
        # silently switched to the per-moment Robin term)
        if marshak_vacuum is None:
            marshak_vacuum = _marshak_applies(grid, bc, active, mask_bc, self._op_cls)
            if marshak_vacuum and symmetrize:
                raise ValueError(
                    "symmetrize=True cannot carry the coupled Marshak vacuum this "
                    "problem gets by default; pass marshak_vacuum=False as well for "
                    "the per-moment Robin vacuum on the symmetrized path, or leave "
                    "symmetrize unset to keep the Marshak vacuum")
        self.marshak_vacuum = bool(marshak_vacuum)
        tabs = (self._coeffs if self._coeffs is not None else _SDPN_C)[self.order]
        r = _diag_similarity(tabs)
        identity = r is not None and all(abs(x - 1.0) < 1e-12 for x in r)
        if symmetrize is None:
            if r is not None:
                symmetrize = not identity and not self.marshak_vacuum
            else:
                symmetrize = (not self.marshak_vacuum and axial_diffusion_limit is None and
                              _congruence_available(self.order, grid, bc,
                                                    active, mask_bc,
                                                    coeffs=self._coeffs))
        if symmetrize and self.marshak_vacuum:
            raise ValueError("symmetrize is incompatible with marshak_vacuum")
        self._symmetrize = bool(symmetrize)
        self._diag_sym = r is not None
        # (the non-orthogonal correction of a mesh is nonsymmetric)
        symmetric = ((identity or self._symmetrize)
                     and not getattr(grid, "nonorthogonal", False))
        # Unlike the steady solver, a non-symmetric block keeps BiCGStab. There
        # GMRES fixed an Anderson stall caused by BiCGStab's irregular inner
        # error at rtol 0.1*src_err; here the inner rtol is 1e-3 of the source
        # change, and BiCGStab converged every step on BIBLIS and a
        # Brantley-Larsen-style core with the same trajectory error as GMRES
        # in 27-32% less CPU time (vv/studies/transient-sdpn-inner-solver).
        # a fixed-point step takes GMRES for the default BiCGStab (_SDPNStepAdapter.sweep)
        self._default_linsolve = linear_solver is None
        if linear_solver is None:
            linear_solver = "cg" if symmetric else "bicgstab"
        self._linsolve = get_linear_solver(linear_solver)
        self.xp = get_backend(device)
        self.device = device_name(self.xp)
        self.dtype = np.dtype(dtype)

    def _build_ops(self, xp, fields, inv_vdt, G):
        limits = [dict(limit, **walls) for limit, walls in zip(
            _axial_limits(self.axial_diffusion_limit, G, self.grid),
            cavity_groups(self.cavity, G, self.grid))]
        if self._symmetrize and not self._diag_sym:
            if self.axial_diffusion_limit is not None:
                raise ValueError("axial_diffusion_limit cannot use the symmetrizing-"
                                 "congruence path; pass symmetrize=False")
            from .spn import CongruentSDPNOperator
            ops = [CongruentSDPNOperator(xp, self.grid, fields.diffusion[g],
                                         fields.sigma_t[g], fields.removal[g],
                                         order=self.order, bc=self.bc,
                                         active=self.active,
                                         mask_bc=self.mask_bc,
                                         coeffs=self._coeffs,
                                         theta=inv_vdt[g], op_cls=self._op_cls)
                   for g in range(G)]
        else:
            ops = [SDPNGroupOperator(xp, self.grid, fields.diffusion[g],
                                     fields.sigma_t[g], fields.removal[g],
                                     order=self.order, bc=self.bc,
                                     active=self.active, mask_bc=self.mask_bc,
                                     coeffs=self._coeffs, theta=inv_vdt[g],
                                     symmetrize=self._symmetrize, op_cls=self._op_cls,
                                     boundary_g=(self._g_coeffs[self.order]
                                                 if self.marshak_vacuum else None), **limits[g])
               for g in range(G)]
        preconds = [neumann_preconditioner(op.apply, op.inv_diag,
                                           self.precond_degree) for op in ops]
        return ops, preconds

    @_time_typed(deprecate_loose=True)
    def solve(self, t_end: float, dt: float, tol_step: float = 1e-6,
              max_sweeps: int | None = None, anderson_depth: int | None = None,
              steady_kwargs: dict | None = None,
              verbose: bool = False, time_scheme: str = "backward-euler",
              time_weight: float | None = None, bdf_restart_times=None,
              bdf_startup: str = "uniform", adaptive_bdf: dict | None = None,
              initial_steady=None, scatter_subsweeps: int | None = None,
              rebalance: bool | None = None, step_solver: str | None = None,
              multigroup_kwargs: dict | None = None, ftm_kwargs: dict | None = None,
              adaptive_ftm: dict | None = None) -> TransientResult:
        """March from the steady SDPN state at t=0 to t_end (see
        :meth:`TransientSolver.solve` for the shared parameters, with the same
        meaning: ``dt`` a constant width or a list of widths summing to
        ``t_end``; ``time_scheme``/``time_weight`` backward Euler, BDF1-6,
        Crank-Nicolson or theta; ``bdf_restart_times`` step ends where the
        history restarts; ``bdf_startup="graded"`` for BDF3/BDF4;
        ``adaptive_bdf`` the adaptive BDF controller, ``dt`` then the first
        width, :func:`garnet.time_march.adaptive_march`). The march
        is :class:`~garnet.spn_stepper.SDPNTransientStepper`'s, step by step
        (a coupling host drives the stepper directly, with checkpoints), over
        the schedule of :func:`garnet.time_march.march`.
        ``initial_steady``: a converged steady result of the same
        discretization (its ``solver`` and ``raw``, e.g. a model's
        ``steady(method)``) to start from instead of solving one; the
        operators are checked to agree at t = 0.
        ``scatter_subsweeps``: as for :meth:`TransientSolver.solve`
        (Gauss-Seidel passes over the groups per sweep, 6 by default with
        upscatter, else 1). ``rebalance``: the whole-core rebalance of every
        iterate, as for :meth:`TransientSolver.solve` but on by default here
        (None), with or without moving precursors; ``rebalance=False`` turns
        it off. Until 2026-12-26 the default was moving precursors only, as
        for diffusion; the 11-group HP-MR SP3/SDP3 drum transients (dt
        10 ms) then stopped at 200 sweeps 130x and 500x above the amplitude
        target, and converge in 25-54 sweeps a step with it. The rebalance,
        default or ``rebalance=True``, is given up for the rest of a step
        where it does not apply (Fx - W(delta) <= 0, or its factor clamped
        ``FALLBACK_CLAMPS`` sweeps in a row: a prompt-supercritical step,
        where Anderson over the clamped iterates stalled) if
        ``anderson_depth > 1``; Anderson then restarts, and the stepper
        counts these steps in ``rebalance_fallbacks``. With
        ``anderson_depth=1`` it stays on and the step issues one
        RuntimeWarning. A step that converges to
        a non-positive fission source raises ``StepNotConverged`` (no
        positive solution at that width). On a strongly
        upscattering library take the HP-MR settings of the diffusion step:
        ``rebalance=True, anderson_depth=1, max_sweeps=4000`` (11-group HP-MR,
        r1 z10, dt 0.1 s: 37 and 27 sweeps for the first two SP1 steps, as
        diffusion, against 1339 and 1119 with the default Anderson step; one
        pass per sweep did not converge in 4000). The within-step fixed point
        is the S_N steppers' (garnet._step_kernel.FixedPointDriver, since
        2026-12-16): Anderson's history restarts on a growing source change,
        and with ``anderson_depth=1`` a Picard 2-cycle switches the step to
        Anderson over two pairs and an overshooting rebalance is relaxed
        (SP3 on a small prism core at BE 1.25 ms: 9-13 sweeps a step, where
        it raised StepNotConverged before). ``step_solver="monolithic"``: the
        step as one linear system by GMRES instead, with ``multigroup_kwargs``
        (:class:`~garnet.spn_stepper.SDPNTransientStepper`). It is the default
        since 2026-12-29 (``step_solver=None``), unless a setting of the fixed
        point is given: ``max_sweeps`` (200), ``anderson_depth`` (5),
        ``scatter_subsweeps`` or ``rebalance``. On the 11-group HP-MR drum
        ramp the fixed point with its default settings did not converge in
        1000 sweeps; the monolithic step took 20-21 iterations.
        ``time_scheme`` "ftm", "ftm2" or "ftm-bdf2" with ``ftm_kwargs``, and
        ``adaptive_ftm`` (step doubling, with "ftm2" or "ftm-bdf2"), as for
        :meth:`TransientSolver.solve`; here with either ``step_solver``."""
        from .spn_stepper import SDPNTransientStepper
        from .time_march import march
        stepper = SDPNTransientStepper(self, tol_step=tol_step, max_sweeps=max_sweeps,
                                       anderson_depth=anderson_depth,
                                       scatter_subsweeps=scatter_subsweeps,
                                       rebalance=rebalance, step_solver=step_solver,
                                       multigroup_kwargs=multigroup_kwargs,
                                       steady_kwargs=steady_kwargs, verbose=verbose,
                                       time_scheme=time_scheme, time_weight=time_weight,
                                       initial_steady=initial_steady, ftm_kwargs=ftm_kwargs)
        if adaptive_ftm is not None:
            from .time_march import adaptive_doubling_march
            if adaptive_bdf is not None:
                raise ValueError("use adaptive_bdf or adaptive_ftm, not both")
            _check_doubling_scheme(self, stepper.scheme, bdf_startup)
            return adaptive_doubling_march(stepper, t_end, dt, adaptive_ftm,
                                           restart_times=bdf_restart_times)
        if adaptive_bdf is not None:
            from .time_march import adaptive_march
            if bdf_startup != "uniform":
                _refuse_graded_adaptive(self)
            return adaptive_march(stepper, t_end, dt, adaptive_bdf,
                                  restart_times=bdf_restart_times)
        return march(stepper, t_end, dt, restart_times=bdf_restart_times,
                     startup=bdf_startup)


class TransientSDP3Solver(TransientSDPNSolver):
    """Time-dependent multigroup SDP3 solver (4-moment U-form block) -- the
    transient counterpart of :class:`~garnet.SDP3EigenSolver`. See
    :class:`TransientSDPNSolver`."""

    def __init__(self, grid: Grid, problem_at, kinetics: Kinetics, **kwargs):
        # The order is fixed at 3. order=3 is accepted; any other order raises
        # (before 2026-12-27 it was dropped silently, so order=1 ran SDP3).
        order = kwargs.pop("order", 3)
        if order != 3:
            raise ValueError(f"TransientSDP3Solver is fixed at order 3, got order={order!r}; "
                             f"use TransientSDPNSolver(order={order!r}) for another order")
        super().__init__(grid, problem_at, kinetics, order=3, **kwargs)


class TransientSPNSolver(TransientSDPNSolver):
    """Time-dependent multigroup standard-SPN solver: order 0/1/2/3 =
    SP1/SP3/SP5/SP7 kinetics. Identical machinery to
    :class:`TransientSDPNSolver` with the standard SPN coefficient tables
    (both A and the time matrix theta * sum_m c^(m) are then symmetric).
    Order 0 is P1/diffusion kinetics run through the block machinery --
    equivalent to :class:`TransientSolver` (tested)."""

    _coeffs = _SPN_C
    _g_coeffs = _SPN_G


class TransientSNSolver:
    """Time-dependent multigroup discrete-ordinates (S_N) transport.

    The transport counterpart of :class:`TransientSolver`, driving any S_N engine
    -- Cartesian, triangles, extruded prisms -- through one shared time loop.
    Backward Euler on the angular flux: the transport time term (1/v) dpsi/dt adds
    theta = 1/(v_g dt) to the total cross section (the sweep's collision diagonal)
    and contributes a *per-ordinate* source theta * psi_m^old. So -- unlike
    diffusion, which only shifts the removal term and carries a scalar
    (1/(v dt)) phi_old -- the full *angular* flux is retained between steps (see
    the ``t_*`` engine adapter on :class:`~garnet.sn.SNTransportSolver` and
    :class:`~garnet.tri_sn.TriSNTransportSolver`). Everything else is shared with
    :class:`TransientSolver`: the analytic backward-Euler precursor update, the
    critical adjustment by k0, the Anderson fixed point on the fission source and
    the :class:`TransientResult` contract. Only the per-group solve changes -- a
    fixed-source transport sweep instead of a diffusion CG solve.

    Parameters
    ----------
    grid, problem_at, kinetics : as for :class:`TransientSolver`. Only global
        kinetics data is supported (per-material velocities/beta remain
        diffusion-only); chi_delayed may be shared or one spectrum per family
        (garnet._step_kernel.StepSource projects each family with its own,
        since 2026-12-16).
    engine_cls : the steady S_N solver class used as the transport engine --
        :class:`~garnet.sn.SNTransportSolver` (2D Cartesian) or
        :class:`~garnet.tri_sn.TriSNTransportSolver` (triangles and extruded
        prisms, ``engine="lu"``, step or SCB). ``engine_kwargs`` are forwarded to
        it (n_polar, n_azi, scheme, acceleration, sweep, ...). The driver talks to
        an engine only through its ``t_*`` adapter methods, so it never interprets
        the angular flux -- which differs per geometry and scheme (per cell for
        Cartesian and tri step, per corner sub-volume for tri SCB).
    bc : the engine's boundary law -- "vacuum"/"reflective" for Cartesian,
        "vacuum"/"periodic" for tri. The reflective boundary fixed point is
        Anderson-accelerated and warm-started across sweeps and time steps.
    device : "auto" (default: a GPU if there is one; the CPU with an option
        that exists only there), "cpu" or "gpu"/"cuda" -- the transient runs on the
        vectorized wavefront sweep, so the whole per-step transport solve is a
        fixed sequence of batched numpy/cupy kernels.
    step_acceleration : "auto" (default; "cmfd" whenever the engine accumulates
        face currents, else "none"), "cmfd" or "none" -- drift-corrected
        diffusion acceleration of the within-step fission fixed point. The
        theta = 1/(v dt) shift already damps that fixed point (the smaller the
        step, the stronger), so CMFD helps most at *large* steps; measured on a
        40x40 bare core (fixed-point iterations per step, wall time):
        dt = 5e-2 s 12.6 -> 3.2 its, 3.1x faster; 1e-2 s 13.7 -> 3.6, 2.4x;
        1e-4 s 6.0 -> 4.0, 1.3x. Power traces agree to ~1e-6 (the fixed point is
        the same; only its convergence rate changes).
    """

    STEP_ACCELERATIONS = ("auto", "none", "cmfd")
    #: the capability-registry method (garnet.capabilities)
    _capability_method = "sn"
    #: the stepper solve() marches with (None: garnet.sn_stepper's)
    _stepper_cls = None

    def __init__(self, grid: Grid, problem_at, kinetics: Kinetics,
                 engine_cls=SNTransportSolver, bc: str = "vacuum",
                 device: str = "auto", dtype=np.float64,
                 step_acceleration: str = "auto", on_step=None, precursor_flow=None,
                 **engine_kwargs):
        _require_global_kinetics(kinetics, "TransientSNSolver", per_family_chi_delayed=True,
                                 grid=grid, method="sn")
        # the hybrid S_N/diffusion engine has no transient adapter (removed
        # 2026-12-16 as unused): refuse here, not with an AttributeError mid-run
        from .hybrid_sn import HybridSNDiffusionSolver
        if isinstance(engine_cls, type) and issubclass(engine_cls, HybridSNDiffusionSolver):
            refuse(grid, "hybrid-sn", "transient")
        if precursor_flow is not None and not callable(precursor_flow):
            from .precursor_drift import PrecursorFlow
            if not isinstance(precursor_flow, PrecursorFlow):
                raise TypeError("precursor_flow must be a PrecursorFlow or a callable "
                                "t -> PrecursorFlow")
        # moving fuel (garnet.precursor_drift), carried by the stepper
        self.precursor_flow = precursor_flow
        if step_acceleration not in self.STEP_ACCELERATIONS:
            raise ValueError(f"step_acceleration must be one of "
                             f"{self.STEP_ACCELERATIONS}")
        self.step_acceleration = step_acceleration
        # optional callable (t, flux, power) after each accepted step, as in
        # TransientSolver
        self.on_step = on_step
        self.grid = grid
        self.problem_at = problem_at
        self.kinetics = kinetics
        self.engine_cls = engine_cls
        self.bc = bc
        # one definite device for the driver and every engine it builds
        self.device_arg = device = resolve_device(device, cpu_only=(
            engine_kwargs.get("engine") == "lu" or engine_kwargs.get("sweep") == "rows"
            or "periodic" in (bc if isinstance(bc, (tuple, list)) else (bc,))))
        self.engine_kwargs = engine_kwargs
        self.xp = get_backend(device)
        self.device = device_name(self.xp)
        self.dtype = np.dtype(dtype)
        # The S_N engines sweep in float64 only (they take no dtype): refuse
        # another precision here instead of marching in float64 under a
        # float32 request (found by refactor Stage 2, 2026-12-26).
        if self.dtype != np.float64:
            raise Unsupported(f"the S_N transients run in float64 only; dtype={self.dtype} "
                              "was requested (use method='spn'/'sdpn' or diffusion for "
                              "float32 transients)")

    @staticmethod
    def _problem(spec):
        """``problem_at(t)`` -> (materials, material_map, mix_material,
        mix_weight): 2 entries, 4 with the volume blend of the mixed cells
        (e.g. a rotating drum's absorber arc), 5 with bcf None, or a
        ProblemState (:func:`~garnet.problem_state.normalize_problem`; a
        non-None bcf is refused: S_N has no boundary-condition factors).
        Until 2026-12-16 a 5-entry return was refused even with bcf None."""
        return normalize_problem(spec, bcf="none", who="S_N").arrays

    def _engine(self, prob, **extra):
        mats, mmap, mix_material, mix_weight = prob
        mix = ({} if mix_material is None
               else dict(mix_material=mix_material, mix_weight=mix_weight))
        return self.engine_cls(self.grid, mats, mmap, bc=self.bc,
                               device=self.device_arg, **self.engine_kwargs,
                               **mix, **extra)

    def _cmfd_step(self, eng, S, phi, ctx):
        """One CMFD acceleration of the within-step fission fixed point.

        Integrating the time-shifted transport equation over angle gives an
        *exact* scalar balance -- the per-ordinate time source theta*psi_old
        integrates to theta*phi_old -- so the coarse problem is precisely the
        drift-corrected *diffusion* backward-Euler step:

            [div(-D grad) + Sigma_t + theta - Sigma_s,gg] phi
                = w_fis,g S + delayed_g + inscatter_g + theta phi_old,g

        with D and the removal carrying the same theta shift and the face
        currents drift-fitted to the transport currents. At the transport fixed
        point the coarse operator reproduces the transport balance, so CMFD
        changes the convergence rate only, never the converged step. One
        current-accumulating transport sweep per group builds it; the coarse
        fixed point on S is then solved with cheap sparse back-solves.

        With ``cmfd_coarsening`` = b > 1 on the engine (Cartesian: b x b
        cells; triangles: b x b rhombi) the coarse step runs on those blocks
        instead (the engine's ``t_cmfd_coarse``, one coupled multigroup LU;
        until 2026-12-27 the triangular option ``cmfd_aggregate``). The
        Cartesian engine also goes over to blocks (``t_cmfd_blocks``) when a
        negative flux leaves the per-cell drift undefined.

        Returns the accelerated fission source, or None to fall back."""
        xp, G = self.xp, ctx["G"]
        blocks = getattr(eng, "t_cmfd_blocks", getattr(eng, "cmfd_coarsening", 1))
        if blocks > 1 and hasattr(eng, "t_cmfd_coarse"):
            out = eng.t_cmfd_coarse(S, phi, ctx)
            events = getattr(self, "_cmfd_events", None)
            if events is not None:
                # a rejection says why (CoarseMeshCMFD.transient_step:
                # "undefined", "singular" or "negative")
                events.append(("ok", "aggregated") if out is not None
                              else (getattr(eng, "t_cmfd_reject", None) or "negative",
                                    "aggregated"))
            return out
        facs = []
        # an isotropic operator on the flux that is not in the cross sections
        # (2D/1D: minus the axial leakage)
        local = getattr(eng, "t_local_source", None)
        for g in range(G):
            qext = ctx["w_fis"][g] * S + ctx["dsrc"][g]
            if local is not None:
                qext = qext + local(g, phi[g])
            for gf in range(G):
                s = ctx["scatter"][gf][g]
                if gf != g and s is not None:
                    qext = qext + s * phi[gf]
            facs.append(eng.t_cmfd_factor(g, ctx["ss"][g] * phi[g] + qext,
                                          ctx["psi_old"][g], ctx["state"][g]))
        if any(f is None for f in facs):
            # an engine with no coarse operator of this iterate (undefined
            # drift, a failed factorization) says so with None: the step goes
            # on with Anderson (both engines since 2026-12-27; the Cartesian
            # one returned a NaN back-solve before, a "negative" event)
            events = getattr(self, "_cmfd_events", None)
            if events is not None:
                events.append(("undefined", 0))
            if getattr(eng, "t_cmfd_blocks", 1) > 1:      # the engine switched to blocks
                return self._cmfd_step(eng, S, phi, ctx)
            return None
        # Coarse fixed point on the fission source: identical structure to the
        # transport fixed point but with sparse back-solves instead of sweeps,
        # and the same two stopping tests. A coarse source converged in change
        # alone is off in amplitude by up to 1 / (1 - k_prompt) times that
        # change, which the transport step's amplitude test then rejects on
        # every pass (audit O13).
        nsf = ctx["nsf_h"]
        ph = [asnumpy(p).ravel().copy() for p in phi]
        Sv = asnumpy(S).ravel().copy()
        if (getattr(eng, "cmfd_two_level", 0) > 1
                and hasattr(eng, "t_cmfd_two_level_solve")):
            t_g = time.perf_counter()
            out, its = eng.t_cmfd_two_level_solve(facs, ph, S, ctx)
            self._gmres_seconds = time.perf_counter() - t_g
            events = getattr(self, "_cmfd_events", None)
            if events is not None:
                # "source-only": the coarse flux had a negative entry, so the
                # transport flux is kept and only the fission source updated
                tag = ("stalled" if out is None else "ok" if isinstance(out, tuple)
                       else "source-only")
                ev = (tag, its)
                if tag == "source-only":
                    ev = ev + (f"min X/max X {getattr(eng, 't_cmfd_xmin', float('nan')):.2e}",)
                events.append(ev)
            return out
        if all(hasattr(f, "matrix") for f in facs):
            return self._cmfd_krylov(facs, ph, S, ctx, eng)
        w_tot = sum(ctx["w_fis_h"])
        fixed_total = float(sum(np.sum(ctx["dsrc_h"][g]
                                       + ctx["theta"][g] * ctx["phi_old_h"][g])
                                for g in range(G)))
        hist = []
        events = getattr(self, "_cmfd_events", None)
        for it in range(200):
            for g in range(G):
                q = (ctx["w_fis_h"][g] * Sv + ctx["dsrc_h"][g]
                     + ctx["theta"][g] * ctx["phi_old_h"][g])
                for gf in range(G):
                    s = ctx["scatter_h"][gf][g]
                    if gf != g and s is not None:
                        q = q + s * ph[gf]
                ph[g] = facs[g](q)
            S_new = sum(nsf[g] * ph[g] for g in range(G)) / ctx["k0"]
            if not np.all(np.isfinite(S_new)) or np.any(S_new < 0.0):
                if events is not None:
                    events.append(("negative", it + 1))
                return None
            d = np.linalg.norm(S_new - Sv) / max(np.linalg.norm(S_new), 1e-300)
            amplitude = _amplitude_error(fixed_total,
                                         float(np.sum(w_tot * (S_new - Sv))))
            hist.append((Sv, S_new))
            hist = hist[-5:]
            Sv = S_new if len(hist) < 2 else _anderson_mix(hist, S_new, np)
            if d < ctx["tol"] and amplitude < ctx["tol"]:
                break
        else:
            if events is not None:
                events.append(("stalled", f"{d:.1e}/{amplitude:.1e}"))
            return None
        if events is not None:
            events.append(("ok", it + 1))
        return xp.asarray(Sv.reshape(asnumpy(S).shape))

    def _cmfd_krylov(self, facs, ph, S, ctx, eng=None):
        """The coarse step solved as ONE linear system over all groups,

            A_g phi_g - sum_g' s(g' -> g) phi_g' - w_fis,g nuSf.phi / k0
                = delayed_g + theta_g phi_old,g,

        by GMRES, preconditioned with one downscatter pass of the groups' LU
        back-solves (exact for the downscatter part; Krylov resolves fission
        and upscatter). The fixed point on the fission source used otherwise
        contracts like k_prompt and stalls near criticality (HP-MR: 200 passes
        left an amplitude error larger than the transport iterate's). As in
        OpenSN, an unconverged coarse solve is skipped, not applied."""
        from scipy.sparse.linalg import LinearOperator, gmres
        G, N = len(facs), facs[0].matrix.shape[0]
        nsf, w_fis, sc = ctx["nsf_h"], ctx["w_fis_h"], ctx["scatter_h"]
        k0 = ctx["k0"]
        b = np.concatenate([ctx["dsrc_h"][g] + ctx["theta"][g] * ctx["phi_old_h"][g]
                            for g in range(G)])

        def matvec(x):
            X = x.reshape(G, N)
            F = sum(nsf[g] * X[g] for g in range(G)) / k0
            out = np.empty_like(X)
            for g in range(G):
                y = facs[g].matrix @ X[g] - w_fis[g] * F
                for gf in range(G):
                    s = sc[gf][g]
                    if gf != g and s is not None:
                        y = y - s * X[gf]
                out[g] = y
            return out.ravel()

        def precondition(r):
            R = r.reshape(G, N)
            Y = np.empty_like(R)
            for g in range(G):
                q = R[g].copy()
                for gf in range(g):
                    s = sc[gf][g]
                    if s is not None:
                        q = q + s * Y[gf]
                Y[g] = facs[g](q)
            return Y.ravel()

        op = LinearOperator((G * N, G * N), matvec=matvec, dtype=float)
        pc = LinearOperator((G * N, G * N), matvec=precondition, dtype=float)
        counter = [0]
        t_gmres = time.perf_counter()
        x, info = gmres(op, b, x0=np.concatenate(ph), M=pc, rtol=ctx["coarse_rtol"],
                        restart=40, maxiter=10,
                        callback=lambda _: counter.__setitem__(0, counter[0] + 1),
                        callback_type="pr_norm")
        # Whole-core balance of the coarse solution, as the fission-source
        # fixed point used before enforced with its own amplitude test: the
        # GMRES residual (rtol >= 1e-12) left in the amplitude mode reaches
        # the step's amplitude test magnified by W / Fx (bl20 at tol_step
        # 1e-11: 1.9e-11 against 1e-11 for 200 sweeps; cc-1, 2026-12-27).
        # The cell rows have equal volumes and conserve the face currents, so
        # their sum is the core balance; a round-off-sized factor only.
        if info == 0:
            loss = float(np.sum(matvec(x)))
            f = float(np.sum(b)) / loss if loss != 0.0 else np.nan
            if np.isfinite(f) and abs(f - 1.0) < 1e-6:
                x = x * f
        self._gmres_seconds = time.perf_counter() - t_gmres
        events = getattr(self, "_cmfd_events", None)
        X = x.reshape(G, N)
        S_new = sum(nsf[g] * X[g] for g in range(G)) / k0
        if info != 0 or not np.all(np.isfinite(S_new)) or np.any(S_new < 0.0):
            if events is not None:
                events.append(("stalled" if info != 0 else "negative", counter[0]))
            return None
        neg = not clip_roundoff_negatives(X)     # round-off negatives zeroed
        if events is not None:
            events.append(("source-only" if neg else "ok", counter[0]))
        xp = self.xp
        S_out = xp.asarray(S_new.reshape(asnumpy(S).shape))
        if neg:                                # keep the transport flux
            return S_out
        # the coarse scalar flux replaces the transport iterate (the steady
        # CMFD does the same): with the fission source alone, the next sweep's
        # scattering sources come from the stale flux, which in a scattering-
        # dominated core (HP-MR Be, YH) undoes the correction (amplitude error
        # 5e-5 -> 0.12 after each coarse step)
        return S_out, X

    @_time_typed(deprecate_loose=True)
    def solve(self, t_end: float, dt: float, tol_step: float = 1e-6,
              max_sweeps: int = 200, anderson_depth: int = 5,
              steady_kwargs: dict | None = None,
              time_scheme: str = "backward-euler", time_weight: float | None = None,
              verbose: int = 0, rebalance: bool = False,
              update_in_place: bool = True, bdf_restart_times=None,
              bdf_startup: str = "uniform", adaptive_bdf: dict | None = None,
              initial_steady=None) -> TransientResult:
        """March from the steady S_N state at t=0 to t_end (see
        :meth:`TransientSolver.solve` for the shared parameters, with the same
        meaning: ``dt`` a constant width or a list of widths summing to
        ``t_end``, ``bdf_restart_times``, ``bdf_startup``, ``adaptive_bdf``;
        :func:`garnet.time_march.march` / :func:`~garnet.time_march.adaptive_march`).

        verbose : 1 prints one line per step (power, sweeps, wall time, CMFD
            outcomes); 2 also one line per within-step sweep and CMFD step.
        rebalance : enforce whole-core neutron balance on every iterate of the
            within-step fixed point, as :meth:`TransientSolver.solve` does
            (the flux, angular flux and engine-held moments are rescaled by
            the balance factor). Near criticality the plain iteration
            contracts like the prompt multiplication factor and its source
            change understates the amplitude error. Use with
            ``anderson_depth=1``.
        update_in_place : when ``problem_at`` changes, update an engine that
            offers ``t_update_materials`` (the level-scheduled tri engine, 2-D and prisms)
            instead of rebuilding it -- for a moving control the rebuild redoes
            the sweep schedule and corner geometry every step.

        time_weight : the theta-method weight w on the end-of-step operator --
            w = 1 (default) is backward Euler, w = 1/2 Crank-Nicolson. Written
            (1/v) du/dt = F(u), the scheme is

                theta (u^{n+1} - u^n) = w F^{n+1} + (1 - w) F^n,
                theta = 1/(v_g dt)

            which rearranges to a *backward-Euler-shaped* solve -- collision
            shift theta/w and a per-ordinate source (theta/w) Psi^n -- with the
            carried angular field

                Psi^{n+1} = u^{n+1} + ((1 - w)/w) (u^{n+1} - Psi^n),  Psi^0 = u^0.

            The recursion is what keeps F^n out of the picture: evaluating it
            directly would cost an extra streaming apply (a whole sweep) per
            step. At w = 1 it degenerates to Psi = u^{n+1}, i.e. bit-for-bit the
            backward-Euler path, and the shift theta/w >= theta means the
            within-step fixed point is *better* damped for w < 1, not worse.

            Note w < 1 is opt-in on purpose: Crank-Nicolson is A-stable but not
            L-stable, so a prompt jump can ring rather than decay. Backward
            Euler stays the default for stiff reactor kinetics.
        initial_steady : a converged steady result of the same discretization
            (its ``solver`` engine and ``raw`` result, e.g. a model's
            ``steady("sn")``) to start from instead of solving one; engine,
            quadrature, scheme and cross sections are checked to agree.
        """
        # The march itself lives in garnet.sn_stepper.SNTransientStepper, which
        # an external coupling driver can also step, checkpoint and roll back.
        from .sn_stepper import SNTransientStepper
        stepper = (self._stepper_cls or SNTransientStepper)(
            self, tol_step=tol_step, max_sweeps=max_sweeps,
            anderson_depth=anderson_depth, steady_kwargs=steady_kwargs,
            time_scheme=time_scheme, time_weight=time_weight, verbose=verbose,
            rebalance=rebalance, update_in_place=update_in_place,
            initial_steady=initial_steady)
        from .time_march import adaptive_march, march
        if adaptive_bdf is not None:
            if bdf_startup != "uniform":
                _refuse_graded_adaptive(self)
            return adaptive_march(stepper, t_end, dt, adaptive_bdf,
                                  restart_times=bdf_restart_times)
        return march(stepper, t_end, dt, restart_times=bdf_restart_times,
                     startup=bdf_startup)
