"""Simplified, human-friendly front ends for building and running a reactor.

The full solver classes are flexible but ask you to build grids, hand-assemble
material-map arrays, and read a terse ``Result``. These builders wrap the common
cases and return a :class:`ReactorResult` that prints a transparent report
(k_eff, reactivity, where the neutrons go, flux peaking, per-material power):

* :class:`Model`       -- a rectangular Cartesian core, painted with boxes in cm
                          (diffusion, SP1-SP7 or SDP1-SDP3; 1-D / 2-D / 3-D;
                          forward or adjoint).
* :class:`CylindricalModel` -- the same on an r-z grid.
* :class:`MeshModel`   -- an arbitrary unstructured mesh (a Gmsh file or an
                          assembled :class:`~garnet.Mesh`), 2-D or 3-D, materials
                          assigned by physical region or mesh tag.
* :class:`HexLattice`  -- a hexagonal/prismatic geometry builder whose
                          :meth:`~HexLattice.build` returns a reusable
                          :class:`TriReactor` for steady, transient and coupled
                          triangular-grid calculations.

Materials are ordinary :class:`~garnet.Material` objects, so defining new cross
sections is unchanged; these classes only remove the grid/array bookkeeping.

Example -- a reflected Cartesian core::

    import garnet
    m = garnet.Model(size=(120, 120), cells=(60, 60))     # 2-D, cm
    m.fill(reflector).add_box(fuel, x=(30, 90), y=(30, 90)).set_boundary("vacuum")
    print(m.steady())

Every model class solves with ``steady(method, device, adjoint, tol_k,
tol_source, *, solver_kwargs)``.
"""

from __future__ import annotations

import functools
import math
import numbers
import os
import types
import warnings
from copy import copy, deepcopy
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from ._model_support import (box_range, checked_kinetics, checked_materials,
                             material_map as checked_map, replace_materials, replaced_materials,
                             solver_options, transient_schedule)
from .backend import asnumpy, device_name
from .capabilities import METHODS as _REGISTRY_METHODS, Unsupported, refuse, require
from .grid import Grid
from .hexraster import hex_site_xy, rasterize_hex_sites
from .materials import Kinetics, Material
from .mesh import UnstructuredDiffusionSolver, read_gmsh
from .stencil import BC_PERIODIC, face_alpha, normalize_bc, normalize_tri_bc
from .solver import (DiffusionEigenSolver, SDP1UEigenSolver, SDP2EigenSolver,
                     SDP3EigenSolver, SP1EigenSolver,
                     SP3UEigenSolver, SP5EigenSolver, SP7EigenSolver)
from .transient import TransientSolver
from .problem_state import ProblemState, normalize_problem  # noqa: F401
from . import _model_transport as _transport
from ._model_analysis import (CriticalAngle, DetectorReading, DrumWorth, Homogenized,  # noqa: F401
                              ReactivityWorth)
from .tri import (TriDiffusionEigenSolver, TriGrid, TriSDP1UEigenSolver,
                  TriSDP2EigenSolver, TriSDP3EigenSolver, TriSP1EigenSolver,
                  TriSP3UEigenSolver, TriSP5EigenSolver, TriSP7EigenSolver)

_STRUCTURED = {"diffusion": DiffusionEigenSolver, "sp1": SP1EigenSolver,
               "sp3": SP3UEigenSolver, "sp5": SP5EigenSolver,
               "sp7": SP7EigenSolver, "sdp1": SDP1UEigenSolver,
               "sdp2": SDP2EigenSolver, "sdp3": SDP3EigenSolver}
_TRI = {"diffusion": TriDiffusionEigenSolver, "sp1": TriSP1EigenSolver,
        "sp3": TriSP3UEigenSolver, "sp5": TriSP5EigenSolver,
        "sp7": TriSP7EigenSolver, "sdp1": TriSDP1UEigenSolver,
        "sdp2": TriSDP2EigenSolver, "sdp3": TriSDP3EigenSolver}
_AXES = ("x", "y", "z")
# every device name garnet.backend.get_backend accepts (MeshModel.steady
# refuses one in the method's place: the former device-first call)
_DEVICE_NAMES = ("auto", "cpu", "gpu", "cuda", "rocm", "hip")


def _check_keywords(kwargs, func, where):
    """Reject keywords ``func`` does not take before any solver is built (a
    misspelt option used to fail only inside the solve)."""
    import inspect
    params = inspect.signature(func).parameters
    allowed = {n for n in params if n not in ("self", "t_end", "dt") and not n.startswith("_")}
    unknown = sorted(set(kwargs) - allowed)
    if unknown:
        raise TypeError(f"{where} got unexpected keyword argument(s) {unknown}; "
                        f"accepted: {sorted(allowed)}")


def _scalar_face_bc(spec, owner):
    """Validate a single boundary name or albedo (the lattice/mesh edge law)."""
    if np.ndim(spec) != 0:
        raise ValueError(f"{owner} boundary must be a single face name or albedo")
    try:
        a = face_alpha(normalize_bc(spec)[0][0])
    except (TypeError, ValueError) as exc:
        raise ValueError(f"invalid {owner} boundary {spec!r}: {exc}") from None
    if math.isnan(a):
        raise ValueError(f"{owner} boundary albedo cannot be NaN")
    return a


def _checked_mix(mix_material, mix_weight, shape, n_materials):
    """Validated copies of a volume-mix pair (``None, None`` without mixing).

    mix_material : per-cell index of the blend partner, -1 where the cell is pure.
    mix_weight   : per-cell volume fraction of that partner, in [0, 1].
    """
    if (mix_material is None) != (mix_weight is None):
        raise ValueError("mix_material and mix_weight must be supplied together")
    if mix_material is None:
        return None, None
    mix_material = np.array(mix_material, dtype=np.int64, copy=True)
    mix_weight = np.array(mix_weight, dtype=float, copy=True)
    if mix_material.shape != tuple(shape) or mix_weight.shape != tuple(shape):
        raise ValueError("volume-mix arrays must match the grid shape")
    has_mix = mix_material >= 0
    if (np.any(mix_weight < 0.0) or np.any(mix_weight > 1.0) or
            np.any(has_mix & (mix_material >= n_materials))):
        raise ValueError("invalid volume-mix material index or weight")
    return mix_material, mix_weight


def _copied_options(options):
    """A copy of a solve's ``solver_kwargs``: arrays (``bcf``, ``df``, the
    ``adf`` face pairs) are copied, so an in-place edit after the solve does
    not change what the result was solved with; callables (``xs_update``) and
    scalars are kept as they are, and so are classes (``dtype=np.float32``:
    the class has ``__array__`` and ``copy`` as unbound methods)."""
    def copied(value):
        if isinstance(value, type):
            return value
        if isinstance(value, Mapping):
            return {key: copied(v) for key, v in value.items()}
        if isinstance(value, (list, tuple)):
            items = [copied(v) for v in value]
            return items if isinstance(value, list) else tuple(items)
        if (isinstance(value, np.ndarray) or hasattr(value, "__cuda_array_interface__")
                or (hasattr(value, "__array__") and hasattr(value, "copy"))):
            return value.copy()                  # NumPy or CuPy: a copy on its device
        return value
    return {key: copied(value) for key, value in dict(options or {}).items()}


def _keep(out, solver, keep_solver, solver_kwargs=None):
    """Attach the solver to a result when asked (it can hold GPU memory), and
    the ``solver_kwargs`` it was built with (always: the analysis workflows
    rebuild the operator from them, review finding 2.2 of 2026-12-15)."""
    if not isinstance(keep_solver, bool):
        raise TypeError("keep_solver must be True or False")
    out.solver = solver if keep_solver else None
    from .postprocess import _solver_device
    out._solve_device = _solver_device(solver)
    if out._solve_device is not None:
        out.device = out._solve_device           # S_N results held the requested one, "auto"
    out._solver_kwargs = _copied_options(solver_kwargs)
    return out


def _eigen_options(eigen, method, solver_kwargs, solve_kwargs):
    """(solver_kwargs, solve_kwargs) of a ``steady()`` call with ``eigen=EigenControl(...)``
    expanded. Its former loose keywords still work, with a DeprecationWarning."""
    from .options import LOOSE_EIGEN_KEYWORDS, EigenControl
    loose = [k for k in LOOSE_EIGEN_KEYWORDS if k in solve_kwargs]
    if eigen is None:
        if loose:
            import warnings
            fields = ", ".join(f"{LOOSE_EIGEN_KEYWORDS[k]}=" for k in loose)
            warnings.warn(f"steady({', '.join(k + '=' for k in loose)}) is deprecated: pass "
                          f"eigen=garnet.EigenControl({fields})", DeprecationWarning, stacklevel=3)
        return solver_kwargs, solve_kwargs
    if not isinstance(eigen, EigenControl):
        raise TypeError(f"eigen must be a garnet.EigenControl, got {type(eigen).__name__}")
    if method in (*_transport.SN_METHODS, _transport.SN2D1D_METHOD):
        raise Unsupported(f"eigen=EigenControl(...) is for diffusion, SP_N and SDP_N; method="
                          f"{method!r} takes its iteration settings in transport=")
    if loose:
        raise TypeError(f"set {loose} through eigen=EigenControl(...) only")
    if eigen.dtype is not None:
        if "dtype" in (solver_kwargs or {}):
            raise TypeError("dtype was given both in eigen= and in solver_kwargs")
        solver_kwargs = dict(solver_kwargs or {}, dtype=np.dtype(eigen.dtype).type)
    return solver_kwargs, dict(solve_kwargs, **eigen.solve_options())


def _time_options(owner, time, solve_kwargs, *, quasistatic_ok=False):
    """Solve keywords with ``time=TimeControl(...)`` expanded. The loose time
    keywords (time_scheme=, adaptive_bdf=, ...) were removed (2026-12-08):
    they raise, naming ``time=``. ``TimeControl.quasistatic`` is the caller's
    to handle (``quasistatic_ok``); elsewhere it raises."""
    from .options import LOOSE_TIME_KEYWORDS, TimeControl
    loose = [k for k in LOOSE_TIME_KEYWORDS if k in solve_kwargs]
    if loose:
        raise TypeError(f"{owner}.transient() takes the time controls through "
                        f"time=TimeControl(...) only, not {loose}")
    if time is None:
        return dict(solve_kwargs)
    if not isinstance(time, TimeControl):
        raise TypeError(f"time must be a garnet.TimeControl, got {type(time).__name__}")
    if time.quasistatic is not None and not quasistatic_ok:
        raise Unsupported(f"quasi-static marching (TimeControl.quasistatic) is "
                                  f"available in transient() and coupled_transient(), not "
                                  f"here ({owner})")
    return dict(solve_kwargs, **time.solve_options())


def _retyped_time(solve_kwargs):
    """``solve_kwargs`` with the expanded time settings (transient_schedule's
    defaults included) back in one TimeControl: the transport solvers take
    their time controls typed (their loose keywords are deprecated, T7
    2026-12-11)."""
    from .options import LOOSE_TIME_KEYWORDS, TimeControl
    loose = {k: v for k, v in solve_kwargs.items() if k in LOOSE_TIME_KEYWORDS}
    if not loose:
        return solve_kwargs
    rest = {k: v for k, v in solve_kwargs.items() if k not in loose}
    return dict(rest, time=TimeControl.from_solve_options(loose))


def _quasistatic_choice(call, time, quasistatic, shape_dt, shape_method):
    """The :class:`~garnet.options.QuasiStatic` of a transient call, or None:
    ``time=TimeControl(quasistatic=QuasiStatic(...))``, or the deprecated
    ``quasistatic=True, shape_dt=, shape_method=`` keywords (T7, 2026-12-11:
    quasi-static marching is a property of the march)."""
    import warnings
    from .options import QuasiStatic
    if quasistatic is not True and quasistatic is not False:
        raise TypeError("quasistatic must be True or False")
    typed = getattr(time, "quasistatic", None)
    if not quasistatic:
        if shape_dt is not None or shape_method != "iqs":
            raise TypeError("shape_dt and shape_method apply to quasi-static marching: "
                            "time=TimeControl(quasistatic=QuasiStatic(shape_dt=..., method=...))")
        return typed
    if typed is not None:
        raise TypeError("quasi-static marching given both by time=TimeControl(quasistatic=...) "
                        "and by quasistatic=True")
    warnings.warn(f"{call}(quasistatic=True, shape_dt=, shape_method=) is deprecated; use "
                  "time=TimeControl(quasistatic=QuasiStatic(shape_dt=..., method=...))",
                  DeprecationWarning, stacklevel=3)
    return QuasiStatic(shape_dt=shape_dt, method=shape_method)


def _with_on_step(solver_kwargs, on_step):
    """``solver_kwargs`` (a copy) with transient()'s ``on_step``: given once,
    by either route, and callable."""
    options = dict(solver_kwargs or {})
    if on_step is not None:
        if "on_step" in options:
            raise ValueError("on_step was supplied both directly and in solver_kwargs")
        options["on_step"] = on_step
    if options.get("on_step") is not None and not callable(options["on_step"]):
        raise TypeError("on_step must be callable")
    return options


def _field_writer(model, on_step, solver_kwargs, problem_at, t_end, method):
    """(writer, problem_at): the :class:`garnet.FieldWriter` given as ``on_step``,
    by either route, started on this run and seeing its problems; else
    (None, problem_at)."""
    from .postprocess_transient import FieldWriter
    writer = on_step if on_step is not None else (solver_kwargs or {}).get("on_step")
    if not isinstance(writer, FieldWriter):
        return None, problem_at
    if (solver_kwargs or {}).get("xs_update_at") is not None:
        raise ValueError("a FieldWriter cannot follow xs_update_at: the power density needs "
                         "the cross sections that it changes")
    return writer, writer._start(model, problem_at, t_end, method)


_IQS_TIME_KEYWORDS = ("time_scheme", "bdf_startup")


def _iqs_time(timed, iqs_kwargs, method):
    """``time=``'s settings (expanded) for the IQS shape corrector's march:
    a BDF scheme and its startup only, merged into ``iqs_kwargs``."""
    if not timed:
        return iqs_kwargs
    if method != "iqs":
        raise ValueError("time= sets the IQS corrector march; QuasiStatic(method="
                         "'adiabatic') has none")
    if set(timed) - set(_IQS_TIME_KEYWORDS):
        raise ValueError("the IQS corrector takes TimeControl(scheme=..., startup=...) "
                         "with a BDF scheme; adaptive control, theta and FTM are not "
                         "available with quasi-static marching")
    from .timescheme import BDF, TimeScheme, make_time_scheme
    corrector = make_time_scheme(timed.get("time_scheme", "backward-euler"))
    if not (type(corrector) is TimeScheme or isinstance(corrector, BDF)):
        raise ValueError("the IQS corrector restarts every interval from a "
                         "non-stationary state, which the theta-method cannot "
                         "(it needs F there); use backward Euler or BDF")
    iqs = dict(iqs_kwargs or {})
    clash = sorted(set(iqs) & set(timed))
    if clash:
        raise ValueError(f"{clash} given both in time= and in iqs_kwargs")
    return {**iqs, **timed}


def _kinetics_argument(kinetics):
    """The Kinetics of a set_kinetics call (a garnet.Kinetics object only)."""
    if not isinstance(kinetics, Kinetics):
        raise TypeError("set_kinetics needs a garnet.Kinetics object, got "
                        f"{type(kinetics).__name__}")
    return kinetics


def _checked_transient_method(method, model, feature):
    """The lower-cased transient method; a steady-only method of the registry
    (``"hybrid-sn"``) refuses through it (``feature``: ``"transient"`` or
    ``"stepper"``), an unknown name is a ValueError."""
    if not isinstance(method, str):
        raise TypeError(f"method must be a string, got {type(method).__name__}")
    method = method.lower()
    if method not in _transport.TRANSIENT_METHODS:
        if method in _REGISTRY_METHODS:
            refuse(model, method, feature)
        raise ValueError(f"transient method must be one of "
                         f"{list(_transport.TRANSIENT_METHODS)}, got {method!r}")
    return method


def _checked_method(model, method, table, transport, transport_region):
    """Lower-cased method name; transport settings only with the S_N methods
    (another method refuses them through the registry), a transport region
    only with "hybrid-sn" and the SP_N/SDP_N methods."""
    if not isinstance(method, str):
        raise TypeError(f"method must be a string, got {type(method).__name__}")
    method = method.lower()
    allowed = sorted(table) + list(_transport.SN_METHODS) + [_transport.SN2D1D_METHOD]
    if method not in allowed:
        raise ValueError(f"method must be one of {allowed}, got {method!r}")
    if (method not in _transport.SN_METHODS and method != _transport.SN2D1D_METHOD
            and transport is not None):
        refuse(model, method, "anisotropic_scattering")
    if method in ("diffusion", "sn", _transport.SN2D1D_METHOD) and transport_region is not None:
        raise TypeError("transport_region= applies to method='hybrid-sn' and the SP_N/SDP_N "
                        f"methods, not {method!r}")
    return method


def _diffusion_only(model, method, feature, what):
    """Refuse a non-diffusion ``method`` of an entry point that runs diffusion
    only (``feature``: its registry cell); an unknown name is a ValueError."""
    if not isinstance(method, str):
        raise TypeError(f"method must be a string, got {type(method).__name__}")
    if method.lower() == "diffusion":
        return
    if method.lower() in _REGISTRY_METHODS:
        refuse(model, method.lower(), feature)
    raise ValueError(f"{what} is diffusion only (method='diffusion'), got {method!r}")


def _mesh_method(model, method, feature):
    """MeshModel's method check: the name in lower case for diffusion,
    SP_N/SDP_N and S_N; another registry method refuses through the registry, an
    unknown name is a ValueError."""
    if not isinstance(method, str):
        raise TypeError(f"method must be a string, got {type(method).__name__}")
    name = method.lower()
    if name == _transport.SN2D1D_METHOD and model._dim != 3:
        raise Unsupported("method='sn-2d1d' needs a 3-D mesh of whole layers; on a 2-D one "
                          "method='sn' is the same planar S_N")
    if name in ("diffusion", "sn", _transport.SN2D1D_METHOD) or name in _transport.SPN_TRANSIENTS:
        return name
    if name in _REGISTRY_METHODS:
        refuse(model, name, feature)
    raise ValueError(f"MeshModel method must be one of "
                     f"{['diffusion', *_transport.SPN_TRANSIENTS, 'sn', 'sn-2d1d']}, got {method!r}")


def _hybrid_mask_options(model, transport_region, solver_kwargs, materials, material_map):
    """solver_kwargs with the SP_N/SDP_N ``hybrid_mask`` of ``transport_region``
    (the angular block in those cells, diffusion elsewhere)."""
    if transport_region is None:
        return solver_kwargs
    if "hybrid_mask" in (solver_kwargs or {}):
        raise ValueError("give the SP_N transport region as transport_region=, "
                         "not solver_kwargs['hybrid_mask']")
    mask = _transport.transport_mask(transport_region, materials, material_map,
                                     model.grid.shape)
    return dict(solver_kwargs or {}, hybrid_mask=mask)


def _albedo(spec) -> float:
    """Robin coefficient for a boundary name/albedo (zero-flux -> a large finite alpha)."""
    a = _scalar_face_bc(spec, "MeshModel")
    return 1e8 if a == float("inf") else float(a)


# ---------------------------------------------------------------------------
# Shared diagnostics + report
# ---------------------------------------------------------------------------
def _diagnostics(materials, cell_material, flux_flat, cell_volume, active,
                 mix_material=None, mix_weight=None):
    """Reaction-rate diagnostics from the scalar flux, restricted to active cells.

    Returns (production, absorption, material_rows). Rates are formed straight
    from the cross sections and the physical scalar flux (so this works for
    diffusion or SP3), volume-weighted for non-uniform meshes.
    """
    groups = flux_flat.shape[0]
    cell_count = flux_flat.shape[1]
    absorption_xs = np.array([m.sigma_a for m in materials])          # (M, G)
    production_xs = np.array([m.nu_sigma_f for m in materials])
    base_material = np.asarray(cell_material).reshape(-1)
    cell_volumes = np.broadcast_to(np.asarray(cell_volume, float), (cell_count,))
    active_cells = (np.ones(cell_count, bool) if active is None
           else np.asarray(active).reshape(-1).astype(bool))
    volume_weighted_flux = flux_flat * cell_volumes * active_cells
    if mix_material is None:
        mixed_material = np.zeros(cell_count, dtype=np.int64)
        mixed_weight = np.zeros(cell_count)
        mixed = np.zeros(cell_count, dtype=bool)
    else:
        mixed_material = np.asarray(mix_material).reshape(-1)
        mixed_weight = np.asarray(mix_weight, dtype=float).reshape(-1)
        if mixed_material.shape != base_material.shape or mixed_weight.shape != base_material.shape:
            raise ValueError("mix_material/mix_weight must match the material map")
        mixed = mixed_material >= 0
        mixed_material = np.where(mixed, mixed_material, 0)
    base_fraction = np.where(mixed, 1.0 - mixed_weight, 1.0)
    mixed_fraction = np.where(mixed, mixed_weight, 0.0)

    production = 0.0
    absorption = 0.0
    for g in range(groups):
        group_production_xs = (production_xs[base_material, g] * base_fraction
                               + production_xs[mixed_material, g] * mixed_fraction)
        group_absorption_xs = (absorption_xs[base_material, g] * base_fraction
                               + absorption_xs[mixed_material, g] * mixed_fraction)
        production += float((group_production_xs * volume_weighted_flux[g]).sum())
        absorption += float((group_absorption_xs * volume_weighted_flux[g]).sum())

    total_volume = float((cell_volumes * active_cells).sum())
    rows = []
    for idx, mat in enumerate(materials):
        material_fraction = active_cells * (
            base_fraction * (base_material == idx)
            + mixed_fraction * (mixed_material == idx))
        if not np.any(material_fraction > 0.0):
            continue
        volume_fraction = float((cell_volumes * material_fraction).sum()) / total_volume
        material_production = float(sum(
            production_xs[idx, g] * (flux_flat[g] * cell_volumes * material_fraction).sum()
            for g in range(groups)))
        rows.append([mat.name or f"material {idx}", volume_fraction, material_production, 0.0])
    for row in rows:
        row[3] = row[2] / production if production > 0 else 0.0
    return production, absorption, rows


@dataclass(frozen=True)
class MaterialSummary:
    """Volume and fission-production fractions for one solved material."""

    name: str
    volume_fraction: float
    fission_fraction: float


def _read_only(values):
    if values is None:
        return None
    view = values.view()
    view.flags.writeable = False
    return view


class ReactorResult:
    """A solved reactor with a human-readable report.

    Printing it (or :meth:`summary`) shows k_eff, reactivity, the converged
    neutron balance, flux peaking and per-material power. Numeric fields
    (:attr:`k_eff`, :attr:`flux`, :attr:`leakage_fraction`, ...) are plain values.

    Every method and geometry gives the same attributes:

    - the solve: ``k_eff``, ``reactivity_pcm``, ``converged``, ``method``, ``adjoint``,
      ``outer_iterations``, ``inner_iterations`` (S_N methods: the sweeps), ``sweeps`` (S_N
      methods), ``solve_seconds``, ``timings``, ``device``, ``precision``,
      ``k_history``, ``source_error_history``, ``wielandt_shift``;
    - the state: ``flux`` (G, *cells), ``cell_volumes``, ``active``, ``materials``,
      ``material_map``, ``mix_material``, ``mix_weight``, ``absorber_fraction()``, ``grid``,
      ``geometry``, ``boundary_conditions``, ``model``;
    - results: ``summary()``, ``power_density()``, ``basic_results()``, ``moments()``,
      ``angular_moments()``, ``to_vtk()``, ``to_pyvista()``.
    """

    def __init__(self, *, k_eff, converged, outer_iterations, inner_iterations,
                 solve_seconds, device, method, flux, materials, cell_material,
                 cell_volume=1.0, active=None, geometry_line="", boundary_line="",
                 adjoint=False, absorption_correction=0.0,
                 mix_material=None, mix_weight=None, grid=None,
                 boundary_conditions=None, model=None):
        # the model object that produced this result (Model, CylindricalModel,
        # MeshModel or TriReactor)
        self.model = model
        # the eigen-solver, only with steady(keep_solver=True)
        self.solver = None
        # transport sweeps of an S_N solve (None for diffusion and SP_N)
        self.sweeps = None
        self.k_eff = float(k_eff)
        self.reactivity_pcm = (1.0 - 1.0 / self.k_eff) * 1e5
        self.converged = bool(converged)
        self.outer_iterations = outer_iterations
        self.inner_iterations = inner_iterations
        self.solve_seconds = solve_seconds
        self.device = device
        self.method = method
        self.adjoint = adjoint
        self.grid = grid
        self.boundary_conditions = boundary_conditions
        self._external_xs = False
        # the device's name where steady() saw the solver (S_N results hold
        # the requested one, "auto")
        self._solve_device = None
        # the solver_kwargs of the solve (steady() sets them, _keep); a result
        # wrapped elsewhere (a transient's steady state) was built without any
        self._solver_kwargs = {}
        self.flux = flux                          # (G, *shape) numpy
        self.n_groups = flux.shape[0]
        # Keep postprocessing tied to the solved state when the builder or its
        # material arrays are subsequently edited.
        self._materials = tuple(m.replace() for m in materials)
        self._material_map = np.asarray(cell_material).copy()
        self.cell_volumes = np.broadcast_to(
            np.asarray(cell_volume, float), flux.shape[1:]).copy()
        self._active = (np.ones(flux.shape[1:], bool) if active is None else
                        np.asarray(active, bool).copy())
        self._mix_material = None if mix_material is None else np.asarray(mix_material).copy()
        self._mix_weight = None if mix_weight is None else np.asarray(mix_weight).copy()
        self._geometry_line = geometry_line
        self._boundary_line = boundary_line
        # The neutron balance, peaking and material table are computed on first
        # use (report, attributes below) from the copies above: on a large
        # GPU solve they cost a noticeable part of the solve itself.
        self._absorption_correction = absorption_correction
        self._report_values = None

    def _report(self):
        """(absorbed fraction, peaking, material rows), computed once."""
        if self._report_values is None:
            flat = self.flux.reshape(self.n_groups, -1)    # (G, ncells)
            act = self._active.reshape(-1)
            volumes = self.cell_volumes.reshape(-1)
            prod, absorb, rows = _diagnostics(
                self._materials, self._material_map, flat, volumes, act,
                mix_material=self._mix_material, mix_weight=self._mix_weight)
            absorb += self._absorption_correction  # volume-mixed sub-cell absorbers (drum arcs)
            loss = prod / self.k_eff                  # neutrons available per generation
            absorbed = absorb / loss if loss > 0 else float("nan")
            thermal = flat[-1][act]
            peaking = (float(thermal.max() / np.average(thermal, weights=volumes[act]))
                       if thermal.size else float("nan"))
            self._report_values = (absorbed, peaking, rows)
        return self._report_values

    @property
    def absorbed_fraction(self):
        """Fraction of the fission neutrons (per generation) absorbed in the core."""
        return self._report()[0]

    @property
    def leakage_fraction(self):
        """Fraction of the fission neutrons (per generation) that leak out."""
        return 1.0 - self._report()[0]

    @property
    def peaking(self):
        """Thermal-group flux peaking: peak / volume-weighted average over active cells."""
        return self._report()[1]

    @property
    def _material_stats(self):
        return self._report()[2]

    @property
    def material_summary(self):
        """Volume and fission fractions per material (:class:`MaterialSummary`)."""
        return tuple(MaterialSummary(name, volf, fisf)
                     for name, volf, _fis, fisf in self._report()[2])

    @property
    def flux_numpy(self):
        """Host scalar flux; also available as ``flux`` on public results."""
        return self.flux

    # ---- the same for every method and geometry -----------------------------
    @property
    def active(self):
        """(*cells) bool, the cells of the core (read-only, as the arrays below)."""
        return _read_only(self._active)

    @property
    def materials(self):
        """The materials of the solved state, in index order."""
        return list(self._materials)

    @property
    def material_map(self):
        """(*cells) index into :attr:`materials`."""
        return _read_only(self._material_map)

    @property
    def mix_material(self):
        """(*cells) index of the material mixed into a cell (-1: none), or None."""
        return _read_only(self._mix_material)

    @property
    def mix_weight(self):
        """(*cells) volume fraction of that material, or None."""
        return _read_only(self._mix_weight)

    @property
    def geometry(self):
        """``"cartesian"``, ``"r-z"``, ``"triangular"`` or ``"mesh"``."""
        if self.grid is None:
            return "mesh"
        if isinstance(self.grid, TriGrid):
            return "triangular"
        return "r-z" if self.grid.geometry == "cylindrical" else "cartesian"

    @property
    def precision(self):
        """The dtype of the returned flux, ``"float64"`` or ``"float32"``."""
        return str(self.flux.dtype)

    def _history(self, name):
        values = getattr(getattr(self, "raw", None), name, None)
        return None if values is None or not len(values) else [float(v) for v in values]

    @property
    def k_history(self):
        """k after every outer iteration, or None where the solver keeps none."""
        return self._history("k_history")

    @property
    def source_error_history(self):
        """The change of the fission source in every outer iteration, or None."""
        return self._history("source_error_history")

    @property
    def timings(self):
        """Wall time by part of the solve, s, where the solver has it; else empty."""
        return dict(getattr(getattr(self, "raw", None), "timings", None) or {})

    @property
    def wielandt_shift(self):
        """The Wielandt shift that ran (``EigenControl(shift="auto")`` chooses), or None."""
        return getattr(getattr(self, "raw", None), "wielandt_shift", None)

    def _view(self, **options):
        from .postprocess import steady_view
        return steady_view(self, **options)

    def absorber_fraction(self):
        """(*cells) volume fraction of the mixed material, in a drum the absorber
        (:meth:`garnet.postprocess.SteadyView.absorber_fraction`)."""
        return self._view().absorber_fraction()

    def moments(self):
        """(G, M, *cells) even Legendre moments of an SP_N or SDP_N solve kept with
        ``keep_solver=True`` (:meth:`garnet.postprocess.SteadyView.moments`)."""
        return self._view().moments()

    def angular_moments(self, order=2, *, tolerance=None):
        """Net current and moments of the angular flux of an S_N or 2D/1D solve kept with
        ``keep_solver=True`` (:meth:`garnet.postprocess.SteadyView.angular_moments`)."""
        return self._view().angular_moments(order, tolerance=tolerance)

    @property
    def solver_kwargs(self):
        """The ``solver_kwargs`` of ``steady()`` that produced this result (a
        copy; empty when none were given). :meth:`effective_kinetics`,
        ``model.reactivity_worth`` and the SPH-DF reference currents rebuild
        the operator with exactly these (``bcf``, ``df``, ``adf``,
        ``xs_update``, ...): without them a null perturbation read 2,578 to
        28,632 pcm (review of 2026-12-15, finding 2.2)."""
        return _copied_options(self._solver_kwargs)

    def power_density(self, total_power):
        """Return a NumPy power-density field in W/cm³ at the given domain power.

        Its integral ``(q * result.cell_volumes).sum()`` equals ``total_power``
        in W. Two-dimensional calculations use a 1 cm slice unless their grid
        specifies a different thickness. Energy-release cross sections are used
        when supplied; otherwise the shape uses neutron fission production.
        """
        from .power import power_density

        if self.adjoint:
            raise ValueError("power density requires a forward flux, not an adjoint importance")
        if not np.isfinite(total_power) or total_power < 0.0:
            raise ValueError("total_power must be finite and non-negative")
        return power_density(
            self.flux, self._materials, self._material_map,
            total_power=total_power, volume_weight=self.cell_volumes,
            active=self._active, mix_material=self._mix_material,
            mix_weight=self._mix_weight)

    def summary(self) -> str:
        kind = "adjoint (importance) solution" if self.adjoint else "solution"
        status = (f"converged in {self.outer_iterations} outer / "
                  f"{self.inner_iterations} inner iterations, {self.solve_seconds:.2f} s"
                  if self.converged else "DID NOT CONVERGE")
        lines = [
            f"GARNET reactor {kind}",
            "=" * (14 + len(kind)),
            f"  geometry    : {self._geometry_line}",
            f"  groups      : {self.n_groups}     method: {self.method}     device: {self.device}",
            f"  boundary    : {self._boundary_line}",
            "",
            f"  k_eff       : {self.k_eff:.6f}",
            f"  reactivity  : {self.reactivity_pcm:+.0f} pcm   (rho = (k-1)/k)",
            f"  status      : {status}",
            "",
        ]
        if self.adjoint:
            lines.append("  (adjoint flux is neutron importance, not a physical flux)")
            lines.append(f"  importance peaking (thermal): peak / average = {self.peaking:.2f}")
            return "\n".join(lines)
        lines += [
            "  where the fission neutrons go (per neutron produced / k):",
            f"    absorbed  : {self.absorbed_fraction * 100:5.1f} %",
            f"    leaked    : {self.leakage_fraction * 100:5.1f} %",
            "",
            f"  flux peaking (thermal group): peak / average = {self.peaking:.2f}",
        ]
        if len(self._material_stats) > 1:
            lines.append("")
            lines.append(f"  {'material':<16}{'volume':>9}{'fission':>10}")
            for name, volf, _fis, fisf in self._material_stats:
                lines.append(f"    {name:<14}{volf * 100:7.1f}%{fisf * 100:9.1f}%")
        return "\n".join(lines)

    def __str__(self):
        return self.summary()

    def __repr__(self):
        s = "converged" if self.converged else "NOT CONVERGED"
        tag = "adjoint " if self.adjoint else ""
        return (f"ReactorResult({tag}k_eff={self.k_eff:.6f}, {self.reactivity_pcm:+.0f} pcm, "
                f"{s}, {self.method} on {self.device})")

    # ---- analysis (model-API P3) -----------------------------------------
    def effective_kinetics(self, adjoint, kinetics=None):
        """beta_eff, generation time and reactivity weighted by ``adjoint``.

        ``self`` is the forward solve and ``adjoint`` the adjoint solve of the
        same model (``steady(adjoint=True)``); ``kinetics`` defaults to the
        model's. Both must be converged (an unconverged solve raises), solved
        with the same ``solver_kwargs``. Diffusion results use the projected
        (adjoint-weighted) operators of the model, rebuilt with the solves'
        ``solver_kwargs`` (:attr:`solver_kwargs`: ``bcf``, ``df``, ``adf``,
        ...); triangular S_N results need both solves run with
        ``keep_solver=True``. Periodic lattices work. Returns
        :class:`garnet.quasistatic.EffectiveKinetics`.
        """
        from ._model_analysis import effective_kinetics
        return effective_kinetics(self, adjoint, kinetics)

    def pin_powers(self, sites, pin_centres, form, *, pin_kind=None, layer=None):
        """Pin powers of a hex-lattice reactor (:func:`garnet.pin_power.reconstruct_pin_powers`).

        sites : (n_sites, 2) assembly centres; pin_centres : (n_pins, 2) pin
        positions relative to the assembly centre; form : (n_pins,) form
        function. Returns ``(power (n_sites, n_pins[, nz]), xy)``. A forward
        flux only: an adjoint result raises.
        """
        from ._model_analysis import pin_powers
        return pin_powers(self, sites, pin_centres, form, pin_kind, layer)

    def power_at(self, points, *, layer=None):
        """Power density at (n, 2) points of a hex-lattice reactor (nearest
        cell). A forward flux only: an adjoint result raises."""
        from ._model_analysis import power_at
        return power_at(self, points, layer)

    def homogenize(self, regions, *, transport_correction=None):
        """Flux-volume weighted constants per region of an integer region map
        (one entry per cell; inactive cells are ignored; every region needs
        an active cell). A forward flux only: an adjoint result raises.
        Scattering moments of the fine materials are kept (collapsed like the
        P0 matrix) with the true total; ``transport_correction="outscatter"``
        or ``"diagonal"`` gives transport-corrected constants instead (total
        Sigma_tr, D = 1/(3 Sigma_tr), no moments; refused when no material
        carries a P1 moment). Returns :class:`garnet.model.Homogenized`."""
        from ._model_analysis import homogenize
        return homogenize(self, regions, transport_correction)

    def region_flux(self, regions):
        """(R, G) volume-average flux per region of an integer region map
        (inactive cells ignored). A forward flux only: an adjoint result
        raises."""
        from ._model_analysis import region_flux
        return region_flux(self, regions)

    # ---- postprocessing ---------------------------------------------------
    def basic_results(self, total_power=None, *, pins=None, sph=None, pitch=None,
                      assemblies=None):
        """k, balance, peaking and the power by material, layer and assembly
        as a dictionary (:meth:`garnet.postprocess.SteadyView.basic_results`;
        ``sph``, ``pitch`` and ``assemblies`` as in :func:`garnet.steady_view`,
        whose view also writes JSON and CSV)."""
        from .postprocess import steady_view
        return steady_view(self, sph=sph, pitch=pitch,
                           assemblies=assemblies).basic_results(total_power, pins=pins)

    def to_vtk(self, path, fields=None, groups=None, *, sph=None, **options):
        """Write the cells and fields as a ``.vtu`` file for ParaView or
        PyVista (:meth:`garnet.postprocess.SteadyView.to_vtk`: ``fields``,
        ``groups``, ``total_power``, ``normalization``, ``dtype``; ``sph`` a
        :class:`~garnet.SphResult`). Returns the path."""
        from .postprocess import steady_view
        return steady_view(self, sph=sph).to_vtk(path, fields, groups, **options)

    def to_pyvista(self, fields=None, groups=None, *, sph=None, **options):
        """The same as a ``pyvista.UnstructuredGrid`` (needs PyVista:
        ``pip install garnet[viz]``)."""
        from .postprocess import steady_view
        return steady_view(self, sph=sph).to_pyvista(fields, groups, **options)


class ModelResult(ReactorResult):
    """:class:`ReactorResult` for a structured :class:`Model` (keeps ``.model``)."""

    def __init__(self, model, result, method, adjoint=False, *, problem=None):
        self.raw = result
        materials, material_map, mix, weight = (
            (model.materials, model._map, model._mix_material, model._mix_weight)
            if problem is None else problem)
        if isinstance(materials, Material):
            materials = [materials]
        if material_map is None:
            material_map = np.zeros(model.grid.shape, dtype=np.int64)
        super().__init__(
            k_eff=result.k_eff, converged=result.converged,
            outer_iterations=result.outer_iterations,
            inner_iterations=result.inner_iterations,
            solve_seconds=result.solve_seconds, device=result.device, method=method,
            flux=result.flux_numpy, materials=materials,
            cell_material=material_map, cell_volume=model.grid.cell_volumes, adjoint=adjoint,
            mix_material=mix, mix_weight=weight,
            grid=model.grid, boundary_conditions=(normalize_bc(model._full_bc()), None),
            geometry_line=model._geometry_line(), boundary_line=model._boundary_line(),
            model=model)


_SPARK = " ▁▂▃▄▅▆▇█"


class TransientModelResult:
    """Common neutron-transient report for Cartesian, cylindrical and tri grids.

    Every transient begins from a steady-state solve, so that solution is kept
    here as :attr:`steady` (a :class:`ReactorResult`) and its eigenvalue as
    :attr:`k0`; the perturbation drives the power away from ``P(0) = 1``. The
    time and power arrays (:attr:`times`, :attr:`power`) are plain NumPy.
    """

    def __init__(self, model, tres, kinetics, *, steady_problem=None, method="diffusion",
                 problem_at=None):
        self.model = model
        # asked for the problem at the end by a view of the final state only
        self._problem_at = problem_at
        self.raw = tres
        self.kinetics = kinetics
        self.k0 = float(tres.k0)
        self.times = np.asarray(tres.times)
        self.power = np.asarray(tres.power)
        self.device = tres.device
        # a QuasiStaticResult has seconds/flux instead of solve_seconds/flux_numpy
        self.solve_seconds = getattr(tres, "solve_seconds", getattr(tres, "seconds", None))
        self.total_inner_iterations = getattr(tres, "total_inner_iterations", None)
        self.quasistatic = False
        if hasattr(tres, "flux_numpy"):
            self.flux = tres.flux_numpy                # final scalar flux
        else:
            flux = tres.flux
            self.flux = (np.stack([asnumpy(f) for f in flux])
                         if isinstance(flux, (list, tuple)) else np.asarray(asnumpy(flux)))
        self.method = method
        steady = tres.steady
        mesh = isinstance(model, MeshModel)
        if (method == "sn" or mesh and method == _transport.SN2D1D_METHOD
                ) and not hasattr(steady, "sn"):
            # an SNResult: adapt its fields (a quasi-static S_N steady state,
            # garnet._qs_shapes, comes adapted, its engine result as .sn)
            steady = _transport.sn_result(steady, np.shape(steady.flux)[1:] if mesh
                                          else model.grid.shape, tres.device, method)
        elif method == _transport.SN2D1D_METHOD and not mesh:   # the 2D/1D solver's own result
            steady = _transport.sn_result(steady.raw, model.grid.shape, tres.device, method)
        self.steady = model._wrap_result(steady, method, problem=steady_problem)
        if method in ("sn", _transport.SN2D1D_METHOD):
            self.steady.sweeps, self.steady.raw = steady.sweeps, steady.sn
        ip = int(np.argmax(self.power))
        self.peak_power, self.peak_time = float(self.power[ip]), float(self.times[ip])
        self.final_power, self.final_time = float(self.power[-1]), float(self.times[-1])
        self.dt = float(self.times[1] - self.times[0]) if self.times.size > 1 else 0.0

    def __getattr__(self, name):
        # Preserve solver telemetry, including fields added by later engines.
        raw = self.__dict__.get("raw")
        if raw is None:
            raise AttributeError(name)
        return getattr(raw, name)

    def __dir__(self):
        return sorted(set(super().__dir__()) | set(dir(self.raw)))

    def basic_results(self, total_power=None):
        """k0, the power history and the initial and final states as a
        dictionary (:meth:`garnet.postprocess_transient.TransientView.basic_results`;
        :func:`garnet.transient_view` also writes JSON, CSV and VTK)."""
        from .postprocess_transient import transient_view
        return transient_view(self, total_power=total_power).basic_results()

    @property
    def flux_numpy(self):
        return self.flux

    @property
    def precursors_numpy(self):
        """Copy final spatial precursor fields to NumPy when requested."""
        return asnumpy(self.raw.precursors)

    @property
    def step_widths(self):
        """Accepted widths in seconds, for fixed and adaptive schedules alike."""
        return np.diff(self.times)

    @property
    def n_steps(self):
        return self.times.size - 1

    def power_at(self, times):
        """Linearly sample recorded P/P0 inside the solved time span.

        This interpolates the saved history; it is not a higher-order dense
        output formula. Extrapolation and nonfinite sample times are rejected.
        """
        values = np.asarray(times, dtype=float)
        if (not np.all(np.isfinite(values)) or np.any(values < self.times[0]) or
                np.any(values > self.times[-1])):
            raise ValueError("sample times must lie inside the recorded time span")
        sampled = np.interp(values, self.times, self.power)
        return float(sampled) if values.ndim == 0 else sampled

    def _sparkline(self, width=48):
        p = self.power
        idx = np.linspace(0, len(p) - 1, min(width, len(p))).round().astype(int)
        s = p[idx]
        lo, hi = float(s.min()), float(s.max())
        lvl = (np.zeros(len(s), int) if hi - lo < 1e-12
               else np.clip(((s - lo) / (hi - lo) * 8).astype(int), 0, 8))
        return "".join(_SPARK[i] for i in lvl)

    def summary(self) -> str:
        kin = self.kinetics
        fam = "family" if kin.n_families == 1 else "families"
        scheme = (f"quasi-static {self.shape_method}, shape every {self.shape_dt:g} s"
                  if self.quasistatic else getattr(self.raw, "time_scheme", None) or
                  "backward-euler")
        lines = [
            "GARNET reactor transient",
            "=======================",
            f"  geometry    : {self.model._geometry_line()}",
            f"  groups      : {self.steady.n_groups}     boundary: {self.model._boundary_line()}",
            f"  kinetics    : {kin.n_families} delayed {fam}, " +
            ("material-dependent beta" if kin.beta.ndim == 2 else
             f"beta = {kin.beta_total * 1e5:.0f} pcm"),
            "",
            f"  initial steady state : k0 = {self.k0:.6f}  "
            f"(fission source normalised by k0; unperturbed -> P/P0 stays 1)",
            f"  time span            : 0 -> {self.final_time:g} s, "
            f"{self.n_steps} steps ({scheme}), {self.solve_seconds:.2f} s on {self.device}",
            "",
            "  power P/P0:",
            f"    peak      : {self.peak_power:.4f} at t = {self.peak_time:g} s",
            f"    final     : {self.final_power:.4f} at t = {self.final_time:g} s",
            f"    trace     : {self._sparkline()}",
            f"                [{self.power.min():.3g} .. {self.power.max():.3g}] over 0..{self.final_time:g} s",
            "",
            "  (.steady holds the full t=0 solution report)",
        ]
        return "\n".join(lines)

    def __str__(self):
        return self.summary()

    def __repr__(self):
        return (f"TransientModelResult(k0={self.k0:.6f}, P(end)={self.final_power:.4f} P0, "
                f"peak {self.peak_power:.4f} at t={self.peak_time:g}s, on {self.device})")


def _warn_painted_extent(axis, lo, hi, selected, length):
    """Warn when cell-centre selection paints a visibly different interval.

    Boxes keep their cell-centre semantics; each painted edge can move by up
    to half a cell, so the painted length may differ from the request by up to
    one cell. Half a cell or more of total mismatch (e.g. a 60 cm request
    painted as 51.4 cm on 17.1 cm cells) is reported rather than left silent.
    """
    if not np.any(selected):
        return
    d = length / selected.size
    index = np.flatnonzero(selected)
    painted = (index[0] * d, (index[-1] + 1) * d)
    wanted = (max(float(lo), 0.0), min(float(hi), length))
    mismatch = abs(painted[0] - wanted[0]) + abs(painted[1] - wanted[1])
    if mismatch >= 0.5 * d * (1.0 - 1e-9):
        warnings.warn(
            f"{axis} range ({float(lo):g}, {float(hi):g}) cm selects cell centres "
            f"painting ({painted[0]:g}, {painted[1]:g}) cm "
            f"({painted[1] - painted[0]:g} cm instead of {wanted[1] - wanted[0]:g} cm "
            f"on {d:g} cm cells); align the box edges with cell faces or refine "
            f"the mesh", UserWarning, stacklevel=3)


# ---------------------------------------------------------------------------
# Structured Cartesian model
# ---------------------------------------------------------------------------
class _NoInputsYet:
    """Stand-in for a stepper not yet built: ``materials_at(t, inputs)`` with
    the empty inputs a stepper starts with (``stepper(with_inputs=True)``
    validating ``initial_steady`` against the t = 0 problem)."""
    inputs: dict = {}


class _CoupledModel:
    """Common thermal-coupling API for Cartesian and triangular models."""

    def set_cavity(self, where, **options):
        """An empty channel by free flight between its walls: 3-D :class:`TriReactor` only
        (:meth:`TriReactor.set_cavity`); refused here."""
        refuse(self, "diffusion", "cavity")

    def _drift_symmetry_faces(self):
        """Domain faces ("x_lo", ...) a precursor flow must not cross: none
        (Model: its reflective x/y faces)."""
        return ()

    def _drift_symmetry_checked(self, solver_kwargs):
        """``solver_kwargs`` with its ``precursor_flow`` refused through the
        model's symmetry planes (garnet.precursor_drift.symmetry_checked)."""
        faces = self._drift_symmetry_faces()
        if not faces or (solver_kwargs or {}).get("precursor_flow") is None:
            return solver_kwargs
        from .precursor_drift import symmetry_checked
        return dict(solver_kwargs, precursor_flow=symmetry_checked(
            solver_kwargs["precursor_flow"], faces,
            f"of the {type(self).__name__} (reflective faces of set_boundary)"))

    # A model returned by sph() as ``out.model`` (2026-12-16). Its materials
    # carry diffusion's SPH transform (garnet.capabilities, the sph cells), so a
    # solve by another method refuses instead of running on them; after
    # SPH-DF it also carries the boundary factors (``_sph_bcf``, (G, *grid)),
    # merged into every diffusion solve of the model -- steady, transient,
    # stepper, quasi-static, coupled -- unless the caller gives its own
    # ``bcf``. They used to live in ``out.solver_kwargs`` only, and
    # ``out.model.steady()`` without them was 48 pcm off on a 2-ring hex
    # lattice with a vacuum edge (measured 2026-12-16). with_materials()
    # keeps both (same geometry and boundary regions).
    _sph_corrected = False
    _sph_bcf = None

    def _sph_method(self, method, what):
        """Refuse a non-diffusion ``method`` on an SPH-corrected model."""
        if self._sph_corrected and method != "diffusion":
            raise Unsupported(
                f"this model is SPH-corrected (sph()); its materials and boundary "
                f"factors are diffusion's, so {what}(method={method!r}) would solve "
                f"another equation with them. Run {method!r} on the uncorrected model")

    def _sph_options(self, method, solver_kwargs, what="steady"):
        """``solver_kwargs`` of a ``method`` solve of this model: an
        SPH-corrected model refuses a non-diffusion method and adds its SPH-DF
        boundary factors (``bcf``) unless the caller gives one."""
        self._sph_method(method, what)
        if self._sph_bcf is None or "bcf" in (solver_kwargs or {}):
            return solver_kwargs
        return dict(solver_kwargs or {}, bcf=self._sph_bcf)

    def _transient_problem(self, materials_at=None, state_at=None, at=None):
        """The ``problem_at`` of this model's transients, steppers and
        quasi-static runs, every method: the caller's ``materials_at``,
        ``state_at`` or ``at`` normalized once to a
        :class:`~garnet.problem_state.ProblemState`. A return of two arrays
        takes the model's volume blend (until 2026-12-16 the S_N and 2D/1D
        transients ran a drum core without its absorber then, k0 1.3 % off on
        a toy drum lattice; the other methods had it); an SPH-DF corrected
        model's boundary factors are added where the return has none (a
        5-entry return or a ProblemState is the caller's own and is kept)."""
        raw = self._plain_transient_problem(materials_at, state_at, at)
        geometry = self._coupling_geometry()
        blend = (geometry.get("mix_material"), geometry.get("mix_weight"))
        bcf = self._sph_bcf

        def problem_at(t):
            spec = raw(t)
            own = isinstance(spec, ProblemState)
            if not own:
                spec = tuple(spec)
                own = len(spec) == 5
            state = normalize_problem(spec, default_mix=blend)
            return state if bcf is None or own else state._replace(bcf=bcf)

        return problem_at

    def _plain_transient_problem(self, materials_at=None, state_at=None, at=None):
        callbacks = (materials_at, state_at, at)
        if sum(callback is not None for callback in callbacks) > 1:
            raise ValueError("use only one of materials_at, state_at or at/problem_at")
        if any(callback is not None and not callable(callback) for callback in callbacks):
            raise TypeError("transient callbacks must be callable")
        if at is not None:
            return at
        if state_at is not None:
            def state_problem(t):
                state = state_at(t)
                spec = self._state_problem(state)
                # a state that is itself an SPH-DF model brings its own factors
                bcf = getattr(state, "_sph_bcf", None)
                return spec if bcf is None else tuple(spec) + (bcf,)
            return state_problem
        geometry = self._coupling_geometry()
        base_materials, cache = self.materials, {}

        def problem_at(t):
            materials = (base_materials if materials_at is None else
                    replace_materials(base_materials, materials_at(t), context="materials_at"))
            key = tuple(id(m) for m in materials)
            if key not in cache:
                cache.clear()
                cache[key] = materials
            return (cache[key], geometry["material_map"],
                    geometry.get("mix_material"), geometry.get("mix_weight"))

        return problem_at

    def _initial_steady(self, result, problem, *, external_xs=False, method="diffusion"):
        """Validate public eigenpairs against the actual time-zero problem.
        Diffusion gets the raw eigenpair; a transport method the result itself
        (its eigen solver too: the transient checks the discretization)."""
        if not isinstance(result, ReactorResult):
            return result  # Low-level results retain their existing caller-owned contract.
        if result._external_xs or external_xs:
            raise ValueError("initial_steady has untracked cross-section updates; "
                             "solve a model with the explicit time-zero materials")
        if result.adjoint or result.method != method or not result.converged:
            raise ValueError(f"initial_steady must be a converged forward {method} result")
        geometry = self._coupling_geometry()
        normalize = normalize_tri_bc if isinstance(self.grid, TriGrid) else normalize_bc
        boundary = (normalize(geometry["bc"]), geometry.get("mask_bc"))
        if result.grid != self.grid or result.boundary_conditions != boundary:
            raise ValueError("initial_steady has incompatible grid or boundary conditions")
        materials, material_indices, mixed_material, mixed_weight = problem
        materials = [materials] if isinstance(materials, Material) else list(materials)
        material_indices = np.zeros(
            self.grid.shape,
            dtype=np.int64,
        ) if material_indices is None else material_indices
        keys = ("diffusion", "sigma_a", "nu_sigma_f", "sigma_s", "chi", "total")
        same_materials = len(materials) == len(result._materials) and all(
            all(np.array_equal(getattr(a, key), getattr(b, key)) for key in keys)
            for a, b in zip(materials, result._materials))
        active = geometry.get("active")
        active = np.ones(self.grid.shape, bool) if active is None else active
        if (not same_materials or not np.array_equal(material_indices, result._material_map) or
                not np.array_equal(mixed_material, result._mix_material) or
                not np.array_equal(mixed_weight, result._mix_weight) or
                not np.array_equal(active, result._active)):
            raise ValueError("initial_steady does not match the time-zero materials or maps")
        if method != "diffusion" and result.solver is None:
            raise ValueError(f"a {method} initial_steady needs its eigen solver: solve it with "
                             f"steady({method!r}, keep_solver=True)")
        return result.raw if method == "diffusion" else result

    def transient(self, t_end, dt, kinetics=None, materials_at=None, at=None,
                  device="auto", *, method="diffusion", transport=None, state_at=None,
                  event_times=None, on_step=None, precond_degree=0, precond_dtype=None,
                  linear_solver="cg", solver_kwargs=None, time=None, quasistatic=False,
                  shape_dt=None, shape_method="iqs",
                  **solve_kwargs) -> TransientModelResult:
        """Solve neutron kinetics from a time-zero critical equilibrium.

        ``method`` is ``"diffusion"`` (default), an SP_N/SDP_N name (``"sp3"``,
        ``"sdp3"``, ...; Cartesian, r-z and triangular models) or ``"sn"``
        (``transport=SN(...)``; TriReactor and 2-D Model). Every method takes
        the time schemes of ``TimeControl(scheme=..., weight=...,
        startup=..., adaptive=AdaptiveBDF(...))``, ``event_times`` and a list
        of step widths; adaptive FTM and the FTM schemes for diffusion and
        SP_N/SDP_N only. Settings a method's solver lacks raise.

        ``time`` is a :class:`garnet.TimeControl` (scheme, adaptive steps,
        frequency-transform settings); backward Euler with fixed steps when
        omitted.

        ``time=TimeControl(quasistatic=QuasiStatic(shape_dt=..., method=...))``
        runs the same neutron transient quasi-statically: point kinetics on
        the fine step ``dt`` (one width; a list of widths raises) with the
        flux shape updated every ``shape_dt``
        (default ``4 * dt``; ``method`` ``"iqs"``, predictor-corrector
        improved quasi-static, or ``"adiabatic"``); no thermal physics is
        needed. With ``shape_dt == dt`` IQS reproduces the full transient.
        The result and its ``steady`` carry ``method`` (k0 is that
        method's eigenvalue).
        The scheme and startup of the same TimeControl set the IQS shape
        corrector's march. ``quasistatic=True, shape_dt=, shape_method=`` are
        the deprecated spelling.

        ``materials_at(t)`` returns a partial name/index mapping or an ordered
        material list. ``state_at(t)`` selects cached models on the same grid;
        ``at(t)`` is the raw two/four-array escape hatch. Supply one callback.
        ``event_times`` splits fixed steps or aligns adaptive steps at control
        events and restarts its history. ``on_step(t, flux, power)`` runs after
        each accepted step; flux remains on the selected device.

        Tolerances and step-solver options go here as keywords; the time scheme
        and step control go in ``time=TimeControl(...)``.
        Adaptive controllers select monolithic stepping unless overridden.
        Additional constructor settings belong in ``solver_kwargs``. A public
        ``initial_steady`` is checked against the actual t=0 model before reuse.
        ``kinetics.chi_delayed`` may supply a shared or family-specific delayed
        spectrum, distinct from the total fission spectrum in ``Material.chi``.

        ``materials_at`` must return NEW Material objects whenever cross
        sections change. The solver caches its operator by the identity of the
        returned materials, so mutating a Material's arrays in place and
        returning the same object leaves the time-zero operator in use, silently.
        """
        method = _checked_transient_method(method, self, "transient")
        self._sph_method(method, "transient")
        solver_kwargs = self._drift_symmetry_checked(solver_kwargs)
        solve_kwargs = _time_options(type(self).__name__, time, solve_kwargs,
                                     quasistatic_ok=True)
        qs = _quasistatic_choice("transient", time, quasistatic, shape_dt, shape_method)
        if method == "diffusion":
            if transport is not None:
                refuse(self, method, "anisotropic_transient")
            if qs is None:                    # the quasi-static path checks its own options
                _check_keywords(solve_kwargs, TransientSolver.solve, "transient()")
        checked_materials(self.materials)
        kinetics_data = self.kinetics if kinetics is None else kinetics
        if kinetics_data is None:
            raise ValueError("no kinetics: call set_kinetics() or pass kinetics=")
        checked_kinetics(kinetics_data, self.n_groups, material_count=len(self.materials))
        problem_at = self._transient_problem(materials_at, state_at, at)
        writer, problem_at = _field_writer(self, on_step, solver_kwargs, problem_at, t_end, method)
        if qs is not None:
            # quasi-static marching (TimeControl.quasistatic): the same
            # transient, point kinetics on dt, the shape every shape_dt
            return self._neutron_quasistatic(
                t_end, dt, method, kinetics_data, problem_at, device, transport,
                event_times, on_step, precond_degree, precond_dtype, linear_solver,
                solver_kwargs, qs.shape_dt, qs.method, solve_kwargs)
        if method != "diffusion":
            if precond_degree != 0 or precond_dtype is not None or linear_solver != "cg":
                raise ValueError("precond_degree, precond_dtype and linear_solver are "
                                 f"diffusion settings, not {method!r}")
            if solve_kwargs.get("initial_steady") is not None:
                start = normalize_problem(problem_at(0.0)).arrays
                solve_kwargs["initial_steady"] = self._initial_steady(
                    solve_kwargs["initial_steady"], start, method=method)
            if (method in ("sn", _transport.SN2D1D_METHOD)
                    and any(k in solve_kwargs for k in ("adaptive_ftm", "ftm_kwargs"))):
                refuse(self, method, "adaptive_ftm")
            if (event_times is not None or "adaptive_bdf" in solve_kwargs
                    or "adaptive_ftm" in solve_kwargs):
                own_step_solver = "step_solver" in solve_kwargs
                dt, solve_kwargs = transient_schedule(t_end, dt, event_times, solve_kwargs)
                if not own_step_solver:        # a diffusion default, not a transport one
                    solve_kwargs.pop("step_solver", None)
            options = _with_on_step(solver_kwargs, on_step)
            solver = _transport.transient_solver(self, method, problem_at, kinetics_data,
                                                 device, transport, options)
            solve_kwargs = _retyped_time(solve_kwargs)
            _check_keywords(solve_kwargs, type(solver).solve, "transient()")
            result = solver.solve(t_end=t_end, dt=dt, **solve_kwargs)
            initial = normalize_problem(problem_at(0.0)).arrays
            view = TransientModelResult(self, result, kinetics_data, method=method,
                                        steady_problem=initial, problem_at=problem_at)
            return view if writer is None else writer._finish(view)
        solver, options = self._diffusion_transient_solver(
            problem_at, kinetics_data, device, precond_degree, precond_dtype, linear_solver,
            solver_kwargs, on_step)
        initial_problem = solver._unpack(problem_at(0.0))[:4]
        if solve_kwargs.get("initial_steady") is not None:
            solve_kwargs["initial_steady"] = self._initial_steady(
                solve_kwargs["initial_steady"], initial_problem,
                external_xs=options.get("xs_update_at") is not None)
        dt, solve_kwargs = transient_schedule(t_end, dt, event_times, solve_kwargs)
        result = solver.solve(t_end=t_end, dt=dt, **solve_kwargs)
        result_view = TransientModelResult(self, result, kinetics_data, steady_problem=initial_problem,
                                           problem_at=problem_at)
        result_view.steady._external_xs = options.get("xs_update_at") is not None
        return result_view if writer is None else writer._finish(result_view)

    def _diffusion_transient_solver(self, problem_at, kinetics_data, device, precond_degree,
                                    precond_dtype, linear_solver, solver_kwargs, on_step):
        """The diffusion TransientSolver of :meth:`transient` / :meth:`stepper`
        and its constructor options."""
        from .tri import TriGroupOperator

        if isinstance(self.grid, TriGrid):
            _transport.refuse_periodic(self, "diffusion")
        geometry = self._coupling_geometry()
        eig_solver = geometry.pop("solver_cls", TriDiffusionEigenSolver)
        own_solver = geometry.pop("linear_solver", "cg")         # a mesh: GMRES
        if linear_solver == "cg":
            linear_solver = own_solver
        constructor_options = dict(geometry, device=device, eig_solver=eig_solver,
                                   precond_degree=precond_degree, precond_dtype=precond_dtype,
                                   linear_solver=linear_solver)
        constructor_options.pop("material_map")
        constructor_options.pop("grid")
        if isinstance(self.grid, TriGrid):
            constructor_options["group_operator"] = TriGroupOperator
        options = _with_on_step(solver_kwargs, on_step)
        solver = TransientSolver(self.grid, problem_at, kinetics_data,
                                 **solver_options(constructor_options, options))
        return solver, options

    def stepper(self, t_end, dt, materials_at=None, at=None, device="auto", *,
                method="diffusion", transport=None, state_at=None, kinetics=None,
                solver_kwargs=None, time=None, with_inputs=False, precursor_flow=None,
                **solve_kwargs):
        """The transient of :meth:`transient` as a step-wise, checkpointable
        solver for a coupling host (:mod:`garnet.rollback`,
        :mod:`garnet.coupling_backends`), initialized at t = 0.

        ``advance(width)`` takes one step -- with adaptive control
        (``TimeControl(adaptive=AdaptiveBDF(...))``) one coupling window, the
        controller choosing the steps inside it and landing on its end, the
        BDF history restarted at each window start; ``save_state`` /
        ``restore_state`` and ``state_to_bytes`` / ``state_from_bytes`` go
        back to a saved state, bit for bit (the adaptive controller's state
        included); ``result()`` is the transient result so far. ``dt`` is the
        first step width (the step operators are built for it); ``t_end`` is
        the run's horizon (an adaptive controller needs it). Every method has
        a stepper, with the schemes of ``time=TimeControl(...)`` (a graded
        start excepted: the host chooses the widths), adaptive BDF windows and
        ``initial_steady`` (checked as for :meth:`transient`):
        ``"diffusion"``
        (:class:`~garnet.diffusion_stepper.DiffusionTransientStepper`; adaptive
        FTM too), SP_N/SDP_N with ``"sdp1"`` (adaptive FTM too;
        :class:`~garnet.spn_stepper.SDPNTransientStepper`), ``"sn"``
        (:class:`~garnet.sn_stepper.SNTransientStepper`) and ``"sn-2d1d"``
        (:class:`~garnet.sn2d1d_stepper.SN2D1DTransientStepper`: its flux,
        fission rate density and result in the grid layout, which the coupling
        maps index); adaptive transport steppers are wrapped in
        :class:`~garnet.time_march.AdaptiveWindowStepper`. Call
        ``stepper.restart()`` before the step leaving a discontinuity (every
        stepper has it; the diffusion stepper since 2026-12-14). Other
        keywords as for :meth:`transient`; the stepper's own settings
        (``tol_step``, ...) are the ``solve()`` keywords (for ``"sn-2d1d"``,
        those of :meth:`~garnet.sn2d1d_stepper.TransientSN2D1DSolver.stepper`).

        ``with_inputs=True``: ``materials_at(t, inputs)`` also receives the
        stepper's coupled input fields (``stepper.inputs``, set by
        ``set_input`` -- what the preCICE and MOOSE adapters call), e.g. a
        temperature field the cross sections depend on. Return the SAME
        Material objects while nothing changed (operators are rebuilt on a
        new object).

        ``precursor_flow``: moving fuel (diffusion, SP_N/SDP_N, S_N on
        2-D Cartesian grids and triangular lattices (2-D and prisms), and
        2D/1D: the ``precursor_flow`` cells of the capability registry), a
        :class:`~garnet.precursor_drift.PrecursorFlow` (on a triangular
        lattice built with the grid's TriGrid), a callable
        ``t -> PrecursorFlow`` or, with ``with_inputs=True``, ``(t, inputs)
        -> PrecursorFlow`` (a velocity from the host code, e.g. MOOSE
        variables mapped to inputs by ``moose_app(fields_in=...)``, or a
        face velocity or flux of a flow code on the same mesh:
        ``coupled_flow(location="face")``). Return the SAME object while the
        field is unchanged. See docs/precursor_drift.md.
        """
        method = _checked_transient_method(method, self, "stepper")
        self._sph_method(method, "stepper")
        if with_inputs is not True and with_inputs is not False:
            raise TypeError("with_inputs must be True or False")
        holder = {}
        if with_inputs:
            if materials_at is None and precursor_flow is not None and callable(precursor_flow):
                # only the velocity is coupled: the materials stay as built
                def materials_at(t, inputs):
                    return {}
            if materials_at is None or at is not None or state_at is not None:
                raise ValueError("with_inputs=True takes materials_at(t, inputs) only "
                                 "(or only a coupled precursor_flow)")
            coupled_materials = materials_at

            def materials_at(t):
                return coupled_materials(t, holder["stepper"].inputs)
        solve_kwargs = _time_options(type(self).__name__, time, solve_kwargs)
        checked_materials(self.materials)
        kinetics_data = self.kinetics if kinetics is None else kinetics
        if kinetics_data is None:
            raise ValueError("no kinetics: call set_kinetics() or pass kinetics=")
        checked_kinetics(kinetics_data, self.n_groups, material_count=len(self.materials))
        problem_at = self._transient_problem(materials_at, state_at, at)
        if np.ndim(dt) != 0 or not float(dt) > 0.0:
            raise ValueError("dt must be one positive step width")
        if precursor_flow is not None:
            solver_kwargs = dict(solver_kwargs or {})
            if "precursor_flow" in solver_kwargs:
                raise ValueError("precursor_flow was supplied both directly and in "
                                 "solver_kwargs")
            if with_inputs and callable(precursor_flow):
                coupled_flow = precursor_flow

                def precursor_flow(t):
                    return coupled_flow(t, holder["stepper"].inputs)
            solver_kwargs["precursor_flow"] = precursor_flow
        solver_kwargs = self._drift_symmetry_checked(solver_kwargs)
        if method == "diffusion":
            if transport is not None:
                refuse(self, method, "anisotropic_transient")
            from .diffusion_stepper import DiffusionTransientStepper
            _check_keywords(solve_kwargs, TransientSolver.solve, "stepper()")
            # the adaptive defaults of transient() (monolithic steps, the
            # controller's scheme): without them TimeControl(adaptive=...)
            # failed in the loop for want of step_solver="monolithic"
            _, solve_kwargs = transient_schedule(t_end, dt, None, solve_kwargs)
            solver, options = self._diffusion_transient_solver(
                problem_at, kinetics_data, device, 0, None, "cg", solver_kwargs, None)
            if solve_kwargs.get("initial_steady") is not None:
                # validated as transient() does; with_inputs: the stepper's
                # inputs at t = 0 are empty (a stand-in until it exists)
                holder.setdefault("stepper", _NoInputsYet())
                solve_kwargs["initial_steady"] = self._initial_steady(
                    solve_kwargs["initial_steady"], solver._unpack(problem_at(0.0))[:4],
                    external_xs=options.get("xs_update_at") is not None)
            stepper = DiffusionTransientStepper(solver, t_end=t_end, **solve_kwargs)
        else:
            if (method in ("sn", _transport.SN2D1D_METHOD)
                    and any(k in solve_kwargs for k in ("adaptive_ftm", "ftm_kwargs"))):
                refuse(self, method, "stepper_adaptive_ftm")
            # a uniform start-up (TimeControl's default) is how a stepper
            # marches anyway, as the diffusion stepper accepts it; a graded
            # one sets the widths, which the host chooses
            if solve_kwargs.get("bdf_startup") == "uniform":
                del solve_kwargs["bdf_startup"]
            if "bdf_startup" in solve_kwargs:
                refuse(self, method, "stepper_graded")
            scheduled = [k for k in ("bdf_restart_times",) if k in solve_kwargs]
            if scheduled:
                raise ValueError(f"{scheduled} belong to transient(): a stepper's host "
                                 "chooses the widths and calls stepper.restart() at an event")
            adaptive = solve_kwargs.pop("adaptive_bdf", None)
            if adaptive is not None:
                # the adaptive default scheme of transient() (transient_schedule)
                solve_kwargs.setdefault("time_scheme", "bdf1")
            doubling = solve_kwargs.pop("adaptive_ftm", None)
            if doubling is not None:
                if adaptive is not None:
                    raise ValueError("use adaptive_bdf or adaptive_ftm, not both")
                solve_kwargs.setdefault("time_scheme", "ftm-bdf2")
            if solve_kwargs.get("initial_steady") is not None:
                holder.setdefault("stepper", _NoInputsYet())
                start = normalize_problem(problem_at(0.0)).arrays
                solve_kwargs["initial_steady"] = self._initial_steady(
                    solve_kwargs["initial_steady"], start, method=method)
            solver = _transport.transient_solver(self, method, problem_at, kinetics_data,
                                                 device, transport, dict(solver_kwargs or {}))
            if method == _transport.SN2D1D_METHOD and hasattr(type(solver), "stepper"):
                # the 2D/1D transient's own stepper: its fields in the grid
                # layout the coupling maps index (sn2d1d_stepper.SN2D1DTransientStepper)
                _check_keywords(solve_kwargs, type(solver).stepper, "stepper()")
                stepper = solver.stepper(**solve_kwargs)
            else:
                _check_keywords(solve_kwargs, type(solver).solve, "stepper()")
                if method in ("sn", _transport.SN2D1D_METHOD):
                    # a mesh has a stepper of its own, with fields per cell
                    from .sn_stepper import SNTransientStepper
                    stepper = (type(solver)._stepper_cls or SNTransientStepper)(
                        solver, **solve_kwargs)
                else:                                   # SP_N / SDP_N, sdp1 included
                    from .spn_stepper import SDPNTransientStepper
                    stepper = SDPNTransientStepper(solver, **solve_kwargs)
            if adaptive is not None:
                # one coupling window per advance(), adaptive steps inside
                from .time_march import AdaptiveWindowStepper
                stepper = AdaptiveWindowStepper(stepper, t_end=t_end, adaptive=adaptive)
            elif doubling is not None:
                from .time_march import AdaptiveDoublingMarch, AdaptiveWindowStepper
                from .transient import _check_doubling_scheme
                _check_doubling_scheme(solver, stepper.scheme)
                stepper = AdaptiveWindowStepper(stepper, t_end=t_end, adaptive=doubling,
                                                march=AdaptiveDoublingMarch)
        holder["stepper"] = stepper
        stepper.initialize(float(dt))
        return stepper

    def field_map(self, fill: float = 0.0):
        """The active cells as a coupling vertex set
        (:class:`garnet.coupling_backends.CellFieldMap`: cell centroids, in
        the order of :func:`garnet.coupling.coupling_vertices`)."""
        from .coupling_backends import CellFieldMap
        return CellFieldMap.from_problem(self, fill)

    def face_geometry(self):
        """The faces of this model's grid as a flat face vector's geometry
        (:func:`garnet.coupling.face_geometry`: centroids, normals, areas,
        sides; the identical-mesh hand-shake of a coupled velocity)."""
        from .coupling import face_geometry
        return face_geometry(self.grid, getattr(self, "raster", None))

    def _checked_stepper(self, stepper):
        from .rollback import Steppable
        if not isinstance(stepper, Steppable):
            raise TypeError(f"{type(stepper).__name__} is not a checkpointable stepper: "
                            "use stepper()")
        grid = getattr(stepper.solver, "grid", None)
        if grid is not None and tuple(grid.shape) != tuple(self.grid.shape):
            raise ValueError("the stepper was not built on this model's grid")
        return stepper

    def precice_participant(self, participant, stepper, *, mesh, reads=None, writes=None,
                            write_scale=1.0, max_step=None, on_window=None,
                            face_reads=None, face_mesh=None, face_map=None,
                            face_unsigned=(), host_face_mesh=None, face_tol=None):
        """GARNET as a preCICE participant on this model's active cells
        (:class:`garnet.coupling_backends.PreciceAdapter`; ``run()`` it).

        participant : a ``precice.Participant`` (v3 API) built by the caller.
        stepper     : from :meth:`stepper`, initialized at t = 0.
        mesh        : the participant's mesh name in the configuration.
        reads       : {preCICE data name: stepper input name}.
        writes      : {preCICE data name: callable(stepper) -> cell field}
                      (default: ``{"Power": fission_rate_density}``).
        face_reads  : {preCICE data name: stepper input name} on the face mesh
                      ``face_mesh`` GARNET provides (``face_map``, default every
                      face of :meth:`face_geometry`, vector data), mapped
                      nearest-neighbour from the flow code's face mesh;
                      ``host_face_mesh`` (that mesh, received with
                      ``api-access="true"``) turns on the coincidence check.
                      ``face_unsigned``: data copied without sign (a density).
                      See :class:`~garnet.coupling_backends.PreciceAdapter`.
        Implicit coupling rolls the stepper back through its checkpoints.
        """
        from .coupling_backends import FaceFieldMap, PreciceAdapter, fission_rate_density
        if face_reads and face_map is None:
            face_map = FaceFieldMap.identity(self.face_geometry())
        return PreciceAdapter(
            participant, self._checked_stepper(stepper), mesh, self.field_map(),
            reads=dict(reads or {}),
            writes=dict(writes) if writes is not None else {"Power": fission_rate_density},
            write_scale=write_scale, max_step=max_step, on_window=on_window,
            face_reads=dict(face_reads or {}), face_mesh=face_mesh, face_map=face_map,
            face_unsigned=tuple(face_unsigned), host_face_mesh=host_face_mesh,
            face_tol=face_tol)

    def moose_app(self, stepper, *, fields_in=None, fields_out=None, out_scale=1.0,
                  max_step=None, maps=None, unsigned=()):
        """GARNET as a MOOSE MultiApp sub-application on this model's active
        cells (:class:`garnet.coupling_backends.MooseExternalApp`): the Python
        face of an ``ExternalProblem`` wrapper (solve, transfers, backup and
        restore as bytes). ``maps``: {MOOSE variable: CellFieldMap or
        FaceFieldMap} for variables on another vertex set (MOOSE's element
        order, faces); ``unsigned``: face variables without direction."""
        from .coupling_backends import MooseExternalApp
        return MooseExternalApp(self._checked_stepper(stepper), self.field_map(),
                                fields_in=fields_in, fields_out=fields_out,
                                out_scale=out_scale, max_step=max_step, maps=maps,
                                unsigned=unsigned)

    _QUASISTATIC_OPTIONS = frozenset((
        "initial_steady", "steady_kwargs", "shape_kwargs", "adjoint_kwargs", "adjoint_every",
        "shape_on_final", "residual_tol", "fallback_residual", "adjoint_residual_tol",
        "iqs_kwargs", "iqs_precond_degree", "iqs_substeps", "iqs_predictor_tol",
        "iqs_iteration_tol", "iqs_max_iterations", "profile", "verbose"))

    def _neutron_quasistatic(self, t_end, dt, method, kinetics, problem_at, device, transport,
                             event_times, on_step, precond_degree, precond_dtype,
                             linear_solver, solver_kwargs, shape_dt, shape_method, options):
        """transient(quasistatic=True): the quasi-static driver without thermal physics."""
        from .coupling import CouplingContext
        from .quasistatic import quasistatic_coupled_transient

        shapes = None
        if method == _transport.SN2D1D_METHOD or (method == "sn" and isinstance(self, MeshModel)):
            refuse(self, method, "quasistatic")
        if method == "sn":
            # S_N shapes (garnet._qs_shapes.SNShapeFamily): angular adjoint
            # weight, an S_N IQS corrector started from the angular flux
            from ._qs_shapes import SNShapeFamily
            if options.get("initial_steady") is not None:
                refuse(self, method, "quasistatic_initial_steady")
            shapes = SNShapeFamily(_transport.transient_solver(
                self, method, problem_at, kinetics, device, transport, {}))
            transport = None
        elif method != "diffusion":
            # SP_N/SDP_N shapes (garnet._qs_shapes): the method's own transient
            # solver supplies the eigen solvers and the IQS corrector march
            from ._qs_shapes import SDPNShapeFamily
            if transport is not None:
                refuse(self, method, "anisotropic_transient")
            if options.get("initial_steady") is not None:
                refuse(self, method, "quasistatic_initial_steady")
            shapes = SDPNShapeFamily.from_solver(_transport.transient_solver(
                self, method, problem_at, kinetics, device, None, {}))
        if transport is not None:
            refuse(self, method, "anisotropic_transient")
        if event_times is not None:
            refuse(self, method, "quasistatic_events")
        # a garnet.FieldWriter takes the shapes; no other observer
        from .postprocess_transient import FieldWriter
        writer = on_step if isinstance(on_step, FieldWriter) else None
        if ((on_step is not None and writer is None) or precond_degree != 0 or precond_dtype is not None
                or linear_solver != "cg" or solver_kwargs):
            raise ValueError("on_step (other than a garnet.FieldWriter), precond_degree, "
                             "precond_dtype, linear_solver and solver_kwargs are full-transient "
                             "settings, not quasi-static ones")
        if writer is not None:
            writer._check_shapes(options)
        # before the default shape_dt below: float() of a list of widths was a
        # TypeError instead of this refusal (the driver marches one fixed dt)
        if np.ndim(dt) != 0:
            refuse(self, method, "quasistatic_width_list")
        if shape_dt is None:
            # Four fine steps per shape: 2e-3 power error on the two-group
            # test core (x-z, x2.2 in 10 ms), 5x better than adiabatic, with a
            # quarter of the shape solves (test_model_quasistatic_neutron.py).
            shape_dt = 4.0 * float(dt)
        if shape_method not in ("iqs", "adiabatic"):
            raise ValueError(f"shape_method must be 'iqs' or 'adiabatic', got {shape_method!r}")
        from .options import LOOSE_TIME_KEYWORDS      # from time=, handled below
        unknown = sorted(set(options) - self._QUASISTATIC_OPTIONS - set(LOOSE_TIME_KEYWORDS))
        if unknown:
            raise TypeError(f"quasi-static transient() got unexpected keyword argument(s) "
                            f"{unknown}; accepted: {sorted(self._QUASISTATIC_OPTIONS)}")
        options = dict(options)
        # time=TimeControl(scheme=..., startup=...) sets the IQS corrector march
        timed = {k: options.pop(k) for k in LOOSE_TIME_KEYWORDS if k in options}
        if timed:
            options["iqs_kwargs"] = _iqs_time(timed, options.get("iqs_kwargs"), shape_method)
        initial = normalize_problem(problem_at(0.0)).arrays
        steady = options.pop("initial_steady", None)
        if steady is not None:
            options["initial_coupled"] = self._initial_steady(steady, initial)
        if isinstance(self.grid, TriGrid):
            _transport.refuse_periodic(self, "quasi-static")
        ctx = CouplingContext(materials=self.materials, kinetics=kinetics, device=device,
                              thermal_materials=None, feedback=None, total_power=None,
                              **self._coupling_geometry())
        if shapes is not None:
            options["shapes"] = shapes
        result = quasistatic_coupled_transient(ctx, t_end, dt, shape_dt=shape_dt,
                                               shape_method=shape_method,
                                               problem_at=problem_at, field_writer=writer,
                                               **options)
        # the method solved: k0 is its eigenvalue (the shapes' eigen solve), so
        # the result and its steady state are labelled with it, not "diffusion"
        view = TransientModelResult(self, result, kinetics, steady_problem=initial[:4],
                                    method=method, problem_at=problem_at)
        view.quasistatic = True
        view.shape_method, view.shape_dt = shape_method, float(shape_dt)
        return view if writer is None else writer._finish(view)

    def _ordered_thermal_materials(self, spec):
        from .thermal import ThermalMaterial

        if not isinstance(spec, Mapping):
            values = list(spec)
            if len(values) != len(self.materials):
                raise ValueError("thermal material list must align with materials")
            return values
        names = [m.name for m in self.materials]
        if any(not n for n in names) or len(set(names)) != len(names):
            raise ValueError("named thermal mapping needs unique non-empty material names")
        geometry = self._coupling_geometry()
        material_map = geometry["material_map"]
        active = geometry.get("active")
        active = np.ones(material_map.shape, bool) if active is None else active
        unknown = set(spec) - set(names)
        if unknown:
            raise ValueError(f"unknown thermal material names: {sorted(unknown)}")
        used = set(np.unique(material_map[active]).tolist())
        mix = geometry.get("mix_material")
        if mix is not None:
            used.update(np.unique(mix[
                active & (mix >= 0) & (geometry["mix_weight"] > 0)]).tolist())
        out = []
        for i, name in enumerate(names):
            if name in spec:
                out.append(spec[name])
            elif i not in used:
                out.append(ThermalMaterial(1e-12, name=f"inactive {name}"))
            else:
                raise ValueError(f"no thermal material supplied for active {name!r}")
        return out

    def _feedback_from_mapping(self, feedback_specs, ambient_temperature):
        from .feedback import ThermalFeedback

        names = [m.name for m in self.materials]
        if any(not n for n in names) or len(set(names)) != len(names):
            raise ValueError("named feedback mapping needs unique non-empty material names")
        unknown = set(feedback_specs) - set(names)
        if unknown:
            raise ValueError(f"unknown feedback material names: {sorted(unknown)}")
        rows, reference_temperatures, expansion = [], [], []
        any_groupwise = False
        any_expansion = False
        for name in names:
            feedback_spec = feedback_specs.get(name, FeedbackSpec(ambient_temperature))
            if isinstance(feedback_spec, Mapping):
                feedback_spec = FeedbackSpec(**feedback_spec)
            if not isinstance(feedback_spec, FeedbackSpec):
                raise TypeError("feedback mapping values must be FeedbackSpec or dict")
            row = np.atleast_1d(np.asarray(feedback_spec.doppler, dtype=float))
            if row.size not in (1, self.n_groups):
                raise ValueError(f"feedback for {name!r} needs scalar or "
                                 f"{self.n_groups}-group doppler")
            any_groupwise |= row.size > 1
            rows.append(row)
            reference_temperatures.append(float(feedback_spec.reference_temperature))
            expansion.append(0.0 if feedback_spec.expansion is None else float(feedback_spec.expansion))
            any_expansion |= feedback_spec.expansion is not None
        doppler = (np.vstack([np.broadcast_to(
            group_coefficients,
            (self.n_groups,),
        ) for group_coefficients in rows])
                   if any_groupwise else np.array([group_coefficients[0] for group_coefficients in rows]))
        return ThermalFeedback(reference_temperatures, doppler,
                               np.array(expansion) if any_expansion else None)

    def configure_thermal(self, thermal_materials, *, total_power, feedback=None,
                          thermal_bc="adiabatic", thermal_mask_bc="adiabatic",
                          ambient_temperature=300.0, warm_start=True,
                          eigen_kwargs=None):
        """Attach conduction and feedback data used by coupled calculations.

        ``thermal_materials`` may be a list in solver material order or a
        ``{material_name: ThermalMaterial}`` mapping. ``feedback`` may be an
        existing feedback object or a named mapping of :class:`FeedbackSpec`.
        Missing feedback entries mean zero feedback; inactive padding materials
        need not be present in the thermal mapping.
        """
        from .feedback import ThermalFeedback

        checked_materials(self.materials)
        thermal = self._ordered_thermal_materials(thermal_materials)
        if feedback is None:
            feedback = ThermalFeedback(
                np.full(len(self.materials), float(ambient_temperature)),
                np.zeros(len(self.materials)))
        elif isinstance(feedback, Mapping):
            feedback = self._feedback_from_mapping(feedback, ambient_temperature)
        if (hasattr(feedback, "n_materials") and
                feedback.n_materials != len(self.materials)):
            raise ValueError("feedback material count does not match reactor materials")
        if not np.isfinite(total_power) or total_power < 0.0:
            raise ValueError("total_power must be finite and non-negative")
        self._thermal_config = dict(
            thermal_materials=thermal, total_power=float(total_power),
            feedback=feedback, thermal_bc=thermal_bc,
            thermal_mask_bc=thermal_mask_bc,
            ambient_temperature=float(ambient_temperature),
            warm_start=bool(warm_start),
            eigen_kwargs=dict(eigen_kwargs or {"tol_k": 1e-9,
                                               "tol_source": 1e-8}))
        return self

    def coupling_context(self, *, device="auto", dtype=np.float64, **overrides):
        """Create the low-level :class:`CouplingContext` for advanced use."""
        from .coupling import CouplingContext

        if self._thermal_config is None:
            raise ValueError("thermal physics is not configured; call configure_thermal()")
        kw = dict(self._thermal_config)
        kw.update(overrides)
        geometry = self._coupling_geometry()
        return CouplingContext(
            materials=self.materials, kinetics=self.kinetics,
            device=device, dtype=dtype, **dict(geometry, **kw))

    def coupled_steady(self, *, device="auto", context_kwargs=None, method="diffusion",
                       **solve_kwargs):
        """Solve the self-consistent steady neutronics/thermal state.
        ``method`` is ``"diffusion"`` (another method raises: thermal coupling
        is diffusion only)."""
        from .coupling import CoupledSolver

        _diffusion_only(self, method, "coupled_steady", "coupled_steady")
        ctx = self.coupling_context(device=device, **(context_kwargs or {}))
        return CoupledSolver(ctx).solve(**solve_kwargs)

    def coupled_transient(self, t_end, dt, *, device="auto", problem_at=None,
                          state_at=None, materials_at=None, on_step=None, time=None,
                          quasistatic=False, shape_dt=None, shape_method="iqs",
                          method="diffusion", **kwargs):
        """Run a coupled diffusion/conduction transient (``method``
        ``"diffusion"``; another method raises: thermal coupling is diffusion
        only).

        Named ``materials_at`` and cached ``state_at`` follow neutron kinetics.
        ``on_step(t, flux, power, temperature)`` observes accepted neutron steps,
        after any due thermal exchange. Arrays stay on their current device and
        must be treated as read-only; copy them to retain a history.

        ``time=TimeControl(...)`` sets the neutron march (its scheme and
        adaptive settings, as ``transient_kwargs`` would). With
        ``quasistatic=QuasiStatic(shape_dt=..., method=...)`` in it, the
        transient runs quasi-statically (the deprecated spelling:
        ``quasistatic=True, shape_dt=, shape_method=``): the adjoint-weighted
        population amplitude and precursors advance every ``dt`` while the full
        spatial shape is corrected every ``shape_dt`` (default 2.0 s, a thermal
        time scale); the returned power includes the shape's adjoint-weighted
        fission-power factor. ``method`` is ``"iqs"`` (time-dependent
        improved quasi-static, default) or ``"adiabatic"`` (instantaneous eigen
        shapes). Residual thresholds can force early corrections or
        full-diffusion fallback intervals for rapid localized motion;
        ``iqs_predictor_tol`` rejects the current shape interval and retries it
        at half width when the corrector's end power disagrees with the
        amplitude march by more than that relative amount.
        ``adjoint_residual_tol`` can refresh a reused importance shape before
        its configured ``adjoint_every`` maximum age.
        """
        from .coupling import coupled_transient

        if self.kinetics is None:
            raise ValueError("no kinetics: call set_kinetics() first")
        from .options import TimeControl
        if time is not None and not isinstance(time, TimeControl):
            raise TypeError(f"time must be a garnet.TimeControl, got {type(time).__name__}")
        qs = _quasistatic_choice("coupled_transient", time, quasistatic, shape_dt, shape_method)
        _diffusion_only(self, method, "coupled_transient" if qs is None else "coupled_quasistatic",
                        "coupled_transient")
        timed = {} if time is None else time.solve_options()
        if (any(callback is not None for callback in (materials_at, state_at, problem_at))
                or self._sph_bcf is not None):
            # an SPH-DF model's boundary factors reach the steps through
            # problem_at (the context's eigen solves through its solver_cls)
            problem_at = self._transient_problem(materials_at, state_at, problem_at)
        writer, problem_at = _field_writer(self, on_step, None, problem_at, t_end, method)

        def finished(result):
            # what a view of the end needs besides the result (postprocess_transient)
            result._model = self
            result._problem_at = problem_at
            return result if writer is None else writer._finish(result)
        if qs is not None:
            from .quasistatic import quasistatic_coupled_transient
            if on_step is not None and writer is None:
                raise ValueError("on_step is not available for quasi-static transients, except "
                                 "a garnet.FieldWriter")
            if writer is not None:
                writer._check_shapes(kwargs)
            if timed:
                kwargs["iqs_kwargs"] = _iqs_time(timed, kwargs.get("iqs_kwargs"), qs.method)
            ctx = self.coupling_context(device=device)
            return finished(quasistatic_coupled_transient(
                ctx, t_end=t_end, dt=dt, shape_dt=2.0 if qs.shape_dt is None else qs.shape_dt,
                shape_method=qs.method, problem_at=problem_at, field_writer=writer, **kwargs))
        if timed:
            # time=TimeControl(...): the neutron march's settings, as the
            # loose transient_kwargs ones
            given = dict(kwargs.get("transient_kwargs") or {})
            clash = sorted(set(given) & set(timed))
            if clash:
                raise ValueError(f"{clash} given both in time= and in transient_kwargs")
            kwargs["transient_kwargs"] = {**given, **timed}
        if kwargs.get("transient_kwargs") is not None:
            _, kwargs["transient_kwargs"] = transient_schedule(
                t_end, dt, None, kwargs["transient_kwargs"])
        ctx = self.coupling_context(device=device)
        return finished(coupled_transient(ctx, t_end=t_end, dt=dt,
                                          problem_at=problem_at, on_step=on_step, **kwargs))

    def _solve_2d1d(self, solver, device, tol_k, tol_source, keep_solver, solve_kwargs,
                    solver_kwargs=None):
        """steady(method="sn-2d1d"): solve the 2D/1D solver and wrap its result."""
        _check_keywords(solve_kwargs, type(solver).solve, "steady()")
        raw = solver.solve(tol_k=tol_k, tol_source=tol_source, **solve_kwargs)
        res = _transport.sn_result(raw, self.grid.shape, device, _transport.SN2D1D_METHOD)
        out = self._wrap_result(res, _transport.SN2D1D_METHOD)
        out.sweeps, out.raw = res.sweeps, raw
        out._tol_source = tol_source         # garnet.SteadyView.angular_moments
        return _keep(out, solver, keep_solver, solver_kwargs)

    # ---- analysis (model-API P3) -----------------------------------------
    def reactivity_worth(self, perturbed, *, forward=None, adjoint=None, exact=False,
                         device="auto", tol_k=1e-8, tol_source=1e-7):
        """Reactivity worth of ``perturbed`` (same grid and boundaries, other
        materials, e.g. ``self.with_materials(...)``) by first-order
        perturbation theory, in pcm; ``exact=True`` adds 1/k - 1/k' from a
        second eigenvalue solve. ``forward``/``adjoint`` are this model's
        converged diffusion solves (an unconverged one raises), solved with
        the same ``solver_kwargs``; computed when omitted (an omitted adjoint
        on the forward's device, with its ``solver_kwargs``). Both operators, and the
        ``exact`` solve, are built with the forward's ``solver_kwargs``
        (``bcf``, ``df``, ``adf``, ``xs_update``, ...), so a null perturbation
        reads 0; the ``exact`` solve must converge. Periodic lattices work.
        Returns :class:`garnet.model.ReactivityWorth`.
        """
        from ._model_analysis import reactivity_worth
        return reactivity_worth(self, perturbed, forward, adjoint, exact, device,
                                tol_k, tol_source)

    def sph(self, reference, reference_regions, *, method="diffusion", device="auto",
            tol_k=1e-9, tol_source=1e-8, boundary_regions=None, **options):
        """SPH factors for this coarse model against a reference result.

        This model holds one homogenized material per region (region i is the
        active cells of material i; a material that fills no active cell, such
        as the void outside a :meth:`HexLattice.build`, is no region and keeps
        factor 1); ``reference_regions`` maps the reference's cells to the
        same region numbers. The reference is a converged forward result (an
        adjoint or unconverged one raises). This model is solved by diffusion
        only (another ``method`` raises: the corrected materials, the
        normalization and the boundary factors are those of the diffusion
        equation) and may not blend a second material into its cells
        (``mix_material``, e.g. drum arcs: raises).

        Which SPH, when neither ``boundary_regions`` nor ``normalization`` is
        given (measured 2026-12-16 on a 2-ring hex lattice with a vacuum edge:
        no correction -103 pcm, flux-volume SPH +237 pcm, SPH-DF 0.0000 pcm):

        * a 2-D :class:`TriReactor`, or a 2-D :class:`MeshModel` with a reference on a mesh
          (its own or another), whose edge leaks (vacuum or albedo):
          SPH-DF (Laboure et al. 2019, :func:`garnet.sph.sph_bcf_correct`),
          the boundary regions being the regions that own an exposed face. It
          reproduces k as well as the region rates and boundary leakages, and
          needs a diffusion reference (its boundary currents use its own
          ``solver_kwargs``) or an S_N one solved with ``keep_solver=True``;
        * everywhere else (other models, 3-D meshes, reflective or periodic lattices, an
          SP_N/SDP_N reference): plain SPH with ``normalization="none"`` and
          ``k_ref`` the reference k (:func:`garnet.sph.sph_correct`).

        A core meshed along its drums' absorber (HP-MR) needs factors for its fuel only:
        ``sph_regions`` = the fuel regions (one per assembly) with ``normalization="none"``.
        They exist at every drum angle and interpolate on a table of 30 degrees; factors for the
        drums too, or boundary factors, had no solution with the drums in (2027-01-01).

        ``normalization="flux-volume"`` or ``"none"`` asks for plain SPH
        explicitly (``k_ref`` defaults to the reference k for ``"none"``);
        ``boundary_regions`` asks for SPH-DF on those regions (with
        ``normalization=`` or ``k_ref=`` it raises). Further keywords go to the
        SPH solver (``tol``, ``max_iter``, ...).

        Returns a :class:`garnet.sph.SphResult`. ``out.model`` is this model
        with the corrected materials; after SPH-DF it also carries the
        boundary factors (``out.bcf_field``), which every diffusion solve of
        it -- steady, transient, stepper, quasi-static, coupled -- applies
        unless given its own ``bcf``, so ``out.model.steady()`` reproduces k
        alone (``out.solver_kwargs``, ``{"bcf": out.bcf_field}`` after SPH-DF
        and ``{}`` after plain SPH, says what was applied). A non-diffusion
        solve of ``out.model`` raises, as does its noise() after SPH-DF.
        Factors that miss the tolerance give a RuntimeWarning
        (``out.converged`` False) and then ``out.model`` raises;
        ``out.best_model`` holds the best factors found, for diagnosis.
        """
        from ._model_analysis import sph
        if self._sph_corrected:
            raise Unsupported("this model is already SPH-corrected: correct the uncorrected "
                             "coarse model (its homogenized materials) instead")
        out = sph(self, reference, reference_regions, method, device, tol_k, tol_source,
                  boundary_regions, **options)
        corrected = out.best_model          # .model raises when unconverged
        corrected._sph_corrected = True
        corrected._sph_bcf = out.solver_kwargs.get("bcf")
        return out

    def noise(self, omega, source, *, detectors=None, angular="diffusion", device="auto",
              solver_kwargs=None, **solve_kw):
        """Frequency-domain neutron noise at angular frequency ``omega`` (rad/s).

        Not a core solver of GARNET: important features are missing (listed
        under "Status" in :mod:`garnet.noise`).

        ``source`` is a :class:`garnet.noise.NoiseSource` with grid-shaped
        entries, or ``{material name: NoiseSource}`` with scalar entries that
        apply to every cell of that material. ``detectors`` is
        ``{name: garnet.Detector}``; their readings land in
        ``result.detectors`` (:class:`garnet.model.DetectorReading`). Needs
        kinetics. ``solver_kwargs`` are the static solve's constructor
        settings, as for :meth:`steady`: the noise solver takes ``dtype``,
        ``precond_degree`` and ``marshak_vacuum``; any other (``bcf``, ``df``,
        ``adf``, ``xs_update``, ...) raises, since its operators cannot carry
        it. Returns :class:`garnet.noise.NoiseResult`.
        """
        if getattr(self, "cavity", None) is not None:
            raise Unsupported("the noise solver has no streaming cavity: model.set_cavity(None) "
                              "meshes the channel")
        if getattr(self, "axial_diffusion_limit", None) is not None:
            raise Unsupported("the noise solver has no axial_diffusion_limit, which this core "
                              "carries: set model.axial_diffusion_limit = None for its former "
                              "leakage")
        from ._model_analysis import noise
        self._sph_method(angular, "noise")
        if self._sph_bcf is not None:
            raise Unsupported("the noise operators cannot carry this SPH-DF model's "
                              "boundary factors (bcf)")
        return noise(self, omega, source, angular, device, detectors,
                     solver_kwargs=solver_kwargs, **solve_kw)


class Model(_CoupledModel):
    """A rectangular reactor defined in centimetres and painted with materials.

    size  : physical extent, ``(Lx,)``, ``(Lx, Ly)`` or ``(Lx, Ly, Lz)`` in cm;
            its length sets the dimensionality. cells : cells per axis.

    Call :meth:`fill` (the background material), then any :meth:`add_box` /
    :meth:`set_boundary`, then :meth:`steady`. Methods return ``self`` for chaining.
    """

    def __init__(self, size, cells):
        size = tuple(float(s) for s in np.atleast_1d(size))
        counts = np.atleast_1d(cells)
        if (counts.ndim != 1 or not np.all(np.isfinite(counts)) or
                np.any(counts < 1) or np.any(counts != np.floor(counts)) or
                counts.dtype.kind == "b"):
            raise ValueError("cells must contain positive integers")
        cells = tuple(int(c) for c in counts)
        if len(size) != len(cells):
            raise ValueError("size and cells must have the same length")
        if not 1 <= len(size) <= 3:
            raise ValueError("size must be 1, 2 or 3 numbers (1D/2D/3D)")
        if any(not np.isfinite(s) or s <= 0 for s in size):
            raise ValueError("sizes must be positive and cell counts >= 1")
        self.ndim = len(size)
        self.size = size
        self.cells = cells
        self._shape = tuple(list(cells) + [1] * (3 - self.ndim))
        self._size3 = tuple(list(size) + [1.0] * (3 - self.ndim))
        self._materials: list[Material] = []
        self._map = np.zeros(self._shape, dtype=np.int64)
        self._bc = ["vacuum"] * self.ndim
        self._kinetics = None
        self._thermal_config = None
        self._mix_material = self._mix_weight = None
        self.grid = Grid(shape=self._shape, size=self._size3)
        self._centers = [(np.arange(n) + 0.5) * (L / n)
                         for n, L in zip(self._shape, self._size3)]

    @classmethod
    def from_grid(cls, grid, materials, material_map=None, *, bc="vacuum", kinetics=None,
                  mix_material=None, mix_weight=None):
        """Wrap an existing structured problem without repainting its regions.

        ``mix_material``/``mix_weight`` (per cell, shaped like the grid) blend a
        partner material into a cell by volume fraction, as the solvers' own
        volume mixing does (pin-resolved C5G7: the fuel-covered fraction of a
        moderator cell). Painting a cell later (:meth:`add_box`) makes it pure.

        Cylindrical grids return a :class:`CylindricalModel`. On a Cartesian
        grid, trailing single-cell axes are collapsed exactly as in a model
        built directly from a 1-D/2-D ``size``: the model's ``ndim`` excludes
        them and a scalar ``bc`` applies to the real axes only, so collapsed
        axes stay reflective. Naming a non-reflective face on a single-cell
        axis in an explicit per-axis or per-face ``bc`` keeps that axis (a
        physical one-cell slab). The grid's physical thickness is retained.
        Maps and material ordering are copied; the grid is immutable and shared.
        """
        if not isinstance(grid, Grid):
            raise TypeError("from_grid needs a Grid; use TriReactor for triangular grids")
        if grid.geometry == "cylindrical":
            out = CylindricalModel(radius=grid.size[0], height=grid.size[2],
                                   cells=(grid.shape[0], grid.shape[2]))
            faces = normalize_bc(bc)
            out._bc = [faces[0], faces[2]]
        else:
            if cls is CylindricalModel:
                raise ValueError("CylindricalModel.from_grid needs cylindrical geometry")
            faces = normalize_bc(bc)
            ndim = 3
            # A scalar spec means "every real face"; an explicit sequence may
            # deliberately close a single-cell axis, which then stays real.
            explicit = not isinstance(bc, (str, numbers.Real))
            while (ndim > 1 and grid.shape[ndim - 1] == 1 and
                   not (explicit and any(face_alpha(f) != 0.0 for f in faces[ndim - 1]))):
                ndim -= 1
            out = cls(size=grid.size[:ndim], cells=grid.shape[:ndim])
            out._size3 = tuple(float(s) for s in grid.size)
            out._centers = [(np.arange(n) + 0.5) * (L / n)
                            for n, L in zip(out._shape, out._size3)]
            out._bc = list(faces[:ndim])
        out.grid = grid
        out._materials = checked_materials([materials] if isinstance(materials, Material) else materials)
        out._map = checked_map(material_map, grid.shape, len(out._materials))
        out._mix_material, out._mix_weight = _checked_mix(
            mix_material, mix_weight, grid.shape, len(out._materials))
        if kinetics is not None:
            out.set_kinetics(kinetics)
        return out

    def _wrap_result(self, result, method="diffusion", adjoint=False, *, problem=None):
        return ModelResult(self, result, method, adjoint=adjoint, problem=problem)

    def _index(self, material):
        checked_materials([material], groups=self.n_groups)
        for i, m in enumerate(self._materials):
            if m is material:
                return i
        self._materials.append(material)
        self._thermal_config = None
        return len(self._materials) - 1

    def fill(self, material) -> "Model":
        """Fill the whole core, clearing earlier material assignments.
        Kinetics attached before (:meth:`set_kinetics`) must have this
        material's group count."""
        materials = checked_materials([material])
        if self._kinetics is not None:
            # set_kinetics before fill had no groups to check against; the
            # material count is checked when the transient runs
            checked_kinetics(self._kinetics, materials[0].n_groups)
        self._materials = materials
        self._thermal_config = None
        self._map[...] = 0
        self._mix_material = self._mix_weight = None
        return self

    def add_box(self, material, x=None, y=None, z=None) -> "Model":
        """Paint an axis-aligned box (ranges in cm; ``None`` spans the whole core)."""
        if not self._materials:
            raise ValueError("call fill() to set the background material first")
        mask = np.ones(self._shape, dtype=bool)
        for ax, rng in enumerate((x, y, z)):
            if rng is None:
                continue
            if ax >= self.ndim:
                raise ValueError(f"cannot set {_AXES[ax]} range on a {self.ndim}D model")
            lo, hi = box_range(rng, _AXES[ax])
            sel = (self._centers[ax] >= lo) & (self._centers[ax] <= hi)
            _warn_painted_extent(_AXES[ax], lo, hi, sel, self._size3[ax])
            shape = [1, 1, 1]
            shape[ax] = self._shape[ax]
            mask &= sel.reshape(shape)
        if not np.any(mask):
            raise ValueError("box selects no cell centres; check its bounds and mesh resolution")
        self._paint(mask, material)
        return self

    def _paint(self, mask, material):
        """Paint ``material`` into the cells of ``mask`` (Cartesian boxes and
        r-z regions alike): a painted cell is pure, its volume mix cleared."""
        self._map[mask] = self._index(material)
        if self._mix_material is not None:
            self._mix_material = self._mix_material.copy()
            self._mix_weight = self._mix_weight.copy()
            self._mix_material[mask] = -1
            self._mix_weight[mask] = 0.0

    def set_boundary(self, spec=None, *, x=None, y=None, z=None) -> "Model":
        """Boundary conditions by name (``"vacuum"``/``"reflective"``/``"zero-flux"``/
        albedo). ``spec`` sets every real axis; ``x``/``y``/``z`` override one axis
        (a face spec or a ``(lo, hi)`` pair). Collapsed axes stay reflective."""
        boundary = list(self._bc) if spec is None else [spec] * self.ndim
        for ax, val in enumerate((x, y, z)):
            if val is None:
                continue
            if ax >= self.ndim:
                raise ValueError(f"cannot set {_AXES[ax]} boundary on a {self.ndim}D model")
            boundary[ax] = val
        normalize_bc(tuple(boundary + ["reflective"] * (3 - self.ndim)))
        self._bc = boundary
        return self

    def refine(self, where=None, levels: int = 1, *, axial: bool = False) -> "MeshModel":
        """This model with some cells split, as a :class:`MeshModel`.

        Every selected cell becomes 2**levels x 2**levels cells; on a 3-D model
        the layers stay whole unless ``axial=True`` splits them as often. Cells
        around the selection are split too where needed for face neighbours to
        differ by at most one level, the hanging nodes of the interfaces being
        coupled conservatively.

        where  : the cells, as a boolean mask (shape ``cells``; on a 3-D model
                 also (nx, ny), every layer), a callable ``centre -> bool``
                 (centre an (x, y[, z]) array in cm), or a material name or list
                 of names (their cells, volume-mixed ones included). ``None``:
                 all.
        levels : 0 (the structured mesh as it is, same k) or more.

        Materials, volume mixes, kinetics and the boundary law of every side
        carry over: a split cell's parts have its composition. Paint after
        refining (:meth:`MeshModel.add_box`, :meth:`MeshModel.assign`) for a
        geometry the coarse cells do not resolve. ``.parent`` of the result is
        the flat (C-order) index of the cell each mesh cell lies in, ``.level``
        its split level. Later changes of this model do not reach the result,
        and a thermal configuration is not carried over (a MeshModel has
        none). It solves what a MeshModel solves: diffusion, steady, adjoint
        and transient.
        """
        from .local_refinement import refine_model
        return refine_model(self, where, levels, axial)

    @property
    def material_map(self) -> np.ndarray:
        """Per-cell material index, squeezed to the model's dimension."""
        return self._map.reshape(self.cells).copy()

    @property
    def mix_material(self):
        """Per-cell volume-mix partner index (-1 where pure), or ``None``."""
        return None if self._mix_material is None else self._mix_material.reshape(self.cells).copy()

    @property
    def mix_weight(self):
        """Per-cell volume fraction of the mix partner, or ``None``."""
        return None if self._mix_weight is None else self._mix_weight.reshape(self.cells).copy()

    @property
    def materials(self) -> list:
        """Materials in index order (index 0 is the background fill)."""
        return list(self._materials)

    @property
    def n_groups(self):
        if not self._materials:
            raise ValueError("empty model: call fill() with a material first")
        return self._materials[0].n_groups

    @property
    def kinetics(self):
        return self._kinetics

    def with_materials(self, materials) -> "Model":
        """Copy this model with a full material list or partial name/index mapping.

        ``core.with_materials({"fuel": hot_fuel})`` preserves the original
        geometry, boundary conditions, kinetics and thermal configuration.
        """
        values = replace_materials(self._materials, materials)
        out = copy(self)
        out._materials = values
        out._map = self._map.copy()
        out._mix_material, out._mix_weight = _checked_mix(
            self._mix_material, self._mix_weight, self.grid.shape, len(values))
        out._bc = list(self._bc)
        out._thermal_config = (None if self._thermal_config is None else
                               dict(self._thermal_config))
        return out

    def _noise_map(self):
        return self._map

    def _noise_geometry(self):
        geometry = dict(bc=self._full_bc())
        if self._mix_material is not None:
            geometry.update(mix_material=self._mix_material, mix_weight=self._mix_weight)
        return geometry

    def _coupling_geometry(self):
        geometry = dict(grid=self.grid, material_map=self._map, bc=self._full_bc(),
                        solver_cls=DiffusionEigenSolver)
        if self._mix_material is not None:
            geometry.update(mix_material=self._mix_material, mix_weight=self._mix_weight)
        return geometry

    def _state_problem(self, state):
        if not isinstance(state, Model):
            raise TypeError("state_at must return a Model")
        if state.grid != self.grid or state.ndim != self.ndim:
            raise ValueError("state_at must preserve grid dimensions and physical size")
        if normalize_bc(state._full_bc()) != normalize_bc(self._full_bc()):
            raise ValueError("state_at must preserve boundary conditions")
        checked_materials(state.materials, count=len(self.materials),
                          groups=self.n_groups, context="state_at materials")
        return state._materials, state._map, state._mix_material, state._mix_weight

    def _full_bc(self):
        return tuple(self._bc[ax] if ax < self.ndim else "reflective" for ax in range(3))

    def _drift_symmetry_faces(self):
        # a Cartesian model's reflective x/y faces are symmetry planes (a
        # half or quarter core): moving fuel must not cross them. Not its z
        # faces (a 2-D model's are an infinite-height idealization, a 3-D
        # model's reflective end carries axial flow in tests) nor an axis a
        # lower dimension collapses; CylindricalModel: none (r = 0 has no area)
        if self.grid.geometry != "cartesian":
            return ()
        from .stencil import normalize_bc
        bc = normalize_bc(self._full_bc())
        return tuple(f"{ax}_{side}" for a, ax in enumerate("xy") if a < self.ndim
                     for side, spec in zip(("lo", "hi"), bc[a]) if spec == "reflective")

    @property
    def boundary_conditions(self):
        """The per-axis boundary specs ``(x, y, z)`` the solvers receive; axes
        collapsed by a lower dimension are reflective."""
        return self._full_bc()

    def _geometry_line(self):
        dims = " x ".join(f"{s:g}" for s in self.size) + " cm"
        cells = " x ".join(str(c) for c in self.cells)
        return f"{dims},  {cells} cells ({int(np.prod(self.cells)):,})  [{self.ndim}D]"

    def _boundary_line(self):
        parts = []
        for ax in range(self.ndim):
            spec = self._bc[ax]
            parts.append(f"{_AXES[ax]}: {spec[0]}/{spec[1]}" if isinstance(spec, (list, tuple))
                         else f"{_AXES[ax]}: {spec}")
        if self.ndim < 3:
            parts.append("collapsed axes reflective")
        return " | ".join(parts)

    def steady(self, method: str = "diffusion", device: str = "auto", adjoint: bool = False,
               tol_k: float = 1e-7, tol_source: float = 1e-6, *, solver_kwargs=None,
               keep_solver: bool = False, transport=None, transport_region=None,
               eigen=None, **solve_kw) -> ModelResult:
        """Solve the k-eigenvalue problem and return a :class:`ModelResult`.

        method : ``"diffusion"``, ``"sp1"``/``"sp3"``/``"sp5"``/``"sp7"``, the
        simplified double-PN approximations ``"sdp1"``/``"sdp2"``/``"sdp3"``
        (equal-cost to SP3/SP5/SP7, more accurate than SPN in strongly
        heterogeneous media), ``"sn"`` (discrete ordinates, 2-D),
        ``"hybrid-sn"`` (deprecated: S_N in ``transport_region``, diffusion elsewhere) or
        ``"sn-2d1d"`` (3-D: planar S_N per z layer, axial diffusion/SP_N,
        3-D CMFD).
        transport : :class:`garnet.SN` settings for the S_N methods,
                    :class:`garnet.SN2D1D` for ``"sn-2d1d"``.
        transport_region : for ``"hybrid-sn"``: material names or a bool mask
                           (each connected region a rectangle); for an
                           SP_N/SDP_N method, the cells that keep the angular
                           block (the solver's ``hybrid_mask``), diffusion
                           elsewhere.
        device : ``"auto"``/``"cpu"``/``"gpu"``.
        adjoint : solve the adjoint (importance) problem instead of the forward one.
        eigen : :class:`garnet.EigenControl`, the eigenvalue iteration of diffusion,
                SP_N and SDP_N (Wielandt shift, Anderson depth, CMFD, precision).
        solver_kwargs : constructor settings such as precond_degree;
                        the remaining keywords are passed to solve().
        keep_solver : keep the eigen-solver on the result as ``result.solver``
                      (off by default: on a GPU it holds the device arrays).
        """
        if not self._materials:
            raise ValueError("empty model: call fill() with a material first")
        method = _checked_method(self, method, _STRUCTURED, transport, transport_region)
        solver_kwargs, solve_kw = _eigen_options(eigen, method, solver_kwargs, solve_kw)
        solver_kwargs = self._sph_options(method, solver_kwargs)
        if method == _transport.SN2D1D_METHOD:
            solver = _transport.sn2d1d_solver(self, device, adjoint, transport, solver_kwargs)
            return self._solve_2d1d(solver, device, tol_k, tol_source, keep_solver, solve_kw,
                                    solver_kwargs)
        if method in _transport.SN_METHODS:
            solver = _transport.cartesian_solver(self, method, device, adjoint, transport,
                                                 transport_region, solver_kwargs)
            _check_keywords(solve_kw, type(solver).solve, "steady()")
            raw = solver.solve(tol_k=tol_k, tol_source=tol_source, **solve_kw)
            res = _transport.sn_result(raw, self.grid.shape, device, method)
            out = self._wrap_result(res, method, adjoint=adjoint)
            out.sweeps, out.raw = res.sweeps, raw
            out._tol_source = tol_source         # garnet.SteadyView.angular_moments
            return _keep(out, solver, keep_solver, solver_kwargs)
        _check_keywords(solve_kw, _STRUCTURED[method].solve, "steady()")
        solver_kwargs = _hybrid_mask_options(self, transport_region, solver_kwargs,
                                             self._materials, self._map)
        solver = self._eigen_solver(method, device, solver_kwargs)
        res = solver.solve(tol_k=tol_k, tol_source=tol_source, adjoint=adjoint, **solve_kw)
        out = self._wrap_result(res, method, adjoint=adjoint)
        out._external_xs = (solver_kwargs or {}).get("xs_update") is not None
        return _keep(out, solver, keep_solver, solver_kwargs)

    def _eigen_solver(self, method="diffusion", device="auto", solver_kwargs=None):
        """The diffusion/SP_N/SDP_N eigen-solver :meth:`steady` uses, not yet solved."""
        if not self._materials:
            raise ValueError("empty model: call fill() with a material first")
        groups = self._materials[0].n_groups
        if any(m.n_groups != groups for m in self._materials):
            raise ValueError("all materials must have the same number of groups")
        material = self._materials[0] if len(self._materials) == 1 else self._materials
        kw = dict(bc=self._full_bc(), device=device)
        if len(self._materials) > 1:
            kw["material_map"] = self._map
        if self._mix_material is not None:
            kw.update(mix_material=self._mix_material, mix_weight=self._mix_weight)
        return _STRUCTURED[method](self.grid, material, **solver_options(kw, solver_kwargs))

    def set_kinetics(self, kinetics) -> "Model":
        """Attach delayed-neutron and velocity data, a :class:`garnet.Kinetics`.

        ``chi_delayed`` (on the Kinetics) is a shared (groups,) spectrum or a
        (families, groups) table, distinct from total ``Material.chi``.
        Before :meth:`fill`, the group count is checked when fill runs.
        """
        kinetics = _kinetics_argument(kinetics)
        if self._materials:
            checked_kinetics(kinetics, self.n_groups, material_count=len(self.materials))
        self._kinetics = kinetics
        return self



# ---------------------------------------------------------------------------
# Cylindrical r-z model
# ---------------------------------------------------------------------------
class CylindricalModel(Model):
    """A full body of revolution painted in radial/axial centimetres.

    ``cells=(nr, nz)``; the internal grid/flux shape remains ``(nr, 1, nz)``.
    Powers and inventories use full annular volumes, independent of a dummy
    Cartesian thickness. The symmetry axis at r=0 has zero boundary area.
    """

    def __init__(self, radius, height, cells):
        if len(cells) != 2:
            raise ValueError("cylindrical cells must be (nr, nz)")
        super().__init__(size=(radius, 1.0, height), cells=(cells[0], 1, cells[1]))
        self.radius, self.height = float(radius), float(height)
        self.ndim = 2
        self.size = (self.radius, self.height)
        self.cells = (self._shape[0], self._shape[2])
        self.grid = Grid(self._shape, self._size3, geometry="cylindrical")
        self._bc = [("reflective", "vacuum"), "vacuum"]

    @property
    def radial_centers(self):
        return self.grid.cell_centers(0)

    @property
    def axial_centers(self):
        return self.grid.cell_centers(2)

    def add_box(self, material, *, r=None, z=None) -> "CylindricalModel":
        """Paint an annular axial region using cell-centre r/z ranges in cm.
        A painted cell is pure (its volume mix, :meth:`Model.from_grid`, is
        cleared), as in :meth:`Model.add_box`."""
        if not self._materials:
            raise ValueError("call fill() first")
        mask = np.ones(self._shape, dtype=bool)
        for axis, name, bounds in ((0, "r", r), (2, "z", z)):
            if bounds is not None:
                lo, hi = box_range(bounds, name)
                shape = [1, 1, 1]
                shape[axis] = self._shape[axis]
                sel = (self._centers[axis] >= lo) & (self._centers[axis] <= hi)
                _warn_painted_extent(name, lo, hi, sel, self._size3[axis])
                mask &= sel.reshape(shape)
        if not np.any(mask):
            raise ValueError("region selects no cell centres; check r/z bounds and resolution")
        self._paint(mask, material)
        return self

    add_region = add_box

    def refine(self, *args, **kwargs):
        """Not available on r-z models (annular cells): raises."""
        raise NotImplementedError("refine is not available on a CylindricalModel; "
                                  "give it more cells")

    def set_boundary(self, spec=None, *, r=None, z=None) -> "CylindricalModel":
        """Set the outer radial and axial boundaries; the axis is natural.

        ``r="vacuum"`` sets the cylinder wall. ``z=("reflective", "vacuum")``
        sets the bottom/top faces separately. A radial pair is accepted for
        compatibility with existing grids; its r=0 entry has zero area.
        """
        boundary = list(self._bc)
        for index, value in ((0, r if r is not None else spec),
                             (1, z if z is not None else spec)):
            if value is not None:
                boundary[index] = (("reflective", value)
                                   if index == 0 and np.ndim(value) == 0 else value)
        normalize_bc((boundary[0], "reflective", boundary[1]))
        self._bc = boundary
        return self

    def _full_bc(self):
        return self._bc[0], "reflective", self._bc[1]

    def _geometry_line(self):
        return (f"r=0..{self.radius:g} cm, z=0..{self.height:g} cm, "
                f"{self.cells[0]} x {self.cells[1]} annular cells [r-z]")

    def _boundary_line(self):
        return f"r: {self._bc[0]} | z: {self._bc[1]} | r=0 natural axis"


# ---------------------------------------------------------------------------
# Unstructured mesh model
# ---------------------------------------------------------------------------
class MeshModel(_CoupledModel):
    """An unstructured-mesh reactor: assign materials to the cells of a Gmsh mesh.

    mesh : a path to a Gmsh ``.msh`` file, or an assembled :class:`~garnet.Mesh`
           (2-D triangles/quads or 3-D tets/hexes/prisms).
    scale : for a path, the factor :func:`~garnet.mesh.read_gmsh` applies to
            every node coordinate: lengths are cm, so a mesh drawn in mm needs
            ``scale=0.1`` (in m, ``scale=100``). An assembled Mesh keeps its
            coordinates: a scale other than 1 raises.

    Assign with :meth:`fill` (all cells), then :meth:`assign` (by physical
    group name or tag, or a boolean/callable selector) and :meth:`add_box`
    (by cell centroid), then
    :meth:`set_boundary` and :meth:`steady`. Solves diffusion or SP_N/SDP_N
    with the matrix-free finite-volume operators on CPU or GPU.
    """

    def __init__(self, mesh, *, scale=1.0):
        if isinstance(mesh, (str, os.PathLike)):
            self.mesh = read_gmsh(os.fspath(mesh), scale=scale)   # validates scale
        else:
            if isinstance(scale, bool) or not isinstance(scale, numbers.Real) or scale != 1:
                raise ValueError(f"scale={scale!r} applies when reading a Gmsh file; an "
                                 "assembled Mesh keeps its coordinates (scale them before "
                                 "assembly, or read the file with read_gmsh(path, scale=...))")
            self.mesh = mesh
        self._materials: list[Material] = []
        self._cellmat = np.zeros(self.mesh.n_cells, dtype=np.int64)
        self._mix_material = self._mix_weight = None
        self._kinetics = None
        self._bc = "vacuum"
        # one law per boundary face and its report line (Model.refine), or None
        self._face_bc = self._bc_text = None
        self._dim = self.mesh.coords.shape[1]
        self.axial_diffusion_limit = None       # as TriReactor's
        self._drum_rims = None                  # garnet.drum_mesh.DrumRims, if any
        self.cavity, self._cavity_own = None, False     # :meth:`set_cavity`
        self._thermal_config = None
        self._grid_cache = None                 # (boundary laws, MeshGrid)

    def set_cavity(self, where, *, absorption=None) -> "MeshModel":
        """As :meth:`TriReactor.set_cavity`, on an extruded mesh of whole layers (a refined 3-D
        core, a core meshed along its drums): an empty channel by free flight between its walls
        in :meth:`steady` and :meth:`transient` with diffusion, SP_N and SDP_N. ``where`` is a material of the
        model or its name, a mask of the cells, or None. Returns self."""
        from .cavity import StreamingCavity, chosen_cells
        from .mesh import MeshGrid
        self._cavity_own = False
        if where is None or isinstance(where, StreamingCavity):
            if where is not None and where.shape != (self.mesh.n_cells,):
                raise ValueError("the cavity belongs to another mesh")
            self.cavity = where
            return self
        require(self, "diffusion", "cavity")
        if self._dim != 3:
            raise ValueError("a streaming cavity needs an extruded 3-D mesh (layers): a plane has no open ends")
        mask = chosen_cells(where, (self.mesh.n_cells,), self._materials, self._cellmat)
        if absorption is None:
            self.cavity, self._cavity_own = self._cavity_from(mask), True
        else:
            self.cavity = StreamingCavity(MeshGrid(self.mesh), mask, absorption)
        return self

    def _cavity_from(self, mask):
        from .cavity import model_cavity
        from .mesh import MeshGrid
        known = self.cavity
        grid = types.SimpleNamespace(shape=(self.mesh.n_cells,)) if (
            known is not None and np.array_equal(known.mask, mask)) else MeshGrid(self.mesh)
        return model_cavity(grid, mask, self._materials, self._cellmat, self._mix_material,
                            self._mix_weight, known=known)

    def _diffusion_kwargs(self):
        """What a diffusion, SP_N or SDP_N solver takes from the core: :meth:`_limit_kwargs` and the cavity."""
        return dict(self._limit_kwargs(), **({} if self.cavity is None else {"cavity": self.cavity}))

    def _index(self, material):
        checked_materials([material], groups=self._materials[0].n_groups)
        for i, m in enumerate(self._materials):
            if m is material:
                return i
        self._materials.append(material)
        return len(self._materials) - 1

    def _limit_kwargs(self):
        """The core's own ``axial_diffusion_limit`` for a diffusion or SP_N/SDP_N solver."""
        return ({} if self.axial_diffusion_limit is None else
                dict(axial_diffusion_limit=self.axial_diffusion_limit))

    def fill(self, material) -> "MeshModel":
        """Fill every cell, clearing earlier material assignments."""
        self._materials = checked_materials([material])
        self._cellmat[...] = 0
        self._mix_material = self._mix_weight = None
        return self

    def assign(self, material, tag=None, where=None) -> "MeshModel":
        """Assign ``material`` to a subset of cells.

        tag   : a Gmsh physical group: its number, or its ``$PhysicalNames``
                name (:attr:`garnet.Mesh.physical_names`; the group must have
                the cells' dimension). A cell written under several groups
                belongs to each (:attr:`garnet.Mesh.cell_groups`); a mesh
                without groups matches its per-cell tag.
        where : a boolean mask over cells, or a callable ``centroid -> bool``
                receiving each cell centroid (an (x, y[, z]) array).
        """
        if not self._materials:
            raise ValueError("call fill() first")
        if tag is not None and where is not None:
            raise ValueError("use tag or where, not both")
        if tag is not None:
            sel = self._tag_cells(tag)
        elif where is not None:
            sel = (np.array([bool(where(c)) for c in self.mesh.centroid])
                   if callable(where) else np.asarray(where, bool))
        else:
            raise ValueError("assign needs either tag= or where=")
        if sel.shape != (self.mesh.n_cells,):
            raise ValueError(f"where mask must have shape ({self.mesh.n_cells},)")
        if not np.any(sel):
            raise ValueError("assignment selects no cells; check the tag or selector")
        self._cellmat[sel] = self._index(material)
        if self._mix_material is not None:      # an assigned cell is pure
            self._mix_material = self._mix_material.copy()
            self._mix_weight = self._mix_weight.copy()
            self._mix_material[sel] = -1
            self._mix_weight[sel] = 0.0
        return self

    def _tag_cells(self, tag):
        """(n_cells,) bool: the cells of physical group ``tag`` (number or name)."""
        if isinstance(tag, str):
            names = self.mesh.physical_names or {}
            if tag not in names:
                raise ValueError(f"the mesh has no physical group named {tag!r}; "
                                 f"names: {sorted(names)}")
            dim, number = names[tag]
            if dim is not None and dim != self._dim:
                raise ValueError(f"physical group {tag!r} has dimension {dim}, the mesh "
                                 f"cells {self._dim}: it names no cells")
            tag = number
        groups = self.mesh.cell_groups
        if groups and tag in groups:
            sel = np.zeros(self.mesh.n_cells, bool)
            sel[np.asarray(groups[tag], dtype=np.int64)] = True
            return sel
        return np.asarray(self.mesh.cell_tag) == tag

    def add_box(self, material, x=None, y=None, z=None) -> "MeshModel":
        """Assign ``material`` to cells whose centroid falls in the given box (cm)."""
        if not self._materials:
            raise ValueError("call fill() first")
        c = self.mesh.centroid
        sel = np.ones(self.mesh.n_cells, bool)
        for ax, rng in enumerate((x, y, z)):
            if rng is None:
                continue
            if ax >= self._dim:
                raise ValueError(f"mesh is {self._dim}D; no {_AXES[ax]} axis")
            lo, hi = box_range(rng, _AXES[ax])
            sel &= (c[:, ax] >= lo) & (c[:, ax] <= hi)
        return self.assign(material, where=sel)

    def set_boundary(self, spec) -> "MeshModel":
        """Set the boundary condition on every boundary face (name or albedo;
        one law per face raises: not available on meshes)."""
        if np.ndim(spec) != 0:
            refuse(self, "diffusion", "per_face_boundaries")
        _albedo(spec)
        self._bc = spec
        self._face_bc = self._bc_text = None
        return self

    def _boundary_law(self):
        """What the mesh solvers take: one Robin coefficient, or a law per face."""
        return _albedo(self._bc) if self._face_bc is None else self._face_bc

    def _boundary_line(self):
        channel = "" if self.cavity is None else " | free flight in a channel (not S_N, 2D/1D)"
        return (self._bc_text or f"all faces: {self._bc}") + channel

    @property
    def materials(self):
        """Materials in index order."""
        return list(self._materials)

    @property
    def material_map(self):
        """Per-cell material indices, in mesh cell order (a copy)."""
        return self._cellmat.copy()

    @property
    def n_groups(self):
        if not self._materials:
            raise ValueError("empty model: call fill() with a material first")
        return self._materials[0].n_groups

    @property
    def mix_material(self):
        """Per-cell volume-mix partner index (-1 where pure), or ``None``."""
        return None if self._mix_material is None else self._mix_material.copy()

    @property
    def mix_weight(self):
        """Per-cell volume fraction of the mix partner, or ``None``."""
        return None if self._mix_weight is None else self._mix_weight.copy()

    @property
    def boundary_conditions(self):
        """The law of all boundary faces, or a list with one per face (after ``refine``)."""
        return self._bc if self._face_bc is None else list(self._face_bc)

    def with_materials(self, materials) -> "MeshModel":
        """Copy this mesh model with a full list or partial name/index mapping."""
        out = copy(self)
        out._materials, out._drum_rims = replaced_materials(self._materials, materials,
                                                            self._drum_rims)
        out._cellmat = self._cellmat.copy()
        out._mix_material, out._mix_weight = _checked_mix(
            self._mix_material, self._mix_weight, (self.mesh.n_cells,), len(out._materials))
        if self._cavity_own:                         # the new material's absorption
            out.cavity = out._cavity_from(self.cavity.mask)
        return out

    def with_zones(self, regions, reference=None) -> "MeshModel":
        """This model with one material per zone, the coarse model of :meth:`sph`: cell c takes
        material ``regions[c]``. A zone of one material takes a copy of it; with ``reference``, a
        result on this mesh, every zone takes its flux-weighted average, which a zone of several
        materials needs (a drum's absorber, cut by sector lines)."""
        from .equivalence import ZoneReference
        regions = np.asarray(regions).reshape(-1)
        if regions.shape != (self.mesh.n_cells,) or regions.dtype.kind not in "iu" or regions.min() < 0:
            raise ValueError(f"regions must be {self.mesh.n_cells} non-negative zone numbers")
        if self._mix_material is not None:
            raise ValueError("zones of a model that mixes materials in a cell: homogenize it first")
        zones, first = np.unique(regions, return_index=True)
        if not np.array_equal(zones, np.arange(zones.size)):
            raise ValueError("zone numbers must run from 0 without gaps")
        own = self._cellmat[first]
        if isinstance(reference, ZoneReference):             # zone by zone already, from any mesh
            averages = reference.materials
            if len(averages) != zones.size:
                raise ValueError(f"the reference has {len(averages)} zones, regions {zones.size}")
        elif reference is not None:
            averages = reference.homogenize(regions).materials
        elif np.any(own[regions] != self._cellmat):
            raise ValueError("a zone holds more than one material: pass reference=, a result on "
                             "this mesh, for its flux-weighted average")
        else:
            averages = [self._materials[i] for i in own]
        out = self.with_materials({})
        out._materials = [m.replace(name=f"{self._materials[i].name} zone {z}")
                          for z, (m, i) in enumerate(zip(averages, own))]
        out._cellmat, out._drum_rims = regions.astype(np.int64), None
        return out

    def _geometry_line(self):
        return (f"{self.mesh.n_cells:,} cells, {len(self.mesh.faces):,} interior faces, "
                f"volume {self.mesh.area.sum():.3g} cm^{self._dim}  [{self._dim}D unstructured]")

    def steady(self, method: str = "diffusion", device: str = "auto", adjoint: bool = False,
               tol_k: float = 1e-7, tol_source: float = 1e-6, *, solver_kwargs=None,
               keep_solver: bool = False, transport=None, eigen=None,
               **solve_kw) -> ReactorResult:
        """Solve on the unstructured mesh and return a :class:`ReactorResult`.

        Same signature as the other model classes. ``method``: ``"diffusion"``
        or an SP_N/SDP_N name (``"sp1"``..``"sp7"``, ``"sdp1"``..``"sdp3"``;
        coupled Marshak vacuum by default, as on the other models), or, on a
        2-D mesh or a 3-D one of whole layers, ``"sn"`` with the settings ``transport=SN(...)``
        (:class:`~garnet.mesh_sn.MeshSNTransportSolver`: step or SCB, vacuum
        and reflective faces, isotropic scattering). On a 3-D mesh of whole
        layers also ``"sn-2d1d"`` with ``transport=SN2D1D(...)``, forward only
        (:class:`~garnet.mesh_2d1d.MeshSN2D1DSolver`).
        Diffusion and SP_N/SDP_N carry the non-orthogonal correction, off with
        ``solver_kwargs=dict(nonorthogonal_correction=False)``.
        For diffusion, ``adjoint=True`` solves the exact transpose (non-orthogonal correction
        included) with the mesh transient framework's solver, with the same
        ``solver_kwargs`` as the forward solve: ``nonorthogonal_correction``
        sets its grid, and ``linear_solver="cg"`` (fine for the forward
        solve, whose lagged correction keeps the matrix symmetric) becomes
        GMRES where the corrected operator is nonsymmetric. A volume-mixed
        cell (``TriMeshProblem.to_model()``) is solved as its own blended
        material, by the raster solvers' rules (linear cross sections,
        harmonic D); the report keeps the base materials.
        """
        if isinstance(method, str) and method.lower() in _DEVICE_NAMES:
            # the former MeshModel.steady/run took the device first (removed 2026-12-08)
            raise TypeError("MeshModel.steady takes the method first: "
                            "steady(method, device=...)")
        method = _mesh_method(self, method, "steady")
        solver_kwargs = self._sph_options(method, solver_kwargs)
        solver_kwargs, solve_kw = _eigen_options(eigen, method, solver_kwargs, solve_kw)
        if method in ("sn", _transport.SN2D1D_METHOD):
            if not self._materials:
                raise ValueError("empty model: call fill() first")
            from .mesh_sn import MeshSNTransportSolver
            _check_keywords(solve_kw, MeshSNTransportSolver.solve, "steady()")
            solver = _transport.mesh_solver(self, device, adjoint, transport, solver_kwargs,
                                            method)
            raw = solver.solve(tol_k=tol_k, tol_source=tol_source, **solve_kw)
            res = _transport.sn_result(raw, (self.mesh.n_cells,),
                                       device_name(solver.xp), method)
            out = self._wrap_result(res, method, adjoint=adjoint)
            out.sweeps, out.raw = res.sweeps, raw
            out._tol_source = tol_source         # garnet.SteadyView.angular_moments
            return _keep(out, solver, keep_solver, solver_kwargs)
        if transport is not None:
            refuse(self, method, "anisotropic_scattering")
        if not self._materials:
            raise ValueError("empty model: call fill() first")
        if method != "diffusion":
            from .solver import MeshSDPNEigenSolver, MeshSPNEigenSolver
            cls = MeshSDPNEigenSolver if method.startswith("sdp") else MeshSPNEigenSolver
            _check_keywords(solve_kw, cls.solve, "steady()")
            grid, options = self._mesh_grid(solver_kwargs)
            solver = cls(grid, self._materials, self._cellmat,
                         order=_transport.SPN_TRANSIENTS[method][1],
                         **solver_options(dict(mix_material=self._mix_material,
                                               mix_weight=self._mix_weight, device=device,
                                               **self._diffusion_kwargs()),
                                          options))
            res = solver.solve(tol_k=tol_k, tol_source=tol_source, adjoint=adjoint, **solve_kw)
            return _keep(self._wrap_result(res, method, adjoint=adjoint), solver, keep_solver,
                         solver_kwargs)
        if adjoint:
            # the exact transpose of the volume-integrated operator (non-orthogonal
            # correction included), on the transient framework's mesh solver
            from .mesh import MeshDiffusionEigenSolver
            _check_keywords(solve_kw, MeshDiffusionEigenSolver.solve, "steady()")
            grid, options = self._mesh_grid(solver_kwargs)
            if (grid.nonorthogonal and isinstance(options.get("linear_solver"), str)
                    and options["linear_solver"].lower() == "cg"):
                # CG suits the forward solve, whose lagged correction keeps the
                # matrix symmetric; the implicit correction here is not, and
                # both reach the same discrete solution
                options["linear_solver"] = "gmres"
            solver = MeshDiffusionEigenSolver(
                grid, self._materials, self._cellmat,
                **solver_options(dict(mix_material=self._mix_material,
                                      mix_weight=self._mix_weight, device=device,
                                      **self._diffusion_kwargs()), options))
            res = solver.solve(tol_k=tol_k, tol_source=tol_source, adjoint=True, **solve_kw)
            return _keep(self._wrap_result(res, adjoint=True), solver, keep_solver,
                         solver_kwargs)
        if self._takes_shift():
            # upscatter: the framework solver with its Wielandt shift. 3-D HP-MR, 11 groups, 269,040 cells, GH200:
            # 6 s against 55 s of the lagged solver below (2027-01-02); the same discrete solution
            from .mesh import MeshDiffusionEigenSolver
            _check_keywords(solve_kw, MeshDiffusionEigenSolver.solve, "steady()")
            solver = self._eigen_solver("diffusion", device, solver_kwargs)
            res = solver.solve(tol_k=tol_k, tol_source=tol_source, **solve_kw)
            return _keep(self._wrap_result(res), solver, keep_solver, solver_kwargs)
        _check_keywords(solve_kw, UnstructuredDiffusionSolver.solve, "steady()")
        solver = self._forward_solver(device, solver_kwargs)
        res = solver.solve(tol_k=tol_k, tol_source=tol_source, **solve_kw)
        out = ReactorResult(
            k_eff=res.k_eff, converged=res.converged, outer_iterations=res.outer_iterations,
            inner_iterations=res.inner_iterations, solve_seconds=res.solve_seconds,
            device=res.device, method="diffusion", flux=res.flux, materials=self._materials,
            cell_material=self._cellmat, cell_volume=self.mesh.area,
            mix_material=self._mix_material, mix_weight=self._mix_weight,
            boundary_conditions=self.boundary_conditions,
            geometry_line=self._geometry_line(), boundary_line=self._boundary_line())
        out.model = self
        out.raw = res
        return _keep(out, solver, keep_solver, solver_kwargs)

    def _takes_shift(self) -> bool:
        """Whether a forward solve is faster on the framework solver: with upscatter, which its Wielandt shift
        resolves; without, both take about as long."""
        return any(m.sigma_s is not None and bool(np.any(np.tril(np.asarray(m.sigma_s), -1))) for m in self._materials)

    def _forward_solver(self, device="auto", solver_kwargs=None):
        """The forward diffusion solver of :meth:`steady` (lagged non-orthogonal correction, CG)."""
        groups = self._materials[0].n_groups
        if any(m.n_groups != groups for m in self._materials):
            raise ValueError("all materials must have the same number of groups")
        if self._mix_material is None:
            solve_materials, solve_map = self._materials, self._cellmat
        else:
            from .blend import per_cell_blended_materials
            solve_materials, solve_map = per_cell_blended_materials(
                self._materials, self._cellmat, self._mix_material, self._mix_weight)
        return UnstructuredDiffusionSolver(
            self.mesh, solve_materials, solve_map,
            **solver_options(dict(alpha_boundary=self._boundary_law(), device=device,
                                  **self._diffusion_kwargs()), solver_kwargs))

    # ---- kinetics (model-API P4) -----------------------------------------
    @property
    def kinetics(self):
        return self._kinetics

    def set_kinetics(self, kinetics) -> "MeshModel":
        """Attach delayed-neutron and velocity data (a :class:`garnet.Kinetics`)."""
        if not self._materials:
            raise ValueError("call fill() before set_kinetics()")
        self._kinetics = checked_kinetics(kinetics, self._materials[0].n_groups,
                                          material_count=len(self._materials))
        return self

    def _mesh_grid(self, solver_kwargs=None):
        """The MeshGrid of the adjoint and the transient, and the rest of
        ``solver_kwargs`` (a new dict) for their solver. The forward
        :class:`~garnet.mesh.UnstructuredDiffusionSolver` takes
        ``nonorthogonal_correction`` as a keyword; the framework solvers take
        it from their MeshGrid, and raised on the keyword (review of
        2026-12-15, section 3)."""
        from .mesh import MeshGrid
        options = dict(solver_kwargs or {})
        correction = options.pop("nonorthogonal_correction", True)
        # by its name: SP_N/SDP_N apply the coupled Marshak condition to a "vacuum" face,
        # not to the Robin coefficient 0.5
        named = self._face_bc is None and self._bc == "vacuum"
        law = "vacuum" if named else self._boundary_law()
        return MeshGrid(self.mesh, law, bool(correction)), options

    def _wrap_result(self, result, method="diffusion", adjoint=False, *, problem=None):
        materials, cells, mix, weight = (
            (self._materials, self._cellmat, self._mix_material, self._mix_weight)
            if problem is None else problem)
        flux = result.flux_numpy if hasattr(result, "flux_numpy") else np.asarray(result.flux)
        out = ReactorResult(
            k_eff=result.k_eff, converged=result.converged,
            outer_iterations=result.outer_iterations, inner_iterations=result.inner_iterations,
            solve_seconds=result.solve_seconds, device=result.device, method=method,
            flux=flux, materials=materials, cell_material=cells, cell_volume=self.mesh.area,
            mix_material=mix, mix_weight=weight, adjoint=adjoint,
            boundary_conditions=self.boundary_conditions,
            geometry_line=self._geometry_line(), boundary_line=self._boundary_line())
        out.model = self
        out.raw = result
        return out

    def transient(self, t_end, dt, materials_at=None, at=None, device="auto", *,
                  event_times=None, on_step=None, linear_solver=None, solver_kwargs=None,
                  time=None, method="diffusion", transport=None, state_at=None,
                  **solve_kwargs) -> "TransientModelResult":
        """Kinetics on the mesh from a time-zero critical equilibrium.

        ``method`` is ``"diffusion"``, an SP_N/SDP_N name or, on a 2-D
        mesh or a 3-D one of whole layers, ``"sn"`` with ``transport=SN(...)``, as for
        :meth:`steady`, or ``"sn-2d1d"`` on the latter (finite-difference axial
        diffusion only); ``linear_solver`` defaults to GMRES for diffusion and to
        the solver's own choice for SP_N/SDP_N. ``state_at`` (cached models),
        quasi-static marching (``TimeControl.quasistatic``) with S_N or 2D/1D and, except with
        S_N, ``transport`` and ``initial_steady`` raise
        :class:`~garnet.capabilities.Unsupported` (the capability registry's
        MeshModel cells).

        ``materials_at(t)`` returns a partial name/index mapping or an ordered
        material list (new Material objects whenever the cross sections
        change); ``at(t)`` is the raw ``(materials, cell_material[, mix,
        weight])`` escape hatch. Time controls go here as for
        :meth:`Model.transient`. The boundary is the model's own.
        ``solver_kwargs`` go to the transient solver, except
        ``nonorthogonal_correction`` (as for :meth:`steady`), which sets the
        mesh grid: k0 is then the forward steady k of the same setting.
        """
        from .mesh import MeshDiffusionEigenSolver, MeshGroupOperator
        from . import transient as _tr

        method = _mesh_method(self, method, "transient")
        self._sph_method(method, "transient")
        sn = method in ("sn", _transport.SN2D1D_METHOD)
        moments = method != "diffusion"
        _Transient = (_tr.TransientSNSolver if sn else
                      getattr(_tr, _transport.SPN_TRANSIENTS[method][0]) if moments
                      else _tr.TransientSolver)
        qs = _quasistatic_choice("transient", time, False, None, "iqs")
        if state_at is not None:
            refuse(self, method, "state_at")
        if transport is not None and not sn:
            refuse(self, method, "anisotropic_transient")
        solve_kwargs = _time_options("MeshModel", time, solve_kwargs, quasistatic_ok=True)
        if qs is not None:
            if sn:
                refuse(self, method, "quasistatic")
            if solve_kwargs.get("initial_steady") is not None:
                refuse(self, method, "quasistatic_initial_steady")
            if self._kinetics is None:
                raise ValueError("no kinetics: call set_kinetics() first")
            problem_at = self._transient_problem(materials_at, None, at)
            writer, problem_at = _field_writer(self, on_step, solver_kwargs, problem_at, t_end,
                                               method)
            return self._neutron_quasistatic(
                t_end, dt, method, self._kinetics, problem_at, device, transport, event_times,
                on_step, 0, None, linear_solver or "cg", solver_kwargs, qs.shape_dt, qs.method,
                solve_kwargs)
        if sn and any(k in solve_kwargs for k in ("adaptive_ftm", "ftm_kwargs")):
            refuse(self, method, "adaptive_ftm")
        _check_keywords(solve_kwargs, _Transient.solve, "transient()")
        if self._kinetics is None:
            raise ValueError("no kinetics: call set_kinetics() first")
        if solve_kwargs.get("initial_steady") is not None and not sn:
            refuse(self, method, "initial_steady")
        if materials_at is not None and at is not None:
            raise ValueError("use materials_at or at, not both")
        if at is None:
            base, cache = self._materials, {}

            def at(t):
                materials = (base if materials_at is None else
                             replace_materials(base, materials_at(t), context="materials_at"))
                key = tuple(id(m) for m in materials)
                if key not in cache:
                    cache.clear()
                    cache[key] = materials
                return cache[key], self._cellmat, self._mix_material, self._mix_weight
        elif not callable(at):
            raise TypeError("at must be callable")
        if self._sph_bcf is not None:                # SPH-DF: the steps' boundary factors
            at = self._transient_problem(at=at)
        writer, at = _field_writer(self, on_step, solver_kwargs, at, t_end, method)
        grid, options = self._mesh_grid(_with_on_step(solver_kwargs, on_step))
        if sn:
            if linear_solver is not None:
                raise ValueError("linear_solver is a diffusion and SP_N/SDP_N setting")
            solver = _transport.mesh_transient_solver(self, at, device, transport, options,
                                                      method)
            initial = solver._problem(at(0.0))
        elif moments:
            from .spn_stepper import problem_arrays
            solver = _Transient(grid, at, self._kinetics,
                                order=_transport.SPN_TRANSIENTS[method][1],
                                **solver_options(dict(device=device, linear_solver=linear_solver,
                                                      **self._diffusion_kwargs()), options))
            initial = problem_arrays(at(0.0))
        else:
            solver = _Transient(grid, at, self._kinetics,
                                **solver_options(dict(device=device,
                                                      group_operator=MeshGroupOperator,
                                                      eig_solver=MeshDiffusionEigenSolver,
                                                      linear_solver=linear_solver or "gmres",
                                                      **self._diffusion_kwargs()),
                                                 options))
            initial = solver._unpack(at(0.0))[:4]
        own_step_solver = "step_solver" in solve_kwargs
        dt, solve_kwargs = transient_schedule(t_end, dt, event_times, solve_kwargs)
        if moments and not own_step_solver:    # a diffusion default, not a moment one
            solve_kwargs.pop("step_solver", None)
        if moments:
            solve_kwargs = _retyped_time(solve_kwargs)
        result = solver.solve(t_end=t_end, dt=dt, **solve_kwargs)
        view = TransientModelResult(self, result, self._kinetics, steady_problem=initial,
                                    method=method, problem_at=at)
        return view if writer is None else writer._finish(view)

    # ---- what the shared runs (_CoupledModel) need of a mesh ------------------
    @property
    def grid(self):
        """The mesh with its boundary laws as the solvers' geometry (:class:`~garnet.mesh.MeshGrid`)."""
        laws = self._bc if self._face_bc is None else tuple(self._face_bc)
        if self._grid_cache is None or self._grid_cache[0] != laws:
            self._grid_cache = (laws, self._mesh_grid()[0])
        return self._grid_cache[1]

    def _coupling_geometry(self):
        from .mesh import MeshDiffusionEigenSolver, MeshGroupOperator
        solver_cls = (MeshDiffusionEigenSolver if self._sph_bcf is None else
                      functools.partial(MeshDiffusionEigenSolver, bcf=self._sph_bcf))
        return dict(grid=self.grid, material_map=self._cellmat, bc=None, mask_bc=None,
                    mix_material=self._mix_material, mix_weight=self._mix_weight,
                    solver_cls=solver_cls, group_operator=MeshGroupOperator,
                    linear_solver="gmres", **self._diffusion_kwargs())

    def _eigen_solver(self, method="diffusion", device="auto", solver_kwargs=None):
        """The diffusion eigen solver of the shared framework (implicit non-orthogonal
        correction): the operator of the worths and effective kinetics."""
        from .mesh import MeshDiffusionEigenSolver
        if method != "diffusion":
            raise ValueError("MeshModel._eigen_solver is diffusion only")
        grid, options = self._mesh_grid(solver_kwargs)
        if grid.nonorthogonal and str(options.get("linear_solver")).lower() == "cg":
            options["linear_solver"] = "gmres"      # as steady(adjoint=True)
        return MeshDiffusionEigenSolver(
            grid, self._materials, self._cellmat,
            **solver_options(dict(mix_material=self._mix_material, mix_weight=self._mix_weight,
                                  device=device, **self._diffusion_kwargs()), options))

    def _state_problem(self, state):
        refuse(self, "diffusion", "state_at")

    def stepper(self, t_end, dt, materials_at=None, at=None, device="auto", *,
                method="diffusion", state_at=None, **options):
        """As :meth:`Model.stepper`: the transient of :meth:`transient` step by step, for a
        coupling host. Diffusion, SP_N, SDP_N and, on the meshes :meth:`transient` takes them on,
        S_N and 2D/1D. ``state_at`` and ``precursor_flow`` raise
        :class:`~garnet.capabilities.Unsupported`, as does ``initial_steady`` except with S_N."""
        method = _mesh_method(self, method, "transient")
        if state_at is not None:
            refuse(self, method, "state_at")
        if (options.get("precursor_flow") is not None
                or (options.get("solver_kwargs") or {}).get("precursor_flow") is not None):
            refuse(self, method, "precursor_flow")
        if options.get("initial_steady") is not None:
            refuse(self, method, "initial_steady")
        return super().stepper(t_end, dt, materials_at, at, device, method=method, **options)

    def face_geometry(self):
        """Not available on meshes (no coupled velocity field): raises."""
        refuse(self, "diffusion", "precursor_flow")

    def noise(self, *args, **kwargs):
        """Not available on meshes: raises."""
        refuse(self, "diffusion", "noise")


# ---------------------------------------------------------------------------
# Reusable triangular-grid reactor model
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class FeedbackSpec:
    """Temperature feedback data for one named reactor material.

    ``reference_temperature`` is the cross-section tabulation temperature in K;
    ``doppler`` is a scalar or one value per energy group in K**-1/2; and
    ``expansion`` is the optional frozen-geometry density coefficient in 1/K.
    The high-level API expands these named specifications into the material-order
    arrays consumed by :class:`~garnet.ThermalFeedback`.
    """

    reference_temperature: float
    doppler: object = 0.0
    expansion: float | None = None


def hex_ring(radius: int) -> list[tuple[int, int]]:
    """Axial ``(R, C)`` coordinates on one hexagonal ring.

    Ring zero contains only ``(0, 0)``; ring ``r`` contains ``6*r`` sites.
    """
    radius = int(radius)
    if radius < 0:
        raise ValueError("hex ring radius must be non-negative")
    if radius == 0:
        return [(0, 0)]
    return [(R, C) for R in range(-radius, radius + 1)
            for C in range(-radius, radius + 1)
            if max(abs(R), abs(C), abs(-R - C)) == radius]


def hex_disk(radius: int) -> list[tuple[int, int]]:
    """Axial coordinates in a complete hexagonal disk through ``radius``."""
    radius = int(radius)
    if radius < 0:
        raise ValueError("hex disk radius must be non-negative")
    return [(R, C) for R in range(-radius, radius + 1)
            for C in range(-radius, radius + 1)
            if max(abs(R), abs(C), abs(-R - C)) <= radius]


def _tri_in_plane_follows(bc, mask_bc):
    """``bc`` with its non-periodic in-plane entries set to ``mask_bc``, its
    z entry kept: the law a :class:`TriReactor` applies (every exposed
    in-plane face takes ``mask_bc``; a periodic axis keeps its wrap)."""
    faces = normalize_tri_bc(bc)
    z = (bc if isinstance(bc, (str, numbers.Real)) else
         bc[2] if len(bc) == 3 else tuple(bc[4:]))
    return tuple(BC_PERIODIC if faces[axis][0] == BC_PERIODIC else mask_bc
                 for axis in (0, 1)) + (z,)


def _tri_boundary(bc, mask_bc):
    """The validated ``(bc, mask_bc)`` of a :class:`TriReactor`.

    A TriReactor always solves with its active mask, and with one every
    exposed in-plane face -- to an excised cell or off the lattice array --
    takes ``mask_bc`` (:class:`~garnet.tri.TriGroupOperator`; S_N and 2D/1D
    need it vacuum). ``bc``'s in-plane entries can only wrap the lattice
    ("periodic"): any other one must agree with ``mask_bc``, since it would
    be ignored (before 2026-12-15 silently: ``bc="reflective"`` solved a
    vacuum lattice). ``bc=None``, the default, is a reflective z law with
    the in-plane entries following ``mask_bc``."""
    edge = _scalar_face_bc(mask_bc, "TriReactor core-edge")
    if bc is None:
        return _tri_in_plane_follows("reflective", mask_bc), mask_bc
    try:
        faces = normalize_tri_bc(bc)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"invalid TriReactor bc {bc!r}: {exc}") from None
    ignored = sorted({repr(face) for pair in faces[:2] for face in pair
                      if face != BC_PERIODIC and face_alpha(face) != edge})
    if ignored:
        raise ValueError(
            f"TriReactor bc={bc!r} gives in-plane faces {', '.join(ignored)}, but every "
            f"exposed in-plane face (to an excised cell or off the lattice edge) takes the "
            f"core-edge law mask_bc={mask_bc!r}, so they would be ignored: set the in-plane "
            f"law with mask_bc (in bc, only 'periodic' wraps the lattice) and the z faces "
            f"with bc=(mask_bc, mask_bc, z) or set_boundary(z=...)")
    return bc, mask_bc


class TriReactor(_CoupledModel):
    """A reusable reactor definition on :class:`~garnet.TriGrid`.

    This is the user-facing bridge between geometry construction and solver
    classes. It accepts any already-rasterized triangular/prismatic problem,
    while :meth:`HexLattice.build` creates one without exposing array plumbing.
    The same object can run steady diffusion/transport approximations, neutron
    kinetics, steady thermal coupling, and coupled transients.

    ``total_power`` configured through :meth:`configure_thermal` is the power in
    this modeled domain. For a 2-D slice, supply the slice power (W per modeled
    thickness), not the full 3-D plant rating.

    ``mask_bc`` is the core edge (a name or albedo): every exposed in-plane
    face, to an excised cell or off the lattice array, takes it. ``bc`` is
    the lattice law (a face spec, or per-axis entries): its z entry sets the
    faces of prisms (reflective when ``bc`` is omitted), and in-plane it can
    only wrap the lattice, so a non-periodic in-plane entry must agree with
    ``mask_bc``; one that differs would be ignored, and raises (give the z
    faces alone as ``bc=(mask_bc, mask_bc, z)`` or ``set_boundary(z=...)``).
    Omitted, and after :meth:`set_boundary`, ``bc``'s non-periodic in-plane
    entries follow ``mask_bc``. ``"periodic"`` wraps the lattice to a torus for
    diffusion, SP_N, SDP_N and ``method="sn"`` (CPU, ``engine="lu"``):
    ``bc="periodic"`` wraps it in-plane and axially,
    ``bc=("periodic", "periodic", "vacuum")`` in-plane only,
    ``set_boundary(z="periodic")`` axially only. Both faces of a periodic axis
    must be periodic; triangular S_N wraps the two in-plane directions
    together. Hybrid, 2D/1D and quasi-static refuse it.
    """

    def __init__(self, grid, materials, material_map, *, active=None,
                 bc=None, mask_bc="vacuum", mix_material=None,
                 mix_weight=None, kinetics=None, raster=None,
                 name="tri-grid reactor", geometry_line=None):
        if not isinstance(grid, TriGrid):
            raise TypeError("TriReactor needs a TriGrid")
        self.grid = grid
        self.materials = checked_materials(materials)
        self.material_map = np.array(material_map, dtype=np.int64, copy=True)
        if self.material_map.shape != tuple(grid.shape):
            raise ValueError(f"material_map shape {self.material_map.shape} != "
                             f"grid shape {tuple(grid.shape)}")
        self.active = (np.ones(grid.shape, dtype=bool) if active is None else
                       np.array(active, dtype=bool, copy=True))
        if self.active.shape != tuple(grid.shape):
            raise ValueError("active mask must match the grid shape")
        used = self.material_map
        if used.size and (used.min() < 0 or used.max() >= len(self.materials)):
            raise ValueError("material_map contains an out-of-range material index")
        self.mix_material, self.mix_weight = _checked_mix(
            mix_material, mix_weight, grid.shape, len(self.materials))
        groups = self.materials[0].n_groups
        if any(m.n_groups != groups for m in self.materials):
            raise ValueError("all materials must have the same number of groups")
        # validated here, not at the first solve; an in-plane law the active
        # mask would override raises (_tri_boundary)
        self.bc, self.mask_bc = _tri_boundary(bc, mask_bc)
        self.kinetics = (None if kinetics is None else checked_kinetics(
            kinetics, groups, material_count=len(self.materials)))
        self.raster = raster
        self.name = str(name)
        self._geometry = geometry_line or (
            f"{int(self.active.sum()):,} active triangular cells")
        self.drum_rims = self.material_slot = None   # garnet.drum_mesh.DrumRims
        #: the core's own axial_diffusion_limit of diffusion, SP_N, SDP_N and
        #: 2D/1D (garnet.tri.TriDiffusionEigenSolver, garnet.sn_2d1d.
        #: TriSN2D1DSolver); solver_kwargs takes precedence
        self.axial_diffusion_limit = None
        #: a garnet.cavity.StreamingCavity: diffusion, SP_N and SDP_N leave its
        #: cells out, S_N and 2D/1D mesh them (:meth:`set_cavity`)
        self.cavity, self._cavity_own = None, False
        self.lattice_pitch = None                    # of a HexLattice (postprocess)
        self._thermal_config = None

    @property
    def n_groups(self):
        return self.materials[0].n_groups

    @property
    def shape(self):
        return tuple(self.grid.shape)

    @property
    def is_3d(self):
        return len(self.shape) == 4

    @property
    def boundary_conditions(self):
        """(lattice law per axis and side, core-edge law), as a result's."""
        return normalize_tri_bc(self.bc), self.mask_bc

    def set_boundary(self, spec=None, *, z=None) -> "TriReactor":
        """Set the core-edge law (``mask_bc``: name or albedo), which every
        exposed in-plane face takes (``bc``'s non-periodic in-plane entries
        follow it), and, on prisms, the z faces (``z``: one law or a
        (bottom, top) pair). Returns self."""
        if spec is not None:
            if np.ndim(spec) != 0:
                # one law per in-plane face: refused (the registry's reason on
                # a 2-D reactor; prisms take per-face laws on the z faces only)
                require(self, "diffusion", "per_face_boundaries")
            _scalar_face_bc(spec, "TriReactor core-edge")
            self.mask_bc = spec
            self.bc = _tri_in_plane_follows(self.bc, spec)
        if z is not None:
            if not self.is_3d:
                raise ValueError("z faces exist only on a 3-D (prism) TriReactor")
            normalize_tri_bc(("vacuum", "vacuum", z))     # one law or a (bottom, top) pair
            radial = (tuple(self.bc[:2]) if isinstance(self.bc, (tuple, list))
                      and len(self.bc) == 3 else (self.bc, self.bc))
            self.bc = (*radial, z)
        return self

    def refine(self, where=None, levels: int = 1, *, axial: bool = False) -> "MeshModel":
        """This reactor with some triangles split, as a :class:`MeshModel`.

        As :meth:`Model.refine`: every selected cell becomes 4**levels
        triangles (prisms keep their layers unless ``axial=True``), with cells
        around the selection split so that face neighbours differ by at most
        one level. A mask has the grid's shape (or the plane's); a callable
        gets the cell centre in cm. The parts have the whole cell's
        composition: refine a :class:`HexLattice` itself
        (:meth:`HexLattice.refine_mesh`) to resolve its drums. The core-edge
        and z laws carry over; a periodic one raises.
        """
        from .local_refinement import refine_triangular
        return refine_triangular(self, where, levels, axial)

    def set_cavity(self, where, *, absorption=None) -> "TriReactor":
        """Treat an empty channel of a 3-D core by free flight between its walls in
        diffusion, SP_N and SDP_N, instead of meshing it (:mod:`garnet.cavity`). Returns self.

        ``where`` : the channel's cells: a material of the model (or its name), or a
        mask of the grid's (or the plane's) shape. They run through all layers with one
        convex cross section. A :class:`~garnet.cavity.StreamingCavity` is taken as
        it is; None meshes the channel again.
        ``absorption`` : (G,) in 1/cm on the neutrons' way. By default that of the
        material in the channel, which :meth:`with_materials` then renews.

        Every calculation of the model with these methods uses it: :meth:`steady` (also
        adjoint), :meth:`transient`, :meth:`stepper`, quasi-static and coupled
        runs. The channel's flux is 0 there. S_N and 2D/1D mesh the channel.
        :meth:`refine` keeps the cavity. The noise solver and SPH-DF refuse it.
        """
        from .cavity import StreamingCavity
        self._cavity_own = False
        if where is None or isinstance(where, StreamingCavity):
            if where is not None and where.shape != tuple(self.grid.shape):
                raise ValueError("the cavity belongs to another grid")
            self.cavity = where
            return self
        require(self, "diffusion", "cavity")            # a plane has no open ends
        from .cavity import chosen_cells
        mask = chosen_cells(where, self.grid.shape, self.materials, self.material_map, self.active)
        if absorption is None:
            self.cavity, self._cavity_own = self._cavity_from(mask), True
        else:
            self.cavity = StreamingCavity(self.grid, mask, absorption)
        self.cavity.outside(self.active)               # its walls touch active cells only
        return self

    def _cavity_from(self, mask):
        from .cavity import model_cavity
        return model_cavity(self.grid, mask, self.materials, self.material_map, self.mix_material,
                            self.mix_weight, known=self.cavity)

    def _boundary_line(self):
        z_spec = (self.bc[2] if self.is_3d and isinstance(self.bc, (tuple, list))
                  and len(self.bc) == 3 else self.bc)
        z = f" | z faces: {z_spec}" if self.is_3d else ""
        channel = "" if self.cavity is None else " | free flight in a channel (not S_N, 2D/1D)"
        return f"core edge: {self.mask_bc}{z}{channel}"

    def _geometry_line(self):
        return self._geometry

    def _wrap_result(self, result, method="diffusion", adjoint=False, *, problem=None):
        materials, mmap, mix, weight = (
            (self.materials, self.material_map, self.mix_material, self.mix_weight)
            if problem is None else problem)
        if isinstance(materials, Material):
            materials = [materials]
        if mmap is None:
            mmap = np.zeros(self.grid.shape, dtype=np.int64)
        out = ReactorResult(
            k_eff=result.k_eff, converged=result.converged,
            outer_iterations=result.outer_iterations, inner_iterations=result.inner_iterations,
            solve_seconds=result.solve_seconds, device=result.device, method=method,
            flux=result.flux_numpy, materials=materials, cell_material=mmap,
            cell_volume=self.grid.cell_volume, active=self.active, adjoint=adjoint,
            geometry_line=self._geometry, boundary_line=self._boundary_line(),
            mix_material=mix, mix_weight=weight, grid=self.grid,
            boundary_conditions=(normalize_tri_bc(self.bc), self.mask_bc))
        out.model = self
        out.raw = result
        return out

    def _noise_map(self):
        return self.material_map

    def _noise_geometry(self):
        return dict(bc=self.bc, active=self.active, mask_bc=self.mask_bc,
                    mix_material=self.mix_material, mix_weight=self.mix_weight)

    def _coupling_geometry(self):
        geometry = dict(grid=self.grid, material_map=self.material_map,
                        active=self.active, mask_bc=self.mask_bc, bc=self.bc,
                        mix_material=self.mix_material, mix_weight=self.mix_weight)
        if self.axial_diffusion_limit is not None:
            geometry["axial_diffusion_limit"] = self.axial_diffusion_limit
        if self.cavity is not None:
            geometry["cavity"] = self.cavity
        if self._sph_bcf is not None:
            # SPH-DF: every eigen solve of a coupling context (coupled steady,
            # quasi-static shapes, a transient's t = 0) with the boundary
            # factors; the steps get them through problem_at (_transient_problem)
            geometry["solver_cls"] = functools.partial(TriDiffusionEigenSolver,
                                                       bcf=self._sph_bcf)
        return geometry

    def _state_problem(self, state):
        if not isinstance(state, TriReactor):
            raise TypeError("state_at must return a TriReactor")
        if state.grid != self.grid:
            raise ValueError("state_at must preserve grid dimensions and physical size")
        if (normalize_tri_bc(state.bc) != normalize_tri_bc(self.bc) or
                state.mask_bc != self.mask_bc or not np.array_equal(state.active, self.active)):
            raise ValueError("state_at must preserve boundary conditions and active cells")
        if (state.cavity is None) != (self.cavity is None) or (
                self.cavity is not None and state.cavity is not self.cavity
                and not (np.array_equal(state.cavity.mask, self.cavity.mask)
                         and np.array_equal(state.cavity.absorption, self.cavity.absorption))):
            raise ValueError("state_at must preserve the cavity and its absorption")
        checked_materials(state.materials, count=len(self.materials),
                          groups=self.n_groups, context="state_at materials")
        return state.materials, state.material_map, state.mix_material, state.mix_weight

    def set_kinetics(self, kinetics) -> "TriReactor":
        """Attach delayed-neutron data (a :class:`garnet.Kinetics`) for
        :meth:`transient` and coupling."""
        kinetics = _kinetics_argument(kinetics)
        self.kinetics = checked_kinetics(kinetics, self.n_groups,
                                        material_count=len(self.materials))
        return self

    def with_materials(self, materials, *, name=None) -> "TriReactor":
        """Return this geometry with a replacement material list.

        Accepts a full list in the same order, or a partial mapping such as
        ``{"fuel": hot_fuel}``. This is the direct hand-off for
        ``SphResult.corrected_materials`` or a new cross-section library while
        preserving the validated mesh, controls, kinetics, and thermal setup.
        With a mapping, the blends of a replaced drum body, absorber or outside
        material on the drums' rims follow it.
        """
        materials, rims = replaced_materials(self.materials, materials, self.drum_rims)
        out = TriReactor(
            self.grid, materials, self.material_map, active=self.active,
            bc=self.bc, mask_bc=self.mask_bc,
            mix_material=self.mix_material, mix_weight=self.mix_weight,
            kinetics=self.kinetics, raster=self.raster,
            name=self.name if name is None else name,
            geometry_line=self._geometry)
        if self._thermal_config is not None:
            out._thermal_config = dict(self._thermal_config)
        # an SPH-corrected model stays one (_CoupledModel._sph_corrected): a
        # partial replacement (hot fuel) keeps the corrected regions and
        # their boundary factors
        out._sph_corrected, out._sph_bcf = self._sph_corrected, self._sph_bcf
        out.axial_diffusion_limit, out.cavity = self.axial_diffusion_limit, self.cavity
        out._cavity_own = self._cavity_own
        if self._cavity_own:                         # the new material's absorption
            out.cavity = out._cavity_from(self.cavity.mask)
        out.lattice_pitch = self.lattice_pitch
        out.drum_rims, out.material_slot = rims, self.material_slot
        return out

    def steady(self, method="diffusion", device="auto", adjoint=False,
               tol_k=1e-7, tol_source=1e-6, *, solver_kwargs=None,
               keep_solver=False, transport=None, transport_region=None,
               eigen=None, **solve_kwargs) -> ReactorResult:
        """Solve a steady k-eigenvalue problem on this reusable geometry.

        method : as :meth:`Model.steady`; ``"sn"`` runs the triangular S_N
        engine (2-D and prismatic, forward and adjoint, vacuum core edge only;
        a ``"periodic"`` lattice ``bc`` wraps it to a torus, CPU LU engine)
        and ``"hybrid-sn"`` (deprecated) S_N in ``transport_region`` (material
        names or a bool mask) with diffusion elsewhere (2-D). ``transport`` is a
        :class:`garnet.SN`. ``"sn-2d1d"`` is 2D/1D transport on an extruded
        reactor (planar S_N per layer, axial diffusion/SP_N, 3-D CMFD;
        ``transport`` a :class:`garnet.SN2D1D`). With an SP_N/SDP_N method,
        ``transport_region`` marks the cells that keep the angular block
        (the solver's ``hybrid_mask``), diffusion elsewhere. ``keep_solver=True`` keeps the eigen-solver on the
        result as ``result.solver`` (off by default: on a GPU it holds the
        device arrays).
        """
        method = _checked_method(self, method, _TRI, transport, transport_region)
        solver_kwargs, solve_kwargs = _eigen_options(eigen, method, solver_kwargs, solve_kwargs)
        solver_kwargs = self._sph_options(method, solver_kwargs)
        if method == _transport.SN2D1D_METHOD:
            solver = _transport.sn2d1d_solver(self, device, adjoint, transport, solver_kwargs)
            return self._solve_2d1d(solver, device, tol_k, tol_source, keep_solver, solve_kwargs,
                                    solver_kwargs)
        if method in _transport.SN_METHODS:
            solver = _transport.tri_solver(self, method, device, adjoint, transport,
                                           transport_region, solver_kwargs)
            _check_keywords(solve_kwargs, type(solver).solve, "steady()")
            raw = solver.solve(tol_k=tol_k, tol_source=tol_source, **solve_kwargs)
            res = _transport.sn_result(raw, self.grid.shape, device, method)
            out = self._wrap_result(res, method, adjoint=adjoint)
            out.sweeps, out.raw = res.sweeps, raw
            out._tol_source = tol_source         # garnet.SteadyView.angular_moments
            return _keep(out, solver, keep_solver, solver_kwargs)
        _check_keywords(solve_kwargs, _TRI[method].solve, "steady()")
        solver_kwargs = _hybrid_mask_options(self, transport_region, solver_kwargs,
                                             self.materials, self.material_map)
        solver = self._eigen_solver(method, device, solver_kwargs)
        res = solver.solve(tol_k=tol_k, tol_source=tol_source,
                           adjoint=adjoint, **solve_kwargs)
        out = self._wrap_result(res, method, adjoint=adjoint)
        out._external_xs = (solver_kwargs or {}).get("xs_update") is not None
        return _keep(out, solver, keep_solver, solver_kwargs)

    def _eigen_solver(self, method="diffusion", device="auto", solver_kwargs=None):
        """The diffusion/SP_N/SDP_N eigen-solver :meth:`steady` uses, not yet solved."""
        _transport.refuse_periodic(self, method)
        init = dict(active=self.active, mask_bc=self.mask_bc, bc=self.bc,
                    mix_material=self.mix_material, mix_weight=self.mix_weight,
                    device=device)
        if self.axial_diffusion_limit is not None:
            init["axial_diffusion_limit"] = self.axial_diffusion_limit
        if self.cavity is not None:
            init["cavity"] = self.cavity
        init = solver_options(init, solver_kwargs)
        return _TRI[method](self.grid, self.materials, self.material_map, **init)



def _disk_polygon_area(poly, radius):
    """Exact area of a polygon intersected with the origin-centred disk.

    Sums the signed areas of disk & triangle(O, p, q) over the polygon edges;
    each edge is split where it crosses the circle, inner pieces contribute a
    triangle and outer pieces a circular sector. Valid for any simple polygon.
    """
    r2 = radius * radius
    total = 0.0
    n = len(poly)
    for i in range(n):
        p, q = poly[i], poly[(i + 1) % n]
        e = q - p
        a, b, c = e @ e, p @ e, p @ p - r2
        ts = [0.0]
        disc = b * b - a * c
        if a > 0.0 and disc > 0.0:
            root = math.sqrt(disc)
            ts += [t for t in ((-b - root) / a, (-b + root) / a) if 0.0 < t < 1.0]
        ts.append(1.0)
        for t0, t1 in zip(ts[:-1], ts[1:]):
            u, v = p + t0 * e, p + t1 * e
            cross = u[0] * v[1] - u[1] * v[0]
            mid = p + 0.5 * (t0 + t1) * e
            if mid @ mid <= r2:
                total += 0.5 * cross
            else:
                total += 0.5 * r2 * math.atan2(cross, u @ v)
    return abs(total)


def _clip_half_plane(poly, normal):
    """Clip a convex polygon to ``normal . x >= 0`` (Sutherland-Hodgman)."""
    out = []
    n = len(poly)
    for i in range(n):
        p, q = poly[i], poly[(i + 1) % n]
        sp, sq = normal @ p, normal @ q
        if sp >= 0.0:
            out.append(p)
        if (sp >= 0.0) != (sq >= 0.0):
            out.append(p + (sp / (sp - sq)) * (q - p))
    return out


def _sector_polygon_area(poly, radius, azimuth, half_angle):
    """Exact area of a convex polygon inside the origin-centred circular sector
    of ``radius`` spanning ``azimuth +- half_angle`` (half_angle in [0, pi])."""
    if half_angle > 0.5 * math.pi:
        # A reflex wedge is the disk minus the opposite convex wedge.
        return (_disk_polygon_area(poly, radius) -
                _sector_polygon_area(poly, radius, azimuth + math.pi,
                                     math.pi - half_angle))
    if half_angle <= 0.0:
        return 0.0
    lo, hi = azimuth - half_angle, azimuth + half_angle
    # Left of the lower ray and right of the upper ray: an intersection of two
    # half-planes is exactly the wedge while its opening is at most pi.
    for normal in (np.array([-math.sin(lo), math.cos(lo)]),
                   np.array([math.sin(hi), -math.cos(hi)])):
        poly = _clip_half_plane(poly, normal)
        if len(poly) < 3:
            return 0.0
    return _disk_polygon_area(poly, radius)


def annular_sector_fraction(vertices, centre, inner, outer, azimuth, half_angle):
    """Exact fraction of a triangle's area inside an annular sector.

    The sector is ``inner < r <= outer`` about ``centre`` with azimuth within
    ``azimuth +- half_angle`` (radians). The intersection is computed in closed
    form (polygon clipped to the wedge, then intersected with each circle), so
    the drum absorber volume is preserved independently of mesh resolution.
    """
    V = np.asarray(vertices, dtype=float) - np.asarray(centre, dtype=float)
    area = 0.5 * abs((V[1, 0] - V[0, 0]) * (V[2, 1] - V[0, 1]) -
                     (V[2, 0] - V[0, 0]) * (V[1, 1] - V[0, 1]))
    if area <= 0.0:
        return 0.0
    poly = list(V)
    covered = _sector_polygon_area(poly, outer, azimuth, half_angle)
    if inner > 0.0:
        covered -= _sector_polygon_area(poly, inner, azimuth, half_angle)
    # Round-off on a cell that only touches the sector is not an absorber blend.
    return 0.0 if covered <= 1e-12 * area else min(covered / area, 1.0)


def _may_meet_arc(raster, cells, centres, drums):
    """Boolean mask over ``cells`` (index arrays of a raster): False where the
    triangle cannot overlap its drum's absorber arc, so its exact fraction is
    zero and need not be computed.

    A triangle is skipped when all its vertices lie inside the inner circle
    (the disk is convex, so the whole triangle does), or, for an arc of at most
    180 deg (a convex wedge), when all its vertices lie on the outer side of
    one bounding ray, with the half-planes of :func:`_sector_polygon_area`.
    Both tests keep a margin of 1e-9 of the drum size, so a cell that touches
    the arc within round-off still gets the exact area.
    """
    a, b, t = cells
    h = raster.side
    av = np.array([h * math.sqrt(3.0) / 2.0, h * 0.5])
    bv = np.array([0.0, h])
    i0, j0 = raster.origin
    O = (i0 + a - 1)[:, None] * bv + (j0 + b - 1)[:, None] * av            # (n, 2)
    down = np.stack([O, O + av, O + bv], axis=1)
    up = np.stack([O + av, O + bv, O + av + bv], axis=1)
    rel = np.where((t == 1)[:, None, None], up, down) - centres[:, None, :]  # (n, 3, 2)
    inner = np.array([d["inner"] for d in drums], dtype=float)
    outer = np.array([d["outer"] for d in drums], dtype=float)
    half = np.array([d["arc_half"] for d in drums], dtype=float)
    az = np.array([d["arc_az"] for d in drums], dtype=float)
    margin = 1e-9 * (outer + h)
    keep = np.sqrt((rel ** 2).sum(axis=-1)).max(axis=1) >= inner - margin
    lo, hi = az - half, az + half
    x, y = rel[..., 0], rel[..., 1]
    left_of_lo = -np.sin(lo)[:, None] * x + np.cos(lo)[:, None] * y            # >= 0 inside
    right_of_hi = np.sin(hi)[:, None] * x - np.cos(hi)[:, None] * y            # >= 0 inside
    outside = (half <= 0.5 * math.pi) & ((left_of_lo.max(axis=1) < -margin)
                                         | (right_of_hi.max(axis=1) < -margin))
    return keep & ~outside


def _drum_absorber_mix(raster, pitch, drums):
    """Per-cell volume fraction of each drum's absorber arc (mix_material/weight).

    ``drums`` is a list of dicts with ``rc``, ``inner``, ``outer``, ``arc_half``
    (radians), ``arc_az`` (radians) and ``absorber_id``. For every triangle near a
    drum the fraction of its area inside that drum's annular sector -- radius in
    (inner, outer], azimuth within +-arc_half of the (rotated) arc centre -- is
    computed exactly (:func:`annular_sector_fraction`), so the mixed absorber
    area equals the analytic sector area at any refinement. The fraction is
    non-zero even where the thin arc only partly crosses a cell, and varies
    smoothly as the drum rotates, so it drives the volume-mix (mix a fraction of
    the absorber into the drum-body cell) rather than a staircase. Returns (mix_material,
    mix_weight) shaped like the material map (sentinel mix_material = -1 where
    there is no absorber).
    """
    mmap = raster.material_map
    ni, nj, _ = mmap.shape
    weight = np.zeros((ni, nj, 2))
    mix = np.full((ni, nj, 2), -1, dtype=np.int64)
    centres = np.array([hex_site_xy(rc[0], rc[1], pitch) for d in drums for rc in (d["rc"],)])
    outers = np.array([d["outer"] for d in drums])
    # Nearest drum of every cell, vectorized; only cells within reach of it
    # (a cell side beyond the absorber's outer radius) get the exact area,
    # computed cell by cell as before. The centroids are V.mean(0) of the
    # same vertices, so the candidate set and every fraction are unchanged.
    from .pin_power import tri_cell_centroids
    cen = tri_cell_centroids(raster)                              # (ni, nj, 2, 2)
    d2 = ((cen[..., None, 0] - centres[:, 0]) ** 2 +
          (cen[..., None, 1] - centres[:, 1]) ** 2)               # (ni, nj, 2, D)
    nearest = d2.argmin(axis=-1)
    reach = outers[nearest] + raster.side
    near = (mmap != 0) & (np.take_along_axis(d2, nearest[..., None], -1)[..., 0]
                          <= reach * reach)
    cells = np.nonzero(near)
    keep = _may_meet_arc(raster, cells, centres[nearest[cells]], [drums[k] for k in nearest[cells]])
    for a, b, t in zip(*(c[keep] for c in cells)):
        dm = drums[int(nearest[a, b, t])]
        f = annular_sector_fraction(raster.cell_vertices(a, b, t),
                                    centres[nearest[a, b, t]], dm["inner"], dm["outer"],
                                    dm["arc_az"], dm["arc_half"])
        if f > 0.0:
            weight[a, b, t] = f
            mix[a, b, t] = dm["absorber_id"]
    return mix, weight


# ---------------------------------------------------------------------------
# Triangular hex-lattice model
# ---------------------------------------------------------------------------
class HexLattice:
    """A hexagonal lattice of assemblies on the body-fitted triangular solver.

    pitch  : centre-to-centre hex spacing, cm. refine : triangles per hex is
             ``6 * refine**2`` (>= 2 for a usable mesh).

    Place assemblies with :meth:`set_site` (axial coordinates ``(R, C)``) or, for a
    control drum, :meth:`set_drum` (a hex with a rotatable absorber arc), set the
    lattice-edge boundary, then :meth:`build` (or the :meth:`steady` shorthand);
    every diffusion, SP_N and SDP_N method is available on the built reactor:
    steady, transient, stepper and quasi-static, the drums' volume mix included
    (SP_N/SDP_N transients since 2026-12-16).
    """

    def __init__(self, pitch: float, refine: int = 4):
        if pitch <= 0 or refine < 1:
            raise ValueError("pitch must be positive and refine >= 1")
        self.pitch = float(pitch)
        self.refine = int(refine)
        self._sites: dict = {}
        self._drums: dict = {}
        self._bc = "vacuum"
        self._height = None
        self._nz = None
        self._z_bc = "vacuum"
        self._axial_regions = []
        self._cavity = None
        self._kinetics = None
        self._thermal = None
        # The last raster and drum mix, keyed on exactly the inputs they are
        # computed from; build() hands out copies (a built reactor may be
        # changed), so a drum-angle sweep rasterizes once.
        self._cache = {}

    def __getattr__(self, name):
        # only names the class lacks come here
        if not name.startswith("_") and hasattr(TriReactor, name):
            raise AttributeError(f"HexLattice has no {name}: it belongs to the built reactor, "
                                 f"lattice.build().{name}")
        raise AttributeError(f"{type(self).__name__!r} object has no attribute {name!r}")

    def set_site(self, rc, material) -> "HexLattice":
        """Place ``material`` at hex site ``rc = (R, C)`` (axial coordinates)."""
        rc = tuple(rc)
        if len(rc) != 2 or any(int(v) != v for v in rc):
            raise ValueError("a hex site must be two integer axial coordinates")
        self._sites[tuple(map(int, rc))] = material
        return self

    def set_cavity(self, rc) -> "HexLattice":
        """Treat the hexagon at ``rc``, an empty channel through the whole height of an
        extruded lattice, by free flight between its walls in diffusion
        (:meth:`TriReactor.set_cavity`). :meth:`set_site` still gives its material, which the
        other methods mesh and whose absorption counts. None: no cavity. Returns self."""
        self._cavity = None if rc is None else tuple(map(int, rc))
        return self

    def set_sites(self, sites, material) -> "HexLattice":
        """Place one material at every coordinate in ``sites``."""
        for rc in sites:
            self.set_site(rc, material)
        return self

    def set_ring(self, radius, material) -> "HexLattice":
        """Fill one complete hex ring; shorthand for ``set_sites(hex_ring(...))``."""
        return self.set_sites(hex_ring(radius), material)

    def set_disk(self, radius, material) -> "HexLattice":
        """Fill a complete disk through ``radius`` (later calls may overwrite)."""
        return self.set_sites(hex_disk(radius), material)

    def set_drum(self, rc, body, absorber, inner_radius, outer_radius, arc_deg,
                 angle_deg=0.0, outside=None) -> "HexLattice":
        """Place a control drum at hex site ``rc``: a ``body`` assembly carrying a
        rotatable ``absorber`` arc, volume-mixed by area fraction.

        The absorber occupies the annular sector between ``inner_radius`` and
        ``outer_radius`` (cm from the hex centre) spanning ``arc_deg`` degrees.
        ``angle_deg`` rotates it about the hex centre, measured from the inward
        radial direction: 0 points at the core centre (inserted), 180 away from
        the core (withdrawn). The "core centre" is the lattice origin, the
        centre of hex site ``(0, 0)``, whether or not a site is placed there
        and wherever the occupied sites lie: centre the core on ``(0, 0)``
        (or account for the offset in ``angle_deg``) when building a lattice
        that is not. Any number of drums may be placed, each rotated
        independently -- the drum-worth curve is swept by rerunning with different
        ``angle_deg``.

        ``outside`` : the material between the circle of ``outer_radius`` and
        the hexagon, at its exact area (default: the body's). All drums must
        share it.
        """
        rc = tuple(rc)
        inner_radius, outer_radius, arc_deg = (float(inner_radius),
                                                float(outer_radius),
                                                float(arc_deg))
        if len(rc) != 2 or any(int(v) != v for v in rc):
            raise ValueError("a drum site must be two integer axial coordinates")
        rc = tuple(map(int, rc))
        if inner_radius < 0.0 or outer_radius <= inner_radius:
            raise ValueError("drum radii need 0 <= inner_radius < outer_radius")
        if not 0.0 < arc_deg <= 360.0:
            raise ValueError("drum arc_deg must lie in (0, 360]")
        self._sites[rc] = body
        self._drums[rc] = dict(absorber=absorber, inner=inner_radius,
                               outer=outer_radius,
                               arc_half=math.radians(arc_deg) / 2.0,
                               angle_deg=float(angle_deg), outside=outside)
        return self

    def _drum_outside(self):
        """The material around the drums, None where it is the drum body."""
        found = {id(d["outside"]): d["outside"] for d in self._drums.values()}
        if len(found) > 1:
            raise ValueError("all drums of a lattice must share one outside material")
        return next(iter(found.values()), None)

    def set_drum_angle(self, rc, angle_deg) -> "HexLattice":
        """Rotate an already-defined control drum without redefining its arc."""
        rc = tuple(rc)
        if rc not in self._drums:
            raise KeyError(f"no control drum at site {rc}")
        self._drums[rc]["angle_deg"] = float(angle_deg)
        return self

    def extrude(self, height, nz, *, boundary="vacuum") -> "HexLattice":
        """Extrude the radial lattice into ``nz`` uniform triangular prisms.

        ``boundary`` applies to the lower/upper axial faces (one law, a
        (bottom, top) pair or ``"periodic"``; checked here, not at the first
        solve). Radial leakage is still controlled by :meth:`set_boundary`.
        """
        height, nz = float(height), int(nz)
        if height <= 0.0 or nz < 1:
            raise ValueError("extrusion height must be positive and nz >= 1")
        try:
            normalize_tri_bc(("vacuum", "vacuum", boundary))     # the z entry alone
        except (TypeError, ValueError) as exc:
            raise ValueError(f"invalid HexLattice axial boundary {boundary!r}: {exc}") from None
        self._height, self._nz, self._z_bc = height, nz, boundary
        return self

    def add_axial_region(self, material, z, *, replace=None) -> "HexLattice":
        """Paint a material over an axial interval after extrusion.

        ``replace`` optionally supplies one material object or an iterable to
        replace. Omit it to paint every active assembly in the interval. This is
        the convenient way to add top/bottom reflectors while leaving radial
        reflectors or full-height control drums unchanged.
        """
        if self._height is None:
            raise ValueError("call extrude() before adding axial regions")
        lo, hi = map(float, z)
        if not 0.0 <= lo < hi <= self._height:
            raise ValueError("axial region must lie inside 0 <= z <= height")
        if replace is None or isinstance(replace, Material):
            replace = None if replace is None else (replace,)
        else:
            replace = tuple(replace)
        self._axial_regions.append((material, (lo, hi), replace))
        return self

    def set_kinetics(self, kinetics) -> "HexLattice":
        """Attach kinetics (a :class:`garnet.Kinetics`) that :meth:`build`
        copies to the TriReactor."""
        kinetics = _kinetics_argument(kinetics)
        if self._sites:
            # check the group count now rather than at build()
            checked_kinetics(kinetics, next(iter(self._sites.values())).n_groups)
        self._kinetics = kinetics
        return self

    def configure_thermal(self, thermal_materials, *, total_power, feedback=None,
                          thermal_bc="adiabatic", thermal_mask_bc="adiabatic",
                          ambient_temperature=300.0, warm_start=True,
                          eigen_kwargs=None) -> "HexLattice":
        """Thermal set-up that :meth:`build` passes to every built reactor's
        :meth:`TriReactor.configure_thermal` (same arguments; give
        ``thermal_materials`` and ``feedback`` by material name, so they hold
        for every drum angle). Needed by ``critical_angle(coupled=True)``."""
        if not isinstance(thermal_materials, Mapping) or (
                feedback is not None and not isinstance(feedback, Mapping)):
            raise TypeError("HexLattice.configure_thermal takes thermal_materials (and "
                            "feedback) as {material name: ...} mappings")
        self._thermal = dict(thermal_materials=dict(thermal_materials), total_power=total_power,
                             feedback=None if feedback is None else dict(feedback),
                             thermal_bc=thermal_bc, thermal_mask_bc=thermal_mask_bc,
                             ambient_temperature=ambient_temperature, warm_start=warm_start,
                             eigen_kwargs=None if eigen_kwargs is None else dict(eigen_kwargs))
        if self._sites:
            self.build()                      # validate now rather than at the first solve
        return self

    def set_boundary(self, spec) -> "HexLattice":
        """Set the boundary condition on the lattice edge (name or albedo)."""
        if np.ndim(spec) != 0:
            require(self, "diffusion", "per_face_boundaries")     # one law per face: refused
        _scalar_face_bc(spec, "HexLattice edge")
        self._bc = spec
        return self

    def build(self, *, name="hex-lattice reactor") -> TriReactor:
        """Rasterize once and return a reusable :class:`TriReactor`.

        The returned model exposes its grid/maps for inspection and supports
        steady, transient, thermal, and coupled calculations. Control-drum
        absorber area fractions are computed exactly.
        """
        if not self._sites:
            raise ValueError("place at least one assembly with set_site()")
        uniq, id_of = [], {}

        def register(mat):
            if id(mat) not in id_of:
                id_of[id(mat)] = len(uniq) + 1              # 1-based; 0 is void
                uniq.append(mat)
            return id_of[id(mat)]

        for mat in self._sites.values():
            register(mat)
        for dm in self._drums.values():
            register(dm["absorber"])
        outside = self._drum_outside()
        if outside is not None:
            register(outside)
        for mat, _z, _replace in self._axial_regions:
            register(mat)
        groups = uniq[0].n_groups
        if any(m.n_groups != groups for m in uniq):
            raise ValueError("all assemblies must have the same number of groups")
        if any(m.name == "void" for m in uniq):
            raise ValueError("the material name 'void' is reserved for the cells "
                             "outside the lattice (material 0); rename the material")
        void = Material(name="void", diffusion=[1.0] * groups, sigma_a=[0.0] * groups,
                        nu_sigma_f=[0.0] * groups)
        materials = [void] + uniq

        site_material = {rc: id_of[id(mat)] for rc, mat in self._sites.items()}
        raster_key = (self.pitch, self.refine, tuple(site_material.items()))
        if self._cache.get("raster", (None,))[0] != raster_key:
            self._cache["raster"] = (raster_key, rasterize_hex_sites(site_material, self.pitch,
                                                                     self.refine))
        raster = deepcopy(self._cache["raster"][1])
        mix_material = mix_weight = None
        if self._drums:
            specs = []
            for rc, dm in self._drums.items():
                x, y = hex_site_xy(rc[0], rc[1], self.pitch)
                specs.append(dict(rc=rc, inner=dm["inner"], outer=dm["outer"],
                                  arc_half=dm["arc_half"],
                                  arc_az=math.atan2(y, x) + math.radians(180.0 + dm["angle_deg"]),
                                  absorber_id=id_of[id(dm["absorber"])]))
            mix_key = (raster_key, tuple(tuple(spec.values()) for spec in specs))
            if self._cache.get("mix", (None,))[0] != mix_key:
                self._cache["mix"] = (mix_key, _drum_absorber_mix(raster, self.pitch, specs))
            mix_material, mix_weight = (a.copy() for a in self._cache["mix"][1])
        mmap = raster.material_map
        rims = None
        if outside is not None:
            mmap, rims, mix_material, mix_weight = self._around_drums(
                raster, materials, id_of, mix_material, mix_weight)
            materials = rims.materials
        if self._height is None:
            grid = TriGrid(shape=mmap.shape, side=raster.side)
            active = mmap > 0
            bc = None                       # the in-plane faces take the edge law, mask_bc
            dimension = "2-D triangular"
        else:
            nz = self._nz
            mmap = np.repeat(mmap[..., None], nz, axis=3)
            mix_material = (None if mix_material is None else
                            np.repeat(mix_material[..., None], nz, axis=3))
            mix_weight = (None if mix_weight is None else
                          np.repeat(mix_weight[..., None], nz, axis=3))
            zc = (np.arange(nz) + 0.5) * self._height / nz
            for mat, (lo, hi), replace in self._axial_regions:
                zsel = (zc >= lo) & (zc <= hi if hi == self._height else zc < hi)
                if replace is None:
                    radial = mmap > 0
                else:
                    missing = [m.name for m in replace if id(m) not in id_of]
                    if missing:
                        raise ValueError("axial replace materials are not present "
                                         f"in the radial lattice: {missing}")
                    replace_ids = [id_of[id(m)] for m in replace]
                    radial = np.isin(mmap if rims is None else rims.slot[mmap], replace_ids)
                painted = radial & zsel[None, None, None, :]
                mmap[painted] = id_of[id(mat)]
                if mix_weight is not None:
                    # A repainted cell is wholly the new material: a drum's
                    # absorber blend must not survive under an axial reflector.
                    mix_material[painted] = -1
                    mix_weight[painted] = 0.0
            grid = TriGrid(shape=mmap.shape, side=raster.side,
                           height=self._height)
            active = mmap > 0
            # in-plane: the lattice edge law, which every exposed face takes
            # (the former "reflective" placeholder there was never applied)
            bc = (self._bc, self._bc, self._z_bc)
            dimension = f"3-D triangular prisms, {nz} axial layers"

        ntri = int(active.sum())
        drum_note = f", {len(self._drums)} drums" if self._drums else ""
        geo = (f"{len(self._sites)} hex sites{drum_note}, pitch {self.pitch:g} cm, "
               f"{6 * self.refine ** 2} triangles/hex, {ntri:,} active cells "
               f"[{dimension}]")
        reactor = TriReactor(
            grid, materials, mmap, active=active, bc=bc, mask_bc=self._bc,
            mix_material=mix_material, mix_weight=mix_weight,
            kinetics=self._kinetics, raster=raster, name=name,
            geometry_line=geo)
        if rims is not None:
            reactor.drum_rims, reactor.material_slot = rims, rims.slot
        reactor.lattice_pitch = self.pitch
        if self._cavity is not None:
            if self._cavity not in self._sites or self._cavity in self._drums:
                raise ValueError(f"set_cavity{self._cavity}: place the channel's material there with set_site()")
            from .hexraster import cell_sites
            R, C = cell_sites(raster, self.pitch)
            reactor.set_cavity((R == self._cavity[0]) & (C == self._cavity[1]))
        if self._thermal is not None:
            reactor.configure_thermal(**self._thermal)
        return reactor

    def _material_ids(self):
        """(materials with the void first, {id(material): index})."""
        uniq, id_of = [], {}
        outside = self._drum_outside()
        for mat in (list(self._sites.values()) + [d["absorber"] for d in self._drums.values()]
                    + ([] if outside is None else [outside])):
            if id(mat) not in id_of:
                id_of[id(mat)] = len(uniq) + 1
                uniq.append(mat)
        groups = uniq[0].n_groups
        void = Material(name="void", diffusion=[1.0] * groups, sigma_a=[0.0] * groups,
                        nu_sigma_f=[0.0] * groups)
        return [void] + uniq, id_of

    def drum_specs(self) -> list:
        """One dict per control drum, for :func:`garnet.drum_mesh.refine_drum_band`
        and :mod:`garnet.equivalence`: ``site``, ``centre`` (x, y) cm,
        ``inner``/``outer`` absorber radii, ``arc_az`` (direction of the arc
        centre, rad, at the drum's current angle), ``arc_half`` (rad) and
        ``absorber_id`` (index in the built model's material list); with a
        material around the drums also its ``outside_id`` and the ``pitch``."""
        _, id_of = self._material_ids()
        outside = self._drum_outside()
        around = {} if outside is None else dict(outside_id=id_of[id(outside)], pitch=self.pitch)
        out = []
        for rc, dm in self._drums.items():
            x, y = hex_site_xy(rc[0], rc[1], self.pitch)
            out.append(dict(site=rc, centre=(x, y), inner=dm["inner"], outer=dm["outer"],
                            arc_half=dm["arc_half"],
                            arc_az=math.atan2(y, x) + math.radians(180.0 + dm["angle_deg"]),
                            absorber_id=id_of[id(dm["absorber"])], **around))
        return out

    def _around_drums(self, raster, materials, id_of, mix_material, mix_weight):
        """The map, rims and mix with the drums' ``outside`` material
        (:class:`garnet.drum_mesh.DrumRims`)."""
        from .drum_mesh import DrumRims
        from .hexraster import cell_sites
        rims = DrumRims(materials, id_of[id(self._drum_outside())])
        mmap = raster.material_map.copy()
        rows, cols = cell_sites(raster, self.pitch)
        for rc, dm in self._drums.items():
            centre = hex_site_xy(rc[0], rc[1], self.pitch)
            for cell in zip(*np.nonzero((rows == rc[0]) & (cols == rc[1]) & (mmap > 0))):
                mmap[cell], mix_material[cell], mix_weight[cell] = rims.cell(
                    raster.cell_vertices(*cell), centre, dm["outer"], int(mmap[cell]),
                    id_of[id(dm["absorber"])], float(mix_weight[cell]))
        return mmap, rims, mix_material, mix_weight

    def refine_mesh(self, where="drums", levels: int = 1, *, axial: bool = False,
                    band_margin: float = 1.5) -> "MeshModel":
        """The lattice with some of its triangles split, as a :class:`MeshModel`.

        Every selected triangle becomes 4**levels, graded as
        :meth:`TriReactor.refine`, whose ``where``, ``axial`` and result apply;
        ``where`` may also be ``"drums"`` (default): the band the drums'
        absorber arcs sweep, for all angles, widened by ``band_margin`` cm.
        Unlike there, the parts take their composition from the lattice built
        at ``refine * 2**level`` (with ``axial=True`` also ``2**level`` times
        the layers): exact drum area fractions, axial regions at the finer
        layers. A lattice split everywhere is the lattice built that fine.
        The mesh holds one set of drum angles; refine again after turning them.

        (The name ``refine`` is this lattice's resolution. :meth:`build_mesh`
        is the former 2-D, drum-band-only path, whose levels are not graded.)
        """
        from .local_refinement import checked_levels, drum_band, refine_triangular
        levels = checked_levels(levels)
        reactor = self.build()

        def finer(level):
            out = copy(self)
            out._cache = {}
            out.refine = self.refine * 2 ** level
            if axial:
                out._nz = self._nz * 2 ** level
            return out.build()
        if isinstance(where, str) and where == "drums":
            where = drum_band(self, reactor, float(band_margin))
        out = refine_triangular(reactor, where, levels, axial, finer)
        out.lattice_pitch = self.pitch
        return out

    def build_mesh(self, levels: int = 1, band_margin: float = 1.5,
                   absorber: str = "polar"):
        """The 2-D lattice on an unstructured mesh with the drum band refined.

        The raster of :meth:`build` everywhere, except that every cell whose
        centroid lies within ``band_margin`` of the band a drum's absorber arc
        sweeps is split into ``4**levels`` sub-triangles, for all rotations
        (:func:`garnet.drum_mesh.refine_drum_band`): the drums are resolved at
        ``refine * 2**levels`` at a fraction of the cells a uniform mesh needs.
        The arc is volume-mixed at its exact area fraction (``absorber=
        "polar"``) or painted by centroid (``"centroid"``). Returns a
        :class:`garnet.drum_mesh.TriMeshProblem`; its ``.to_model()`` is the
        :class:`MeshModel` to solve. The boundary is vacuum. 2-D only, and the
        lattice needs at least one drum.
        """
        from .drum_mesh import refine_drum_band
        if self._height is not None:
            raise ValueError("build_mesh is 2-D only; the lattice is extruded")
        if not self._drums:
            raise ValueError("build_mesh refines the drum band; place a drum with set_drum()")
        if self._bc != "vacuum":
            raise ValueError("build_mesh supports the vacuum lattice boundary only")
        materials, id_of = self._material_ids()
        site_material = {rc: id_of[id(mat)] for rc, mat in self._sites.items()}
        raster = rasterize_hex_sites(site_material, self.pitch, self.refine)
        return refine_drum_band(raster, materials, self.drum_specs(), levels=levels,
                                band_margin=band_margin, absorber=absorber,
                                refine=self.refine)

    def steady(self, method: str = "diffusion", device: str = "auto", adjoint: bool = False,
               tol_k: float = 1e-7, tol_source: float = 1e-6, *, solver_kwargs=None,
               **solve_kw) -> ReactorResult:
        """Shorthand for ``build().steady(...)``: one steady solve of the lattice."""
        return self.build().steady(method, device, adjoint, tol_k, tol_source,
                                   solver_kwargs=solver_kwargs, **solve_kw)

    def drum_worth(self, angles, *, drums=None, method="diffusion", device="auto",
                   tol_k=1e-8, tol_source=1e-7, **solve_kw):
        """k and worth (pcm, relative to the first angle) with the drums turned
        together through ``angles`` (deg; any non-empty iterable, a generator
        included); ``drums`` limits it to some sites. Every solve must
        converge (one that does not raises, naming its angle). The drum
        angles are restored afterwards. Returns
        :class:`garnet.model.DrumWorth`."""
        from ._model_analysis import drum_worth
        return drum_worth(self, angles, drums, method, device, tol_k, tol_source, **solve_kw)

    def critical_angle(self, bracket=(0.0, 180.0), *, target_k=1.0, drums=None,
                       method="diffusion", device="auto", tol_angle=1e-3, tol_k=None,
                       tol_source=None, coupled=False, **solve_kw):
        """Drum angle (deg, all drums together unless ``drums``) at which k
        equals ``target_k``, by Brent's method within ``bracket`` (to
        ``tol_angle``). The drum angles are restored afterwards. Returns
        :class:`garnet.model.CriticalAngle`.

        ``coupled=False``: neutronics k (``steady(method)``, eigen tolerances
        ``tol_k``/``tol_source``, default 1e-9/1e-8; a solve that does not
        converge raises, naming its angle). ``coupled=True``: the
        k of the self-consistent neutronics/thermal state at each angle
        (``coupled_steady``, with the set-up of :meth:`configure_thermal`;
        ``tol_k``/``tol_source`` override its eigen tolerances, further
        keywords go to :meth:`garnet.coupling.CoupledSolver.solve`), the
        question :func:`garnet.coupling.criticality_search` answers by secant
        steps; ``CriticalAngle.coupled`` holds the coupled state found."""
        from ._model_analysis import critical_angle
        return critical_angle(self, bracket, target_k, drums, method, device, tol_angle,
                              tol_k, tol_source, coupled, **solve_kw)
