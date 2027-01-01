"""Typed option sets for the model API.

The model API takes solver settings as these frozen dataclasses only (one way
to pass each setting; a plain dict is refused). Each field maps to a solver
constructor argument; a field the chosen engine does not have raises rather
than being dropped.
"""

from __future__ import annotations

from dataclasses import dataclass

_SCHEMES = ("step", "scb", "diamond")
_INNER = ("dsa", "dsa-gmres", "gmres", "si")
_OUTER = ("cmfd", "power")
_ENGINES = ("lu", "levels")
_SWEEPS = ("auto", "levels", "fused", "wavefront", "rows")
_SCB_FORMS = ("corner", "cell")
_PLANE_INNER = ("auto", "krylov", "si", "sweep")


def _checked_blocks(owner, value):
    if value is None or value == "auto":
        return
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f'{owner}.cmfd_coarsening must be "auto", a positive integer or None, '
                         f"got {value!r}")


@dataclass(frozen=True)
class EigenControl:
    """The eigenvalue iteration of ``steady(eigen=EigenControl(...))``, for
    diffusion, SP_N and SDP_N (S_N and 2D/1D iterate with their own CMFD and refuse it).

    shift          : the Wielandt shift delta_k. "auto" (default): 0.3 where the cross
                     sections have upscatter, else none; None: the plain power
                     iteration; or a positive number.
    shift_mode     : ``"fixed"`` or ``"adaptive"`` (None: the solver's default, fixed).
    anderson_depth : Anderson mixing of the fission source (None: 8; 1 turns it off).
    cmfd           : options of the coarse-mesh CMFD, Cartesian diffusion, forward,
                     e.g. ``dict(blocks=(4, 4, 4))``; "auto" then leaves the shift off.
    dtype          : ``"float64"`` or ``"float32"`` (None: float64).
    """

    shift: float | str | None = "auto"
    shift_mode: str | None = None
    anderson_depth: int | None = None
    cmfd: dict | None = None
    dtype: str | None = None

    def __post_init__(self):
        if isinstance(self.shift, str):
            if self.shift != "auto":
                raise ValueError(f'EigenControl.shift must be "auto", None or a positive number, '
                                 f"got {self.shift!r}")
        elif self.shift is not None and not 0.0 < float(self.shift) < float("inf"):
            raise ValueError("EigenControl.shift must be positive and finite")
        if self.shift_mode not in (None, "fixed", "adaptive"):
            raise ValueError("EigenControl.shift_mode must be 'fixed', 'adaptive' or None, got "
                             f"{self.shift_mode!r}")
        if self.anderson_depth is not None and (isinstance(self.anderson_depth, bool)
                                                or int(self.anderson_depth) < 1):
            raise ValueError("EigenControl.anderson_depth must be a positive integer")
        if self.dtype not in (None, "float64", "float32"):
            raise ValueError("EigenControl.dtype must be 'float64', 'float32' or None, got "
                             f"{self.dtype!r}")

    def solve_options(self) -> dict:
        """The eigen-solver's ``solve()`` keywords (settings that are not the default)."""
        out = {} if self.shift == "auto" else dict(wielandt_shift=self.shift)
        for field, key in (("shift_mode", "wielandt_mode"), ("anderson_depth", "anderson_depth"),
                           ("cmfd", "cmfd")):
            if getattr(self, field) is not None:
                out[key] = getattr(self, field)
        return out


#: steady() keywords of before EigenControl, deprecated 2027-01-01 -> its field
LOOSE_EIGEN_KEYWORDS = {"wielandt_shift": "shift", "wielandt_mode": "shift_mode",
                        "anderson_depth": "anderson_depth", "cmfd": "cmfd"}


@dataclass(frozen=True)
class SN:
    """Discrete-ordinates settings for ``steady(method="sn" | "hybrid-sn")``.

    n_polar, n_azi   : product quadrature: polar levels per hemisphere, in 2-D
                       and on prisms alike (``None``: 3 in 2-D, 2 on prisms),
                       and azimuthal directions over 2 pi (a multiple of 4).
                       2-D sweeps n_polar x n_azi directions, prisms twice
                       that (both hemispheres).
    scheme           : spatial scheme on triangles, ``"step"`` or ``"scb"``
                       and on unstructured
                       meshes (``None``: the engine default, scb in its
                       corner form; step until 2026-12-29). Cartesian S_N is
                       diamond difference only (``None`` or ``"diamond"``).
    scattering_order : Legendre order of the scattering source (triangular
                       S_N, 2-D and prisms, and triangular 2D/1D, steady;
                       transients on the 'levels' engine, 2-D and prisms;
                       Cartesian S_N is isotropic).
    acceleration     : within-group iteration, ``"dsa"``, ``"dsa-gmres"``,
                       ``"gmres"`` or ``"si"`` (``None``: engine default).
    outer            : fission-source iteration, ``"cmfd"`` or ``"power"``
                       (``None``: engine default).
    engine           : triangular and mesh sweep engine, ``"lu"`` (CPU) or
                       ``"levels"`` (``None``: lu on CPU, levels on GPU).
    scb_form         : triangular S_N: the ``"corner"`` (second order) or
                       ``"cell"`` form of scb (``None``: corner).
    sweep            : the sweep's implementation: ``"fused"`` or ``"levels"`` on
                       triangles (levels engine; ``None``: fused on the GPU),
                       ``"wavefront"`` or ``"rows"`` on Cartesian grids. Cost only.
    cmfd_coarsening  : CMFD cells of b x b transport cells, ``"auto"`` or b
                       (``None``: the engine's default, auto on triangles, 1 on
                       Cartesian grids, which have no "auto"). Mesh S_N sizes its
                       blocks by ``solver_kwargs=dict(cmfd_cells=)``. Cost only.
    """

    n_polar: int | None = None
    n_azi: int = 12
    scheme: str | None = None
    scattering_order: int = 0
    acceleration: str | None = None
    outer: str | None = None
    engine: str | None = None
    scb_form: str | None = None
    sweep: str | None = None
    cmfd_coarsening: int | str | None = None

    def __post_init__(self):
        _checked_blocks("SN", self.cmfd_coarsening)
        for name in ("n_polar", "n_azi"):
            value = getattr(self, name)
            if name == "n_polar" and value is None:
                continue                                  # the geometry's default
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"SN.{name} must be a positive integer, got {value!r}")
        if (isinstance(self.scattering_order, bool) or not isinstance(self.scattering_order, int)
                or self.scattering_order < 0):
            raise ValueError("SN.scattering_order must be a non-negative integer")
        for name, allowed in (("scheme", _SCHEMES), ("acceleration", _INNER),
                              ("outer", _OUTER), ("engine", _ENGINES),
                              ("scb_form", _SCB_FORMS), ("sweep", _SWEEPS)):
            value = getattr(self, name)
            if value is not None and value not in allowed:
                raise ValueError(f"SN.{name} must be one of {allowed} or None, got {value!r}")

    def engine_options(self) -> dict:
        """The engine's constructor keywords of the fields that are set, the quadrature
        and ``scattering_order`` left out."""
        return {key: getattr(self, field) for field, key in (
            ("scheme", "scheme"), ("acceleration", "acceleration"), ("outer", "outer_acceleration"),
            ("engine", "engine"), ("scb_form", "scb_form"), ("sweep", "sweep"),
            ("cmfd_coarsening", "cmfd_coarsening")) if getattr(self, field) is not None}


_AXIAL = ("diffusion", "sp3", "sp5", "sdp1", "sdp2")
_AXIAL_DISCRETIZATIONS = ("fd", "nodal")
_AXIAL_DIFFUSION = ("auto", "total", "outscatter", "material")


@dataclass(frozen=True)
class SN2D1D:
    """2D/1D transport settings for ``steady(method="sn-2d1d")``: planar S_N
    in every axial layer, an axial diffusion / SP_N closure, 3-D CMFD
    (:class:`garnet.sn_2d1d.TriSN2D1DSolver` on an extruded TriReactor,
    :class:`garnet.cart_2d1d.CartSN2D1DSolver` on a 3-D Model).

    n_polar, n_azi, scheme, scattering_order, acceleration, engine : the
        planar S_N settings, as in :class:`SN` (Cartesian planes: diamond
        difference, isotropic scattering).
    axial : the axial closure, ``"diffusion"``, ``"sp3"``, ``"sp5"``,
        ``"sdp1"`` or ``"sdp2"`` (the last three need
        ``axial_discretization="nodal"``).
    axial_discretization : ``"fd"`` (two-point finite differences) or
        ``"nodal"`` (the NEM of :mod:`garnet.axial_nodal`).
    axial_diffusion : the axial diffusion coefficient, ``"auto"``,
        ``"total"``, ``"outscatter"`` or ``"material"``.

    scb_form, sweep, cmfd_coarsening : as in :class:`SN` ("auto" is the default block size).
    inner : the within-group solve, ``"auto"``, ``"krylov"``, ``"si"`` or ``"sweep"``.

    ``None`` keeps the solver's default. The limit of the axial diffusion coefficient in
    air is the model's (``axial_diffusion_limit``). Further constructor settings go in
    ``solver_kwargs``.
    """

    n_polar: int = 3
    n_azi: int = 12
    scheme: str | None = None
    scattering_order: int = 0
    acceleration: str | None = None
    engine: str | None = None
    axial: str | None = None
    axial_discretization: str | None = None
    axial_diffusion: str | None = None
    scb_form: str | None = None
    sweep: str | None = None
    cmfd_coarsening: int | str | None = None
    inner: str | None = None

    def __post_init__(self):
        if self.n_polar is None:
            raise ValueError("SN2D1D.n_polar must be a positive integer, got None")
        SN(n_polar=self.n_polar, n_azi=self.n_azi, scheme=self.scheme,
           scattering_order=self.scattering_order, acceleration=self.acceleration,
           engine=self.engine, scb_form=self.scb_form, sweep=self.sweep,
           cmfd_coarsening=self.cmfd_coarsening)          # the planar checks
        for name, allowed in (("axial", _AXIAL),
                              ("axial_discretization", _AXIAL_DISCRETIZATIONS),
                              ("axial_diffusion", _AXIAL_DIFFUSION), ("inner", _PLANE_INNER)):
            value = getattr(self, name)
            if value is not None and value not in allowed:
                raise ValueError(f"SN2D1D.{name} must be one of {allowed} or None, "
                                 f"got {value!r}")

    def solver_options(self) -> dict:
        """The constructor keywords of the 2D/1D solvers (fields that are set)."""
        out = dict(n_polar=self.n_polar, n_azi=self.n_azi)
        for field, key in (("scheme", "scheme"), ("acceleration", "acceleration"),
                           ("engine", "engine"), ("axial", "axial_solver"),
                           ("axial_discretization", "axial_discretization"),
                           ("axial_diffusion", "axial_diffusion"), ("scb_form", "scb_form"),
                           ("sweep", "sweep"), ("cmfd_coarsening", "cmfd_coarsening"),
                           ("inner", "inner")):
            if getattr(self, field) is not None:
                out[key] = getattr(self, field)
        if self.scattering_order:
            out["scattering_order"] = self.scattering_order
        return out


@dataclass(frozen=True, eq=False)
class Detector:
    """A neutron-noise detector for ``noise(..., detectors={name: Detector})``.

    where    : the cells it covers -- a material name, a list of names, or a
               bool array shaped like the grid. A name covers the cells whose
               base material it is (a material that enters only through the
               volume mix covers no cell and is refused).
    response : per-group response cross section (length G, cm^-1), e.g. the
               detector's reaction cross section.

    The reading is ``R = sum over covered cells and groups of response_g *
    delta-phi_g * V_cell`` (complex); its static counterpart uses phi_0.
    """

    where: object
    response: tuple

    def __post_init__(self):
        import numpy as np
        response = np.asarray(self.response, dtype=float)
        if response.ndim != 1 or response.size == 0 or not np.all(np.isfinite(response)):
            raise ValueError("Detector.response must be a finite per-group sequence")
        object.__setattr__(self, "response", tuple(float(r) for r in response))
        where = self.where
        if isinstance(where, str):
            object.__setattr__(self, "where", (where,))
        elif isinstance(where, np.ndarray):
            if where.dtype != bool:
                raise TypeError("Detector.where must be material names or a bool mask")
        elif all(isinstance(n, str) for n in where):
            object.__setattr__(self, "where", tuple(where))
        else:
            raise TypeError("Detector.where must be material names or a bool mask")


def checked_sn(transport):
    """``transport`` as an :class:`SN` (``None``: the defaults)."""
    if transport is None:
        return SN()
    if not isinstance(transport, SN):
        raise TypeError("transport must be a garnet.SN options object, "
                        f"got {type(transport).__name__}")
    return transport


# ------------------------------------------------------------ time stepping
def _set_fields(obj):
    """The fields given (not None), as keyword arguments for the solver."""
    from dataclasses import fields
    return {f.name: getattr(obj, f.name) for f in fields(obj) if getattr(obj, f.name) is not None}


@dataclass(frozen=True)
class AdaptiveBDF:
    """Error-controlled step sizes for the BDF schemes (``scheme`` "bdf1".."bdf6").

    Every field left at ``None`` keeps the controller's default: rtol 1e-3,
    atol 0, min_dt max(1e-12, 1e-4 dt), max_dt max(dt, t_end), safety 1.25,
    floor 1e-6, min_factor 0.2, max_factor 5, max_rejections 20,
    automatic_order False, order_hysteresis 1.05, rejection_strategy "half",
    reject_max_factor 0.5, error_norm "blockwise".
    """

    rtol: float | None = None
    atol: float | None = None
    min_dt: float | None = None
    max_dt: float | None = None
    safety: float | None = None
    floor: float | None = None
    min_factor: float | None = None
    max_factor: float | None = None
    max_rejections: int | None = None
    automatic_order: bool | None = None
    order_hysteresis: float | None = None
    rejection_strategy: str | None = None
    reject_max_factor: float | None = None
    error_norm: str | None = None


@dataclass(frozen=True)
class AdaptiveFTM:
    """Error-controlled step sizes for the exponential schemes ("ftm2",
    "ftm-bdf2"). ``None`` keeps the controller's default (as AdaptiveBDF,
    except max_factor 1.2 and rejection_strategy "error"; estimator
    "step-doubling", "history" or "history-audit")."""

    rtol: float | None = None
    atol: float | None = None
    min_dt: float | None = None
    max_dt: float | None = None
    safety: float | None = None
    floor: float | None = None
    min_factor: float | None = None
    max_factor: float | None = None
    max_rejections: int | None = None
    rejection_strategy: str | None = None
    reject_max_factor: float | None = None
    output_rtol: float | None = None
    output_atol: float | None = None
    estimator: str | None = None


@dataclass(frozen=True)
class FTM:
    """Frequency-transform settings of the exponential schemes ("ftm", "ftm2",
    "ftm-bdf2"); ``None`` keeps the scheme's default. ``startup_be_steps`` and
    ``precursor_production`` apply to "ftm2"."""

    frequency: float | None = None
    max_exponent: float | None = None
    frequency_iterations: int | None = None
    frequency_tolerance: float | None = None
    frequency_relaxation: float | None = None
    startup_be_steps: int | None = None
    precursor_production: str | None = None


@dataclass(frozen=True)
class QuasiStatic:
    """Quasi-static marching, a property of the march
    (``TimeControl(quasistatic=QuasiStatic(...))``): point kinetics on the
    fine step ``dt``, the flux shape updated every ``shape_dt``.

    shape_dt : the shape interval; ``None`` is the driver's default
               (``4 * dt`` for ``transient()``, 2.0 s, a thermal time scale,
               for ``coupled_transient()``).
    method   : "iqs" (predictor-corrector improved quasi-static: a
               time-dependent shape march, whose scheme is ``TimeControl``'s,
               backward Euler or BDF) or "adiabatic" (instantaneous eigen
               shapes).
    """

    shape_dt: float | None = None
    method: str = "iqs"

    def __post_init__(self):
        if self.method not in ("iqs", "adiabatic"):
            raise ValueError(f"QuasiStatic.method must be 'iqs' or 'adiabatic', got "
                             f"{self.method!r}")
        if self.shape_dt is not None and not (float(self.shape_dt) > 0.0
                                              and float(self.shape_dt) < float("inf")):
            raise ValueError("QuasiStatic.shape_dt must be finite and positive")


@dataclass(frozen=True)
class TimeControl:
    """Time integration of ``transient(time=TimeControl(...))``.

    scheme   : "backward-euler" (default), "bdf1".."bdf6", "crank-nicolson",
               "theta" (with ``weight``), "ftm", "ftm2", "ftm-bdf2"; ``None``
               means backward Euler, or bdf1 / ftm-bdf2 under an adaptive
               controller.
    weight   : theta-method weight (``scheme="theta"`` or "backward-euler").
    startup  : BDF start-up, "uniform" (default) or "graded" (BDF3/BDF4).
    adaptive : :class:`AdaptiveBDF` or :class:`AdaptiveFTM` for error-
               controlled steps (``dt`` is then the first step).
    ftm      : :class:`FTM` frequency-transform settings.
    quasistatic : :class:`QuasiStatic` marches quasi-statically (the scheme
               and startup then set the IQS shape corrector's march).
    """

    scheme: str | None = None
    weight: float | None = None
    startup: str | None = None
    adaptive: AdaptiveBDF | AdaptiveFTM | None = None
    ftm: FTM | None = None
    quasistatic: QuasiStatic | None = None

    def __post_init__(self):
        if self.scheme is not None and not isinstance(self.scheme, str):
            raise TypeError("TimeControl.scheme must be a string")
        if self.adaptive is not None and not isinstance(self.adaptive, (AdaptiveBDF, AdaptiveFTM)):
            raise TypeError("TimeControl.adaptive must be AdaptiveBDF or AdaptiveFTM, got "
                            f"{type(self.adaptive).__name__}")
        if self.ftm is not None and not isinstance(self.ftm, FTM):
            raise TypeError(f"TimeControl.ftm must be an FTM, got {type(self.ftm).__name__}")
        if self.quasistatic is not None and not isinstance(self.quasistatic, QuasiStatic):
            raise TypeError("TimeControl.quasistatic must be a QuasiStatic, got "
                            f"{type(self.quasistatic).__name__}")

    @classmethod
    def from_solve_options(cls, options):
        """The inverse of :meth:`solve_options`: a TimeControl from the loose
        solver keywords (those of them present in ``options``)."""
        adaptive = None
        if options.get("adaptive_bdf") is not None:
            adaptive = AdaptiveBDF(**options["adaptive_bdf"])
        elif options.get("adaptive_ftm") is not None:
            adaptive = AdaptiveFTM(**options["adaptive_ftm"])
        return cls(scheme=options.get("time_scheme"), weight=options.get("time_weight"),
                   startup=options.get("bdf_startup"), adaptive=adaptive,
                   ftm=None if options.get("ftm_kwargs") is None else FTM(**options["ftm_kwargs"]))

    def solve_options(self):
        """The transient solver's keyword arguments for these settings."""
        out = {}
        if self.scheme is not None:
            out["time_scheme"] = self.scheme
        if self.weight is not None:
            out["time_weight"] = self.weight
        if self.startup is not None:
            out["bdf_startup"] = self.startup
        if isinstance(self.adaptive, AdaptiveBDF):
            out["adaptive_bdf"] = _set_fields(self.adaptive)
        elif isinstance(self.adaptive, AdaptiveFTM):
            out["adaptive_ftm"] = _set_fields(self.adaptive)
        if self.ftm is not None:
            out["ftm_kwargs"] = _set_fields(self.ftm)
        return out


LOOSE_TIME_KEYWORDS = ("time_scheme", "time_weight", "bdf_startup", "adaptive_bdf",
                       "adaptive_ftm", "ftm_kwargs")
