"""One declarative registry of what each model class runs with each method.

Every model-API capability is a cell ``(model kind, method, feature)`` with a
status:

``"yes"``
    the combination runs (a tiny case of it runs in
    ``tests/verification/test_capability_matrix.py``);
``"no"``
    the code refuses it: the refusal goes through :func:`require` (or
    :func:`refuse`), which raises :class:`Unsupported` with the cell's
    ``reason`` and, where relevant, its ``docs`` reference. ``raises`` is
    the exception class the matrix test expects: ``("NotImplementedError",)``
    (:class:`Unsupported` is one) for every cell routed through the
    registry, which then also checks the reason in the message;
``"partial"``
    a restricted form runs (``reason`` says what is missing); the matrix test
    runs the supported form.

The registry follows the code as it is after the 2026-12-15 review's fix
waves 1-3 (not the docs): every status was established by a CPU run of the
probe of ``tests/verification/_capability_cases.py`` (the review's
``capability_sweep.py --quick`` cases on the current tree agree, see
``EVIDENCE``). GPU cells (feature ``"gpu"``) record what the code claims and
the pre-fix GH200 sweep of 2026-12-15; they are marked ``gpu_pending`` for the
GPU run after 2026-12-26.

Model kinds (:func:`model_kind` maps an instance):

``Model-2d``          a 1-D or 2-D Cartesian :class:`~garnet.model.Model`
``Model-3d``          a 3-D Cartesian :class:`~garnet.model.Model`
``CylindricalModel``  r-z :class:`~garnet.model.CylindricalModel`
``TriReactor-2d``     a 2-D :class:`~garnet.model.TriReactor` (or the
                      :class:`~garnet.model.HexLattice` building it)
``TriReactor-3d``     an extruded (prism) TriReactor / HexLattice
``MeshModel``         :class:`~garnet.model.MeshModel`

Rules are written in ``RULES``, most specific first; the first rule that
matches a cell sets it, and a cell no rule matches is ``"yes"``. ``REGISTRY``
is the expanded table, ``{(kind, method, feature): Capability}``.

Use::

    from garnet.capabilities import capability, require
    capability(model, "sp3", "per_material_kinetics").status   # "no"
    require(model, "sp3", "per_material_kinetics")             # raises Unsupported

A refusal site of the package calls ``require(model, method, feature)`` (a
gate that passes "yes" and "partial" cells) or ``refuse(model, method,
feature)`` (a gate that always refuses); ``model`` is a model instance, a
kind name or, in the solver layer, the solver's grid (:func:`model_kind`).
Refusals that map to no cell (option combinations such as precursor drift
with a time scheme, engine internals) raise :class:`Unsupported` with their
own message, so a caller catches every refusal with one class.

``markdown_tables()`` renders the docs tables
(``tools/capability_tables.py`` writes ``docs/_generated/capabilities.md``).
"""

from __future__ import annotations

from dataclasses import dataclass, field

__all__ = ["Capability", "Feature", "FEATURES", "METHODS", "MODEL_KINDS", "REGISTRY",
           "RULES", "STATUSES", "Unsupported", "capability", "require", "refuse",
           "model_kind", "cells", "markdown_tables"]


class Unsupported(NotImplementedError, ValueError, TypeError):
    """A combination the code does not run (a registry "no" cell, or an
    option combination outside the registry).

    The meaning is :class:`NotImplementedError`. The extra bases
    (:class:`ValueError`, :class:`TypeError`) are for compatibility only:
    several refusals raised ValueError or TypeError before they went through
    the registry (Wave 4, 2026-12-16), and ``except ValueError`` /
    ``pytest.raises(TypeError)`` callers keep catching them. ``cell`` is the
    registry cell (:class:`Capability`) for a cell refusal, None otherwise.
    """

    def __init__(self, message, cell=None):
        super().__init__(message)
        self.cell = cell

STATUSES = ("yes", "no", "partial")

MODEL_KINDS = ("Model-2d", "Model-3d", "CylindricalModel", "TriReactor-2d", "TriReactor-3d",
               "MeshModel")

SPN = ("sp1", "sp3", "sp5", "sp7")
SDPN = ("sdp1", "sdp2", "sdp3")
SPN_ALL = SPN + SDPN
METHODS = ("diffusion",) + SPN_ALL + ("sn", "sn-2d1d", "hybrid-sn")
TRANSPORT = SPN_ALL + ("sn", "sn-2d1d")         # the non-diffusion transient methods
NOT_DIFFUSION = SPN_ALL + ("sn", "sn-2d1d", "hybrid-sn")

# Docs anchors the reasons point to (the docs wave rewrites them from here).
_TI = "docs/time_integration.md#methods-and-capabilities"
_TM = "docs/model_api.md#transient-methods-and-mesh-kinetics"
_SN = "docs/model_api.md#transport-methods-s_n-and-hybrid-s_ndiffusion"
_2D1D = "docs/model_api.md#2d1d-transport-methodsn-2d1d"
_AN = "docs/model_api.md#analysis-on-results-and-models"
_MESH = "docs/model_api.md#meshmodel--unstructured"
_COUPLING = "docs/coupling.md"
_DRIFT = "docs/precursor_drift.md"
_HOSTS = "docs/model_api.md#coupling-hosts-steppers-precice-moose"


@dataclass(frozen=True)
class Feature:
    """A registry feature: its table group, a short title, what its probe runs."""
    group: str
    title: str
    probe: str


FEATURES = {
    # steady and geometry
    "steady": Feature("steady", "k-eigenvalue solve", "steady(method)"),
    "adjoint": Feature("steady", "adjoint (importance) solve", "steady(method, adjoint=True)"),
    "per_face_boundaries": Feature(
        "steady", "a different law per face",
        "Cartesian: x, y (z) reflective/vacuum; r-z and prisms: z faces; TriReactor 2-D, "
        "MeshModel: an in-plane (bottom, top)-style pair"),
    "cavity": Feature("steady", "an empty channel by free flight between its walls (`set_cavity`)",
                      "set_cavity on the central hexagon, steady(method)"),
    "volume_mix": Feature("steady", "volume mix (drum arcs, blended cells)",
                          "steady on Model.from_grid(mix_material=...), a HexLattice drum, "
                          "a drum-band mesh"),
    "volume_mix_transient": Feature("transient", "transient on a volume-mixed model",
                                    "drum rotation (state_at) on a drum lattice, a material "
                                    "step elsewhere"),
    "anisotropic_scattering": Feature("steady", "anisotropic scattering (SN.scattering_order)",
                                      "steady(transport=SN(scattering_order=1)) on P1 data"),
    "anisotropic_transient": Feature("transient", "anisotropic scattering in transients",
                                     "null transient with SN(scattering_order=1)"),
    # transient() and its time control
    "transient": Feature("transient", "transient(): fixed backward Euler",
                         "null transient, k0 = steady k, P = 1"),
    "scheme_be": Feature("time", "backward Euler", "TimeControl() with a material step"),
    "scheme_bdf": Feature("time", "BDF2-BDF6", "TimeControl(scheme='bdf2'), 'bdf6'"),
    "scheme_cn": Feature("time", "Crank-Nicolson", "TimeControl(scheme='crank-nicolson')"),
    "scheme_theta": Feature("time", "theta-method", "TimeControl(scheme='theta', weight=0.7)"),
    "scheme_ftm": Feature("time", "FTM schemes", "TimeControl(scheme='ftm-bdf2')"),
    "width_list": Feature("time", "explicit list of step widths",
                          "dt=[...] under BDF2 and Crank-Nicolson"),
    "graded_start": Feature("time", "graded BDF3/BDF4 start",
                            "TimeControl(scheme='bdf3', startup='graded')"),
    "events": Feature("time", "event_times (exact step end, history restart)",
                      "an off-grid event, BDF2"),
    "events_graded": Feature("time", "graded start after each event",
                             "event_times with startup='graded'"),
    "adaptive_bdf": Feature("time", "adaptive BDF, automatic order",
                            "AdaptiveBDF(automatic_order=True)"),
    "adaptive_events": Feature("time", "adaptive BDF with events", "AdaptiveBDF + event_times"),
    "adaptive_ftm": Feature("time", "adaptive FTM", "TimeControl(adaptive=AdaptiveFTM())"),
    "graded_adaptive": Feature("time", "graded start under adaptive control",
                               "AdaptiveBDF with startup='graded'"),
    "on_step": Feature("transient", "on_step: after each step, private copies, no t = 0 call",
                       "a callback zeroing the flux it gets"),
    "initial_steady": Feature("transient", "initial_steady reused",
                              "transient(initial_steady=steady(method, keep_solver=True))"),
    "per_material_kinetics": Feature("transient", "per-material kinetics",
                                     "set_kinetics with per-material rows"),
    "chi_per_family": Feature("transient", "a delayed spectrum per family",
                              "Kinetics(chi_delayed=(families, groups))"),
    "precursor_flow": Feature("transient", "precursor drift (moving fuel; cell or face "
                              "velocity input)",
                              "solver_kwargs=dict(precursor_flow=PrecursorFlow(...))"),
    "state_at": Feature("transient", "state_at (cached models)", "state_at=lambda t: model"),
    # stepper()
    "stepper": Feature("stepper", "stepper(): fixed steps", "4 BDF2 steps equal transient()"),
    "stepper_widths": Feature("stepper", "host width changes",
                              "advance() with changing widths, BDF2 and Crank-Nicolson"),
    "stepper_adaptive": Feature("stepper", "adaptive BDF windows", "advance(window)"),
    "stepper_adaptive_ftm": Feature("stepper", "adaptive FTM windows", "advance(window)"),
    "stepper_restart": Feature("stepper", "restart() at a discontinuity", "order 1 after it"),
    "checkpoint": Feature("stepper", "checkpoints (state_to_bytes round trip)",
                          "restored march bit-identical"),
    "stepper_graded": Feature("stepper", "graded start in a stepper",
                              "stepper(time=TimeControl(startup='graded'))"),
    # quasi-static
    "quasistatic": Feature("quasistatic", "quasi-static IQS (neutron only)",
                           "TimeControl(quasistatic=QuasiStatic())"),
    "quasistatic_adiabatic": Feature("quasistatic", "adiabatic quasi-static",
                                     "QuasiStatic(method='adiabatic')"),
    "quasistatic_scheme": Feature("quasistatic", "BDF corrector march",
                                  "TimeControl(scheme='bdf2', quasistatic=...)"),
    "quasistatic_initial_steady": Feature("quasistatic", "quasi-static initial_steady",
                                          "initial_steady=steady(method)"),
    "quasistatic_events": Feature("quasistatic", "quasi-static event_times", "event_times=[...]"),
    "quasistatic_width_list": Feature("quasistatic", "quasi-static width list", "dt=[...]"),
    # coupled (thermal)
    "coupled_steady": Feature("coupled", "coupled_steady (thermal feedback)",
                              "configure_thermal + coupled_steady"),
    "coupled_transient": Feature("coupled", "coupled_transient (full)",
                                 "configure_thermal + coupled_transient"),
    "coupled_quasistatic": Feature("coupled", "coupled_transient (quasi-static)",
                                   "time=TimeControl(quasistatic=QuasiStatic())"),
    # analysis
    "effective_kinetics": Feature("analysis", "effective kinetics (beta_eff, Lambda)",
                                  "result.effective_kinetics(adjoint)"),
    "reactivity_worth": Feature("analysis", "first-order reactivity worth",
                                "model.reactivity_worth(perturbed)"),
    "sph": Feature("analysis", "SPH (coarse model solved by the method)",
                   "coarse.sph(reference, regions, method=method)"),
    "sph_df": Feature("analysis", "SPH-DF (boundary factors)",
                      "coarse.sph(..., boundary_regions=[...])"),
    "noise": Feature("analysis", "frequency-domain noise (not a core solver)", "model.noise(omega, source, "
                     "angular=method)"),
    # device
    "gpu": Feature("device", "GPU (device='gpu'): steady and a null transient",
                   "GARNET_TEST_DEVICE=gpu"),
}

FEATURE_GROUPS = ("steady", "transient", "time", "stepper", "quasistatic", "coupled",
                  "analysis", "device")


@dataclass(frozen=True)
class Capability:
    """One registry cell."""
    model: str
    method: str
    feature: str
    status: str
    reason: str = ""
    docs: str = ""
    #: the exception class(es) a "no" cell raises: ("NotImplementedError",)
    #: when it goes through require() (Unsupported, the reason in the message)
    raises: tuple = ()
    #: a GPU cell to confirm on the GH200 run after 2026-12-26
    gpu_pending: bool = False

    @property
    def supported(self):
        return self.status != "no"


@dataclass(frozen=True)
class Rule:
    """Cells ``models x methods x features`` (``"*"``: all) get ``status``."""
    models: tuple
    methods: tuple
    features: tuple
    status: str
    reason: str = ""
    docs: str = ""
    raises: tuple = ("NotImplementedError",)
    gpu_pending: bool = False

    def matches(self, model, method, feature):
        return ((self.models == "*" or model in self.models)
                and (self.methods == "*" or method in self.methods)
                and (self.features == "*" or feature in self.features))


def _t(x):
    return x if x == "*" else ((x,) if isinstance(x, str) else tuple(x))


def _no(models, methods, features, reason, docs="", raises="NotImplementedError"):
    return Rule(_t(models), _t(methods), _t(features), "no", reason, docs, _t(raises))


def _partial(models, methods, features, reason, docs=""):
    return Rule(_t(models), _t(methods), _t(features), "partial", reason, docs, ())


def _yes(models, methods, features, reason="", docs=""):
    return Rule(_t(models), _t(methods), _t(features), "yes", reason, docs, ())


def _features(*groups, but=()):
    return tuple(f for f, spec in FEATURES.items() if spec.group in groups and f not in but)


ALL = tuple(FEATURES)
#: every feature of a transient march (transient, time control, steppers, quasi-static)
MARCH = _features("transient", "time", "stepper", "quasistatic")
STEADY = ("steady", "adjoint", "per_face_boundaries", "volume_mix", "anisotropic_scattering")
ANALYSIS = _features("analysis")
COUPLED = _features("coupled")

#: features whose probe solves steady(method) first: on a model where the
#: method does not run, the steady refusal comes before any other gate
STEADY_FIRST = ("steady", "adjoint", "volume_mix", "anisotropic_scattering", "initial_steady",
                "quasistatic_initial_steady", "effective_kinetics", "reactivity_worth", "gpu")
#: every feature that goes through transient()/stepper() (their method gate
#: comes first); STEADY_FIRST features excepted
TRANSIENT_GATED = tuple(f for f in MARCH if f not in STEADY_FIRST)

_CAVITY = ("set_cavity needs an extruded core, a 3-D (prism) TriReactor or a MeshModel of equal "
           "layers: free flight between the walls of an empty channel is an option of "
           "diffusion, SP_N and SDP_N there")
_MESH_NO_HYBRID = "hybrid S_N is not available on unstructured meshes (method='sn' is)"
_MESH_2D1D = ("2D/1D on unstructured meshes needs a 3-D mesh of whole layers, has isotropic "
              "scattering, and its transient takes finite-difference axial diffusion only")
_MESH_SN = ("S_N on unstructured meshes (2-D, or 3-D in whole layers) has isotropic scattering: "
            "steady (forward and adjoint) and transient, no effective kinetics")
_HYBRID_STEADY = ("hybrid-sn is steady only: no transient, stepper or quasi-static march "
                  "(transient methods: diffusion, sp1-sp7, sdp1-sdp3, sn, sn-2d1d)")
_RZ_SN = "S_N is not available on r-z (CylindricalModel) grids"
_2D1D_GEOMETRY = "method='sn-2d1d' needs a 3-D Cartesian Model or an extruded TriReactor"
_CART_SN_3D = "Cartesian S_N is 2-D; a 3-D Model takes method='sn-2d1d' (2D/1D transport)"
_TRI_HYBRID_3D = "the triangular hybrid S_N/diffusion solver is 2-D"
_COUPLED = ("thermal coupling (configure_thermal, coupled_steady, coupled_transient, full or "
            "quasi-static) is diffusion only: method='diffusion'")
_FTM = ("the FTM schemes and adaptive FTM run for diffusion and SP_N/SDP_N, not for S_N or "
        "2D/1D")
_QS_2D1D = "quasi-static shapes are not available for sn-2d1d (diffusion, sp1-sp7, sdp1-sdp3, sn)"
_ISOTROPIC_DATA = ("transport= applies to the S_N methods (its SN settings, scattering_order "
                   "among them); diffusion and SP_N/SDP_N take transport-corrected isotropic "
                   "data")
_SPH_DIFFUSION = (
    "SPH corrects a diffusion coarse model (method='diffusion'): the corrected materials "
    "scale D and Sigma_t by mu, the transform of the diffusion equation (an SP_N odd-parity "
    "equation needs Sigma_t / mu, IGE-335 Eq. 3.46; S_N has no D); the flux-volume "
    "normalization is a gauge only under that transform; the SPH-DF boundary factors "
    "multiply the diffusion Marshak term; and sph_kinetics' v / mu is the diffusion time "
    "derivative")
_TRI_EDGE = ("a TriReactor's in-plane boundary is one core-edge law (mask_bc, or a periodic "
             "lattice); per-face laws exist only on the z faces of prisms")

RULES = [
    # ---- set_cavity: before any solve --------------------------------------------
    _no(tuple(k for k in MODEL_KINDS if k not in ("TriReactor-3d", "MeshModel")), "*", "cavity",
        _CAVITY,
        "docs/model_api.md#an-empty-channel-set_cavity"),
    _partial("MeshModel", ("diffusion",) + SPN_ALL, "cavity",
             "an extruded 3-D mesh of equal layers, orthogonal at the channel's wall; steady (also "
             "adjoint) and transient", "docs/model_api.md#an-empty-channel-set_cavity"),
    _partial(("TriReactor-3d", "MeshModel"), ("sn", "sn-2d1d"), "cavity",
             "set_cavity acts in diffusion, SP_N and SDP_N; S_N and 2D/1D mesh the channel",
             "docs/model_api.md#an-empty-channel-set_cavity"),
    # ---- MeshModel: what the class lacks, for every method -------------------
    # (its steady() refuses another method first; stepper, thermal coupling,
    # worth, SPH and noise refuse whatever the method; set_boundary and
    # PrecursorFlow refuse while the case is built, before any solve)
    _no("MeshModel", "hybrid-sn", STEADY_FIRST, _MESH_NO_HYBRID, _MESH),
    _no("MeshModel", "sn-2d1d", "anisotropic_scattering", _MESH_2D1D, _MESH),
    _no("MeshModel", "sn-2d1d", "reactivity_worth", "the 2D/1D solvers have no adjoint", _2D1D),
    _no("MeshModel", "sn", tuple(f for f in STEADY_FIRST
                                 if f not in ("steady", "adjoint", "volume_mix",
                                              "reactivity_worth", "gpu", "initial_steady",
                                              "quasistatic_initial_steady")),
        _MESH_SN,
        _MESH),
    _no("MeshModel", "*", _features("stepper"),
        "MeshModel.stepper() is not available: no coupling-host stepper on unstructured "
        "meshes (MeshModel.transient() marches)", _MESH),
    _no("MeshModel", "*", COUPLED,
        "thermal coupling (configure_thermal, coupled_steady, coupled_transient) is not "
        "available on MeshModel", _MESH),
    _no("MeshModel", "*", ("sph", "sph_df", "noise", "reactivity_worth"),
        "reactivity_worth, sph and noise are not available on MeshModel", _MESH),
    _no("MeshModel", ("diffusion",) + SPN_ALL, "effective_kinetics",
        "MeshModel has no effective kinetics", _AN),
    _no("MeshModel", "*", "per_face_boundaries",
        "MeshModel.set_boundary takes one boundary law, for every face (a mesh made by "
        "Model.refine keeps its model's laws, side by side)", _MESH),
    _no("MeshModel", "*", "precursor_flow",
        "precursor drift needs a Grid or a TriGrid (unstructured meshes: not yet)", _DRIFT),
    # MeshModel.transient(): the method first, then its other refusals
    _no("MeshModel", "hybrid-sn", "*", _MESH_NO_HYBRID, _MESH),
    _no("MeshModel", "sn-2d1d", "anisotropic_transient", _MESH_2D1D, _MESH),
    _no("MeshModel", "sn", "anisotropic_transient", _MESH_SN, _MESH),
    _no("MeshModel", "*", _features("quasistatic"),
        "quasi-static marching is not available on MeshModel", _MESH),
    _no("MeshModel", "*", "state_at",
        "MeshModel.transient takes materials_at or at, not state_at (cached models)", _MESH),
    _no("MeshModel", ("diffusion",) + SPN_ALL, "initial_steady",
        "MeshModel.transient solves its own initial state (initial_steady is not reused "
        "on meshes)", _MESH),
    _no("MeshModel", ("diffusion",) + SPN_ALL, "anisotropic_transient", _ISOTROPIC_DATA, _SN),
    # ---- refused while the case is built (set_boundary) ------------------------
    _no("TriReactor-2d", "*", "per_face_boundaries", _TRI_EDGE,
        "docs/model_api.md#hexlattice--trireactor"),
    # ---- gates before the method/model check ---------------------------------
    _no("*", NOT_DIFFUSION, COUPLED, _COUPLED, _COUPLING),
    _no("*", "sn-2d1d", ("quasistatic", "quasistatic_adiabatic", "quasistatic_scheme",
                         "quasistatic_events", "quasistatic_width_list"), _QS_2D1D, _TM),
    _no("*", ("sn", "sn-2d1d"), ("adaptive_ftm", "stepper_adaptive_ftm"), _FTM, _TI),
    _no("*", "hybrid-sn", TRANSIENT_GATED, _HYBRID_STEADY, _TM),
    _no("*", ("diffusion",) + TRANSPORT, "stepper_graded",
        "a graded start-up sets the step widths, which a stepper's host chooses: it "
        "belongs to transient() (call stepper.restart() at an event)", _HOSTS),
    _no("*", NOT_DIFFUSION, ("sph", "sph_df"), _SPH_DIFFUSION, _AN),
    _no("*", ("sp1",) + SDPN + ("sn", "sn-2d1d", "hybrid-sn"), "noise",
        "noise is solved by diffusion or SP3/SP5/SP7 (angular='diffusion', 'sp3', 'sp5', "
        "'sp7')", _AN),
    # ---- the method does not run on this model --------------------------------
    _no("CylindricalModel", ("sn", "hybrid-sn"), "*", _RZ_SN, _SN),
    _no(("CylindricalModel", "Model-2d"), "sn-2d1d", "*", _2D1D_GEOMETRY, _2D1D),
    _no("Model-3d", ("sn", "hybrid-sn"), "*", _CART_SN_3D, _SN),
    _no("TriReactor-2d", "sn-2d1d", "*", "method='sn-2d1d' needs an extruded (3-D) TriReactor",
        _2D1D),
    _no("TriReactor-3d", "hybrid-sn", "*", _TRI_HYBRID_3D, _SN),
    # ---- boundaries --------------------------------------------------------------
    _no("TriReactor-3d", "sn", "per_face_boundaries",
        "triangular S_N has vacuum or periodic axial faces only (and a vacuum core edge)",
        _SN),
    _partial("TriReactor-3d", "*", "per_face_boundaries",
             "in-plane: one core-edge law (mask_bc); the z faces take a law each"),
    _partial("Model-3d", "sn-2d1d", "per_face_boundaries",
             "2D/1D radial faces are vacuum or reflective, at most one reflective face per "
             "axis (a symmetry half or quarter; no zero-flux or albedo radial law); the axial "
             "faces take a law each", _2D1D),
    _no("Model-2d", "hybrid-sn", "per_face_boundaries",
        "the Cartesian hybrid takes one boundary law for every face", _SN),
    # ---- steady by method --------------------------------------------------------
    _no(("Model-2d",), "sn", ("adjoint", "effective_kinetics", "reactivity_worth"),
        "Cartesian S_N has no adjoint; use a TriReactor", _SN),
    _no("*", "hybrid-sn", ("adjoint", "effective_kinetics", "reactivity_worth"),
        "the hybrid S_N/diffusion solver has no adjoint", _SN),
    _no("*", "sn-2d1d", ("adjoint", "effective_kinetics", "reactivity_worth"),
        "the 2D/1D solvers have no adjoint", _2D1D),
    _no("Model-2d", ("sn", "hybrid-sn"), ("volume_mix",),
        "Cartesian S_N has no volume mixing (mix_material)", _SN),
    _no("Model-2d", "sn", ("volume_mix_transient",),
        "Cartesian S_N has no volume mixing (mix_material)", _SN),
    _no("*", ("diffusion",) + SPN_ALL, ("anisotropic_scattering", "anisotropic_transient"),
        _ISOTROPIC_DATA, _SN),
    _no("Model-2d", ("sn", "hybrid-sn"), ("anisotropic_scattering", "anisotropic_transient"),
        "Cartesian S_N has isotropic scattering only", _SN),
    _no("Model-3d", "sn-2d1d", ("anisotropic_scattering", "anisotropic_transient"),
        "Cartesian 2D/1D planes have isotropic scattering only", _2D1D),
    _no("TriReactor-2d", "hybrid-sn", "anisotropic_scattering",
        "the hybrid solver's S_N region is isotropic", _SN),
    _no("TriReactor-3d", "sn-2d1d", "anisotropic_transient",
        "the 2D/1D transient takes isotropic scattering only", _TM),
    _no(("TriReactor-2d", "TriReactor-3d"), "sn", "anisotropic_transient",
        "anisotropic S_N transients need engine='levels' (the GPU default; "
        "SN(engine='levels') on the CPU): the CPU default 'lu' engine's transient path "
        "is isotropic", _SN),
    # ---- time control ------------------------------------------------------------
    _no("*", "hybrid-sn", ("initial_steady", "quasistatic_initial_steady"), _HYBRID_STEADY,
        _TM),
    _no("*", ("sn", "sn-2d1d"), "scheme_ftm", _FTM, _TI),
    _no("*", "*", "graded_adaptive",
        "a graded start-up (startup='graded') does not combine with adaptive control "
        "(adaptive=AdaptiveBDF(...): the controller chooses the widths)", _TI),
    _no("*", TRANSPORT, "per_material_kinetics",
        "per-material kinetics (velocities, beta per material) are diffusion only", _TI),
    # ---- quasi-static -------------------------------------------------------------
    # (on the 3-D kinds the 2D/1D steady runs; its quasi-static march refuses)
    _no("*", "sn-2d1d", "quasistatic_initial_steady", _QS_2D1D, _TM),
    _no("*", TRANSPORT, "quasistatic_initial_steady",
        "transport quasi-static shapes solve their own initial state", _TM),
    _no("*", "*", "quasistatic_events",
        "event_times is a full-transient setting, not a quasi-static one", _TM),
    _no("*", "*", "quasistatic_width_list",
        "the quasi-static march takes one fixed dt (no list of widths)", _TM),
    # ---- analysis ------------------------------------------------------------------
    _no(("Model-2d", "Model-3d", "CylindricalModel", "TriReactor-3d"), "diffusion", "sph_df",
        "SPH-DF needs a 2-D TriReactor coarse model (the boundary factor law of the "
        "triangular diffusion operator)", _AN),
    _no("*", SPN_ALL, "effective_kinetics",
        "effective kinetics are implemented for diffusion and triangular S_N", _AN),
    _no("*", NOT_DIFFUSION, "reactivity_worth",
        "first-order perturbation theory (reactivity_worth) is implemented for diffusion",
        _AN),
    # what is left of 2D/1D on a mesh: 3-D ones only
    _partial("MeshModel", "sn-2d1d", "*", _MESH_2D1D, _MESH),
    # ---- GPU -------------------------------------------------------------------------
    # (prism S_N transients run on the GPU's 'levels' engine since 2026-12-26)
]

REGISTRY: dict = {}


def _expand():
    table = {}
    for model in MODEL_KINDS:
        for method in METHODS:
            for feature in FEATURES:
                for rule in RULES:
                    if rule.matches(model, method, feature):
                        cell = Capability(model, method, feature, rule.status, rule.reason,
                                          rule.docs, rule.raises if rule.status == "no" else (),
                                          rule.gpu_pending or feature == "gpu")
                        break
                else:
                    cell = Capability(model, method, feature, "yes",
                                      gpu_pending=feature == "gpu")
                table[(model, method, feature)] = cell
    return table


REGISTRY.update(_expand())


# ------------------------------------------------------------------ lookup
def model_kind(model):
    """The registry kind of a model instance (or a kind name, returned as is).

    In the solver layer, which has no model object, the solver's grid stands
    for it: a :class:`~garnet.grid.Grid` is ``"CylindricalModel"`` (r-z),
    ``"Model-3d"`` (nz > 1) or ``"Model-2d"``; a :class:`~garnet.tri.TriGrid`
    ``"TriReactor-3d"`` (prisms) or ``"TriReactor-2d"``; a
    :class:`~garnet.mesh.Mesh` or :class:`~garnet.mesh.MeshGrid`
    ``"MeshModel"``."""
    if isinstance(model, str):
        if model not in MODEL_KINDS:
            raise KeyError(f"unknown model kind {model!r}; kinds: {list(MODEL_KINDS)}")
        return model
    from .model import CylindricalModel, HexLattice, MeshModel, Model, TriReactor
    if isinstance(model, MeshModel):
        return "MeshModel"
    if isinstance(model, CylindricalModel):
        return "CylindricalModel"
    if isinstance(model, Model):
        return "Model-3d" if model.ndim == 3 else "Model-2d"
    if isinstance(model, TriReactor):
        return "TriReactor-3d" if model.is_3d else "TriReactor-2d"
    if isinstance(model, HexLattice):
        return "TriReactor-3d" if getattr(model, "_nz", None) else "TriReactor-2d"
    from .grid import Grid
    from .mesh import Mesh, MeshGrid
    from .tri import TriGrid
    if isinstance(model, (Mesh, MeshGrid)):
        return "MeshModel"
    if isinstance(model, TriGrid):
        return "TriReactor-3d" if len(model.shape) == 4 else "TriReactor-2d"
    if isinstance(model, Grid):
        if model.geometry == "cylindrical":
            return "CylindricalModel"
        return "Model-3d" if model.shape[2] > 1 else "Model-2d"
    raise TypeError(f"{type(model).__name__} is not a model class (or grid) of the registry")


def capability(model, method, feature):
    """The registry cell of ``model`` (an instance or a kind), ``method``, ``feature``."""
    kind = model_kind(model)
    method = method.lower() if isinstance(method, str) else method
    if method not in METHODS:
        raise KeyError(f"unknown method {method!r}; methods: {list(METHODS)}")
    if feature not in FEATURES:
        raise KeyError(f"unknown feature {feature!r}; features: {list(FEATURES)}")
    return REGISTRY[(kind, method, feature)]


def require(model, method, feature):
    """Raise :class:`Unsupported` with the registry's reason (and docs
    reference) when the cell is ``"no"``; return the cell otherwise
    (``"partial"`` passes: the caller checks the restricted part)."""
    cell = capability(model, method, feature)
    if cell.status == "no":
        where = f" (see {cell.docs})" if cell.docs else ""
        raise Unsupported(f"{cell.reason}{where}", cell)
    return cell


def refuse(model, method, feature, *, otherwise=None):
    """A gate that always refuses ``(model, method, feature)``: raise the
    cell's :class:`Unsupported` (:func:`require`). A cell the registry does
    not mark ``"no"`` still refuses, naming the disagreement (a registry
    error). ``otherwise``: the message when ``model`` or ``method`` is
    outside the registry (a solver-layer grid or order the model API does
    not build); without it that is a KeyError/TypeError as for
    :func:`capability`."""
    if otherwise is not None:
        try:
            capability(model, method, feature)
        except (KeyError, TypeError):
            raise Unsupported(otherwise) from None
    cell = require(model, method, feature)
    raise Unsupported(f"the code refuses {cell.model} / {cell.method} / {cell.feature}, which "
                      f"the capability registry marks {cell.status!r} (a registry error: "
                      f"garnet/capabilities.py)", cell)


def cells(status=None, *, model=None, method=None, feature=None, group=None):
    """Registry cells, filtered."""
    out = []
    for cell in REGISTRY.values():
        if ((status is None or cell.status == status)
                and (model is None or cell.model == model)
                and (method is None or cell.method == method)
                and (feature is None or cell.feature == feature)
                and (group is None or FEATURES[cell.feature].group == group)):
            out.append(cell)
    return out


# ------------------------------------------------------------------ tables
_MARK = {"yes": "yes", "no": "no", "partial": "partial"}
#: the method columns of the docs tables (the SP_N/SDP_N orders share a column
#: where they agree)
_COLUMNS = (("diffusion", ("diffusion",)), ("sp1", ("sp1",)), ("sp3-sp7", ("sp3", "sp5", "sp7")),
            ("sdp1-sdp3", SDPN), ("sn", ("sn",)), ("sn-2d1d", ("sn-2d1d",)),
            ("hybrid-sn", ("hybrid-sn",)))


def _column_cells(kind, feature, methods):
    return [REGISTRY[(kind, m, feature)] for m in methods]


def _mark(cs, notes):
    statuses = {c.status for c in cs}
    reasons = {c.reason for c in cs if c.status != "yes"}
    if len(statuses) == 1:
        status = statuses.pop()
    else:
        status = "partial"
        reasons = {"; ".join(f"{c.method}: {c.status}" for c in cs)} | reasons
    text = _MARK[status]
    if status != "yes" and reasons:
        key = " / ".join(sorted(r for r in reasons if r))
        if key:
            if key not in notes:
                notes[key] = len(notes) + 1
            text += f" [{notes[key]}]"
    if any(c.gpu_pending for c in cs):
        text += "*"
    return text


def markdown_tables():
    """The capability tables in markdown: one table per model kind (features
    down, methods across), the reasons as numbered notes."""
    lines = ["<!-- generated by tools/capability_tables.py from garnet/capabilities.py; "
             "do not edit -->", "",
             "# Capability tables", "",
             "Generated from the capability registry (`garnet/capabilities.py`), which "
             "follows the code: a `yes` cell runs in "
             "`tests/verification/test_capability_matrix.py`, a `no` cell is a refusal the "
             "code raises (`garnet.Unsupported`, a NotImplementedError, with the note's "
             "reason as its message). `partial`: a restricted form runs (see the note). `*`: GPU cell, "
             "to confirm on the GPU run after 2026-12-26. Numbers in brackets refer to the "
             "notes under each table.", ""]
    counts = {s: len(cells(s)) for s in STATUSES}
    lines += [f"Registry: {len(REGISTRY)} cells ({counts['yes']} yes, {counts['no']} no, "
              f"{counts['partial']} partial) over {len(MODEL_KINDS)} model kinds, "
              f"{len(METHODS)} methods and {len(FEATURES)} features.", ""]
    for kind in MODEL_KINDS:
        notes = {}
        lines += [f"## {kind}", ""]
        header = "| Feature | " + " | ".join(name for name, _ in _COLUMNS) + " |"
        lines += [header, "|---" * (len(_COLUMNS) + 1) + "|"]
        for group in FEATURE_GROUPS:
            for feature, spec in FEATURES.items():
                if spec.group != group:
                    continue
                row = [_mark(_column_cells(kind, feature, methods), notes)
                       for _, methods in _COLUMNS]
                lines.append(f"| {spec.title} (`{feature}`) | " + " | ".join(row) + " |")
        lines.append("")
        for key, number in notes.items():
            lines.append(f"{number}. {key}")
        lines.append("")
    lines += ["## Features", "", "| Feature | Group | What the matrix test runs |",
              "|---|---|---|"]
    for feature, spec in FEATURES.items():
        lines.append(f"| `{feature}` | {spec.group} | {spec.probe} |")
    lines.append("")
    return "\n".join(lines)
