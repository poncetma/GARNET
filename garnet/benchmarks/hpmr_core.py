"""The HP-MR core from one function, with the choices as arguments.

    from garnet.benchmarks import hpmr_core

    core = hpmr_core(6, layers=20, drums=0.0)             # 3-D, homogenized assemblies
    core.steady("sn-2d1d").k_eff

:func:`hpmr_core` returns a model. :func:`hpmr_problem` takes the same arguments and
returns its parts (grid or mesh, materials, maps, volume mixes, limits), for a
solver built by hand and for :mod:`garnet.equivalence`; ``core.problem`` is that
object of a model. The former builders (``build_hpmr2d``, ``build_hpmr3d``, their
``_pins`` variants, ``hpmr_locally_refined_problem``, ``hpmr_locally_refined_mesh``,
``hpmr_conforming_problem``) are deprecated names of the parts behind it.
"""

from __future__ import annotations

import numpy as np

from .hpmr import (DEFAULT_GEOMETRY, HPMR_KINETICS, _conforming_problem, _stacked_pins, _extruded_mesh_problem,
                   _extruded_problem, _is_published, _local_problem, _materials_3d, _plane_problem)
from .hpmr_core_pins import _extruded_pins, _plane_pins

DATA = ("endfb8", "placeholder")
MESHES = ("uniform", "local", "conforming")
_PIN_OPTIONS = ("pin_materials", "core_materials", "mixing", "transport_correction", "absorption")
_PIN_MESH_OPTIONS = ("pin_sectors", "pin_rings")       # with pins on the conforming mesh
_MESH_OPTIONS = {"uniform": (), "local": ("levels", "band_margin"),
                 "conforming": ("sectors", "absorber_rings", "gap_rings", "size", "blend",
                                "corrected")}


def _kinetics(materials):
    """Of the data's group structure: the placeholder's one family for two groups, the
    library's six for eleven, None for any other."""
    from .hpmr_thermal import hpmr_kinetics_11g
    groups = next(m.n_groups for m in materials if m is not None)
    return HPMR_KINETICS if groups == 2 else hpmr_kinetics_11g() if groups == 11 else None


def hpmr_problem(refine=4, layers=None, drums=0.0, *, data="endfb8", pins=False,
                 mesh="uniform", absorber=None, geometry=DEFAULT_GEOMETRY, central=None, **options):
    """The parts of the HP-MR core of :func:`hpmr_core`, whose arguments these are.

    Returns a :class:`~garnet.benchmarks.hpmr.HpmrProblem`, or with ``mesh="local"`` or
    ``"conforming"`` a :class:`~garnet.benchmarks.hpmr.HpmrMeshProblem`. Its ``to_model()``
    is the model. A solver built from the parts of a 3-D core needs
    ``axial_diffusion_limit=problem.axial_diffusion_limit`` besides the maps, and a diffusion,
    SP_N or SDP_N solver ``cavity=problem.cavity``: without it, the solver meshes the central cell
    as ``central="air"`` does.
    """
    if central is None:
        central = "streaming" if layers is not None and _is_published(geometry) else "air"
    if central not in ("air", "streaming"):
        raise ValueError(f'central must be "air" or "streaming", got {central!r}')
    if central == "streaming" and layers is None:
        raise ValueError('central="streaming" needs layers')
    if np.ndim(layers) and mesh == "uniform":
        raise ValueError('layer heights need mesh="conforming" or "local": the uniform grid has equal layers')
    problem = _problem(refine, layers, drums, data=data, pins=pins, mesh=mesh, absorber=absorber,
                       geometry=geometry, **options)
    if central == "streaming":
        from .hpmr import hpmr_cavity
        problem.cavity = hpmr_cavity(problem)
    return problem


def _problem(refine, layers, drums, *, data, pins, mesh, absorber, geometry, same_mesh=None, **options):
    """:func:`hpmr_problem`; ``same_mesh``: the mesh object of the same core at other angles."""
    if mesh not in MESHES:
        raise ValueError(f"mesh must be one of {MESHES}, got {mesh!r}")
    named = isinstance(data, str)
    if named and data not in DATA:
        raise ValueError(f"data must be one of {DATA} or a list of materials, got {data!r}")
    _is_published(geometry)                                # refuses an unknown name
    allowed = (_PIN_OPTIONS if pins else ()) + _MESH_OPTIONS[mesh] + (
        _PIN_MESH_OPTIONS if pins and mesh == "conforming" else ())
    unknown = sorted(set(options) - set(allowed))
    if unknown:
        raise TypeError(f"hpmr_core(pins={pins}, mesh={mesh!r}) takes no {', '.join(unknown)}; "
                        f"it takes {', '.join(allowed) or 'no further options'}")
    if mesh == "local" and pins:
        raise ValueError('mesh="local" has homogenized assemblies: pins needs "uniform" or '
                         '"conforming"')
    # every pin-resolved core and the conforming mesh have the exact arc
    kinds = (("polar",) if pins or mesh == "conforming" else
             ("polar", "centroid") if mesh == "local" else ("polar", "raster", "smeared"))
    absorber = "polar" if absorber is None else absorber
    if absorber not in kinds:
        raise ValueError(f"absorber must be one of {kinds} here, got {absorber!r}")

    pin_options = {k: v for k, v in options.items() if k in _PIN_OPTIONS}
    mesh_options = {k: v for k, v in options.items() if k not in _PIN_OPTIONS + _PIN_MESH_OPTIONS}
    sectors, rings = options.get("pin_sectors"), options.get("pin_rings", (1, 1))
    if sectors is None and "pin_rings" in options:
        raise ValueError("pin_rings needs pin_sectors")
    layout = None
    if pins:
        if not named:
            raise ValueError("data names the library of a pin-resolved core; give lists as "
                             "core_materials and pin_materials")
        pin_options["data"] = {"endfb8": "g11"}.get(data, data)
        on_mesh = mesh == "conforming" and layers is not None
        build = _plane_pins if layers is None or on_mesh else _extruded_pins
        size = {} if layers is None or on_mesh else dict(nz=layers)
        problem, layout = build(refine=refine, drum_angle_deg=drums, geometry=geometry, **size,
                                **pin_options)
        if on_mesh:
            stacked = _extruded_pins(refine=refine, nz=10, drum_angle_deg=drums, geometry=geometry, **pin_options)[0]
            problem = _stacked_pins(problem, stacked, layers, geometry, same_mesh, mesh_options,
                                    None if sectors is None else (layout, sectors, *rings))
        elif mesh == "conforming":
            problem = _conforming_problem(core=problem, geometry=geometry, **mesh_options,
                                          pin_mesh=None if sectors is None else (layout, sectors, *rings))
            if same_mesh is not None:
                problem.mesh = same_mesh
    else:
        if not named:
            materials = list(data)
        elif data == "placeholder":
            materials = None                               # the builders' own default
        else:
            from .hpmr_thermal import hpmr_endfb8_builtin
            materials = hpmr_endfb8_builtin(three_d=layers is not None, geometry=geometry)
        common = dict(refine=refine, drum_angle_deg=drums, materials=materials, geometry=geometry)
        if mesh != "uniform" and layers is not None:
            common["materials"] = _materials_3d(materials, geometry)
        if mesh == "local":
            problem = _local_problem(absorber=absorber, **common, **mesh_options)
        elif mesh == "conforming":
            problem = _conforming_problem(**common, **mesh_options)
        elif layers is None:
            problem = _plane_problem(absorber=absorber, **common)
        else:
            problem = _extruded_problem(nz=layers, absorber=absorber, **common)
        if mesh != "uniform" and layers is not None:
            problem = _extruded_mesh_problem(problem, layers, common["materials"], geometry, same_mesh)
        elif same_mesh is not None:
            problem.mesh = same_mesh
    problem.kinetics, problem.pins = _kinetics(problem.materials), layout
    if mesh != "uniform":
        problem.geometry = geometry
        problem.rebuild = lambda angles, same: _problem(
            refine, layers, angles, data=data, pins=pins, mesh=mesh, absorber=absorber,
            geometry=geometry, same_mesh=same, **options)
    return problem


def hpmr_core(refine=4, layers=None, drums=0.0, *, data="endfb8", pins=False, mesh="uniform",
              absorber=None, geometry=DEFAULT_GEOMETRY, central=None, **options):
    """The HP-MR core as a model: ``core.steady("sn")``, ``core.transient(...)``.

    refine : 6 ``refine``**2 triangles per hexagon, whose side is 15.4 cm / ``refine``. At least 12
        in the drums for worths and transients that turn them.
    layers : None for the 2-D core; else that many equal layers over the 200 cm height,
        a multiple of 10 (20 cm reflectors above and below 160 cm of fuel). On a mesh ("local",
        "conforming") also the heights of the layer boundaries, 0 to 200 cm with 20 and 180 among
        them: layers of 1 cm at the fuel's ends, growing to 10 cm, give diffusion the axial power of
        160 equal layers with 36.
    drums : the angle of the absorber arcs in degrees, one or twelve: 0 towards the
        core centre (inserted), 180 away from it.
    data : "endfb8" (the 11-group library, homogenized assemblies prepared for
        diffusion), "placeholder" (two groups, plausible numbers for tests), or
        a list of materials ordered as ``MATERIAL_NAMES`` (3-D: ``MATERIAL_NAMES_3D``).
        The kinetics follow the number of groups.
    pins : True resolves the pins. The library's materials then keep the true total
        and the scattering moments, for S_N with ``scattering_order``; diffusion and
        SP_N need ``transport_correction="outscatter"``. Further options:
        ``pin_materials``, ``core_materials``, ``mixing``, ``absorption``.
    mesh : "uniform"; "local", the band that the arcs sweep split ``levels`` times
        (``band_margin``); "conforming", drum hexagons meshed along the arc
        (``sectors``, ``absorber_rings``, ``gap_rings``, ``size``), at any drum angle, with the
        materials of :func:`garnet.drum_mesh.correct_absorber` (``corrected=False``: plain ones).
        For drum worths and small rotations. With ``layers`` both are extruded.
        With ``pins``, ``pin_sectors`` (6, 12, 24) also meshes the fuel hexagons along their pins and heat pipes, with
        ``pin_rings`` = (rings inside a pin's first circle, rings between its last and its cell's edge), default
        (1, 1) (:mod:`garnet.pin_mesh`); ``refine`` is then that of the reflector alone.
    absorber : "polar" (default), the arc's exact area in every cell. "raster"
        (uniform) and "centroid" (local) paint whole cells, which loses worth and moves in
        steps; "smeared" (uniform) mixes the arc into the whole hexagon.
    geometry : "published" (default) or "former", the core until 30 December 2026.
    central : the empty central cell of a 3-D published core, on any ``mesh``, in diffusion, SP_N and
        SDP_N. "streaming" (the default there since 1 January 2027) leaves it out and lets its walls
        exchange neutrons by free flight (:mod:`garnet.cavity`), about as accurate in diffusion against
        S_N as meshed air and with about a quarter of the inner iterations. "air", the former default,
        meshes it with the axial limit below; k of diffusion is then 170 to 260 pcm lower at refine 8.
        S_N and 2D/1D mesh the cell either way.

    A 3-D published core has the axial diffusion limits of its air
    (:func:`~garnet.benchmarks.hpmr.hpmr_axial_diffusion_limit`), which diffusion, SP_N, SDP_N and 2D/1D
    take by themselves. ``core.problem`` holds the parts, ``core.pins`` the pin layout or None.
    """
    problem = hpmr_problem(refine, layers, drums, data=data, pins=pins, mesh=mesh,
                           absorber=absorber, geometry=geometry, central=central, **options)
    core = problem.to_model()
    core.problem, core.pins = problem, problem.pins
    return core


__all__ = ["hpmr_core", "hpmr_problem"]
