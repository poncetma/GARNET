"""S_N and hybrid S_N/diffusion behind ``steady(method="sn" | "hybrid-sn")``.

The model classes call these to build the transport solver from their own
arrays. Boundary laws are mapped one to one and never changed: a law the
engine cannot represent raises (maintainer decision 2026-12-07), and so does
any model feature the engine lacks (volume mix, adjoint, a spatial scheme);
the refusals of a capability-registry cell raise through
:func:`garnet.capabilities.refuse` (its reason).
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from .capabilities import Unsupported, refuse
from .options import checked_sn
from .stencil import BC_PERIODIC, normalize_bc, normalize_tri_bc

SN_METHODS = ("sn", "hybrid-sn")
SN2D1D_METHOD = "sn-2d1d"


def transport_mask(region, materials, material_map, shape, what="transport_region"):
    """Bool mask of the transport region over the grid.

    region : a material name, a list of names, or a bool array shaped like
             the grid (or squeezed to the model's dimension).
    what   : the argument named in the error messages.
    """
    if region is None:
        raise ValueError('method="hybrid-sn" needs transport_region= (material names or a mask)')
    if isinstance(region, str):
        region = [region]
    if isinstance(region, np.ndarray) and region.dtype == bool:
        if region.size != int(np.prod(shape)):
            raise ValueError(f"{what} mask has {region.size} cells, the grid {shape}")
        mask = region.reshape(shape)
    else:
        names = [m.name for m in materials]
        wanted = list(region)
        unknown = [n for n in wanted if not isinstance(n, str) or n not in names]
        if unknown:
            raise ValueError(f"{what} names no material: {unknown}; materials: {names}")
        cells = np.asarray(material_map).reshape(shape)
        empty = [n for n in wanted if not np.any(cells == names.index(n))]
        if empty:
            raise ValueError(f"{what} material(s) {empty} fill no cell; a material "
                             "that enters only through the volume mix (mix_material) "
                             "cannot name a region")
        mask = np.isin(cells, [i for i, n in enumerate(names) if n in wanted])
    if not mask.any():
        raise ValueError(f"{what} selects no cell")
    return mask


def sn_result(raw, grid_shape, device, method):
    """The S_N result in the fields the model results read.

    Only the pure S_N engines count their sweeps per solve; the hybrid ones
    leave the count at 0 (triangular) or accumulate it over solves
    (Cartesian), so a hybrid result reports ``sweeps=None``.
    """
    from .backend import asnumpy
    flux = np.asarray(asnumpy(raw.flux))
    sweeps = int(raw.n_sweeps) if method in ("sn", SN2D1D_METHOD) else None
    return SimpleNamespace(
        k_eff=raw.k_eff, converged=raw.converged, outer_iterations=raw.outer_iterations,
        inner_iterations=sweeps or 0, solve_seconds=raw.solve_seconds, device=device,
        flux_numpy=flux.reshape((flux.shape[0],) + tuple(grid_shape)), sweeps=sweeps,
        sn=raw)


def _no_overlap(transport_kw, solver_kwargs):
    both = set(transport_kw).intersection(solver_kwargs or {})
    if both:
        raise ValueError("set these through transport=SN(...), not solver_kwargs: "
                         + ", ".join(sorted(both)))


def cartesian_solver(model, method, device, adjoint, transport, region, solver_kwargs):
    """SNTransportSolver / HybridSNDiffusionSolver for a 2-D Cartesian Model."""
    from .hybrid_sn import HybridSNDiffusionSolver
    from .sn import SNTransportSolver
    from ._model_support import solver_options

    sn = checked_sn(transport)
    faces = _cartesian_sn_checks(model, method, sn, adjoint)
    materials = model._materials
    kw = _cartesian_sn_kw(sn, device)
    _no_overlap(kw, solver_kwargs)
    if method == "sn":
        options = solver_options(dict(kw, bc=faces, material_map=model._map), solver_kwargs)
        return SNTransportSolver(model.grid, materials, **options)
    # hybrid: the bulk diffusion and the S_N boxes share one law on every face
    laws = {face for pair in faces[:2] for face in pair}
    if len(laws) != 1:
        refuse(model, method, "per_face_boundaries")
    if sn.outer is not None:
        raise ValueError("the Cartesian hybrid has no SN.outer setting")
    kw.pop("outer_acceleration", None)
    mask = transport_mask(region, materials, model._map, model.grid.shape)
    options = solver_options(dict(kw, bc=laws.pop(), material_map=model._map,
                                  sn_mask=mask.reshape(model.grid.shape[:2])), solver_kwargs)
    return HybridSNDiffusionSolver(model.grid, materials, **options)


def _n_polar(sn, prisms=False):
    """Polar levels per hemisphere: the setting, or the geometry's default."""
    if sn.n_polar is not None:
        return sn.n_polar
    from .sn import DEFAULT_N_POLAR, DEFAULT_N_POLAR_PRISMS
    return DEFAULT_N_POLAR_PRISMS if prisms else DEFAULT_N_POLAR


def _cartesian_sn_kw(sn, device):
    kw = dict(n_polar=_n_polar(sn), n_azi=sn.n_azi, device=device)
    if sn.acceleration is not None:
        kw["acceleration"] = sn.acceleration
    if sn.outer is not None:
        kw["outer_acceleration"] = sn.outer
    if sn.sweep is not None:
        kw["sweep"] = sn.sweep
    if sn.cmfd_coarsening is not None:
        if sn.cmfd_coarsening == "auto":
            raise ValueError('Cartesian S_N has no cmfd_coarsening="auto"; give the block size '
                             "or leave SN.cmfd_coarsening unset")
        kw["cmfd_coarsening"] = sn.cmfd_coarsening
    return kw


def _cartesian_sn_checks(model, method, sn, adjoint):
    """Refuse what Cartesian S_N (``method`` "sn" or "hybrid-sn") cannot
    represent; the per-face laws."""
    if model.grid.geometry == "cylindrical":
        refuse(model, method, "steady")
    if model.grid.shape[2] != 1:
        refuse(model, method, "steady")
    if adjoint:
        refuse(model, method, "adjoint")
    if model._mix_material is not None:
        refuse(model, method, "volume_mix")
    if sn.scheme not in (None, "diamond"):
        raise ValueError(f"Cartesian S_N is diamond difference only, not {sn.scheme!r}")
    if sn.scattering_order:
        refuse(model, method, "anisotropic_scattering")
    if sn.engine is not None:
        raise ValueError("SN.engine applies to triangular S_N only")
    if sn.scb_form is not None:
        raise ValueError("SN.scb_form applies to scb on triangles only")
    faces = normalize_bc(model._full_bc())
    for axis, pair in zip("xy", faces[:2]):
        for face in pair:
            if face not in ("vacuum", "reflective"):
                raise Unsupported(f"S_N {axis} faces must be 'vacuum' or 'reflective', not "
                                 f"{face!r} (no zero-flux or albedo law in S_N)")
    return faces


def _tri_sn_checks(reactor):
    """Refuse boundary laws triangular S_N cannot represent; its ``bc``.

    The core edge (``mask_bc``, faces to excised cells) is vacuum. The lattice
    law ``reactor.bc`` gives the rest: "periodic" in-plane wraps the lattice to
    a torus (both in-plane axes together), any other in-plane law leaves the
    lattice edge vacuum, as before; the z faces of prisms are "vacuum" or
    "periodic". Returns "vacuum", "periodic" or, on prisms whose two
    directions differ, the solver's (radial, axial) pair."""
    if reactor.mask_bc != "vacuum":
        raise Unsupported("triangular S_N has a vacuum core edge only; this reactor's "
                         f"edge law is {reactor.mask_bc!r}")
    x, y, z = normalize_tri_bc(reactor.bc)
    in_plane = [face == BC_PERIODIC for face in (*x, *y)]
    if any(in_plane) and not all(in_plane):
        raise Unsupported("triangular S_N wraps both in-plane directions together: a "
                         "periodic lattice needs every in-plane face periodic; this "
                         f"reactor's law is {reactor.bc!r}")
    radial = BC_PERIODIC if all(in_plane) else "vacuum"
    if len(reactor.grid.shape) != 4:
        return radial
    if z == (BC_PERIODIC, BC_PERIODIC):
        axial = BC_PERIODIC
    elif z == ("vacuum", "vacuum"):
        axial = "vacuum"
    else:
        refuse(reactor, "sn", "per_face_boundaries")
    return radial if radial == axial else (radial, axial)


#: TriReactor methods whose operator wraps a periodic lattice: S_N (the
#: engine's torus) and the TriGroupOperator family (diffusion, SP_N, SDP_N)
PERIODIC_METHODS = ("sn", "diffusion", "sp1", "sp3", "sp5", "sp7", "sdp1", "sdp2", "sdp3")


def refuse_periodic(reactor, method):
    """Refuse a periodic lattice for a method whose operator cannot wrap it."""
    if method in PERIODIC_METHODS:
        return
    if any(face == BC_PERIODIC for axis in normalize_tri_bc(reactor.bc) for face in axis):
        raise Unsupported(f"a periodic lattice is a boundary of method='sn', 'diffusion' "
                         f"and the SP_N/SDP_N methods; method={method!r} takes 'vacuum', "
                         f"'reflective', 'zero-flux' or an albedo, not {reactor.bc!r}")


def _tri_sn_kw(sn, device, prisms):
    if sn.scheme == "diamond":
        raise ValueError("triangular S_N schemes are 'step' and 'scb', not 'diamond'")
    kw = dict(n_polar=_n_polar(sn, prisms), n_azi=sn.n_azi, device=device)
    kw.update(sn.engine_options())
    if sn.scattering_order:
        kw["scattering_order"] = sn.scattering_order
    return kw


def tri_solver(reactor, method, device, adjoint, transport, region, solver_kwargs):
    """TriSNTransportSolver / HybridTriSNDiffusionSolver for a TriReactor."""
    from .hybrid_tri_sn import HybridTriSNDiffusionSolver
    from .tri_sn import TriSNTransportSolver
    from ._model_support import solver_options

    sn = checked_sn(transport)
    three_d = len(reactor.grid.shape) == 4
    mix = dict(mix_material=reactor.mix_material, mix_weight=reactor.mix_weight)
    kw = dict(n_polar=_n_polar(sn, three_d), n_azi=sn.n_azi, device=device)
    kw.update(sn.engine_options())
    if sn.scheme == "diamond":
        raise ValueError("triangular S_N schemes are 'step' and 'scb', not 'diamond'")
    if method == "sn":
        bc = _tri_sn_checks(reactor)
        if sn.scattering_order:
            kw["scattering_order"] = sn.scattering_order
        _no_overlap(kw, solver_kwargs)
        options = solver_options(dict(kw, bc=bc, active=reactor.active, adjoint=bool(adjoint),
                                      **mix), solver_kwargs)
        return TriSNTransportSolver(reactor.grid, reactor.materials, reactor.material_map,
                                    **options)
    # hybrid: the S_N region sits inside a diffusion lattice, no wrap
    refuse_periodic(reactor, method)
    if three_d:
        refuse(reactor, method, "steady")
    if adjoint:
        refuse(reactor, method, "adjoint")
    if sn.scattering_order:
        refuse(reactor, method, "anisotropic_scattering")
    if sn.scheme not in (None, "scb") or sn.outer is not None:
        raise ValueError("the triangular hybrid uses scheme 'scb' and its own outer "
                         "iteration; leave SN.scheme and SN.outer unset")
    kw.pop("scheme", None)
    mask = transport_mask(region, reactor.materials, reactor.material_map, reactor.grid.shape)
    _no_overlap(kw, solver_kwargs)
    options = solver_options(dict(kw, sn_mask=mask, active=reactor.active,
                                  mask_bc=reactor.mask_bc, **mix), solver_kwargs)
    return HybridTriSNDiffusionSolver(reactor.grid, reactor.materials, reactor.material_map,
                                      **options)


def _axial_limit(model, method):
    """The model's own ``axial_diffusion_limit``, a 2D/1D option (solver_kwargs
    takes precedence)."""
    limit = model.axial_diffusion_limit if method == SN2D1D_METHOD else None
    return {} if limit is None else dict(axial_diffusion_limit=limit)


def mesh_solver(model, device, adjoint, transport, solver_kwargs, method="sn"):
    """MeshSNTransportSolver, or for 2D/1D MeshSN2D1DSolver, for a MeshModel (steady)."""
    from .mesh_2d1d import MeshSN2D1DSolver
    from .mesh_sn import MeshSNTransportSolver
    from ._model_support import solver_options

    if adjoint and method == SN2D1D_METHOD:
        refuse(model, method, "adjoint")
    law, kw = _mesh_sn_kw(model, device, transport, method)
    _no_overlap(kw, solver_kwargs)
    kw.update(_axial_limit(model, method))
    options = solver_options(dict(kw, boundary_conditions=law, adjoint=bool(adjoint),
                                  mix_material=model._mix_material,
                                  mix_weight=model._mix_weight), solver_kwargs)
    cls = MeshSN2D1DSolver if method == SN2D1D_METHOD else MeshSNTransportSolver
    return cls(model.mesh, model._materials, model._cellmat, **options)


def mesh_transient_solver(model, at, device, transport, solver_kwargs, method="sn", kinetics=None):
    """TransientMeshSNSolver, or TransientMeshSN2D1DSolver, for a MeshModel; materials, map and volume
    blend come from ``at`` at every step."""
    from .mesh import MeshGrid
    from .mesh_2d1d import TransientMeshSN2D1DSolver
    from .mesh_sn_transient import TransientMeshSNSolver
    from ._model_support import solver_options

    law, kw = _mesh_sn_kw(model, device, transport, method)
    _no_overlap(kw, solver_kwargs)
    kw.update(_axial_limit(model, method))
    cls = TransientMeshSN2D1DSolver if method == SN2D1D_METHOD else TransientMeshSNSolver
    return cls(MeshGrid(model.mesh, law), at, model._kinetics if kinetics is None else kinetics,
               **solver_options(kw, solver_kwargs))


def _mesh_sn_kw(model, device, transport, method="sn"):
    """(boundary law, solver options) of S_N or 2D/1D on a MeshModel."""
    from .options import SN2D1D
    planes = method == SN2D1D_METHOD
    if planes:
        sn = SN2D1D() if transport is None else transport
        if not isinstance(sn, SN2D1D):
            raise TypeError("method='sn-2d1d' takes transport=garnet.SN2D1D(...), "
                            f"got {type(sn).__name__}")
    else:
        sn = checked_sn(transport)
    if sn.scattering_order:
        refuse(model, method, "anisotropic_scattering")
    if sn.scheme == "diamond":
        raise ValueError("mesh S_N schemes are 'step' and 'scb', not 'diamond'")
    absent = [f for f in ("scb_form", "sweep", "cmfd_coarsening", "inner")
              if getattr(sn, f, None) is not None]
    if absent:
        raise ValueError(f"S_N on a mesh has no setting {absent}; its CMFD block size is "
                         "solver_kwargs=dict(cmfd_cells=...)")
    law = model._bc if model._face_bc is None else model._face_bc
    unknown = sorted({str(f) for f in ([law] if np.ndim(law) == 0 else law)}
                     - {"vacuum", "reflective"})
    if unknown:
        raise Unsupported("S_N faces on a mesh must be 'vacuum' or 'reflective', not "
                          f"{', '.join(unknown)} (no zero-flux or albedo law in S_N)")
    if planes:
        return law, dict(sn.solver_options(), device=device)
    kw = dict(n_polar=_n_polar(sn, model._dim == 3), n_azi=sn.n_azi, device=device)
    kw.update(sn.engine_options())
    return law, kw


# ------------------------------------------------------------ 2D/1D (P5)
def sn2d1d_solver(model, device, adjoint, transport, solver_kwargs):
    """TriSN2D1DSolver for an extruded TriReactor, CartSN2D1DSolver for a 3-D
    Model. The triangular core edge is vacuum; a Model's x and y faces are
    vacuum or reflective, at most one reflective face per axis (the solver's
    ``radial_bc``, :func:`_cartesian_2d1d_radial`); the axial faces take the
    model's z law. Laws or settings the solver cannot represent raise."""
    if adjoint:
        refuse(model, SN2D1D_METHOD, "adjoint")
    from .tri import TriGrid
    cls, options = sn2d1d_options(model, device, transport, solver_kwargs)
    if isinstance(model.grid, TriGrid):
        return cls(model.grid, model.materials, model.material_map, **options)
    return cls(model.grid, list(model._materials), model._map, **options)


def sn2d1d_options(model, device, transport, solver_kwargs):
    """(solver class, constructor options) of the model's 2D/1D solver, the
    materials and map left out (sn2d1d_solver; the 2D/1D transient takes them
    from problem_at)."""
    from .options import SN2D1D
    from .tri import TriGrid
    from ._model_support import solver_options

    sn = SN2D1D() if transport is None else transport
    if not isinstance(sn, SN2D1D):
        raise TypeError("method='sn-2d1d' takes transport=garnet.SN2D1D(...), "
                        f"got {type(sn).__name__}")
    kw = dict(sn.solver_options(), device=device)
    _no_overlap(kw, solver_kwargs)
    if isinstance(model.grid, TriGrid):
        from .sn_2d1d import TriSN2D1DSolver
        if len(model.grid.shape) != 4:
            refuse(model, SN2D1D_METHOD, "steady")
        refuse_periodic(model, SN2D1D_METHOD)
        if model.mask_bc != "vacuum":
            raise Unsupported("2D/1D has a vacuum radial (core-edge) boundary only; this "
                             f"reactor's edge law is {model.mask_bc!r}")
        axial = model.bc
        if not isinstance(axial, (str, float, int)) and len(axial) == 3:
            axial = axial[2]                          # a per-axis spec: the z entry
        options = solver_options(dict(kw, active=model.active, axial_bc=axial,
                                      mix_material=model.mix_material,
                                      mix_weight=model.mix_weight,
                                      axial_diffusion_limit=model.axial_diffusion_limit),
                                 solver_kwargs)
        return TriSN2D1DSolver, options
    from .cart_2d1d import CartSN2D1DSolver
    if getattr(model.grid, "geometry", "cartesian") != "cartesian" or model.ndim != 3:
        refuse(model, SN2D1D_METHOD, "steady")
    if sn.scheme not in (None, "diamond"):
        raise ValueError(f"Cartesian 2D/1D planes are diamond difference only, not {sn.scheme!r}")
    if sn.scattering_order:
        refuse(model, SN2D1D_METHOD, "anisotropic_scattering")
    if sn.engine is not None:
        raise ValueError("SN2D1D.engine applies to triangular planes only")
    if sn.scb_form is not None:
        raise ValueError("SN2D1D.scb_form applies to triangular planes only")
    kw.pop("scheme", None)
    faces = normalize_bc(model._full_bc())
    radial = _cartesian_2d1d_radial(faces)
    mix = ({} if model._mix_material is None else
           dict(mix_material=model._mix_material, mix_weight=model._mix_weight))
    options = solver_options(dict(kw, axial_bc=tuple(faces[2]), **mix), solver_kwargs)
    if radial != "vacuum":           # the all-vacuum call stays the solver's default
        options["radial_bc"] = radial
    return CartSN2D1DSolver, options


def _cartesian_2d1d_radial(faces):
    """The Cartesian 2D/1D solver's ``radial_bc`` of a model's normalized
    faces: "vacuum" when the four radial faces are, else the per-face pair
    ((x_lo, x_hi), (y_lo, y_hi)), which maps the model's faces one to one
    (garnet.sn's form; CartSN2D1DSolver). The staged reflective sweep takes
    vacuum and reflective faces, at most one reflective face per axis (a
    symmetry half or quarter: every ordinate's chain of reflections starts
    at a vacuum face); anything else raises."""
    radial = tuple(tuple(pair) for pair in faces[:2])
    for axis, pair in zip("xy", radial):
        for face in pair:
            if face not in ("vacuum", "reflective"):
                raise Unsupported(f"2D/1D takes vacuum radial faces and at most one reflective "
                                 f"face per axis, not {face!r}: this model's {axis} faces are "
                                 f"{pair} (no zero-flux or albedo law in the planar S_N)")
        if pair == ("reflective", "reflective"):
            raise Unsupported(f"2D/1D takes vacuum radial faces and at most one reflective "
                             f"face per axis: this model's {axis} faces are both reflective "
                             "(two facing mirrors would need a boundary-flux iteration, which "
                             "the staged reflective sweep does not do)")
    if all(face == "vacuum" for pair in radial for face in pair):
        return "vacuum"
    return radial


# ------------------------------------------------------------ transients (P4)
# method -> (transient solver class name in garnet.transient, its order)
SPN_TRANSIENTS = {"sdp1": ("TransientSDPNSolver", 1), "sdp2": ("TransientSDPNSolver", 2),
                  "sdp3": ("TransientSDPNSolver", 3), "sp1": ("TransientSPNSolver", 0),
                  "sp3": ("TransientSPNSolver", 1), "sp5": ("TransientSPNSolver", 2),
                  "sp7": ("TransientSPNSolver", 3)}
TRANSIENT_METHODS = ("diffusion", *SPN_TRANSIENTS, "sn", SN2D1D_METHOD)


def transient_solver(model, method, problem_at, kinetics, device, transport, solver_kwargs):
    """The SP_N/SDP_N or S_N transient solver of a model (diffusion stays in
    ``_CoupledModel.transient``). Each refuses what its engine lacks."""
    from . import transient as tr
    from ._model_support import solver_options
    from .tri import TriGrid

    from .mesh import MeshGrid
    mesh = isinstance(model.grid, MeshGrid)
    if mesh and method in ("sn", SN2D1D_METHOD):
        return mesh_transient_solver(model, problem_at, device, transport, solver_kwargs, method,
                                     kinetics)
    if method in SPN_TRANSIENTS:
        if transport is not None:
            refuse(model, method, "anisotropic_transient")
        if isinstance(model.grid, TriGrid):
            # the triangular moment stencil (TriGroupOperator), the lattice's
            # boundaries, active region and mask law, as the steady TriSDPN
            refuse_periodic(model, method)
            kw = dict(bc=model.bc, active=model.active, mask_bc=model.mask_bc, device=device)
            if model.axial_diffusion_limit is not None:
                kw["axial_diffusion_limit"] = model.axial_diffusion_limit
            if model.cavity is not None:
                kw["cavity"] = model.cavity
        elif mesh:
            kw = dict(device=device, **model._diffusion_kwargs())
        else:
            kw = dict(bc=model._full_bc(), device=device)
        name, order = SPN_TRANSIENTS[method]
        if order is not None:
            kw["order"] = order
        # problem_at is the model's (Model._transient_problem): a ProblemState
        # carrying the model's volume blend for a two-array at(t) (dropped,
        # the drum core of the tests started at k 0.8708, not 0.8517), which
        # the stepper (spn_stepper.problem_arrays) takes into Fields as the
        # steady SP_N solvers do. Until 2026-12-16 a wrapper kept two arrays
        # and refused the mix: no SP_N/SDP_N transient, stepper or
        # quasi-static run on a drum core (review 1.1); its blend default
        # then lived here, for SP_N/SDP_N only.
        return getattr(tr, name)(model.grid, problem_at, kinetics,
                                 **solver_options(kw, solver_kwargs))
    if method == "sn":
        sn = checked_sn(transport)
        if isinstance(model.grid, TriGrid):
            from .tri_sn import TriSNTransportSolver
            kw = dict(_tri_sn_kw(sn, device, len(model.grid.shape) == 4), bc=_tri_sn_checks(model), active=model.active,
                      engine_cls=TriSNTransportSolver)
        else:
            from .sn import SNTransportSolver
            kw = dict(_cartesian_sn_kw(sn, device), bc=_cartesian_sn_checks(model, method, sn, False),
                      engine_cls=SNTransportSolver)
        _no_overlap(kw, solver_kwargs)
        return tr.TransientSNSolver(model.grid, problem_at, kinetics,
                                    **solver_options(kw, solver_kwargs))
    if method == SN2D1D_METHOD:
        # garnet.sn2d1d_stepper: the steady 2D/1D solver's options; materials,
        # map and volume blend come from problem_at at every step
        from .sn2d1d_stepper import TransientSN2D1DSolver
        options = dict(solver_kwargs or {})
        on_step = options.pop("on_step", None)
        _, kw = sn2d1d_options(model, device, transport, options)
        kw.pop("mix_material", None)
        kw.pop("mix_weight", None)
        return TransientSN2D1DSolver(model.grid, problem_at, kinetics, on_step=on_step, **kw)
    raise ValueError(f"transient method must be one of {list(TRANSIENT_METHODS)}, "
                     f"got {method!r}")
