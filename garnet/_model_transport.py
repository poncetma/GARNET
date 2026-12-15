"""S_N and hybrid S_N/diffusion behind ``steady(method="sn" | "hybrid-sn")``.

The model classes call these to build the transport solver from their own
arrays. Boundary laws are mapped one to one and never changed: a law the
engine cannot represent raises (maintainer decision 2026-12-07), and so does
any model feature the engine lacks (volume mix, adjoint, a spatial scheme).
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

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
    faces = _cartesian_sn_checks(model, sn, adjoint)
    materials = model._materials
    kw = _cartesian_sn_kw(sn, device)
    _no_overlap(kw, solver_kwargs)
    if method == "sn":
        options = solver_options(dict(kw, bc=faces, material_map=model._map), solver_kwargs)
        return SNTransportSolver(model.grid, materials, **options)
    # hybrid: the bulk diffusion and the S_N boxes share one law on every face
    laws = {face for pair in faces[:2] for face in pair}
    if len(laws) != 1:
        raise ValueError("the Cartesian hybrid takes one boundary law for every face, "
                         f"got {sorted(laws)}")
    if sn.outer is not None:
        raise ValueError("the Cartesian hybrid has no SN.outer setting")
    kw.pop("outer_acceleration", None)
    mask = transport_mask(region, materials, model._map, model.grid.shape)
    options = solver_options(dict(kw, bc=laws.pop(), material_map=model._map,
                                  sn_mask=mask.reshape(model.grid.shape[:2])), solver_kwargs)
    return HybridSNDiffusionSolver(model.grid, materials, **options)


def _cartesian_sn_kw(sn, device):
    kw = dict(n_polar=sn.n_polar, n_azi=sn.n_azi, device=device)
    if sn.acceleration is not None:
        kw["acceleration"] = sn.acceleration
    if sn.outer is not None:
        kw["outer_acceleration"] = sn.outer
    return kw


def _cartesian_sn_checks(model, sn, adjoint):
    """Refuse what Cartesian S_N cannot represent; the per-face laws."""
    if model.grid.geometry == "cylindrical":
        raise NotImplementedError("S_N is not available on r-z (CylindricalModel) grids")
    if model.grid.shape[2] != 1:
        raise NotImplementedError("Cartesian S_N is 2-D; a 3-D Model takes "
                                  "method='sn-2d1d' (2D/1D transport)")
    if adjoint:
        raise NotImplementedError("Cartesian S_N has no adjoint; use a TriReactor")
    if model._mix_material is not None:
        raise NotImplementedError("Cartesian S_N has no volume mixing (mix_material)")
    if sn.scheme not in (None, "diamond"):
        raise ValueError(f"Cartesian S_N is diamond difference only, not {sn.scheme!r}")
    if sn.scattering_order:
        raise NotImplementedError("Cartesian S_N has isotropic scattering only")
    if sn.engine is not None:
        raise ValueError("SN.engine applies to triangular S_N only")
    faces = normalize_bc(model._full_bc())
    for axis, pair in zip("xy", faces[:2]):
        for face in pair:
            if face not in ("vacuum", "reflective"):
                raise ValueError(f"S_N {axis} faces must be 'vacuum' or 'reflective', not "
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
        raise ValueError("triangular S_N has a vacuum core edge only; this reactor's "
                         f"edge law is {reactor.mask_bc!r}")
    x, y, z = normalize_tri_bc(reactor.bc)
    in_plane = [face == BC_PERIODIC for face in (*x, *y)]
    if any(in_plane) and not all(in_plane):
        raise ValueError("triangular S_N wraps both in-plane directions together: a "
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
        raise ValueError("triangular S_N has vacuum or periodic axial faces only; "
                         f"this reactor's z law is {reactor.bc!r}")
    return radial if radial == axial else (radial, axial)


#: TriReactor methods whose operator wraps a periodic lattice: S_N (the
#: engine's torus) and the TriGroupOperator family (diffusion, SP_N, SDP_N)
PERIODIC_METHODS = ("sn", "diffusion", "sp1", "sp3", "sp5", "sp7", "sdp1", "sdp2", "sdp3")


def refuse_periodic(reactor, method):
    """Refuse a periodic lattice for a method whose operator cannot wrap it."""
    if method in PERIODIC_METHODS:
        return
    if any(face == BC_PERIODIC for axis in normalize_tri_bc(reactor.bc) for face in axis):
        raise ValueError(f"a periodic lattice is a boundary of method='sn', 'diffusion' "
                         f"and the SP_N/SDP_N methods; method={method!r} takes 'vacuum', "
                         f"'reflective', 'zero-flux' or an albedo, not {reactor.bc!r}")


def _tri_sn_kw(sn, device):
    if sn.scheme == "diamond":
        raise ValueError("triangular S_N schemes are 'step' and 'scb', not 'diamond'")
    kw = dict(n_polar=sn.n_polar, n_azi=sn.n_azi, device=device)
    for field, key in (("scheme", "scheme"), ("acceleration", "acceleration"),
                       ("outer", "outer_acceleration"), ("engine", "engine")):
        if getattr(sn, field) is not None:
            kw[key] = getattr(sn, field)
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
    kw = dict(n_polar=sn.n_polar, n_azi=sn.n_azi, device=device)
    for field, key in (("scheme", "scheme"), ("acceleration", "acceleration"),
                       ("outer", "outer_acceleration"), ("engine", "engine")):
        if getattr(sn, field) is not None:
            kw[key] = getattr(sn, field)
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
        raise NotImplementedError("the triangular hybrid S_N/diffusion solver is 2-D")
    if adjoint:
        raise NotImplementedError("the hybrid S_N/diffusion solver has no adjoint")
    if sn.scattering_order:
        raise NotImplementedError("the hybrid solver's S_N region is isotropic")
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


# ------------------------------------------------------------ 2D/1D (P5)
def sn2d1d_solver(model, device, adjoint, transport, solver_kwargs):
    """TriSN2D1DSolver for an extruded TriReactor, CartSN2D1DSolver for a 3-D
    Model. Radial boundaries are vacuum (the stacked plane layout relies on
    it); the axial faces take the model's z law. Laws or settings the solver
    cannot represent raise."""
    if adjoint:
        raise NotImplementedError("the 2D/1D solvers have no adjoint")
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
            raise ValueError("method='sn-2d1d' needs an extruded (3-D) TriReactor")
        refuse_periodic(model, SN2D1D_METHOD)
        if model.mask_bc != "vacuum":
            raise ValueError("2D/1D has a vacuum radial (core-edge) boundary only; this "
                             f"reactor's edge law is {model.mask_bc!r}")
        axial = model.bc
        if not isinstance(axial, (str, float, int)) and len(axial) == 3:
            axial = axial[2]                          # a per-axis spec: the z entry
        options = solver_options(dict(kw, active=model.active, axial_bc=axial,
                                      mix_material=model.mix_material,
                                      mix_weight=model.mix_weight), solver_kwargs)
        return TriSN2D1DSolver, options
    from .cart_2d1d import CartSN2D1DSolver
    if getattr(model.grid, "geometry", "cartesian") != "cartesian" or model.ndim != 3:
        raise ValueError("method='sn-2d1d' needs a 3-D Cartesian Model or an extruded "
                         "TriReactor")
    if sn.scheme not in (None, "diamond"):
        raise ValueError(f"Cartesian 2D/1D planes are diamond difference only, not {sn.scheme!r}")
    if sn.scattering_order:
        raise NotImplementedError("Cartesian 2D/1D planes have isotropic scattering only")
    if sn.engine is not None:
        raise ValueError("SN2D1D.engine applies to triangular planes only")
    kw.pop("scheme", None)
    faces = normalize_bc(model._full_bc())
    for axis, pair in zip("xy", faces[:2]):
        if any(face != "vacuum" for face in pair):
            raise ValueError(f"2D/1D has vacuum radial faces only; this model's {axis} "
                             f"faces are {pair}")
    mix = ({} if model._mix_material is None else
           dict(mix_material=model._mix_material, mix_weight=model._mix_weight))
    options = solver_options(dict(kw, axial_bc=tuple(faces[2]), **mix), solver_kwargs)
    return CartSN2D1DSolver, options


# ------------------------------------------------------------ transients (P4)
# method -> (transient solver class name in garnet.transient, its order)
SPN_TRANSIENTS = {"sdp1": ("TransientSDP1Solver", None), "sdp2": ("TransientSDPNSolver", 2),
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

    if method in SPN_TRANSIENTS:
        if transport is not None:
            raise TypeError(f"transport= applies to method='sn', not {method!r}")
        if isinstance(model.grid, TriGrid):
            # the triangular moment stencil (TriGroupOperator), the lattice's
            # boundaries, active region and mask law, as the steady TriSDPN
            refuse_periodic(model, method)
            mix = getattr(model, "mix_material", None)
            kw = dict(bc=model.bc, active=model.active, mask_bc=model.mask_bc, device=device)
        else:
            mix = model._mix_material
            kw = dict(bc=model._full_bc(), device=device)
        if mix is not None:
            raise NotImplementedError("SP_N/SDP_N transients have no volume mixing")
        name, order = SPN_TRANSIENTS[method]
        if method == "sp3" and isinstance(model.grid, TriGrid):
            # the block form of the steady TriSP3EigenSolver: on triangles the
            # U-form's per-moment vacuum term is another approximation
            # (TransientSP3Solver)
            name, order = "TransientSP3Solver", None
        if order is not None:
            kw["order"] = order

        def two_arrays(t):                    # the SP_N transients take (materials, map)
            # at= may return two arrays or four (with the volume mixing), as
            # for diffusion
            spec = tuple(problem_at(t))
            materials, material_map = spec[:2]
            if len(spec) > 2 and spec[2] is not None:
                raise NotImplementedError("SP_N/SDP_N transients have no volume mixing")
            return materials, material_map

        return getattr(tr, name)(model.grid, two_arrays, kinetics,
                                 **solver_options(kw, solver_kwargs))
    if method == "sn":
        sn = checked_sn(transport)
        if isinstance(model.grid, TriGrid):
            from .tri_sn import TriSNTransportSolver
            kw = dict(_tri_sn_kw(sn, device), bc=_tri_sn_checks(model), active=model.active,
                      engine_cls=TriSNTransportSolver)
        else:
            from .sn import SNTransportSolver
            kw = dict(_cartesian_sn_kw(sn, device), bc=_cartesian_sn_checks(model, sn, False),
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
