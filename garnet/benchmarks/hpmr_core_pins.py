"""Pin-resolved 2-D HP-MR core: the 127-pin lattice in every fuel assembly.

:func:`garnet.benchmarks.hpmr_core.hpmr_problem` models each fuel hex as one
homogenized material; :mod:`garnet.benchmarks.hpmr_assembly` resolves the pins
of a single assembly in an infinite lattice. This module puts the pins of
:func:`~garnet.benchmarks.hpmr_assembly.vtb_pin_lattice` into every fuel site of
the full core, on the core's own triangular raster, so a full-core reference
carries the pin-wise reaction rates that per-group form functions are built
from (Kumar et al., Ann. Nucl. Energy 230 (2026) 112111, Eq. 4) -- the data
the assembly-level SPH workflow needs and a single-assembly lattice cannot
give.

Geometry. Pin centres are the assembly centre (:func:`hex_site_xy`) plus the
VTB lattice offsets, which already carry the deck's 30 degree rotation and so
fit the core's flat-x hexagons. Every triangle of a fuel hex gets the exact
area fraction of each pin layer (closed-form polygon/circle intersection,
:func:`~garnet.benchmarks.hpmr_assembly.pin_layer_fractions`); the graphite
monolith is the remainder. By default (``mixing="exact"``) every cell with
more than one constituent gets its own flat-flux blend of all of them
(:func:`garnet.blend.blend_materials`: linear cross sections, harmonic D), so
every layer keeps its exact area; the solvers' per-cell fields, the S_N
solver's included, are built from the materials list and take any number of
them. ``mixing="two"`` keeps the solvers' two-material blend instead: the two
dominant constituents at their exact fractions, a third folded into the
dominant one, which loses most of the thin shells (measured at refine 16:
moderator shell 0.0089 and heat-pipe shell 0.0143 of the assembly against
0.0227 and 0.0383). The drum absorber is the volume-mixed polar arc of
``absorber="polar"`` in ``mix_material``/``mix_weight``.

Materials. The assembly-level list (``MATERIAL_NAMES`` order, the homogenized
fuel entry kept but unused so the indices match), the six pin materials at
``PIN_OFFSET + m``, then the per-cell blends. The default data are the
vendored 11-group ENDF/B-8 constants (:func:`hpmr_pin_core_materials`);
``data="placeholder"`` gives the two-group stand-ins used for the first
form-function study.

    p, pins = build_hpmr2d_pins(refine=16, drum_angle_deg=0.0)
    TriSP3UEigenSolver(p.grid, p.materials, p.material_map, active=p.active,
                       mask_bc=p.mask_bc, mix_material=p.mix_material,
                       mix_weight=p.mix_weight).solve()
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..hexraster import hex_site_xy
from ..tri import TriGrid
from .hpmr import (DEFAULT_GEOMETRY, DRUM_ABSORBER, DRUM_BE, FUEL, HPMR_FUEL_SITES,
                   HPMR_KINETICS, MATERIAL_NAMES, PITCH, HpmrProblem,
                   _add_drum_rims, _is_published, former_builder, _placeholder_materials,
                   absorber_fraction_map, hpmr_raster)
from .hpmr_assembly import (HEATPIPE, _PIN_LAYERS, GRAPHITE, PIN_MATERIAL_NAMES, R_FUEL,
                            _placeholder_pin_materials, pin_layer_fractions,
                            vtb_pin_lattice)

PIN_OFFSET = len(MATERIAL_NAMES)          # pin material m -> PIN_OFFSET + m
PIN_CORE_MATERIAL_NAMES = MATERIAL_NAMES + PIN_MATERIAL_NAMES


@dataclass
class PinLayout:
    """Pins of the full core.

    xy       : (n_pins, 2) pin centres in the raster frame.
    kind     : "fuel" | "mod" | "hp" per pin.
    assembly : (n_pins,) index of the pin's fuel site in ``HPMR_FUEL_SITES``.
    radius   : (n_pins,) radius of the pin's innermost layer (the fuel
               compact for fuel pins).
    """

    xy: np.ndarray
    kind: tuple
    assembly: np.ndarray
    radius: np.ndarray

    @property
    def fuel(self) -> np.ndarray:
        return np.array([k == "fuel" for k in self.kind])


def hpmr_pin_layout() -> PinLayout:
    """All 30 x 127 pins of the core, assembly by assembly."""
    offsets, kinds = vtb_pin_lattice()
    xy, kind, assembly = [], [], []
    for i, (R, C) in enumerate(HPMR_FUEL_SITES):
        xy.append(np.asarray(hex_site_xy(R, C, PITCH)) + offsets)
        kind.extend(kinds)
        assembly.extend([i] * len(kinds))
    radius = np.array([_PIN_LAYERS[k][0][0] for k in kind])
    return PinLayout(xy=np.concatenate(xy), kind=tuple(kind),
                     assembly=np.asarray(assembly, dtype=np.int64), radius=radius)


def hpmr_pin_core_materials(data: str = "g11", transport_correction: str | None = None,
                            absorption: str = "net", geometry: str = DEFAULT_GEOMETRY):
    """(core, pin) material lists for :func:`build_hpmr2d_pins`.

    absorption : "net" (default) replaces the library absorption with
        Sigma_t - sum_g' Sigma_s0[g -> g'] (:func:`garnet.materials.
        net_absorption`), which keeps the Be (n,2n) gain that the library
        absorption loses in every GARNET solver: the library's P0 matrix counts
        (n,2n) twice and its total once, so in Be's fastest group
        Sigma_a + sum P0 exceeds Sigma_t by 0.0146 /cm (2.4 times Sigma_a).
        This is the balance a transport code given Sigma_t and the P0 matrix
        solves (Griffin). With the library absorption, refine-4 diffusion is
        141 pcm low with the drums in and 732 pcm low with them out.
        "library" keeps the stored absorption (the convention of every result
        before 2026-11-16).

    transport_correction : None (default) keeps the library data as they are:
        the true total cross section plus the Legendre scattering moments
        P0..P5, for an anisotropic S_N solve (``scattering_order`` of
        :class:`~garnet.tri_sn.TriSNTransportSolver`). An isotropic solver
        given these data scatters isotropically with the uncorrected total,
        which is wrong for this core (the YH moderator's P1 moment reaches
        56 % of its total). "outscatter" or "diagonal" return
        :func:`garnet.materials.transport_corrected` data for diffusion, SPN
        and isotropic S_N.

    data="g11": the vendored 11-group ENDF/B-8 constants (VTB Griffin library,
    ~800 K) for the pins (:func:`~garnet.benchmarks.hpmr_assembly.
    pin_materials_builtin`) and for the central cell, reflector, drum body and
    B4C arc (:func:`~garnet.benchmarks.hpmr.hpmr_materials_builtin`); the unused
    homogenized-fuel slot holds the flat-flux mix of the pins at the documented
    volume fractions. data="placeholder": the two-group stand-ins.

    geometry : :data:`garnet.benchmarks.hpmr.GEOMETRIES`; it decides the
        central cell's material.
    """
    from ..blend import blend_materials
    from .hpmr import _ASSEMBLY_VOLUME_FRACTIONS, hpmr_materials_builtin
    from .hpmr_assembly import PIN_XS_IDS, pin_materials_builtin

    if absorption not in ("net", "library"):
        raise ValueError(f"absorption must be 'net' or 'library', got {absorption!r}")
    if data == "placeholder":
        if transport_correction is not None:
            raise ValueError("the placeholder data carry no scattering moments")
        return _placeholder_materials(geometry=geometry), _placeholder_pin_materials()
    if data != "g11":
        raise ValueError(f"data must be 'g11' or 'placeholder', got {data!r}")
    pins = pin_materials_builtin()
    frac = np.array([_ASSEMBLY_VOLUME_FRACTIONS[i] for i in PIN_XS_IDS])
    fuel = blend_materials(pins, frac / frac.sum(), name="hpmr-fuel-flat-mix")
    # the raw library data (true total, P1 moments, library absorption):
    # this function applies its own absorption and transport_correction
    # below, so the builder's default preparation (2026-12-16) must not
    # run first
    core = hpmr_materials_builtin(fuel, transport_correction=None, absorption="library",
                                  geometry=geometry)
    if absorption == "net":
        from ..materials import net_absorption
        # the void keeps its zero data; the flat-mix fuel slot is linear in
        # its constituents' absorption, so it is corrected in place too
        core = [m if m.name == "void" else net_absorption(m) for m in core]
        pins = [net_absorption(m) for m in pins]
    if transport_correction is not None:
        import warnings

        from ..materials import transport_corrected
        with warnings.catch_warnings():
            # the out-scatter correction clips the YH moderator's group-8
            # within-group scattering at zero; documented, not news per call
            warnings.simplefilter("ignore", RuntimeWarning)
            core = [transport_corrected(m, transport_correction)
                    if m.scattering_order >= 1 else m for m in core]
            pins = [transport_corrected(m, transport_correction) for m in pins]
    return core, pins


def _plane_pins(refine: int = 16, drum_angle_deg=0.0,
                      pin_materials: list | None = None,
                      core_materials: list | None = None,
                      data: str = "g11", mixing: str = "exact",
                      transport_correction: str | None = None,
                      absorption: str = "net", geometry: str = DEFAULT_GEOMETRY):
    """Pin-resolved 2-D HP-MR core on the triangular raster.

    refine : triangles per hex = 6 refine^2; the triangle side is
             PITCH / (sqrt3 refine) (0.97 cm at 16, 0.64 cm at 24, 0.48 cm at
             32) against a 1.0 cm fuel-compact radius.
    data   : "g11" (default) or "placeholder", see :func:`hpmr_pin_core_materials`;
             ignored for the lists passed explicitly.
    transport_correction : see :func:`hpmr_pin_core_materials`; None (default)
             gives the raw data with scattering moments for anisotropic S_N.
    absorption : "net" (default, keeps the Be (n,2n) gain) or "library"; see
             :func:`hpmr_pin_core_materials`.
    geometry : "published" (default) or "former", as in
             :func:`garnet.benchmarks.hpmr_core.hpmr_problem`. Core materials passed
             explicitly must hold that geometry's central cell.
    mixing : "exact" (default): every fuel-hex cell with more than one
             constituent gets its own flat-flux blend of all of them
             (:func:`garnet.blend.blend_materials`), so every pin layer keeps
             its exact area. "two": the two dominant constituents through
             ``mix_material``/``mix_weight``, the rest folded into the dominant
             one (thin shells lose most of their volume).

    Returns (problem, pins): an :class:`~garnet.benchmarks.hpmr.HpmrProblem`
    whose ``materials`` are ``PIN_CORE_MATERIAL_NAMES`` and a
    :class:`PinLayout`.
    """
    from scipy.spatial import cKDTree

    from ..pin_power import tri_cell_centroids, tri_cell_vertices

    angles = np.broadcast_to(np.asarray(drum_angle_deg, dtype=float), (12,))
    raster = hpmr_raster(refine, angles, paint_absorber=False)
    if mixing not in ("exact", "two"):
        raise ValueError(f"mixing must be 'exact' or 'two', got {mixing!r}")
    default_core, default_pins = (hpmr_pin_core_materials(data, transport_correction,
                                                          absorption, geometry)
                                  if core_materials is None or pin_materials is None
                                  else (None, None))
    core = default_core if core_materials is None else list(core_materials)
    pinm = default_pins if pin_materials is None else list(pin_materials)
    if len(core) != len(MATERIAL_NAMES) or len(pinm) != len(PIN_MATERIAL_NAMES):
        raise ValueError("expected the assembly-level and the pin material lists")

    mmap = raster.material_map.copy()
    shape = mmap.shape
    flat = mmap.reshape(-1)
    absorber = absorber_fraction_map(raster, angles).reshape(-1)
    mix_material = np.where(absorber > 0.0, DRUM_ABSORBER, -1).astype(np.int64)
    mix_weight = absorber.copy()

    # exact pin-layer area fractions of every fuel-hex cell
    fuel_cells = np.flatnonzero(flat == FUEL)
    frac = np.zeros((fuel_cells.size, len(PIN_MATERIAL_NAMES)))
    position = {c: i for i, c in enumerate(fuel_cells)}
    cen = tri_cell_centroids(raster).reshape(-1, 2)
    V = tri_cell_vertices(raster).reshape(-1, 3, 2)
    reach = raster.side / np.sqrt(3.0)
    tree = cKDTree(cen[fuel_cells])
    pins = hpmr_pin_layout()
    for xy, kind in zip(pins.xy, pins.kind):
        outer = _PIN_LAYERS[kind][-1][0]
        inner_r, inner_m = _PIN_LAYERS[kind][0]
        for j in tree.query_ball_point(xy, outer + reach):
            cell = fuel_cells[j]
            d = np.hypot(*(cen[cell] - xy))
            parts = ([(inner_m, 1.0)] if d + reach <= inner_r
                     else pin_layer_fractions(V[cell], xy, kind))
            for material, f in parts:
                frac[position[cell], material] += f
    if np.any(frac.sum(axis=1) > 1.0 + 1e-9):
        raise RuntimeError("pin layers overlap in some cell")
    frac[:, GRAPHITE] = 1.0 - frac.sum(axis=1)       # the monolith is the rest
    frac[frac < 1e-12] = 0.0
    order = np.argsort(-frac, axis=1)
    rows = np.arange(fuel_cells.size)
    second_w = frac[rows, order[:, 1]]
    materials = core + pinm
    pipe_share = {PIN_OFFSET + HEATPIPE: 1.0}         # area share of heat pipe in every material
    if mixing == "two":
        flat[fuel_cells] = PIN_OFFSET + order[:, 0]
        mix_material[fuel_cells] = np.where(second_w > 0.0, PIN_OFFSET + order[:, 1], -1)
        mix_weight[fuel_cells] = np.where(second_w > 0.0, second_w, 0.0)
    else:
        from ..blend import blend_materials
        pure = second_w <= 0.0
        flat[fuel_cells[pure]] = PIN_OFFSET + order[pure, 0]
        blends = {}
        for i in np.flatnonzero(~pure):
            key = tuple(np.round(frac[i], 12))
            index = blends.get(key)
            if index is None:
                index = blends[key] = len(materials)
                materials.append(blend_materials(pinm, frac[i] / frac[i].sum(),
                                                 name=f"pin-blend-{index}"))
                if frac[i, HEATPIPE] > 0.0:
                    pipe_share[index] = float(frac[i, HEATPIPE])
            flat[fuel_cells[i]] = index
        mix_material[fuel_cells] = -1
        mix_weight[fuel_cells] = 0.0

    mmap = flat.reshape(shape)
    mix_material, mix_weight = mix_material.reshape(shape), mix_weight.reshape(shape)
    slot = np.where(np.arange(len(materials)) < PIN_OFFSET, np.arange(len(materials)), FUEL)
    rims = None
    if _is_published(geometry):
        mmap, materials, rim_material, rim_weight, rims = _add_drum_rims(
            raster, mmap, materials, absorber.reshape(shape), slot)
        slot = rims.slot
        drums = raster.material_map == DRUM_BE
        mix_material = np.where(drums, rim_material, mix_material)
        mix_weight = np.where(drums, rim_weight, mix_weight)
    problem = HpmrProblem(grid=TriGrid(shape=shape, side=raster.side),
                          materials=materials, material_map=mmap,
                          active=mmap > 0, mask_bc="vacuum",
                          kinetics=HPMR_KINETICS, drum_angle_deg=np.array(angles),
                          mix_material=mix_material, mix_weight=mix_weight,
                          raster=raster, geometry=geometry, material_slot=slot,
                          drum_rims=rims, pipe_share=pipe_share)
    return problem, pins


@dataclass
class PinPowerReference:
    """Committed per-pin reference of one drum state (see
    :func:`hpmr_pin_power_reference`).

    angle          : drum angle of all 12 drums (deg; 0 = arcs facing the
                     core, 180 = out); NaN for a per-drum state.
    k              : reference eigenvalue.
    pin_power      : (1890,) fuel-compact powers, mean 1 over the fuel pins.
    pin_xy         : (1890, 2) compact centres, raster frame (cm).
    pin_assembly   : (1890,) index of the pin's site in ``HPMR_FUEL_SITES``.
    assembly_power : (30,) fuel-hexagon powers, mean 1, ``HPMR_FUEL_SITES`` order.
    provenance     : how, where and from which commit it was computed.
    state          : the angle ("0", "22.5", "45", "180") or the label of a per-drum state ("asym1").
    drum_angles    : (12,) per-drum angles (``HPMR_DRUM_SITES`` order).
    absorption     : "library" or "net" (:func:`hpmr_pin_core_materials`).
    method         : the reference solve (tools/hpmr_pin_reference.py methods).
    pin_rate_g     : (1890, G) per-group compact rates kappa*Sigma_f*phi in the
                     solve's units (float32 storage), net file only.
    production     : total nu*Sigma_f*phi*V of the solve, same units.
    zones          : net file only: the reference's assembly-zone data, dict
                     names, fuel (zone mask), flux (Z, G), volume (Z,),
                     materials (zone :class:`~garnet.materials.Material`
                     list, out-scatter transport-corrected collapse),
                     sph_factors (Z, G) and sph_node (see the file's
                     provenance).
    """

    angle: float
    k: float
    pin_power: np.ndarray
    pin_xy: np.ndarray
    pin_assembly: np.ndarray
    assembly_power: np.ndarray
    provenance: str
    state: str = ""
    drum_angles: np.ndarray | None = None
    absorption: str = "library"
    method: str = "sn-p2:4:16"
    pin_rate_g: np.ndarray | None = None
    production: float | None = None
    zones: dict | None = None


_PIN_REFERENCE_FILES = {("sn", "library"): "hpmr_pin_power_sn_r16.npz",
                        ("sn", "net"): "hpmr_pin_power_sn_r16_net.npz",
                        ("diffusion", "library"): "hpmr_pin_power_diffusion_r16.npz"}

# Per-drum states (HPMR_DRUM_SITES order). asym1: drum 1 inserted, drum 7 at
# 90 deg, the other ten withdrawn -- no mirror or rotation symmetry of the core
# survives, so a mirrored or inverted pin map cannot match it.
HPMR_DRUM_STATES = {"asym1": (0.0, 180.0, 180.0, 180.0, 180.0, 180.0,
                              90.0, 180.0, 180.0, 180.0, 180.0, 180.0)}


def hpmr_pin_power_reference(state, absorption: str = "library",
                             method: str = "sn") -> PinPowerReference:
    """Pin-resolved per-pin powers of the 2-D HP-MR core.

    state      : drum angle of all 12 drums (0 in, 22.5, 45, 180 out), or the
                 label of a per-drum state of :data:`HPMR_DRUM_STATES` ("asym1").
    absorption : "library" (default) or "net", see :func:`hpmr_pin_core_materials`.
    method     : "sn" (default) or "diffusion".

    Available (vendored in ``garnet/benchmarks/data``), each for the states 0,
    22.5, 45, 180 and "asym1", in the published geometry
    (:data:`garnet.benchmarks.hpmr.GEOMETRIES`) since 2026-12-30:

    * ``sn``, ``library`` (``hpmr_pin_power_sn_r16.npz``): the reference of the
      11-group pin-power reconstruction check
      (tests/verification/test_hpmr_assembly_pin_power.py).
      :func:`build_hpmr2d_pins` at refine 16 (``mixing="exact"``, every pin
      layer at its exact area) with the LIBRARY absorption, solved by
      anisotropic tri-S_N (corner SCB, P2 scattering, 4 polar x 16 azimuthal
      angles) on a GH200 with tools/hpmr_pin_power_reference.py.
      k = 0.9976339 (0 deg) and 1.0956930 (180 deg), all-drum worth 8971 pcm.
    * ``sn``, ``net`` (``hpmr_pin_power_sn_r16_net.npz``): the same core and
      solver with the NET absorption, k = 0.9987616 / 1.1027754, worth 9444 pcm;
      also the per-group pin rates and the fission production, and at 0 and
      180 deg the reference's assembly-zone constants and fluxes and the fixed-k
      fuel-zone SPH factors of a refine-4 node
      (tools/vendor_hpmr_pin_power_references.py), for the per-group
      form-function workflow (Kumar et al. 2026).
    * ``diffusion``, ``library`` (``hpmr_pin_power_diffusion_r16.npz``): the same
      pin-resolved core solved by DIFFUSION with out-scatter transport-corrected
      data (``diffusion-tco`` of tools/hpmr_pin_reference.py) -- not a transport
      reference; kept as the diffusion-vs-transport comparison of the asym1
      checks.

    Refine 16 is not mesh-converged: with the net absorption refine 32 gives k
    305, 269 and 303 pcm lower at 0, 90 and 180 deg, so the worth moves by
    57 pcm only.

    Pin power is kappa*Sigma_f*phi integrated over each fuel compact's exact
    footprint (radius ``R_FUEL``), normalized to mean 1 over the 1890 fuel
    pins. Pins are ordered as the fuel pins of :func:`hpmr_pin_layout` --
    assembly by assembly in ``HPMR_FUEL_SITES`` order, the fuel pins of
    :func:`~garnet.benchmarks.hpmr_assembly.vtb_pin_lattice` within each --
    which is also the order of ``reconstruct_pin_powers(...)[0][:, fuel]``
    flattened.
    """
    import os

    key = (method, absorption)
    if key not in _PIN_REFERENCE_FILES:
        raise ValueError(f"no pin-power reference for method={method!r}, "
                         f"absorption={absorption!r}; available: {sorted(_PIN_REFERENCE_FILES)}")
    label = state if isinstance(state, str) else f"{float(state):g}"
    path = os.path.join(os.path.dirname(__file__), "data", _PIN_REFERENCE_FILES[key])
    with np.load(path, allow_pickle=False) as d:
        angles = d["angles"]
        labels = ([str(x) for x in d["states"]] if "states" in d.files
                  else [f"{a:g}" for a in angles])
        if label not in labels:
            raise ValueError(f"no {method} pin-power reference ({absorption} absorption) "
                             f"for state {label}; available: {labels}")
        i = labels.index(label)
        angle = float(angles[i])
        drums = (d["drum_angles"][i].copy() if "drum_angles" in d.files
                 else np.full(12, angle))
        zones = None
        # zone data and SPH factors may cover only some states (zone_states)
        zone_states = ([str(x) for x in d["zone_states"]] if "zone_states" in d.files
                       else labels)
        if "sph_factors" in d.files and label in zone_states:
            from ..equivalence import zone_materials
            j = zone_states.index(label)
            # zone_<key> of garnet.equivalence.zone_material_arrays, per state
            arrays = {name[5:]: d[name][j] for name in d.files
                      if name.startswith("zone_") and name not in
                      ("zone_names", "zone_fuel", "zone_flux", "zone_volume", "zone_states")}
            zones = dict(names=tuple(str(x) for x in d["zone_names"]),
                         fuel=d["zone_fuel"].astype(bool),
                         flux=d["zone_flux"][j].copy(), volume=d["zone_volume"][j].copy(),
                         materials=zone_materials(arrays),
                         sph_factors=d["sph_factors"][j].copy(),
                         sph_node=str(d["sph_node"]))
        return PinPowerReference(
            angle=angle, k=float(d["k"][i]), pin_power=d["pin_power"][i].copy(),
            pin_xy=d["pin_xy"].copy(), pin_assembly=d["pin_assembly"].astype(np.int64),
            assembly_power=d["assembly_power"][i].copy(), provenance=str(d["provenance"]),
            state=label, drum_angles=drums, absorption=str(d["absorption"]),
            method=str(d["method"]),
            pin_rate_g=(d["pin_rate_g"][i].astype(float) if "pin_rate_g" in d.files else None),
            production=(float(d["production"][i]) if "production" in d.files else None),
            zones=zones)


def hpmr_sphdf_table():
    """The vendored SPH-DF table of the 2-D HP-MR in drum angle, as a
    :class:`garnet.equivalence.SphDfTable` on its node
    (:func:`garnet.benchmarks.hpmr.hpmr_sphdf_geometry`), and the node's zone
    map it was generated on: ``(table, region_map, provenance)``.

    Entries at 0, 45 and 180 deg (``hpmr_sphdf_tables_r16_net.npz``, float32):
    zone constants of the net-absorption refine-16 S_N reference collapsed on
    the node zones, SPH factors ``mu``, boundary factors ``gamma`` on the
    boundary zones ``bregs``, per-group pin form functions ``form`` (Kumar et
    al. 2026 Eq. 4) of the 1890 fuel compacts, and the reference and node k.
    Compare a node solve at another angle with
    ``hpmr_pin_power_reference(angle, absorption="net")`` (22.5 and 45 deg).
    """
    import os

    from ..equivalence import ZONE_KEYS, SphDfTable
    from .hpmr import hpmr_sphdf_geometry

    path = os.path.join(os.path.dirname(__file__), "data", "hpmr_sphdf_tables_r16_net.npz")
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"{path} is not vendored yet: generate the tables "
            "(tools/assess_sph_df_tables.py generate), then run "
            "tools/vendor_hpmr_pin_power_references.py sphdf <dir>")
    entries = {}
    with np.load(path, allow_pickle=False) as d:
        names, bregs = d["names"], d["bregs"].astype(np.int64)
        for a in d["angles"]:
            pre = f"a{float(a):g}_"
            e = {key: d[pre + key].astype(float) for key in ZONE_KEYS + ("mu", "gamma", "form")}
            e.update(has_kf=d[pre + "has_kf"].astype(bool), names=names, bregs=bregs,
                     k=float(d[pre + "k"]), k_ref=float(d[pre + "k_ref"]), converged=True)
            entries[float(a)] = e
        region_map, provenance = d["region_map"].astype(np.int64), str(d["provenance"])
    return SphDfTable(entries, hpmr_sphdf_geometry()), region_map, provenance


def _paint_heat_pipes(raster, pins, plane, materials, pin_materials, pipe_share):
    """Heat pipes and their shells in the beryllium ``plane`` above the fuel, at
    their exact areas; the blends are appended to ``materials``, their shares of
    heat pipe to ``pipe_share``."""
    from scipy.spatial import cKDTree

    from ..blend import blend_materials
    from ..pin_power import tri_cell_centroids, tri_cell_vertices
    from .hpmr import BE_REFLECTOR
    cells = np.argwhere(raster.material_map == FUEL)
    at = tuple(cells.T)
    V, tree = tri_cell_vertices(raster)[at], cKDTree(tri_cell_centroids(raster)[at])
    reach = _PIN_LAYERS["hp"][-1][0] + raster.side / np.sqrt(3.0)
    parts = np.zeros((len(cells), len(PIN_MATERIAL_NAMES)))
    for xy, kind in zip(pins.xy, pins.kind):
        if kind == "hp":
            for j in tree.query_ball_point(xy, reach):
                for material, f in pin_layer_fractions(V[j], xy, kind):
                    parts[j, material] += f
    blends = {}
    for j in np.flatnonzero(parts.sum(axis=1) > 1e-12):
        key = tuple(np.round(parts[j], 12))
        if key not in blends:
            blends[key] = len(materials)
            rest = max(1.0 - sum(key), 0.0)
            f = np.array((rest,) + key)
            if parts[j, HEATPIPE] > 0.0:
                pipe_share[len(materials)] = float(parts[j, HEATPIPE])
            materials.append(blend_materials([materials[BE_REFLECTOR], *pin_materials],
                                             f / f.sum(), name=f"pipe-blend-{len(blends)}"))
        plane[tuple(cells[j])] = blends[key]


def pin_hexagons(layout, sectors=12, core_rings=1, outer_rings=1, level="fuel"):
    """{site: [(vertices, material), ...]} of the fuel hexagons meshed along their pins, for
    :func:`garnet.drum_mesh.conform_drums`. ``level`` "below" the fuel: beryllium; "above": beryllium
    with the heat pipes and their walls."""
    from ..hexraster import point_sites
    from ..pin_mesh import pin_cells
    from .hpmr import BE_REFLECTOR, PITCH
    if level not in ("below", "fuel", "above"):
        raise ValueError(f"level must be 'below', 'fuel' or 'above', got {level!r}")
    xy, kinds = np.asarray(layout.xy, dtype=float), np.asarray(layout.kind)
    sites = np.column_stack(point_sites(xy, PITCH))
    out, pattern, same = {}, None, None
    for site in np.unique(sites, axis=0):
        own = (sites == site).all(axis=1)
        centre, kind = xy[own].mean(axis=0), kinds[own]
        if pattern is None or not np.allclose(xy[own] - centre, same[0], atol=1e-6):        # one pattern serves all
            pattern = pin_cells(xy[own] - centre, [[r for r, _ in _PIN_LAYERS[k]] for k in kind], (0.0, 0.0), PITCH,
                                sectors, core_rings, outer_rings)
            same = (xy[own] - centre,)
        cells = []
        for corners, p, region in pattern:
            held = GRAPHITE if region < 0 else _PIN_LAYERS[kind[p]][region][1]
            pipe = kind[p] == "hp" and region >= 0
            material = PIN_OFFSET + held if level == "fuel" or (level == "above" and pipe) else BE_REFLECTOR
            cells.append((corners + centre, material))
        out[tuple(int(v) for v in site)] = cells
    return out


def _extruded_pins(refine: int = 8, nz: int = 20, drum_angle_deg=0.0, **kwargs):
    """The pin-resolved core of :func:`build_hpmr2d_pins` extruded to 200 cm.

    As in :func:`garnet.benchmarks.hpmr_core.hpmr_problem`, the fueled length is
    160 cm with 20 cm beryllium axial reflectors above and below: there every
    cell of a fuel hex (pins, pin blends, the homogenized fuel slot) becomes
    ``be_reflector``, above the fuel with the heat pipes at their exact areas,
    and the central cell keeps its air. (Former geometry: no heat pipes there,
    and the central cell becomes ``be_reflector`` too.) The radial Be ring and the drums,
    B4C arc and its volume mixing included, run the full height. Vacuum on
    both z faces. ``nz`` must be a multiple of 10 so that layer boundaries
    fall on the core-reflector interfaces. Other keywords go to
    :func:`build_hpmr2d_pins`. Returns (problem, pins).
    """
    from .hpmr import AXIAL_REFLECTOR_HEIGHT, BE_REFLECTOR, CENTRAL, TOTAL_HEIGHT

    if nz % 10 != 0:
        raise ValueError("nz must be a multiple of 10 so layer boundaries "
                         "align with the 20 cm axial reflectors")
    p2d, pins = _plane_pins(refine=refine, drum_angle_deg=drum_angle_deg,
                                  **kwargs)
    materials, slot = list(p2d.materials), np.asarray(p2d.material_slot)
    sites = p2d.raster.material_map
    lower = np.array(p2d.material_map)
    lower[sites == FUEL] = BE_REFLECTOR
    upper = lower.copy()
    if _is_published(p2d.geometry):
        given = kwargs.get("pin_materials")
        if given is None:
            given = hpmr_pin_core_materials(
                kwargs.get("data", "g11"), kwargs.get("transport_correction"),
                kwargs.get("absorption", "net"))[1]
        pipe_share = dict(p2d.pipe_share)
        _paint_heat_pipes(p2d.raster, pins, upper, materials, given, pipe_share)
        slot = np.concatenate([slot, np.full(len(materials) - len(slot), BE_REFLECTOR)])
    else:
        pipe_share = p2d.pipe_share
        lower[sites == CENTRAL] = upper[sites == CENTRAL] = BE_REFLECTOR

    def extrude(a):
        return None if a is None else np.repeat(np.asarray(a)[..., None], nz, axis=3)

    mmap = extrude(p2d.material_map)
    zc = (np.arange(nz) + 0.5) * TOTAL_HEIGHT / nz
    mmap[..., zc < AXIAL_REFLECTOR_HEIGHT] = lower[..., None]
    mmap[..., zc > TOTAL_HEIGHT - AXIAL_REFLECTOR_HEIGHT] = upper[..., None]
    grid = TriGrid(shape=mmap.shape, side=p2d.grid.side, height=TOTAL_HEIGHT)
    problem = HpmrProblem(grid=grid, materials=materials, material_map=mmap,
                          active=mmap > 0, mask_bc="vacuum",
                          bc=("reflective", "reflective", "vacuum"),
                          kinetics=HPMR_KINETICS, drum_angle_deg=p2d.drum_angle_deg,
                          mix_material=extrude(p2d.mix_material),
                          mix_weight=extrude(p2d.mix_weight), raster=p2d.raster,
                          geometry=p2d.geometry, material_slot=slot, drum_rims=p2d.drum_rims,
                          pipe_share=pipe_share)
    return problem, pins


build_hpmr2d_pins = former_builder(_plane_pins, "build_hpmr2d_pins",
                                   "hpmr_problem(refine, drums=..., pins=True)")
build_hpmr3d_pins = former_builder(_extruded_pins, "build_hpmr3d_pins",
                                   "hpmr_problem(refine, layers, drums=..., pins=True)")


__all__ = ["HPMR_DRUM_STATES", "PIN_OFFSET", "PIN_CORE_MATERIAL_NAMES", "PinLayout",
           "PinPowerReference",
           "build_hpmr2d_pins", "build_hpmr3d_pins", "hpmr_pin_core_materials", "hpmr_pin_layout",
           "hpmr_pin_power_reference", "hpmr_sphdf_table", "R_FUEL"]
