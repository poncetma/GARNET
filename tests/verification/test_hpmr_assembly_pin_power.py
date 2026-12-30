"""Pin-resolved HP-MR assembly geometry and pin-power reconstruction.

The heterogeneous assembly (:mod:`garnet.benchmarks.hpmr_assembly`) is decoded
from the VTB Serpent deck, so the geometry has an independent check available:
the pin counts and radii must reproduce the assembly volume fractions recorded
separately in :mod:`garnet.benchmarks.hpmr`. Two sources agreeing is the test --
neither is fitted to the other.

The reconstruction side (:mod:`garnet.pin_power`) is pinned on the two things
that silently give wrong answers rather than errors: sampling the core flux in
the wrong coordinate frame, and pin positions that miss their own assembly.

Accuracy sections, each with its negative controls: the lattice form function
on the homogenized core against the library-absorption S_N reference (drums
in/out); its orientation on a drum state without symmetry (asym1, S_N
reference); the per-group form
functions with SPH (Kumar et al. 2026) against the net-absorption S_N
reference, with what in that workflow is circular stated next to it; and the
SPH-DF table in drum angle (tabulated at 0/45/180 deg) interpolated to 22.5
and 45 deg against the S_N references there.
"""

import functools

import numpy as np
import pytest

from garnet.drum_mesh import pure_absorber
from garnet.benchmarks.hpmr import FUEL as CORE_FUEL
from garnet.benchmarks.hpmr import (PITCH, _FUEL_SITES, build_hpmr2d,
                                   hpmr_materials_builtin)
from garnet.benchmarks.hpmr_assembly import (FUEL, HEATPIPE, HP_SHELL, MOD_SHELL,
                                            MODERATOR, N_FUEL, N_HP, N_MOD,
                                            PIN_MATERIAL_NAMES, PIN_PITCH,
                                            R_FUEL, R_HP, R_HP_SHELL, R_MOD,
                                            R_MOD_SHELL, build_hpmr_assembly2d,
                                            pin_fluxes, pin_layer_fractions,
                                            pin_materials_builtin, pin_powers,
                                            vtb_pin_lattice)
from garnet.hexraster import hex_site_xy
from garnet.pin_power import reconstruct_pin_powers, tri_cell_centroids

# Volume fractions recorded in hpmr.py, decoded independently of the pin map.
DOC_FRACTIONS = {"fuel_compact": 0.3193, "moderator": 0.0931,
                 "mod_shell": 0.0227, "heatpipe": 0.1765,
                 "hp_shell": 0.0383, "graphite": 0.3501}
ASSEMBLY_AREA = np.sqrt(3.0) / 2.0 * PITCH ** 2


def test_pin_counts_match_the_deck():
    _, kinds = vtb_pin_lattice()
    kinds = np.asarray(kinds)
    assert len(kinds) == N_FUEL + N_MOD + N_HP == 127
    assert (kinds == "fuel").sum() == N_FUEL
    assert (kinds == "mod").sum() == N_MOD
    assert (kinds == "hp").sum() == N_HP


def test_counts_and_radii_reproduce_the_documented_volume_fractions():
    """Six documented numbers from five geometric parameters -- not a fit."""
    pi = np.pi
    got = {
        "fuel_compact": N_FUEL * pi * R_FUEL ** 2,
        "moderator": N_MOD * pi * R_MOD ** 2,
        "mod_shell": N_MOD * pi * (R_MOD_SHELL ** 2 - R_MOD ** 2),
        "heatpipe": N_HP * pi * R_HP ** 2,
        "hp_shell": N_HP * pi * (R_HP_SHELL ** 2 - R_HP ** 2),
    }
    total = 0.0
    for name, area in got.items():
        frac = area / ASSEMBLY_AREA
        total += frac
        assert frac == pytest.approx(DOC_FRACTIONS[name], abs=5e-5)
    assert 1.0 - total == pytest.approx(DOC_FRACTIONS["graphite"], abs=5e-5)


def test_pins_fit_the_assembly_and_do_not_overlap():
    """The check that caught a wrong reconstructed pitch.

    Volume fractions depend only on counts and radii, so they cannot detect a
    wrong lattice spacing; packing can. An earlier reconstruction put the pins
    at PITCH/13 = 2.0578 cm, which overlaps a heat pipe (1.07) against a fuel
    compact (1.00) needing 2.070 cm between centres.
    """
    xy, kinds = vtb_pin_lattice()
    rad = np.array([{"fuel": R_FUEL, "mod": R_MOD_SHELL,
                     "hp": R_HP_SHELL}[k] for k in kinds])
    d = np.linalg.norm(xy[:, None, :] - xy[None, :, :], axis=2)
    np.fill_diagonal(d, np.inf)
    assert d.min() == pytest.approx(PIN_PITCH, abs=1e-9)
    assert d.min() >= R_HP_SHELL + R_FUEL

    # Every pin inside the assembly hexagon (apothem PITCH/2). vtb_pin_lattice
    # applies the deck's 30 deg rotation, so the cluster sits in the FLAT-X
    # hexagon -- face normals at 0, 60, 120 deg. Using the other orientation
    # puts the corner-direction extent (13.80 cm) against the apothem and the
    # check fails spuriously.
    apo = PITCH / 2.0
    ang = np.radians(60.0 * np.arange(6))
    n = np.column_stack([np.cos(ang), np.sin(ang)])
    assert (xy @ n.T).max(axis=1).max() + rad.max() < apo

    # and no overlap with the pins of a NEIGHBOURING assembly (the check that
    # catches a missing lattice rotation)
    A1 = np.array([PITCH, 0.0])
    A2 = PITCH * np.array([0.5, np.sqrt(3.0) / 2.0])
    worst = min(np.linalg.norm(xy[:, None, :] - (xy + di * A1 + dj * A2)[None],
                               axis=2).min()
                for di in (-1, 0, 1) for dj in (-1, 0, 1) if (di, dj) != (0, 0))
    assert worst >= 2.0 * R_HP_SHELL


@pytest.mark.parametrize("refine, tol", [(4, 8e-3), (8, 4e-3), (16, 1e-4)])
def test_meshed_volume_fractions_converge(refine, tol):
    """Volume mixing must converge; centroid assignment does not.

    Without mixing the heat-pipe fraction sat at a refinement-INDEPENDENT
    -0.0123, a structural bias rather than a resolution one. What remains is
    the two-constituent truncation of cells that hold three (max 0.0074 at
    refine 4, 0.0030 at 8, 5e-5 at 16).
    """
    p = build_hpmr_assembly2d(refine=refine)
    for name, ref in DOC_FRACTIONS.items():
        assert p.volume_fractions[name] == pytest.approx(ref, abs=tol)


def _analytic_fractions():
    pi = np.pi
    area = {"fuel_compact": N_FUEL * pi * R_FUEL ** 2,
            "moderator": N_MOD * pi * R_MOD ** 2,
            "mod_shell": N_MOD * pi * (R_MOD_SHELL ** 2 - R_MOD ** 2),
            "heatpipe": N_HP * pi * R_HP ** 2,
            "hp_shell": N_HP * pi * (R_HP_SHELL ** 2 - R_HP ** 2)}
    frac = {k: v / ASSEMBLY_AREA for k, v in area.items()}
    frac["graphite"] = 1.0 - sum(frac.values())
    return frac


@pytest.mark.parametrize("refine", [2, 4])
def test_cell_fractions_are_exact_at_any_refinement(refine):
    """Per-cell constituent areas are closed-form, so they sum to the analytic
    pin areas on any mesh. The former barycentric sampler used only the upright
    sub-triangle centroids: at refine 4 it put mod_shell at 0.0183 against
    0.0227 and hp_shell at 0.0278 against 0.0383."""
    p = build_hpmr_assembly2d(refine=refine)
    cf = p.cell_fractions.reshape(-1, len(PIN_MATERIAL_NAMES))
    np.testing.assert_allclose(cf.sum(axis=1), 1.0, atol=1e-12)
    assert cf.min() >= 0.0
    exact = _analytic_fractions()
    for i, name in enumerate(PIN_MATERIAL_NAMES):
        assert cf[:, i].mean() == pytest.approx(exact[name], rel=1e-12, abs=1e-14)
    # Every pin owns cells, and only covered cells are owned.
    owned = p.pin_index.reshape(-1) >= 0
    assert len(np.unique(p.pin_index.reshape(-1)[owned])) == N_FUEL + N_MOD + N_HP
    np.testing.assert_array_equal(owned, cf[:, 1:].sum(axis=1) > 0.0)


def test_pin_layer_fractions_closed_form():
    s = 0.2
    tri = np.array([[0.0, 0.0], [s, 0.0], [0.5 * s, 0.5 * np.sqrt(3.0) * s]])
    # wholly inside the fuel compact, wholly outside it
    assert pin_layer_fractions(tri, np.zeros(2), "fuel") == [(FUEL, pytest.approx(1.0))]
    assert pin_layer_fractions(tri, np.array([5.0, 0.0]), "fuel") == [(FUEL, 0.0)]
    # a triangle that contains a whole moderator pin sees disk and annulus areas
    big = 10.0 * np.array([[-1.0, -1.0], [2.0, -1.0], [-1.0, 2.0]])
    big_area = 0.5 * 30.0 * 30.0
    (m0, f0), (m1, f1) = pin_layer_fractions(big, np.zeros(2), "mod")
    assert (m0, m1) == (MODERATOR, MOD_SHELL)
    assert f0 * big_area == pytest.approx(np.pi * R_MOD ** 2, rel=1e-13)
    assert f1 * big_area == pytest.approx(np.pi * (R_MOD_SHELL ** 2 - R_MOD ** 2), rel=1e-12)
    # a triangle straddling the heat-pipe wall holds pipe, wall and graphite
    parts = dict(pin_layer_fractions(tri + np.array([-0.5 * s, R_HP - 0.05]),
                                     np.zeros(2), "hp"))
    assert 0.0 < parts[HEATPIPE] < 1.0 and 0.0 < parts[HP_SHELL] < 1.0
    assert sum(parts.values()) < 1.0


def test_builtin_materials_are_the_real_library():
    mats = pin_materials_builtin()
    assert len(mats) == 6
    assert mats[0].n_groups == 11
    fuel = mats[1]
    assert np.any(np.asarray(fuel.nu_sigma_f) > 0)
    assert fuel.kappa_fission is not None          # power needs kappa*Sigma_f
    # only the fuel compact is fissile / heat-producing
    for other in [mats[0]] + list(mats[2:]):
        assert not np.any(np.asarray(other.nu_sigma_f) > 0)
        assert other.kappa_fission is None


def test_form_functions_are_normalized_and_power_is_fuel_only():
    """The deprecated ownership edit (kept for old scripts): normalization,
    fuel-only power, and the DeprecationWarning that points to the footprint
    path."""
    p = build_hpmr_assembly2d(refine=3)
    rng = np.random.default_rng(0)
    G = p.materials[0].n_groups
    flux = rng.uniform(0.5, 1.5, (G,) + tuple(p.grid.shape))
    with pytest.warns(DeprecationWarning, match="footprint"):
        power, form = pin_powers(p, flux)
    phi, fform = pin_fluxes(p, flux)
    fuel = np.array([k == "fuel" for k in p.pin_kind])

    assert form[fuel].mean() == pytest.approx(1.0)
    assert np.allclose(fform[fuel].mean(axis=0), 1.0)
    # no power outside the fuel, whatever the flux
    assert np.all(power[~fuel] == 0.0)
    assert np.all(power[fuel] > 0.0)


def test_cell_centroids_match_the_rasters_own_frame():
    """A generic tri-lattice convention is rotated relative to the raster's;
    using it would silently sample the core flux from the wrong cells."""
    p = build_hpmr2d(refine=4, drum_angle_deg=180.0, absorber="polar")
    cen = tri_cell_centroids(p.raster)
    for (a, b, t) in [(3, 5, 0), (10, 12, 1), (20, 7, 0), (30, 30, 1)]:
        assert cen[a, b, t] == pytest.approx(p.raster.cell_centroid(a, b, t))


def test_every_pin_lands_in_its_own_fuel_assembly():
    p = build_hpmr2d(refine=6, drum_angle_deg=180.0, absorber="polar")
    cen = tri_cell_centroids(p.raster).reshape(-1, 2)
    mm = np.asarray(p.material_map).reshape(-1)
    sites = np.array([hex_site_xy(R, C, PITCH) for R, C in _FUEL_SITES])
    centres, _ = vtb_pin_lattice()
    pts = (sites[:, None, :] + centres[None, :, :]).reshape(-1, 2)
    d = np.linalg.norm(pts[:, None, :] - cen[None, :, :], axis=2)
    assert np.all(mm[d.argmin(axis=1)] == CORE_FUEL)


def test_reconstruction_is_shape_times_form():
    """P = S x f, with S sampled per pin -- not one scalar per assembly.

    This checks the reconstruction's construction only; its accuracy is
    test_pin_powers_against_sn_reference below, against the committed
    pin-resolved S_N reference. The fuel is the homogenized assembly (the
    flat-flux volume mix of the six pin materials, as in that test); before
    2026-12-04 it was the bare fuel compact (every fuel hexagon filled with
    it), which against the reference puts the drums-out pin RMS at 29.6 % and
    the assembly powers 33 % off.

    Measured with the flat mix (drums out, refine 4): within-assembly tilt
    (max - min) / mean 0.08-0.44 over the 30 assemblies (2026-12-30; former
    geometry 0.27-0.51, where the graphite in the centre steepened the flux). Broken on purpose: sampling every pin at its assembly centre
    (one flux value per assembly) gives zero tilt and fails the last
    assertion; ignoring the form function fails the first (10 % off; with
    the former np.allclose, whose atol exceeds every pin power, it passed).
    """
    from garnet import TriDiffusionEigenSolver
    from garnet.benchmarks.hpmr_core_pins import hpmr_pin_core_materials

    flat_mix = hpmr_pin_core_materials(absorption="library")[0][CORE_FUEL]
    core = build_hpmr2d(refine=4, drum_angle_deg=180.0, absorber="polar",
                        materials=hpmr_materials_builtin(flat_mix, transport_correction=None,
                                                         absorption="library"))
    r = TriDiffusionEigenSolver(core.grid, core.materials, core.material_map,
                                active=core.active, mask_bc=core.mask_bc,
                                mix_material=core.mix_material,
                                mix_weight=core.mix_weight).solve(tol_k=1e-8)
    sites = np.array([hex_site_xy(R, C, PITCH) for R, C in _FUEL_SITES])
    centres, kinds = vtb_pin_lattice()
    fuel = np.array([k == "fuel" for k in kinds])

    flat = np.ones(len(centres))
    p_flat, _ = reconstruct_pin_powers(
        core.raster, r.flux_numpy, core.materials, core.material_map, sites,
        centres, flat, pin_kind=kinds, mix_material=core.mix_material,
        mix_weight=core.mix_weight, active=core.active)
    form = np.linspace(0.9, 1.1, len(centres))
    p_form, _ = reconstruct_pin_powers(
        core.raster, r.flux_numpy, core.materials, core.material_map, sites,
        centres, form, pin_kind=kinds, mix_material=core.mix_material,
        mix_weight=core.mix_weight, active=core.active)

    # the form function enters as a pure per-pin multiplier. kappa*Sigma_f is
    # in J/cm (at most 1.0e-12 here), so np.allclose's default atol=1e-8
    # exceeded every pin power and the former check passed with the form
    # function ignored.
    np.testing.assert_allclose(p_form[:, fuel], p_flat[:, fuel] * form[fuel],
                               rtol=1e-12, atol=0.0)
    assert np.all(p_flat[:, ~fuel] == 0.0)
    # and the sampled shape actually varies across a single assembly
    tilt = np.ptp(p_flat[:, fuel], axis=1) / p_flat[:, fuel].mean(axis=1)
    assert tilt.min() > 0.05 and tilt.max() > 0.4


# --- accuracy against the pin-resolved S_N reference ---------------------------
#
# Reference: garnet.benchmarks.hpmr_core_pins.hpmr_pin_power_reference, the
# pin-resolved core (build_hpmr2d_pins, refine 16, every pin layer at its exact
# area) solved by anisotropic tri-S_N (P2, 4x16 angles) on a GH200, LIBRARY
# absorption -- the convention of the homogenized model below. 1890 fuel-pin
# powers per drum state, kappa*Sigma_f*phi over each compact's exact footprint.
# Published geometry since 2026-12-30.
#
# Model under test: the 11-group assembly-homogenized core at refine 4 (polar
# arc, diffusion, no SPH), pin powers by reconstruct_pin_powers (core power
# density at each pin centre x the form function of the infinite lattice).
# Fuel constants: the flat-flux volume mix of the six pin materials
# (hpmr_pin_core_materials' fuel slot, library absorption). The bare fuel
# compact (asm.materials[1], used as the fuel of every hexagon before
# 2026-12-04) has no moderator, and in the former geometry it put the
# assembly powers 33 % off with the drums out (pin RMS 29.6 %, flat form).
# Form function: the S_N lattice (hpmr_sn_homogenization, refine 2) edited
# exactly like the reference (kappa*Sigma_f*phi over each compact's exact
# footprint; the library equivalent is hpmr_assembly.lattice_form_functions).
# The deprecated garnet.benchmarks.hpmr_assembly.pin_powers -- power summed
# over the cells a pin "owns", base material only -- gives a form function
# dominated by the cell raster (spread 0.63-1.20 at lattice refine 2, up to
# 0.2 between symmetric pins at refine 3, where the footprint edit has 0.925-
# 1.074 and refine 2 and 3 agree to 0.01) and makes the drums-out pin RMS
# 14.6 % (lattice refine 2) instead of 4.2 %; it is kept
# only as a negative control.
#
# Measured (2026-12-30, CPU, see vv/verification/code-to-code/hpmr section "pinref"):
#   drums out (180): pin RMS 4.16 %, max 15.8 %, peak pin 1.9 %, assembly 4.2 %
#   drums in  (0)  : pin RMS 21.8 %, max 136 %,  peak pin 7.2 %, assembly 8.3 %
# (former geometry: 3.59, 13.7, 0.2, 3.4 % and 18.0, 120, 6.9, 6.8 %).
# Drums in, the error is that of diffusion on assembly constants without SPH
# next to a black absorber (the SPH audit: 23.6 % RMS / 142 % worst pin at
# refine 4 with zone constants, net absorption); it is pinned so that it cannot
# grow, not claimed as accuracy.

SN_REF_ANGLES = (180.0, 0.0)
# (pin RMS, pin max, |error at the reference peak pin|, assembly max), fractions.
# Bounds = measured + ~10 % of the measured value; every broken reconstruction
# of test_broken_reconstructions_fail exceeds a bound by at least 1.9x.
SN_REF_BOUNDS = {180.0: (0.0458, 0.175, 0.021, 0.0463),
                 0.0: (0.240, 1.50, 0.080, 0.092)}


def _lattice_form_functions(refine=2):
    """Form functions of the infinite lattice, (127,) each, mean 1 over the fuel
    pins: (footprint, ownership). ``footprint`` is kappa*Sigma_f*phi of an S_N
    lattice solve over each fuel compact's exact footprint (all 9 periodic
    images of the rhombic cell) -- the reference's edit; ``ownership`` is
    :func:`~garnet.benchmarks.hpmr_assembly.pin_powers` of the same flux, kept
    as a negative control."""
    import warnings

    from garnet.benchmarks.hpmr_assembly import FUEL as PIN_FUEL
    from garnet.pin_power import cell_footprints, footprint_flux

    h = _lattice_sn(refine)
    p = h["problem"]
    n = p.grid.shape[0]
    side = p.grid.side
    a1 = np.array([side, 0.0])
    a2 = np.array([0.5 * side, 0.5 * np.sqrt(3.0) * side])
    ii, jj = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    base = ii[..., None] * a2 + jj[..., None] * a1        # build_hpmr_assembly2d's frame
    V = np.empty((n, n, 2, 3, 2))
    V[:, :, 0] = base[:, :, None, :] + np.array([np.zeros(2), a1, a2])
    V[:, :, 1] = base[:, :, None, :] + np.array([a1, a2, a1 + a2])
    V = V.reshape(-1, 3, 2)
    fuel = np.array([k == "fuel" for k in p.pin_kind])
    xy = p.pin_centres[fuel]
    W = sum(cell_footprints(V, xy + di * n * a1 + dj * n * a2, R_FUEL)
            for di in (-1, 0, 1) for dj in (-1, 0, 1))
    assert np.allclose(np.asarray(W.sum(axis=1)).ravel(), np.pi * R_FUEL ** 2, rtol=1e-10)
    rate = footprint_flux(W, h["flux"]) @ np.asarray(p.materials[PIN_FUEL].kappa_fission)
    form = np.zeros(len(p.pin_kind))
    form[fuel] = rate / rate.mean()
    with warnings.catch_warnings():       # deprecated on purpose: the negative control
        warnings.simplefilter("ignore", DeprecationWarning)
        ownership = pin_powers(p, h["flux"])[1]
    return form, ownership


@functools.lru_cache(maxsize=None)
def _lattice_sn(refine):
    """S_N solve of the infinite pin lattice (hpmr_sn_homogenization), cached."""
    from garnet.benchmarks.hpmr import hpmr_sn_homogenization
    return hpmr_sn_homogenization(refine=refine, device="cpu")


def test_lattice_form_functions_match_the_footprint_edit():
    """hpmr_assembly.lattice_form_functions (the replacement of pin_powers)
    against the explicit footprint edit of _lattice_form_functions: built
    independently (library periodic images and frame vs the test's own), they
    must agree to round-off once collapsed with the homogenized kappa*Sigma_f.

    Broken on purpose: without the 8 periodic images (central rhombus only)
    compacts centred outside the rhombus get no footprint at all (row sums
    down to 0) and the normalized form changes at every fuel pin (up to
    100 %): both the row-sum check and the comparison fail, the comparison
    also when only lattice_form_functions loses the images.
    """
    from garnet.benchmarks.hpmr_assembly import (compact_footprints,
                                                lattice_form_functions)
    from garnet.pin_power import reconstruct_group_form_functions
    from garnet.power import fission_energy_xs

    h = _lattice_sn(2)
    p = h["problem"]
    fuel = np.array([k == "fuel" for k in p.pin_kind])
    W = compact_footprints(p)
    np.testing.assert_allclose(np.asarray(W.sum(axis=1)).ravel(), np.pi * R_FUEL ** 2,
                               rtol=1e-12)
    f = lattice_form_functions(p, h["flux"], h["assembly"])
    assert f.shape == (int(fuel.sum()), p.materials[0].n_groups)
    # Eq. 5 in the lattice itself: the homogenized solve's flux is flat
    kf, _ = fission_energy_xs([h["assembly"]])
    flat = np.asarray(h["flux"]).reshape(len(kf[0]), -1).mean(axis=1)
    collapsed = reconstruct_group_form_functions(
        f, np.zeros(len(f), dtype=np.int64), kf, flat[None, :] * np.pi * R_FUEL ** 2)
    form, _ = _lattice_form_functions()
    np.testing.assert_allclose(collapsed / collapsed.mean(), form[fuel], rtol=1e-12)
    # and it is a real shape (0.925-1.074), not a constant
    assert np.ptp(form[fuel]) > 0.1


def _homogenized_core_flux(angle):
    from garnet import TriDiffusionEigenSolver
    from garnet.benchmarks.hpmr_core_pins import hpmr_pin_core_materials

    flat_mix = hpmr_pin_core_materials(absorption="library")[0][CORE_FUEL]
    core = build_hpmr2d(refine=4, drum_angle_deg=angle, absorber="polar",
                        materials=hpmr_materials_builtin(flat_mix, transport_correction=None,
                                                         absorption="library"))
    r = TriDiffusionEigenSolver(core.grid, core.materials, core.material_map,
                                active=core.active, mask_bc=core.mask_bc,
                                mix_material=core.mix_material,
                                mix_weight=core.mix_weight,
                                device="cpu").solve(tol_k=1e-6, tol_source=1e-5)
    assert r.converged
    return core, r.flux_numpy


def _reconstruct(core, flux, form, mirror=False):
    """(1890,) fuel-pin powers, mean 1, in the reference's pin order.
    ``mirror`` (a deliberate defect) samples the core at (-x, y)."""
    centres, kinds = vtb_pin_lattice()
    sites = np.array([hex_site_xy(R, C, PITCH) for R, C in _FUEL_SITES])
    if mirror:
        sites, centres = sites * [-1.0, 1.0], centres * [-1.0, 1.0]
    power, _ = reconstruct_pin_powers(
        core.raster, flux, core.materials, core.material_map, sites, centres, form,
        pin_kind=kinds, mix_material=core.mix_material, mix_weight=core.mix_weight,
        active=core.active)
    fuel = np.array([k == "fuel" for k in kinds])
    p = power[:, fuel].ravel()
    return p / p.mean()


def _pin_errors(p, ref):
    """(pin RMS, pin max, |error at the reference peak pin|, assembly max)."""
    e = p / ref.pin_power - 1.0
    asm = p.reshape(len(ref.assembly_power), -1).mean(axis=1)
    return (float(np.sqrt((e ** 2).mean())), float(np.abs(e).max()),
            float(abs(e[ref.pin_power.argmax()])),
            float(np.abs(asm / ref.assembly_power - 1.0).max()))


def test_sn_pin_power_reference_is_consistent():
    """The committed reference: pin order, normalization, and its own balance."""
    from garnet.benchmarks.hpmr_core_pins import (hpmr_pin_layout,
                                                  hpmr_pin_power_reference)

    layout = hpmr_pin_layout()
    k = {}
    for angle in SN_REF_ANGLES:
        ref = hpmr_pin_power_reference(angle)
        k[angle] = ref.k
        # same pins, same order as the layout and as _reconstruct
        np.testing.assert_array_equal(ref.pin_xy, layout.xy[layout.fuel])
        np.testing.assert_array_equal(ref.pin_assembly, layout.assembly[layout.fuel])
        assert ref.pin_power.mean() == pytest.approx(1.0, abs=1e-12)
        assert ref.assembly_power.mean() == pytest.approx(1.0, abs=1e-12)
        # only the compacts fission, so each hexagon's power is its pins' sum
        np.testing.assert_allclose(ref.pin_power.reshape(30, -1).mean(axis=1),
                                   ref.assembly_power, rtol=1e-12)
        assert "published geometry" in ref.provenance
    # refine 16; 8084.5 pcm in the former geometry
    assert 1e5 * (1.0 / k[0.0] - 1.0 / k[180.0]) == pytest.approx(8970.7, abs=0.5)
    with pytest.raises(ValueError):
        hpmr_pin_power_reference(90.0)
    # the other states: same pins, own normalization
    for state, k_ref in ((22.5, 1.0022660), (45.0, 1.0145696), ("asym1", 1.0848628)):
        ref = hpmr_pin_power_reference(state)
        assert ref.k == pytest.approx(k_ref, abs=1e-7)
        np.testing.assert_array_equal(ref.pin_xy, layout.xy[layout.fuel])
        assert ref.pin_power.mean() == pytest.approx(1.0, abs=1e-12)
        np.testing.assert_allclose(ref.pin_power.reshape(30, -1).mean(axis=1),
                                   ref.assembly_power, rtol=1e-12)
    sn = hpmr_pin_power_reference("asym1")
    assert sn.method.startswith("sn") and sn.drum_angles[0] == 0.0 and sn.drum_angles[6] == 90.0
    # the S_N asym1 reference is not the diffusion one
    diff = hpmr_pin_power_reference("asym1", method="diffusion").pin_power / sn.pin_power - 1.0
    assert np.sqrt((diff ** 2).mean()) > 0.05


@pytest.fixture(scope="module")
def sn_reconstruction():
    """Lattice form function and refine-4 core fluxes, both drum states (~17 s)."""
    forms = _lattice_form_functions()
    return forms, {a: _homogenized_core_flux(a) for a in SN_REF_ANGLES}


@pytest.mark.parametrize("angle", SN_REF_ANGLES)
def test_pin_powers_against_sn_reference(sn_reconstruction, angle):
    """Reconstructed 11-group pin powers against the pin-resolved S_N reference."""
    from garnet.benchmarks.hpmr_core_pins import hpmr_pin_power_reference

    (form, _), cores = sn_reconstruction
    ref = hpmr_pin_power_reference(angle)
    got = _pin_errors(_reconstruct(*cores[angle], form), ref)
    for name, value, bound in zip(("pin RMS", "pin max", "peak pin", "assembly max"),
                                  got, SN_REF_BOUNDS[angle]):
        assert value <= bound, (angle, name, value, bound)


def _within_assembly_permutation(p, seed=1):
    rng = np.random.default_rng(seed)
    q = p.reshape(30, -1).copy()
    return np.stack([row[rng.permutation(len(row))] for row in q]).ravel()


def _one_scalar_per_assembly(core, flux, form, fuel):
    flat = _reconstruct(core, flux, np.where(fuel, 1.0, 0.0)).reshape(30, -1)
    p = flat.mean(axis=1, keepdims=True) * form[fuel][None, :]
    return (p / p.mean()).ravel()


BROKEN = ("unity form", "ownership form", "pins permuted", "other drum state",
          "one scalar per assembly")


@pytest.mark.parametrize("broken", BROKEN)
def test_broken_reconstructions_fail(sn_reconstruction, broken):
    """Negative controls: each defect must break a bound of the test above.

    Measured worst ratio to a bound (2026-12-30; the correct reconstruction
    is at 0.91): unity form 2.2 (drums-out peak pin 4.5 %, RMS 5.4 %);
    pin_powers' ownership form 19 (drums-out RMS 14.6 %); pins permuted within
    every assembly (seed 1) 3.8; the core flux of the other drum state 19; one
    scalar per assembly instead of the flux sampled at every pin 1.9 (drums-in
    RMS 46 % against 22 %). The former geometry gave 7.6 to 81, because its
    drums-out peak pin happened to agree to 0.2 %. Not caught on these two
    states: reversing the form function's pin order and sampling the flux at mirrored points x -> -x (both cores are
    mirror-symmetric); see test_orientation_defects_fail_on_the_asymmetric_state.
    """
    from garnet.benchmarks.hpmr_core_pins import hpmr_pin_power_reference

    (form, ownership), cores = sn_reconstruction
    fuel = np.array([k == "fuel" for k in vtb_pin_lattice()[1]])
    worst = 0.0
    for angle in SN_REF_ANGLES:
        core, flux = cores[angle]
        if broken == "unity form":
            p = _reconstruct(core, flux, np.where(fuel, 1.0, 0.0))
        elif broken == "ownership form":
            p = _reconstruct(core, flux, ownership)
        elif broken == "pins permuted":
            p = _within_assembly_permutation(_reconstruct(core, flux, form))
        elif broken == "other drum state":
            other = SN_REF_ANGLES[1 - SN_REF_ANGLES.index(angle)]
            p = _reconstruct(*cores[other], form)
        else:
            p = _one_scalar_per_assembly(core, flux, form, fuel)
        got = _pin_errors(p, hpmr_pin_power_reference(angle))
        worst = max(worst, max(g / b for g, b in zip(got, SN_REF_BOUNDS[angle])))
    assert worst > 1.5, (broken, worst)


# --- orientation: a drum state without symmetry --------------------------------
#
# With all 12 drums at one angle the core is mirror-symmetric (x -> -x maps
# the pin layout onto itself) and 3-fold symmetric, so sampling the flux at
# mirrored points or numbering the pins backwards can match a reference of
# such a state. asym1 (HPMR_DRUM_STATES: drum 1 in, drum 7 at 90 deg, the
# other ten out) leaves no symmetry. Reference: hpmr_pin_power_reference(
# "asym1"), the same refine-16 S_N solve as the 0/180 references (library
# absorption). The pin-resolved DIFFUSION solve of the same core is kept
# (method="diffusion"). Against S_N the error is dominated, as at 0 deg, by diffusion on
# assembly constants next to the inserted drum: pinned so that it cannot
# grow, not claimed as accuracy.

ASYM_STATE = "asym1"
# (pin RMS, pin max, |error at the reference peak pin|, assembly max).
# Measured (2026-12-30): 8.66 %, 155 %, 5.5 %, 13.5 % (former geometry 6.82 %,
# 133 %, 0.74 %, 11.0 %); bounds = measured + ~10 %.
ASYM_BOUNDS = (0.0953, 1.70, 0.060, 0.148)


def _orientation_variants(core, flux, form):
    """The reconstruction and its orientation defects, (1890,) each."""
    fuel = form > 0
    p = _reconstruct(core, flux, form)
    reversed_form = form.copy()
    reversed_form[fuel] = form[fuel][::-1]
    per_asm = p.reshape(30, -1)
    return {"model": p,
            "mirrored sampling": _reconstruct(core, flux, form, mirror=True),
            "pin vector reversed": p[::-1],
            "pins reversed within assemblies": per_asm[:, ::-1].ravel(),
            "form pin order reversed": _reconstruct(core, flux, reversed_form)}


@pytest.fixture(scope="module")
def asym_reconstruction(sn_reconstruction):
    from garnet.benchmarks.hpmr_core_pins import HPMR_DRUM_STATES

    (form, _), cores = sn_reconstruction
    core, flux = _homogenized_core_flux(np.array(HPMR_DRUM_STATES[ASYM_STATE]))
    out = _orientation_variants(core, flux, form)
    # a deliberate defect: the core flux of another drum state (all out)
    out["other drum state"] = _reconstruct(*cores[180.0], form)
    return out


def test_pin_powers_asymmetric_state(asym_reconstruction):
    """Reconstruction on the state without symmetry, against its S_N
    reference (see the section comment)."""
    from garnet.benchmarks.hpmr_core_pins import hpmr_pin_power_reference

    ref = hpmr_pin_power_reference(ASYM_STATE)
    assert np.isnan(ref.angle) and ref.drum_angles[0] == 0.0 and ref.drum_angles[6] == 90.0
    got = _pin_errors(asym_reconstruction["model"], ref)
    for name, value, bound in zip(("pin RMS", "pin max", "peak pin", "assembly max"),
                                  got, ASYM_BOUNDS):
        assert value <= bound, (name, value, bound)


@pytest.mark.parametrize("defect", ["mirrored sampling", "pin vector reversed",
                                    "pins reversed within assemblies", "other drum state"])
def test_orientation_defects_fail_on_the_asymmetric_state(asym_reconstruction, defect):
    """Each orientation defect must break an ASYM_BOUNDS bound by a margin.

    Measured worst ratio to a bound (2026-12-30): sampling at (-x, y) 12
    (assembly error 118 %, RMS 52 %); the whole pin vector reversed 12; the pins
    reversed within every assembly 2.8 (peak pin 17 %, RMS 26 %); the core flux
    of the all-out state 6.3 (assembly 94 %). At the mirror-symmetric 0/180 deg
    states the mirror is invisible. Not caught here either: the lattice form
    function's pin order reversed (0.98; the infinite-lattice form is nearly
    symmetric, so the defect is physically almost a no-op).
    """
    from garnet.benchmarks.hpmr_core_pins import hpmr_pin_power_reference

    ref = hpmr_pin_power_reference(ASYM_STATE)
    got = _pin_errors(asym_reconstruction[defect], ref)
    assert max(g / b for g, b in zip(got, ASYM_BOUNDS)) > 2.0, (defect, got)


# --- per-group form functions + SPH (Kumar et al. 2026) against the net S_N ---
#
# The assembly-level workflow of garnet.pin_power (Kumar et al., Ann. Nucl.
# Energy 230 (2026) 112111, Eqs. 4-5) on the 2-D HP-MR: zone constants of the
# pin-resolved reference (35 assembly zones, out-scatter transport-corrected
# collapse), fixed-k SPH factors on the 30 fuel zones of a refine-4 node raster
# (volume-mixed arc), the node's flux integrated over every compact's exact
# footprint, and per-pin, per-group form functions
#     f_{p,g} = R^ref_{p,g} / (kappa~Sigma_f,{z(p),g} Phi_{p,g}),
#     P_p     = sum_g f_{p,g} kappa~Sigma_f,{z(p),g} Phi_{p,g}.
# Reference and data: hpmr_pin_power_reference(angle, absorption="net"), the
# net-absorption refine-16 S_N solve of the published geometry (request 0248)
# with its per-group pin rates, zone data and the SPH factors
# (tools/vendor_hpmr_pin_power_references.py).
#
# What is circular, and what is not. The SPH factors and the form functions
# are built FROM the reference they are compared with:
#   * the SPH-corrected node reproduces k and every fuel-zone rate of the
#     reference by construction (fixed-k SPH; k is an input). Checked here only
#     as a regression of the vendored factors against the live node model;
#   * Eq. 5 applied to the Eq. 4 form functions of the same state returns
#     the reference pin rates for ANY positive coarse flux. The 0.00 % / 0.00 %
#     "pin RMS / max at the tabulated angles" of the SPH audit is this identity,
#     not an accuracy; checked here as construction only.
# Not circular:
#   * hold-out by symmetry: the core with all drums equal is symmetric under
#     120 deg rotation (the pin layout is D3). Form functions built from the
#     reference in ONE 120-deg sector (10 assemblies, 630 pins) are carried to
#     the other two sectors by the rotation and applied there to the node's
#     own flux. This tests that f is attached to the right physical pin, group
#     and zone, and that the reference and node footprints share a frame --
#     none of which the identity sees. Its floor is the reference's own 120-deg
#     asymmetry (S_N quadrature: 0.15 % RMS, 0.58 % max); it does not test SPH
#     (form functions absorb a consistent coarse-model error: without SPH the
#     hold-out is the same, measured on the former geometry).
#   * f = 1 (the SPH-corrected node's own flux over each footprint): the
#     intra-assembly shape of the coarse solve, which SPH does not constrain.
#   * drum-state sensitivity: the node flux of the other drum state misses by
#     39-79 % RMS (negative control).
# SPH-DF and interpolation between table angles: the SPH-DF section below. A
# mirrored node frame (x -> -x is a symmetry of the 0/180 cores, so every
# check above passes it) is caught on the asymmetric state asym1 against its
# net S_N reference (test_kumar_footprint_orientation_on_the_asymmetric_state).

KUMAR_ANGLES = (0.0, 180.0)
NODE_TOL = dict(tol_k=1e-10, tol_source=1e-9)


def _zone_solve(core, zones, materials):
    """Refine-4 node solve on the zone materials: (flux, k)."""
    from garnet import TriDiffusionEigenSolver

    r = TriDiffusionEigenSolver(core.grid, materials, zones.region_map, active=core.active,
                                mask_bc=core.mask_bc, mix_material=zones.mix_region_map,
                                mix_weight=core.mix_weight, device="cpu").solve(
        wielandt_shift=0.3, **NODE_TOL)
    assert r.converged
    return r.flux_numpy, r.k_eff


def _kumar_state(angle, frame_shift=None):
    """Node model of one drum state with the vendored SPH factors applied."""
    from garnet import apply_sph_factors, region_average
    from garnet.benchmarks.hpmr import hpmr_assembly_zones
    from garnet.benchmarks.hpmr_core_pins import hpmr_pin_power_reference
    from garnet.pin_power import footprint_flux, pin_footprints
    from garnet.power import fission_energy_xs

    ref = hpmr_pin_power_reference(angle, absorption="net")
    zd = ref.zones
    # zone constants: the rim cells of a drum count as its body (pure_absorber)
    core = pure_absorber(build_hpmr2d(refine=4, drum_angle_deg=angle, absorber="polar"))
    zones = hpmr_assembly_zones(core)
    assert tuple(zones.names) == zd["names"]
    corrected = apply_sph_factors(zd["materials"], zd["sph_factors"])
    flux, k = _zone_solve(core, zones, corrected)
    W = pin_footprints(core.raster, ref.pin_xy, R_FUEL)
    # each pin's zone from the node cells it covers, not from the layout
    cells = np.asarray(W.argmax(axis=1)).ravel()
    zone_of_pin = zones.region_map.reshape(-1)[cells]
    table, key = fission_energy_xs(corrected)
    return dict(ref=ref, core=core, zones=zones, corrected=corrected, flux=flux, k=k, W=W,
                zone_of_pin=zone_of_pin, table=table, phi=footprint_flux(W, flux),
                zone_flux=region_average(flux, zones.region_map,
                                         cell_volume=core.grid.cell_volume,
                                         mix_material=zones.mix_region_map,
                                         mix_weight=core.mix_weight))


@pytest.fixture(scope="module")
def kumar():
    """Both drum states of the SPH-corrected refine-4 node (~10 s)."""
    return {a: _kumar_state(a) for a in KUMAR_ANGLES}


def _sector_source():
    """For every fuel pin, the pin of sector 0 (assembly centres at azimuth
    0-120 deg) it is the image of under a rotation by 0, 120 or 240 deg;
    and the sector-0 mask."""
    from scipy.spatial import cKDTree

    from garnet.benchmarks.hpmr_core_pins import hpmr_pin_layout

    layout = hpmr_pin_layout()
    xy = layout.xy[layout.fuel]
    asm = layout.assembly[layout.fuel]
    tree = cKDTree(xy)
    sites = np.array([hex_site_xy(R, C, PITCH) for R, C in _FUEL_SITES])
    sector = (np.floor(np.degrees(np.arctan2(sites[:, 1], sites[:, 0]) + 1e-9) % 360.0
                       / 120.0)).astype(int)[asm]
    src = np.arange(len(xy))
    for k in (1, 2):
        t = np.radians(120.0 * k)
        rot = np.array([[np.cos(t), np.sin(t)], [-np.sin(t), np.cos(t)]])
        dist, image = tree.query(xy @ rot)          # image[q] = pin at R_k xy[q]
        assert dist.max() < 1e-9                    # the layout is 3-fold symmetric
        pre = np.empty_like(image)
        pre[image] = np.arange(len(xy))
        src = np.where(sector == k, pre, src)
    assert np.all(sector[src] == 0)
    return src, sector == 0


def _normalized_errors(p, ref_rate, mask=None):
    """(pin RMS, pin max) of p / ref_rate after normalizing both to mean 1."""
    e = (p / p.mean()) / (ref_rate / ref_rate.mean()) - 1.0
    e = e if mask is None else e[mask]
    return float(np.sqrt((e ** 2).mean())), float(np.abs(e).max())


def test_kumar_net_reference_is_consistent():
    """The vendored net file: pin order, its own normalizations, the per-group
    rates summing to the stored pin powers, and the zone data."""
    from garnet.benchmarks.hpmr_core_pins import (hpmr_pin_layout,
                                                  hpmr_pin_power_reference)

    layout = hpmr_pin_layout()
    for angle in KUMAR_ANGLES:
        ref = hpmr_pin_power_reference(angle, absorption="net")
        assert ref.absorption == "net" and "published geometry" in ref.provenance
        np.testing.assert_array_equal(ref.pin_xy, layout.xy[layout.fuel])
        rate = ref.pin_rate_g.sum(axis=1)
        np.testing.assert_allclose(rate / rate.mean(), ref.pin_power, rtol=1e-6)
        np.testing.assert_allclose(ref.pin_power.reshape(30, -1).mean(axis=1),
                                   ref.assembly_power, rtol=1e-12)
        assert len(ref.zones["names"]) == 35 and ref.zones["fuel"].sum() == 30
    k0 = hpmr_pin_power_reference(0.0, absorption="net").k
    k180 = hpmr_pin_power_reference(180.0, absorption="net").k
    assert 1e5 * (1.0 / k0 - 1.0 / k180) == pytest.approx(9443.7, abs=0.5)


@pytest.mark.parametrize("angle", KUMAR_ANGLES)
def test_kumar_sph_node_reproduces_the_reference_zone_rates(kumar, angle):
    """Regression of the vendored SPH factors against the live node model.

    Circular by design (the factors were solved for this): k equals the
    reference k and mu * Phi equals the reference flux of every fuel zone and
    group up to one common level. Measured (2026-12-30): |dk| 2.6e-11 (0 deg)
    and 8.1e-11 (180 deg); fuel-zone spread of log(phi_ref / mu Phi) 1.8e-8
    and 1.5e-7 (the factor solve's tolerance is 1e-7). The uncorrected zones
    are not reproduced (largest |log| mismatch per zone 0.18-1.5: central,
    Be reflector, drum Be, drum absorber), so the check is not vacuous. Fixed-k
    SPH on the fuel only distorts the fuel factors (thermal 0.21-0.27 drums
    in), as the control-drums skill warns; SPH-DF is the supported method and
    is not testable from the stored data. Broken on purpose
    (test_kumar_broken_workflows): no SPH misses k by 2665 / 512 pcm (drums
    in / out), the other state's factors by 2397 / 5227 pcm; the node with the
    rim cells' own weights (no pure_absorber) by 92 / 1.6 pcm.
    """
    s = kumar[angle]
    zd = s["ref"].zones
    assert abs(s["k"] - s["ref"].k) < 1e-7
    fuel = zd["fuel"]
    ratio = np.log(zd["flux"][fuel] / (zd["sph_factors"][fuel] * s["zone_flux"][fuel]))
    assert np.ptp(ratio) < 1e-6
    level = ratio.mean()
    rest = ~fuel & (s["zone_flux"] > 0).all(axis=1)        # the void has no flux
    other = np.log(zd["flux"][rest] / s["zone_flux"][rest]) - level
    assert np.abs(other).max(axis=1).min() > 0.1


@pytest.mark.parametrize("angle", KUMAR_ANGLES)
def test_kumar_generation_identity(kumar, angle):
    """Construction only (circular): Eq. 5 of the Eq. 4 form functions of the
    same state returns the reference pin rates, whatever the coarse flux --
    the source of the SPH audit's 0.00 % at the table angles."""
    from garnet.pin_power import group_form_functions, reconstruct_group_form_functions

    s = kumar[angle]
    ref = s["ref"]
    f = group_form_functions(ref.pin_rate_g, s["zone_of_pin"], s["table"], s["phi"])
    back = reconstruct_group_form_functions(f, s["zone_of_pin"], s["table"], s["phi"])
    np.testing.assert_allclose(back, ref.pin_rate_g.sum(axis=1), rtol=1e-12)
    # the same for an unrelated positive flux: nothing about the node is tested
    noise = s["phi"] * np.random.default_rng(0).uniform(0.5, 2.0, s["phi"].shape)
    f = group_form_functions(ref.pin_rate_g, s["zone_of_pin"], s["table"], noise)
    back = reconstruct_group_form_functions(f, s["zone_of_pin"], s["table"], noise)
    np.testing.assert_allclose(back, ref.pin_rate_g.sum(axis=1), rtol=1e-12)


# (pin RMS, pin max) of the hold-out sectors, fractions. Measured (2026-12-30):
# 0.098 % / 0.643 % drums in, 0.082 % / 0.591 % out. The floor is the
# reference's own 120-deg asymmetry over the same pins (S_N quadrature and
# raster): 0.142 % / 0.579 % in, 0.151 % / 0.545 % out; the bounds are 1.5x
# that floor, since a reconstruction cannot be held to a symmetry its
# reference lacks. Every defect of test_kumar_broken_workflows exceeds them
# by 5.9x or more.
HOLDOUT_BOUNDS = {0.0: (0.0021, 0.0087), 180.0: (0.0023, 0.0082)}
# (pin RMS, pin max, assembly max) of f = 1, fractions. Measured: 18.87 % /
# 112.5 % / 0.460 % drums in, 4.23 % / 10.1 % / 0.902 % out; bounds = measured + ~10 %.
UNITY_BOUNDS = {0.0: (0.208, 1.24, 0.0051), 180.0: (0.0466, 0.111, 0.0099)}


def _holdout(s, src, gen, phi=None, f_map=None, table=None, zone_of_pin=None):
    from garnet.pin_power import group_form_functions, reconstruct_group_form_functions

    phi = s["phi"] if phi is None else phi
    table = s["table"] if table is None else table
    zp = s["zone_of_pin"] if zone_of_pin is None else zone_of_pin
    rate = s["ref"].pin_rate_g
    f = group_form_functions(rate, s["zone_of_pin"], s["table"], s["phi"])
    f = f[src] if f_map is None else f_map(f)
    p = reconstruct_group_form_functions(f, zp, table, phi)
    return _normalized_errors(p, rate.sum(axis=1), ~gen)


def _unity(s, phi=None, table=None):
    phi = s["phi"] if phi is None else phi
    table = s["table"] if table is None else table
    p = (table[s["zone_of_pin"]] * phi).sum(axis=1)
    rate = s["ref"].pin_rate_g.sum(axis=1)
    rms, mx = _normalized_errors(p, rate)
    a, ar = p.reshape(30, -1).sum(axis=1), rate.reshape(30, -1).sum(axis=1)
    return rms, mx, float(np.abs((a / a.mean()) / (ar / ar.mean()) - 1.0).max())


@pytest.mark.parametrize("angle", KUMAR_ANGLES)
def test_kumar_form_functions_hold_out_by_symmetry(kumar, angle):
    """Form functions of sector 0 predict the pins of the other two sectors.

    Not circular: no reference pin of the compared sectors enters the form
    functions applied there. Bounds HOLDOUT_BOUNDS (justification there); the
    reference's own 120-deg asymmetry is checked to stay below them, since it
    is the floor of the hold-out.
    """
    s = kumar[angle]
    src, gen = _sector_source()
    rms, mx = _holdout(s, src, gen)
    b_rms, b_max = HOLDOUT_BOUNDS[angle]
    assert rms <= b_rms and mx <= b_max, (angle, rms, mx)
    rate = s["ref"].pin_rate_g.sum(axis=1)
    floor = _normalized_errors(rate[src], rate, ~gen)
    assert floor[0] <= b_rms and floor[1] <= b_max, floor


@pytest.mark.parametrize("angle", KUMAR_ANGLES)
def test_kumar_unity_form_shape(kumar, angle):
    """f = 1: the SPH-corrected node's own intra-assembly shape against the
    reference (not constrained by SPH). Regression bounds UNITY_BOUNDS:
    drums in it is poor (diffusion on assembly zones next to the black arcs),
    and is pinned so that it cannot grow, not claimed as accuracy."""
    got = _unity(kumar[angle])
    for v, b in zip(got, UNITY_BOUNDS[angle]):
        assert v <= b, (angle, got, UNITY_BOUNDS[angle])


KUMAR_BROKEN = ("local pin index instead of the rotation", "node flux of the other state",
                "form-function groups reversed", "node groups reversed",
                "zone of pin shifted by one assembly", "node frame shifted 0.5 cm",
                "no SPH", "SPH factors of the other state")


def _broken_metrics(states, angle, broken, src, gen):
    """Worst ratio to a bound of the hold-out, f = 1 and k checks with one
    deliberate defect, and the metrics: (ratio, dict)."""
    from garnet import apply_sph_factors
    from garnet.pin_power import footprint_flux, pin_footprints
    from garnet.power import fission_energy_xs

    s = states[angle]
    other = states[KUMAR_ANGLES[1 - KUMAR_ANGLES.index(angle)]]
    m = {}
    if broken == "local pin index instead of the rotation":
        asm = np.repeat(np.arange(30), len(src) // 30)
        first = np.searchsorted(asm, np.arange(30))
        local = np.arange(len(src)) - first[asm]
        m["holdout"] = _holdout(s, src, gen, f_map=lambda f: f[first[asm[src]] + local])
    elif broken == "node flux of the other state":
        m["holdout"] = _holdout(s, src, gen, phi=other["phi"], table=other["table"])
        m["unity"] = _unity(s, phi=other["phi"], table=other["table"])
    elif broken == "form-function groups reversed":
        m["holdout"] = _holdout(s, src, gen, f_map=lambda f: f[src][:, ::-1])
    elif broken == "node groups reversed":
        m["holdout"] = _holdout(s, src, gen, phi=s["phi"][:, ::-1])
    elif broken == "zone of pin shifted by one assembly":
        m["holdout"] = _holdout(s, src, gen, zone_of_pin=np.roll(s["zone_of_pin"], 63))
    elif broken == "node frame shifted 0.5 cm":
        W = pin_footprints(s["core"].raster, s["ref"].pin_xy + [0.5, 0.0], R_FUEL)
        phi = footprint_flux(W, s["flux"])
        # generated and applied with the same shifted frame: only the
        # hold-out can see it
        shifted = dict(s, phi=phi)
        m["holdout"] = _holdout(shifted, src, gen)
    elif broken in ("no SPH", "SPH factors of the other state"):
        zd = s["ref"].zones
        mats = (zd["materials"] if broken == "no SPH" else
                apply_sph_factors(zd["materials"], other["ref"].zones["sph_factors"]))
        flux, k = _zone_solve(s["core"], s["zones"], mats)
        table, _ = fission_energy_xs(mats)
        m["dk"] = (abs(k - s["ref"].k),)
        m["unity"] = _unity(s, phi=footprint_flux(s["W"], flux), table=table)
    else:
        raise ValueError(broken)
    bounds = dict(holdout=HOLDOUT_BOUNDS[angle], unity=UNITY_BOUNDS[angle], dk=(1e-7,))
    ratio = max(v / b for key, vals in m.items() for v, b in zip(vals, bounds[key]))
    return ratio, m


@pytest.mark.parametrize("broken", KUMAR_BROKEN)
def test_kumar_broken_workflows(kumar, broken):
    """Negative controls: each defect breaks a bound of the checks above by a
    factor > 3 at one drum state at least.

    Measured worst ratio to a bound, the higher drum state (2026-12-30): form
    functions moved by local pin index instead of the rotation 254;
    node flux of the other state 376; form-function groups reversed 87;
    node groups reversed 73; zone of pin shifted by one assembly
    56; node footprints shifted 0.5 cm in x (frame) 19; no SPH and
    the other state's SPH factors 1e5-5e5 (k). Not caught here: footprints
    sampled at (-x, y) (mirror-symmetric states); see
    test_kumar_mirrored_footprints_fail_on_the_asymmetric_state.
    """
    src, gen = _sector_source()
    worst = max(_broken_metrics(kumar, a, broken, src, gen)[0] for a in KUMAR_ANGLES)
    assert worst > 3.0, (broken, worst)


# --- orientation of the Kumar footprint path: asym1 ----------------------------
#
# Form functions tabulated at drums out (180 deg: net S_N reference, its
# SPH-corrected node) applied to the node of asym1 (drum 1 in, drum 7 at 90
# deg, the rest out), built from the same SPH-corrected zone constants, and
# compared with the asym1 net-absorption S_N reference
# (hpmr_pin_power_reference("asym1", absorption="net"); same
# absorption convention as the node). The form functions, zone constants and
# SPH factors are those of another drum state, and drum 1 is inserted, so the
# error is that of the drums-in diffusion node next to a black arc (f = 1 at
# 0 deg: 19 % RMS): pinned so that it cannot grow, and a check that only a
# correctly oriented footprint passes (at 0/180 deg x -> -x maps the core
# onto itself, here it moves the inserted drum to the other side).

# (pin RMS, pin max, assembly max), fractions. Measured (2026-12-30, CPU):
# 9.77 %, 185 %, 16.9 %; bounds = measured + ~10 %. (Former geometry: 6.92 %,
# 156 %, 12.2 %.)
KUMAR_ASYM_BOUNDS = (0.1075, 2.04, 0.186)


def _kumar_asym_pins(s180, mirror_generation=False, mirror_application=False):
    """(1890,) asym1 pin powers from the 180-deg form functions. ``mirror_*``
    (deliberate defects) build the node footprints at (-x, y) when generating
    the form functions (180 deg) or when applying them (asym1)."""
    from garnet.benchmarks.hpmr import hpmr_assembly_zones
    from garnet.benchmarks.hpmr_core_pins import HPMR_DRUM_STATES
    from garnet.pin_power import (footprint_flux, group_form_functions,
                                  pin_footprints, reconstruct_group_form_functions)

    key = "_asym_node"
    if key not in s180:
        core = pure_absorber(build_hpmr2d(
            refine=4, drum_angle_deg=np.array(HPMR_DRUM_STATES[ASYM_STATE]),
            absorber="polar"))
        zones = hpmr_assembly_zones(core)
        flux, _ = _zone_solve(core, zones, s180["corrected"])
        s180[key] = (core, zones, flux)
    core, zones, flux = s180[key]

    def frame(c, z, mirror):
        xy = s180["ref"].pin_xy * ([-1.0, 1.0] if mirror else [1.0, 1.0])
        W = pin_footprints(c.raster, xy, R_FUEL)
        return W, z.region_map.reshape(-1)[np.asarray(W.argmax(axis=1)).ravel()]

    Wg, zg = ((s180["W"], s180["zone_of_pin"]) if not mirror_generation
              else frame(s180["core"], s180["zones"], True))
    f = group_form_functions(s180["ref"].pin_rate_g, zg, s180["table"],
                             footprint_flux(Wg, s180["flux"]))
    Wa, za = frame(core, zones, mirror_application)
    return reconstruct_group_form_functions(f, za, s180["table"], footprint_flux(Wa, flux))


def _asym_errors(p, ref):
    """(pin RMS, pin max, assembly max) of normalized pin powers against ref."""
    p = p / p.mean()
    e = p / ref.pin_power - 1.0
    asm = p.reshape(len(ref.assembly_power), -1).mean(axis=1)
    return (float(np.sqrt((e ** 2).mean())), float(np.abs(e).max()),
            float(np.abs(asm / ref.assembly_power - 1.0).max()))


def test_kumar_footprint_orientation_on_the_asymmetric_state(kumar):
    """The Kumar path with correctly oriented footprints stays within
    KUMAR_ASYM_BOUNDS of the asym1 net S_N reference (section comment)."""
    from garnet.benchmarks.hpmr_core_pins import hpmr_pin_power_reference

    ref = hpmr_pin_power_reference(ASYM_STATE, absorption="net")
    got = _asym_errors(_kumar_asym_pins(kumar[180.0]), ref)
    for name, value, bound in zip(("pin RMS", "pin max", "assembly max"), got,
                                  KUMAR_ASYM_BOUNDS):
        assert value <= bound, (name, got, KUMAR_ASYM_BOUNDS)


@pytest.mark.parametrize("mirror", ["application", "generation and application",
                                    "node flux of the all-out state"])
def test_kumar_mirrored_footprints_fail_on_the_asymmetric_state(kumar, mirror):
    """Negative control: node footprints at (-x, y), or the node flux of the
    wrong drum state, break a KUMAR_ASYM_BOUNDS bound by a factor > 3.

    Measured worst ratio to a bound (2026-12-30): mirrored when
    applying the form functions 7.1x (assembly error 133 %, pin RMS 56 %),
    mirrored in both generation and application 7.2x; the 180-deg node flux
    instead of the asym1 one 5.8x (assembly 108 %). Mirrored at generation
    only passes (9.89 % RMS, 0.93x): the 180-deg state is mirror-symmetric,
    which is why the 0/180 checks cannot see this defect. 
    """
    from garnet.benchmarks.hpmr_core_pins import hpmr_pin_power_reference
    from garnet.pin_power import group_form_functions, reconstruct_group_form_functions

    ref = hpmr_pin_power_reference(ASYM_STATE, absorption="net")
    s = kumar[180.0]
    if mirror == "node flux of the all-out state":
        f = group_form_functions(s["ref"].pin_rate_g, s["zone_of_pin"], s["table"], s["phi"])
        p = reconstruct_group_form_functions(f, s["zone_of_pin"], s["table"], s["phi"])
    else:
        p = _kumar_asym_pins(s, mirror_generation=(mirror != "application"),
                             mirror_application=True)
    got = _asym_errors(p, ref)
    assert max(g / b for g, b in zip(got, KUMAR_ASYM_BOUNDS)) > 3.0, (mirror, got)


@pytest.mark.slow
@pytest.mark.parametrize("angle", KUMAR_ANGLES)
def test_kumar_sph_factors_are_reproducible(angle):
    """The vendored SPH factors are what sph_correct returns today on the
    same node, zone data and settings (tools/vendor_hpmr_pin_power_references.py:
    fixed k, fuel zones, tol 1e-7). On 2026-12-30 a cluster node missed the
    former rtol of 1e-5 by 2.5 % at 0 deg: a residual of 1e-7 settles the
    thermal factors to about 1e-5. Not broken separately:
    the factors of the two states differ by O(1) (fuel thermal 0.21-0.27
    drums in, 0.81-0.84 out), far outside the tolerance."""
    from garnet import region_average, sph_correct
    from garnet.benchmarks.hpmr import hpmr_assembly_zones

    s = _kumar_state(angle)
    zd = s["ref"].zones
    core, zones = s["core"], s["zones"]

    def solve(materials):
        flux, k = _zone_solve(core, zones, materials)
        return region_average(flux, zones.region_map, cell_volume=core.grid.cell_volume,
                              mix_material=zones.mix_region_map,
                              mix_weight=core.mix_weight), k

    out = sph_correct(zd["materials"], zones.region_map, zd["flux"], solve,
                      normalization="none", k_ref=s["ref"].k, sph_regions=zd["fuel"],
                      tol=1e-7)
    assert out.converged
    assert hpmr_assembly_zones(core).names == zones.names
    np.testing.assert_allclose(out.factors, zd["sph_factors"], rtol=5e-5)
