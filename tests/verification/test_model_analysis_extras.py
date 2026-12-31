"""Model-API analysis wrappers added after P3 (2026-12-08): noise detectors,
SPH-DF (``sph(boundary_regions=...)``), the coupled ``critical_angle`` and the
SP_N ``transport_region`` (the solvers' ``hybrid_mask``).

Each is checked against something computed independently of the wrapper:
* detector readings against the adjoint importance (reciprocity: one
  adjoint solve gives the reading of any source); a detector placed on the
  wrong material misses;
* SPH-DF reproduces the reference k with the boundary factors applied (the
  gauge argument of Laboure et al. 2019): 3e-6 pcm on HP-MR refine 4 (39
  coarse solves); plain SPH misses by 228 pcm and the SPH-DF materials
  without their boundary factors by 4.8 pcm. The factors equal the raw
  ``sph_bcf_correct`` call with a hand-built coarse solve;
* the coupled critical angle against ``criticality_search`` (a secant search
  on hand-built coupling contexts); the neutronics-only angle differs
  (26.8 deg against 75.3 deg coupled, 9 coupled solves);
* the SP_N transport region bit for bit against the raw solver with
  ``hybrid_mask``; a region moved elsewhere changes k.
"""

import numpy as np
import pytest

from garnet import (Detector, FeedbackSpec, HexLattice, Kinetics, Material, Model,
                    PWR_TWO_GROUP, ThermalMaterial, TriReactor, sph_bcf_correct)
from garnet.benchmarks import hpmr_problem
from garnet.benchmarks.hpmr import hpmr_assembly_zones
from garnet.noise import NoiseSolver, NoiseSource
from garnet.solver import SP3UEigenSolver
from garnet.tri import TriDiffusionEigenSolver, TriSP3UEigenSolver, tri_boundary_leakage
from tools.sph_hpmr_nodes import split_boundary_layer

TOL = dict(tol_k=1e-10, tol_source=1e-9)
REFL = Material(name="refl", diffusion=[1.3, 0.3], sigma_a=[0.001, 0.02],
                nu_sigma_f=[0.0, 0.0], sigma_s=[[0.0, 0.03], [0.0, 0.0]])
ABS = Material(name="b4c", diffusion=[1.0, 0.3], sigma_a=[0.05, 0.5],
               nu_sigma_f=[0.0, 0.0], sigma_s=[[0.0, 0.01], [0.0, 0.0]])
FUEL = PWR_TWO_GROUP
KIN = Kinetics(velocities=[1.0e7, 3.0e5], beta=[0.0065], decay=[0.08])


def _pcm(k1, k2):
    return abs(1.0 / k1 - 1.0 / k2) * 1e5


# ------------------------------------------------------------ noise detectors
def _noise_model():
    return (Model(size=(40.0, 40.0), cells=(10, 10)).fill(REFL)
            .add_box(FUEL, x=(0, 24), y=(0, 24)).set_boundary("vacuum").set_kinetics(KIN))


def test_detector_reading_is_the_adjoint_importance_of_the_source():
    model = _noise_model()
    omega, ds = 2 * np.pi * 1.0, 1e-4
    det = {"ex-core": Detector(REFL.name, [0.0, 1.0])}
    result = model.noise(omega, {FUEL.name: NoiseSource(d_sigma_a=[0.0, ds])},
                         detectors=det, device="cpu", tol=1e-11)
    reading = result.detectors["ex-core"]
    # Reciprocity: the adjoint problem with the detector response as its
    # source gives the importance psi*; then R = <psi*, S> with the forward
    # source S_2 = -dSigma_a,2 phi_0,2 on the fuel cells. One adjoint solve,
    # no forward solve, no use of the wrapper.
    shape = model.grid.shape
    refl = (model._map == 0).reshape(shape).astype(float)
    fuel = (model._map == 1).reshape(shape)
    solver = NoiseSolver(model.grid, model.materials, model._map, kinetics=KIN,
                         bc=model.boundary_conditions, device="cpu")
    psi = solver.adjoint_importance([np.zeros(shape), refl], omega, tol=1e-11)
    psi2 = np.asarray(psi.d_flux_numpy()[1])
    phi0 = np.asarray(solver.flux0[1])
    adjoint = model.grid.cell_volume * (-ds) * np.sum(psi2[fuel] * phi0[fuel])
    assert abs(reading.value - adjoint) < 1e-6 * abs(adjoint)
    assert reading.static == pytest.approx(
        model.grid.cell_volume * np.sum(np.asarray(result.flux0[1])[refl > 0]), rel=1e-12)
    assert reading.relative == reading.value / reading.static
    # Broken on purpose: the detector on the fuel instead of the reflector
    # (misses by 38 %, against a 1e-6 tolerance).
    wrong = model.noise(omega, {FUEL.name: NoiseSource(d_sigma_a=[0.0, ds])},
                        detectors={"d": Detector(FUEL.name, [0.0, 1.0])}, device="cpu",
                        tol=1e-11).detectors["d"]
    assert abs(wrong.value - adjoint) > 0.2 * abs(adjoint)


def test_detector_by_mask_equals_by_name_and_refusals():
    model = _noise_model()
    source = {FUEL.name: NoiseSource(d_sigma_a=[0.0, 1e-4])}
    mask = (model._map == 0).reshape(model.grid.shape)
    out = model.noise(1.0, source, device="cpu", detectors={
        "name": Detector(REFL.name, [0.2, 1.0]), "mask": Detector(mask, [0.2, 1.0])})
    assert out.detectors["name"] == out.detectors["mask"]
    assert model.noise(1.0, source, device="cpu").detectors == {}
    with pytest.raises(ValueError, match="response groups"):
        model.noise(1.0, source, device="cpu", detectors={"d": Detector(REFL.name, [1.0])})
    with pytest.raises(ValueError, match="names no material"):
        model.noise(1.0, source, device="cpu", detectors={"d": Detector("void-x", [0, 1])})
    with pytest.raises(TypeError, match="garnet.Detector"):
        model.noise(1.0, source, device="cpu", detectors={"d": {"where": REFL.name}})
    with pytest.raises(TypeError, match="bool mask"):
        Detector(np.zeros(3), [1.0, 1.0])


# -------------------------------------------------------------------- SPH-DF
@pytest.fixture(scope="module")
def sphdf_case():
    """HP-MR 2-D (refine 4, drums at 30 deg, polar absorber): the reference and
    a coarse zone model on the same raster, hexes on the boundary split into
    an inner and an outer zone (the outer zones carry the boundary factors)."""
    q = hpmr_problem(4, drums=30.0, data="placeholder")
    zones, _, outer_of = split_boundary_layer(hpmr_assembly_zones(q, per_hex=True), q)
    # zone numbers that own active cells, renumbered 0..R-1 (the split leaves
    # the replaced hex zones and the void zone without cells)
    active = np.asarray(q.active, bool)
    present = np.unique(np.asarray(zones.region_map)[active])
    regions = np.searchsorted(present, np.asarray(zones.region_map))
    regions[~active] = 0
    boundary = sorted(int(np.searchsorted(present, z)) for z in outer_of.values())
    core = q.to_model()
    reference = core.steady(device="cpu", **TOL)
    hom = reference.homogenize(regions)
    coarse = TriReactor(q.grid, hom.materials, regions, active=q.active, mask_bc=q.mask_bc)
    return dict(q=q, regions=regions, boundary=boundary, core=core,
                reference=reference, hom=hom, coarse=coarse)


def test_sphdf_reproduces_the_reference_k_and_plain_sph_does_not(sphdf_case):
    c = sphdf_case
    out = c["coarse"].sph(c["reference"], c["regions"], boundary_regions=c["boundary"],
                          device="cpu", tol=1e-8, max_iter=400)
    assert out.converged and out.bcf.shape == (len(c["boundary"]), c["coarse"].n_groups)
    corrected = out.model.steady(device="cpu", solver_kwargs={"bcf": out.bcf_field}, **TOL)
    assert _pcm(corrected.k_eff, c["reference"].k_eff) < 0.1
    # region rates: mu Phi = phi_ref up to one normalization constant per group
    ratio = c["hom"].region_flux / (out.factors * corrected.region_flux(c["regions"]))
    assert np.all(np.ptp(ratio, axis=0) < 1e-5 * ratio.mean(axis=0))
    # plain flux-volume SPH with a vacuum boundary does not reproduce k
    # (normalization="flux-volume" explicit since 2026-12-16: the default on
    # this leaking 2-D TriReactor is now SPH-DF, which would compare SPH-DF
    # with itself)
    plain = c["coarse"].sph(c["reference"], c["regions"], device="cpu",
                            normalization="flux-volume")
    k_plain = plain.model.steady(device="cpu", **TOL).k_eff
    assert _pcm(k_plain, c["reference"].k_eff) > 10 * _pcm(corrected.k_eff,
                                                           c["reference"].k_eff)
    # the corrected materials without their boundary factors miss as well
    # (since 2026-12-16 out.model carries its factors: {"bcf": None} drops them)
    no_bcf = out.model.steady(device="cpu", solver_kwargs={"bcf": None}, **TOL).k_eff
    assert _pcm(no_bcf, c["reference"].k_eff) > 1.0
    # and out.model alone solves with them, as with out.solver_kwargs
    alone = out.model.steady(device="cpu", **TOL).k_eff
    assert alone == pytest.approx(corrected.k_eff, abs=1e-12)


def test_sphdf_equals_the_raw_call(sphdf_case):
    c = sphdf_case
    q, regions, boundary, hom = c["q"], c["regions"], c["boundary"], c["hom"]
    G, count = q.materials[0].n_groups, len(hom.materials)
    ref_solver = TriDiffusionEigenSolver(q.grid, q.materials, q.material_map, active=q.active,
                                         mask_bc=q.mask_bc, mix_material=q.mix_material,
                                         mix_weight=q.mix_weight, device="cpu")
    flux = c["reference"].flux
    j_ref = np.array([tri_boundary_leakage(ref_solver.ops[g], flux[g], regions, count,
                                           q.active)[boundary] for g in range(G)]).T

    def solve(mats, gam):
        bcf = np.ones((G,) + regions.shape)
        for b, reg in enumerate(boundary):
            bcf[:, regions == reg] = np.asarray(gam[b], float)[:, None]
        s = TriDiffusionEigenSolver(q.grid, mats, regions, active=q.active, mask_bc=q.mask_bc,
                                    device="cpu", bcf=bcf)
        r = s.solve(**TOL)
        leak = np.array([tri_boundary_leakage(s.ops[g], r.flux_numpy[g], regions, count,
                                              q.active)[boundary] for g in range(G)]).T
        vol = q.grid.cell_volume
        phi = np.array([[np.sum(r.flux_numpy[g][(regions == i) & q.active]) * vol /
                         (np.sum((regions == i) & q.active) * vol) for g in range(G)]
                        for i in range(count)])
        return phi, r.k_eff, leak

    raw = sph_bcf_correct(hom.materials, hom.region_flux, j_ref, solve,
                          region_volume=hom.region_volume, tol=1e-8, max_iter=400)
    out = c["coarse"].sph(c["reference"], regions, boundary_regions=boundary, device="cpu",
                          tol_k=TOL["tol_k"], tol_source=TOL["tol_source"], tol=1e-8,
                          max_iter=400)
    # Both stop at a residual of 1e-8, after 43 to 48 solves on slightly different
    # paths: the factors then differ by 1e-8 to 1.4e-7 (2026-12-30).
    np.testing.assert_allclose(out.factors, raw.factors, rtol=1e-6)
    np.testing.assert_allclose(out.bcf, raw.bcf, rtol=1e-6)
    assert out.k_eff == pytest.approx(raw.k_eff, abs=1e-9)


def test_sphdf_refusals(sphdf_case):
    c = sphdf_case
    with pytest.raises(ValueError, match="distinct region indices"):
        c["coarse"].sph(c["reference"], c["regions"], boundary_regions=[10_000], device="cpu")
    model = Model(size=(10.0, 10.0), cells=(2, 2)).fill(FUEL)
    with pytest.raises(NotImplementedError, match="2-D TriReactor"):
        model.sph(c["reference"], c["regions"], boundary_regions=[0])
    sn_ref = c["core"].steady("sn", device="cpu", tol_k=1e-6, tol_source=1e-5)
    with pytest.raises(ValueError, match="keep_solver"):
        c["coarse"].sph(sn_ref, c["regions"], boundary_regions=c["boundary"], device="cpu")


# ---------------------------------------------------- coupled critical angle
CORNERS = [(2, 0), (0, 2), (-2, 2), (-2, 0), (0, -2), (2, -2)]


def _drum_lattice():
    lat = HexLattice(pitch=10.0, refine=2).set_disk(1, FUEL).set_ring(2, REFL)
    for rc in CORNERS:
        lat.set_drum(rc, REFL, ABS, 3.5, 4.5, 120.0, 0.0)
    thermal = {FUEL.name: ThermalMaterial(conductivity=0.25, sink_coeff=0.02,
                                          sink_temperature=600.0, heat_capacity=2.5),
               REFL.name: ThermalMaterial(conductivity=0.35, heat_capacity=2.0),
               ABS.name: ThermalMaterial(conductivity=0.3, heat_capacity=2.0)}
    return lat.configure_thermal(
        thermal, total_power=2.0e4, thermal_mask_bc=0.01, ambient_temperature=600.0,
        feedback={FUEL.name: FeedbackSpec(reference_temperature=600.0, doppler=[3e-3, 0.0])})


def test_coupled_critical_angle_is_the_criticality_search():
    from garnet.coupling import criticality_search
    lat = _drum_lattice()
    k_in = lat.build().coupled_steady(device="cpu").k_eff
    lat_out = _drum_lattice()
    for rc in CORNERS:
        lat_out.set_drum_angle(rc, 180.0)
    k_out = lat_out.build().coupled_steady(device="cpu").k_eff
    target = 0.5 * (k_in + k_out)
    found = lat.critical_angle((0.0, 180.0), target_k=target, coupled=True, device="cpu",
                               tol_angle=1e-4)
    assert found.coupled is not None and found.coupled.converged
    assert found.k_eff == pytest.approx(target, abs=1e-6)
    assert all(lat._drums[rc]["angle_deg"] == 0.0 for rc in CORNERS)        # restored

    def rebuild(angle):
        fresh = _drum_lattice()
        for rc in CORNERS:
            fresh.set_drum_angle(rc, angle)
        return fresh.build().coupling_context(device="cpu")

    angle, _ = criticality_search(rebuild, {}, (0.0, 180.0), target_k=target, tol=1e-8)
    assert found.angle_deg == pytest.approx(angle, abs=2e-3)
    # Broken on purpose: the neutronics-only search (feedback off) lands elsewhere.
    cold = lat.critical_angle((0.0, 180.0), target_k=target, device="cpu", tol_angle=1e-4)
    assert abs(cold.angle_deg - found.angle_deg) > 0.5
    with pytest.raises(ValueError, match="configure_thermal"):
        HexLattice(pitch=10.0, refine=2).set_disk(1, FUEL).set_drum(
            (2, 0), REFL, ABS, 3.5, 4.5, 120.0, 0.0).critical_angle(coupled=True)
    with pytest.raises(TypeError, match="mappings"):
        HexLattice(pitch=10.0, refine=2).configure_thermal([1, 2], total_power=1.0)


# ----------------------------------------------------- SP_N transport region
def _spn_model():
    return (Model(size=(40.0, 40.0), cells=(10, 10)).fill(REFL)
            .add_box(FUEL, x=(0, 24), y=(0, 24)).set_boundary("vacuum"))


def test_spn_transport_region_is_the_hybrid_mask():
    model = _spn_model()
    result = model.steady("sp3", device="cpu", transport_region=FUEL.name, **TOL)
    mask = (model._map == 1)
    # a model's "sp3" is the U-form SP3 (2026-12-15)
    raw = SP3UEigenSolver(model.grid, model.materials, material_map=model._map,
                          bc=model.boundary_conditions, hybrid_mask=mask,
                          device="cpu").solve(**TOL)
    assert result.k_eff == raw.k_eff
    np.testing.assert_array_equal(result.flux, np.asarray(raw.flux_numpy).reshape(result.flux.shape))
    by_mask = model.steady("sp3", device="cpu", transport_region=mask, **TOL)
    assert by_mask.k_eff == result.k_eff
    # Broken on purpose: the angular block moved to the reflector.
    moved = model.steady("sp3", device="cpu", transport_region=REFL.name, **TOL)
    full = model.steady("sp3", device="cpu", **TOL)
    assert moved.k_eff != result.k_eff and full.k_eff != result.k_eff


def test_tri_spn_transport_region_is_the_hybrid_mask():
    p = hpmr_problem(2, drums=30.0, data="placeholder")
    core = p.to_model()
    names = [m.name for m in p.materials]
    region = "hpmr-drum_be (placeholder)"
    result = core.steady("sp3", device="cpu", transport_region=region, **TOL)
    raw = TriSP3UEigenSolver(p.grid, p.materials, p.material_map, active=p.active,
                             mask_bc=p.mask_bc, mix_material=p.mix_material,
                             mix_weight=p.mix_weight, device="cpu",
                             hybrid_mask=p.material_map == names.index(region)).solve(**TOL)
    assert result.k_eff == raw.k_eff
    assert result.k_eff != core.steady("sp3", device="cpu", **TOL).k_eff


@pytest.mark.parametrize("method,kw,error,match", [
    ("diffusion", dict(transport_region=FUEL.name), TypeError, "SP_N/SDP_N"),
    ("sn", dict(transport_region=FUEL.name), TypeError, "SP_N/SDP_N"),
    ("sp3", dict(transport_region=FUEL.name, solver_kwargs={"hybrid_mask": None}),
     ValueError, "transport_region="),
    ("sp3", dict(transport_region="nothing"), ValueError, "names no material"),
])
def test_spn_transport_region_refusals(method, kw, error, match):
    with pytest.raises(error, match=match):
        _spn_model().steady(method, device="cpu", **kw)
