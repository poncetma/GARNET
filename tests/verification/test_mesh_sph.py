"""SPH on unstructured meshes (2027-01-01): the structured model's factors on the same core, and the HP-MR meshed along
its drums, where correcting the fuel alone gives the S_N k and assembly powers at any drum angle."""

import os

import numpy as np
import pytest

from garnet import SN, HexLattice, Kinetics, Material, MeshModel, QuasiStatic, TimeControl, Unsupported
from garnet.backend import asnumpy
from garnet.benchmarks import hpmr_problem
from garnet.benchmarks.hpmr import PITCH
from garnet.hexraster import point_sites
from garnet.mesh import assemble_mesh, extrude_mesh
from garnet.pin_power import tri_cell_vertices
from garnet.sph import apply_sph_factors

DEVICE = os.environ.get("GARNET_TEST_DEVICE", "cpu")
TIGHT = dict(tol_k=1e-10, tol_source=1e-9)
KINETICS = Kinetics(velocities=[1.0e7, 2.5e5], beta=[0.0065], decay=[0.08])


def _fuel(a2):
    return Material(name=f"fuel {a2}", diffusion=[1.3, 0.5], sigma_a=[0.011, a2], nu_sigma_f=[0.007, 0.19], chi=[1.0, 0.0],
                    sigma_s=[[0.0, 0.019], [0.0, 0.0]])


REFLECTOR = Material(name="reflector", diffusion=[1.1, 0.35], sigma_a=[0.0006, 0.004], nu_sigma_f=[0.0, 0.0], chi=[1.0, 0.0],
                     sigma_s=[[0.0, 0.03], [0.0, 0.0]])


def _pair(refine, layers=None):
    """A centre, a ring of fuel and a ring of reflector: (TriReactor, MeshModel) and the material of every cell."""
    lattice = HexLattice(pitch=14.0, refine=refine).set_disk(0, _fuel(0.13)).set_ring(1, _fuel(0.105)).set_ring(2, REFLECTOR)
    tri = (lattice.extrude(60.0, layers) if layers else lattice).build()
    active = np.asarray(tri.active)
    flat = active[..., 0] if layers else active
    corners = tri_cell_vertices(tri.raster)[flat]                                     # (n, 3, 2)
    points, cells = np.unique(np.round(corners.reshape(-1, 2), 9), axis=0, return_inverse=True)
    mesh = assemble_mesh(points, cells.reshape(-1, 3), np.zeros(len(corners), dtype=int))
    materials = np.asarray(tri.material_map)[active].reshape(len(corners), -1).T.reshape(-1)
    if layers:
        mesh = extrude_mesh(mesh, np.linspace(0.0, 60.0, layers + 1))
    model = MeshModel(mesh).fill(tri.materials[1])
    model._materials, model._cellmat = list(tri.materials), materials.astype(np.int64)
    return tri, model.set_boundary("vacuum")


@pytest.mark.parametrize("options", [{}, dict(normalization="none"), dict(normalization="flux-volume")], ids=["sph-df", "none", "flux-volume"])
def test_the_factors_are_the_structured_ones(options):
    """Diffusion at refine 4 as the reference of refine 1 or 2, as prisms and as a mesh, with their own currents and leakages."""
    fine, coarse = _pair(4), _pair(2)
    results = []
    for reference, model in zip(fine, coarse):
        solved = reference.steady(device=DEVICE, **TIGHT)
        out = model.sph(solved, reference.material_map, device=DEVICE, tol=1e-8, **options)
        assert out.converged
        k = out.model.steady(device=DEVICE, **TIGHT).k_eff
        results.append((out, k, solved.k_eff, model.steady(device=DEVICE, **TIGHT).k_eff))
    (a, ka, ra, _), (b, kb, rb, plain) = results
    assert rb == pytest.approx(ra, abs=1e-8) and kb == pytest.approx(ka, abs=1e-7)
    np.testing.assert_allclose(b.factors, a.factors, rtol=1e-6)
    if options == {}:
        assert b.bcf is not None
        np.testing.assert_allclose(b.bcf, a.bcf, rtol=1e-5)
    if options.get("normalization") != "flux-volume":
        assert kb == pytest.approx(rb, abs=1e-7)
    assert abs(plain - rb) > 2e-4


def test_a_3d_mesh():
    """Plain SPH at the reference k, the default in 3-D: k and the region rates of the finer core, which diffusion alone
    misses. SPH-DF, when asked for, has no solution where every region reaches an end face, and says so."""
    _, fine = _pair(2, 6)
    _, coarse = _pair(1, 3)
    reference = fine.steady(device=DEVICE, **TIGHT)
    out = coarse.sph(reference, fine.material_map, device=DEVICE, tol=1e-7)
    corrected = out.model.steady(device=DEVICE, **TIGHT)
    assert out.bcf is None and corrected.k_eff == pytest.approx(reference.k_eff, abs=1e-6)
    assert abs(coarse.steady(device=DEVICE, **TIGHT).k_eff - reference.k_eff) > 3e-4
    used = np.unique(coarse.material_map)
    number = np.zeros(used.max() + 1, int)
    number[used] = np.arange(used.size)
    rates = [r.region_flux(number[m.material_map]) for r, m in ((reference, fine), (corrected, coarse))]
    ratio = rates[1] * out.factors[used] / rates[0]
    np.testing.assert_allclose(ratio, ratio[0, 0], rtol=1e-5)
    with pytest.warns(RuntimeWarning, match="SPH-DF did not converge"):
        coarse.sph(reference, fine.material_map, device=DEVICE, boundary_regions=used.tolist(), max_iter=30)


def test_every_run_of_the_corrected_model_has_the_boundary_factors():
    """A null transient stays at P = 1 from the corrected k, full, stepped and quasi-static; without the boundary
    factors the k would be another. Broken on purpose: _sph_bcf left out of the steps lets the power drift."""
    _, fine = _pair(4)
    _, coarse = _pair(2)
    model = coarse.sph(fine.steady(device=DEVICE, **TIGHT), fine.material_map, device=DEVICE).model.set_kinetics(KINETICS)
    k = model.steady(device=DEVICE, **TIGHT).k_eff
    assert abs(model.steady(device=DEVICE, solver_kwargs=dict(bcf=None), **TIGHT).k_eff - k) > 1e-4
    runs = [model.transient(0.04, 0.01, device=DEVICE, steady_kwargs=TIGHT, time=t)
            for t in (TimeControl(), TimeControl(quasistatic=QuasiStatic(shape_dt=0.02)))]
    for run in runs:
        assert run.steady.k_eff == pytest.approx(k, abs=1e-8)
        np.testing.assert_allclose(run.power, 1.0, atol=1e-6)
    stepper = model.stepper(0.02, 0.01, device=DEVICE, steady_kwargs=TIGHT)
    stepper.advance(0.01)
    assert stepper.result().power[-1] == pytest.approx(1.0, abs=1e-6)
    with pytest.raises(Unsupported, match="SPH-corrected"):
        model.steady("sp3", device=DEVICE)
    with pytest.raises(Unsupported, match="SPH-corrected"):
        model.transient(0.02, 0.01, method="sp3", device=DEVICE)


def _by_assembly(angle):
    """The arc mesh with its fuel as one material per assembly: (model, region of every cell, fuel regions)."""
    problem = hpmr_problem(1, drums=angle, data="placeholder", mesh="conforming", sectors=24, absorber_rings=1)
    model = problem.to_model()
    fuel = np.array(problem.material_slot)[problem.cell_material] == 1
    rows, cols = point_sites(problem.mesh.centroid, PITCH)
    key = np.where(fuel, 1000 + 100 * rows + cols, problem.cell_material - 10**6)
    _, first, regions = np.unique(key, return_index=True, return_inverse=True)
    materials = model.materials
    model._materials = [materials[problem.cell_material[i]] for i in first]
    model._cellmat = regions.reshape(-1).astype(np.int64)
    return model, model._cellmat, fuel[first]


def test_fuel_factors_on_the_arc_mesh():
    """S_N on the same mesh: k to 0.1 pcm and assembly powers to 0.01 % from factors of the fuel alone; halfway between two angles
    30 degrees apart the interpolated factors leave 30 pcm and 1.5 %, diffusion alone ten times the k error."""
    factors, transport = {}, SN(n_polar=1, n_azi=8)

    def powers(result, regions, fuel):
        per_cell = asnumpy(result.power_density(total_power=1.0)) * result.cell_volumes
        return np.bincount(regions, per_cell)[fuel]
    for angle in (60.0, 90.0):
        model, regions, fuel = _by_assembly(angle)
        reference = model.steady("sn", device=DEVICE, transport=transport, tol_k=1e-9, tol_source=1e-8)
        out = model.sph(reference, regions, device=DEVICE, normalization="none", sph_regions=fuel, tol=1e-6)
        corrected = out.model.steady(device=DEVICE, **TIGHT)
        assert corrected.k_eff == pytest.approx(reference.k_eff, abs=1e-6)
        np.testing.assert_allclose(powers(corrected, regions, fuel), powers(reference, regions, fuel), rtol=1e-4)
        np.testing.assert_array_equal(out.factors[~fuel], 1.0)
        factors[angle] = out.factors[fuel]
    model, regions, fuel = _by_assembly(75.0)
    reference = model.steady("sn", device=DEVICE, transport=transport, tol_k=1e-9, tol_source=1e-8)
    plain = model.steady(device=DEVICE, **TIGHT)
    model._materials = [m if not f else None for m, f in zip(model._materials, fuel)]
    original = iter(apply_sph_factors([next(iter(reference.materials[i] for i in np.flatnonzero(fuel)))] * int(fuel.sum()),
                                      0.5 * (factors[60.0] + factors[90.0])))
    model._materials = [next(original) if m is None else m for m in model._materials]
    between = model.steady(device=DEVICE, **TIGHT)
    assert abs(between.k_eff - reference.k_eff) < 3e-4 and abs(plain.k_eff - reference.k_eff) > 1e-3
    np.testing.assert_allclose(powers(between, regions, fuel), powers(reference, regions, fuel), rtol=1.5e-2)
