"""Factors of the HP-MR meshed along its drum arcs, tabulated against the drum angle, and a drum transient with them
(2027-01-02). The factors here are made up: what they do is tested in test_sph_arc_gaps.py."""

from types import SimpleNamespace

import numpy as np
import pytest

from garnet import ArcSphTable, arc_drum_zones
from garnet.benchmarks import hpmr_problem
from garnet.benchmarks.hpmr import DRUM_BE, PITCH, hpmr_drum_specs
from garnet.sph import _scale_material

TIGHT = dict(tol_k=1e-10, tol_source=1e-9)


def _core(angle):
    return hpmr_problem(2, drums=angle, data="placeholder", mesh="conforming", sectors=24, absorber_rings=2, size=2.5)


def _zones(angle, core):
    return arc_drum_zones(core, hpmr_drum_specs(angle), PITCH, body=DRUM_BE, merge="rotation")


def _fit(zones, seed):
    """What sph() returns, with factors of 0.9 to 1.1, another one for D in the gaps and boundary factors of 0.8 to 1.2."""
    rng = np.random.default_rng(seed)
    mu = rng.uniform(0.9, 1.1, (len(zones.keys), 2))
    spread = mu.copy()
    spread[list(zones.streaming)] *= 2.0
    return SimpleNamespace(converged=True, residual=0.0, factors=mu, diffusion_factors=spread, model=None,
                           boundary_regions=zones.boundary, bcf=rng.uniform(0.8, 1.2, (len(zones.boundary), 2)))


@pytest.fixture(scope="module")
def table():
    out = ArcSphTable()
    for seed, angle in enumerate((75.0, 90.0, 105.0)):
        zones = _zones(angle, _core(angle))
        out.add(angle, zones, _fit(zones, seed))
    return out


def test_at_a_table_angle_the_core_is_the_fitted_one(table):
    """Against the factors applied by hand, zone by zone, and the boundary factors on their cells."""
    core = _core(90.0)
    zones, fit = _zones(90.0, core), None
    fit = _fit(zones, 1)
    model = core.to_model()
    hand = model.with_materials({})
    hand._materials = [_scale_material(core.materials[m], fit.factors[z]).replace(
        diffusion=core.materials[m].diffusion * fit.diffusion_factors[z]) for z, m in zip(zones.regions, core.cell_material)]
    hand._cellmat = np.arange(len(zones.regions))
    bcf = np.ones((2, len(zones.regions)))
    for z, gamma in zip(zones.boundary, fit.bcf):
        bcf[:, zones.regions == z] = gamma[:, None]
    want = hand.steady(device="cpu", solver_kwargs={"bcf": bcf}, **TIGHT).k_eff
    got = table.model(90.0, core, zones).steady(device="cpu", **TIGHT).k_eff
    assert abs(got / want - 1) < 1e-9 and abs(model.steady(device="cpu", **TIGHT).k_eff / want - 1) > 1e-4


def test_between_table_angles_the_factors_are_linear_and_cut_cells_stay_mixed(table, tmp_path):
    low, mid, high = (table.factors(a) for a in (75.0, 80.0, 90.0))
    for a, b, c in zip(low[:3], mid[:3], high[:3]):
        np.testing.assert_allclose(b, (2 * a + c) / 3, rtol=1e-12)
    core = _core(80.0)                                     # the arc's ends cut cells here
    zones = _zones(80.0, core)
    materials, cells, _, _, _ = table.at(80.0, core, zones)
    for c in np.flatnonzero(np.isin(zones.regions, np.flatnonzero([k[1] == 5 for k in zones.keys])))[::7]:
        np.testing.assert_allclose(materials[cells[c]].sigma_a,
                                   core.materials[core.cell_material[c]].sigma_a * mid[0][zones.regions[c]], rtol=1e-12)
    table.save(tmp_path / "t.npz")
    again = ArcSphTable.load(tmp_path / "t.npz")
    assert again.keys == table.keys and again.angles == table.angles
    for a, b in zip(again.factors(80.0)[:3], mid[:3]):
        np.testing.assert_array_equal(a, b)
    with pytest.raises(ValueError, match="outside the table"):
        table.factors(110.0)
    with pytest.raises(ValueError, match="not those of the table"):
        table.at(80.0, core, zones._replace(keys=zones.keys[1:]))


def test_a_drum_transient_with_the_table(table):
    """Drums at rest keep the power at 1, and turned ones follow the static reactivity of the corrected core; without the
    factors in the moving frames the power jumps."""
    frames = {a: (q, _zones(a, q)) for a, q in ((a, _core(a)) for a in (90.0, 90.5, 91.0))}
    start = table.model(90.0, *frames[90.0])
    at = {a: table.at(a, *f) for a, f in frames.items()}
    plain = frames[90.0][0].to_model().kinetics.velocities                     # the speeds are v / mu, zone by zone
    got = np.asarray(start.kinetics.velocities)[start._cellmat]
    np.testing.assert_allclose(got, np.asarray(plain) / table.factors(90.0)[0][frames[90.0][1].regions], rtol=1e-12)
    rest = start.transient(0.2, 0.05, at=lambda t: at[90.0], device="cpu")
    assert np.abs(np.asarray(rest.power) - 1.0).max() < 1e-5
    moved = start.transient(0.2, 0.05, at=lambda t: at[90.0 if t < 1e-9 else 90.5 if t < 0.075 else 91.0], device="cpu")
    k = [table.model(a, *frames[a]).steady(device="cpu", **TIGHT).k_eff for a in (90.0, 91.0)]
    beta = float(np.sum(start.kinetics.beta))
    rho = 1 / k[0] - 1 / k[1]
    jump = beta / (beta - rho)                             # prompt jump of one-point kinetics
    assert 0.0 < rho < 0.5 * beta and abs(np.asarray(moved.power)[-1] / jump - 1) < 0.05


def test_cells_cut_by_the_ends_of_the_arc_go_from_the_bodys_factor_to_the_absorbers(table):
    """Turned off the sector lines of its mesh, a drum has cells with a share w of absorber, in zones of its body: their
    factor is (1 - w^2) mu_body + w^2 mu_absorber. With the body's alone the 2-D HP-MR, 11 groups, was 66 pcm off 3
    degrees away from a fitted angle, with this one 2."""
    core = _core(90.0).turned(94.0)
    zones = _zones(94.0, core)
    share = core.absorber_share
    cut = [c for c in range(len(zones.regions)) if core.cell_material[c] in share]
    assert cut and all(0.0 < share[core.cell_material[c]] < 1.0 for c in cut)
    materials, cells, *_ = table.at(94.0, core, zones)
    mu = table.factors(94.0)[0]
    absorber = {k[0]: mu[i] for i, k in enumerate(zones.keys) if k[1] == core.drums[0]["absorber_id"]}
    for c in cut:
        zone, w = zones.regions[c], share[core.cell_material[c]] ** 2
        want = (1.0 - w) * mu[zone] + w * absorber[zones.keys[zone][0]]
        np.testing.assert_allclose(materials[cells[c]].sigma_a, core.materials[core.cell_material[c]].sigma_a * want, rtol=1e-12)
    assert not _core(90.0).absorber_share                                # its own angle cuts none
