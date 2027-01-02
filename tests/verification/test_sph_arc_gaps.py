"""SPH-DF on the HP-MR meshed along its drum arcs (2027-01-01): fast neutrons stream along the air gap behind the absorber,
so the gap's D is the unknown of the leakage there. And plain SPH at fixed k, whose k condition once never settled."""

import numpy as np
import pytest

from garnet import SN, Material, arc_drum_zones, sph_correct
from garnet.benchmarks import hpmr_problem
from garnet.benchmarks.hpmr import DRUM_BE, PITCH, hpmr_drum_specs

TIGHT = dict(tol_k=1e-9, tol_source=1e-8)


def _case(angle, merge):
    p = hpmr_problem(4, drums=angle, data="placeholder", mesh="conforming", sectors=48, absorber_rings=2, size=1.5)
    model = p.to_model()
    zones = arc_drum_zones(p, hpmr_drum_specs(angle), PITCH, body=DRUM_BE, merge=merge)
    reference = model.steady("sn", device="cpu", transport=SN(n_polar=1, n_azi=8), keep_solver=True, **TIGHT)
    return p, model, zones, reference, model.with_zones(zones.regions, reference)


def _absorbed(result, materials, cells, where, area):
    """Absorption in ``where`` over all production."""
    sa, nf = (np.array([getattr(m, name) for m in materials])[cells].T for name in ("sigma_a", "nu_sigma_f"))
    flux = np.asarray(result.flux)
    return (sa * flux * area)[:, where].sum() / (nf * flux * area).sum()


@pytest.mark.parametrize("angle, merge", [(0.0, "mirror"), (75.0, "rotation")])
def test_sph_df_with_streaming_gaps_gives_the_sn_state(angle, merge):
    """k, and the absorption of the drums, which no SPH factor of the fuel would give."""
    p, model, zones, reference, coarse = _case(angle, merge)
    assert zones.streaming and set(zones.streaming) <= set(zones.follow)
    out = coarse.sph(reference, zones.regions, device="cpu", tol=1e-5, max_iter=60, depth=10, follow=zones.follow,
                     streaming=zones.streaming)
    assert out.converged and out.iterations < 40
    absorber = np.array([k[1] for k in zones.keys])[zones.regions] == hpmr_drum_specs(angle)[0]["absorber_id"]
    plain, fitted = model.steady(device="cpu", **TIGHT), out.model.steady(device="cpu", **TIGHT)
    want, before, after = (_absorbed(r, m._materials, m._cellmat, absorber, p.mesh.area)
                           for r, m in ((reference, model), (plain, model), (fitted, out.model)))
    assert 1e5 * abs(1 / fitted.k_eff - 1 / reference.k_eff) < 3.0 < 1e5 * abs(1 / plain.k_eff - 1 / reference.k_eff)
    assert abs(after / want - 1) < 1e-4 < 3e-3 < abs(before / want - 1)


def test_without_streaming_there_is_no_solution():
    p, model, zones, reference, coarse = _case(0.0, "mirror")
    with pytest.warns(RuntimeWarning):
        out = coarse.sph(reference, zones.regions, device="cpu", tol=1e-5, max_iter=30, depth=10, follow=zones.follow)
    assert not out.converged and out.residual > 0.05


def test_zones_and_options_are_checked():
    p = hpmr_problem(2, drums=0.0, data="placeholder", mesh="conforming", sectors=24)
    model, specs = p.to_model(), hpmr_drum_specs(0.0)
    zones = arc_drum_zones(p, specs, PITCH, body=DRUM_BE)
    slot = np.asarray(p.material_slot)[p.cell_material]
    for z in range(len(zones.keys)):                                # one kind of material each
        assert np.unique(slot[zones.regions == z]).size == 1
    with pytest.raises(ValueError, match="more than one material"):
        model.with_zones(np.zeros(model.mesh.n_cells, int))
    with pytest.raises(ValueError, match="merge"):
        arc_drum_zones(p, specs, PITCH, body=DRUM_BE, merge="all")


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_the_fixed_k_iteration_settles_when_k_depends_on_the_shape(seed):
    """A model problem with slow modes, whose k follows single factors more than their mean and is known to 1e-6.
    Re-estimating d log k / d mean along the iteration spoilt Anderson's history: 36, 49 and 46 solves, now 22."""
    n, rng = 60, np.random.default_rng(seed)
    weight = rng.normal(size=n) / n
    weight -= weight.mean()
    basis = np.linalg.qr(rng.normal(size=(n, n)))[0]
    basis[:, 0] = 1 / np.sqrt(n)
    basis = np.linalg.qr(basis)[0]
    response = basis @ np.diag(np.r_[-0.5, np.linspace(-0.9, 0.9, n)[1:]]) @ basis.T
    fuel = [Material(name=str(i), diffusion=[1.0], sigma_a=[0.1], nu_sigma_f=[0.1], sigma_s=[[0.0]], chi=[1.0])
            for i in range(n)]

    def solve(materials):
        x = np.log([m.sigma_a[0] / 0.1 for m in materials])
        flux = np.exp(response @ x + 1e-6 * rng.normal(size=n))[:, None]
        return flux, float(np.exp(0.03 * x.mean() + weight @ x + 1e-6 * rng.normal()))

    target = (1.0 + 0.3 * rng.random(n))[:, None]
    out = sph_correct(fuel, None, target, solve, normalization="none", k_ref=1.01, method="anderson", tol=1e-5,
                      max_iter=60, fallback=False)
    assert out.converged and out.iterations < 28
