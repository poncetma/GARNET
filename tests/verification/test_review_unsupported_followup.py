"""Follow-ups to the 2026-12-15 review found by the docs wave (2026-12-16).

1. Boundary and option combinations the code does not run raised a plain
   ValueError, outside garnet.Unsupported: Cartesian S_N with a zero-flux or
   albedo face, triangular S_N with a non-vacuum core edge, the Cartesian
   hybrid's transport region on a non-vacuum face, Cartesian 2D/1D with
   non-vacuum radial faces, a non-diffusion solve of an SPH-corrected model,
   and SPH on an SPH-corrected model. They now raise Unsupported (still a
   ValueError, so existing callers keep catching them).
2. TransientSDPNSolver(symmetrize=True) silently switched to the per-moment
   Robin vacuum where the coupled Marshak term is the default (the steady
   SDPNEigenSolver was fixed in Wave 1 B; the transient kept
   ``marshak_vacuum = symmetrize is not True and ...``). It now raises the
   steady solver's error; marshak_vacuum=False and closed boundaries still
   take symmetrize=True.

Breaks checked (2026-12-16, scratch pytest plugin patching the raise sites
back): each case of 1 fails when its site raises ValueError again; 2 fails
with the old ``symmetrize is not True and`` default restored.
"""

from __future__ import annotations

import numpy as np
import pytest

from garnet import SN, Grid, Material, Model, Unsupported
from garnet.hybrid_sn import HybridSNDiffusionSolver
from garnet.materials import Kinetics
from garnet.options import SN2D1D
from garnet.transient import TransientSDPNSolver

# the hybrids are deprecated (2026-12-29) and still tested; the full runs make
# every DeprecationWarning an error
pytestmark = pytest.mark.filterwarnings("ignore:Hybrid:DeprecationWarning")

FUEL = Material(name="fuel", diffusion=[1.2627, 0.3543], sigma_a=[0.01207, 0.1210],
                nu_sigma_f=[0.008476, 0.18514], sigma_s=[[0.0, 0.02619], [0.0, 0.0]],
                chi=[1.0, 0.0])
ONE = Material(name="one", diffusion=[1.0 / 3.0], sigma_a=[0.1], nu_sigma_f=[0.12])
QUAD = SN(n_polar=2, n_azi=4)
KIN = Kinetics(velocities=[1e7, 3e5], beta=[0.0065], decay=[0.08])


def _refused(call, match):
    with pytest.raises(Unsupported, match=match) as info:
        call()
    assert isinstance(info.value, ValueError)      # old callers keep catching it


def test_cartesian_sn_zero_flux_face_is_unsupported():
    model = Model(size=(8.0, 8.0), cells=(4, 4)).fill(ONE).set_boundary("zero-flux")
    _refused(lambda: model.steady("sn", device="cpu", transport=QUAD), "zero-flux or albedo")


def test_tri_sn_non_vacuum_core_edge_is_unsupported():
    from garnet import HexLattice
    core = HexLattice(pitch=10.0, refine=1).set_disk(1, ONE).build()
    core.set_boundary("reflective")
    _refused(lambda: core.steady("sn", device="cpu", transport=SN(n_polar=2, n_azi=4,
                                                                     scheme="scb")),
             "vacuum core edge only")


def test_hybrid_region_on_a_non_vacuum_face_is_unsupported():
    corner = np.zeros((6, 6), bool)
    corner[:2, :2] = True
    grid = Grid(shape=(6, 6, 1), size=(12.0, 12.0, 1.0))
    _refused(lambda: HybridSNDiffusionSolver(grid, [ONE], sn_mask=corner, n_polar=2,
                                             n_azi=4, bc="reflective"),
             "not implemented yet")


def test_cartesian_2d1d_non_vacuum_radial_face_is_unsupported():
    model = (Model(size=(20.0, 20.0, 20.0), cells=(2, 2, 2)).fill(ONE)
             .set_boundary(x="reflective", y="vacuum", z="vacuum"))
    _refused(lambda: model.steady("sn-2d1d", device="cpu", transport=SN2D1D()),
             "vacuum radial")


def test_sph_corrected_model_refusals_are_unsupported():
    model = Model(size=(8.0, 8.0), cells=(4, 4)).fill(ONE).set_boundary("vacuum")
    model._sph_corrected = True          # what sph() sets on its corrected model
    _refused(lambda: model.steady("sp3", device="cpu"), "SPH-corrected")
    _refused(lambda: model.sph(None, None), "already SPH-corrected")


def test_transient_sdpn_symmetrize_keeps_the_default_marshak_vacuum():
    grid = Grid((6, 6, 1), (12.0, 12.0, 1.0))
    vacuum = (("vacuum", "vacuum"), ("vacuum", "vacuum"), "reflective")

    def problem(_t):
        return [FUEL], np.zeros(grid.shape, dtype=np.int64)

    with pytest.raises(ValueError, match="leave symmetrize unset"):
        TransientSDPNSolver(grid, problem, KIN, order=2, bc=vacuum, device="cpu",
                            symmetrize=True)
    robin = TransientSDPNSolver(grid, problem, KIN, order=2, bc=vacuum, device="cpu",
                                symmetrize=True, marshak_vacuum=False)
    assert (robin._symmetrize, robin.marshak_vacuum) == (True, False)
    marshak = TransientSDPNSolver(grid, problem, KIN, order=2, bc=vacuum, device="cpu")
    assert marshak.marshak_vacuum and not marshak._symmetrize
    closed = (("zero-flux", "zero-flux"), ("zero-flux", "zero-flux"), "reflective")
    s = TransientSDPNSolver(grid, problem, KIN, order=2, bc=closed, device="cpu",
                            symmetrize=True)
    assert s._symmetrize and not s.marshak_vacuum


def test_sn_transients_refuse_float32():
    """Found by refactor Stage 2 (2026-12-26): TransientSNSolver took
    dtype=np.float32 and marched in float64 (the S_N engines take no dtype),
    so a float32 request through the model's solver_kwargs ran silently in
    float64; the 2D/1D transient passed the dtype on to its engine. Both now
    raise Unsupported for any precision but float64 and accept an explicit
    float64. Break: the two refusals removed -> the float32 S_N construction
    passes and the model run reports float64 fluxes."""
    from garnet.sn2d1d_stepper import TransientSN2D1DSolver
    from garnet.transient import TransientSNSolver

    grid = Grid((6, 6, 1), (12.0, 12.0, 1.0))

    def problem(_t):
        return [FUEL], np.zeros(grid.shape, dtype=np.int64)

    _refused(lambda: TransientSNSolver(grid, problem, KIN, device="cpu", dtype=np.float32),
             "float64 only")
    assert TransientSNSolver(grid, problem, KIN, device="cpu",
                             dtype=np.float64).dtype == np.float64
    grid3 = Grid((4, 4, 3), (8.0, 8.0, 6.0))

    def problem3(_t):
        return [FUEL], np.zeros(grid3.shape, dtype=np.int64)

    _refused(lambda: TransientSN2D1DSolver(grid3, problem3, KIN, dtype=np.float32),
             "float64 only")
    s = TransientSN2D1DSolver(grid3, problem3, KIN, dtype=np.float64)
    assert "dtype" not in s.solver_kwargs
    model = Model(size=(12.0, 12.0), cells=(6, 6)).fill(FUEL)
    _refused(lambda: model.transient(0.01, 0.005, method="sn", device="cpu", transport=QUAD,
                                     kinetics=KIN, solver_kwargs={"dtype": np.float32}),
             "float64 only")
