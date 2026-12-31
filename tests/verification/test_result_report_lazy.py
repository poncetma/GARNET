"""ReactorResult computes its neutron balance, peaking and material table on
first use (they cost ~0.13 s of a 0.5 s HP-MR 3-D GH200 solve when eager).

The values must be those of the solved state: equal to the diagnostics formed
from the model's arrays at solve time, even when the model's arrays are
edited before the report is first read. Checked 2026-12-08 against the eager
implementation on 9 result kinds (Model, TriReactor 2-D/3-D, SP3, S_N,
adjoint, HexLattice, MeshModel): all 81 report fields identical. Broken on
purpose: diagnostics without the volume mix change the absorbed fraction and
material table of every mixed result (8 of 9; the slab has no mix).
"""

import numpy as np

from garnet.benchmarks import hpmr_core
from garnet.model import _diagnostics


def _expected(core, res):
    flat = res.flux.reshape(res.n_groups, -1)
    act = np.asarray(core.active, bool).reshape(-1)
    volumes = res.cell_volumes.reshape(-1)
    prod, absorb, rows = _diagnostics(core.materials, core.material_map, flat, volumes, act,
                                      mix_material=core.mix_material, mix_weight=core.mix_weight)
    thermal = flat[-1][act]
    return absorb / (prod / res.k_eff), float(thermal.max() / np.average(thermal, weights=volumes[act])), rows


def test_report_is_the_solved_state_even_after_the_model_is_edited():
    core = hpmr_core(4, drums=30.0, data="placeholder")
    res = core.steady(device="cpu", tol_k=1e-8, tol_source=1e-7)
    absorbed, peaking, rows = _expected(core, res)
    assert res._report_values is None                     # nothing computed yet
    # Edit the model's arrays in place before the report is first read.
    core.mix_weight[...] = 0.0
    core.material_map[core.material_map > 0] = 1
    assert res.absorbed_fraction == absorbed
    assert res.leakage_fraction == 1.0 - absorbed
    assert res.peaking == peaking
    assert [list(r) for r in res._material_stats] == [list(r) for r in rows]
    assert [m.name for m in res.material_summary] == [r[0] for r in rows]
    assert "drum_absorber" in res.summary()
    # and the edit was real: the edited model gives a different balance
    edited = _diagnostics(core.materials, core.material_map, res.flux.reshape(res.n_groups, -1),
                          res.cell_volumes.reshape(-1), np.asarray(core.active).reshape(-1),
                          mix_material=core.mix_material, mix_weight=core.mix_weight)
    assert edited[1] / (edited[0] / res.k_eff) != absorbed
