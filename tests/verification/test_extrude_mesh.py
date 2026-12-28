"""garnet.mesh.extrude_mesh: whole layers on a plane mesh, polygons and hanging nodes included."""
import numpy as np
import pytest

from garnet import SN, extrude_mesh
from garnet.mesh_sn import MeshSNTransportSolver
from test_conforming_drums import _conformed
from test_lattice_refine_mesh import _lattice


def _table(*columns):
    """Rows of a face table in an order that does not depend on the numbering."""
    rows = np.round(np.column_stack([np.reshape(c, (len(c), -1)) for c in columns]), 9) + 0.0
    return rows[np.lexsort(rows.T)]


def test_equals_the_assembled_prisms():
    """Against assemble_mesh_3d on a drum lattice with hanging nodes, layer for layer."""
    lattice = _lattice(2, 4)
    want = lattice.refine_mesh(levels=1).mesh
    got = extrude_mesh(_lattice(2).refine_mesh(levels=1).mesh, np.linspace(0.0, 20.0, 5))
    assert got.n_cells == want.n_cells and len(got.faces) == len(want.faces)
    assert len(got.bfaces) == len(want.bfaces)
    for a, b in ((got, want),):
        tables = []
        for m in (a, b):
            f, bf = np.array(m.faces), np.array(m.bfaces)
            ends = np.sort(np.round(m.centroid[f[:, :2].astype(int)] @ [1.0, 37.0, 1009.0], 6), axis=1)
            sign = np.where(m.face_normal @ [1.0, 0.1, 0.01] > 0, 1.0, -1.0)
            # each normal must point from the first cell to the second
            step = m.centroid[f[:, 1].astype(int)] - m.centroid[f[:, 0].astype(int)]
            assert ((step * m.face_normal).sum(1) > 0).all()
            tables.append([
                _table(m.area, m.centroid),
                _table(ends, f[:, 2:], m.face_center, m.face_normal * sign[:, None]),
                _table(m.centroid[bf[:, 0].astype(int)], bf[:, 1:], m.bface_center,
                       m.bface_normal)])
        for x, y in zip(*tables):
            np.testing.assert_allclose(x, y, atol=2e-6)


@pytest.mark.parametrize("scheme", ["step", "scb"])
def test_between_mirrors_it_is_the_plane(scheme):
    """Uneven layers of polygons (a drum meshed along its arc): k and fluxes of the plane.
    With vacuum above, k drops by more than 0.01."""
    q = _conformed(2, 180.0, (0, 1), sectors=48, absorber_rings=2, size=1.0)
    assert {len(c) for c in q.mesh.cells} >= {3, 4, 5}
    z = np.array([0.0, 3.0, 10.0])
    kw = dict(n_polar=2, n_azi=12, scheme=scheme, device="cpu")
    tight = dict(tol_k=1e-10, tol_source=1e-9)
    plane = MeshSNTransportSolver(q.mesh, q.materials, q.cell_material, bc="vacuum", **kw).solve(**tight)
    solid = extrude_mesh(q.mesh, z)
    k = []
    for top in ("reflective", "vacuum"):
        law = ["vacuum" if abs(nz) < 0.5 else "reflective" if nz < 0 else top
               for nz in solid.bface_normal[:, 2]]
        r = MeshSNTransportSolver(solid, q.materials, np.tile(q.cell_material, 2), bc=law, **kw).solve(**tight)
        assert r.converged
        k.append(r.k_eff)
        if top == "reflective":
            flux = np.asarray(r.flux).reshape(2, 2, -1)
            want = np.asarray(plane.flux)
            flux = flux / flux[:, 0].sum() * want.sum()
            np.testing.assert_allclose(flux, np.stack([want, want], axis=1), atol=1e-6 * want.max())
    assert k[0] == pytest.approx(plane.k_eff, abs=1e-8)
    assert k[1] < k[0] - 0.01


def test_refusals_and_tags():
    plane = _conformed(2, 0.0, sectors=24, absorber_rings=1).mesh
    with pytest.raises(ValueError, match="increasing"):
        extrude_mesh(plane, [0.0, 2.0, 1.0])
    with pytest.raises(ValueError, match="tags"):
        extrude_mesh(plane, [0.0, 1.0], tags=[1, 2])
    solid = extrude_mesh(plane, [0.0, 1.0, 4.0], tags=np.arange(2 * plane.n_cells).reshape(2, -1))
    assert (solid.cell_tag == np.arange(2 * plane.n_cells)).all()
    assert solid.area.sum() == pytest.approx(4.0 * plane.area.sum())
    ends = np.array(solid.faces)[:, :2].astype(int)
    across = np.abs(solid.face_normal[:, 2]) > 0.5                 # between the layers
    step = np.diff(solid.centroid[ends[across]][:, :, 2], axis=1)[:, 0]
    np.testing.assert_allclose(np.array(solid.faces)[across, 3], step)
    np.testing.assert_allclose(step, 2.0)
