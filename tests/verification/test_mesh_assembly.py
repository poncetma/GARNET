"""Geometry and face lists of assemble_mesh / assemble_mesh_3d against exact values."""
import numpy as np
import pytest

from garnet.mesh import assemble_mesh, assemble_mesh_3d


def quads(n, dx=1.1, dy=0.9):
    x, y = np.meshgrid(np.arange(n + 1) * dx, np.arange(n + 1) * dy, indexing="ij")

    def node(a, b):
        return a * (n + 1) + b
    return np.column_stack([x.ravel(), y.ravel()]), [
        (node(a, b), node(a + 1, b), node(a + 1, b + 1), node(a, b + 1))
        for a in range(n) for b in range(n)]


def hexes(n, h=(1.1, 0.9, 1.3)):
    q = n + 1
    xyz = np.stack(np.meshgrid(*[np.arange(q) * s for s in h], indexing="ij"), -1).reshape(-1, 3)
    corner = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)]
    return xyz, [tuple(((a + i) * q + b + j) * q + c + k for i, j, k in corner)
                 for a in range(n) for b in range(n) for c in range(n)]


def closure(mesh):
    """Sum of outward normal times measure over the faces of every cell."""
    total = np.zeros((mesh.n_cells, np.shape(mesh.centroid)[1]))
    for (i, j, A, _), n in zip(mesh.faces, mesh.face_normal):
        total[i] += A * n
        total[j] -= A * n
    for (i, A, _), n in zip(mesh.bfaces, mesh.bface_normal):
        total[i] += A * n
    return total


@pytest.mark.parametrize("shift", [0.0, 1e4])
def test_plane_geometry_is_exact_far_from_the_origin(shift):
    """Shoelace areas from absolute coordinates lose the digits: 1e-4 at 1e4 cm."""
    n = 12
    xy, cells = quads(n)
    m = assemble_mesh(xy + shift, cells, np.zeros(n * n, int))
    np.testing.assert_allclose(m.area, 0.99, rtol=1e-10)
    centre = np.array([xy[list(c)].mean(0) for c in cells])
    np.testing.assert_allclose(m.centroid - shift, centre, atol=1e-10)
    d = {round(f[2], 6): f[3] for f in m.faces}
    assert d == pytest.approx({0.9: 1.1, 1.1: 0.9}, abs=1e-10)


def test_mixed_polygons_close_and_keep_the_cell_order():
    """Triangles, quads and a hanging node: cells stay in order, every cell is closed."""
    xy, cells = quads(4)
    cells = [p for i, c in enumerate(cells)
             for p in ([c] if i % 3 else [(c[0], c[1], c[2]), (c[0], c[2], c[3])])]
    c = cells.pop(5)                                     # split into two, one side hanging
    xy = np.vstack([xy, 0.5 * (xy[c[1]] + xy[c[2]])])
    new = len(xy) - 1
    cells += [(c[0], c[1], new), (c[0], new, c[2], c[3])] if len(c) == 4 else [
        (c[0], c[1], new), (c[0], new, c[2])]
    m = assemble_mesh(xy, cells, np.arange(len(cells)))
    assert m.area.sum() == pytest.approx(16 * 0.99, rel=1e-13)
    assert abs(closure(m)).max() < 1e-13
    for i, nodes in enumerate(cells):
        lo, hi = xy[list(nodes)].min(0), xy[list(nodes)].max(0)
        assert np.all((m.centroid[i] > lo) & (m.centroid[i] < hi))


def test_hexes_prisms_and_tets_in_one_mesh():
    xyz, cells = hexes(3)
    split = []
    for i, h in enumerate(cells):
        if i < 9:                                        # one slab of prisms ending on quads
            split += [(h[0], h[1], h[2], h[4], h[5], h[6]), (h[0], h[2], h[3], h[4], h[6], h[7])]
        else:
            split.append(h)
    m = assemble_mesh_3d(xyz, split, np.zeros(len(split), int))
    volume = 1.1 * 0.9 * 1.3
    np.testing.assert_allclose(m.area, [volume / 2] * 18 + [volume] * 18, rtol=1e-13)
    assert abs(closure(m)).max() < 1e-13
    # 54 interior and 54 boundary faces of the 27 hexes; the 3 x 3 split ones add a diagonal
    # each and cut in two their 6 faces between layers and their 6 at the bottom and top
    assert len(m.faces) == 54 + 9 + 6 and len(m.bfaces) == 54 + 6

    h = cells[0]
    tets = [(h[0], h[a], h[b], h[6]) for a, b in ((1, 2), (2, 3), (3, 7), (7, 4), (4, 5), (5, 1))]
    t = assemble_mesh_3d(xyz, tets, np.zeros(6, int))
    np.testing.assert_allclose(t.area, volume / 6, rtol=1e-13)
    assert len(t.faces) == 6 and abs(closure(t)).max() < 1e-13


def test_an_edge_or_face_of_three_cells_is_refused():
    xy = np.array([[0.0, 0], [1, 0], [1, 1], [0, 1], [2, 0]])
    with pytest.raises(ValueError, match=r"edge \(0, 2\) is shared by 3 cells"):
        assemble_mesh(xy, [(0, 1, 2), (0, 2, 3), (0, 2, 4)], np.zeros(3, int))
    xyz = np.vstack([hexes(1)[0], [[5.0, 5, 5]]])
    with pytest.raises(ValueError, match="is shared by 3 cells"):
        assemble_mesh_3d(xyz, [(0, 2, 4, 1), (0, 2, 4, 3), (0, 2, 4, 8)], np.zeros(3, int))
