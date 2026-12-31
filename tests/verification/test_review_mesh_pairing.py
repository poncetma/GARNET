"""Non-conforming face pairing and internal-boundary checks (garnet/mesh.py).

From the 2026-12-15 code review, finding 2.8 and section 6 item 6:

1. One-cell faces used to pair across a non-conforming interface only when
   their (normal, offset) agreed to 7 rounded decimals. A node off by round-off
   (a file written with 4 decimals) split the interface into two internal
   vacuum surfaces with no other symptom. They now pair when their vertices lie
   within ``_PAIR_RTOL`` of the smaller face's size of each other's line/plane.
2. Assembled boundary faces are checked: one whose outside is meshed (a missed
   pairing, overlapping cells) raises; closed boundary surfaces enclosing an
   unmeshed cavity warn.

Each test's docstring says how it was broken on purpose (in memory: a
monkeypatch, or an altered copy of the function exec'd into garnet.mesh) and
what failed.
"""

import warnings

import numpy as np
import pytest

import garnet.mesh as gm
from garnet import ONE_GROUP_DEMO
from garnet.mesh import UnstructuredDiffusionSolver, assemble_mesh, assemble_mesh_3d


def _squares(levels, h=10.0, ny=3):
    """Columns of squares, column c refined 1:levels[c] (hanging nodes between
    columns). Returns (coords, cells)."""
    nodes, coords, cells = {}, [], []

    def node(x, y):
        k = (round(x, 9), round(y, 9))
        if k not in nodes:
            nodes[k] = len(coords)
            coords.append((x, y))
        return nodes[k]

    for c, r in enumerate(levels):
        s = h / r
        for i in range(r):
            for j in range(ny * r):
                x, y = c * h + i * s, j * s
                cells.append((node(x, y), node(x + s, y), node(x + s, y + s), node(x, y + s)))
    return np.array(coords, dtype=float), cells


def _hex_box(lo, hi, n, nodes, coords):
    """n[0] x n[1] x n[2] hexes on the box [lo, hi], nodes shared through
    ``nodes`` (so two boxes meet non-conformingly when their n differ)."""
    def node(p):
        key = tuple(round(v, 9) for v in p)
        if key not in nodes:
            nodes[key] = len(coords)
            coords.append(tuple(p))
        return nodes[key]
    ax = [np.linspace(lo[d], hi[d], n[d] + 1) for d in range(3)]
    cells = []
    for i in range(n[0]):
        for j in range(n[1]):
            for k in range(n[2]):
                a, b = ax[0][i], ax[0][i + 1]
                c, d = ax[1][j], ax[1][j + 1]
                e, f = ax[2][k], ax[2][k + 1]
                cells.append(tuple(node(p) for p in (
                    (a, c, e), (b, c, e), (b, d, e), (a, d, e),
                    (a, c, f), (b, c, f), (b, d, f), (a, d, f))))
    return cells


def _hex_blocks(a, b):
    """A 20 cm cube of a^3 hexes beside one of b^3 hexes (a:b interface)."""
    nodes, coords = {}, []
    cells = (_hex_box((0, 0, 0), (20, 20, 20), (a, a, a), nodes, coords)
             + _hex_box((20, 0, 0), (40, 20, 20), (b, b, b), nodes, coords))
    return np.array(coords, dtype=float), cells


def _rot2(deg):
    t = np.radians(deg)
    return np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])


def _rot3():
    a, b = np.radians(20.0), np.radians(35.0)
    rx = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
    rz = np.array([[np.cos(b), -np.sin(b), 0], [np.sin(b), np.cos(b), 0], [0, 0, 1]])
    return rz @ rx


def _k(mesh):
    return UnstructuredDiffusionSolver(
        mesh, [ONE_GROUP_DEMO], np.zeros(mesh.n_cells, int), alpha_boundary=0.5,
        device="cpu").solve(tol_k=1e-11, tol_source=1e-10).k_eff


def _no_check(monkeypatch):
    monkeypatch.setattr(gm, "_check_internal_boundaries", lambda mesh, bnodes: None)


def test_rounded_coordinates_still_pair_2d():
    """1:3 squares rotated 30 degrees, nodes rounded to 1e-4 cm: every
    coarse/fine overlap still pairs, only the outer perimeter is boundary, k
    within 0.1 pcm of the exact-coordinate mesh.

    Before the fix (7-decimal keys, measured 2026-12-16): 46 interior faces
    instead of 64, boundary length 240 cm instead of 120, k 0.36628 vs
    0.69869 (-33,241 pcm). Break checked: _PAIR_RTOL = 1e-12 (the exact keys'
    behaviour) -> the internal-boundary check raises "... lie inside the
    mesh"; with that check also disabled the face count assert fails.
    """
    coords, cells = _squares((1, 3, 1))
    exact = coords @ _rot2(30.0).T + 50.0
    m0 = assemble_mesh(exact, cells, [0] * len(cells))
    m1 = assemble_mesh(np.round(exact, 4), cells, [0] * len(cells))
    assert len(m1.faces) == len(m0.faces) == 64
    assert sum(b[1] for b in m1.bfaces) == pytest.approx(120.0, abs=1e-3)
    assert _k(m1) == pytest.approx(_k(m0), abs=1e-6)


def test_rounded_coordinates_still_pair_3d():
    """2|6 hex blocks rotated about two axes, nodes rounded to 1e-4 cm: the 36
    clipped coarse/fine overlaps survive (interface area 400 cm^2), boundary
    area 4000 cm^2, k within 0.1 pcm of the exact mesh.

    Before the fix (measured 2026-12-16): 552 interior faces instead of 588,
    boundary area 4800, -9,281 pcm. Break checked: _PAIR_RTOL = 1e-12 -> the
    internal-boundary check raises; with the check also disabled the face
    count assert fails.
    """
    coords, cells = _hex_blocks(2, 6)
    exact = coords @ _rot3().T + 50.0
    m0 = assemble_mesh_3d(exact, cells, [0] * len(cells))
    m1 = assemble_mesh_3d(np.round(exact, 4), cells, [0] * len(cells))
    assert len(m1.faces) == len(m0.faces) == 588
    cf = [f for f in m1.faces if (f[0] < 8) != (f[1] < 8)]
    assert len(cf) == 36 and sum(f[2] for f in cf) == pytest.approx(400.0, rel=1e-5)
    assert sum(b[1] for b in m1.bfaces) == pytest.approx(4000.0, rel=1e-5)
    assert _k(m1) == pytest.approx(_k(m0), abs=1e-6)


def test_hpmr_drum_band_rounded_coordinates():
    """HP-MR drum band (refine=3, one level of 2:1 hanging nodes) with nodes
    rounded to 1e-4 cm keeps every coarse/fine face; k within 1 pcm.

    Before the fix (2026-12-16): 5096 interior faces instead of 5544, boundary
    length 3141 cm instead of 834 cm, k 0.99349 vs 1.00189 (-840 pcm). Break
    checked: _PAIR_RTOL = 1e-12 -> raises "... lie inside the mesh".
    """
    from garnet.benchmarks import hpmr_problem
    part = hpmr_problem(3, mesh="local", data="placeholder", levels=1, absorber="centroid")
    mesh, cmat, mats, alpha = part.mesh, part.cell_material, part.materials, part.alpha_boundary
    m1 = assemble_mesh(np.round(mesh.coords, 4), mesh.cells, cmat)
    assert len(m1.faces) == len(mesh.faces)
    assert sum(b[1] for b in m1.bfaces) == pytest.approx(
        sum(b[1] for b in mesh.bfaces), rel=1e-5)
    k = [UnstructuredDiffusionSolver(m, mats, cmat, alpha_boundary=alpha, device="cpu")
         .solve(tol_k=1e-10, tol_source=1e-9).k_eff for m in (mesh, m1)]
    assert k[1] == pytest.approx(k[0], abs=1e-5)


@pytest.mark.parametrize("which", ["quads", "rotated tris", "tets", "hexes"])
def test_conforming_mesh_unchanged_by_the_search(which, monkeypatch):
    """On a conforming mesh the non-conforming search is a no-op: the Mesh is
    bit-for-bit the one assembled with the search returning nothing (also
    checked against the pre-fix module on 7 meshes, 2026-12-16).

    Break checked: a _match_nonconforming wrapper giving boundary face 0 a
    leftover 1e-15 smaller than the face fails all four meshes.
    """
    if which == "quads":
        coords, cells = _squares((2, 2, 2))
    elif which == "rotated tris":
        coords, quads = _squares((3,), ny=2)
        cells = [t for q in quads for t in ((q[0], q[1], q[2]), (q[0], q[2], q[3]))]
        coords = coords @ _rot2(17.0).T - 3.0
    elif which == "tets":
        coords, hexes = _hex_blocks(2, 2)
        # Kuhn split around the 0-6 diagonal: conforming between translated cubes.
        cells = [tuple(h[i] for i in t) for h in hexes for t in
                 ((0, 1, 2, 6), (0, 2, 3, 6), (0, 3, 7, 6), (0, 7, 4, 6),
                  (0, 4, 5, 6), (0, 5, 1, 6))]
    else:
        coords, cells = _hex_blocks(3, 3)
        coords = coords @ _rot3().T
    build = assemble_mesh if coords.shape[1] == 2 else assemble_mesh_3d
    m_on = build(coords, cells, [0] * len(cells))
    monkeypatch.setattr(gm, "_match_nonconforming", lambda *a, **k: ([], {}))
    m_off = build(coords, cells, [0] * len(cells))
    assert m_on.faces == m_off.faces and m_on.bfaces == m_off.bfaces
    for a in ("face_normal", "face_center", "bface_normal", "bface_center"):
        assert np.array_equal(getattr(m_on, a), getattr(m_off, a))


def _hanging_pair(shift):
    """A 1 cm coarse square left of three 1/3 cm-tall fine cells; the two
    hanging nodes on x = 1 are moved by ``shift`` along x."""
    t = 1.0 / 3.0
    coords = np.array([(0, 0), (1, 0), (1, 1), (0, 1),            # coarse 0-3
                       (1 + shift, t), (1 + shift, 2 * t),         # hanging 4, 5
                       (2, 0), (2, t), (2, 2 * t), (2, 1)], float)  # right 6-9
    cells = [(0, 1, 2, 3), (1, 6, 7, 4), (4, 7, 8, 5), (5, 8, 9, 2)]
    return coords, cells


def test_round_off_gap_pairs_but_a_larger_one_raises():
    """Hanging nodes 5e-5 cm off the coarse face (within 1e-3 of the 1/3 cm
    fine face) pair; 0.01 cm off, the interface can no longer pair and the
    four faces whose outside is meshed raise instead of turning into internal
    vacuum.

    Break checked: _check_internal_boundaries replaced by a no-op -> the 0.01
    cm mesh assembles silently with 2.33 cm of internal boundary (no raise).
    """
    coords, cells = _hanging_pair(5e-5)
    m = assemble_mesh(coords, cells, [0] * 4)
    assert len(m.faces) == 5                        # 3 coarse/fine + 2 fine/fine
    assert sum(b[1] for b in m.bfaces) == pytest.approx(6.0, rel=1e-4)   # outer only
    coords, cells = _hanging_pair(1e-2)
    with pytest.raises(ValueError, match=r"4 boundary faces .* lie inside the mesh"):
        assemble_mesh(coords, cells, [0] * 4)


def test_gap_and_overlap_between_blocks():
    """Two unit squares with distinct nodes on the shared side: a 5e-4 cm gap
    pairs into one interior face; a 0.01 cm gap or overlap raises, naming the
    location.

    Break checked: no-op check -> both bad meshes assemble with 2 cm of
    internal boundary.
    """
    def two(dx):
        coords = np.array([(0, 0), (1, 0), (1, 1), (0, 1),
                           (1 + dx, 0), (2 + dx, 0), (2 + dx, 1), (1 + dx, 1)], float)
        return assemble_mesh(coords, [(0, 1, 2, 3), (4, 5, 6, 7)], [0, 0])

    m = two(5e-4)
    assert len(m.faces) == 1 and m.faces[0][2] == pytest.approx(1.0)
    for dx in (1e-2, -1e-2):
        with pytest.raises(ValueError, match=r"2 boundary faces .*\[1\.0, 0\.5\]"):
            two(dx)


def test_partly_covered_3d_face_is_not_an_internal_boundary():
    """A 3 x 1 x 1 coarse hex with one unit hex on the middle of its top face:
    the uncovered remainder (area 2, two strips) has its area-weighted centre
    on the covered middle, so its probe lands in the fine hex. That hex is the
    owner's neighbour, so no raise; the surface area is conserved.

    Break checked: the neighbour exemption removed -> raises "1 boundary
    faces".
    """
    nodes, coords = {}, []
    cells = (_hex_box((0, 0, 0), (3, 1, 1), (1, 1, 1), nodes, coords)
             + _hex_box((1, 0, 1), (2, 1, 2), (1, 1, 1), nodes, coords))
    m = assemble_mesh_3d(np.array(coords, float), cells, [0, 0])
    assert len(m.faces) == 1 and m.faces[0][2] == pytest.approx(1.0)
    assert sum(b[1] for b in m.bfaces) == pytest.approx(14.0 - 1.0 + 6.0 - 1.0)


def _grid_minus(n, holes, dim):
    """n^dim unit cells with the cells in ``holes`` (index tuples) left out."""
    if dim == 2:
        coords, cells = _squares((n,), h=float(n), ny=1)
        idx = [(i, j) for i in range(n) for j in range(n)]
    else:
        nodes, coords = {}, []
        cells = _hex_box((0, 0, 0), (n, n, n), (n, n, n), nodes, coords)
        coords = np.array(coords, float)
        idx = [(i, j, k) for i in range(n) for j in range(n) for k in range(n)]
    keep = [c for c, ij in zip(cells, idx) if ij not in holes]
    return coords, keep


@pytest.mark.parametrize("dim, n, hole, nfaces, centre", [
    (2, 5, (2, 2), 4, [2.5, 2.5]), (3, 3, (1, 1, 1), 6, [1.5, 1.5, 1.5])])
def test_enclosed_cavity_warns(dim, n, hole, nfaces, centre):
    """A mesh with one cell left out of its middle warns: the cavity's faces
    are counted and its centre named.

    Break checked: no-op check -> no warning; cavity sign test flipped
    (SX > 0) -> the hole is missed and the outer surface reported instead.
    """
    coords, cells = _grid_minus(n, {hole}, dim)
    build = assemble_mesh if dim == 2 else assemble_mesh_3d
    with pytest.warns(UserWarning, match=rf"{nfaces} boundary faces bound 1 cavities"
                      rf".*{centre}".replace("[", r"\[").replace("]", r"\]")):
        build(coords, cells, [0] * len(cells))


@pytest.mark.parametrize("shape", ["U 2D", "two bodies 2D", "notch 3D"])
def test_open_outer_shapes_do_not_warn(shape):
    """Non-convex outer boundaries (a U whose slot walls face each other, two
    separate bodies, a 3-D block with a notch) are outer hull, not cavities:
    no warning, no raise.

    Break checked: cavity sign test flipped (SX > 0) -> every one warns.
    """
    if shape == "U 2D":
        coords, cells = _grid_minus(3, {(1, 2)}, 2)
        build = assemble_mesh
    elif shape == "two bodies 2D":
        coords = np.array([(0, 0), (1, 0), (1, 1), (0, 1),
                           (3, 0), (4, 0), (4, 1), (3, 1)], float)
        cells, build = [(0, 1, 2, 3), (4, 5, 6, 7)], assemble_mesh
    else:
        coords, cells = _grid_minus(3, {(1, 1, 2), (1, 0, 2), (1, 2, 2)}, 3)
        build = assemble_mesh_3d
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        build(coords, cells, [0] * len(cells))
