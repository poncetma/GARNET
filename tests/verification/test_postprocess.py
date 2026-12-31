"""The common view of steady results, the basic results and the VTK files.

The files are read back by the small parser below, which shares nothing with
the writer, and by PyVista where it is installed. Every check was run against
the defects its docstring names, one at a time (2026-12-30); how far each then
missed is given there. Defects that only raise or lose a name are listed last:
a wrong offset between the appended arrays makes every file unreadable, a CSV
without the index keeps 78 of 86 rows, power on an adjoint raises.
"""

import csv
import json
import re
import zlib

import numpy as np
import pytest

import garnet
from garnet import (SN, SN2D1D, CylindricalModel, Grid, HexLattice, Material, MeshModel, Model,
                    TriGrid, TriReactor, assemble_mesh, assemble_mesh_3d, extrude_mesh, steady_view)

TIGHT = dict(tol_k=1e-9, tol_source=1e-8, device="cpu")


def material(name, d, sa, nsf, down, kappa=None):
    return Material(name=name, diffusion=d, sigma_a=sa, nu_sigma_f=nsf,
                    sigma_s=[[0.0, down], [0.0, 0.0]], total=1.0 / (3.0 * np.array(d)),
                    kappa_fission=kappa)


FUEL = material("fuel", [1.4, 0.4], [0.010, 0.080], [0.007, 0.135], 0.02, [0.003, 0.05])
HOT = material("hot fuel", [1.4, 0.4], [0.010, 0.075], [0.008, 0.150], 0.02, [0.0036, 0.056])
REFL = material("reflector", [1.3, 0.3], [0.001, 0.020], [0.0, 0.0], 0.03)
B4C = material("B4C", [0.9, 0.1], [0.050, 2.000], [0.0, 0.0], 0.001)


# ------------------------------------------------------------- an own reader
def read_vtu(path):
    """{array name: values} of a file written with appended zlib blocks."""
    raw = open(path, "rb").read()
    head, body = raw.split(b'<AppendedData encoding="raw">\n_', 1)
    head, out = head.decode(), {}
    kinds = {"Float32": "<f4", "Float64": "<f8", "Int32": "<i4", "Int64": "<i8", "UInt8": "u1"}
    for tag in re.findall(r'<DataArray [^>]*format="appended"[^>]*/>', head):
        a = dict(re.findall(r'(\w+)="([^"]*)"', tag))
        at = int(a["offset"])
        blocks = int(np.frombuffer(body, "<u8", 1, at)[0])
        sizes = np.frombuffer(body, "<u8", blocks, at + 24)
        at, data = at + 24 + 8 * blocks, b""
        for size in sizes:
            data += zlib.decompress(body[at:at + int(size)])
            at += int(size)
        out[a["Name"]] = np.frombuffer(data, kinds[a["type"]])
    for name, count, text in re.findall(r'<DataArray type="String" Name="(\w+)" NumberOfTuples='
                                        r'"(\d+)" format="ascii">([\d ]*)<', head):
        out[name] = bytes(map(int, text.split())).decode().split("\0")[:int(count)]
    for name, text in re.findall(r'<DataArray type="Float64" Name="(\w+)" NumberOfTuples="1" '
                                 r'format="ascii">([^<]*)<', head):
        out[name] = float(text)
    out["Points"] = out["Points"].reshape(-1, 3)
    return out


# outward faces of the VTK solids (VTK file formats, figure of the linear cells)
SOLIDS = {10: [(0, 1, 3), (1, 2, 3), (2, 0, 3), (0, 2, 1)],
          12: [(0, 4, 7, 3), (1, 2, 6, 5), (0, 1, 5, 4), (3, 7, 6, 2), (0, 3, 2, 1), (4, 5, 6, 7)],
          13: [(0, 1, 2), (3, 5, 4), (0, 3, 4, 1), (1, 4, 5, 2), (2, 5, 3, 0)]}


def solid(points, faces):
    """Signed volume (positive with outward faces), by the divergence theorem."""
    origin, total = points[faces[0][0]], 0.0
    for face in faces:
        p = points[list(face)] - origin
        for i in range(1, len(p) - 1):
            total += np.dot(p[0], np.cross(p[i], p[i + 1])) / 6.0
    return total


def measure(f):
    """(signed measures, vertex means) of the cells from points and connectivity."""
    size, middle = [], []
    start = 0
    for c, (end, kind) in enumerate(zip(f["offsets"], f["types"])):
        nodes = f["connectivity"][start:end]
        p = f["Points"][nodes]
        middle.append(p.mean(0))
        if kind in SOLIDS:
            size.append(solid(p, SOLIDS[kind]))
        elif kind == 42:
            stop = f["faceoffsets"][c]
            before = f["faceoffsets"][:c]
            at = int(before[before >= 0].max()) if np.any(before >= 0) else 0
            count, at, faces = f["faces"][at], at + 1, []
            for _ in range(count):
                faces.append(f["faces"][at + 1:at + 1 + f["faces"][at]])
                at += 1 + f["faces"][at]
            assert at == stop
            # closed: every edge belongs to two faces
            edges = [frozenset(e) for q in faces for e in zip(q, np.roll(q, 1))]
            assert all(edges.count(e) == 2 for e in edges) and set(nodes) == set(np.hstack(faces))
            # the faces' sense is free: orient each away from the middle
            centre = p.mean(0)
            size.append(sum(abs(solid(np.vstack([f["Points"][list(q)], centre]),
                                      [tuple(range(len(q)))] + [(i, len(q), (i + 1) % len(q))
                                                                for i in range(len(q))]))
                            for q in faces))
        else:
            cross = sum(np.cross(p[i] - p[0], p[i + 1] - p[0]) for i in range(1, len(p) - 1))
            size.append(0.5 * np.linalg.norm(cross))
        start = end
    return np.array(size), np.array(middle)


# --------------------------------------------------------------- the geometries
def cart(ndim):
    size, cells = (30.0, 16.0, 40.0)[:ndim], (6, 4, 5)[:ndim]
    box = dict(zip("xyz", ((0, 20), (0, 8), (0, 24))[:ndim]))
    return Model(size=size, cells=cells).fill(REFL).add_box(FUEL, **box)


def r_z():
    return CylindricalModel(radius=30.0, height=40.0, cells=(6, 5)).fill(REFL).add_box(
        FUEL, r=(0, 20), z=(0, 24))


def hexes(nz=None, refine=2, outside=None):
    """Seven hexagons, one of them hot, one a drum off its symmetric angle."""
    core = HexLattice(pitch=12.0, refine=refine).set_disk(1, FUEL).set_site((1, 0), HOT)
    around = {} if outside is None else dict(outside=outside)
    core.set_drum((0, -1), body=REFL, absorber=B4C, inner_radius=4.0, outer_radius=5.5,
                  arc_deg=110.0, angle_deg=40.0, **around)
    if nz:
        core.extrude(30.0, nz).add_axial_region(REFL, z=(20.0, 30.0))
    return core


def bare_triangles():
    """A triangular reactor without a raster, layers partly inactive."""
    active = np.ones((3, 4, 2, 2), bool)
    active[0, 0, 0], active[2, 3, :, 1] = False, False
    fuel = np.zeros(active.shape, int)
    fuel[:2, :2] = 1
    return TriReactor(TriGrid((3, 4, 2, 2), side=6.0, height=14.0), [REFL, FUEL], fuel,
                      active=active)


PENTAGON = ([(0, 0), (12, 0), (12, 7), (6, 11), (0, 7), (20, 0), (20, 7)],
            [(0, 1, 2, 3, 4), (1, 5, 6, 2)])


def polygons(solid_=False):
    plane = assemble_mesh(np.array(PENTAGON[0], float), PENTAGON[1], [1, 2])
    mesh = extrude_mesh(plane, [0.0, 4.0, 10.0]) if solid_ else plane
    return MeshModel(mesh).fill(REFL).assign(FUEL, tag=1)


def tetrahedra():
    """A box of six tetrahedra, every other one with two corners exchanged."""
    p = np.array([(x, y, z) for z in (0, 9.0) for y in (0, 7.0) for x in (0, 8.0)])
    cells = [(0, 1, 3, 7), (0, 1, 7, 5), (0, 5, 7, 4), (0, 3, 2, 7), (0, 2, 6, 7), (0, 6, 4, 7)]
    cells = [c if i % 2 else (c[1], c[0], *c[2:]) for i, c in enumerate(cells)]
    return MeshModel(assemble_mesh_3d(p, cells, [1, 1, 1, 2, 2, 2])).fill(REFL).assign(FUEL, tag=1)


def tilted():
    """Triangles in a tilted plane, as Gmsh writes a planar mesh."""
    u, v = np.array([0.6, 0.0, 0.8]), np.array([0.0, 1.0, 0.0])
    plane = [(0, 0), (10, 0), (10, 8), (0, 8), (18, 0)]
    p = np.array([5.0 + a * u + b * v for a, b in plane])
    return MeshModel(assemble_mesh(p, [(0, 1, 2), (0, 2, 3), (1, 4, 2)], [1, 1, 2])
                     ).fill(REFL).assign(FUEL, tag=1)


CASES = {
    "1-D": lambda: cart(1), "2-D": lambda: cart(2), "3-D": lambda: cart(3), "r-z": r_z,
    "hexagons": lambda: hexes().build(), "prisms": lambda: hexes(3).build(),
    "triangles without raster": bare_triangles,
    "hanging squares": lambda: cart(2).refine("fuel"),
    "hanging boxes": lambda: cart(3).refine("fuel", axial=True),
    "hanging triangles": lambda: hexes().refine_mesh("drums"),
    "hanging prisms": lambda: hexes(3).refine_mesh("drums"),
    "polygons": polygons, "polygonal prisms": lambda: polygons(True),
    "tetrahedra": tetrahedra, "tilted plane": tilted}


@pytest.fixture(scope="module")
def solved():
    done = {}

    def solve(name):
        if name not in done:
            model = CASES[name]()
            done[name] = model, model.steady(**TIGHT)
        return done[name]
    return solve


# ------------------------------------------------------------------ the files
@pytest.mark.parametrize("name", CASES)
def test_the_cells_of_the_file_have_the_solvers_volumes(name, solved, tmp_path):
    """Volumes from the points and corners of the file (signed: the corner
    order must be VTK's) against the solver's cell volumes; a plane cell times
    its thickness, an r-z cell turned about the axis (Pappus).
    Broken on purpose (relative miss, against 1e-11): wedges or tetrahedra in
    the other sense 2, up and down triangles exchanged 0.33 to 1, one mean
    volume for all cells 0.46 to 5, x and y of a box exchanged 1; a polyhedron
    whose top is its bottom again has the right volume but open edges."""
    _, result = solved(name)
    f = read_vtu(result.to_vtk(tmp_path / "a.vtu", dtype=np.float64))
    size, middle = measure(f)
    if name == "r-z":
        size = size * 2.0 * np.pi * middle[:, 0]
    want = result.cell_volumes[result._active]
    assert len(size) == result._active.sum()
    np.testing.assert_allclose(size, want, rtol=1e-11)
    np.testing.assert_array_equal(f["volume"], want)


@pytest.mark.parametrize("name", CASES)
def test_the_rates_of_the_file_are_the_solvers(name, solved, tmp_path):
    """Power, production and absorption summed over the file, cross sections
    looked up by the names in the file, against the result's numbers.
    Broken on purpose (production, 1 to 1e-12): the groups exchanged 3.4 to
    3.9, the fields in Fortran order 0.73 to 1.07, the material map so 0.82 to
    0.95, the solver's normalisation 30 to 19200. The mixing weight counted
    for the other material moves the absorption from 0.532 to 0.572."""
    model, result = solved(name)
    f = read_vtu(result.to_vtk(tmp_path / "a", total_power=5e3, dtype=np.float64))
    assert f["power_density"] @ f["volume"] == pytest.approx(5e3, rel=1e-12)
    table = {m.name: m for m in (FUEL, HOT, REFL, B4C)}
    names = [n for n in f["material_names"]]

    def rate(field):
        xs = np.array([getattr(table[n], field) if n in table else [0.0, 0.0] for n in names])
        cell = xs[f["material"]]
        if "mix_material" in f:
            w = f["absorber_fraction"][:, None]
            cell = (1.0 - w) * cell + w * xs[np.maximum(f["mix_material"], 0)]
        return sum((cell[:, g] * f[f"flux_g{g}"]) @ f["volume"] for g in range(2))
    assert rate("nu_sigma_f") == pytest.approx(1.0, rel=1e-12)
    assert rate("sigma_a") * f["k_eff"] == pytest.approx(result.absorbed_fraction, rel=1e-12)
    density = result.power_density(5e3)
    np.testing.assert_array_equal(f["power_density"], density.reshape(-1)[f["cell"]])


def centre_of(f, chosen):
    _, middle = measure(f)
    weight = f["volume"] * chosen
    return weight @ middle / weight.sum()


def test_a_cartesian_core_is_where_it_was_painted(solved, tmp_path):
    """The fuel box x 0-20, y 0-8, z 0-24 cm has its centre at (10, 4, 12), in
    the plain and the refined file; in r-z the fuel is at r < 20, z < 24.
    Broken on purpose: with x and y exchanged the centre is 6 cm off."""
    for name in ("3-D", "hanging boxes"):
        f = read_vtu(solved(name)[1].to_vtk(tmp_path / "a.vtu"))
        fuel = f["material"] == f["material_names"].index("fuel")
        np.testing.assert_allclose(centre_of(f, fuel), (10.0, 4.0, 12.0), atol=1e-6)
    f = read_vtu(solved("r-z")[1].to_vtk(tmp_path / "a.vtu"))
    p = f["Points"][f["connectivity"].reshape(-1, 4)[f["material"] == 1]]
    np.testing.assert_allclose(p.max((0, 1)), (20.0, 0.0, 24.0), atol=1e-9)
    # the solution is where the fuel is, not only the map
    assert np.all((f["power_density"] > 0.0) == (f["material"] == 1))


@pytest.mark.parametrize("name", ["hexagons", "prisms", "hanging triangles", "hanging prisms"])
def test_a_hexagonal_core_is_where_it_was_placed(name, solved, tmp_path):
    """The hot hexagon (R, C) = (1, 0) of pitch 12 has its centre at (6, 10.39)
    and every one of its cells inside it; the absorber of the drum at (-12, 0)
    points where the arc was turned: from the drum centre away from the core
    (azimuth 180) by 180 + 40 degrees, so to azimuth 40.
    Broken on purpose: x and y exchanged (the mirrored lattice) puts the hot
    hexagon at (10.39, 6), up and down triangles exchanged move it to
    (8, 11.7)."""
    f = read_vtu(solved(name)[1].to_vtk(tmp_path / "a.vtu", dtype=np.float64))
    _, middle = measure(f)
    hot = f["material"] == f["material_names"].index("hot fuel")
    centre = np.array([6.0, 6.0 * np.sqrt(3.0)])
    np.testing.assert_allclose(centre_of(f, hot)[:2], centre, atol=1e-9)
    start = np.concatenate([[0], f["offsets"][:-1]])
    corners = f["Points"][f["connectivity"]]
    owner = np.repeat(np.arange(len(start)), f["offsets"] - start)
    reach = corners[hot[owner], :2] - centre
    normal = np.radians([0.0, 60.0, 120.0])
    assert np.abs(reach @ [np.cos(normal), np.sin(normal)]).max() < 6.0 + 1e-9
    d = centre_of(f, f["absorber_fraction"])[:2] - (-12.0, 0.0)
    # 3 degrees: the cells weigh the arc by whole triangles
    assert np.degrees(np.arctan2(d[1], d[0])) == pytest.approx(40.0, abs=3.0)
    if "prisms" in name:
        assert middle[hot, 2].max() < 20.0


@pytest.mark.parametrize("name", ["hexagons", "prisms", "triangles without raster"])
def test_the_triangles_lie_where_the_refined_mesh_has_them(name, solved):
    """Cell by cell against the mesh :meth:`TriReactor.refine` builds from its
    own integer nodes, here without splitting any cell. Broken on purpose:
    an origin one rhombus off misses by the side of a triangle (6 cm), and is
    seen by this test alone."""
    model, result = solved(name)
    mesh = model.refine(levels=0)
    np.testing.assert_array_equal(mesh.parent, np.flatnonzero(result._active))
    np.testing.assert_allclose(steady_view(result).cells.vertex_mean[:, :mesh.mesh.centroid.shape[1]],
                               mesh.mesh.centroid, atol=1e-9)


def test_a_tilted_mesh_keeps_the_coordinates_of_its_file(solved, tmp_path):
    """The nodes are those given to the mesh, not those of its own plane."""
    f = read_vtu(solved("tilted plane")[1].to_vtk(tmp_path / "a.vtu"))
    want = np.array([5.0 + a * np.array([0.6, 0, 0.8]) + b * np.array([0, 1.0, 0])
                     for a, b in [(0, 0), (10, 0), (10, 8)]])
    np.testing.assert_allclose(f["Points"][f["connectivity"][:3]], want, atol=1e-9)


# --------------------------------------------------------------- the methods
METHODS = {"2-D": ("diffusion", "sp3", "sp5", "sdp1", "sdp3", "sn"),
           "3-D": ("diffusion", "sp3", "sdp2", "sn-2d1d"),
           "hexagons": ("diffusion", "sp3", "sdp3", "sn"),
           "prisms": ("diffusion", "sp3", "sn", "sn-2d1d"),
           "hanging squares": ("diffusion", "sp3", "sdp1", "sn")}


@pytest.mark.parametrize("name", METHODS)
def test_every_method_gives_the_same_view(name, tmp_path):
    """Names, shapes, dtypes and the unit production are the same for every
    method, and the counts that do not apply are None. The solvers' own
    normalisations are not compared: they are arbitrary. Broken on purpose:
    the solver's normalisation, sweeps reported as inner iterations and the
    device as requested ("cpu") instead of the one used each fail it."""
    model, seen = CASES[name](), []
    for method in METHODS[name]:
        view = steady_view(model.steady(method, device="cpu"))
        assert view.method == method and view.converged and view.device == "cpu (numpy)"
        transport = method.startswith("sn")
        assert (view.sweeps is None) != transport and (view.inner_iterations is None) == transport
        assert view.k_history[-1] == pytest.approx(view.k_eff, rel=1e-3)
        f = read_vtu(view.to_vtk(tmp_path / "a.vtu"))
        seen.append({k: (v.shape, v.dtype) for k, v in f.items() if isinstance(v, np.ndarray)})
        nsf = np.array([m.nu_sigma_f for m in view.materials])[f["material"]]
        assert sum(nsf[:, g] * f[f"flux_g{g}"] @ f["volume"] for g in range(2)
                   ) == pytest.approx(1.0, rel=1e-6)
        assert f["power_density"] @ f["volume"] == pytest.approx(1.0, rel=1e-6)
        keys = set(view.basic_results())
        assert keys >= {"k_eff", "balance", "peaking", "materials", "sweeps"}
        seen[-1]["results"] = keys
    assert all(s == seen[0] for s in seen)


def test_a_low_level_result_gives_the_models_view():
    """Solver results with their grid, materials and map (or the model) against
    ``steady`` of the same core, balance and power included. Broken on
    purpose: dropping the volume mixing or the raster fails it."""
    model = hexes().build()
    parts = dict(active=model.active, mix_material=model.mix_material,
                 mix_weight=model.mix_weight)
    for method, solver, own in (
            ("diffusion", garnet.TriDiffusionEigenSolver(model.grid, model.materials,
                                                         model.material_map, device="cpu", **parts), {}),
            ("sn", garnet.TriSNTransportSolver(model.grid, model.materials, model.material_map,
                                               device="cpu", **parts), {})):
        raw = solver.solve(tol_k=1e-9, tol_source=1e-8, **own)
        want = steady_view(model.steady(method, **TIGHT))
        for view in (steady_view(raw, solver=solver, materials=model.materials, method=method,
                                 material_map=model.material_map, raster=model.raster,
                                 pitch=12.0, **parts),
                     steady_view(raw, model, method=method, solver=solver)):
            a, b = view.basic_results(10.0), want.basic_results(10.0)
            assert (a["method"], a["sweeps"] is None, a["device"]) == (
                b["method"], b["sweeps"] is None, b["device"])
            assert a["balance"]["leakage_fraction"] == pytest.approx(
                b["balance"]["leakage_fraction"], rel=1e-6)
            for key in ("materials", "assemblies"):
                np.testing.assert_allclose([r["power_W"] for r in a[key]],
                                           [r["power_W"] for r in b[key]], rtol=1e-6)
            np.testing.assert_array_equal(view.cells.points, want.cells.points)


# ------------------------------------------------------------- basic results
def test_the_power_tables_add_up(solved):
    """Material, layer and assembly powers of the prisms against sums written
    out here from the power density and the known positions. Broken on
    purpose: layers from the top miss by 100 %, sites named (C, R) put the
    drum's zero power on a fuelled hexagon."""
    model, result = solved("prisms")
    out = result.basic_results(2e3)
    power = result.power_density(2e3) * result.cell_volumes
    np.testing.assert_allclose([r["power_W"] for r in out["layers"]], power.sum((0, 1, 2)))
    assert [r["z_high_cm"] for r in out["layers"]] == pytest.approx([10.0, 20.0, 30.0])
    by_name = {r["name"]: r for r in out["materials"]}
    ids = [m.name for m in model.materials]
    for name in ("fuel", "hot fuel"):
        assert by_name[name]["power_W"] == pytest.approx(
            power[model.material_map == ids.index(name)].sum(), rel=1e-12)
        assert by_name[name]["index"] == ids.index(name)
    site = {r["name"]: r for r in out["assemblies"]}
    assert len(site) == 7 and site["(0, -1)"]["power_W"] == 0.0
    assert site["(1, 0)"]["power_W"] == pytest.approx(by_name["hot fuel"]["power_W"], rel=1e-12)
    assert (site["(1, 0)"]["x_cm"], site["(1, 0)"]["y_cm"]) == pytest.approx((6.0, 108**0.5))
    shares = [r["power_W"] for r in out["assemblies"]]
    assert sum(shares) == pytest.approx(2e3)
    assert out["peaking"]["assembly_power"] == pytest.approx(max(shares) / (2e3 / 6))
    density = result.power_density(2e3)
    producing = density > 0.0
    assert out["peaking"]["power"] == pytest.approx(
        density.max() * result.cell_volumes[producing].sum() / 2e3, rel=1e-12)
    assert out["peaking"]["axial_power"] == pytest.approx(
        max(power.sum((0, 1, 2))[:2]) / 1e3, rel=1e-12)
    assert out["balance"]["absorbed_fraction"] == result.absorbed_fraction


def test_an_integer_map_and_pins(solved):
    """Assemblies of a Cartesian core by a map (-1 outside), and the pin powers
    of the hexagons against :meth:`pin_powers`."""
    _, result = solved("2-D")
    halves = np.where(np.arange(6) < 2, 7, 9)[:, None, None] * np.ones((1, 4, 1), int)
    halves[4:] = -1
    out = result.basic_results(assemblies=halves)["assemblies"]
    power = result.power_density(1.0) * result.cell_volumes
    assert [r["name"] for r in out] == ["7", "9"]
    np.testing.assert_allclose([r["power_fraction"] for r in out],
                               [power[:2].sum(), power[2:4].sum()], rtol=1e-12)
    _, result = solved("hexagons")
    pins = dict(sites=[(0.0, 0.0), (6.0, 108**0.5)], pin_centres=[(-2.0, 0.0), (2.0, 1.0)],
                form=[0.9, 1.1])
    out = result.basic_results(pins=pins)
    power, _ = result.pin_powers(**pins)
    np.testing.assert_allclose(out["pins"]["relative_power"], power / power.mean())
    assert out["peaking"]["pin_power"] == pytest.approx(power.max() / power.mean())


def test_json_and_csv_hold_the_dictionary(solved, tmp_path):
    _, result = solved("prisms")
    view = steady_view(result)
    want = view.basic_results(2e3)
    assert json.loads(view.to_json(tmp_path / "a.json", 2e3).read_text()) == want
    with open(view.to_csv(tmp_path / "a.csv", 2e3), newline="") as file:
        rows = list(csv.DictReader(file))
    found = {(r["table"], r["index"], r["name"], r["quantity"]): r["value"] for r in rows}
    assert len(found) == len(rows)
    assert float(found["", "", "", "k_eff"]) == want["k_eff"]
    assert float(found["layers", "1", "", "power_W"]) == want["layers"][1]["power_W"]
    assert float(found["peaking", "", "", "power"]) == want["peaking"]["power"]


def test_sph_factors_reach_the_table_and_their_zones(tmp_path):
    """SPH-DF of a coarse on a fine hexagonal core: the factors in the file are
    those of the zone at the cell's position, the table has them by index.
    Broken on purpose: the zones in reverse order miss by 4 %."""
    def core(refine):
        out = HexLattice(pitch=12.0, refine=refine).set_disk(1, REFL).set_site((0, 0), FUEL)
        return out.set_site((1, 0), HOT).build()
    fine, coarse = core(4), core(2)
    reference = fine.steady(**TIGHT)
    sph = coarse.sph(reference, fine.material_map, device="cpu")
    result = sph.model.steady(**TIGHT)
    f = read_vtu(result.to_vtk(tmp_path / "a.vtu", sph=sph, dtype=np.float64))
    _, middle = measure(f)
    names = [m.name for m in coarse.materials]
    for centre, name in (((0.0, 0.0), "fuel"), ((6.0, 108**0.5), "hot fuel")):
        inside = np.hypot(*(middle[:, :2] - centre).T) < 5.0
        for g in range(2):
            np.testing.assert_array_equal(f[f"sph_g{g}"][inside],
                                          sph.factors[names.index(name), g])
    table = result.basic_results(sph=sph)["sph"]
    row = table["factors"][names.index("hot fuel")]
    # model.sph renames the corrected materials; the index is the coarse model's
    assert row["name"] == result._materials[row["index"]].name
    assert row["mu"] == sph.factors[names.index("hot fuel")].tolist()
    assert len({round(x, 9) for r in table["factors"] for x in r["mu"]}) > 4
    zones = [r["name"] for r in table["boundary_factors"]]
    assert zones == [result._materials[b].name for b in sph.boundary_regions]
    at = f["material"] == sph.boundary_regions[0]
    np.testing.assert_array_equal(f["boundary_factor_g1"][at], sph.bcf[0, 1])


# ------------------------------------------------------------------- moments
def slab(order, **options):
    """A one-group zero-flux slab: its flux is one sine, moments included."""
    st, n, length = 0.5, 20, 12.0
    fuel = Material(name="fuel", diffusion=[1.0 / (3.0 * st)], sigma_a=[0.2], nu_sigma_f=[0.3],
                    total=[st])
    model = Model(size=length, cells=n).fill(fuel).set_boundary("zero-flux")
    b2 = (2.0 * n / length * np.sin(0.5 * np.pi / n)) ** 2         # of the difference scheme
    return model.steady(order, tol_k=1e-11, tol_source=1e-10, device="cpu", keep_solver=True,
                        **options), np.sqrt(b2), st


@pytest.mark.parametrize("order, unknowns", [("sp3", 2), ("sp5", 3), ("sp7", 4)])
def test_the_moments_of_sp_n_are_those_of_p_n(order, unknowns):
    """In a slab SP_N is P_N: phi_l / phi_0 from the P_N chain
    l phi_(l-1)' + (l+1) phi_(l+1)' + (2l+1) Sigma phi_l = 0 (l > 0), solved
    here with sines for even and cosines for odd l. Broken on purpose
    (against 1e-6): moments with the factor 2l+1 miss by 4 to 12 times, the
    solver's U_i written as moments by 2 to 6 times."""
    result, b, st = slab(order)
    top = 2 * unknowns                                            # l = 0 .. 2M - 1
    chain = np.zeros((top, top))
    for l in range(top):
        chain[l, l] = (2 * l + 1) * st
        sign = -b if l % 2 == 0 else b                            # cos' = -b sin, sin' = b cos
        if l > 0:
            chain[l, l - 1] = sign * l
        if l + 1 < top:
            chain[l, l + 1] = sign * (l + 1)
    phi = np.concatenate([[1.0], np.linalg.solve(chain[1:, 1:], -chain[1:, 0])])
    moments = steady_view(result).moments()
    assert moments.shape == (1, unknowns, *result.flux.shape[1:])
    np.testing.assert_allclose(moments[0] / result.flux[0],
                               np.broadcast_to(phi[::2, None, None, None], moments.shape[1:]),
                               rtol=1e-6)


@pytest.mark.parametrize("order", ["sdp1", "sdp2", "sdp3"])
def test_the_moments_do_not_depend_on_the_solvers_basis(order):
    """The symmetrised bases (a scaling; for SDP3 a full matrix) and the plain
    one give the same moments. Broken on purpose (against 1e-5): the basis
    ignored for l > 0 misses by 12 % (SDP1), 1.6 % (SDP2) and 90 % (SDP3)."""
    a, b = (slab(order, solver_kwargs=dict(symmetrize=s))[0] for s in (True, False))
    assert a.solver._symmetrize and not b.solver._symmetrize
    x, y = steady_view(a).moments(), steady_view(b).moments()
    for m in range(x.shape[1]):
        np.testing.assert_allclose(x[0, m] / a.flux[0], y[0, m] / b.flux[0], rtol=1e-5)
    assert np.abs(x[0, 1] / a.flux[0]).min() > 1e-3               # not all zero


def test_moments_in_the_file_and_their_refusals(tmp_path):
    model = cart(2)
    result = model.steady("sp3", keep_solver=True, device="cpu")
    view = steady_view(result)
    f = read_vtu(view.to_vtk(tmp_path / "a", ["flux", "moments"], groups=1, dtype=np.float64))
    assert "phi2_g1" in f and "phi2_g0" not in f and "phi0_g1" not in f
    np.testing.assert_allclose(f["phi2_g1"] / f["flux_g1"],
                               (view.moments()[1, 1] / result.flux[1]).reshape(-1))
    with pytest.raises(ValueError, match="keep_solver"):
        steady_view(model.steady("sp3", device="cpu")).moments()
    with pytest.raises(ValueError, match="no angular moments"):
        steady_view(model.steady("sn", device="cpu")).moments()
    result.solver.solve(max_outer=1)
    with pytest.raises(ValueError, match="another solve"):
        view.moments()


# ------------------------------------------------------------ angular moments
def slab_reference(length, st, ss, nsf, mirror, cells, order=32):
    """k and phi, J, integral P2(mu) psi of a one-group slab (vacuum on the
    right; vacuum or a ``mirror`` on the left), by S_N of its own: diamond
    difference in one direction, Gauss-Legendre, power iteration."""
    mu, w = np.polynomial.legendre.leggauss(order)
    w, h = w / 2.0, length / cells
    a = 2.0 * np.abs(mu) / h
    phi, k = np.ones(cells), 1.0
    for _ in range(4000):
        q, psi, edge = (ss + nsf / k) * phi, np.empty((order, cells)), np.zeros(order)
        left = mu < 0.0
        for i in reversed(range(cells)):
            psi[left, i] = (q[i] + a[left] * edge[left]) / (st + a[left])
            edge[left] = 2.0 * psi[left, i] - edge[left]
        edge = edge[::-1].copy() if mirror else np.zeros(order)
        for i in range(cells):
            psi[~left, i] = (q[i] + a[~left] * edge[~left]) / (st + a[~left])
            edge[~left] = 2.0 * psi[~left, i] - edge[~left]
        new = w @ psi
        k, off = k * new.sum() / phi.sum(), np.abs(new / new.sum() - phi / phi.sum()).max()
        phi = new
        if off < 1e-12:
            break
    return k, phi, (w * mu) @ psi, (w * (1.5 * mu**2 - 0.5)) @ psi


SLAB = dict(st=0.5, ss=0.1, nsf=0.5)


def slab_material():
    return Material(name="fuel", diffusion=[2.0 / 3.0], sigma_a=[0.4], nu_sigma_f=[0.5],
                    total=[0.5])


@pytest.mark.parametrize("axis", ["x", "y", "z"])
def test_the_moments_of_a_slab(axis):
    """J and the P2 moment along the slab against a one-direction S_N of the
    test itself: Cartesian S_N along x (mirror on the left) and y, prisms of a
    periodic lattice along z. The P2 moment is R20 along z and
    (sqrt(3) R2c2 - R20) / 2 along x, the one phi2 of SP7 is close to;
    the other moments vanish. Broken on purpose, over the largest flux:
    x and y exchanged misses the current by 15 % and more (against 0.05 %),
    second moments with the factor 2l+1 miss by 11 % and more (against 0.2 %), harmonics
    of one hemisphere give a J_z of half the flux in 2-D (against 1e-9), and
    vacuum in place of the mirrors raises."""
    n, length, fuel = 40, 5.0, slab_material()
    if axis == "z":
        core = TriReactor(TriGrid((1, 1, 2, n), side=2.0, height=length), [fuel],
                          np.zeros((1, 1, 2, n), int),
                          bc=("periodic", "periodic", "vacuum"))
        transport = SN(n_polar=8, n_azi=4)
    else:
        cells, size = ((n, 1), (length, 3.0)) if axis == "x" else ((1, n), (3.0, length))
        mirrors = dict(x=("reflective", "vacuum"), y="reflective") if axis == "x" \
            else dict(x="reflective")
        core = Model(size=size, cells=cells).fill(fuel).set_boundary("vacuum", **mirrors)
        transport = SN(n_polar=8, n_azi=32)
    result = core.steady("sn", transport=transport, keep_solver=True, **TIGHT)
    m = steady_view(result).angular_moments()
    k, phi, J, P2 = slab_reference(length, **SLAB, mirror=axis == "x", cells=8 * n)
    coarse = [x.reshape(n, 8).mean(1) / phi.mean() for x in (phi, J, P2)]
    flux = result.flux[0]
    if axis == "z":
        flux, current = flux.mean(axis=2)[0, 0], m["current"][0].mean(axis=3)[:, 0, 0]
        second = {x: m[x][0].mean(axis=2)[0, 0] for x in ("R20", "R2c1", "R2s1", "R2c2", "R2s2")}
        along = second.pop("R20")
    else:
        pick = (lambda x: x.reshape(n))
        flux, current = pick(flux), m["current"][0].reshape(3, n)
        sign = 1.0 if axis == "x" else -1.0
        along = pick(sign * np.sqrt(3.0) * m["R2c2"][0] - m["R20"][0]) / 2.0
        second = {"R2s2": pick(m["R2s2"][0])}
    assert result.k_eff == pytest.approx(k, rel=2e-3)
    scale, at = flux.mean(), "xyz".index(axis)
    top = coarse[0].max()
    for got, want, most in zip((flux, current[at], along), coarse, (4e-3, 5e-4, 2e-3)):
        assert np.abs(got / scale - want).max() < most * top
    assert np.abs(coarse[2]).max() > 0.025 * top                          # not all zero
    for other in (*np.delete(current, at, axis=0), *second.values()):
        assert np.abs(other).max() < 1e-9 * flux.max()
    if axis == "x":
        assert 0.0 < current[0, 0] < 0.1 * current[0, -1]                 # mirror and edge
        sp7 = core.steady("sp7", keep_solver=True, **TIGHT)
        phi2 = steady_view(sp7).moments()[0, 1].reshape(n) / sp7.flux.mean()
        assert np.abs(phi2 - along / scale).max() < 2.5e-3 * top


def test_the_current_closes_the_balance_of_every_cell():
    """Diamond difference: the cell's current is the mean of its two face
    currents, so the faces follow from the mirrors on, cell after cell, and
    div J = chi F / k + in-scattering - removal in every cell and group. The
    quarter core has the current of the whole one. Broken on purpose (against
    1e-6 of the largest source): R without its factor sqrt(2) misses by 29 %,
    a current of the wrong sign or with x and y exchanged points inwards at
    the edge."""
    def core(whole):
        n = 2 if whole else 1
        size, cells = (24.0 * n, 16.0 * n), (12 * n, 8 * n)
        m = Model(size=size, cells=cells).fill(REFL)
        m.add_box(FUEL, x=(8, 40) if whole else (0, 16), y=(8, 24) if whole else (0, 8))
        return m.set_boundary("vacuum", **({} if whole else dict(x=("reflective", "vacuum"),
                                                                 y=("reflective", "vacuum"))))
    results = [core(whole).steady("sn", keep_solver=True, transport=SN(n_azi=8), **TIGHT)
               for whole in (False, True)]
    quarter, whole = (steady_view(r) for r in results)
    phi, m = quarter.flux[..., 0], quarter.angular_moments()
    J, h = m["current"][..., 0], 2.0
    nsf, sa, down = (np.array([getattr(x, name) for x in quarter.materials])[
        quarter.material_map[..., 0]] for name in ("nu_sigma_f", "sigma_a", "sigma_s"))
    fission = (nsf[..., 0] * phi[0] + nsf[..., 1] * phi[1]) / quarter.k_eff
    down = down[..., 0, 1] * phi[0]
    source = np.stack([fission - down - sa[..., 0] * phi[0], down - sa[..., 1] * phi[1]])
    net = np.zeros_like(source)
    for axis, cell in ((1, J[:, 0]), (2, J[:, 1])):
        cell = np.moveaxis(cell, axis, 0)
        faces = [np.zeros_like(cell[0])]                                  # the mirror
        for c in cell:
            faces.append(2.0 * c - faces[-1])
        assert np.all(faces[-1] > 0.0)                                    # out at the edge
        net += np.moveaxis(np.diff(faces, axis=0), 0, axis) / h
    assert np.abs(net - source).max() < 1e-6 * np.abs(source).max()
    big, scale = whole.angular_moments(), phi.max() / whole.flux.max()
    for name, odd in (("current", None), ("R20", 1), ("R2c2", 1), ("R2s2", -1)):
        a, b = m[name][..., 0], big[name][..., 0] * scale
        for g in range(2):
            pairs = ([(a[g, 0], b[g, 0], -1, 1), (a[g, 1], b[g, 1], 1, -1)] if name == "current"
                     else [(a[g], b[g], odd, odd)])
            for x, y, sx, sy in pairs:
                assert np.abs(y[12:, 8:] - x).max() < 1e-5 * phi.max()
                assert np.abs(y[:12, 8:][::-1] - sx * x).max() < 1e-5 * phi.max()
                assert np.abs(y[12:, :8][:, ::-1] - sy * x).max() < 1e-5 * phi.max()


def weak_errors(f, view, bubble):
    """Misses of two exact moments of the transport equation, tested with
    smooth functions w that vanish at the edge of ``bubble`` (centre, half
    axes), from the fields of a file only:

        integral J . grad w = - integral w (chi F/k + in-scattering - removal)
        integral P_ab d_b w = integral w (Sigma_t J_a - in-scattering of J_a)

    with P_ab = integral O_a O_b psi from the flux and the second moments.
    Each is relative to the sum of the magnitudes it adds up."""
    def xs(name):
        table = np.array([getattr(m, name) for m in view.materials], float)
        out = table[f["material"]]
        if "mix_material" in f:
            w = f["absorber_fraction"].reshape((-1,) + (1,) * (out.ndim - 1))
            out = (1.0 - w) * out + w * table[np.maximum(f["mix_material"], 0)]
        return out
    V, x = f["volume"], (measure(f)[1] - bubble[0]) / bubble[1]
    phi = np.stack([f["flux_g0"], f["flux_g1"]], axis=1)
    J = np.stack([f[f"current_g{g}"].reshape(-1, 3) for g in range(2)], axis=1)
    down, spectrum = xs("sigma_s")[:, 0, 1], np.array([1.0, 0.0])
    source = (spectrum * (xs("nu_sigma_f") * phi).sum(1)[:, None] / view.k_eff
              - xs("sigma_a") * phi - np.outer(down * phi[:, 0], [1.0, -1.0]))
    collision = xs("sigma_t")[..., None] * J
    p1 = np.array([np.zeros((2, 2)) if m.sigma_s_moments is None else m.sigma_s_moments[1]
                   for m in view.materials])[f["material"]]
    collision = collision - np.einsum("cfg,cfa->cga", p1, J)
    inside = np.maximum(1.0 - (x**2).sum(1), 0.0)
    w, grad = inside**3, -6.0 * (inside**2)[:, None] * x / bubble[1]
    axes = [a for a in range(3) if np.ptp(x[:, a]) > 0.0]
    first, second = [], []
    for q, dq in [(1.0, np.zeros(3))] + [(x[:, a], np.eye(3)[a] / bubble[1][a]) for a in axes]:
        dw = grad * np.reshape(q, (-1, 1)) + w[:, None] * dq
        a, b = np.einsum("c,cga,ca->cg", V, J, dw), V[:, None] * source * (w * q)[:, None]
        first.append(np.abs((a + b).sum(0)) / (np.abs(a) + np.abs(b)).sum(0))
        if "R20_g0" not in f:
            continue
        R = {n: np.stack([f.get(f"{n}_g{g}", 0.0 * V) for g in range(2)], axis=1)
             for n in ("R20", "R2c1", "R2s1", "R2c2", "R2s2")}
        r3 = np.sqrt(3.0)
        zz, xy, xz, yz = (phi + 2.0 * R["R20"]) / 3.0, R["R2s2"] / r3, R["R2c1"] / r3, R["R2s1"] / r3
        xx, yy = ((phi - zz) / 2.0 + s * R["R2c2"] / r3 for s in (1.0, -1.0))
        P = np.array([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]])
        for i in axes:
            a = np.einsum("c,bcg,cb->cg", V, P[i], dw)
            b = V[:, None] * collision[..., i] * (w * q)[:, None]
            second.append(np.abs((a - b).sum(0)) / (np.abs(a) + np.abs(b)).sum(0))
    return np.max(first), np.max(second) if second else None


def anisotropic(m, p1):
    """``m`` with the P1 matrix p1 [[g0 -> g0, g0 -> g1], [0, g1 -> g1]]."""
    within = m.sigma_t - m.removal
    p0 = np.asarray(m.sigma_s, float) + np.diag(within)
    return Material(name=m.name, sigma_a=m.sigma_a, nu_sigma_f=m.nu_sigma_f, sigma_s=p0,
                    total=m.sigma_t, sigma_s_moments=np.array([p0, p1]),
                    kappa_fission=m.kappa_fission, diffusion=m.diffusion)


def p1_core():
    fuel, refl = (anisotropic(m, [[0.10, 0.008], [0.0, 0.25]]) for m in (FUEL, REFL))
    return HexLattice(pitch=12.0, refine=4).set_disk(1, fuel).set_site((1, 0), refl)


FLOWER = (np.zeros(3), np.array([13.0, 13.0, 1.0]))
COLUMN = (np.array([0.0, 0.0, 15.0]), np.array([15.0, 15.0, 15.0]))


@pytest.mark.parametrize("build, method, transport, bubble, limit", [
    (lambda: hexes(refine=4).build(), "sn", SN(), FLOWER, (0.01, 0.003)),
    (lambda: p1_core().build(), "sn", SN(scattering_order=1), FLOWER, (0.02, 0.003)),
    (lambda: hexes(refine=4).refine_mesh("drums"), "sn", SN(), FLOWER, (0.01, 0.003)),
    (lambda: hexes(10).build(), "sn", SN(n_polar=2, n_azi=4), COLUMN, (0.08, 0.01)),
    (lambda: hexes(6).refine_mesh("drums"), "sn-2d1d", SN2D1D(), COLUMN, (0.03, None)),
    (lambda: hexes(6).build(), "sn-2d1d", SN2D1D(axial="sp3", axial_discretization="nodal"),
     COLUMN, (0.03, None)),
    (lambda: hexes(6).build(), "sn-2d1d", SN2D1D(axial="sp3"), COLUMN, (0.03, None)),
    (lambda: Model(size=(30.0, 30.0, 30.0), cells=(15, 15, 10)).fill(REFL).add_box(
        FUEL, x=(0, 20), y=(0, 14), z=(0, 20)), "sn-2d1d", SN2D1D(),
     (np.full(3, 15.0), np.full(3, 15.0)), (0.03, None))],
    ids=["triangles", "P1 scattering", "hanging triangles", "prisms", "2D/1D hanging prisms",
         "2D/1D nodal SP3", "2D/1D SP3", "2D/1D Cartesian"])
def test_the_fields_satisfy_the_moment_equations(build, method, transport, bubble, limit, tmp_path):
    """Current and second moments of a file against its flux, cross sections
    and positions (:func:`weak_errors`): sign, size, axes and place at once,
    up to the mesh error (0.4 to 2.3 % of the balance, 6 % for S_N on
    the coarse prisms, 0.1 to 0.6 % of the second equation, both falling with the
    square of the cell size). Broken on purpose: J_x of the wrong sign misses by
    32 to 64 %, x and y exchanged by 37 to 64 %, the solver's own axes instead of
    the file's (30 degrees off) by 5 to 7 %, J_z of the upper face for the cell's
    by 5 to 17 %, J_z without the nodal drift by 9 %, second moments with the
    factor 2l+1 by 9 to 14 %, R2c1 and R2s1 exchanged by 2.7 % on prisms, no
    P1 term by 8 %."""
    result = build().steady(method, transport=transport, keep_solver=True, tol_k=1e-7,
                            tol_source=1e-6, device="cpu")
    view = steady_view(result)
    f = read_vtu(view.to_vtk(tmp_path / "a", ["flux", "material", "angular"] + (
        [] if view.mix_material is None else ["absorber"]), dtype=np.float64))
    assert ("R20_g0" in f) == (method == "sn") and "R2c2_g1" in f and "phi2_g0" not in f
    errors = weak_errors(f, view, bubble)
    for error, most in zip(errors, limit):
        assert most is None or error < most


def test_every_layout_gives_the_same_moments(monkeypatch):
    """The sweeps keep their angular flux in different layouts (host LU or
    levels, by quadrant or by ordinate, one per cell or per corner), a mesh
    of the same triangles has a solver of its own: one core, one answer.
    Broken on purpose (against 1e-5 of the flux): a quadrant left in its sweep
    direction, a padded level array read without its map and a lost P1
    source each raise (zeroth moment 0.04 to 0.9 off); J_z of a mesh counted
    double misses by 8 %."""
    from garnet.cart_2d1d import CartesianPlanes
    from garnet.sn import SNTransportSolver

    def moments(core, method, transport, order=None):
        result = core.steady(method, transport=transport, keep_solver=True, **TIGHT)
        view = steady_view(result)
        engine = getattr(transport, "engine", None)
        used = result.solver if hasattr(result.solver, "engine") else getattr(
            result.solver, "planar", None)          # (Cartesian S_N has one engine)
        assert engine is None or used.engine == engine
        scale = 1.0 / (view.flux * view.volumes).sum()
        pick = np.flatnonzero(view.active) if order is None else order
        return np.concatenate([(v * scale).reshape(2, -1, view.active.size)[..., pick]
                               for v in (view.flux, *view.angular_moments().values())], axis=1)

    def same(a, b, tol=1e-5):
        assert a.shape == b.shape and np.abs(a - b).max() < tol * a[:, 0].max()
    for method, kind in (("sn", SN), ("sn-2d1d", SN2D1D)):
        for transport in (dict(scheme="step"), dict(), dict(scattering_order=1),
                          dict(scheme="step", scattering_order=1)):
            core = p1_core() if transport.get("scattering_order") else hexes()
            if method == "sn-2d1d":
                core.extrude(20.0, 2)
            same(*(moments(core.build(), method, kind(engine=engine, **transport))
                   for engine in ("lu", "levels")))
    hanging = hexes().refine_mesh("drums")                  # cells of 3 to 5 corners
    same(*(moments(hanging, "sn", SN(engine=engine)) for engine in ("lu", "levels")))
    # a mesh of the same triangles
    for method, kind, layers in (("sn", SN, None), ("sn-2d1d", SN2D1D, 3)):
        raster, mesh = hexes(layers).build(), hexes(layers, refine=1).refine_mesh(lambda c: True)
        a, b = (np.round(steady_view(m.steady(device="cpu")).cells.vertex_mean, 5) + 0.0
                for m in (raster, mesh))
        order = np.empty(len(a), int)
        order[np.lexsort(a.T)] = np.lexsort(b.T)
        np.testing.assert_allclose(b[order], a, atol=2e-5)
        for engine in ("lu", "levels"):
            same(moments(raster, method, kind()), moments(mesh, method, kind(engine=engine), order))
    flat, box = cart(2).set_boundary("vacuum", x=("reflective", "vacuum")), cart(3).set_boundary(
        "vacuum", y=("reflective", "vacuum"))
    for core, method, transport, owner in ((flat, "sn", SN(), SNTransportSolver),
                                           (box, "sn-2d1d", SN2D1D(), CartesianPlanes),
                                           (cart(3), "sn-2d1d", SN2D1D(), CartesianPlanes)):
        batched = moments(core, method, transport)
        with monkeypatch.context() as patch:
            patch.setattr(owner, "WAVEFRONT_ENGINE", "fused")
            same(batched, moments(core, method, transport))


def test_the_harmonics_and_their_frame():
    """P_l(O . O') = sum_k R_lk(O) R_lk(O') at random directions, l = 0 .. 4, and
    the cosines themselves for l = 1. A mesh in the plane x-z of its file has
    the current of the mesh in x-y, turned with it. Broken on purpose:
    the Condon-Shortley sign or a missing sqrt(2) misses the cosines by up to
    2, and without the frame of the plane the current leaves it."""
    from scipy.special import eval_legendre
    from garnet._angular_moments import harmonics
    a, b = (v / np.linalg.norm(v, axis=1)[:, None]
            for v in np.random.default_rng(1).normal(size=(2, 20, 3)))
    (names, ls, A), (_, _, B) = harmonics(a, 4), harmonics(b, 4)
    for l in range(5):
        np.testing.assert_allclose((A * B)[ls == l].sum(0), eval_legendre(l, (a * b).sum(1)),
                                   atol=1e-12)
    for name, cosine in zip(("R1c1", "R1s1", "R10"), a.T):
        np.testing.assert_allclose(A[names.index(name)], cosine, atol=1e-14)
    for name, i, j in (("R2c1", 0, 2), ("R2s1", 1, 2), ("R2s2", 0, 1)):
        np.testing.assert_allclose(A[names.index(name)], np.sqrt(3.0) * a[:, i] * a[:, j], atol=1e-14)
    flat = np.array([(0, 0), (10, 0), (10, 8), (0, 8), (18, 0)], float)
    seen = {}
    for name, u, v in (("flat", (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)),
                       ("upright", (1.0, 0.0, 0.0), (0.0, 0.0, 1.0))):
        axes = np.array([u, v])
        model = MeshModel(assemble_mesh(5.0 + flat @ axes, [(0, 1, 2), (0, 2, 3), (1, 4, 2)],
                                        [1, 1, 2])).fill(REFL).assign(FUEL, tag=1)
        m = steady_view(model.steady("sn", keep_solver=True, transport=SN(n_polar=4), **TIGHT)
                        ).angular_moments(order=1)
        assert list(m) == ["current"]
        seen[name] = np.einsum("gac,ia->gic", m["current"], axes)
        normal = np.cross(u, v)
        assert np.abs(np.einsum("gac,a->gc", m["current"], normal)).max() < 1e-14
    np.testing.assert_allclose(seen["upright"], seen["flat"], rtol=1e-6)


def test_the_angular_moments_leave_the_solve_alone_and_say_no(tmp_path):
    """On request only: result, default file and a further solve are as
    without them; what has no moments raises. Broken on purpose: a solver
    used for another problem gives a zeroth moment 3e-2 off and raises
    (allowed: 1e-7)."""
    core = hexes().build()
    results = [core.steady("sn", keep_solver=True, **TIGHT) for _ in range(2)]
    view = steady_view(results[0])
    before = view.to_vtk(tmp_path / "a").read_bytes()
    third = view.angular_moments(order=3)
    assert {"current", "R20", "R3c1", "R3s3"} <= set(third) and "R30" not in third
    np.testing.assert_array_equal(third["R20"], view.angular_moments()["R20"])
    assert view.to_vtk(tmp_path / "b").read_bytes() == before
    again = [r.solver.solve(tol_k=1e-9, tol_source=1e-8) for r in results]
    np.testing.assert_array_equal(again[0].flux, again[1].flux)
    np.testing.assert_array_equal(results[0].flux, results[1].flux)
    f = read_vtu(view.to_vtk(tmp_path / "c", ["flux", "angular"], groups=1, dtype=np.float64))
    assert "R2c2_g1" in f and "R2c2_g0" not in f and "angular_moment_source" not in f
    np.testing.assert_allclose(f["current_g1"].reshape(-1, 3), f["flux_scale"]
                               * view.angular_moments()["current"][1][:, view.active].T)
    for order in (0, 1.5, True, 9):
        with pytest.raises(ValueError, match="order"):
            view.angular_moments(order)
    planes = steady_view(cart(3).steady("sn-2d1d", keep_solver=True, device="cpu"))
    assert list(planes.angular_moments()) == ["current", "R2c2", "R2s2"]
    with pytest.raises(ValueError, match="order 2"):
        planes.angular_moments(3)
    square = cart(2)
    raw = square.steady("sn", keep_solver=True, device="cpu")
    low = steady_view(raw.solver.solve(), square, solver=raw.solver, method="sn")
    np.testing.assert_allclose(low.angular_moments()["R20"] / low.flux.max(),
                               steady_view(raw).angular_moments()["R20"] / raw.flux.max(), atol=1e-5)
    for method, options, match in (
            ("sn", dict(), "keep_solver"), ("sp3", dict(keep_solver=True), "SP_N"),
            ("diffusion", dict(keep_solver=True), "diffusion"),
            ("sn", dict(keep_solver=True, max_outer=1), "converged")):
        with pytest.raises(ValueError, match=match):
            steady_view(square.steady(method, device="cpu", **options)).angular_moments()
    with pytest.raises(ValueError, match="forward"):
        steady_view(core.steady("sn", adjoint=True, keep_solver=True, device="cpu")).angular_moments()
    other = square.steady("sn", keep_solver=True, **TIGHT)
    other.solver.nsf = other.solver.nsf * np.array([1.0, 1.1])[:, None, None]
    with pytest.raises(ValueError, match="another one"):
        steady_view(other).angular_moments()


# ------------------------------------------------------------------ the rest
def test_groups_fields_and_refusals(solved, tmp_path):
    """The group in the name is the group of the array; float32 by default."""
    _, result = solved("2-D")
    f = read_vtu(result.to_vtk(tmp_path / "a.vtu", "flux", groups=[1], normalization="solver"))
    assert "flux_g0" not in f and "power_density" not in f and f["flux_scale"] == 1.0
    assert f["flux_g1"].dtype == np.float32
    np.testing.assert_allclose(f["flux_g1"], result.flux[1].reshape(-1), rtol=1e-7)
    for bad in (dict(fields="fluxes"), dict(groups=[2]), dict(fields="absorber"),
                dict(fields="sph"), dict(normalization="power"), dict(dtype=np.float16)):
        with pytest.raises(ValueError):
            result.to_vtk(tmp_path / "b.vtu", **bad)
    with pytest.raises(ValueError, match="vtu"):
        result.to_vtk(tmp_path / "b.vtk")
    assert not (tmp_path / "b.vtu").exists()


def test_an_adjoint_has_importance_but_no_power(tmp_path):
    adjoint = cart(2).steady(adjoint=True, device="cpu")
    f = read_vtu(adjoint.to_vtk(tmp_path / "a.vtu"))
    assert "adjoint_flux_g0" in f and "flux_g0" not in f and "power_density" not in f
    out = adjoint.basic_results()
    assert "balance" not in out and "materials" not in out
    with pytest.raises(ValueError):
        adjoint.basic_results(1e3)


@pytest.mark.parametrize("build", [lambda c: c.build(), lambda c: c.build_mesh().to_model()],
                         ids=["raster", "drum-band mesh"])
def test_the_absorber_on_the_rim_of_a_drum(build, tmp_path):
    """With a material around the drum the cells on its rim mix blends; the
    absorber fraction in the file is still the area of the arc. Broken on
    purpose: the plain mixing weight gives 22.7 cm2 for 13.7."""
    result = build(hexes(refine=3, outside=FUEL)).steady(device="cpu")
    assert len(result.basic_results()["assemblies"]) == 7
    f = read_vtu(result.to_vtk(tmp_path / "a.vtu", dtype=np.float64))
    arc = np.radians(110.0) / 2.0 * (5.5**2 - 4.0**2)
    assert f["absorber_fraction"] @ f["volume"] == pytest.approx(arc, rel=1e-9)


@pytest.mark.parametrize("name", CASES)
def test_pyvista_reads_the_file(name, solved):
    """Cell count, names, volumes and centres as VTK computes them. The sign
    of a wedge's volume is left out: VTK 9.7 counts it opposite to 9.3 - 9.6
    for the same corners (measured 2026-12-30)."""
    pytest.importorskip("pyvista")
    _, result = solved(name)
    grid = result.to_pyvista(dtype=np.float64)
    assert grid.n_cells == result._active.sum()
    assert {"flux_g0", "flux_g1", "power_density", "material"} <= set(grid.cell_data.keys())
    sizes = grid.compute_cell_sizes()
    size = sizes["Volume"] if grid.volume and np.ptp(grid.points[:, 2]) and name not in (
        "r-z", "tilted plane") else sizes["Area"]
    if name == "r-z":
        size = size * 2.0 * np.pi * grid.cell_centers().points[:, 0]
    np.testing.assert_allclose(np.abs(size), result.cell_volumes[result._active], rtol=1e-6)
    np.testing.assert_allclose(grid.cell_data["flux_g1"],
                               (result.flux[1] * grid.field_data["flux_scale"][0])[result._active])
