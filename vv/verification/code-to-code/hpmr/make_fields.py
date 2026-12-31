"""Flux and power distributions of the 3-D HP-MR (figures fields_*), from finished solutions.

    PYTHONPATH=../../../.. python make_fields.py DIR              # check, reduce, render: ~1 min
    PYTHONPATH=../../../.. python make_fields.py DIR --selftest   # every check must fail on a broken input

DIR holds METHOD-ANGLE.vtu, METHOD-ANGLE-angular.vtu (S_N) and METHOD-ANGLE.json as garnet.steady_view
writes them (to_vtk, to_json with 2 MW): METHOD sn, sn-2d1d or diffusion (axial limits of the core), ANGLE of
all drums 0 (in), 90 (S_N only, may be missing) or 180 (out); refine 6, 40 layers, 11 groups, homogenized
assemblies. Writes data/fields.npz, data/fields.json and data/fields-3d-{0,180}.png. ``draw`` makes the
figures from these alone, so that `make` needs neither PyVista (pip install "garnet[viz]") nor the VTK files.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "common"))
sys.path.insert(0, str(HERE.parents[3]))
import vvtools as vv  # noqa: E402

REFINE, LAYERS, POWER_W = 6, 40, 2.0e6
PITCH, HEIGHT, FUEL_Z = 26.752, 200.0, (20.0, 180.0)            # cm
FUEL, CENTRAL = 1, 2                                          # material indices
METHODS, STATES = ("sn", "sn-2d1d", "diffusion"), (0, 180)
#: k of separate runs of the same models; diffusion has none
K_REF = {("sn", 0): 0.969362, ("sn", 180): 1.073850,
         ("sn-2d1d", 0): 0.967300, ("sn-2d1d", 180): 1.072690}
MID = 20                                                      # the layer from 100 to 105 cm
FLUX = ["#f3f8fe", "#cce3fd", "#6aabf1", "#257de0", "#0e3d7e"]          # one hue each
POWER = ["#fff4ec", "#fcd0b5", "#f47230", "#b0440f", "#5e2106"]
INK, GREY, PLATE = "#191919", "#e3e3e3", "#30343a"
NAMES = {"sn": "S$_N$", "sn-2d1d": "2D/1D", "diffusion": "diffusion"}
LINE = {"diffusion": ("#257de0", "o"), "sn-2d1d": ("#6a4ce2", "X")}      # as in hpmr-gpu-speedup
STATE = {0: "drums in (0$^\\circ$)", 180: "drums out (180$^\\circ$)"}


def cmap(colours):
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list("one-hue", colours)


# ------------------------------------------------------------------ reading
def order(grid):
    """The file's cells sorted by layer, then y, then x."""
    c = grid.cell_centers().points
    layer = np.round(c[:, 2] / (HEIGHT / LAYERS) - 0.5).astype(int)
    return np.lexsort((np.round(c[:, 0], 3), np.round(c[:, 1], 3), layer)), c


def load(folder, method, angle):
    """One solution: arrays (layer, triangle), the triangles' corners and centres, the JSON."""
    import pyvista as pv
    grid = pv.read(folder / f"{method}-{angle}.vtu")
    o, c = order(grid)
    d = {k: np.asarray(grid[k], float)[o].reshape(LAYERS, -1)
         for k in ("volume", "power_density", "absorber_fraction", "material", "flux_g00", "flux_g10")}
    n = d["volume"].shape[1]
    wedges = grid.cells.reshape(-1, 7)[o[:n], 1:4]             # each wedge starts with its lower triangle
    d.update(case=(method, angle), xy=c[o[:n], :2], verts=np.asarray(grid.points)[wedges][..., :2],
             k_file=float(grid.field_data["k_eff"][0]), json=json.loads(
                 (folder / f"{method}-{angle}.json").read_text()))
    if method == "sn" and angle in STATES:
        a = pv.read(folder / f"{method}-{angle}-angular.vtu")
        o2, _ = order(a)
        for g in ("00", "10"):
            d[f"current_g{g}"] = np.asarray(a[f"current_g{g}"], float)[o2].reshape(LAYERS, n, 3)
    return d


def site(xy):
    """The hexagon (row, column) each point lies in."""
    r = np.arange(-6, 7)
    R, C = (a.ravel() for a in np.meshgrid(r, r, indexing="ij"))
    sites = np.stack([PITCH * (C + R / 2), PITCH * np.sqrt(3) / 2 * R], 1)
    i = ((xy[:, None] - sites[None]) ** 2).sum(-1).argmin(1)
    return np.stack([R[i], C[i]], 1), sites[i]


# ------------------------------------------------------------------ checks
def stop(d, text):
    raise SystemExit(f"{d['case'][0]}, {d['case'][1]} degrees: {text}: no figure")


def check_k(d):
    k, ref = d["json"]["k_eff"], K_REF.get(d["case"])
    if not d["json"]["converged"] or abs(k - d["k_file"]) > 1e-9:
        stop(d, "not converged, or the VTK file is of another solution than the JSON file")
    if ref is not None and abs(k - ref) > 1.0e-6:
        stop(d, f"k {k:.6f} is not the reference {ref:.6f}")


def check_power(d):
    total = (d["power_density"] * d["volume"]).sum()
    if abs(total / POWER_W - 1) > 1e-5:
        stop(d, f"the power integrates to {total:.6g} W")


def assemblies(d):
    """{(row, column): power over the mean} of every hexagon with power."""
    rc, _ = site(d["xy"])
    p = (d["power_density"] * d["volume"]).sum(0)
    out = {}
    for s, v in zip(map(tuple, rc.tolist()), p):
        out[s] = out.get(s, 0.0) + v
    out = {s: v for s, v in out.items() if v > 0}
    mean = sum(out.values()) / len(out)
    return {s: v / mean for s, v in out.items()}


def check_assemblies(d):
    got = assemblies(d)
    if len(got) != 30:
        stop(d, f"{len(got)} hexagons with power, not 30")
    file = {tuple(map(int, a["name"].strip("()").split(","))): a["relative_power"]
            for a in d["json"]["assemblies"] if a["relative_power"] > 0}
    if set(file) != set(got) or max(abs(file[s] - got[s]) for s in got) > 1e-5:
        stop(d, "the assembly powers are not those of the JSON file")


def check_drums(d):
    """12 drums, the absorber's centre of area at the drums' angle to the outward direction."""
    w = d["absorber_fraction"][MID]
    rc, centre = site(d["xy"])
    names = {tuple(s) for s in rc[w > 0].tolist()}
    if len(names) != 12:
        stop(d, f"absorber in {len(names)} hexagons, not 12")
    turn = []
    for s in names:
        i = (rc == s).all(1)
        a = np.average(d["xy"][i], axis=0, weights=w[i]) - centre[i][0]
        r = centre[i][0]
        turn.append(a @ r / np.hypot(*a) / np.hypot(*r))
    want = -np.cos(np.radians(d["case"][1]))                   # 0 inwards, 180 outwards
    if np.max(np.abs(np.array(turn) - want)) > 1e-3:
        stop(d, f"the drums point at cosines {min(turn):.3f} to {max(turn):.3f} from outwards, not {want:.0f}")


def images(xy, mirrors=True):
    """For a rotation by 60 degrees and the two mirrors, the triangle each one is mapped onto."""
    s = np.sqrt(3) / 2
    maps = [np.array([[0.5, -s], [s, 0.5]])] + mirrors * [np.diag([-1.0, 1.0]), np.diag([1.0, -1.0])]
    out = []
    for m in maps:
        q = xy @ m.T
        i = np.concatenate([((b[:, None] - xy[None]) ** 2).sum(-1).argmin(1)
                            for b in np.array_split(q, 24)])
        assert np.abs(xy[i] - q).max() < 1e-3
        out.append(i)
    return out


def check_symmetry(d):
    # drums at 90 degrees all turn the same way: no mirror
    for i in images(d["xy"], d["case"][1] in STATES):
        for key in ("power_density", "flux_g00", "flux_g10"):
            off = np.abs(d[key][:, i] - d[key]).max() / d[key].max()
            if off > 1e-5:
                stop(d, f"{key} differs by {off:.1e} of its maximum from its image under the core's symmetry")


CHECKS = (check_k, check_power, check_assemblies, check_drums, check_symmetry)


def selftest(folder):
    """Break a good solution in one way at a time; the named check must stop, and only then is it one."""
    d = load(folder, "sn", 0)
    for c in CHECKS:
        c(d)

    def broken(**new):
        return {**d, **new}
    js = d["json"]
    lost = site(d["xy"])[0]
    fuel_site = (lost == (0, 1)).all(1)
    one = d["power_density"].copy()
    one[:, fuel_site] = 0.0
    swapped = json.loads(json.dumps(js))
    a = [x for x in swapped["assemblies"] if x["relative_power"] > 0]
    a[0]["relative_power"], a[3]["relative_power"] = a[3]["relative_power"], a[0]["relative_power"]
    warm = d["flux_g10"].copy()
    warm[MID, 5000] *= 1.001
    shifted = np.roll(d["absorber_fraction"], 1, axis=1)
    cases = [
        ("k 2 pcm off, in both files", check_k, broken(k_file=js["k_eff"] + 2e-5,
                                                      json={**js, "k_eff": js["k_eff"] + 2e-5})),
        ("JSON of the 2D/1D solution", check_k, broken(json=load(folder, "sn-2d1d", 0)["json"])),
        ("not converged", check_k, broken(json={**js, "converged": False})),
        ("power 0.01 % high", check_power, broken(power_density=d["power_density"] * 1.0001)),
        ("one assembly without power", check_assemblies, broken(power_density=one)),
        ("two assemblies exchanged", check_assemblies, broken(json=swapped)),
        ("drums-out file read as drums in", check_drums, broken(
            absorber_fraction=load(folder, "sn", 180)["absorber_fraction"])),
        ("absorber moved by one cell", check_drums, broken(absorber_fraction=shifted)),
        ("one cell's flux 0.1 % high", check_symmetry, broken(flux_g10=warm)),
    ]
    if (folder / "sn-90.vtu").exists():
        cases.append(("drums at 90 degrees read as drums in", check_symmetry, broken(
            **{k: v for k, v in load(folder, "sn", 90).items() if k in ("power_density", "flux_g00", "flux_g10")})))
    for name, c, bad in cases:
        try:
            c(bad)
        except SystemExit as e:
            print(f"fails as it must | {name} | {e}")
        else:
            raise SystemExit(f"{c.__name__} passed a broken input: {name}")


# ------------------------------------------------------------------ reduction
def section(d, x):
    """The triangles that the plane y = 0+ cuts at the positions x."""
    p, v = np.stack([x, np.full_like(x, 0.05)], 1), d["verts"]
    a, b, c = v[:, 0], v[:, 1], v[:, 2]

    def side(q, r):
        return ((r[:, 0] - q[:, 0]) * (p[:, None, 1] - q[:, 1])
                - (r[:, 1] - q[:, 1]) * (p[:, None, 0] - q[:, 0]))
    s = np.stack([side(a, b), side(b, c), side(c, a)])
    inside = (s >= 0).all(0) | (s <= 0).all(0)
    return np.where(inside.any(1), inside.argmax(1), -1)


def reduce(folder):
    cases = [(m, a) for m in METHODS for a in STATES]
    if (folder / "sn-90.vtu").exists():
        cases.append(("sn", 90))
    x = np.arange(-107.0, 107.01, 1.0)
    store, out = {}, {"cases": {}}
    for case in cases:
        d = load(folder, *case)
        for c in CHECKS:
            c(d)
        p, m = d["power_density"], d["material"][MID]
        fuel, r = m == FUEL, np.hypot(*d["xy"].T)
        layer = (p * d["volume"]).sum(1)
        flat = POWER_W / d["volume"][p > 0].sum()
        out["cases"][f"{case[0]}-{case[1]}"] = row = dict(
            method=case[0], angle=case[1], k=d["json"]["k_eff"], device=d["json"]["device"],
            assemblies=[[*s, v] for s, v in sorted(assemblies(d).items())],
            axial=(layer / layer[layer > 0].mean()).tolist(), peak_power=p.max(), mean_power=flat,
            peak_radius=float(r[p.max(0).argmax()]), peak_layer=int(p.max(1).argmax()))
        # what the central air cell does: the hexagon itself, and the fuel columns beside it
        rc, _ = site(d["xy"])
        ring = np.abs(np.c_[rc, rc.sum(1)]).max(1)
        centre, beside, reflector = ring == 0, ring == 1, m == 3
        assert (m[centre] == CENTRAL).all() and fuel[beside].all() and beside.sum() == 6 * centre.sum()
        for g in ("00", "10"):
            f = d[f"flux_g{g}"]
            row[f"g{g}"] = dict(
                centre_over_beside=f[MID, centre].mean() / f[MID, beside].mean(),
                reflector_over_fuel=f[MID, reflector].mean() / f[MID, fuel].mean(),
                maximum_over_fuel_maximum=f[MID].max() / f[MID, fuel].max(),
                bottom_over_mid=dict(centre=f[0, centre].mean() / f[MID, centre].mean(),
                                     beside=f[0, beside].mean() / f[MID, beside].mean()),
                top_over_mid=dict(centre=f[-1, centre].mean() / f[MID, centre].mean(),
                                  beside=f[-1, beside].mean() / f[MID, beside].mean()))
            below, above = f[:4, fuel].mean(1).max(), f[-4:, fuel].mean(1).max()
            row[f"g{g}"]["lower_over_upper_reflector_peak"] = below / above
            if f"current_g{g}" in d:
                j = d[f"current_g{g}"][..., 2]
                row[f"g{g}"]["end_current_centre_over_beside"] = [
                    j[i, centre].mean() / j[i, beside].mean() for i in (0, -1)]
        if case[0] != "sn" or case[1] not in STATES:
            continue
        tag, cut = f"_{case[1]}", section(d, x)
        store.update(verts=d["verts"].astype(np.float32), material=m.astype(np.int8), x=x)
        store["cut_material" + tag] = np.where(cut < 0, 0, d["material"][:, cut]).astype(np.int8)
        store["cut_absorber" + tag] = np.where(cut < 0, 0, d["absorber_fraction"][MID, cut]).astype(np.float16)
        for key in ("flux_g00", "flux_g10", "power_density"):
            scale = 1.0 if key == "power_density" else 1e6
            store[key + tag] = (scale * d[key][MID]).astype(np.float16)
            store["cut_" + key + tag] = np.where(cut < 0, np.nan, scale * d[key][:, cut]).astype(np.float16)
        # net current averaged over boxes of 10 cm x 2 layers in the section
        edges = np.arange(-105.0, 105.1, 10.0)
        which = np.digitize(x, edges) - 1
        for g in ("00", "10"):
            j = d[f"current_g{g}"][:, cut][..., [0, 2]] * 1e6
            j[:, cut < 0] = 0.0
            store[f"current_g{g}{tag}"] = np.stack([j[:, which == i].mean(1) for i in range(21)], 1).reshape(
                LAYERS // 2, 2, 21, 2).mean(1).astype(np.float32)
        store["box_x"], store["box_z"] = edges[:-1] + 5.0, np.arange(5.0, HEIGHT, 10.0)
    out["provenance"] = dict(
        solutions="garnet.steady_view files, refine 6, 40 layers, 11 groups, homogenized assemblies, 2 MW",
        reduced=vv.provenance()["date"])
    np.savez_compressed(HERE / "data" / "fields.npz", **store)
    vv.Report(__file__).save_json("fields.json", out)
    return out


def render(folder, vmax):
    """The fuel's power density with a sector removed, the absorber plates and the lowest layer."""
    import pyvista as pv
    from PIL import Image
    shots = {}
    for angle in STATES:
        grid = pv.read(folder / f"sn-{angle}.vtu")
        c = grid.cell_centers().points
        az = np.degrees(np.arctan2(c[:, 1], c[:, 0])) % 360.0
        kept = (az < 30.0) | (az > 90.0)                       # the open sector, cut along cell faces
        fuel = grid["power_density"] > 0
        _, centre = site(c[:, :2])                             # the drum in the open sector is left out
        behind = np.abs(np.degrees(np.arctan2(centre[:, 1], centre[:, 0])) - 60.0) > 1.0
        plate = grid["absorber_fraction"] > 0.12
        plot = pv.Plotter(off_screen=True, window_size=(1500, 1400))
        plot.set_background("white")
        core = grid.extract_cells(np.flatnonzero(fuel & kept))
        plot.add_mesh(core, scalars="power_density", cmap=cmap(POWER), clim=(0.0, vmax),
                      show_scalar_bar=False, lighting=False)     # flat colours: they can be read off the bar
        plot.add_mesh(core.extract_feature_edges(40.0, boundary_edges=False, manifold_edges=False,
                                                 non_manifold_edges=False), color="#7a7a7a", line_width=1.2)
        low = c[:, 2] < 5.0
        plot.add_mesh(grid.extract_cells(np.flatnonzero(low & ~(plate & behind))), color="#dcdcdc", ambient=0.75,
                      diffuse=0.3)
        plot.add_mesh(grid.extract_cells(np.flatnonzero(plate & behind)), color="#454b54", ambient=0.45, diffuse=0.6)
        u = np.array([np.cos(np.radians(60.0)), np.sin(np.radians(60.0)), 0.0])
        plot.camera_position = [tuple(900.0 * u + [0, 0, 720.0]), (0.0, 0.0, 85.0), (0.0, 0.0, 1.0)]
        plot.enable_parallel_projection()
        plot.camera.zoom(1.25)
        shots[angle] = plot.screenshot(return_img=True)
        plot.close()
    ink = np.argwhere(np.any([(s < 250).any(axis=2) for s in shots.values()], axis=0))
    (y0, x0), (y1, x1) = ink.min(0), ink.max(0) + 1              # one crop, so one scale
    for angle, shot in shots.items():
        Image.fromarray(shot[y0:y1, x0:x1]).quantize(200).save(
            HERE / "data" / f"fields-3d-{angle}.png", optimize=True)


# ------------------------------------------------------------------ figures
def draw(report):
    """The four figures from the stored data alone, and the text's numbers and table."""
    from matplotlib.collections import LineCollection, PolyCollection
    from matplotlib.colors import Normalize
    from vvtools import plt
    f = np.load(HERE / "data" / "fields.npz")
    rows = json.loads((HERE / "data" / "fields.json").read_text())["cases"]
    fuel = f["material"] == FUEL
    top = {"flux_g00": 0, "flux_g10": 0, "power_density": 0}
    for key in top:
        top[key] = max(float(np.nanmax(f[f"{p}{key}_{a}"])) for p in ("", "cut_") for a in STATES)
    vmax = max(rows[f"sn-{a}"]["peak_power"] for a in STATES)
    label = {"flux_g00": "Fastest group (g0) flux", "flux_g10": "Slowest group (g10) flux",
             "power_density": "Power density"}
    unit = {"flux_g00": "$10^{-6}$ cm$^{-2}$ s$^{-1}$ per fission neutron/s",
            "flux_g10": "$10^{-6}$ cm$^{-2}$ s$^{-1}$ per fission neutron/s", "power_density": "W cm$^{-3}$"}
    colours = {"flux_g00": cmap(FLUX), "flux_g10": cmap(FLUX), "power_density": cmap(POWER)}

    # 1. three dimensions
    fig, axs = plt.subplots(1, 2, figsize=(6.6, 4.5), layout="constrained")
    for ax, a in zip(axs, STATES):
        ax.imshow(plt.imread(HERE / "data" / f"fields-3d-{a}.png"), interpolation="lanczos")
        ax.axis("off")
        ax.set_title(STATE[a][0].upper() + STATE[a][1:])
    fig.colorbar(plt.cm.ScalarMappable(Normalize(0, vmax), cmap(POWER)), ax=axs, orientation="horizontal",
                 shrink=0.5, aspect=35, pad=0.02).set_label("power density (W cm$^{-3}$)")
    report.save_fig(fig, "fields_3d")

    # outlines: the hexagons, and the B4C plates at their exact place
    ang = np.radians(np.arange(30.0, 391.0, 60.0))
    hexagon = PITCH / np.sqrt(3) * np.stack([np.cos(ang), np.sin(ang)], 1)
    rc, centres = site(f["verts"].mean(1))
    sites, first = np.unique(rc, axis=0, return_index=True)
    centres = centres[first]
    far = np.hypot(*centres.T)                               # drums: 6 corners of ring 3, 6 mid-edges of ring 4
    drum = (np.abs(far - 3 * PITCH) < 0.1) | (np.abs(far - 2 * np.sqrt(3) * PITCH) < 0.1)

    def outlines(ax, a):
        ax.add_collection(LineCollection([c + hexagon for c in centres], colors="#7a7a7a", linewidths=0.35))
        for c in centres[drum]:
            az = np.arctan2(c[1], c[0]) + np.radians(180.0 - a) + np.radians(np.linspace(-45, 45, 40))
            ring = np.stack([np.cos(az), np.sin(az)], 1)
            ax.add_patch(plt.Polygon(np.r_[c + 13.25 * ring, c + 12.25 * ring[::-1]], fc=INK, ec=INK, lw=0.4))

    # 2. radial maps at mid-height
    fig, axs = plt.subplots(2, 3, figsize=(8.6, 6.5), layout="constrained")
    for i, a in enumerate(STATES):
        for ax, key in zip(axs[i], top):
            shown = fuel if key == "power_density" else np.ones_like(fuel)
            ax.add_collection(PolyCollection(f["verts"][~shown], facecolors=GREY, edgecolors=GREY, linewidths=0.1,
                                             rasterized=True))
            m = PolyCollection(f["verts"][shown], array=f[f"{key}_{a}"][shown].astype(float), cmap=colours[key],
                               edgecolors="face", linewidths=0.3, clim=(0, top[key]), rasterized=True)
            ax.add_collection(m)
            outlines(ax, a)
            ax.set(xlim=(-109, 109), ylim=(-110, 110), aspect="equal", xticks=[], yticks=[])
            ax.grid(False)
            for s in ax.spines.values():
                s.set_visible(False)
            if i == 0:
                ax.set_title(label[key], fontsize=9.5)
            else:
                fig.colorbar(m, ax=axs[:, list(top).index(key)], orientation="horizontal", shrink=0.9,
                             aspect=28, pad=0.02).set_label(unit[key], fontsize=8)
        axs[i, 0].set_ylabel(STATE[a])
    report.save_fig(fig, "fields_radial")

    # 3. axial section through the central cell and two drums
    fig, axs = plt.subplots(2, 3, figsize=(8.6, 6.6), layout="constrained")
    x, z = f["x"], (np.arange(LAYERS) + 0.5) * HEIGHT / LAYERS
    zlim = np.r_[z - 2.5, 200.0]
    for i, a in enumerate(STATES):
        for ax, key in zip(axs[i], top):
            v = f[f"cut_{key}_{a}"].astype(float)
            if key == "power_density":
                ax.pcolormesh(np.r_[x - 0.5, x[-1] + 0.5], zlim, np.where(np.isnan(v), np.nan, 0.0),
                              cmap=cmap([GREY, GREY]), rasterized=True)
                v = np.where(f[f"cut_material_{a}"] == FUEL, v, np.nan)
            m = ax.pcolormesh(np.r_[x - 0.5, x[-1] + 0.5], zlim, v, cmap=colours[key], vmin=0, vmax=top[key],
                              rasterized=True)
            for s in (-1, 1):                                  # the plates of the two drums cut
                near = 3 * PITCH + (-13.25 if a == 0 else 12.25)
                ax.add_patch(plt.Rectangle((min(s * near, s * (near + 1)), 0), 1, 200, fc=INK, ec=INK, lw=0.3))
                for r in (0.5, 2.5):
                    ax.plot([s * r * PITCH] * 2, [0, 200], color="#7a7a7a", lw=0.5)
            for h in FUEL_Z:
                ax.plot([-2.5 * PITCH, 2.5 * PITCH], [h, h], color="#7a7a7a", lw=0.5)
            if key != "power_density":
                j = f[f"current_{key[5:]}_{a}"]
                big = max(np.hypot(*np.moveaxis(f[f"current_{key[5:]}_{b}"], -1, 0)).max() for b in STATES)
                ax.quiver(f["box_x"], f["box_z"], j[..., 0], j[..., 1], color=INK, angles="xy", pivot="mid",
                          scale=big / 17.0, scale_units="xy", width=0.0045, headwidth=4, headlength=4,
                          minlength=0.6)
            ax.set(xlim=(-96, 96), ylim=(0, 200), aspect="equal", xticks=[-80, -40, 0, 40, 80])
            ax.grid(False)
            ax.set_yticklabels([]) if ax is not axs[i, 0] else ax.set_ylabel(STATE[a] + "\n$z$ (cm)")
            if i == 0:
                ax.set_title(label[key] + ("" if key == "power_density" else ", current"), fontsize=9.5)
                ax.set_xticklabels([])
            else:
                ax.set_xlabel("$x$ (cm)")
                fig.colorbar(m, ax=axs[:, list(top).index(key)], orientation="horizontal", shrink=0.9,
                             aspect=28, pad=0.02).set_label(unit[key], fontsize=8)
    report.save_fig(fig, "fields_axial")

    # 4. differences from S_N
    fig, axs = plt.subplots(2, 3, figsize=(8.6, 6.4), layout="constrained", width_ratios=[1.15, 1.15, 0.9])
    from matplotlib.colors import LinearSegmentedColormap
    two = LinearSegmentedColormap.from_list("two-sided", ["#0e3d7e", "#6aabf1", "#f0f0f0", "#f47230", "#7d2c0a"])
    mid = np.where((z > FUEL_Z[0]) & (z < FUEL_Z[1]))[0]
    for i, a in enumerate(STATES):
        ref = rows[f"sn-{a}"]
        for ax, method in zip(axs[i], METHODS[1:]):
            row = rows[f"{method}-{a}"]
            assert [q[:2] for q in row["assemblies"]] == [q[:2] for q in ref["assemblies"]]
            e = np.array([100 * (p[2] / q[2] - 1) for p, q in zip(row["assemblies"], ref["assemblies"])])
            at = np.array([[PITCH * (C + R / 2), PITCH * np.sqrt(3) / 2 * R] for R, C, _ in ref["assemblies"]])
            ax.add_collection(PolyCollection([c + hexagon for c in centres], facecolors=GREY, edgecolors="white"))
            m = PolyCollection([c + hexagon for c in at], array=e, cmap=two, clim=(-20, 20), edgecolors="white")
            ax.add_collection(m)
            for (u, w), v in zip(at, e):
                ax.text(u, w, f"{v:+.1f}".replace("-", "\u2212"), ha="center", va="center", fontsize=6.2,
                        color="white" if abs(v) > 14 else INK)
            ax.set(xlim=(-109, 109), ylim=(-110, 110), aspect="equal", xticks=[], yticks=[])
            ax.grid(False)
            for s in ax.spines.values():
                s.set_visible(False)
            if i == 0:
                ax.set_title(f"Assembly power, {NAMES[method]}", fontsize=9.5)
        axs[i, 0].set_ylabel(STATE[a])
        ax = axs[i, 2]
        for method in METHODS[1:]:
            e = 100 * (np.array(rows[f"{method}-{a}"]["axial"])[mid] / np.array(ref["axial"])[mid] - 1)
            c, mark = LINE[method]
            ax.plot(e, z[mid], "-", marker=mark, ms=4, lw=1.4, color=c, label=NAMES[method], markevery=2)
        ax.axvline(0, color="#7a7a7a", lw=0.8)
        ax.set(ylabel="$z$ (cm)", ylim=FUEL_Z, xlim=(-7, 3))
        ax.legend(loc="center left", fontsize=8)
        if i == 0:
            ax.set_title("Axial power profile", fontsize=9.5)
        else:
            ax.set_xlabel("difference from S$_N$ (%)")
    fig.colorbar(m, ax=axs[:, :2], orientation="horizontal", shrink=0.6, aspect=35, pad=0.02).set_label(
        "assembly power, difference from S$_N$ (%)")
    report.save_fig(fig, "fields_differences")
    numbers(report, rows)


def numbers(report, rows):
    table = []
    for m in METHODS:
        k = {a: rows[f"{m}-{a}"]["k"] for a in STATES}
        worth = 1e5 * (1 / k[0] - 1 / k[180])
        if m == "sn":
            reference = worth
        peaks = [rows[f"{m}-{a}"] for a in STATES]
        table.append([NAMES[m], f"{k[0]:.6f}", f"{k[180]:.6f}", f"{worth:.0f}",
                      "--" if m == "sn" else vv.sf(100 * (worth / reference - 1), 1)]
                     + [f"{max(q[2] for q in p['assemblies']):.3f}" for p in peaks]
                     + [f"{p['peak_power'] / p['mean_power']:.3f}" for p in peaks])
    report.table("fields.tex", "|l|r|r|r|r|r|r|r|r|",
                 ["", "$k$, in", "$k$, out", "worth (pcm)", "from S$_N$ (\\%)", "assembly peak, in",
                  "out", "cell peak, in", "out"], table, size="\\small")
    n = report.number
    n("flDiffWorth", table[2][4])
    n("flTwoWorth", table[1][4])
    n("flPeakIn", f"{rows['sn-0']['peak_power']:.2f}")
    n("flPeakOut", f"{rows['sn-180']['peak_power']:.2f}")
    n("flPeakRadIn", f"{rows['sn-0']['peak_radius']:.0f}")
    n("flPeakRadOut", f"{rows['sn-180']['peak_radius']:.0f}")
    if "sn-90" in rows:
        n("flKHalf", f"{rows['sn-90']['k']:.6f}")
        n("flWorthHalf", f"{1e5 * (1 / rows['sn-0']['k'] - 1 / rows['sn-90']['k']):.0f}")
    for a, tag in ((0, "In"), (180, "Out")):
        s = rows[f"sn-{a}"]
        z = np.array(s["axial"])
        layers = z[z > 0]
        n(f"fl{tag}Bottom", f"{layers[0] / layers[-1]:.2f}")
        n(f"fl{tag}AsmMax", f"{max(q[2] for q in s['assemblies']):.2f}")
        n(f"fl{tag}AsmMin", f"{min(q[2] for q in s['assemblies']):.2f}")
        n(f"fl{tag}Refl", f"{s['g10']['reflector_over_fuel']:.2f}")
        n(f"fl{tag}SlowPeak", f"{s['g10']['maximum_over_fuel_maximum']:.1f}")
        n(f"fl{tag}CentreFast", f"{s['g00']['centre_over_beside']:.2f}")
        n(f"fl{tag}CentreSlow", f"{s['g10']['centre_over_beside']:.2f}")
        n(f"fl{tag}EndCentre", f"{100 * s['g00']['bottom_over_mid']['centre']:.0f}")
        n(f"fl{tag}EndBeside", f"{100 * s['g00']['bottom_over_mid']['beside']:.0f}")
        n(f"fl{tag}EndCurrent", f"{s['g00']['end_current_centre_over_beside'][0]:.1f}")
        n(f"fl{tag}EndCurrentTop", f"{s['g00']['end_current_centre_over_beside'][1]:.1f}")
        n(f"fl{tag}LowUp", f"{s['g10']['lower_over_upper_reflector_peak']:.1f}")
        for m, mt in (("sn-2d1d", "Two"), ("diffusion", "Diff")):
            r = rows[f"{m}-{a}"]
            e = [100 * (p[2] / q[2] - 1) for p, q in zip(r["assemblies"], s["assemblies"])]
            n(f"fl{tag}{mt}Hi", vv.sf(max(e), 1))
            n(f"fl{tag}{mt}Lo", vv.sf(min(e), 1))
            x = 100 * (np.array(r["axial"])[z > 0] / layers - 1)
            n(f"fl{tag}{mt}AxBottom", vv.sf(x[0], 1))
            n(f"fl{tag}{mt}AxTop", vv.sf(x[-1], 1))
            n(f"fl{tag}{mt}AxMax", vv.sf(x.max(), 1))


if __name__ == "__main__":
    folder = Path(sys.argv[1]).resolve()
    if "--selftest" in sys.argv:
        selftest(folder)
    else:
        rows = reduce(folder)["cases"]
        render(folder, max(rows[f"sn-{a}"]["peak_power"] for a in STATES))
        print("all checks passed; data/fields.npz, fields.json and fields-3d-*.png written")
