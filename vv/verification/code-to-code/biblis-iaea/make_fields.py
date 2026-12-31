"""Flux and power distributions of the IAEA-3D core (figure iaea_fields).

    PYTHONPATH=../../../.. python make_fields.py      # solve, check, reduce, render: ~1 min

The case is the r = 4 row of data/iaea.json (FEMFFUSION's rod layout, the
like-with-like comparison). k and the node powers, here summed from the VTK
file of garnet.postprocess, must be those of the record. Writes
data/fields.npz and data/fields-3d.png (PyVista, off screen: pip install
"garnet[viz]"). ``draw`` makes the figure from these two alone, so that `make`
needs neither PyVista nor a solve.
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "common"))
sys.path.insert(0, str(HERE.parents[3]))
import vvtools as vv  # noqa: E402

REFINE, LAYOUT, NODE, SHAPE = 4, "femffusion", 20.0, (17, 17, 19)
CUT = 130.0                 # cm: both cutting planes pass through partly inserted rods
FLUX = ["#f3f8fe", "#cce3fd", "#6aabf1", "#257de0", "#0e3d7e"]       # one hue each
POWER = ["#fff4ec", "#fcd0b5", "#f47230", "#b0440f", "#5e2106"]


def cmap(colours):
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list("one-hue", colours)


def node_powers(grid):
    """(z, x, y) node powers over the core average, from the file's cells."""
    centre = grid.cell_centers().points
    index = tuple((centre[:, a] // NODE).astype(int) for a in (2, 0, 1))
    power, volume = np.zeros((19, 17, 17)), np.zeros((19, 17, 17))
    np.add.at(power, index, grid["power_density"] * grid["volume"])
    np.add.at(volume, index, grid["volume"])
    return np.where(volume > 0, power / np.maximum(volume, 1.0), np.nan) / (
        power.sum() / volume.sum())


def check(k, node, record):
    """The solved k and node powers against the record's row."""
    row = next(r for r in record["rows"] if r["r"] == REFINE)
    stored = np.array([[[np.nan if v is None else v for v in y] for y in x]
                       for x in row["node_power"]], float)
    dk = (k - row["k"]) * 1e5
    # the record may hold the planes as (z, x, y) or (z, y, x)
    off = min(np.nanmax(np.abs(n - stored)) for n in (node, node.transpose(0, 2, 1)))
    print(f"k {k:.9f}, record {row['k']:.9f}: {dk:+.5f} pcm; node powers within {off:.1e}")
    if abs(dk) > 1e-3 or off > 1e-5:
        raise SystemExit("not the record's solution: no figure")


def check_thermal(thermal, power):
    """Only thermal neutrons cause fission here, with one nu Sigma_f in all the
    fuel: the thermal flux of the section must be its power density, scaled."""
    ratio = thermal[power > 0.0] / power[power > 0.0]
    if np.ptp(ratio) > 1e-9 * ratio.mean():
        raise SystemExit("the thermal flux does not give the power: no figure")


def solve():
    import pyvista as pv

    from garnet import DiffusionEigenSolver, steady_view
    from garnet.benchmarks import build_iaea
    p = build_iaea(refine=REFINE, layout=LAYOUT)
    solver = DiffusionEigenSolver(p.grid, p.materials, p.material_map, bc=p.bc, active=p.active,
                                  mask_bc=p.mask_bc, device="cpu")
    raw = solver.solve(tol_k=1e-9, tol_source=1e-8)
    view = steady_view(raw, solver=solver, materials=p.materials, material_map=p.material_map,
                       active=p.active, method="diffusion")
    fuel = np.array([m.nu_sigma_f.sum() for m in p.materials])[p.material_map] > 0
    with tempfile.TemporaryDirectory() as folder:
        # total power = fuel volume: the mean over the fuel is 1
        grid = pv.read(view.to_vtk(Path(folder) / "iaea.vtu", total_power=float(
            view.volumes[fuel].sum()), dtype=np.float64))
    check(raw.k_eff, node_powers(grid), vv.Report(__file__).load_json("iaea.json"))

    # the vertical section x = CUT of the thermal flux, over its core maximum
    ix = int(CUT / (NODE / REFINE))
    flux = np.where(p.active, view.flux[1], np.nan)[ix]
    density = np.zeros(p.grid.shape)
    density.flat[grid["cell"]] = grid["power_density"]
    check_thermal(flux, density[ix])
    power = np.where(fuel, view.power_density(view.volumes[fuel].sum()), np.nan)
    np.savez_compressed(HERE / "data" / "fields.npz", k=raw.k_eff,
                        thermal=(flux / np.nanmax(view.flux[1][fuel])).astype(np.float16),
                        fast=(np.where(p.active, view.flux[0], np.nan)[ix]
                              / np.nanmax(view.flux[0][fuel])).astype(np.float16),
                        power_max=np.nanmax(power))

    # the fuel with one corner removed, its reflector as an outline
    centre = grid.cell_centers().points
    core = grid.extract_cells(np.flatnonzero(grid["power_density"] > 0.0))
    c = core.cell_centers().points
    shown = core.extract_cells(np.flatnonzero((c[:, 0] < CUT) | (c[:, 1] < CUT)))
    outline = grid.extract_cells(np.flatnonzero(centre[:, 2] < NODE))
    plot = pv.Plotter(off_screen=True, window_size=(1500, 1500))
    plot.set_background("white")
    plot.add_mesh(shown, scalars="power_density", cmap=cmap(POWER),
                  clim=(0.0, float(np.nanmax(power))), show_scalar_bar=False, lighting=False)
    # flat colours, so that they can be read off the bar: the edges give the shape
    plot.add_mesh(shown.extract_feature_edges(60.0, boundary_edges=False, manifold_edges=False,
                                              non_manifold_edges=False), color="#7a7a7a",
                  line_width=1.5)
    plot.add_mesh(outline, color="#d9d9d9", lighting=True, ambient=0.7, diffuse=0.35)
    plot.camera_position = [(860.0, 760.0, 640.0), (165.0, 165.0, 175.0), (0.0, 0.0, 1.0)]
    plot.enable_parallel_projection()
    plot.camera.zoom(1.1)
    save_image(plot.screenshot(return_img=True), HERE / "data" / "fields-3d.png")


def save_image(image, path):
    """The picture cropped to its content, as a small palette PNG."""
    from PIL import Image
    ink = np.argwhere((image < 250).any(axis=2))
    (y0, x0), (y1, x1) = ink.min(0), ink.max(0) + 1
    Image.fromarray(image[y0:y1, x0:x1]).quantize(200).save(path, optimize=True)


def draw():
    from vvtools import plt
    f = np.load(HERE / "data" / "fields.npz")
    fig = plt.figure(figsize=(10.0, 4.3))
    axes = fig.add_gridspec(1, 3, width_ratios=[1.2, 1, 1], wspace=0.12)
    ax = fig.add_subplot(axes[0])
    ax.imshow(plt.imread(HERE / "data" / "fields-3d.png"), interpolation="lanczos")
    ax.axis("off")
    ax.set_title("Power density, one corner removed")
    bar = fig.colorbar(plt.cm.ScalarMappable(plt.Normalize(0, float(f["power_max"])), cmap(POWER)),
                       ax=ax, orientation="horizontal", fraction=0.045, pad=0.03, shrink=0.8)
    bar.set_label("power density / fuel average")
    edges = np.arange(77) * NODE / REFINE
    panels = []
    for i, (key, name) in enumerate((("fast", "Fast"), ("thermal", "Thermal"))):
        ax = fig.add_subplot(axes[i + 1])
        values = f[key].astype(float).T
        image = ax.pcolormesh(edges[:69], edges, values, cmap=cmap(FLUX), vmin=0.0,
                              vmax=1.0, rasterized=True)
        for column in (6, 10):                      # the rods this plane cuts, tips at 280 cm
            ax.plot(np.array([0, 0, 1, 1]) * NODE + column * NODE, [360, 280, 280, 360],
                    color="#191919", lw=0.9)
        ax.plot([20, 20, 320, 320, 20], [20, 360, 360, 20, 20], color="#666666", lw=0.7, ls="--")
        ax.set(xlabel="$y$ (cm)", aspect="equal",
               title=f"{name} flux at $x$ = {CUT:.0f} cm")
        ax.grid(False)
        ax.set_ylabel("$z$ (cm)") if i == 0 else ax.set_yticklabels([])
        panels.append(ax)
    fig.colorbar(image, ax=panels, fraction=0.03, pad=0.02, shrink=0.8).set_label(
        "group flux / its maximum in the fuel")
    fig.savefig(vv.Report(__file__).fig_dir / "iaea_fields.pdf")
    plt.close(fig)


if __name__ == "__main__":
    solve()
    draw()
