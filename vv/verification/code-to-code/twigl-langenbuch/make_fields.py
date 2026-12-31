"""Power distributions in time of the Langenbuch transient (figures lmw_fields, lmw_sections).

    PYTHONPATH=../../../.. python make_fields.py      # solve, check, reduce, render: ~5 min

The case is the 10 cm run of data/langenbuch.json (refine 2, BDF2, 0.25 s),
with a garnet.FieldWriter on the march. The power history must be that of the
record. Writes data/fields.npz and data/fields-3d-*.png (PyVista, off screen:
pip install "garnet[viz]"). ``draw`` makes the figures from these alone, so
that `make` needs neither PyVista nor a solve.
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

REFINE, DT, NODE = 2, 0.25, 20.0
TIMES = (0.0, 20.75, 40.0, 60.0)          # start, peak, bank 2 going in, end
MEAN = 150.0                              # W/cm3 over the fuel at t = 0 (Smith 1979)
CENTRE = 110.0                            # cm: the plane through rods of both banks
POWER = ["#fff4ec", "#fcd0b5", "#f47230", "#b0440f", "#5e2106"]       # one hue


def cmap(colours):
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list("one-hue", colours)


def check(k0, times, power, record):
    """The solved k0 and power history against the record's run."""
    row = next(r for r in record["transient"] if (r["refine"], r["dt"]) == (REFINE, DT))
    now = np.interp(row["times"], times, power)
    dk, off = (k0 - row["k0"]) * 1e5, np.abs(now / np.array(row["power"]) - 1.0).max()
    print(f"k0 {k0:.9f}, record {row['k0']:.9f}: {dk:+.5f} pcm; P(t) within {off:.1e}")
    if abs(dk) > 1e-3 or off > 1e-5:
        raise SystemExit("not the record's transient: no figure")


def check_rods(t, names, material, y, z):
    """The rodded cells of the section must reach down to the tip of their bank's rod."""
    from garnet.benchmarks.langenbuch import rod_tip
    rodded = np.array(["fuel 1 rodded" in n for n in names])[material]
    for bank, column in ((1, 2), (2, 5), (1, 8)):
        here = rodded & (y // NODE == column)
        lowest = z[here].min() - 0.5 * NODE / REFINE if here.any() else 180.0
        if not 0.0 <= rod_tip(bank, t) - lowest < NODE / REFINE:
            raise SystemExit(f"rod of bank {bank} at {lowest} cm at t = {t} s: no figure")


def solve():
    import pyvista as pv

    from garnet import FieldWriter, Model
    from garnet.benchmarks import build_langenbuch
    p = build_langenbuch(refine=REFINE)
    model = Model.from_grid(p.grid, *p.problem_at(0.0), bc=p.bc, kinetics=p.kinetics)
    fuel = np.array([m.nu_sigma_f.sum() for m in model.materials])[model.material_map] > 0
    with tempfile.TemporaryDirectory() as folder:
        writer = FieldWriter(Path(folder) / "lmw.pvd", times=TIMES, fields=["power", "material"],
                             total_power=MEAN * p.grid.cell_volumes[fuel].sum(), dtype=np.float64)
        result = model.transient(60.0, DT, at=p.problem_at, device="cpu", on_step=writer,
                                 time=_bdf2())
        check(result.k0, result.times, result.power,
              vv.Report(__file__).load_json("langenbuch.json"))
        states = [(t, pv.read(path)) for t, path in writer.saved]
    peak = max(grid["power_density"].max() for _, grid in states)
    sections = []
    for i, (t, grid) in enumerate(states):
        centre = grid.cell_centers().points
        relative = (grid["power_density"] @ grid["volume"]) / writer.total_power
        assert abs(relative / np.interp(t, result.times, result.power) - 1.0) < 1e-9
        inside = np.abs(centre[:, 0] - CENTRE - 0.25 * NODE) < 0.01      # first layer x > 110
        check_rods(t, grid.field_data["material_names"], grid["material"][inside],
                   centre[inside][:, 1], centre[inside][:, 2])
        cells = grid["power_density"][inside]
        order = np.lexsort((centre[inside][:, 2], centre[inside][:, 1]))
        sections.append(cells[order].reshape(11 * REFINE, 10 * REFINE))
        render(pv, grid, centre, peak, HERE / "data" / f"fields-3d-{i}.png")
    np.savez_compressed(HERE / "data" / "fields.npz", times=[t for t, _ in states], peak=peak,
                        sections=np.array(sections, np.float32), history=(result.times,
                                                                          result.power))


def _bdf2():
    from garnet import TimeControl
    return TimeControl(scheme="bdf2")


def render(pv, grid, centre, peak, path):
    """The fuel with one corner removed, all states from the same place."""
    fuel = np.flatnonzero((grid["power_density"] > 0.0)
                          & ((centre[:, 0] < CENTRE) | (centre[:, 1] < CENTRE)))
    shown = grid.extract_cells(fuel)
    plot = pv.Plotter(off_screen=True, window_size=(900, 900))
    plot.set_background("white")
    plot.add_mesh(shown, scalars="power_density", cmap=cmap(POWER), clim=(0.0, peak),
                  show_scalar_bar=False, lighting=False)
    # flat colours, so that they can be read off the bar: the edges give the shape
    plot.add_mesh(shown.extract_feature_edges(60.0, boundary_edges=False, manifold_edges=False,
                                              non_manifold_edges=False), color="#7a7a7a",
                  line_width=1.5)
    plot.camera_position = [(610.0, 540.0, 430.0), (108.0, 108.0, 98.0), (0.0, 0.0, 1.0)]
    plot.enable_parallel_projection()
    plot.camera.zoom(1.15)
    image = plot.screenshot(return_img=True)
    save_image(image, path)


def save_image(image, path):
    """The picture cropped to its content (the same for every state), as a palette PNG."""
    from PIL import Image
    ink = np.argwhere((image < 250).any(axis=2))
    (y0, x0), (y1, x1) = ink.min(0), ink.max(0) + 1
    Image.fromarray(image[y0:y1, x0:x1]).quantize(160).save(path, optimize=True)


def draw():
    from garnet.benchmarks.langenbuch import rod_tip
    from vvtools import plt
    R = vv.Report(__file__)
    f = np.load(HERE / "data" / "fields.npz")
    peak, history = float(f["peak"]), f["history"]
    scale = plt.cm.ScalarMappable(plt.Normalize(0, peak), cmap(POWER))
    names = [f"$t$ = {t:g} s, $P$ = {np.interp(t, *history):.2f}" for t in f["times"]]

    fig, axes = plt.subplots(1, 4, figsize=(10.0, 2.7), constrained_layout=True)
    for i, ax in enumerate(axes):
        ax.imshow(plt.imread(HERE / "data" / f"fields-3d-{i}.png"), interpolation="lanczos")
        ax.set_title(names[i])
        ax.axis("off")
    fig.colorbar(scale, ax=axes, shrink=0.85, aspect=18).set_label("power density (W/cm$^3$)")
    fig.savefig(R.fig_dir / "lmw_fields.pdf")
    plt.close(fig)

    fig, axes = plt.subplots(1, 4, figsize=(10.0, 2.7), constrained_layout=True, sharey=True)
    y, z = (np.arange(n + 1) * NODE / REFINE for n in f["sections"].shape[1:])
    for i, ax in enumerate(axes):
        ax.pcolormesh(y, z, f["sections"][i].T, cmap=scale.cmap, norm=scale.norm, rasterized=True)
        for bank, columns in ((1, (2, 8)), (2, (5,))):         # rods of row 5: from the tip to 180
            tip = rod_tip(bank, float(f["times"][i]))
            for c in columns:
                x = np.array([0, 0, 1, 1]) * NODE + c * NODE
                ax.plot(x, [200, tip, tip, 200], color="#191919", lw=0.9)
                ax.text(x.mean(), 203, str(bank), ha="center", fontsize=7, color="#191919")
        ax.set(xlabel="$y$ (cm)", aspect="equal", xlim=(0, 220), ylim=(0, 200))
        ax.set_title(names[i], pad=14)
        ax.grid(False)
    axes[0].set_ylabel("$z$ (cm)")
    fig.colorbar(scale, ax=axes, shrink=0.85, aspect=18).set_label("power density (W/cm$^3$)")
    fig.savefig(R.fig_dir / "lmw_sections.pdf")
    plt.close(fig)


if __name__ == "__main__":
    solve()
    draw()
