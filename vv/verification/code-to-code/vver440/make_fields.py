"""Flux and power distributions of the VVER-440 core (figure fields).

    PYTHONPATH=../../../.. python make_fields.py      # solve, check, reduce, draw: ~1 min

The case is the refine 8 row of data/chao_shatilla.json (the original data,
which have published assembly powers). k and the 35 published assemblies, here
from the assembly table of garnet.postprocess, must be those of the record.
Writes data/fields.npz; ``draw`` makes the figure from it, so that `make` needs
no solve.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "common"))
sys.path.insert(0, str(HERE.parents[3]))
import vvtools as vv  # noqa: E402

from garnet.benchmarks import build_vver440  # noqa: E402
from garnet.benchmarks.vver440 import (HEX_PITCH, _hex_sites,  # noqa: E402
                                       chao_shatilla_sector_sites)
from garnet.hexraster import hex_site_xy, rasterize_hex_sites  # noqa: E402
from garnet.pin_power import tri_cell_vertices  # noqa: E402

REFINE = 8
FLUX = ["#f3f8fe", "#cce3fd", "#6aabf1", "#257de0", "#0e3d7e"]       # one hue each
POWER = ["#fff4ec", "#fcd0b5", "#f47230", "#b0440f", "#5e2106"]
SIGNED = ["#0e3d7e", "#257de0", "#9dc8f7", "#efefef", "#f5a9a9", "#dc3c3d", "#7d1718"]


def cmap(colours):
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list("map", colours)


def check(k, sector, record):
    """The solved k and sector assembly powers against the record's row."""
    row = next(r for r in record["rows"] if r["refine"] == REFINE)
    dk, off = (k - row["k"]) * 1e5, np.abs(np.subtract(sector, row["sector_power"])).max()
    print(f"k {k:.9f}, record {row['k']:.9f}: {dk:+.5f} pcm; assembly powers within {off:.1e}")
    if abs(dk) > 1e-3 or off > 1e-5:
        raise SystemExit("not the record's solution: no figure")


def check_fluxes(fast, thermal, power, energy):
    """The two fluxes with the energy release ``energy`` (n_cells, 2) must give the power."""
    rate = energy[:, 0] * fast + energy[:, 1] * thermal
    if np.abs(rate / rate.max() - power / power.max()).max() > 1e-9:
        raise SystemExit("the fluxes do not give the power: no figure")


def sector_powers(assemblies):
    """Powers of the published sector's fissile sites from the assembly table."""
    at = {r["name"]: r["relative_power"] for r in assemblies}
    return [at[f"({rc[0]}, {rc[1]})"] for rc, entry in chao_shatilla_sector_sites()
            if entry[2] > 0]


def solve():
    from garnet import TriDiffusionEigenSolver, steady_view
    p = build_vver440(refine=REFINE, xs="chao-shatilla")
    solver = TriDiffusionEigenSolver(p.grid, p.materials, p.material_map, active=p.active,
                                     mask_bc=p.mask_bc, device="cpu")
    raw = solver.solve(tol_k=1e-9, tol_source=1e-8)
    view = steady_view(raw, solver=solver, materials=p.materials, material_map=p.material_map,
                       active=p.active, method="diffusion", pitch=HEX_PITCH,
                       raster=rasterize_hex_sites(_hex_sites(), HEX_PITCH, REFINE))
    sector = sector_powers(view.basic_results()["assemblies"])
    check(raw.k_eff, sector, vv.Report(__file__).load_json("chao_shatilla.json"))
    power = view.power_density()[view.active]
    flux = view.flux[:, view.active]
    check_fluxes(*flux, power, np.array([np.zeros(2) if m.kappa_fission is None else
                                         m.kappa_fission for m in p.materials])[
        view.material_map[view.active]])
    np.savez_compressed(
        HERE / "data" / "fields.npz", k=raw.k_eff, sector=sector,
        fast=(flux[0] / flux[0].max()).astype(np.float16),
        thermal=(flux[1] / flux[1].max()).astype(np.float16),
        power=(power / power[power > 0].mean()).astype(np.float16))


def draw():
    from matplotlib.collections import PolyCollection
    from vvtools import plt
    f = np.load(HERE / "data" / "fields.npz")
    p = build_vver440(refine=REFINE, xs="chao-shatilla")
    raster = rasterize_hex_sites(_hex_sites(), HEX_PITCH, REFINE)
    cells = tri_cell_vertices(raster)[p.active.reshape(raster.material_map.shape)]
    middle = cells.mean((0, 1))
    cells = (cells - middle) / 100.0
    angle = np.radians(30.0 + 60.0 * np.arange(6))
    hexagon = HEX_PITCH / np.sqrt(3.0) * np.stack([np.cos(angle), np.sin(angle)], axis=1)

    def outline(sites):
        return [(hexagon + hex_site_xy(*rc, HEX_PITCH) - middle) / 100.0 for rc in sites]
    fig, axes = plt.subplots(2, 2, figsize=(9.2, 8.2), constrained_layout=True)
    top = float(f["power"].max())
    for ax, key, colours, high, title, label in (
            (axes[0, 0], "fast", FLUX, 1.0, "Fast flux", "flux / maximum"),
            (axes[0, 1], "thermal", FLUX, 1.0, "Thermal flux", "flux / maximum"),
            (axes[1, 0], "power", POWER, top, "Power density", "power density / fuel average")):
        drawn = PolyCollection(cells, array=f[key].astype(float), cmap=cmap(colours),
                               edgecolors="face", linewidths=0.1, rasterized=True)
        drawn.set_clim(0.0, high)
        ax.add_collection(drawn)
        fig.colorbar(drawn, ax=ax, shrink=0.8).set_label(label)
        ax.set_title(title)
    ax = axes[1, 1]
    entries = [(rc, e[2]) for rc, e in chao_shatilla_sector_sites() if e[2] > 0]
    error = 100.0 * (f["sector"] / np.array([ref for _, ref in entries]) - 1.0)
    bound = np.ceil(10.0 * np.abs(error).max()) / 10.0
    ax.add_collection(PolyCollection(outline(_hex_sites()), facecolors="#ffffff",
                                     edgecolors="#cfcfcf", linewidths=0.4))
    drawn = PolyCollection(outline([rc for rc, _ in entries]), array=error, cmap=cmap(SIGNED),
                           edgecolors="#ffffff", linewidths=0.6)
    drawn.set_clim(-bound, bound)
    ax.add_collection(drawn)
    fig.colorbar(drawn, ax=ax, shrink=0.8).set_label("assembly power, GARNET / published $-$ 1 (%)")
    ax.set_title("Against the published 1/12 sector")
    for ax in axes.flat:
        ax.set(aspect="equal", xlim=(-1.72, 1.72), ylim=(-1.7, 1.7), xlabel="$x$ (m)",
               ylabel="$y$ (m)")
        ax.grid(False)
    fig.savefig(vv.Report(__file__).fig_dir / "fields.pdf")
    plt.close(fig)


if __name__ == "__main__":
    solve()
    draw()
