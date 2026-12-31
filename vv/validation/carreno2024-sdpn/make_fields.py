"""Flux and power distributions of the C5G7 core (figure c5g7_fields).

    PYTHONPATH=../../.. python make_fields.py      # solve, check, reduce, draw: ~10 min

The case is data/runs/c5g7-pin-SP3-marshak-s8.json: SP3, pin-resolved with
exact areas, 8 cells per pin side, Marshak vacuum. k and the 51 x 51 pin
powers, here summed from the power density of garnet.postprocess, must be
those of the record. Writes data/fields.npz; ``draw`` makes the figure from
it, so that `make` needs no solve.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CELLS, PITCH = 8, 1.26
FLUX = ["#f3f8fe", "#cce3fd", "#6aabf1", "#257de0", "#0e3d7e"]       # one hue each
POWER = ["#fff4ec", "#fcd0b5", "#f47230", "#b0440f", "#5e2106"]
SIGNED = ["#0e3d7e", "#257de0", "#9dc8f7", "#efefef", "#f5a9a9", "#dc3c3d", "#7d1718"]


def cmap(colours):
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list("map", colours)


def check(k, pins, row):
    """The solved k and pin powers against the record's run."""
    dk, off = (k - row["k"]) * 1e5, np.abs(pins - np.array(row["pin_powers"])).max()
    print(f"k {k:.9f}, record {row['k']:.9f}: {dk:+.5f} pcm; pin powers within {off:.1e}")
    if abs(dk) > 1e-3 or off > 1e-5:
        raise SystemExit("not the record's solution: no figure")


def check_fluxes(fields, row):
    """The fluxes to be drawn against the record's along the two assembly diagonals."""
    m = 17 * CELLS
    i = np.arange(m)
    for key, group in (("fast", 1), ("thermal", 7)):
        flux = fields[key].astype(float)
        now = np.concatenate([flux[i, i], flux[2 * m - 1 - i, i]])
        then = np.concatenate([row["lines"][f"fig6_g{group}"], row["lines"][f"fig7_g{group}"]])
        off = np.abs(now / (now @ then / (then @ then)) / then - 1.0).max()
        print(f"{key} flux on the diagonals within {off:.1e} of the record")
        if off > 2e-3:                                     # stored in half precision
            raise SystemExit("not the record's flux: no figure")


def pin_sums(power, fuel):
    """(row = y, column = x) pin powers over their mean from the cell powers."""
    pins = power.reshape(51, CELLS, 51, CELLS).sum(axis=(1, 3)).T
    return np.where(fuel, pins / pins[fuel].mean(), 0.0)


def solve():
    from garnet import SP3UEigenSolver, steady_view
    from garnet.benchmarks.c5g7 import build_c5g7_2d
    p = build_c5g7_2d(refine=CELLS, pin_resolved=True, exact_area=True, outer_bc="vacuum")
    mix = dict(mix_material=p.mix_material, mix_weight=p.mix_weight)
    solver = SP3UEigenSolver(p.grid, p.materials, material_map=p.material_map, bc=p.bc,
                             device="cpu", marshak_vacuum=True, **mix)
    raw = solver.solve(tol_k=1e-9, tol_source=1e-8)
    # the benchmark's powers are fission rates: Sigma_f as the energy release
    materials = [m.replace(kappa_fission=x) for m, x in zip(p.materials, p.fission_xs)]
    view = steady_view(raw, solver=solver, materials=materials, material_map=p.material_map,
                       method="sp3", **mix)
    power = view.power_density()[..., 0]
    pins = pin_sums(power, p.pin_map < 4)
    row = json.loads((HERE / "data/runs/c5g7-pin-SP3-marshak-s8.json").read_text())["runs"][0]
    check(raw.k_eff, pins, row)
    np.savez_compressed(HERE / "data" / "fields.npz", k=raw.k_eff, pins=pins,
                        fast=(view.flux[0, ..., 0] / view.flux[0].max()).astype(np.float16),
                        thermal=(view.flux[6, ..., 0] / view.flux[6].max()).astype(np.float16),
                        power=(power / power.max()).astype(np.float16))
    check_fluxes(np.load(HERE / "data" / "fields.npz"), row)


def draw():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    f = np.load(HERE / "data" / "fields.npz")
    reference = np.array(json.loads(
        (HERE / "data/nea-c5g7-mcnp-pin-powers.json").read_text())["pin_powers"], float)
    fuel = reference > 0.0
    reference = reference / reference[fuel].mean()
    error = np.where(fuel, 100.0 * (f["pins"] / np.where(fuel, reference, 1.0) - 1.0), np.nan)
    edges = np.arange(51 * CELLS + 1) * PITCH / CELLS
    with plt.rc_context({"font.size": 9, "axes.titlesize": 10}):
        fig, axes = plt.subplots(2, 2, figsize=(9.2, 8.0), constrained_layout=True)
        for ax, key, colours, title, label in (
                (axes[0, 0], "fast", FLUX, "Fast flux (group 1)", "flux / maximum"),
                (axes[0, 1], "thermal", FLUX, "Thermal flux (group 7)", "flux / maximum"),
                (axes[1, 0], "power", POWER, "Fission power density", "power density / maximum")):
            drawn = ax.pcolormesh(edges, edges, f[key].astype(float).T, cmap=cmap(colours),
                                  vmin=0.0, vmax=1.0, rasterized=True)
            ax.set_title(title)
            fig.colorbar(drawn, ax=ax, shrink=0.85).set_label(label)
        ax = axes[1, 1]
        bound = np.ceil(np.nanmax(np.abs(error)))
        drawn = ax.pcolormesh(np.arange(52) * PITCH, np.arange(52) * PITCH, error,
                              cmap=cmap(SIGNED), vmin=-bound, vmax=bound, rasterized=True)
        ax.set_title("Pin power against MCNP")
        fig.colorbar(drawn, ax=ax, shrink=0.85).set_label("GARNET / MCNP $-$ 1 (%)")
        for ax in axes.flat:
            for line in (21.42, 42.84):
                ax.axhline(line, color="#666666", lw=0.5)
                ax.axvline(line, color="#666666", lw=0.5)
            ax.set(aspect="equal", xlabel="$x$ (cm)", ylabel="$y$ (cm)", xlim=(0, 64.26),
                   ylim=(0, 64.26))
        fig.savefig(HERE / "figures" / "c5g7_fields.pdf", dpi=200, bbox_inches="tight")
        plt.close(fig)


if __name__ == "__main__":
    solve()
    draw()
