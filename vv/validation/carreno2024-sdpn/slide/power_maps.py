"""Fine-mesh C5G7 fission-rate fields for a presentation slide.

    OMP_NUM_THREADS=1 PYTHONPATH=../../../.. python power_maps.py sn  S   # heterogeneous pins, S_N
    OMP_NUM_THREADS=1 PYTHONPATH=../../../.. python power_maps.py spn S   # pin-homogenized, SP3
    MPLCONFIGDIR=/tmp/garnet-matplotlib python power_maps.py plot S_SN S_SPN

Heterogeneous: build_c5g7_2d(pin_resolved=True) with exact fuel areas; the
Cartesian S_N solver has no per-cell mixing, so each (pin material, covered
fraction) pair becomes its own volume-blended material. Homogeneous: the
default volume-homogenized pin cells with SP3. Fields are saved to
data/<case>-s<S>.npz (fission rate per cell, normalized to a fuel mean of 1).
"""

import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
(HERE / "data").mkdir(exist_ok=True)


def blend(a, b, w):
    """Volume blend (1-w) a + w b of two garnet Materials (cross sections only)."""
    from garnet import Material
    f = lambda x, y: (1 - w) * np.asarray(x, float) + w * np.asarray(y, float)
    tot = f(a.total, b.total)
    kw = dict(name=f"{a.name}|{b.name}|{w:.4f}", total=tot,
              sigma_a=f(a.sigma_a, b.sigma_a), nu_sigma_f=f(a.nu_sigma_f, b.nu_sigma_f),
              sigma_s=f(a.sigma_s, b.sigma_s), diffusion=1.0 / (3.0 * tot))
    # fission spectrum: production-weighted
    pa, pb = (1 - w) * np.sum(a.nu_sigma_f), w * np.sum(b.nu_sigma_f)
    if pa + pb > 0:
        kw["chi"] = (pa * np.asarray(a.chi) + pb * np.asarray(b.chi)) / (pa + pb)
    return Material(**kw)


def run_sn(s):
    from garnet.benchmarks import build_c5g7_2d
    from garnet.sn import SNTransportSolver
    p = build_c5g7_2d(refine=s, pin_resolved=True, exact_area=True)
    mm = p.material_map[:, :, 0]
    mix = p.mix_material[:, :, 0]
    wt = np.where(mix >= 0, p.mix_weight[:, :, 0], 0.0)
    mats = list(p.materials)
    sigf = [np.asarray(x) for x in p.fission_xs]
    new_map = mm.copy()
    cache = {}
    for idx in zip(*np.nonzero((mix >= 0) & (wt > 0) & (wt < 1))):
        key = (int(mm[idx]), int(mix[idx]), round(float(wt[idx]), 6))
        if key not in cache:
            cache[key] = len(mats)
            mats.append(blend(mats[key[0]], mats[key[1]], key[2]))
            sigf.append((1 - key[2]) * sigf[key[0]] + key[2] * sigf[key[1]])
        new_map[idx] = cache[key]
    full = (mix >= 0) & (wt >= 1)
    new_map[full] = mix[full]
    print(f"S_N: {mm.shape} cells, {len(mats)} materials ({len(cache)} blends)", flush=True)
    bc = (("reflective", "vacuum"), ("reflective", "vacuum"))
    t0 = time.perf_counter()
    res = SNTransportSolver(p.grid, mats, new_map, n_polar=2, n_azi=16, bc=bc,
                            device="cpu").solve(tol_k=1e-6, tol_source=1e-5)
    print(f"k = {res.k_eff:.5f}  ({time.perf_counter() - t0:.0f} s)", flush=True)
    phi = np.asarray(res.flux)
    phi = phi.reshape(phi.shape[0], *mm.shape)
    rate = np.einsum("gxy,xyg->xy", phi, np.array(sigf)[new_map])
    return rate, res.k_eff


def run_spn(s):
    from garnet import SP3UEigenSolver
    from garnet.benchmarks import build_c5g7_2d
    p = build_c5g7_2d(refine=s)
    t0 = time.perf_counter()
    res = SP3UEigenSolver(p.grid, p.materials, p.material_map, bc=p.bc,
                          device="cpu").solve(tol_k=1e-7, tol_source=1e-6)
    print(f"SP3 k = {res.k_eff:.5f}  ({time.perf_counter() - t0:.0f} s)", flush=True)
    flux = res.flux_numpy[:, :, :, 0]
    rate = np.einsum("gxy,xyg->xy", flux, p.fission_xs[p.material_map[:, :, 0]])
    return rate, res.k_eff


def save(case, s, rate, k):
    fuel = rate > 0
    rate = rate / rate[fuel].mean()
    np.savez_compressed(HERE / f"data/{case}-s{s}.npz", rate=rate, k=k, s=s)
    print("saved", case, s, rate.shape, rate.max())


def full_core(field, s, margin_pins=3):
    """Quarter core (index 0 on the symmetry planes) -> full core, trimmed to the
    fuel plus a thin reflector margin."""
    n = (34 + margin_pins) * s
    q = field[:n, :n]
    half = np.concatenate([q[::-1], q], axis=0)
    return np.concatenate([half[:, ::-1], half], axis=1)


CMAPS = ("magma", "inferno", "plasma", "viridis", "cividis", "turbo",
         "magma_r", "YlOrRd", "Blues", "GnBu", "BuPu", "YlGnBu")


def plot(s_sn, s_spn, cmaps=CMAPS, outdir=None):
    """One PNG (transparent background, no-fission cells transparent) per colormap,
    plus an overview sheet on white."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    outdir = Path(outdir or HERE / "power_maps")
    outdir.mkdir(exist_ok=True)
    het = full_core(np.load(HERE / f"data/sn-s{s_sn}.npz")["rate"], s_sn)
    hom = full_core(np.load(HERE / f"data/spn-s{s_spn}.npz")["rate"], s_spn)
    panels = ((het, "S$_N$ \u00b7 heterogeneous", 97.0), (hom, "SP$_3$ \u00b7 homogenized", 99.7))

    def draw(axs, cmap_name, label=True):
        cmap = plt.get_cmap(cmap_name).copy()
        cmap.set_bad((0, 0, 0, 0))                     # no fission -> transparent
        for ax, (field, lab, pct) in zip(axs, panels):
            vmax = np.percentile(field[field > 0], pct)
            ax.imshow(np.ma.masked_where(field.T <= 0, field.T), origin="lower", cmap=cmap,
                      vmin=0, vmax=vmax, interpolation="antialiased")
            ax.set_axis_off()
            if label:
                ax.text(0.5, -0.035, lab, transform=ax.transAxes, color="0.5", fontsize=14,
                        ha="center", va="top")

    for name in cmaps:
        fig, axs = plt.subplots(1, 2, figsize=(12, 6))
        draw(axs, name)
        fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.07, wspace=0.04)
        fig.savefig(outdir / f"c5g7_power_maps_{name}.png", dpi=300, transparent=True)
        plt.close(fig)

    n = len(cmaps)
    fig, axs = plt.subplots(n // 2, 4, figsize=(16, 2.2 * n), facecolor="white")
    for k, name in enumerate(cmaps):
        row, col = divmod(k, 2)
        pair = axs[row, 2 * col:2 * col + 2]
        draw(pair, name, label=False)
        pair[0].set_title(name, loc="left", fontsize=13, color="0.25")
    fig.subplots_adjust(left=0.01, right=0.99, top=0.97, bottom=0.01, wspace=0.03, hspace=0.12)
    fig.savefig(outdir / "overview_all_colormaps.png", dpi=110, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    what = sys.argv[1]
    if what == "plot":
        plot(int(sys.argv[2]), int(sys.argv[3]))
    else:
        s = int(sys.argv[2])
        rate, k = (run_sn if what == "sn" else run_spn)(s)
        save(what, s, rate, k)
