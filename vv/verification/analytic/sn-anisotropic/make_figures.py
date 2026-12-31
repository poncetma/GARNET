"""Figure for the anisotropic S_N V&V note: mesh error of k on the LA-13511
problems, anisotropic problems next to their isotropic controls, with the
corner form of SCB (the default) and the former cell form.

Data: data/sood-*.out (corner form, 2026-12-30) and
docs/qa/sph_audit_evidence/verify_sn_sood.out (cell form, 2026-11-16), both
written by tools/verify_sn_sood.py; quadrature (4, 16).
"""

import glob
import os
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e4e3de"
SLOT = ("#2a78d6", "#eb6834", "#1baf7a")          # validated categorical slots 1-3
CELL_FORM = os.path.join(HERE, *[".."] * 4, "docs", "qa", "sph_audit_evidence", "verify_sn_sood.out")


def read(paths):
    """{problem: ([cells], [k - 1 in pcm], mesh limit)} at quadrature (4, 16)."""
    out, now = {}, None
    for path in paths:
        for line in open(path):
            if m := re.match(r"problem (\d+) ", line):
                now = out.setdefault(int(m[1]), [[], [], None])
            elif m := re.match(r"\s+cells\s+(\d+) \(.*quad \(4, 16\): k - 1 =\s+(\S+) pcm", line):
                now[0].append(int(m[1]))
                now[1].append(float(m[2]))
            elif m := re.search(r"Richardson mesh limit at \(4, 16\): (\S+) pcm", line):
                now[2] = float(m[1])
    return out


corner, cell = read(sorted(glob.glob(os.path.join(HERE, "data", "sood-*.out")))), read([CELL_FORM])


def panel(ax, problems, title, xlabel):
    for (number, label), color, marker in zip(problems.items(), SLOT, "os^"):
        for data, style in ((corner, dict(lw=2, ls="-", label=label)),
                            (cell, dict(lw=1.2, ls="--", alpha=0.7))):
            cells, err, limit = data[number]
            cells, err = cells[:5], err[:5]
            ax.plot(cells, [abs(e - limit) for e in err], color=color, marker=marker, ms=6,
                    markeredgecolor="white", markeredgewidth=1.0, zorder=3, **style)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(cells)
    ax.set_xticklabels([str(c) for c in cells])
    ax.minorticks_off()
    ax.set_xlabel(xlabel, color=MUTED)
    ax.set_ylabel("$|k - k(h \\to 0)|$  [pcm]", color=MUTED)
    ax.set_title(title, color=INK, fontsize=10, loc="left")
    ax.grid(True, which="major", color=GRID, lw=0.8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.plot([], [], color=MUTED, lw=1.2, ls="--", label="dashed: cell form")
    ax.legend(frameon=False, fontsize=7, labelcolor=INK, loc="lower left")


fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.5), constrained_layout=True)
panel(axes[0], {13: "13 isotropic (control)", 36: "36 P1, $\\Sigma_{s1}/\\Sigma_{s0}$ = 0.17",
                37: "37 P1, 0.86 (negative kernel)"},
      "(a) one-group bare cylinders", "cells across the diameter")
panel(axes[1], {54: "54 isotropic (control)", 71: "71 P1 within-group and down-scatter"},
      "(b) two-group bare slabs", "cells across the thickness")
for ext in ("pdf", "png"):
    fig.savefig(os.path.join(HERE, "figures", f"convergence.{ext}"), dpi=200)
print("wrote figures/convergence.pdf/.png")
