"""Shared helpers for the GARNET V&V reports (vv/<category>/<record>/).

Each report directory holds
  run_cases.py     computes the results with garnet, writes data/*.json
  make_figures.py  data/ -> figures/*.pdf|png, tables/*.tex, tables/numbers.tex
  report.tex       \\usepackage{../../common/garnetvv} (../../../common under verification/*)
  Makefile         `make data` (rerun), `make` (figures + PDF from stored data)

Import from a report script with (parents[2] under verification/*)
  sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "common"))
  import vvtools as vv
"""

from __future__ import annotations

import datetime
import json
import os
import platform
import subprocess
import time
from pathlib import Path

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:             # run_cases.py needs none; make_figures.py does
    plt = None

REPO = Path(__file__).resolve().parents[2]

# One palette for every report: two closures / methods / codes are always the
# same colours, the reference is grey.
C = {
    "blue": "#1f77b4", "red": "#d62728", "green": "#2ca02c", "orange": "#ff7f0e",
    "purple": "#9467bd", "brown": "#8c564b", "pink": "#e377c2", "grey": "0.45",
    "olive": "#bcbd22", "cyan": "#17becf",
}
CYCLE = [C[k] for k in ("blue", "red", "green", "orange", "purple", "brown", "pink", "cyan", "olive")]

if plt is not None:
    plt.rcParams.update({
        "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "legend.fontsize": 7.5,
        "figure.dpi": 160, "savefig.bbox": "tight", "axes.grid": True, "grid.alpha": 0.25,
        "axes.prop_cycle": matplotlib.cycler(color=CYCLE),
    })


class Report:
    """Paths of one report directory and its output writers."""

    def __init__(self, script_file: str):
        self.root = Path(script_file).resolve().parent
        self.data = self.root / "data"
        self.fig_dir = self.root / "figures"
        self.tab_dir = self.root / "tables"
        for d in (self.data, self.fig_dir, self.tab_dir):
            d.mkdir(exist_ok=True)
        self._numbers: dict[str, str] = {}

    # ------------------------------------------------------------ data
    def save_json(self, name: str, obj) -> Path:
        p = self.data / name
        p.write_text(json.dumps(obj, indent=1, default=_json_default) + "\n")
        return p

    def load_json(self, name: str):
        return json.loads((self.data / name).read_text())

    # --------------------------------------------------------- outputs
    def save_fig(self, fig, name: str) -> None:
        fig.savefig(self.fig_dir / f"{name}.pdf")
        fig.savefig(self.fig_dir / f"{name}.png")
        plt.close(fig)

    def table(self, name: str, spec: str, header, rows, size: str | None = None) -> None:
        self.tab_dir.joinpath(name).write_text(tabular(spec, header, rows, size))

    def number(self, key: str, value) -> None:
        """A \\newcommand used in the text; keys must be letters only."""
        assert key.isalpha(), key
        self._numbers[key] = str(value)

    def write_numbers(self) -> None:
        self.tab_dir.joinpath("numbers.tex").write_text(
            "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in self._numbers.items()))


def _json_default(o):
    try:
        import numpy as np
        if isinstance(o, np.generic):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
    except ImportError:
        pass
    raise TypeError(type(o))


def provenance() -> dict:
    """Commit, host and library versions to store beside every result."""
    def git(*args):
        try:
            return subprocess.run(["git", "-c", f"safe.directory={REPO}", *args], cwd=REPO,
                                  capture_output=True, text=True, timeout=60).stdout.strip()
        except Exception:  # noqa: BLE001
            return ""
    import numpy
    import scipy
    commit, branch = git("rev-parse", "--short", "HEAD"), git("rev-parse", "--abbrev-ref", "HEAD")
    if not commit:
        # A copy staged for a cluster job by slurm/stage_repo.sh has no .git;
        # its PROVENANCE.txt records the HEAD it was staged from (and any
        # uncommitted changes, listed in that file).
        try:
            for line in open(os.path.join(REPO, "PROVENANCE.txt")):
                if line.startswith("HEAD: "):
                    commit, branch = line.split()[1][:7], "staged"
                    break
        except OSError:
            pass
    return {
        "date": datetime.datetime.now().isoformat(timespec="seconds"),
        "commit": commit,
        "branch": branch,
        "host": platform.node(), "cpu": platform.processor() or platform.machine(),
        "python": platform.python_version(), "numpy": numpy.__version__, "scipy": scipy.__version__,
        "threads": os.environ.get("OMP_NUM_THREADS", "default"),
    }


class Timer:
    def __enter__(self):
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        self.s = time.perf_counter() - self.t0


# ---------------------------------------------------------- LaTeX text
def tabular(spec: str, header, rows, size: str | None = None) -> str:
    body = "\n".join(" & ".join(str(c) for c in r) + r" \\" for r in rows)
    out = ("\\begin{tabular}{" + spec + "}\n\\hline\n" + " & ".join(header) + r" \\" + "\n\\hline\n"
           + body + "\n\\hline\n\\end{tabular}\n")
    return out if size is None else "{" + size + "\n" + out + "}\n"


def neg(s: str) -> str:
    return s.replace("-", "\\ensuremath{-}", 1) if s.startswith("-") else s


def f(x, nd=2) -> str:
    """Fixed decimals with a math minus."""
    return neg(f"{x:.{nd}f}")


def sf(x, nd=2) -> str:
    """Signed fixed decimals (always a sign)."""
    return neg(f"{x:+.{nd}f}").replace("+", "\\ensuremath{+}", 1)


def e(x, nd=1) -> str:
    """Scientific notation as $a\\times10^{b}$."""
    if x == 0:
        return "0"
    m, ex = f"{x:.{nd}e}".split("e")
    return f"${m}\\times10^{{{int(ex)}}}$"


def pf(ok: bool) -> str:
    return "\\pass" if ok else "\\fail"


def tex_escape(s: str) -> str:
    return s.replace("_", "\\_").replace("%", "\\%").replace("&", "\\&")


def observed_order(h, err):
    """Pairwise observed orders log(e_i/e_{i+1}) / log(h_i/h_{i+1})."""
    import math
    return [math.log(abs(err[i] / err[i + 1])) / math.log(h[i] / h[i + 1]) for i in range(len(h) - 1)]
