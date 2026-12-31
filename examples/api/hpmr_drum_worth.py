"""HP-MR control-drum worth curve with the model API.

``hpmr_core`` builds the heat-pipe microreactor with its 12 drums at a given
rotation, the B4C arcs volume-mixed at their exact area fraction. ``layers=20``
would make it the 3-D core, ``data="endfb8"`` (the default) use the 11-group
library instead of the two-group placeholders of the record.

V&V record: vv/verification/code-to-code/hpmr (worth curves, data/worth.json:
polar absorber at refine 4, k = 1.00179129 drums in, 1.02909981 out).
Use refine >= 12 in the drum cells for production worth curves (see
docs/model_api.md, "Refining the drum band").

    python examples/api/hpmr_drum_worth.py [refine]
"""

import sys

from garnet.benchmarks import hpmr_core


def run(refine=4, angles=(0.0, 90.0, 180.0)):
    k = {}
    for angle in angles:
        core = hpmr_core(refine, drums=angle, data="placeholder")
        k[angle] = core.steady(device="cpu", tol_k=1e-8, tol_source=1e-7).k_eff
    k_in = k[min(angles)]
    worth = {a: (1.0 / k_in - 1.0 / v) * 1e5 for a, v in k.items()}
    return dict(refine=refine, k=k, worth_pcm=worth)


if __name__ == "__main__":
    out = run(int(sys.argv[1]) if len(sys.argv) > 1 else 4, angles=range(0, 181, 30))
    for angle, k in out["k"].items():
        print(f"{angle:5.0f} deg: k = {k:.6f}, worth {out['worth_pcm'][angle]:7.0f} pcm")
