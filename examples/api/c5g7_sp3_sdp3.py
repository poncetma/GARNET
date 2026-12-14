"""C5G7 2-D with SP3 and SDP3 through ``to_model()``, against MCNP.

The pin-resolved builder carves each r = 0.54 cm fuel cylinder out of its pin
cell; cells cut by the circle blend fuel and water at their exact covered area
(the volume mix), which ``to_model()`` carries into the :class:`garnet.Model`.
The outer faces are vacuum with the Marshak condition the record uses
(``solver_kwargs={"marshak_vacuum": True}``; already the SP3 default).

V&V record: vv/validation/carreno2024-sdpn (C5G7, data/runs/c5g7-pin-*-s4.json:
SP3 k = 1.18376 at 4 cells per pin, SDP3 1.18461; mesh limits 1.18256 and
1.18244, -399 and -411 pcm from MCNP k = 1.18655). SDP3 at 4 cells per pin
takes minutes on one core (record: 414 s) and about a minute on a GH200 GPU
(``device="gpu"``, 67 s); the volume-homogenized pin cells
(pin_resolved=False, data/runs/c5g7-hom-*-s1.json) take seconds.

    python examples/api/c5g7_sp3_sdp3.py [cells_per_pin] [sp3,sdp3]
"""

import sys

from garnet.benchmarks.c5g7 import K_REFERENCE_2D, build_c5g7_2d


def run(cells_per_pin=4, methods=("sp3", "sdp3"), pin_resolved=True, tol_k=1e-9,
        device="cpu"):
    core = build_c5g7_2d(cells_per_pin, pin_resolved=pin_resolved, outer_bc="vacuum").to_model()
    k = {m: core.steady(m, device=device, tol_k=tol_k, tol_source=10 * tol_k,
                        solver_kwargs={"marshak_vacuum": True}).k_eff for m in methods}
    return dict(k=k, k_mcnp=K_REFERENCE_2D,
                gap_pcm={m: (v - K_REFERENCE_2D) * 1e5 for m, v in k.items()})


if __name__ == "__main__":
    s = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    out = run(s, tuple(sys.argv[2].split(",")) if len(sys.argv) > 2 else ("sp3", "sdp3"))
    for m, k in out["k"].items():
        print(f"{m.upper()}, {s} cells per pin: k = {k:.5f}, "
              f"{out['gap_pcm'][m]:+.0f} pcm from MCNP {out['k_mcnp']}")
