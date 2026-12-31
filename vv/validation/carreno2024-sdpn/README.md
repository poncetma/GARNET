# SP_N and SDP_N against Carreño et al. (2024) (audit item O10)

The primary artifact is [carreno2024-sdpn.pdf](carreno2024-sdpn.pdf) (30
October 2026, 21 pages). GARNET's SP_N (N = 1, 3, 5, 7) and SDP_N (N = 1, 2, 3)
solvers are compared with A. Carreño et al., "Development of a diffusive
simplified double P_N approximation to the neutron transport equation",
Ann. Nucl. Energy 207 (2024) 110675, on the paper's two problems:

- **Brantley–Larsen** (one group, three fuel bars): the paper's SP_N/SDP_N
  eigenvalues (Table 6), OpenMOC and TWODANT S16, and the OpenMOC flux traverse.
  These are deterministic references, so this part is **verification**.
- **C5G7** (OECD/NEA 2D quarter core, seven groups): the paper's eigenvalues and
  pin-power errors (Table 7), MCNP k = 1.18655, the NEA MCNP pin powers
  (`data/nea-c5g7-mcnp-pin-powers.json`) and the OpenMC flux along two assembly
  diagonals. The Monte Carlo references make this part **validation**.

The report keeps three questions apart: solution verification (distance to
GARNET's own mesh limit), code verification (mesh limit against the paper's
solution of the same equations) and the accuracy of the approximation (distance
from transport).

```bash
make PYTHON=python    # figures, tables and PDF from data/ (no recomputation)
```

Runs: `run_sweep.sh`, `run_timing.sh`, `collect_perf.sh` (cluster);
`tools/assess_carreno2024.py`. Records in `data/runs*/`, `data/timing/`,
`data/perf/`, with `PROVENANCE-*.txt` files.

`make_fields.py` (~10 min) solves the C5G7 SP3 case at s = 8 again, checks k and the pin powers
against `data/runs/c5g7-pin-SP3-marshak-s8.json`, and writes `data/fields.npz`; `make` draws
`c5g7_fields.pdf` from it without a solve.

Tests covered: `tests/validation/test_c5g7.py` (C5G7, Monte Carlo reference),
`tests/benchmarks/test_brantley_larsen_2d.py` (Brantley–Larsen),
`tests/verification/test_sdpn_derivation.py` (angular coefficients).

Index of all records: [../../README.md](../../README.md).
