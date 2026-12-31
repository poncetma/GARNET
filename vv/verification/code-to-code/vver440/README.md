# VVER-440 2D: triangular-mesh diffusion against FEMFFUSION

The primary artifact is [vver440.pdf](vver440.pdf): the Chao–Shatilla
VVER-440 core on body-fitted triangles (refine 1–8), k against the converged
FEMFFUSION diffusion reference 1.003441 (FE degree 3–5 / refinement ladder of
2026-12-04 in `data/femffusion_ladder.json`; the former 1.00349 was the
unrefined FE3 run, 4.9 pcm high), assembly-power self-convergence maps, the
60-degree map symmetry and the bulk +0.1$ transient of the test suite. The
FEMFFUSION Gmsh-mesh cases run only when a FEMFFUSION checkout is found
(`tests/_femffusion.py`).

Published assembly powers (added 2026-12-07): with the ORIGINAL Chao & Shatilla
cross sections (`build_vver440(xs="chao-shatilla")`, same map) GARNET is
compared with the reference of F. Fayez's PhD thesis (UPV, riunet 10251/65353,
section 2.3.6): k = 1.00970 and the assembly powers of a 1/12 sector (Fig. 2.15,
transcribed in `garnet.benchmarks.vver440.CHAO_SHATILLA_SECTOR_POWER`). GARNET
converges at second order to the reference column (refine 16: -1.7 pcm,
0.073 % max / 0.041 % RMS); Fayez's FEM column differs from both by ~0.2 %
(possibly nuSigma_f-weighted, unchecked). FEMFFUSION's own data set (the default)
still has no published powers. `run_chao_shatilla.py` -> `data/chao_shatilla.json`
(~6 min on 3 CPU threads; refine 16 is most of it).

```bash
make PYTHON=python        # figures, tables and PDF from data/
make data PYTHON=python   # rerun (a few minutes, one thread)
```

`make_fields.py` (~1 min) solves the original data at refine 8 again, checks k and the
sector powers against `data/chao_shatilla.json`, and writes `data/fields.npz`; `make` draws
`fields.pdf` from it without a solve.

Test covered: `tests/benchmarks/test_vver440.py` (incl. `test_vver440_chao_shatilla_k_and_assembly_powers`,
~25 s, and the slow refine-16 variant).
