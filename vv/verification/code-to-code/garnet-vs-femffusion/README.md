# GARNET versus FEMFFUSION: time to accuracy

The primary artifact is [garnet-vs-femffusion.pdf](garnet-vs-femffusion.pdf)
(November 2026, the published HP-MR added in January 2027). It times GARNET against FEMFFUSION on the same
multigroup diffusion problems, solved to the same accuracy: IAEA-3D, the 3-D
Langenbuch core at t = 0, the 11-group hex-homogenized HP-MR, and a +0.5 $
insertion in the HP-MR. Both codes run on one core of an AMD EPYC 7742 node;
GARNET also runs on one GH200 GPU. Every run is scored against a common
converged reference (`data/reference/`). For each accuracy target the cheapest
run that meets it is compared.

This is code-to-code verification and a performance comparison. The converged
FEMFFUSION references in `data/reference/` are also used by
[biblis-iaea](../biblis-iaea/) and [twigl-langenbuch](../twigl-langenbuch/).

```bash
make PYTHON=python    # figures, tables and PDF from data/ (no recomputation)
```

The HP-MR of this report is the core until 30 December 2026, with the cross sections
until 16 December: repeat its runs with `--geometry former --data library`. The
defaults since, `--geometry published --data prepared`, pose the published core (air in
the centre and around the drums) to both codes; the section "The published HP-MR" has
its results (31 December 2026, `data/published/`).

Runs: `tools/export_femffusion.py`, `tools/run_femffusion.py`,
`tools/assess_garnet_vs_femffusion.py`; records with provenance in
`data/perf/<job>/PROVENANCE.txt`. See the report's Reproduction appendix.

Tests covered: `tests/benchmarks/test_femffusion_equivalence.py` (the GARNET
builders pose FEMFFUSION's own inputs), `tests/benchmarks/test_hpmr.py`.

Index of all records: [../../../README.md](../../../README.md).
