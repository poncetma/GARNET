# TWIGL 2D and Langenbuch/LMW 3D kinetics

The primary artifact is [twigl-langenbuch.pdf](twigl-langenbuch.pdf):
TWIGL static eigenvalue and step/ramp power against Hageman & Yasinsky
(mesh and time-step ladders, BE vs BDF2, Model-API path), and the Langenbuch
3D core: static k against FEMFFUSION's FE3 limit and the rod-bank transient on
20/10/5/2.5 cm cells against Smith (1979), first hand (mesh limit of the peak
1.7257 +- 0.0069; converged GARNET within -1.6 to -0.2 % of Smith's Table 6-13
reference, a Richardson-extrapolated CUBBOX trace good to ~1 %). The earlier
"unexplained 3 % gap" was against Smith's Table 6-10 QUANDRY run without the
rod-cusping adjustment (via Valavi et al. 2021), which Smith puts > 5 % off.
Specification checked against Smith's Appendix A4.5: one difference, the
top-reflector rod positions (fuel 1 rodded in Smith; reflector + rod here, as in
FEMFFUSION's input;
+15 pcm static, -0.6/-0.75 % in P at 20/30 s on 10 cm cells), see
`data/smith1979-composition-20261207.json` and the report section "Smith
(1979), first hand". Thesis: `dev-refs/Smith_1979_MIT_thesis_NuclE.pdf`
(local, not committed).

```bash
make PYTHON=python        # figures, tables and PDF from data/
make data PYTHON=python   # rerun (about 20-30 min on one CPU thread)
```

- `run_cases.py [twigl] [langenbuch]` -> `data/twigl.json`, `data/langenbuch.json`
- `run_fine_mesh.py` (GH200, `slurm/stage_and_submit_langenbuch_fine.sh`) ->
  `data/fine-mesh-20261204/lmw-r{2,4,8}-dt{0.25,0.1}.json` + `PROVENANCE.txt`;
  `make_figures.py` writes the Richardson extrapolation to `richardson.json` there
- `data/test-pin-20261204.json`: values pinned in `test_langenbuch_transient_shape`
  and the deliberate-break results
- FEMFFUSION reference: `../garnet-vs-femffusion/data/reference/langenbuch3d.json`

`make_fields.py` (~5 min, needs `garnet[viz]`) marches the 10 cm, 0.25 s Langenbuch case
again with a `garnet.FieldWriter`, checks k0 and P(t) against `data/langenbuch.json`, and
writes `data/fields.npz` and `data/fields-3d-*.png`; `make` draws `lmw_fields.pdf` and
`lmw_sections.pdf` from them without a solve or PyVista.

Tests covered: `tests/benchmarks/test_twigl_langenbuch.py`, `tests/benchmarks/test_model_twigl.py`.

Static k: compare with FEMFFUSION's FE3 limit 0.999484 (same input, corners
excised); GARNET's ladder there is not asymptotic (-9.0 / -12.4 / -4.4 pcm at
5 / 2.5 / 1.25 cm, GH200, ../garnet-vs-femffusion). Transient: Smith's Table 6-13
reference is for his specification (fissile top-reflector rod positions), an
offset of about -0.6 to -0.75 % against GARNET's default; like for like is
`build_langenbuch(top_reflector_rods="fuel")`.

**Like for like, run 2026-12-07** (GH200 jobs 645662-64, Smith's composition,
BDF2, dt 0.1 s, refine 2/4/8; `data/smith-composition-gh200-20261207/`):
Richardson limit vs Smith's Table 6-13 reference, -0.21 % (5 s), -0.43 % (10 s),
-1.38 % (20 s), -1.65 % (30 s), -1.71 % (50 s), -1.52 % (60 s); 40 s not
extrapolable (non-monotone ladder), refine 8 there -2.27 %. Before the peak the
ladder is converged to ~0.1 %; from 30 s it is not asymptotic (order 0.8 at
30 s), so the 30-40 s values carry extra uncertainty. So with the same
specification GARNET sits 1.4-1.7 % below Smith's reference after the peak,
somewhat outside the ~1 % Smith states for it. Not yet in the PDF.
k0 at refine 2/4/8: 1.0006772 / 0.9995428 / 0.9995134.
