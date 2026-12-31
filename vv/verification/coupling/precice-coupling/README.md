# Coupling through preCICE: test inventory and stored records

The primary artifact is [precice-coupling.pdf](precice-coupling.pdf).
pyprecice exists only in the cluster environments (`envs/precice`,
`envs/precice-aarch64`), so nothing is computed here: `run_cases.py` parses
the stored records into `data/records.json`.

```bash
make PYTHON=python        # tables, figure and PDF from data/
make data PYTHON=python   # re-parse the stored records
```

Sources: `results/precice-validation/` (S_N toy tests, CPU and GH200, jobs
11830821, 11831416, 498177), `results/full-suite/*/task7.xml`
(`test_coupled_precice.py`: skipped, no pyprecice), `docs/coupling.md` section 6
(archived HP-MR lockstep numbers), and `data/hpmr-20261231/`,
`data/hpmr-gh200-20261231/`: `test_coupled_precice.py` on the published HP-MR
geometry, 6/6 on merlin7 CPU cn042 (job 12803188, 104 s) and on a GH200 (job
1550759, 72 s), preCICE 3.5.0: JUnit, pytest log, provenance, participant CSV
traces, `lockstep.csv` and preCICE logs. `make_figures.py` reads both directly. The S_N preCICE tests live on branch
`time-rollback-coupling`, not on `main`.
