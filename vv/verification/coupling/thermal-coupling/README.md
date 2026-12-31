# Temperature feedback and neutronics-thermal coupling

The primary artifact is [thermal-coupling.pdf](thermal-coupling.pdf):
exact identities of the power edit, mixed-cell heat-pipe sinks and energy
balance; the HP-MR 2D coupled fixed point under Picard, relaxed Picard and
Anderson (cold and warm start); the stopping test on the 1D slab; Doppler and
expansion feedback (linearity, calibration, additivity, power edit); and
coupled transients (steady hold, zero feedback, drum withdrawal, thermal
sub-stepping).

```bash
make PYTHON=python        # figures, tables and PDF from data/
make data PYTHON=python   # rerun on CPU (about 1 min, one thread)
```

- `run_cases.py` -> `data/{feedback,steady,slab,transients,exact}.json`
- `make_figures.py` -> `figures/`, `tables/`

Tests covered: `tests/verification/test_feedback.py`,
`test_feedback_mixed_cells.py`, `test_thermal_mixed_cells.py`,
`test_coupling.py`, `test_coupling_convergence.py`, `test_power_density.py`,
`test_kappa_consistency.py`. The HP-MR cases are on the published
geometry since 2026-12-31.
