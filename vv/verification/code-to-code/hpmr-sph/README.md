# SPH equivalence: formulation checks and HP-MR

The primary artifact is [hpmr-sph.pdf](hpmr-sph.pdf) (4 pages):
reaction-rate preservation, flux-volume vs fixed-k SPH on reflective and
vacuum colorsets (including the no-solution case), the D*mu gauge, SPH
kinetics, SPH of the HP-MR against SP3/SDP1/SDP2 references (polar absorber;
refine 4 with all three, SP3 at 6/8/12; drums in and out), SPH-DF on the pin-resolved HP-MR, and the tabulated
SPH-DF table in drum angle with its transient.

```bash
make PYTHON=python                 # figures, tables and PDF from data/
make data PYTHON=python            # rerun (~15 min, one thread)
python run_cases.py hpmr           # or a subset: formulation hpmr sphdf table snhom
```

`snhom` (tri-S_N assembly homogenization, test_hpmr_sn_homogenization.py) was
run on 2026-12-30 (refine 4, CPU, 32 s): k_inf = 1.20557; quoted in the PDF's key results.

Tests covered: `tests/verification/test_sph.py`, `test_sph_df.py`,
`test_sphdf_table.py`, `tests/benchmarks/test_hpmr_sph.py`,
`test_hpmr_sph_reference_families.py`. The SPH audit and its GH200 evidence:
`docs/qa/sph_audit_2026-11-13.md`, `docs/qa/sph_audit_evidence/`.
