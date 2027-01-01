# GARNET V&V records

This directory holds the stored evidence behind GARNET's verification and
validation: one folder per record, with its data, the scripts that made it and,
for most records, a PDF report named after the folder. This page is the index:
every record, what it compares against, its report and its tests.

```
vv/
  OPEN.md                     open investigations, review/rerun queue  <- start here for open work
  validation/                 Monte Carlo or experiment
  verification/analytic/      closed-form, semi-analytic, exact identities, self-convergence
  verification/code-to-code/  published deterministic solutions and other codes
  verification/coupling/      thermal feedback and multiphysics coupling
  studies/                    method and performance decisions (GARNET vs GARNET)
  common/                     report scaffold (garnetvv.sty, vvtools.py, report.mk)
```

- **Terminology.** A comparison with a numerical benchmark (another code, a
  published deterministic solution, a closed-form solution, or self-convergence)
  is **verification**. **Validation** means comparison with experimental data or
  with an extremely high-quality reference such as Monte Carlo.
- **Feature by feature.** [docs/verification_validation.md](../docs/verification_validation.md)
  maps each solver feature to its tests and acceptance criteria.
- **Tests.** The pytest suite has the same split: [tests/verification/](../tests/verification/)
  (exact references), [tests/benchmarks/](../tests/benchmarks/) (code-to-code and
  analytic benchmark verification) and [tests/validation/](../tests/validation/)
  (Monte Carlo or experiment). See [tests/README.md](../tests/README.md).
- **How a record is built.** Most folders follow one scaffold:
  `run_cases.py` writes `data/*.json` with provenance, `make_figures.py` writes
  figures and tables, and `make` builds the PDF from the stored data without
  rerunning anything. See [common/README.md](common/README.md).
- **Open items.** Parked investigations and the review and rerun queue are in
  [OPEN.md](OPEN.md).

Dates are the last recorded run or edition in each folder's README or report.

## Validation (experiment or Monte Carlo reference)

| Record | What it shows | Reference | Report | Tests | Status, updated |
|---|---|---|---|---|---|
| [godiva-genfoam](validation/godiva-genfoam/) | Godiva bare HEU sphere with GeN-Foam's 23-group P2 data: 1D and 3D S_N, mesh- and angle-extrapolated; the gap to k = 1 comes from the data | critical experiment (k = 1.000); GeN-Foam (code) | [PDF](validation/godiva-genfoam/godiva-genfoam.pdf) | none (reader only: [test_genfoam.py](../tests/verification/test_genfoam.py)) | current, 2026-12-30 |
| [carreno2024-sdpn](validation/carreno2024-sdpn/) (C5G7 part) | SP_N/SDP_N on the C5G7 quarter core: k, pin powers and flux traverses | Monte Carlo: MCNP k = 1.18655, NEA MCNP pin powers, OpenMC fluxes | [PDF](validation/carreno2024-sdpn/carreno2024-sdpn.pdf) | [test_c5g7.py](../tests/validation/test_c5g7.py); API example [c5g7_sp3_sdp3.py](../examples/api/c5g7_sp3_sdp3.py) | current, 2026-10-30 (PDF rebuilt 2026-12-05) |
| [takeda-2d1d-mpact](validation/takeda-2d1d-mpact/) | 2D/1D transport (planar S_N, diffusion or SP3 axially) on Takeda model 1, compared with MPACT under identical conditions; mesh-converged Δk −749 / −1258 pcm against MPACT's −736 / −1238 | Monte Carlo: Takeda–Ikeda (±60 pcm); MPACT (code) | [PDF](validation/takeda-2d1d-mpact/takeda-2d1d-mpact.pdf) | [test_tri_sn_2d1d.py](../tests/verification/test_tri_sn_2d1d.py) | current, 2026-12-07 (merged into `main`) |

## Verification: analytic, exact and self-convergence

| Record | What it shows | Reference | Report | Tests | Status, updated |
|---|---|---|---|---|---|
| [analytic-diffusion](verification/analytic/analytic-diffusion/) | Mesh ladders of every diffusion discretisation (Cartesian, SP3, r-z, tri-z, unstructured, skewed), exact invariants, conduction | analytic (closed-form eigenvalues, `cosh` slab) | [PDF](verification/analytic/analytic-diffusion/analytic-diffusion.pdf) | [test_diffusion_analytic.py](../tests/verification/test_diffusion_analytic.py), [test_sp3_analytic.py](../tests/verification/test_sp3_analytic.py), [test_conduction.py](../tests/verification/test_conduction.py), ... | current, 2026-12-04 |
| [sp3-semianalytic](verification/analytic/sp3-semianalytic/) | SP3 with P0-P3 scattering anisotropy and coupled Marshak vacuum (slab, r-z cylinder), SP1/5/7 vs slab P_N, deliberate breaks; reference module reproduces every number of Babcsány & Kis (2020) | semi-analytic (Babcsány & Kis 2020; independent slab P_N) | [PDF](verification/analytic/sp3-semianalytic/sp3-semianalytic.pdf) | [test_sp3_semianalytic.py](../tests/verification/test_sp3_semianalytic.py), [test_sdpn_derivation.py](../tests/verification/test_sdpn_derivation.py); API example [sp3_semianalytic.py](../examples/api/sp3_semianalytic.py) | current, 2026-12-07 |
| [reflected-slab](verification/analytic/reflected-slab/) | One-group reflected slab (Lamarsh Ch. 7), 9 to 1440 cells, low-level and Model API | analytic (transcendental eigenvalue, exact flux) | [PDF](verification/analytic/reflected-slab/reflected-slab.pdf) | [test_reflected_slab.py](../tests/benchmarks/test_reflected_slab.py); API example [reflected_slab.py](../examples/api/reflected_slab.py) | current, 2026-12-04 |
| [sn-transport](verification/analytic/sn-transport/) | Spherical, triangular and prism S_N: LA-13511 critical spheres, SCB order, 23 exact identities, DSA/CMFD/Krylov, S_N adjoint, hybrid drum worth | analytic (LA-13511), exact identities | [PDF](verification/analytic/sn-transport/sn-transport.pdf) | [test_sn.py](../tests/verification/test_sn.py), [test_sphere_sn.py](../tests/verification/test_sphere_sn.py), [test_tri_sn.py](../tests/verification/test_tri_sn.py), ...; API example [sn_absorber_block.py](../examples/api/sn_absorber_block.py) | current, 2026-12-04 |
| [sn-anisotropic](verification/analytic/sn-anisotropic/) | Anisotropic scattering (P_L) in the triangular S_N solver | analytic (LA-13511 cylinders and slabs); independent 1-D S_N | [PDF](verification/analytic/sn-anisotropic/sn-anisotropic.pdf) | [test_tri_sn_anisotropic.py](../tests/verification/test_tri_sn_anisotropic.py), [test_tri_sn_sood.py](../tests/verification/test_tri_sn_sood.py) | current, 2026-12-30 |
| [transient-kinetics](verification/analytic/transient-kinetics/) | Temporal order of BE/CN/BDF2-6, adaptive BDF, delayed spectra, events, space-time vs point kinetics, IQS | exact kinetics (Radau, matrix exponential), dense references | [PDF](verification/analytic/transient-kinetics/transient-kinetics.pdf) | [test_kinetics_reference.py](../tests/verification/test_kinetics_reference.py), [test_timescheme.py](../tests/verification/test_timescheme.py), ... | current, 2026-12-04 |
| [eigen-solvers](verification/analytic/eigen-solvers/) | Wielandt/Anderson outer acceleration, Krylov solvers and preconditioners, SPN/SDPN adjoints, perturbation theory, 28 operator identities | exact identities, dense transposes | [PDF](verification/analytic/eigen-solvers/eigen-solvers.pdf) | [test_wielandt.py](../tests/verification/test_wielandt.py), [test_sdpn_adjoint.py](../tests/verification/test_sdpn_adjoint.py), ... | current, 2026-12-31 |

## Verification: code-to-code reactor benchmarks

| Record | What it shows | Reference | Report | Tests | Status, updated |
|---|---|---|---|---|---|
| [biblis-iaea](verification/code-to-code/biblis-iaea/) | BIBLIS-2D and IAEA-3D mesh ladders of k and assembly/node powers | published PANIC (code); FEMFFUSION FE3 | [PDF](verification/code-to-code/biblis-iaea/biblis-iaea.pdf) | [test_biblis_iaea.py](../tests/benchmarks/test_biblis_iaea.py) | current, 2026-12-04 |
| [vver440](verification/code-to-code/vver440/) | VVER-440 on body-fitted triangles, refine 1–8; assembly powers; bulk transient | FEMFFUSION k = 1.003441; self-convergence (powers) | [PDF](verification/code-to-code/vver440/vver440.pdf) | [test_vver440.py](../tests/benchmarks/test_vver440.py) | current, 2026-12-04 |
| [twigl-langenbuch](verification/code-to-code/twigl-langenbuch/) | TWIGL step/ramp and Langenbuch/LMW 3D rod-bank transient, mesh and time-step ladders | Hageman & Yasinsky (published); FEMFFUSION; QUANDRY | [PDF](verification/code-to-code/twigl-langenbuch/twigl-langenbuch.pdf) | [test_twigl_langenbuch.py](../tests/benchmarks/test_twigl_langenbuch.py), [test_model_twigl.py](../tests/benchmarks/test_model_twigl.py); API example [twigl_ramp.py](../examples/api/twigl_ramp.py) | current, 2026-12-04 |
| [anl7416-8a1](verification/code-to-code/anl7416-8a1/) | ANL-7416 8-A1 r-z kinetics: k0, ramp worth, power trace, refine-8 transient | ANL-7416 book codes (TWODTA, TWODQD, ADEP), Exhibit A | [PDF](verification/code-to-code/anl7416-8a1/anl7416-8a1.pdf) | [test_anl7416_8a1.py](../tests/benchmarks/test_anl7416_8a1.py); API example [anl7416_8a1.py](../examples/api/anl7416_8a1.py) | current, 2026-12-04 |
| [lra2d-adaptive-bdf](verification/code-to-code/lra2d-adaptive-bdf/) | Adaptive variable-order BDF on LRA-2D with feedback: accuracy, convergence, controller histories, matched-error cost | ANL-7416 reference data; Cherezov et al. (FEMCORE) | [PDF](verification/code-to-code/lra2d-adaptive-bdf/lra2d-adaptive-bdf.pdf) | [test_lra2d.py](../tests/benchmarks/test_lra2d.py) | current, edition of 2026-12-04 |
| [c5g7-td](verification/code-to-code/c5g7-td/) | C5G7-TD exercises: static worths of all 17 cases, 10 s traces, time-step and mesh order | self-convergence; static eigenvalue worth (no stored code trace) | [PDF](verification/code-to-code/c5g7-td/c5g7-td.pdf) | [test_c5g7_td.py](../tests/benchmarks/test_c5g7_td.py) | current, 2026-12-05 |
| [carreno2024-sdpn](validation/carreno2024-sdpn/) (Brantley–Larsen part) | SP_N/SDP_N eigenvalues and flux on the Brantley–Larsen problem | Carreño et al. 2024 Table 6; OpenMOC; TWODANT S16 | [PDF](validation/carreno2024-sdpn/carreno2024-sdpn.pdf) | [test_brantley_larsen_2d.py](../tests/benchmarks/test_brantley_larsen_2d.py) | current, 2026-10-30 |
| [garnet-vs-femffusion](verification/code-to-code/garnet-vs-femffusion/) | Time to accuracy against FEMFFUSION: IAEA-3D, Langenbuch, 11-group HP-MR, +0.5 $ HP-MR transient; CPU and GH200 | FEMFFUSION (code), converged common reference | [PDF](verification/code-to-code/garnet-vs-femffusion/garnet-vs-femffusion.pdf) | [test_femffusion_equivalence.py](../tests/benchmarks/test_femffusion_equivalence.py) | current, 2026-11 (PDF rebuilt 2026-12-05) |
| [neutron-noise](verification/code-to-code/neutron-noise/) | Frequency-domain noise: transfer function from 1e-3 Hz to 10 kHz, 1D two-group FEMFFUSION case, localization on TWIGL | exact zero-power transfer function; FEMFFUSION | [PDF](verification/code-to-code/neutron-noise/neutron-noise.pdf) | [test_noise_point_kinetics.py](../tests/benchmarks/test_noise_point_kinetics.py), [test_noise_femffusion.py](../tests/benchmarks/test_noise_femffusion.py) | current, 2026-12-04 |
| [msfr-cavity-drift](verification/code-to-code/msfr-cavity-drift/) | CNRS MSFR cavity, steady state: static and circulating fuel (steps 0.2, 1.1) with diffusion, SP3 and S_N; drift reactivity -63.3/-62.9/-63.0 pcm at 200x200 against the codes' -60.7 to -63.0; beta_eff 680 -> 616.5 pcm. The velocity is a stream-function copy calibrated on steps 0.1 and 0.3, not a fluid solution | Tiberga et al. 2020 raw results (CNRS, PoliMi, PSI, TUD); Moltres | [PDF](verification/code-to-code/msfr-cavity-drift/msfr-cavity-drift.pdf) | [test_msfr_cavity.py](../tests/benchmarks/test_msfr_cavity.py), [test_precursor_drift.py](../tests/verification/test_precursor_drift.py) | current, 2026-12-11 (branch `feature/precursor-drift`) |
| [adf-equivalence](verification/code-to-code/adf-equivalence/) | Assembly discontinuity factors and reference-factor equivalence: slabs, Dall'Osso, Bernal 3D (map checked against the paper; ~200 pcm to VALKIN open), C5G7 colorsets | analytic slabs; Dall'Osso (published); fine-mesh GARNET references | [PDF](verification/code-to-code/adf-equivalence/adf-equivalence.pdf) | [test_adf_slab_reference.py](../tests/verification/test_adf_slab_reference.py), [test_cartesian_adf.py](../tests/verification/test_cartesian_adf.py), [test_colorset_adf.py](../tests/verification/test_colorset_adf.py), ... | current, 2026-12-07 (Bernal ladder on the checked map) |
| [hpmr](verification/code-to-code/hpmr/) | HP-MR microreactor: exact absorber areas, mesh ladders, drum-worth curves, symmetry, 3-D, local refinement, flux and power distributions (provisional), pin powers | behavioural (placeholder XS); GARNET pin-resolved S_N reference; self-convergence | [PDF](verification/code-to-code/hpmr/hpmr.pdf) | [test_hpmr.py](../tests/benchmarks/test_hpmr.py), [test_local_refine.py](../tests/benchmarks/test_local_refine.py), [test_hpmr_assembly_pin_power.py](../tests/verification/test_hpmr_assembly_pin_power.py), ...; API example [hpmr_drum_worth.py](../examples/api/hpmr_drum_worth.py) | current, 2026-12-31 |
| [hpmr-sph](verification/code-to-code/hpmr-sph/) | SPH equivalence: rate preservation, flux-volume vs fixed-k, gauge, HP-MR SPH against SP3/SDP1/SDP2, SPH-DF tables in drum angle | GARNET transport references (SP3, SDP_N, S_N) | [PDF](verification/code-to-code/hpmr-sph/hpmr-sph.pdf) | [test_hpmr_sph.py](../tests/benchmarks/test_hpmr_sph.py), [test_sph.py](../tests/verification/test_sph.py), ... | current, 2026-12-31 |

## Verification: coupling and multiphysics

| Record | What it shows | Reference | Report | Tests | Status, updated |
|---|---|---|---|---|---|
| [thermal-coupling](verification/coupling/thermal-coupling/) | Power edit, mixed-cell heat-pipe sinks, energy balance, HP-MR coupled fixed point (Picard, Anderson), Doppler/expansion feedback, coupled transients | exact identities and energy balance; self-convergence | [PDF](verification/coupling/thermal-coupling/thermal-coupling.pdf) | [test_feedback.py](../tests/verification/test_feedback.py), [test_coupling.py](../tests/verification/test_coupling.py), ... | current, 2026-12-31 (published HP-MR geometry) |
| [precice-coupling](verification/coupling/precice-coupling/) | preCICE coupling against the internal driver: identity mapping, lockstep iterates, shared fixed point (stored cluster records only) | internal `CoupledSolver` (code) | [PDF](verification/coupling/precice-coupling/precice-coupling.pdf) | [test_coupled_precice.py](../tests/benchmarks/test_coupled_precice.py) | current, 2026-12-31 (published HP-MR geometry; 6/6 on CPU and on GH200) |

## Numerical methods and performance studies

These records support decisions about solvers, time stepping and hardware. Their
accuracy checks are self-convergence or comparisons between GARNET methods.

| Record | What it shows | Reference | Report | Tests | Status, updated |
|---|---|---|---|---|---|
| [adaptive-bdf-error-norm](studies/adaptive-bdf-error-norm/) | Concatenated vs blockwise adaptive-BDF error norm (audit O11) | self-convergence | [PDF](studies/adaptive-bdf-error-norm/adaptive-bdf-error-norm.pdf) | [test_kinetics_reference.py](../tests/verification/test_kinetics_reference.py) | current, 2026-10-29 |
| [adaptive-bdf-order-selection](studies/adaptive-bdf-order-selection/) | Automatic BDF order selection (audit O15) | exact ramp reference; best fixed order | [PDF](studies/adaptive-bdf-order-selection/adaptive-bdf-order-selection.pdf) | [test_kinetics_reference.py](../tests/verification/test_kinetics_reference.py) | current, 2026-11-02 |
| [transient-step-convergence](studies/transient-step-convergence/) | Fixed-point transient-step fixes (audit O12/O13), BiCGStab excursion, Anderson history policy | monolithic reference; self-convergence | [PDF](studies/transient-step-convergence/transient-step-convergence.pdf) | [test_transient_step_tolerance.py](../tests/verification/test_transient_step_tolerance.py), [test_transient_tri_sn_levels.py](../tests/verification/test_transient_tri_sn_levels.py) | current, 2026-12-05 |
| [transient-sdpn-inner-solver](studies/transient-sdpn-inner-solver/) | BiCGStab vs GMRES as the transient SDP_N inner solver (audit O7) | GMRES reference runs | [PDF](studies/transient-sdpn-inner-solver/transient-sdpn-inner-solver.pdf) | [test_sdpn_symmetric.py](../tests/verification/test_sdpn_symmetric.py) | pre-O13 record (2026-10-29), rechecked 2026-12-04; post-fix evidence in transient-step-convergence |
| [transient-acceleration](studies/transient-acceleration/) | Index of transient optimization steps 01–10a (accepted and rejected), HP-MR adaptive-BDF speedup | self-convergence; matched error | [PDF](studies/transient-acceleration/transient-acceleration.pdf) | — | current, 2026-12-31 |
| [transient-numerics-assessment](studies/transient-numerics-assessment/) | Standard-library probes (point-kinetics BE vs lagged FTM, error-norm units, cost model); does not run GARNET | analytic probes | [PDF](studies/transient-numerics-assessment/transient-numerics-assessment.pdf) | — | rendered 2026-12-04 |
| [exponential-prototype](studies/exponential-prototype/) | Shared-frequency exponential (FTM) diffusion prototype | BE and adaptive BDF (self) | [PDF](studies/exponential-prototype/exponential-prototype.pdf) | — | decision record, 2026-10-25: kept as experimental, not promoted |
| [exponential-second-order](studies/exponential-second-order/) | Second-order exponential neutrons (FTM2), development checkpoints 1–8 | independent kinetics references; self-convergence | [PDF](studies/exponential-second-order/exponential-second-order.pdf) | [test_exponential_theta.py](../tests/verification/test_exponential_theta.py), [test_exponential_transient.py](../tests/verification/test_exponential_transient.py), ... | experimental; checkpoints 2026-10-25 to 10-28, rendered 2026-12-04 |
| [hpmr-iqs-gh200](studies/hpmr-iqs-gh200/) | Guarded adaptive IQS for HP-MR coupled transients on GH200 | full diffusion at half time step | [PDF](studies/hpmr-iqs-gh200/hpmr-iqs-gh200.pdf) | [test_quasistatic.py](../tests/verification/test_quasistatic.py) | current, published geometry 2026-12-31 |
| [hpmr-quasistatic-cpu](studies/hpmr-quasistatic-cpu/) | 2D HP-MR quasi-static methods vs full diffusion on CPU | full diffusion | [PDF](studies/hpmr-quasistatic-cpu/hpmr-quasistatic-cpu.pdf) | [test_quasistatic.py](../tests/verification/test_quasistatic.py) | current, 2026-12-31 |
| [lra2d-bdf-cpu](studies/lra2d-bdf-cpu/) | LRA-2D coupled BDF run on CPU: peaks, temperatures, work counts | Cherezov et al. (published) | [PDF](studies/lra2d-bdf-cpu/lra2d-bdf-cpu.pdf) | [test_lra2d.py](../tests/benchmarks/test_lra2d.py) | current, rerun 2026-12-04 |
| [hpmr-gpu-speedup](studies/hpmr-gpu-speedup/) | Steady 3-D HP-MR, GH200 against one CPU core: diffusion, SP3, SP5, SDP1, SDP2, S_N and 2D/1D; single precision; axial limit in air | CPU runs (same k); 3-D S_N | [PDF](studies/hpmr-gpu-speedup/hpmr-gpu-speedup.pdf) | [test_axial_diffusion_limit.py](../tests/verification/test_axial_diffusion_limit.py), [test_axial_limit_moment_methods.py](../tests/verification/test_axial_limit_moment_methods.py) | current, 2027-01 |
| [hpmr-central-channel](studies/hpmr-central-channel/) | The empty central channel of the 3-D HP-MR in diffusion: meshed air against free flight between its walls; S_N albedo | 3-D S_N on the same mesh; published k and worth | [PDF](studies/hpmr-central-channel/hpmr-central-channel.pdf) | [test_cavity.py](../tests/verification/test_cavity.py) | current, 2027-01 |
| [gpu-paths-gh200](studies/gpu-paths-gh200/) | GPU-only code paths (fused SDP_N blocks, device solves, CUDA graphs) on GH200 (audit O4) | CPU counterparts | [PDF](studies/gpu-paths-gh200/gpu-paths-gh200.pdf) | [test_gpu_paths.py](../tests/verification/test_gpu_paths.py) | current, 2026-10-29 |
| [adf-gh200](studies/adf-gh200/) | GH200 ADF campaign (planned); holds the CPU colorset baselines used by adf-equivalence | — | none | [test_cartesian_adf.py](../tests/verification/test_cartesian_adf.py) | prepared, not yet run (2026-12-04) |
| [neumann-precond-gpu](studies/neumann-precond-gpu/) | Neumann polynomial preconditioner, degrees 0–3, on GPU | Jacobi PCG | README (no PDF) | [test_preconditioner.py](../tests/verification/test_preconditioner.py) | current, GH200 2026-12-07 (degree 3: 1.21-1.31x at matched accuracy) |
| [api-overhead](studies/api-overhead/) | Model API vs the raw solver call: wall time, solver inputs, iterations (plan PP); GH200 and exclusive x86 | raw solver call (bit-identical k and flux) | README (no PDF) | [test_result_report_lazy.py](../tests/verification/test_result_report_lazy.py), [test_hex_lattice_build_cache.py](../tests/verification/test_hex_lattice_build_cache.py) | current, 2026-12-08 (within ±1.3 % on GH200; cold HexLattice pays the build) |

## Known gaps

- **No GPU numbers yet** for adf-gh200 (prepared, not run).
- **Local PDF builds have no clickable links.** The local TeX Live lacks
  `etoolbox.sty`, so hyperref is skipped (the reports load it only where
  `etoolbox.sty` exists). For the same reason `garnetvv.sty` never loads hyperref.
- **sn-anisotropic** needs pandoc and a fuller TeX (see its Makefile), so it
  is not rebuilt locally.
- **Open or missing references:** the Bernal 3D core sits ~200 pcm from VALKIN
  with the map checked against the paper (open; see adf-equivalence);
  C5G7-TD has no stored reference trace; the HP-MR cross sections are
  placeholders, so hpmr and hpmr-sph check behaviour and consistency, not physics.
- **Open investigations** (SPH-DF tables in drum angle, the SP3 noise phase
  floor) and everything else under review are in [OPEN.md](OPEN.md).
