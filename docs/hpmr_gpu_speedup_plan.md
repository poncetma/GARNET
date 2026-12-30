# Plan: HP-MR on GPU and CPU, report on the published geometry

Status 2026-12-30: approved with the maintainer's changes, started.

Replaces `notebooks/colab_cpu_gpu_benchmarks.ipynb` (3-D HP-MR diffusion, two
groups, T4) and `notebooks/colab_hpmr3d_sn_vs_diffusion.ipynb`. Neither has
stored results. Both are deleted when the report is in.

## Scope

- Steady-state eigenvalue solves of the 3-D HP-MR only: no other reactors, no
  transients.
- One fixed drum position, drums in (0 degrees, the builder's default). No
  drum rotation, so no drum worth.
- Published geometry, 11 groups (ENDF/B-VIII), drums at their exact area.
- Methods: diffusion, SP3, SP5, SDP1, SDP2, S_N (corner SCB, 2 x 12 angles per
  hemisphere), and 2D/1D with S_N in the planes and nodal SP3 along the axis.
- Every method takes the same homogenized cross sections (isotropic
  scattering corrected for out-scatter), so that their differences are those
  of the angular approximation.
- The five moment methods run with a Wielandt shift of 0.05 on both devices.
  The default power iteration converges slowly on the thermal upscatter: at
  refine 2 it is still at 1e-5 in k after 61 outers, against 9 to converge.

## Meshes

- Refine 4, 8, 12, 16 (5,280 to 84,480 prisms per layer), with the layers
  refined alongside (20 to 80).
- The finest mesh of each method is the largest whose CPU run takes no more
  than one day on the cluster. It is chosen from the pilot's timings.
- float32 on the finest mesh of each method, next to float64. A method that
  does not support float32 is listed as such: today S_N and 2D/1D.

## Measurements

- One GH200 against one CPU core (GARNET's CPU path is single-threaded): same
  mesh, tolerances and iteration scheme.
- Each row: k, difference from the reference, outer and inner iterations,
  solve time, memory, speed-up. Best of three; single solves for long cases,
  marked.
- CPU and GPU must agree in k to 2e-8 in float64, else the row does not count.
  For float32 the difference from float64 is reported.
- Accuracy: k against Griffin and Serpent (ANL/NEAMS-24/3, drums in) and
  against the method's own finest mesh.

## Record: `vv/studies/hpmr-gpu-speedup/`

`run_cases.py`, `data/*.json`, `make_figures.py`, `report.tex`, `Makefile`,
README and the LaTeX PDF, as in the other records. Figures: solve time and
speed-up against unknowns, time per iteration, k error against solve time.

## Steps

1. Commit the HP-MR geometry change, once its checks are clean.
2. Write the scripts, test at refine 4, break the k agreement check on purpose.
3. Pilot: refine 4 and 8, every method, both devices.
4. Full set: GPU on gh-hourly where a case fits in 30 minutes, CPU on daily.
5. Report, PDF, V&V index.
6. Delete the two notebooks; link `docs/verification_validation.md` to the report.
