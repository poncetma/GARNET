> **Rendered report:** [hpmr-gpu-speedup.pdf](hpmr-gpu-speedup.pdf) (`make` rebuilds it from the stored cases).

# Steady 3-D HP-MR: GH200 against one CPU core

Diffusion, SP3, SP5, SDP1, SDP2, S_N and 2D/1D on the published HP-MR geometry
(full core, 11 groups, drums in). Replaces the notebooks
`colab_cpu_gpu_benchmarks` and `colab_hpmr3d_sn_vs_diffusion`.

One case: `python run_cases.py METHOD REFINE LAYERS cpu|gpu [--dtype float32]`,
stored in `data/runs/`. `cases.txt` lists the study's cases; `run_study.sh` runs
one in a Slurm array. Times are means of three solves; repeated runs of a case go
to subfolders of `data/runs/`. `make data` is not available: the CPU cases take
up to a day each and run as cluster jobs.

`make_figures.py` stops if a case did not converge or if CPU and GPU differ in k
by more than the tolerance of the solves (1e-7) in float64.
