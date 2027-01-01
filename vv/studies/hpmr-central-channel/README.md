> **Rendered report:** [hpmr-central-channel.pdf](hpmr-central-channel.pdf) (`make` rebuilds it from the stored results).

# The empty central channel of the HP-MR in diffusion

The central hexagon of the published HP-MR is empty. Diffusion meshes it as air with a limited
diffusion coefficient (`central="air"`) or leaves it out and lets its walls exchange neutrons by free flight (the default since January 2027, also in SP_N and SDP_N):
`hpmr_core(..., central="streaming")`, `model.set_cavity(...)`, `garnet/cavity.py`. This study compares
both with 3-D S_N on the same mesh, in accuracy and speed, and shows why a local albedo from S_N does
not do.

| File | Content |
|---|---|
| `data/steady.json` | steady solves: k, times, iterations, assembly and axial powers |
| `data/currents.json` | S_N currents on the channel's surface by group and layer |
| `data/moments.json` | SP_N and SDP_N, air and free flight |
| `data/transients.json`, `data/arc.json` | transients; the core meshed along its drums |

There is no `make data`: the runs are GPU jobs (31 December 2026, 1 January 2027).
