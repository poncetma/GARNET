# BIBLIS-2D and IAEA-3D diffusion benchmarks

The primary artifact is [biblis-iaea.pdf](biblis-iaea.pdf): mesh
ladders of k and assembly/node powers. BIBLIS (published cross sections, the
default since 2026-12-04) k against the published 1.02511 and assembly powers
against the published PANIC map (Cherezov et al., Ann. Nucl. Energy 206 (2024)
110575, Fig. 2), plus FEMFFUSION's material-1 Sigma_a2 (`xs="femffusion"`)
against FEMFFUSION's FE3 limit 1.025258; IAEA-3D k and node powers against the FEMFFUSION FE3
reference of `../garnet-vs-femffusion/data/reference/iaea3d.json`, with the
fine meshes (r = 6..28) taken from that study's stored GH200 records.

IAEA-3D layout (2026-12-16, code review of 2026-12-15): `build_iaea` now puts
the top-reflector rod of row 4 at (4, 12), above the rod, where FEMFFUSION's
`examples/3D_IAEA` (and GARNET before) had it at (4, 11), above unrodded fuel;
every plane is then symmetric under the square's eight symmetries. The basis
is that internal consistency of the transcribed maps, not a reading of the
benchmark book (ANL-7416 Suppl. 2): the book is a scan that could not be read
here, and the repository holds no transcription of its rod figure or of its
reference assembly power map. `build_iaea(layout="femffusion")` restores
FEMFFUSION's map; the FE3 reference and the stored GH200 records are for that
layout, so the report's like-with-like rows use it, and a second table gives
the default layout's k against the published benchmark value 1.02903
(ANL-7416 Suppl. 2, problem 11-A2) and its shift from FEMFFUSION's layout:
+0.007 to +0.019 pcm in k, up to 7 % in the top core node under (4, 11).

```bash
make PYTHON=python        # figures, tables and PDF from data/ and the stored GH200 records
make data PYTHON=python   # rerun BIBLIS (r <= 32) and IAEA (r <= 4, both layouts) on CPU, a few minutes
# one family only: OMP_NUM_THREADS=1 PYTHONPATH=../../../.. python run_cases.py biblis   (~1 min)
```

`make_fields.py` (~1 min, needs `garnet[viz]`) solves the IAEA r = 4 case again, checks k and
the node powers against `data/iaea.json`, and writes `data/fields.npz` and
`data/fields-3d.png`; `make` draws `iaea_fields.pdf` from them without a solve or PyVista.

Test covered: `tests/benchmarks/test_biblis_iaea.py`.
