# Model API examples

Short scripts that show the model API on cases with a known answer. Each one
reproduces a number of its V&V record, and
[tests/benchmarks/test_api_examples.py](../../tests/benchmarks/test_api_examples.py)
checks that it still does.

| Example | Shows | Reference | V&V record |
|---|---|---|---|
| [reflected_slab.py](reflected_slab.py) | `problem.to_model()`, `steady()` | exact eigenvalue (+0.44 pcm at 90 cells) | [reflected-slab](../../vv/verification/analytic/reflected-slab/) |
| [sp3_semianalytic.py](sp3_semianalytic.py) | `Model` by hand, `steady("sp3")` with P3 scattering | semi-analytic SP3 (+12.0 / +4.9 pcm at 50 cells) | [sp3-semianalytic](../../vv/verification/analytic/sp3-semianalytic/) |
| [hpmr_drum_worth.py](hpmr_drum_worth.py) | `hpmr_core(...)`, a drum-angle loop | the record's worth curve (polar absorber, refine 4) | [hpmr](../../vv/verification/code-to-code/hpmr/) |
| [c5g7_sp3_sdp3.py](c5g7_sp3_sdp3.py) | `build_c5g7_2d(...).to_model()` with the volume mix, `steady("sp3")`, `steady("sdp3")`, Marshak vacuum | MCNP k = 1.18655 (SP3 -279 pcm at 4 cells per pin) | [carreno2024-sdpn](../../vv/validation/carreno2024-sdpn/) (C5G7) |
| [sn_absorber_block.py](sn_absorber_block.py) | `steady("sn", transport=SN(...))` on a `Model`, against diffusion and SP3 | diffusion limit (S_N -18.6 pcm from diffusion in a thick square) | [sn-transport](../../vv/verification/analytic/sn-transport/) |
| [twigl_ramp.py](twigl_ramp.py) | `transient(..., materials_at=..., time=TimeControl(...))` | Hageman & Yasinsky: k 0.91321, ramp P 1.31 / 2.11 | [twigl-langenbuch](../../vv/verification/code-to-code/twigl-langenbuch/) |
| [anl7416_8a1.py](anl7416_8a1.py) | `Model.from_grid` (r-z), `transient(..., at=..., time=TimeControl(scheme="bdf2"))` | ANL-7416 book: k0 +44 pcm, Exhibit A power | [anl7416-8a1](../../vv/verification/code-to-code/anl7416-8a1/) |

The full TWIGL script (static k, step and ramp, any mesh) stays
[examples/twigl_benchmark.py](../twigl_benchmark.py), checked by
[tests/benchmarks/test_model_twigl.py](../../tests/benchmarks/test_model_twigl.py).
The pin-resolved C5G7 tests (4 cells per pin, ~45 s each on one core) are
marked `slow`; run them with `pytest -m slow`.
