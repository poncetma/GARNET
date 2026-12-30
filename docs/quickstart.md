# Quickstart

A reflected two-group PWR quarter core: build it from materials and boxes,
solve it with diffusion and SP3, edit a material by name, and run a rod
withdrawal transient. This is [examples/quickstart.py](../examples/quickstart.py);
it runs in about 7 s on a laptop CPU (`python examples/quickstart.py --device cpu`).

```python
import numpy as np

from garnet import Kinetics, Material, Model

device = "auto"  # GPU if CuPy finds one, else CPU

# 1. Materials: two-group constants (cm, 1/cm), scattering is from -> to.
B2 = 0.8e-4  # axial buckling of the 2-D IAEA problem, applied as D * B2


def two_group(name, d, sa, nsf2, s12):
    d = np.array(d)
    return Material(name=name, diffusion=d, sigma_a=np.array(sa) + d * B2,
                    nu_sigma_f=[0.0, nsf2], sigma_s=[[0.0, s12], [0.0, 0.0]])


outer = two_group("outer fuel", [1.5, 0.4], [0.010, 0.080], 0.135, 0.02)
inner = outer.replace(name="inner fuel", sigma_a=outer.sigma_a + [0.0, 0.005])
rodded = outer.replace(name="rodded fuel", sigma_a=outer.sigma_a + [0.0, 0.050])
reflector = two_group("reflector", [2.0, 0.3], [0.0, 0.010], 0.0, 0.04)

# 2. Geometry: quarter core, 170 x 170 cm in 5 cm cells, painted box by box
#    (later boxes overwrite earlier ones). Reflective on the symmetry planes.
core = (Model(size=(170, 170), cells=(34, 34))
        .fill(reflector)
        .add_box(outer, x=(0, 130), y=(0, 110))
        .add_box(outer, x=(0, 110), y=(0, 130))
        .add_box(inner, x=(0, 90), y=(0, 90))
        .add_box(rodded, x=(0, 10), y=(0, 10))      # centre rod (a quarter of it)
        .add_box(rodded, x=(70, 90), y=(0, 10))     # rod bank on the axes
        .add_box(rodded, x=(0, 10), y=(70, 90))
        .add_box(rodded, x=(50, 70), y=(50, 70))    # diagonal rod
        .set_boundary("vacuum", x=("reflective", "vacuum"), y=("reflective", "vacuum")))

# 3. Steady state: printing the result gives k, the neutron balance and
#    per-material power. Arrays are plain NumPy.
steady = core.steady(device=device)
print(steady)
q = steady.power_density(total_power=1e6)           # W/cm3 for 1 MW in this 1 cm slice
fuel = q > 0
print(f"power peaking (5 cm cells): {q.max() / q[fuel].mean():.3f}")

# 4. Same core with SP3 transport, and the adjoint (importance) solution.
sp3 = core.steady(method="sp3", device=device)
adjoint = core.steady(adjoint=True, device=device)
print(f"diffusion k = {steady.k_eff:.6f}, SP3 k = {sp3.k_eff:.6f} "
      f"({1e5 * (sp3.k_eff - steady.k_eff):+.1f} pcm), adjoint k = {adjoint.k_eff:.6f}")

# 5. Edit by name: pull every rod (rodded fuel becomes outer fuel). The
#    geometry is shared; only the material changes.
rods_out = core.with_materials({"rodded fuel": outer.replace(name="rodded fuel")})
k_out = rods_out.steady(device=device).k_eff
worth = 1e5 * (1 / steady.k_eff - 1 / k_out)
print(f"bank worth: {worth:.0f} pcm")

# 6. Kinetics and a transient: withdraw 10 % of the bank worth over 0.5 s,
#    starting from the critical (k-scaled) steady state.
core.set_kinetics(Kinetics(velocities=[1e7, 2e5], beta=[0.0065], decay=[0.08]))
ramp = lambda t: min(t / 0.5, 1.0)


def materials_at(t):
    extra = (1 - 0.1 * ramp(t)) * (rodded.sigma_a - outer.sigma_a)
    return {"rodded fuel": rodded.replace(sigma_a=outer.sigma_a + extra)}


tr = core.transient(t_end=2.0, dt=0.02, materials_at=materials_at,
                    initial_steady=steady, device=device)
print(tr)
print(f"P(0.5 s) = {tr.power_at(0.5):.3f} P0, P(2 s) = {tr.final_power:.3f} P0")
```

Abridged output (CPU):

```text
  k_eff       : 1.037526
  status      : converged in 29 outer / 379 inner iterations, 0.04 s
  material           volume   fission
    reflector        42.9%      0.0%
    outer fuel       29.1%     53.9%
    inner fuel       24.9%     43.2%
    rodded fuel       3.1%      2.9%
power peaking (5 cm cells): 1.376
diffusion k = 1.037526, SP3 k = 1.038349 (+82.3 pcm), adjoint k = 1.037525
bank worth: 2093 pcm
  time span            : 0 -> 2 s, 100 steps (backward-euler), 4.09 s on cpu (numpy)
    trace     :    ▁▂▂▃▃▄▄▅▆▆▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇█
P(0.5 s) = 1.169 P0, P(2 s) = 1.198 P0
```

The data are the 2-D IAEA benchmark's two-group constants on a simplified
layout, so k_eff is not the benchmark value. The transient starts from the
critical state (fission source divided by k0) and withdraws 10 % of the bank
worth, about 0.3 $, over 0.5 s.

Use `Model` for Cartesian geometry, `CylindricalModel` for r-z,
`HexLattice.build()` → `TriReactor` for hexagonal or prismatic cores, and
`MeshModel` for an existing unstructured mesh (diffusion only). What each of
them runs with each method is in the
[capability tables](_generated/capabilities.md); a combination they mark
`no` raises `garnet.Unsupported`. The
[user guide](user_guide.md) walks through materials, geometry,
SPH data, moving control drums, and coupled calculations.

Next: the [user guide](user_guide.md) and the [model API reference](model_api.md).
