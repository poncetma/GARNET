"""Files to open in ParaView: a 3-D core with control drums, steady and in time.

A made-up core, not a benchmark: a graphite centre, 18 fuel assemblies in two
rings, a beryllium ring with 12 drums, and axial reflectors.

* ``steady_core.vtu``: 2D/1D transport (planar S_N, axial SP3) with the two
  drums on the +x side turned out: flux by group, power density, material,
  absorber fraction, net current and second angular moments.
* ``turning_drums.pvd``: diffusion transient in which those two drums turn in
  from 180 to 60 degrees while the two on the -x side turn out, in 3 s; 17
  times, and ``turning_drums.csv``, P(t).

Usage: python examples/paraview_example.py [folder] [cpu|gpu|auto]
About a minute on one core for each part.
"""

import sys
import time
from pathlib import Path

import garnet
from garnet import SN2D1D, FieldWriter, HexLattice, Kinetics, Material, hex_ring

PITCH, HEIGHT, POWER = 18.0, 120.0, 2.0e6              # cm, cm, W
EAST, WEST = [(1, 2), (-1, 3)], [(1, -3), (-1, -2)]     # the drums nearest the x axis
IN, OUT, TURN = 60.0, 180.0, 3.0                        # degrees, degrees, s


def material(name, d, absorption, production, down, kappa=None):
    return Material(name=name, diffusion=d, sigma_a=absorption, nu_sigma_f=production,
                    sigma_s=[[0.0, down], [0.0, 0.0]], total=[1.0 / (3.0 * x) for x in d],
                    kappa_fission=kappa)


FUEL_IN = material("fuel, inner ring", [1.30, 0.55], [0.0065, 0.060], [0.0040, 0.0870], 0.020,
                   [5.2e-14, 1.14e-12])
FUEL_OUT = material("fuel, outer ring", [1.30, 0.55], [0.0068, 0.064], [0.0044, 0.0960], 0.020,
                    [5.8e-14, 1.26e-12])
GRAPHITE = material("graphite", [1.10, 0.90], [0.0002, 0.0004], [0.0, 0.0], 0.018)
BERYLLIUM = material("beryllium", [0.75, 0.55], [0.0004, 0.0010], [0.0, 0.0], 0.020)
B4C = material("B4C", [0.70, 0.10], [0.060, 2.500], [0.0, 0.0], 0.001)
KINETICS = Kinetics(velocities=[2.0e7, 3.0e5], beta=[0.0030, 0.0040], decay=[0.03, 0.40])


def core(refine, layers, east, west=IN):
    """The core with the two drums on the +x side at ``east`` degrees, the two
    on the -x side at ``west``, the others at IN (0: absorber towards the
    centre, 180: away from it)."""
    angles = {**dict.fromkeys(EAST, east), **dict.fromkeys(WEST, west)}
    lattice = HexLattice(pitch=PITCH, refine=refine).set_ring(1, FUEL_IN).set_ring(2, FUEL_OUT)
    lattice.set_site((0, 0), GRAPHITE).set_ring(3, BERYLLIUM)
    for r, c in hex_ring(3):
        if 0 in (r, c, r + c):                          # the six corners hold no drum
            continue
        lattice.set_drum((r, c), body=BERYLLIUM, absorber=B4C, inner_radius=7.0,
                         outer_radius=8.2, arc_deg=120.0,
                         angle_deg=angles.get((r, c), IN))
    lattice.extrude(HEIGHT, layers)
    for z in ((0.0, 20.0), (HEIGHT - 20.0, HEIGHT)):
        lattice.add_axial_region(GRAPHITE, z=z, replace=[FUEL_IN, FUEL_OUT])
    return lattice.set_boundary("vacuum")


def steady(folder, device, refine=4, layers=12):
    transport = SN2D1D(axial="sp3", n_polar=2, engine="levels")
    result = core(refine, layers, OUT).steady("sn-2d1d", transport=transport, device=device,
                                              keep_solver=True)
    print(result)
    result.to_vtk(folder / "steady_core.vtu", total_power=POWER,
                  fields=["flux", "power", "material", "absorber", "angular"])
    garnet.steady_view(result).to_json(folder / "steady_core.json", total_power=POWER)


def transient(folder, device, refine=4, layers=6, dt=0.25, t_end=4.0):
    built = {}

    def state_at(t):
        """The core at time t, one object per position of the drums."""
        turned = (OUT - IN) * min(t / TURN, 1.0)
        if turned not in built:
            built.clear()
            built[turned] = core(refine, layers, OUT - turned, IN + turned).build()
        return built[turned]
    model = core(refine, layers, OUT, IN).build().set_kinetics(KINETICS)
    writer = FieldWriter(folder / "turning_drums.pvd", every=1, total_power=POWER,
                         fields=["flux", "power", "material", "absorber"])
    result = model.transient(t_end, dt, state_at=state_at, device=device, on_step=writer)
    print(result)
    garnet.transient_view(result, total_power=POWER).to_csv(folder / "turning_drums.csv")


if __name__ == "__main__":
    folder = Path(sys.argv[1] if len(sys.argv) > 1 else "paraview_example")
    device = sys.argv[2] if len(sys.argv) > 2 else "auto"
    folder.mkdir(parents=True, exist_ok=True)
    for part in (steady, transient):
        start = time.perf_counter()
        part(folder, device)
        print(f"{part.__name__}: {time.perf_counter() - start:.0f} s\n")
