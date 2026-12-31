"""HP-MR heterogeneous assembly: S_N reference, form function, pin reconstruction.

The full-core HP-MR model (:mod:`garnet.benchmarks.hpmr`) homogenizes each fuel
hex into one material. That discards the flux shape INSIDE the assembly, and
equivalence factoring does not bring it back -- SPH and GET correct
assembly-integrated reaction rates, not the distribution within a region. This
example runs the pipeline that does recover it:

  1. solve the pin-resolved assembly with S_N in an infinite lattice
     (periodic rhombic unit cell) -> k_inf and the heterogeneous flux;
  2. reduce that to per-pin, per-group FORM FUNCTIONS (Kumar et al. 2026,
     Eq. 4, ``lattice_form_functions``): the lattice kappa*Sigma_f*phi over
     each fuel compact's exact footprint, divided by the same edit of the
     flat-flux homogenized assembly;
  3. solve the homogenized full core with diffusion;
  4. reconstruct pin power as  P_p = sum_g f_{p,g} kappa~Sigma_f,g Phi_{p,g}
     (Eq. 5, ``reconstruct_group_form_functions``), with Phi_{p,g} the core
     flux integrated over the pin's own footprint (``pin_footprints``,
     ``footprint_flux``), so an assembly in a flux gradient gets a tilted
     reconstruction rather than a uniform scaling.

(Before 2026-12-04 step 2 used ``hpmr_assembly.pin_powers``, now deprecated: it
counts whole cells per pin and its form function follows the cell raster.)

    python examples/hpmr_assembly_reference.py [refine] [core_refine] [drum_deg]

Everything is self-contained: the pin lattice is transcribed from the VTB
Serpent deck into ``VTB_LATTICE_MAP``, and the real 11-group ENDF/B-8 pin cross
sections are vendored in ``benchmarks/data/hpmr_pin_xs_g11.npz`` (10 KB). No
download, no external library file.

Cost: refine is cells per PIN PITCH, and the assembly solve dominates. refine=4
is a fast smoke test (~20 s); refine=8 is a usable reference (~2 min, 21 632
cells); refine=10 (~34 000 cells) needs roughly 10 GB of RAM, and refine=12 is
beyond a 11 GB machine -- size it before launching.
"""

import sys
import time

import numpy as np

from garnet import TriDiffusionEigenSolver, flux_weighted_homogenize
from garnet.backend import asnumpy
from garnet.benchmarks import hpmr_problem
from garnet.benchmarks.hpmr import hpmr_materials_builtin, HPMR_FUEL_SITES, PITCH
from garnet.benchmarks.hpmr_assembly import (R_FUEL, build_hpmr_assembly2d,
                                            lattice_form_functions,
                                            pin_materials_builtin)
from garnet.hexraster import hex_site_xy
from garnet.pin_power import (footprint_flux, pin_footprints,
                              reconstruct_group_form_functions)
from garnet.power import fission_energy_xs
from garnet.tri_sn import TriSNTransportSolver

refine = int(sys.argv[1]) if len(sys.argv) > 1 else 6
core_refine = int(sys.argv[2]) if len(sys.argv) > 2 else 6
drum_deg = float(sys.argv[3]) if len(sys.argv) > 3 else 180.0

# --- 1. heterogeneous assembly, S_N in an infinite lattice --------------------
p = build_hpmr_assembly2d(refine=refine, materials=pin_materials_builtin())
print(f"Assembly: {p.material_map.size} cells, {len(p.pin_kind)} pins "
      f"({sum(k == 'fuel' for k in p.pin_kind)} fuel, "
      f"{sum(k == 'mod' for k in p.pin_kind)} moderator, "
      f"{sum(k == 'hp' for k in p.pin_kind)} heat pipe)")
print("  achieved volume fractions: "
      + ", ".join(f"{k} {v:.4f}" for k, v in p.volume_fractions.items()))

t0 = time.perf_counter()
sn = TriSNTransportSolver(p.grid, p.materials, p.material_map,
                          mix_material=p.mix_material, mix_weight=p.mix_weight,
                          n_polar=2, n_azi=8, bc="periodic", scheme="scb")
r = sn.solve(tol_k=1e-7, tol_source=1e-6, max_outer=400)
if not r.converged:
    raise SystemExit("assembly S_N did not converge")
print(f"  S_N k_inf = {r.k_eff:.6f}  ({r.outer_iterations} outers, "
      f"{time.perf_counter() - t0:.0f} s)")

# --- 2. the flux-weighted homogenized assembly material + form functions ------
flux = asnumpy(r.flux)                 # device -> host for postprocessing
region = np.zeros(p.material_map.shape, dtype=np.int64)   # one region: the assembly
hm, _, _ = flux_weighted_homogenize(
    flux, p.materials, p.material_map, region, cell_volume=p.grid.cell_volume,
    mix_material=p.mix_material, mix_weight=p.mix_weight)
form = lattice_form_functions(p, flux, hm[0])             # (63 fuel pins, G)
kf, _ = fission_energy_xs([hm[0]])                        # (1, G)
fuel = np.array([k == "fuel" for k in p.pin_kind])
# the lattice's own pin powers (Eq. 5 with the flat homogenized flux), mean 1
flat_flux = flux.reshape(flux.shape[0], -1).mean(axis=1)
own = reconstruct_group_form_functions(form, np.zeros(len(form), dtype=np.int64), kf,
                                       flat_flux[None, :] * np.pi * R_FUEL ** 2)
own /= own.mean()
print(f"  power form function over fuel pins: {own.min():.4f} .. {own.max():.4f}")

# --- 3. homogenized full core -------------------------------------------------
mats = hpmr_materials_builtin(hm[0])
core = hpmr_problem(core_refine, drums=drum_deg, data=mats or "placeholder")
c = TriDiffusionEigenSolver(core.grid, core.materials, core.material_map,
                            active=core.active, mask_bc=core.mask_bc,
                            mix_material=core.mix_material,
                            mix_weight=core.mix_weight).solve(tol_k=1e-9,
                                                              tol_source=1e-8)
print(f"Core (drums {drum_deg:.0f} deg): k_eff = {c.k_eff:.6f}")

# --- 4. reconstruct pin power over every fuel assembly ------------------------
sites = np.array([hex_site_xy(R, C, PITCH) for R, C in HPMR_FUEL_SITES])
centres = p.pin_centres - p.pin_centres.mean(axis=0)
xy = (sites[:, None, :] + centres[fuel][None, :, :]).reshape(-1, 2)
W = pin_footprints(core.raster, xy, R_FUEL)               # exact compact footprints
phi_pin = footprint_flux(W, c.flux_numpy)                 # (30 * 63, G)
n_site = len(sites)
pw = reconstruct_group_form_functions(np.tile(form, (n_site, 1)),
                                      np.zeros(len(xy), dtype=np.int64), kf, phi_pin)
pw = pw.reshape(n_site, -1)
pw /= pw.mean()
asm = pw.mean(axis=1)
print(f"  {n_site} assemblies x {int(fuel.sum())} fuel pins = {pw.size} pins")
print(f"  pin peaking factor      = {pw.max():.4f}")
print(f"  assembly radial peaking = {asm.max():.4f} (min {asm.min():.4f})")

# How much does integrating the coarse flux per PIN buy over one value per assembly?
flat = asm[:, None] * own[None, :]
d = np.abs(pw - flat) / pw
print(f"  intra-assembly tilt vs per-assembly scaling: max {100 * d.max():.1f}%, "
      f"rms {100 * d.std():.1f}%")
