"""The CNRS molten-salt fast reactor (MSFR) cavity benchmark, steady state:
static fuel (step 0.2) and circulating fuel (step 1.1).

Tiberga, De Oliveira, Cervi, Blanco, Lorenzi, Aufiero, Lathouwers, Rubiolo,
"Results from a multi-physics numerical benchmark for codes dedicated to
molten salt fast reactors", Ann. Nucl. Energy 142 (2020) 107428 (CC BY 4.0);
raw results: Zenodo, doi:10.5281/zenodo.3588365 (CC BY 4.0).

A 2 m x 2 m cavity of LiF-BeF2-UF4 at 900 K, bare (vacuum on every wall),
six energy groups and eight precursor families (Appendix A). In step 1.1 the
precursors are carried by the steady lid-driven flow of step 0.1 (lid at
y = 2 m moving at 0.5 m/s in +x, kinematic viscosity 0.025 m^2/s, Re = 40);
precursor diffusion is negligible (Schmidt number 2e8). The 2-D benchmark is
normalized to 1 GW per metre of depth.

**The velocity field is not computed here** (GARNET has no fluid solver). It
is a stream-function copy, :class:`CavityFlow`, divergence-free and
impermeable at the walls by construction:

    psi = U L [ w(x/L) h(y/L) + sum_kl a_kl B_k(x/L) B_l(y/L) ]

a lid layer (u = U on the lid, no slip on the other walls) plus a series that
vanishes with its slope on every wall. The coefficients (stored in
``data/msfr_cavity_flow.json``) were calibrated by nonlinear least squares on
every published observable of the flow alone, with a smoothness penalty:
the velocity centerlines of step 0.1, and the temperature centerlines of step
0.3. Step 0.3 has no conduction (Prandtl 3e5), so its energy equation is a
precursor family for GARNET's drift operator (decay gamma / rho c_p). The
drift reactivity of step 1.1 is not used: it is a prediction. Report:
vv/verification/code-to-code/msfr-cavity-drift.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from numpy.polynomial import legendre

from ..grid import Grid
from ..materials import Kinetics, Material
from ..stencil import BC_REFLECTIVE, BC_VACUUM

DATA = Path(__file__).parent / "data"
SIZE = 200.0                    # cm, the cavity side
LID_SPEED = 50.0                # cm/s
POWER_PER_METRE = 1e9           # W per metre of depth
ENERGY_PER_FISSION = 3.240722e-11     # J (Table A.22)
RHO_CP = 6.15e6                 # J m^-3 K^-1 (Table 2)
GAMMA = 1e6                     # W m^-3 K^-1, step 0.3's heat-sink coefficient
T_EXT = 900.0                   # K

# ---- Appendix A, 900 K: groups 1 (fast) .. 6 ---------------------------------
SIGMA_T = np.array([1.65512e-1, 2.17253e-1, 3.18009e-1, 2.42093e-1, 2.50351e-1,
                    2.72159e-1])                                      # Table A.16
SIGMA_F = np.array([1.11309e-3, 1.08682e-3, 1.52219e-3, 2.58190e-3, 5.36326e-3,
                    1.44917e-2])                                      # Table A.16
NU = np.array([2.85517, 2.54532, 2.43328, 2.43127, 2.43330, 2.43330])  # Table A.22
SIGMA_S0 = np.array([                                    # [from, to], Table A.17
    [1.08476e-1, 5.23316e-2, 4.01805e-3, 1.09869e-4, 2.53290e-5, 3.78334e-6],
    [0.0, 1.83666e-1, 3.19138e-2, 2.34218e-5, 2.25259e-6, 2.00405e-7],
    [0.0, 0.0, 2.98293e-1, 1.63470e-2, 1.70575e-5, 1.24625e-6],
    [0.0, 0.0, 0.0, 2.17472e-1, 1.90243e-2, 1.36858e-8],   # Moltres' SP0 file: 2.17472e-2*
    [0.0, 0.0, 0.0, 0.0, 2.27173e-1, 1.05885e-2],
    [0.0, 0.0, 0.0, 0.0, 0.0, 2.37826e-1]])
# *harmless in Moltres, which takes the removal from its REMXS file (0.024621 =
#  Sigma_t - 2.17472e-1); fatal here, where absorption is total - scattering (k 0.34)
DIFFUSION = np.array([2.80064, 1.84021, 1.13110, 1.44786, 1.39750, 1.28252])  # A.21
INVERSE_SPEED = np.array([4.00367e-10, 7.39846e-10, 2.61748e-9, 6.69270e-9,
                          1.55845e-8, 4.24462e-8])                    # s/cm, A.21
CHI_PROMPT = np.array([3.53812e-1, 5.23642e-1, 1.21033e-1, 1.35457e-3, 1.51226e-4,
                       7.37236e-6])                                   # Table A.22
CHI_DELAYED = np.array([4.30325e-3, 3.87734e-1, 5.81848e-1, 2.27947e-2, 2.89130e-3,
                        4.28935e-4])                                  # Table A.22
DECAY = np.array([1.24667e-2, 2.82917e-2, 4.25244e-2, 1.33042e-1, 2.92467e-1,
                  6.66488e-1, 1.63478, 3.55460])                      # Table A.23
BETA = np.array([2.33102e-4, 1.03262e-3, 6.81878e-4, 1.37726e-3, 2.14493e-3,
                 6.40917e-4, 6.05805e-4, 1.66016e-4])                 # Table A.23

#: reference results (Tables 7 and 10): reactivity of step 0.2 and its change
#: in step 1.1, pcm; Moltres from Park & Huff (Ann. Nucl. Energy 2022)
REFERENCE_REACTIVITY = {
    "CNRS-SP1": (411.3, -62.5), "CNRS-SP3": (353.7, -62.6), "PoliMi": (421.2, -62.0),
    "PSI": (411.7, -63.0), "TUD-S2": (482.6, -62.0), "TUD-S6": (578.1, -60.7)}
MOLTRES_REACTIVITY = (465.6, -62.7)
#: the columns of the raw profiles: the velocity (CFD) codes, the others
FLOW_CODES = ("CNRS", "PoliMi", "PSI", "TUD")
CODES = ("CNRS-SP1", "CNRS-SP3", "PoliMi", "PSI", "TUD-S2", "TUD-S6")
BC = ((BC_VACUUM, BC_VACUUM), (BC_VACUUM, BC_VACUUM), (BC_REFLECTIVE, BC_REFLECTIVE))


def material() -> Material:
    """The fuel salt at 900 K. Absorption is total minus all scattering out of
    the group (self-scatter included), the total fission spectrum
    (1 - beta) chi_p + beta chi_d. No ``total`` is given: SP3 and S_N use the
    transport cross section 1/(3D) of the P1-corrected D with isotropic
    scattering (removal preserved)."""
    beta = BETA.sum()
    chi = (1.0 - beta) * CHI_PROMPT + beta * CHI_DELAYED
    return Material(name="salt", diffusion=DIFFUSION, sigma_a=SIGMA_T - SIGMA_S0.sum(axis=1),
                    nu_sigma_f=NU * SIGMA_F, sigma_s=SIGMA_S0, chi=chi / chi.sum())


def kinetics() -> Kinetics:
    return Kinetics(velocities=1.0 / INVERSE_SPEED, beta=BETA, decay=DECAY,
                    chi_delayed=CHI_DELAYED)


def grid(cells: int) -> Grid:
    """The cavity on cells x cells (z: one cell, reflected)."""
    return Grid((int(cells), int(cells), 1), (SIZE, SIZE, 1.0))


# ---- the velocity copy -----------------------------------------------------------
def _w(xi, d=0, m=10):
    a = 1.0 - 2.0 * xi
    p = 1.0 - a ** (2 * m)
    return p * p if d == 0 else 2.0 * p * (4 * m * a ** (2 * m - 1))


def _h(eta, p, d=0):
    return eta**p * (eta - 1.0) if d == 0 else (p + 1) * eta**p - p * eta ** (p - 1)


def _B(k, s, d=0):
    c = np.zeros(k + 1)
    c[k] = 1.0
    P = legendre.legval(2 * s - 1, c)
    q = s**2 * (1 - s) ** 2
    if d == 0:
        return q * P
    dP = 2.0 * legendre.legval(2 * s - 1, legendre.legder(c))
    return (2 * s * (1 - s) ** 2 - 2 * s**2 * (1 - s)) * P + q * dP


class CavityFlow:
    """The stream-function copy of the step 0.1 flow (cm, cm/s); see the
    module docstring. ``coefficients``: (K, K) array of a_kl; ``lid_power``:
    p of the lid layer h = eta^p (eta - 1)."""

    def __init__(self, coefficients, lid_power: int = 16):
        self.a = np.asarray(coefficients, dtype=float)
        self.K = self.a.shape[0]
        self.p = int(lid_power)

    @classmethod
    def calibrated(cls) -> "CavityFlow":
        """The copy calibrated on steps 0.1 and 0.3 (data/msfr_cavity_flow.json)."""
        record = json.loads((DATA / "msfr_cavity_flow.json").read_text())
        return cls(np.reshape(record["a"], (record["K"], record["K"])), record["p"])

    @classmethod
    def fitted_to_centerlines(cls, K: int = 10, lid_power: int = 16) -> "CavityFlow":
        """A copy fitted to the step 0.1 velocity centerlines alone (linear
        least squares): it matches them to 0.02 % but not the flow under the
        lid, and misses the drift reactivity by 20 % (the report shows why)."""
        flow = cls(np.zeros((K, K)), lid_power)
        rows, rhs = [], []
        for line, (s, ux, uy) in reference_velocity().items():
            x, y = (s, np.full_like(s, SIZE / 2)) if line == "AA" else (np.full_like(s, SIZE / 2), s)
            Bu, Bv, lu, lv = flow._basis(x / SIZE, y / SIZE)
            rows += [Bu, Bv]
            rhs += [ux / LID_SPEED - lu, uy / LID_SPEED - lv]
        A, b = np.vstack(rows), np.concatenate(rhs)
        flow.a = np.linalg.solve(A.T @ A + 1e-8 * np.eye(A.shape[1]), A.T @ b).reshape(K, K)
        return flow

    def psi(self, x, y):
        xi, eta = np.asarray(x) / SIZE, np.asarray(y) / SIZE
        out = _w(xi) * _h(eta, self.p)
        for k in range(self.K):
            for l in range(self.K):
                if self.a[k, l]:
                    out = out + self.a[k, l] * _B(k, xi) * _B(l, eta)
        return LID_SPEED * SIZE * out

    def _basis(self, xi, eta):
        cols_u, cols_v = [], []
        for k in range(self.K):
            for l in range(self.K):
                cols_u.append(_B(k, xi) * _B(l, eta, 1))
                cols_v.append(-_B(k, xi, 1) * _B(l, eta))
        return (np.array(cols_u).T, np.array(cols_v).T,
                _w(xi) * _h(eta, self.p, 1), -_w(xi, 1) * _h(eta, self.p))

    def velocity(self, x, y):
        xi = np.atleast_1d(np.asarray(x, float)) / SIZE
        eta = np.atleast_1d(np.asarray(y, float)) / SIZE
        Bu, Bv, lu, lv = self._basis(xi, eta)
        return LID_SPEED * (lu + Bu @ self.a.ravel()), LID_SPEED * (lv + Bv @ self.a.ravel())

    def face_velocity(self, g: Grid):
        """(ux, uy, uz) on the faces of the cavity grid: differences of psi at
        the cell corners per face length (discretely divergence-free)."""
        nx, ny, nz = g.shape
        dx, dy, _ = g.spacing
        P = self.psi((np.arange(nx + 1) * dx)[:, None], (np.arange(ny + 1) * dy)[None, :])
        P[0, :] = P[-1, :] = P[:, 0] = P[:, -1] = 0.0
        ux = ((P[:, 1:] - P[:, :-1]) / dy)[:, :, None] * np.ones((1, 1, nz))
        uy = (-(P[1:, :] - P[:-1, :]) / dx)[:, :, None] * np.ones((1, 1, nz))
        return ux, uy, np.zeros((nx, ny, nz + 1))

    def precursor_flow(self, g: Grid):
        from ..precursor_drift import PrecursorFlow
        return PrecursorFlow(g, face_velocity=self.face_velocity(g))   # closed cavity


# ---- the published profiles --------------------------------------------------------
def reference_profiles() -> dict:
    """The raw 201-point centerline results (Zenodo 10.5281/zenodo.3588365),
    s in cm and the observables in the paper's units (velocity: cm/s):
    ``{name: (s, values (201, codes))}`` for ux_AA, ux_BB, uy_AA, uy_BB
    (FLOW_CODES), fiss_dens_AA, T_AA, T_BB, DNP_AA, DNP_BB (CODES)."""
    raw = np.load(DATA / "msfr_cavity_reference.npz")
    out = {}
    for name in raw.files:
        table = raw[name]
        scale = 100.0 if name.startswith("u") else 1.0
        out[name] = (100.0 * table[:, 0], scale * table[:, 1:])
    return out


def reference_velocity() -> dict:
    """The participants' mean velocity centerlines: {line: (s, ux, uy)}, cm and cm/s."""
    p = reference_profiles()
    return {line: (p[f"ux_{line}"][0], p[f"ux_{line}"][1].mean(axis=1),
                   p[f"uy_{line}"][1].mean(axis=1)) for line in ("AA", "BB")}


def centerline(field, line: str):
    """A cell field (n, n) at the 201 reference points along AA' (y = 1 m) or
    BB' (x = 1 m): linear between cell centres, extrapolated to the walls."""
    field = np.asarray(field)
    n = field.shape[0]
    h = SIZE / n
    mid = (field[:, n // 2 - 1:n // 2 + 1].mean(axis=1) if line == "AA"
           else field[n // 2 - 1:n // 2 + 1, :].mean(axis=0))
    c = (np.arange(n) + 0.5) * h
    s = np.linspace(0.0, SIZE, 201)
    out = np.interp(s, c, mid)
    lo, hi = s < c[0], s > c[-1]
    out[lo] = mid[0] + (s[lo] - c[0]) * (mid[1] - mid[0]) / h
    out[hi] = mid[-1] + (s[hi] - c[-1]) * (mid[-1] - mid[-2]) / h
    return out


def discrepancy(values, average) -> float:
    """The benchmark's average discrepancy (relative L2), as a fraction."""
    values, average = np.asarray(values), np.asarray(average)
    return float(np.sqrt(np.sum((values - average) ** 2) / np.sum(average**2)))


# ---- the steady states -------------------------------------------------------------
def solve(method: str, cells: int, flow=None, *, sn_quadrature=(3, 8)):
    """Step 0.2 (``flow`` None) or step 1.1 (``flow`` a CavityFlow):
    ``(k, flux (G, n, n), precursors (I, n, n))`` normalized to the solver's
    unit power. method: "diffusion", "sp3" or "sn" (Cartesian S_N, product
    quadrature ``(n_polar, n_azi)``)."""
    from ..diffusion_stepper import DiffusionTransientStepper
    from ..sn_stepper import SNTransientStepper
    from ..spn_stepper import SDPNTransientStepper
    from ..transient import TransientSNSolver, TransientSPNSolver, TransientSolver
    g = grid(cells)
    salt, kin = material(), kinetics()
    mmap = np.zeros(g.shape, dtype=int)
    drift = None if flow is None else flow.precursor_flow(g)
    tight = dict(tol_k=1e-11, tol_source=1e-10)
    if method == "diffusion":
        stepper = DiffusionTransientStepper(
            TransientSolver(g, lambda t: ([salt], mmap), kin, bc=BC, device="cpu",
                            precursor_flow=drift), steady_kwargs=tight, tol_step=1e-8)
    elif method == "sp3":
        stepper = SDPNTransientStepper(
            TransientSPNSolver(g, lambda t: ([salt], mmap), kin, order=1, bc=BC, device="cpu",
                               precursor_flow=drift), steady_kwargs=tight, tol_step=1e-8)
    elif method == "sn":
        n_polar, n_azi = sn_quadrature
        stepper = SNTransientStepper(
            TransientSNSolver(g, lambda t: ([salt], mmap[:, :, 0]), kin, bc="vacuum",
                              device="cpu", precursor_flow=drift, n_polar=n_polar, n_azi=n_azi),
            steady_kwargs=dict(tol_k=1e-10, tol_source=1e-9), tol_step=1e-8)
    else:
        raise ValueError(f"method must be diffusion, sp3 or sn, not {method!r}")
    stepper.initialize(1.0)                       # the t = 0 steady state only
    r = stepper.result()
    shape = (cells, cells)
    return (float(r.k0), np.asarray(r.flux).reshape((-1,) + shape),
            np.asarray(r.precursors).reshape((-1,) + shape))


def reactivity(k) -> float:
    """rho = (k - 1) / k in pcm."""
    return 1e5 * (k - 1.0) / k


def _scale(flux):
    """Normalized solution -> 1 GW per metre of depth, per m^3."""
    fission = np.tensordot(SIGMA_F, flux, axes=1)                 # per cm^3, normalized
    volume = (SIZE / flux.shape[1]) ** 2 * 100.0                   # cm^3 per metre of depth
    return 1e6 * POWER_PER_METRE / (ENERGY_PER_FISSION * float(fission.sum()) * volume), fission


def physical_rates(flux, precursors):
    """(fission rate density, delayed neutron source sum_i lambda_i C_i), both
    in m^-3 s^-1, at 1 GW per metre of depth."""
    scale, fission = _scale(flux)
    return scale * fission, scale * np.tensordot(DECAY, precursors, axes=1)


def temperature(flow: CavityFlow, cells: int, static_flux):
    """Step 0.3: rho c_p u.grad T = Q - gamma (T - 900 K), Q the step 0.2 power
    density, no conduction -- GARNET's precursor transport with decay
    gamma / rho c_p. Returns T (n, n) in K."""
    g = grid(cells)
    scale, fission = _scale(static_flux)
    q = scale * fission * ENERGY_PER_FISSION                       # W/m^3
    rise = flow.precursor_flow(g).solve_family(GAMMA / RHO_CP, 1.0, (q / RHO_CP).ravel())[0]
    return T_EXT + rise.reshape(cells, cells)


def beta_effective(adjoint, flux, precursors, k):
    """Adjoint-weighted delayed fraction <phi*, chi_d sum lambda C> /
    <phi*, chi nuSigma_f phi / k> (Cartesian cells, equal volumes). With
    static precursors (lambda C = beta F phi / k) it is the static beta_eff."""
    chi = np.asarray(material().chi)
    F = np.tensordot(NU * SIGMA_F, flux, axes=1) / k
    delayed = np.tensordot(DECAY, precursors, axes=1)
    num = float(np.sum(np.tensordot(CHI_DELAYED, adjoint, axes=1) * delayed))
    return num / float(np.sum(np.tensordot(chi, adjoint, axes=1) * F))


def adjoint(method: str, cells: int):
    """The static adjoint flux (diffusion or SP3 scalar importance)."""
    from ..solver import DiffusionEigenSolver, SP3UEigenSolver
    cls = {"diffusion": DiffusionEigenSolver, "sp3": SP3UEigenSolver}[method]
    g = grid(cells)
    r = cls(g, [material()], np.zeros(g.shape, dtype=int), bc=BC, device="cpu").solve(
        adjoint=True, tol_k=1e-11, tol_source=1e-10)
    return np.asarray(r.flux).reshape((-1, cells, cells))
