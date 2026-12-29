"""GPU cost of one planar transport sweep: GARNET's level-scheduled S_N against
a flat-source MOC sweep kernel, on the same stacked planes.

    python -m tools.moc_vs_sn_sweep_bench [key=value ...]

Keys (defaults): refine=8 nz=20 npol=2 naz=16 spacing=0.02,0.05,0.1
precision=64,32 repeat=20 out=moc_vs_sn.json.

S_N: the planar solver of :class:`garnet.sn_2d1d.TriSN2D1DSolver` on the
pin-resolved HP-MR (``build_hpmr3d_pins``), step and SCB, one group, the
CUDA-graph level sweep (``_sweep_dev``). Reported per sweep and per
(cell, direction) update.

MOC: a CuPy kernel in the form of OpenMOC/SimpleMOC GPU sweeps -- one thread
per (track, polar angle, direction, plane), the segments of a track walked in
order, the angular flux carried in a register, attenuation by ``exp`` per
segment and polar angle, region tallies by ``atomicAdd``. Vacuum boundaries
(no track linking). The tracks are synthetic but have the segment count and
memory locality of tracking the same triangular mesh: parallel tracks at
spacing ``spacing`` (cm) over a square of the core's area, each crossing
2.205/h mesh lines per cm (Cauchy-Crofton for the three line families of the
triangular lattice, side h), region ids those of a uniform raster of the same
cell count, so neighbouring segments hit neighbouring regions. ``naz`` S_N
azimuths over 2 pi correspond to naz/2 MOC azimuths over pi, each swept both
ways; ``npol`` positive polar angles as in ``quadrature_2d``.

This measures throughput only; it is not an MOC solver. Equal spatial
accuracy is a separate question (see docs/sn_2d1d_moc_assessment.md).
"""

from __future__ import annotations

import json
import sys
import time
import warnings

import numpy as np

_KERNEL = r"""
extern "C" __global__ void moc_sweep(
    const int* __restrict__ seg_start, const int* __restrict__ seg_count,
    const int* __restrict__ seg_region, const REAL* __restrict__ seg_len,
    const REAL* __restrict__ sigma_t, const REAL* __restrict__ qbar,
    const REAL* __restrict__ inv_sin, const REAL* __restrict__ wpol,
    REAL* __restrict__ phi, int n_tracks, int n_polar, int n_regions, int n_planes)
{
    long tid = (long)blockIdx.x * blockDim.x + threadIdx.x;
    long n_threads = (long)n_tracks * n_polar * 2 * n_planes;
    if (tid >= n_threads) return;
    int track = tid % n_tracks;
    long rest = tid / n_tracks;
    int pol = rest % n_polar; rest /= n_polar;
    int dir = rest % 2;
    int plane = rest / 2;
    int s0 = seg_start[track], ns = seg_count[track];
    REAL rs = inv_sin[pol], w = wpol[pol];
    long base = (long)plane * n_regions;
    REAL psi = 0;
    for (int i = 0; i < ns; ++i) {
        int s = dir ? s0 + ns - 1 - i : s0 + i;
        int r = seg_region[s];
        REAL st = sigma_t[base + r];
        REAL tau = st * seg_len[s] * rs;
        REAL d = (psi - qbar[base + r]) * (-EXPM1(-tau));
        psi -= d;
        atomicAdd(&phi[base + r], w * d);
    }
}
"""


def _opts(argv):
    o = dict(refine="8", nz="20", npol="2", naz="16", spacing="0.02,0.05,0.1",
             precision="64,32", repeat="20", out="moc_vs_sn.json")
    for a in argv:
        k, v = a.split("=", 1)
        if k not in o:
            raise SystemExit(f"unknown key {k!r}")
        o[k] = v
    return o


def _timeit(fn, cp, repeat):
    fn()
    cp.cuda.Stream.null.synchronize()
    t = time.perf_counter()
    for _ in range(repeat):
        fn()
    cp.cuda.Stream.null.synchronize()
    return (time.perf_counter() - t) / repeat


def sn_sweeps(o, cp):
    from garnet.benchmarks.hpmr_core_pins import build_hpmr3d_pins
    from garnet.sn_2d1d import TriSN2D1DSolver

    p, _ = build_hpmr3d_pins(refine=int(o["refine"]), nz=int(o["nz"]))
    rows = []
    for scheme in ("step", "scb"):
        s = TriSN2D1DSolver(p.grid, p.materials, p.material_map, active=p.active,
                            mix_material=p.mix_material, mix_weight=p.mix_weight,
                            n_polar=int(o["npol"]), n_azi=int(o["naz"]), scheme=scheme, scb_form="cell",
                            device="gpu", axial_bc="vacuum")
        pl = s.planar
        src = cp.asarray(np.where(pl._act_flat, 1.0, 0.0))
        g = pl.G - 1
        dt = _timeit(lambda: pl._sweep_dev(g, src), cp, int(o["repeat"]))
        cells = int(pl._act_flat.sum())
        rows.append(dict(method=f"sn-{scheme}", sweep_s=dt, cells=cells, directions=int(pl.M),
                         levels=len(pl._levels),
                         updates=cells * int(pl.M),
                         ns_per_update=1e9 * dt / (cells * pl.M),
                         side_cm=float(p.grid.side), planes=int(p.grid.nz)))
        print(json.dumps(rows[-1]), flush=True)
    area = rows[0]["cells"] / rows[0]["planes"] * np.sqrt(3) / 4 * rows[0]["side_cm"] ** 2
    return rows, area, rows[0]["cells"] // rows[0]["planes"], rows[0]["side_cm"]


def moc_tracks(area, n_regions, h, spacing, n_azi):
    """Synthetic tracks: segment count and locality of tracking the triangle
    mesh (see module docstring). Returns host arrays."""
    L = np.sqrt(area)
    m = int(np.ceil(np.sqrt(n_regions)))             # raster of ~n_regions cells
    starts, counts, regions, lengths = [], [], [], []
    offset = 0
    for a in range(n_azi):
        phi = np.pi * (a + 0.5) / n_azi
        d = np.array([np.cos(phi), np.sin(phi)])
        n = np.array([-d[1], d[0]])
        # crossings per cm of the three lattice line families at this azimuth
        dens = sum(abs(np.sin(phi - t)) for t in (0, np.pi / 3, 2 * np.pi / 3)) \
            / (h * np.sqrt(3) / 2)
        c = np.array([L / 2, L / 2])
        half = L / 2 * (abs(n[0]) + abs(n[1]))
        for off in np.arange(-half + spacing / 2, half, spacing):
            # clip the line c + off*n + t*d to the square [0, L]^2
            p0 = c + off * n
            lo, hi = -np.inf, np.inf
            for k in range(2):
                if abs(d[k]) < 1e-12:
                    if not 0 <= p0[k] <= L:
                        lo, hi = 1, 0
                    continue
                t1, t2 = (0 - p0[k]) / d[k], (L - p0[k]) / d[k]
                lo, hi = max(lo, min(t1, t2)), min(hi, max(t1, t2))
            if hi <= lo:
                continue
            length = hi - lo
            ns = max(1, int(round(length * dens)))
            t = lo + (np.arange(ns) + 0.5) * length / ns
            xy = p0[None, :] + t[:, None] * d[None, :]
            ij = np.clip((xy / L * m).astype(int), 0, m - 1)
            reg = np.minimum(ij[:, 0] * m + ij[:, 1], n_regions - 1)
            starts.append(offset)
            counts.append(ns)
            regions.append(reg)
            lengths.append(np.full(ns, length / ns))
            offset += ns
    return (np.array(starts, np.int32), np.array(counts, np.int32),
            np.concatenate(regions).astype(np.int32), np.concatenate(lengths))


def _compile(cp, bits):
    real = "double" if bits == 64 else "float"
    expm1 = "expm1" if bits == 64 else "expm1f"
    return cp.RawModule(code=_KERNEL.replace("REAL", real).replace("EXPM1", expm1)
                        ).get_function("moc_sweep")


def _launch(kern, cp, dtype, starts, counts, regions, lengths, st, qb, inv_sin, wpol,
            phi, n_regions, nz):
    args = (cp.asarray(starts), cp.asarray(counts), cp.asarray(regions),
            cp.asarray(lengths.astype(dtype)), st, qb, cp.asarray(inv_sin.astype(dtype)),
            cp.asarray(wpol.astype(dtype)), phi, np.int32(starts.size),
            np.int32(inv_sin.size), np.int32(n_regions), np.int32(nz))
    n_thr = starts.size * inv_sin.size * 2 * nz
    block = 128
    return lambda: kern(((n_thr + block - 1) // block,), (block,), args)


def check_kernel(cp, break_reverse=False):
    """The kernel against a NumPy loop of the same recurrence on a small random
    track set (fp64 to 1e-12, fp32 to 1e-4). ``break_reverse`` feeds the
    reference forward-only tracks: the check must then fail."""
    rng = np.random.default_rng(7)
    n_regions, nz, n_tracks = 40, 3, 25
    counts = rng.integers(1, 12, n_tracks).astype(np.int32)
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]]).astype(np.int32)
    regions = rng.integers(0, n_regions, counts.sum()).astype(np.int32)
    lengths = rng.uniform(0.01, 0.8, counts.sum())
    st = rng.uniform(0.2, 3.0, nz * n_regions)
    qb = rng.uniform(0.1, 1.0, nz * n_regions)
    inv_sin = 1 / np.array([0.4, 0.9])
    wpol = np.array([0.3, 0.7])
    ref = np.zeros(nz * n_regions)
    for pl in range(nz):
        for t in range(n_tracks):
            segs = list(range(starts[t], starts[t] + counts[t]))
            for p_, (rs, w) in enumerate(zip(inv_sin, wpol)):
                for order in (segs, segs if break_reverse else segs[::-1]):
                    psi = 0.0
                    for s_ in order:
                        r = pl * n_regions + regions[s_]
                        d = (psi - qb[r]) * (-np.expm1(-st[r] * lengths[s_] * rs))
                        psi -= d
                        ref[r] += w * d
    out = {}
    for bits, tol in ((64, 1e-12), (32, 1e-4)):
        dtype = np.float64 if bits == 64 else np.float32
        phi = cp.zeros(nz * n_regions, dtype)
        _launch(_compile(cp, bits), cp, dtype, starts, counts, regions, lengths,
                cp.asarray(st.astype(dtype)), cp.asarray(qb.astype(dtype)), inv_sin, wpol,
                phi, n_regions, nz)()
        err = float(np.max(np.abs(cp.asnumpy(phi) - ref)) / np.max(np.abs(ref)))
        out[f"fp{bits}"] = err
        if not break_reverse and err > tol:
            raise RuntimeError(f"MOC kernel fp{bits} disagrees with the reference: {err:.2e}")
    return out


def moc_sweeps(o, cp, area, n_regions, h):
    from garnet.sn import quadrature_2d
    npol, naz, nz = int(o["npol"]), int(o["naz"]), int(o["nz"])
    mu, eta, w = quadrature_2d(npol, naz)
    xi = np.sqrt(np.maximum(0, 1 - mu**2 - eta**2))
    sin_t = np.unique(np.round(np.sqrt(1 - xi**2), 12))   # in-plane projection
    rows = []
    for spacing in (float(x) for x in o["spacing"].split(",")):
        starts, counts, regions, lengths = moc_tracks(area, n_regions, h, spacing, naz // 2)
        for bits in (int(x) for x in o["precision"].split(",")):
            dtype = np.float64 if bits == 64 else np.float32
            kern = _compile(cp, bits)
            rng = np.random.default_rng(1)
            st = cp.asarray(rng.uniform(0.2, 1.5, nz * n_regions).astype(dtype))
            qb = cp.asarray(rng.uniform(0.1, 1.0, nz * n_regions).astype(dtype))
            phi = cp.zeros(nz * n_regions, dtype)
            launch = _launch(kern, cp, dtype, starts, counts, regions, lengths, st, qb,
                             1 / sin_t, np.full(sin_t.size, 1.0 / sin_t.size), phi,
                             n_regions, nz)

            def run():
                phi.fill(0)
                launch()
            dt = _timeit(run, cp, int(o["repeat"]))
            # every region is crossed: the tally (sum of psi_in - psi_out, of
            # either sign) is finite and nonzero
            tally = cp.asnumpy(phi)
            if not (np.all(np.isfinite(tally)) and np.count_nonzero(tally)
                    >= 0.99 * tally.size):
                raise RuntimeError("MOC timing run left regions untallied")
            segs = int(counts.sum()) * sin_t.size * 2 * nz
            rows.append(dict(method=f"moc-fp{bits}", spacing_cm=spacing, sweep_s=dt,
                             tracks=int(starts.size), segments_per_plane_azimuth=int(
                                 counts.sum() / (naz // 2)),
                             segment_updates=segs, ns_per_segment=1e9 * dt / segs,
                             segments_per_cell_azimuth=float(counts.sum() / (naz // 2)
                                                             / n_regions)))
            print(json.dumps(rows[-1]), flush=True)
    return rows


def main(argv):
    import cupy as cp
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    o = _opts(argv)
    check = check_kernel(cp)
    broken = check_kernel(cp, break_reverse=True)
    print(json.dumps(dict(kernel_check=check, negative_control=broken)), flush=True)
    if min(broken.values()) < 1e-2:
        raise RuntimeError("the kernel check cannot see a wrong sweep direction")
    sn, area, n_regions, h = sn_sweeps(o, cp)
    moc = moc_sweeps(o, cp, area, n_regions, h)
    dev = cp.cuda.runtime.getDeviceProperties(0)["name"].decode()
    rec = dict(device=dev, options=o, kernel_check=check, negative_control=broken,
               area_cm2=area, regions_per_plane=n_regions,
               side_cm=h, sn=sn, moc=moc)
    with open(o["out"], "w") as f:
        json.dump(rec, f, indent=1)


if __name__ == "__main__":
    main(sys.argv[1:])
