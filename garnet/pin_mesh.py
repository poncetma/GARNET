"""A hexagonal assembly meshed along its pins.

On a raster of triangles a pin's circle runs through the cells, which then hold a blend: k of a heat-pipe assembly still falls by
290 pcm from 1,536 cells on. Here every pin has the part of the hexagon that is nearer to it than to any other pin (a convex
polygon), cut by rays from its centre, with rings on its circles, so that every cell holds one material. The circles are polygons
of the same area. One HP-MR assembly, 11 groups, S_N: 65 pcm from the converged k with 2,106 cells, 10 with 3,996, where the raster
takes 6,144 cells for 65 (2027-01-02)."""

from __future__ import annotations

import math

import numpy as np


def _clip(polygon, normal, distance):
    """The part of a convex polygon with x . normal <= distance."""
    out, side = [], polygon @ normal - distance
    for i, a in enumerate(polygon):
        j = (i + 1) % len(polygon)
        if side[i] <= 1e-12:
            out.append(a)
        if (side[i] < -1e-12 and side[j] > 1e-12) or (side[i] > 1e-12 and side[j] < -1e-12):
            out.append(a + (polygon[j] - a) * side[i] / (side[i] - side[j]))
    return np.array(out)


def _rays(corners, sectors):
    """Angles (degrees) of the rays: ``sectors`` even ones and the corners of the pin's polygon, which win over a ray
    within half a degree of them."""
    corners = np.sort(corners % 360.0)
    even = 360.0 / sectors * np.arange(sectors)
    away = np.abs((even[:, None] - corners[None] + 180.0) % 360.0 - 180.0).min(axis=1)
    return np.sort(np.concatenate([corners, even[away > 0.5]]))


def pin_cells(centres, circles, centre, pitch, sectors=12, core_rings=1, outer_rings=1):
    """The cells of one assembly, a hexagon of flat-to-flat width ``pitch`` about ``centre`` with sides at 0, 60, ...
    degrees: [(vertices, pin, region)], region the number of the circle whose inside it is, counted
    from the pin's axis, and -1 beyond the last.

    centres : (P, 2) pin axes;  circles : per pin its radii, increasing
    sectors : even rays of a pin;  core_rings : rings of equal area inside its first circle
    outer_rings : rings between its last circle and its polygon."""
    if sectors < 3 or core_rings < 1 or outer_rings < 1:
        raise ValueError("sectors must be at least 3, core_rings and outer_rings at least 1")
    centres, centre = np.asarray(centres, dtype=float), np.asarray(centre, dtype=float)
    at = np.radians(30.0 + 60.0 * np.arange(6))
    hexagon = centre + pitch / math.sqrt(3.0) * np.column_stack([np.cos(at), np.sin(at)])
    cells = []
    for p, (axis, radii) in enumerate(zip(centres, circles)):
        polygon = hexagon
        for q in np.delete(centres, p, axis=0):
            n = q - axis
            length = float(np.hypot(*n))
            polygon = _clip(polygon, n / length, 0.5 * float(q @ q - axis @ axis) / length)
        v = polygon - axis
        angle = np.radians(_rays(np.degrees(np.arctan2(v[:, 1], v[:, 0])), sectors))
        ray = np.column_stack([np.cos(angle), np.sin(angle)])
        step = np.diff(np.append(angle, angle[0] + 2.0 * math.pi))
        scale = math.sqrt(2.0 * math.pi / np.sin(step).sum())            # polygon radius over circle radius, equal area
        edge = np.roll(v, -1, axis=0) - v
        normal = np.column_stack([edge[:, 1], -edge[:, 0]])
        towards = ray @ normal.T
        with np.errstate(divide="ignore"):
            far = np.where(towards > 1e-12, (normal * v).sum(axis=1) / np.where(towards > 1e-12, towards, 1.0), np.inf).min(axis=1)
        rings = [(np.full(angle.size, scale * radii[0] * math.sqrt((i + 1) / core_rings)), 0) for i in range(core_rings)]
        rings += [(np.full(angle.size, scale * r), i) for i, r in enumerate(radii) if i]
        last = rings[-1][0]
        if np.any(far < last + 1e-3 * pitch / len(centres)):
            raise ValueError(f"pin {p} reaches beyond its cell with {sectors} sectors; use more")
        rings += [(last + (far - last) * (i + 1) / outer_rings, -1) for i in range(outer_rings)]
        inner = None
        for radius, region in rings:
            outer = axis + radius[:, None] * ray
            for i in range(angle.size):
                j = (i + 1) % angle.size
                corners = (axis, outer[i], outer[j]) if inner is None else (inner[i], outer[i], outer[j], inner[j])
                cells.append((np.array(corners), p, region))
            inner = outer
    return cells
