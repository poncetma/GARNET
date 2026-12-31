"""Writer of VTK unstructured-grid files (``.vtu``): NumPy and zlib only.

The arrays are appended to the XML header as raw binary in zlib-compressed
blocks, the layout ParaView and VTK write themselves. :mod:`garnet.postprocess`
builds the cells and the fields.
"""

from __future__ import annotations

import sys
import zlib
from dataclasses import dataclass
from xml.sax.saxutils import quoteattr

import numpy as np

# VTK cell types
TRIANGLE, POLYGON, QUAD, TETRA, HEXAHEDRON, WEDGE, POLYHEDRON = 5, 7, 9, 10, 12, 13, 42

_BLOCK = 1 << 20                 # uncompressed bytes per zlib block
_LEVEL = 1                       # solution fields hardly shrink further above it
_NAMES = {"f4": "Float32", "f8": "Float64", "i4": "Int32", "i8": "Int64", "u1": "UInt8"}


@dataclass
class Cells:
    """Cells in the VTK layout: ``offsets`` holds the end of every cell in
    ``connectivity``; ``faces``/``face_offsets`` describe polyhedra only."""

    points: np.ndarray           # (n_points, 3)
    connectivity: np.ndarray
    offsets: np.ndarray          # (n_cells,)
    types: np.ndarray            # (n_cells,)
    faces: np.ndarray = None
    face_offsets: np.ndarray = None

    @property
    def n_cells(self):
        return len(self.offsets)

    def reduce_vertices(self, ufunc):
        """``ufunc`` (np.add, np.minimum, ...) over the vertices of every cell, (n_cells, 3)."""
        starts = np.concatenate([[0], self.offsets[:-1]])
        return ufunc.reduceat(self.points[self.connectivity], starts, axis=0)

    @property
    def vertex_mean(self):
        return self.reduce_vertices(np.add) / np.diff(self.offsets, prepend=0)[:, None]


def _packed(array):
    """One appended array: the block header (UInt64) and the compressed blocks."""
    data = memoryview(np.ascontiguousarray(array)).cast("B") if array.size else b""
    blocks = [zlib.compress(data[i:i + _BLOCK], _LEVEL) for i in range(0, len(data), _BLOCK)]
    head = [len(blocks), _BLOCK, len(data) % _BLOCK, *map(len, blocks)]
    return np.array(head, dtype=np.uint64).tobytes() + b"".join(blocks)


def write_vtu(path, cells, cell_data, field_data=None):
    """Write ``cells`` with ``cell_data`` ({name: (n_cells,) or (n_cells, m)})
    and ``field_data`` ({name: number, string, or a list of either})."""
    appended, at = [], 0

    def array(name, values):
        nonlocal at
        values = np.asarray(values)
        kind = _NAMES[values.dtype.str[1:]]
        parts = f' NumberOfComponents="{values.shape[1]}"' if values.ndim == 2 else ""
        line = (f'<DataArray type="{kind}" Name={quoteattr(name)}{parts} format="appended" '
                f'offset="{at}"/>\n')
        appended.append(_packed(values))
        at += len(appended[-1])
        return line

    def field(name, value):
        values = list(value) if isinstance(value, (list, tuple, np.ndarray)) else [value]
        if any(isinstance(v, str) for v in values):
            # characters as numbers, every string ended by 0
            text = " ".join(str(b) for v in values for b in (*str(v).encode(), 0))
            kind = "String"
        else:
            text, kind = " ".join(repr(float(v)) for v in values), "Float64"
        return (f'<DataArray type="{kind}" Name={quoteattr(name)} '
                f'NumberOfTuples="{len(values)}" format="ascii">{text}</DataArray>\n')

    for name, values in cell_data.items():
        if len(values) != cells.n_cells:
            raise ValueError(f"field {name!r} has {len(values)} values for {cells.n_cells} cells")
    index = np.int32 if len(cells.connectivity) < 2**31 else np.int64
    order = "LittleEndian" if sys.byteorder == "little" else "BigEndian"
    xml = ['<?xml version="1.0"?>\n<VTKFile type="UnstructuredGrid" version="1.0" '
           f'byte_order="{order}" header_type="UInt64" compressor="vtkZLibDataCompressor">\n'
           '<UnstructuredGrid>\n<FieldData>\n',
           *(field(name, value) for name, value in (field_data or {}).items()),
           f'</FieldData>\n<Piece NumberOfPoints="{len(cells.points)}" '
           f'NumberOfCells="{cells.n_cells}">\n<Points>\n',
           array("Points", cells.points.astype(np.float64)), "</Points>\n<Cells>\n",
           array("connectivity", cells.connectivity.astype(index)),
           array("offsets", cells.offsets.astype(index)),
           array("types", cells.types.astype(np.uint8))]
    if cells.faces is not None:
        xml += [array("faces", cells.faces.astype(np.int64)),
                array("faceoffsets", cells.face_offsets.astype(np.int64))]
    xml += ["</Cells>\n<CellData>\n", *(array(n, v) for n, v in cell_data.items()),
            '</CellData>\n</Piece>\n</UnstructuredGrid>\n<AppendedData encoding="raw">\n_']
    with open(path, "wb") as out:
        out.write("".join(xml).encode())
        out.writelines(appended)
        out.write(b"\n</AppendedData>\n</VTKFile>\n")
