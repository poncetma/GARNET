"""Row-staggered hexagonal maps convert to axial coordinates."""

import numpy as np

from garnet import offset_to_axial


def test_offset_to_axial_gives_six_neighbours():
    # The centre of a 7-hex cluster must have all six axial neighbours present.
    ax = offset_to_axial(np.array([[0, 1, 1], [1, 1, 1], [0, 1, 1]]))
    rc = np.argwhere(ax > 0)
    # centre is the cell whose 6 axial neighbours are all active
    def nbrs(r, c):
        return [(r, c - 1), (r, c + 1), (r - 1, c), (r + 1, c), (r - 1, c + 1), (r + 1, c - 1)]
    active = {tuple(p) for p in rc}
    assert any(all(n in active for n in nbrs(r, c)) for r, c in rc)
