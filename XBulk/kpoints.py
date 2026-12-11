"""Check that a k-point grid respects the symmetry of the lattice.

Why: if a symmetry exchanges two axes, they need compatible numbers of k-points.
Otherwise the grid breaks the symmetry. Example: for hex, 12 12 6 is fine and
12 6 12 is not.

The idea in three steps:
1. lattice_symmetries finds every symmetry of the lattice;
2. find_conflict tries all of them on the grid;
3. check_grid stops with a clear message if one fails.

Who uses this module:
- qe_input.pw_input calls check_grid, so no input is written with a bad grid
- structure.crystal_symmetries starts from lattice_symmetries
- examples/write_test_input.py calls check_sweep and spacings; orchestrator.advance
  calls check_sweep; phases.geometry_change calls spacings (the recheck)
"""

import itertools

import numpy as np
from ase.geometry import minkowski_reduce

from .config import ConfigError

# All 3x3 matrices with elements -1, 0, 1: 3^9 = 19683 candidate symmetries.
# Shape (19683, 3, 3). Built once, used by lattice_symmetries.
CANDIDATES = np.array(list(itertools.product((-1, 0, 1), repeat=9))).reshape(-1, 3, 3)

# How different two lengths may be and still count as equal (relative to the
# largest squared length). It allows for rounding in user-given vectors.
TOLERANCE = 1e-4


def reciprocal_vectors(cell):
    """Reciprocal vectors as rows (1/Angstrom), with the 2 pi factor.

    They satisfy a_i . b_j = 2 pi if i = j, and 0 otherwise.
    Used by lattice_symmetries and spacings.
    """
    return 2 * np.pi * np.linalg.inv(cell).T


def lattice_symmetries(cell):
    """Return the symmetries of the lattice as integer matrices R.

    Row i of R says where the reciprocal vector b_i goes:
    b_i -> sum over j of R[i, j] * b_j.
    Used by find_conflict, suggest_grid and structure.crystal_symmetries.

    A symmetry keeps all lengths and angles. These are stored in the metric
    G = B B^T (G[i, j] = b_i . b_j), so R is a symmetry when R G R^T = G.
    """
    b = reciprocal_vectors(cell)
    # Short vectors first: for them, elements -1, 0, 1 are enough to find every
    # symmetry. ASE also returns the integer matrix h, with short = h @ b.
    short, h = minkowski_reduce(b)
    g = short @ short.T
    # @ works on all the candidates at once; swapaxes transposes each of them
    moved = CANDIDATES @ g @ CANDIDATES.swapaxes(1, 2)
    same = np.all(np.abs(moved - g) < TOLERANCE * g.max(), axis=(1, 2))
    # Go back from the short vectors to the original ones. The result is made of
    # integers, so rounding only removes numerical noise.
    back = np.linalg.inv(h) @ CANDIDATES[same] @ h
    return np.rint(back).astype(int)


def find_conflict(cell, grid):
    """Return the first pair of axes (i, j) in conflict, or None if all is well.

    Used by check_grid. A grid point is k = sum of (m_i / N_i) b_i, with m_i
    integer. A symmetry changes the coefficient of b_j into
        sum over i of (m_i / N_i) R[i, j].
    To be on the grid, it must be an integer divided by N_j, for any m_i.
    So N_j R[i, j] / N_i must be an integer for every i and j.

    tests/test_kpoints.py compares this rule with moving every point by hand.
    """
    n = np.array(grid)
    for r in lattice_symmetries(cell):
        # Integer arithmetic: N_j R[i, j] is a multiple of N_i if the rest is 0.
        # n[:, None] is a column, so row i is divided by N_i.
        rest = (n * r) % n[:, None]
        if rest.any():
            i, j = np.argwhere(rest)[0]
            return int(i), int(j)
    return None


def suggest_grid(cell, grid):
    """Return a valid grid close to the given one. Used in check_grid's message.

    Axes that some symmetry mixes are put in the same group, and the whole group
    gets its largest number. Equal numbers always pass the test.
    """
    group = [0, 1, 2]                        # at the start, each axis is alone
    for r in lattice_symmetries(cell):
        for i, j in np.argwhere(r):          # positions of the non-zero elements
            old, new = group[i], group[j]
            group = [new if g == old else g for g in group]
    return tuple(max(n for n, g in zip(grid, group) if g == group[k])
                 for k in range(3))


def check_grid(cell, grid):
    """Raise ConfigError if the grid breaks the lattice symmetry.

    Used by check_sweep and by qe_input.pw_input.
    """
    conflict = find_conflict(cell, grid)
    if conflict is not None:
        i, j = conflict
        raise ConfigError(
            f"k-point grid {grid}: axes {i + 1} and {j + 1} are linked by symmetry, "
            f"but their numbers are not compatible; try {suggest_grid(cell, grid)}")


def check_sweep(cell, sweep):
    """Check every grid of a config.KpointSweep.

    All of them, because adding a step can break a grid that was valid. Used by
    examples/write_test_input.py and orchestrator.advance, before the first submission.
    """
    for grid in sweep.grids:
        check_grid(cell, grid)


def spacings(cell, grid):
    """Distance between neighbouring k-points along each axis (1/Angstrom).

    check_grid cannot see a grid that is symmetric but too coarse along one axis.
    These three numbers help the user: they should be similar.
    Printed by examples/write_test_input.py; compared before and after a
    change of the cell by phases.geometry_change (the recheck).
    """
    # axis=1: length of each row, i.e. of each reciprocal vector
    return np.linalg.norm(reciprocal_vectors(cell), axis=1) / np.array(grid)
