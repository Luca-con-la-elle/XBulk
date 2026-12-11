"""The crystal as an ASE Atoms object (cell + atoms), and its symmetry.

Who uses this module:
- qe_input.pw_input and qe_input.calculation_name call build_atoms
- examples/write_test_input.py calls build_atoms and shape_is_fixed
- phases.py calls build_atoms (recheck, V0) and relaxed_structure after the
  vc-relax, the relax and the final calculation
"""

from dataclasses import replace

import numpy as np
from ase import Atoms

from .config import ConfigError
from .kpoints import lattice_symmetries
from .lattice import parameters_from_vectors, primitive_vectors, volume

# How far (in crystal coordinates) an atom may be from the place where a
# symmetry should send it. 1e-3 accepts 0.3333 for 1/3. Used by crystal_symmetries.
POSITION_TOLERANCE = 1e-3


def build_atoms(structure, volume_factor=1.0):
    """Turn a config.Structure into an ASE Atoms object.

    volume_factor: the volume is multiplied by this number, the shape and the
    crystal coordinates do not change. 1 is the user's cell. The E(V) sweep
    (phases.py) uses values around 1, for example 0.95 to 1.05.

    qe_input.pw_input gives the result to ASE, which writes the pw.x input.
    Its cell is also given to kpoints.check_grid and shape_is_fixed.
    """
    # Not a user mistake: only XBulk's own code chooses volume_factor
    if not volume_factor > 0:
        raise ValueError(f"volume_factor must be > 0, got {volume_factor}")

    # 1. Cell: the user's vectors, or those built by lattice.py
    if structure.cell_vectors is not None:
        cell = np.array(structure.cell_vectors)
    else:
        cell = primitive_vectors(structure.bravais, structure.parameters)

    # 2. Refuse flat cells. Impossible angles make the volume nan, and a
    #    comparison with nan is False, so "not >" refuses them too.
    if not volume(cell) > 1e-6:
        raise ConfigError("structure: the cell has no volume; check parameters or vectors")

    # 3. Atoms in crystal coordinates. Cartesian positions (rows) are r = x @ cell,
    #    so x = r @ cell^-1. This is done BEFORE changing the volume: the user's
    #    Angstrom refer to the user's cell, and from here on the crystal
    #    coordinates stay fixed while the cell is scaled.
    symbols = [symbol for symbol, _ in structure.positions]
    xyz = np.array([position for _, position in structure.positions])
    if structure.units == "angstrom":
        xyz = xyz @ np.linalg.inv(cell)

    # 4. Change the volume: multiplying all lengths by s multiplies the volume
    #    by s^3, so s = volume_factor^(1/3)
    cell = cell * volume_factor ** (1 / 3)

    # 5. scaled_positions is ASE's name for crystal coordinates, and pbc=True
    #    repeats the cell in all directions
    return Atoms(symbols, scaled_positions=xyz, cell=cell, pbc=True)


def relaxed_structure(structure, cell, positions):
    """New config.Structure from the result of a relax or vc-relax.

    cell and positions come from parser.PwOutput (Angstrom; crystal coordinates).
    With a lattice name, the new cell is written again as parameters (a, c, ...)
    by lattice.parameters_from_vectors, so the names of the later calculations
    keep showing them (qe_input.calculation_name). With cell_vectors, the new
    vectors are kept as they are. The positions are always in crystal coordinates.

    The result replaces config.structure for all later calculations:
    phases.py, after the vc-relax and the relax; also for the final calculation at V0.
    """
    old = [symbol for symbol, _ in structure.positions]
    new = [label for label, _ in positions]
    if old != new:
        raise ValueError(f"the relaxed atoms {new} do not match the input atoms {old}")
    cell = np.asarray(cell, float)
    if structure.bravais is not None:
        changes = {"parameters": parameters_from_vectors(structure.bravais, cell)}
    else:
        changes = {"cell_vectors": tuple(map(tuple, cell.tolist()))}
    # dataclasses.replace: a copy of the (frozen) Structure with some fields changed
    return replace(structure, positions=tuple(positions), units="crystal", **changes)


def _sends_atoms_onto_atoms(atoms, s):
    """True if the lattice symmetry s, plus some shift t, sends every atom onto
    an atom of the same element. Used by crystal_symmetries.

    In crystal coordinates (rows) the symmetry moves x to x @ s + t. The shift t
    is needed by crystals like diamond, where some symmetries also move the atoms
    by a fraction of the cell. Atom 0 must land on some atom m of its element,
    so the only possible shifts are t = x_m - x_0 @ s: each one is tried.
    """
    x = atoms.get_scaled_positions()
    symbols = np.array(atoms.get_chemical_symbols())
    moved = x @ s
    for m in np.flatnonzero(symbols == symbols[0]):
        shifted = moved + (x[m] - moved[0])
        # difference between every moved atom and every atom: shape (n, n, 3)
        diff = shifted[:, None, :] - x[None, :, :]
        # Positions are the same if they differ by whole cells: remove those
        diff -= np.rint(diff)
        close = np.all(np.abs(diff) < POSITION_TOLERANCE, axis=2)
        # Only atoms of the same element count
        close &= symbols[:, None] == symbols[None, :]
        # Every moved atom must land on some atom
        if close.any(axis=1).all():
            return True
    return False


def crystal_symmetries(atoms):
    """Return the symmetries of cell AND atoms, as rotations in Cartesian space.

    Used by shape_is_fixed.
    1. kpoints.lattice_symmetries gives the matrices R of the cell. They act on
       the reciprocal vectors; on the direct vectors the same symmetry acts with
       s = (R^-1)^T, because a_i . b_j must stay 2 pi or 0.
    2. Only those that also send the atoms onto atoms are kept.
    3. Each one is written as a rotation q of Cartesian space: the new vectors are
       s @ a = a @ q, so q = a^-1 @ s @ a.
    """
    a = atoms.cell.array
    result = []
    for r in lattice_symmetries(a):
        s = np.rint(np.linalg.inv(r).T).astype(int)
        if _sends_atoms_onto_atoms(atoms, s):
            result.append(np.linalg.inv(a) @ s @ a)
    return result


def shape_is_fixed(atoms):
    """True if symmetry fixes the shape of the cell, so only the volume can change.

    Used by examples/write_test_input.py to warn the user:
    if False and vc_relax is off, the scf E(V) points keep the starting
    shape (e.g. c/a), and B0 comes out too large (PLAN.md, section 2).

    The shape can change only through the stress (a symmetric 3x3 tensor). Each
    symmetry turns a stress M into q^T M q. Averaging over all symmetries gives the
    part of M that symmetry allows. If, for every M, that part is a multiple of the
    identity (a pure pressure), the stress can never push the shape: return True.
    It is enough to try the 6 basic symmetric matrices, because every symmetric
    M is a combination of them. This is True for cubic crystals (fcc, bcc, diamond,
    ...), and False for the others, and also for a cubic cell whose atoms break
    the cubic symmetry.
    """
    rotations = crystal_symmetries(atoms)
    for i in range(3):
        for j in range(i, 3):
            basic = np.zeros((3, 3))
            basic[i, j] = basic[j, i] = 1
            average = sum(q.T @ basic @ q for q in rotations) / len(rotations)
            if not np.allclose(average, np.trace(average) / 3 * np.eye(3), atol=1e-6):
                return False
    return True
