"""The crystal as an ASE Atoms object (cell + atoms).

Who uses this module:
- qe_input.pw_input, qe_input.calculation_name and config.load_config call build_atoms
- workflow.py calls relaxed_structure after every
  relax / vc-relax: its result is the structure of the later calculations,
  and isolated_atom for the atoms of the cohesive energy
"""

from dataclasses import replace

import numpy as np
from ase import Atoms

from .config import ConfigError, Structure
from .lattice import parameters_from_vectors, primitive_vectors, volume

# Edges of the box of an isolated atom, in units of its shortest edge (b and c
# a little longer than a): an orthorhombic box with three DIFFERENT edges has
# only 8 symmetry operations instead of the 48 of a cube, so even its lattice
# does not favour a cubic density; pw.x then runs it with nosym = .true.
# (workflow.Replay.calc_config), so no symmetry at all is imposed. An open shell
# (p or d partly filled) can take its own, less symmetric, ground state.
ATOM_BOX_SHAPE = (1.0, 1.03, 1.06)

def build_atoms(structure, volume_factor=1.0):
    """Turn a config.Structure into an ASE Atoms object.

    volume_factor: the volume is multiplied by this number, the shape and the
    crystal coordinates do not change. 1 is the user's cell. The E(V) sweep
    uses values around 1 (config.Config.volume_factors).

    qe_input.pw_input gives the result to ASE, which writes the pw.x input.
    Its cell is also given to kpoints.check_grid.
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

    The result replaces config.structure for all later calculations
    (workflow.Replay.relaxations), after every relax / vc-relax; also
    workflow.scaled.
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


def isolated_atom(element, box):
    """config.Structure of one atom alone in an orthorhombic box, for the
    cohesive energy (workflow.Replay.isolated_atoms).

    box: the shortest edge, Angstrom (config.Config.atom_box); the others are
    longer by ATOM_BOX_SHAPE. The atom sits at the origin: the box is periodic,
    so any place is the same; what matters is the distance to its images (the
    shortest edge), which must be large enough that the electron densities of
    neighbouring images do not overlap (XBulk does not converge it: the user
    chooses the box).
    """
    edges = {key: box * f for key, f in zip(("a", "b", "c"), ATOM_BOX_SHAPE)}
    return Structure("ortho", edges, None, ((element, (0.0, 0.0, 0.0)),), "crystal")
