"""The crystal as an ASE Atoms object (cell + atoms).

Who uses this module:
- qe_input.pw_input, qe_input.calculation_name and config.load_config call build_atoms
- workflow.py calls relaxed_structure after every
  relax / vc-relax: its result is the structure of the later calculations
"""

from dataclasses import replace

import numpy as np
from ase import Atoms

from .config import ConfigError
from .lattice import parameters_from_vectors, primitive_vectors, volume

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
