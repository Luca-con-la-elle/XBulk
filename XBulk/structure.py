"""The crystal as an ASE Atoms object (cell + atoms).

Who uses this module:
- qe_input.pw_input, qe_input.calculation_name and config.load_config call build_atoms
- workflow.py calls relaxed_structure after every
  relax / vc-relax: its result is the structure of the later calculations,
  and isolated_atom for the atoms of the cohesive energy
- output.text calls image_distance (the box of the isolated atoms)
"""

from dataclasses import replace

import numpy as np
from ase import Atoms

from .config import ConfigError, Structure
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


def isolated_atom(element, structure, distance):
    """config.Structure of one atom alone in a box, for the cohesive energy
    (workflow.Replay.isolated_atoms).

    The box is the cell of the bulk `structure` (the one at V0) with the same
    shape, scaled so that the shortest distance between the atom and its
    images is `distance` (Angstrom, config.Config.atom_distance; the user's
    choice of 2026-12-15: the physical quantity, instead of a factor on the
    volume of the PRIMITIVE cell, easy to mistake for the conventional one:
    Au fcc x 27 gives 8.7 A, not 12). Lengths times s = distance / d_bulk,
    d_bulk = image_distance of the bulk cell (the shortest lattice vector);
    the volume times s^3. The atom sits at the origin: the box is periodic, so
    any place is the same. The distance must be large enough that the electron
    densities of neighbouring images do not overlap; XBulk does not converge
    it. The images form the bulk's own lattice: for an fcc crystal that is the
    densest packing, the largest distance for a given volume; for a very
    anisotropic cell (graphite, c/a ~ 2.7) the long axis wastes volume.
    pw.x runs it with nosym = .true. (workflow.Replay.calc_config): the
    density of an open shell is free to take its own, less symmetric shape.
    """
    if not distance > 0:
        raise ValueError(f"distance must be > 0, got {distance}")
    scale = distance / image_distance(build_atoms(structure).cell.array)
    cell = build_atoms(structure, scale ** 3).cell.array
    # the bulk's structure with only this atom, then given the scaled cell
    # (relaxed_structure writes it as lattice parameters if the bulk has a name)
    box = replace(structure, positions=((element, (0.0, 0.0, 0.0)),), units="crystal")
    return relaxed_structure(box, cell, box.positions)


def image_distance(cell):
    """Shortest distance (Angstrom) between an atom and its periodic images:
    the shortest nonzero vector of the lattice of cell (rows). The rows of a
    Minkowski-reduced basis (ase.geometry.minkowski_reduce) contain a shortest
    vector, whatever basis the cell is written in. Used by output.text for the
    box of the isolated atoms."""
    from ase.geometry import minkowski_reduce
    reduced, _ = minkowski_reduce(np.asarray(cell, float))
    return float(min(np.linalg.norm(reduced, axis=1)))
