"""The crystal as an ASE Atoms object (cell + atoms).

Who uses this module:
- qe_input.pw_input, qe_input.calculation_name and config.load_config call build_atoms
- workflow.py calls relaxed_structure after every
  relax / vc-relax: its result is the structure of the later calculations,
  and isolated_atom for the atoms of the cohesive energy (orthorhombic box)
- output.text calls isolated_atom and image_distance (the box of the isolated atoms)
"""

from dataclasses import replace

import numpy as np
from ase import Atoms

from .config import ConfigError, Structure, element_of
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
    # ASE knows only elements: a tag ("Fe1") becomes its element here; the tags
    # stay in the positions of the Structure, and qe_input._set_species writes them back
    # into the pw.x input (one species per tag)
    symbols = [element_of(tag) for tag, _ in structure.positions]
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


# Sides of the box of an isolated atom, in units of the distance between images
# (isolated_atom): three different lengths, an orthorhombic box (D2h).
ATOM_BOX_RATIOS = (1.0, 1.05, 1.10)


def isolated_atom(element, distance):
    """config.Structure of one atom alone in a box, for the cohesive energy
    (workflow.Replay.isolated_atoms; output.text describes the box).

    The box is orthorhombic with three different sides,
    distance x ATOM_BOX_RATIOS = d x 1.05 d x 1.10 d (Angstrom), so the shortest
    distance between the atom and its images is `distance`
    (config.Config.atom_distance, the user's isolated_atoms.image_distance).

    Why not the bulk cell scaled (the box until 2026-12-16): a cubic box (the
    fcc cell of the bulk) leaves degenerate orbitals degenerate (t2g / eg of a d
    shell). An open shell with integer occupations (occupations 'fixed') must
    choose which of them to fill, every choice has the same energy, and the scf
    can wander among them for ever: the Ni atom with rev-vdW-DF2 and vdW-DF-cx
    (vdw_prove, README "Results") ran ~3400 iterations, the estimated accuracy
    at 0.01-0.2 Ry, the energy flat. In an orthorhombic box (point group D2h)
    each of the five d orbitals (and each p) belongs to a different
    one-dimensional representation: the images lift every degeneracy and pin
    the orbitals. The usual box for atoms in plane-wave codes (VASP's guide).
    It is also independent of the bulk: an elongated cell (graphite) gave a
    box of 4100 A^3 for 12 A; now always 1.155 d^3 (1996 A^3 for 12 A).

    The atom sits at the origin: the box is periodic, so any place is the
    same. pw.x runs it with nosym = .true. (workflow.Replay.calc_config). The
    lattice name "ortho" puts a, b, c in the calculation name
    (qe_input.calculation_name), e.g. ..._a_12.0000_b_12.6000_c_13.2000_k_1_1_1.
    """
    if not distance > 0:
        raise ValueError(f"distance must be > 0, got {distance}")
    a, b, c = (distance * r for r in ATOM_BOX_RATIOS)
    return Structure(bravais="ortho", parameters={"a": a, "b": b, "c": c}, cell_vectors=None,
                     positions=((element, (0.0, 0.0, 0.0)),), units="crystal")


def image_distance(cell):
    """Shortest distance (Angstrom) between an atom and its periodic images:
    the shortest nonzero vector of the lattice of cell (rows). The rows of a
    Minkowski-reduced basis (ase.geometry.minkowski_reduce) contain a shortest
    vector, whatever basis the cell is written in. Used by output.text for the
    box of the isolated atoms."""
    from ase.geometry import minkowski_reduce
    reduced, _ = minkowski_reduce(np.asarray(cell, float))
    return float(min(np.linalg.norm(reduced, axis=1)))
