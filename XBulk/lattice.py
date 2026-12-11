"""Primitive vectors (rows, Angstrom) from the lattice name and its parameters.

Method: ASE builds the conventional cell, then a "centring matrix" turns it into
the smaller primitive cell.

Who uses this module: structure.build_atoms calls primitive_vectors and volume;
structure.relaxed_structure calls parameters_from_vectors (the way back, after
the vc-relax); eos.shape_at_volume calls parameters_from_vectors and
primitive_vectors; qe_input.calculation_name, eos.py and phases.py use volume.
"""

import numpy as np
from ase.cell import Cell

from .config import LATTICE_PARAMETERS

# Centring matrices. Each row writes one primitive vector as a combination of the
# conventional vectors. Example, first row of FACE: a1 = (b + c) / 2.
PRIMITIVE = np.eye(3)                                          # nothing to change
BODY = np.array([[-1, 1, 1], [1, -1, 1], [1, 1, -1]]) / 2      # extra point in the centre
FACE = np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]]) / 2         # extra points on all faces
BASE_C = np.array([[1, -1, 0], [1, 1, 0], [0, 0, 2]]) / 2      # extra point on the ab face

# Lattice name -> matrix. Names not listed here (sc, tet, ortho, hex, rhombo, mono,
# tric) are already primitive. The names are those of config.LATTICE_PARAMETERS.
CENTRING = {"bcc": BODY, "bct": BODY, "ortho_bc": BODY,
            "fcc": FACE, "ortho_fc": FACE,
            "ortho_c": BASE_C, "mono_c": BASE_C}


def conventional_parameters(name, p):
    """Return [a, b, c, alpha, beta, gamma] of the conventional cell.

    p holds only the parameters given by the user (Config.structure.parameters);
    the missing ones follow from the lattice. Used by primitive_vectors.
    """
    a = p["a"]
    # p.get(key, default): if the user did not give b or c, it is equal to a
    b = p.get("b", a)
    c = p.get("c", a)
    if name == "hex":
        return [a, a, c, 90, 90, 120]
    if name == "rhombo":
        return [a, a, a] + [p["alpha"]] * 3
    return [a, b, c, p.get("alpha", 90), p.get("beta", 90), p.get("gamma", 90)]


def primitive_vectors(name, parameters):
    """Return the 3x3 array of primitive vectors, one per row.

    Used by structure.build_atoms. The ase.lattice classes are avoided because
    they refuse valid cells (for example ortho_fc unless a < b < c).
    """
    conventional = Cell.fromcellpar(conventional_parameters(name, parameters)).array
    # @ is the matrix product; names without centring use the identity
    return CENTRING.get(name, PRIMITIVE) @ conventional


def parameters_from_vectors(name, vectors):
    """The way back from primitive_vectors: the parameters of lattice `name`
    (only the ones the user would write, e.g. {"a": ..., "c": ...} for hex).

    Used by structure.relaxed_structure to turn the cell of a vc-relax into new
    starting parameters. Steps:
    1. conventional = C^-1 @ primitive, inverting "primitive = C @ conventional";
    2. lengths and angles of the conventional cell (ASE cellpar);
    3. check that the cell still belongs to the lattice: rebuilt from the chosen
       parameters it must have the same lengths and angles. pw.x keeps the
       symmetry in a vc-relax, so this fails only if the vectors are not of this
       lattice (e.g. a hex cell with a != b).
    Lengths and angles do not depend on the orientation, so a rotated cell works too.
    """
    conventional = np.linalg.inv(CENTRING.get(name, PRIMITIVE)) @ np.asarray(vectors, float)
    found = Cell(conventional).cellpar()               # [a, b, c, alpha, beta, gamma]
    values = dict(zip(("a", "b", "c", "alpha", "beta", "gamma"), found))
    parameters = {key: float(values[key]) for key in LATTICE_PARAMETERS[name]}
    rebuilt = Cell.fromcellpar(conventional_parameters(name, parameters)).cellpar()
    # lengths: relative difference 1e-4; angles: 0.01 degrees
    if not (np.allclose(rebuilt[:3], found[:3], rtol=1e-4, atol=0)
            and np.allclose(rebuilt[3:], found[3:], atol=1e-2)):
        raise ValueError(f"these vectors are not a {name} lattice: {found.round(5)}")
    return parameters


def volume(vectors):
    """Cell volume: V = |a1 . (a2 x a3)|, i.e. |determinant| of the vectors.

    Used by structure.build_atoms to refuse flat cells.
    """
    return abs(np.linalg.det(vectors))
