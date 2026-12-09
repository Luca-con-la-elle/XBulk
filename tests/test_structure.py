"""Tests of XBulk/structure.py: volume scaling and symmetry of cell + atoms."""

from pathlib import Path

import numpy as np
import pytest

from XBulk.config import Structure
from XBulk.structure import build_atoms, crystal_symmetries, relaxed_structure, shape_is_fixed

THIRD = 1 / 3


# A Structure made by hand: lattice name, parameters, atoms as (symbol, x, y, z)
def make(name, parameters, *atoms):
    return Structure(name, parameters, None, tuple((s, tuple(x)) for s, *x in atoms))


# Crystals with a known answer: (structure, number of symmetries, shape fixed?)
CASES = {
    "fcc Au": (make("fcc", {"a": 4.08}, ("Au", 0, 0, 0)), 48, True),
    # diamond: some symmetries need a shift of 1/4 (tests the shift search)
    "diamond Si": (make("fcc", {"a": 5.43}, ("Si", 0, 0, 0), ("Si", .25, .25, .25)), 48, True),
    # rocksalt: two elements
    "NaCl": (make("fcc", {"a": 5.64}, ("Na", 0, 0, 0), ("Cl", .5, .5, .5)), 48, True),
    # zincblende: no inversion, still cubic
    "GaAs": (make("fcc", {"a": 5.65}, ("Ga", 0, 0, 0), ("As", .25, .25, .25)), 24, True),
    "bcc Fe": (make("bcc", {"a": 2.87}, ("Fe", 0, 0, 0)), 48, True),
    # cubic cell, but the two atoms are stacked along z: tetragonal
    "sc with 2 atoms on z": (make("sc", {"a": 3}, ("Au", 0, 0, 0), ("Au", 0, 0, .5)), 16, False),
    "hcp Mg": (make("hex", {"a": 3.21, "c": 5.21},
                    ("Mg", THIRD, 2 * THIRD, .25), ("Mg", 2 * THIRD, THIRD, .75)), 24, False),
    # fcc written as hex: the hexagonal cell does not contain all cubic symmetries
    "fcc as hex": (make("hex", {"a": 2.94, "c": 2.94 * np.sqrt(6)},
                        ("Au", 0, 0, 0), ("Au", THIRD, 2 * THIRD, THIRD),
                        ("Au", 2 * THIRD, THIRD, 2 * THIRD)), 12, False),
    "tet": (make("tet", {"a": 3, "c": 4}, ("Au", 0, 0, 0)), 16, False),
}


@pytest.mark.parametrize("name", CASES)
def test_symmetries(name):
    structure, count, _ = CASES[name]
    assert len(crystal_symmetries(build_atoms(structure))) == count


@pytest.mark.parametrize("name", CASES)
def test_shape_is_fixed(name):
    structure, _, fixed = CASES[name]
    assert shape_is_fixed(build_atoms(structure)) is fixed


# The rotations must keep lengths: q^T q = identity
def test_rotations_are_orthogonal():
    for q in crystal_symmetries(build_atoms(CASES["hcp Mg"][0])):
        assert np.allclose(q.T @ q, np.eye(3))


# volume_factor changes the volume and nothing else
def test_volume_factor():
    structure = CASES["hcp Mg"][0]
    start, bigger = build_atoms(structure), build_atoms(structure, 1.05)
    assert bigger.get_volume() == pytest.approx(1.05 * start.get_volume())
    assert np.allclose(bigger.cell.cellpar()[3:], start.cell.cellpar()[3:])     # angles
    ratio = bigger.cell.lengths() / start.cell.lengths()
    assert np.allclose(ratio, 1.05 ** (1 / 3))                                 # same c/a
    assert np.allclose(bigger.get_scaled_positions(), start.get_scaled_positions())


@pytest.mark.parametrize("factor", [0, -1, float("nan")])
def test_bad_volume_factor(factor):
    with pytest.raises(ValueError):
        build_atoms(CASES["fcc Au"][0], factor)


# Positions in Angstrom must give the same crystal as positions in crystal
# coordinates. Diamond Si: the second atom is at (a/4, a/4, a/4) in Angstrom,
# which is (1/4, 1/4, 1/4) in crystal coordinates of the fcc primitive cell.
def test_positions_angstrom():
    a = 5.43
    crystal = CASES["diamond Si"][0]
    cartesian = Structure("fcc", {"a": a}, None,
                          (("Si", (0, 0, 0)), ("Si", (a / 4, a / 4, a / 4))), "angstrom")
    for factor in (1.0, 1.05):                   # also after changing the volume
        assert np.allclose(build_atoms(cartesian, factor).get_scaled_positions(),
                           build_atoms(crystal, factor).get_scaled_positions())
    assert shape_is_fixed(build_atoms(cartesian))


# After a vc-relax: the new cell becomes new parameters, the positions crystal
def test_relaxed_structure_with_lattice_name():
    start = CASES["hcp Mg"][0]
    # the cell a vc-relax could return: a and c a little smaller than at the start
    new_cell = build_atoms(make("hex", {"a": 3.19, "c": 5.18}, ("Mg", 0, 0, 0))).cell.array
    moved = (("Mg", (THIRD, 2 * THIRD, .25)), ("Mg", (2 * THIRD, THIRD, .75)))
    new = relaxed_structure(start, new_cell, moved)
    assert new.bravais == "hex" and new.parameters == pytest.approx({"a": 3.19, "c": 5.18})
    assert new.positions == moved and new.units == "crystal"


def test_relaxed_structure_with_vectors():
    start = Structure(None, {}, ((3, 0, 0), (0, 3, 0), (0, 0, 3)), (("Au", (0, 0, 0)),))
    new = relaxed_structure(start, np.eye(3) * 3.1, (("Au", (0.0, 0.0, 0.0)),))
    assert np.allclose(new.cell_vectors, np.eye(3) * 3.1)
    with pytest.raises(ValueError, match="do not match"):
        relaxed_structure(start, np.eye(3) * 3.1, (("Ag", (0.0, 0.0, 0.0)),))
