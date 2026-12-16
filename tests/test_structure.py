"""Tests of XBulk/structure.py: volume scaling, positions, relaxed structures."""

from pathlib import Path

import numpy as np
import pytest

from XBulk.config import Structure
from XBulk.structure import build_atoms, relaxed_structure

THIRD = 1 / 3


# A Structure made by hand: lattice name, parameters, atoms as (symbol, x, y, z)
def make(name, parameters, *atoms):
    return Structure(name, parameters, None, tuple((s, tuple(x)) for s, *x in atoms))


# Diamond Si (test_positions_angstrom), fcc Au, hcp Mg
SI = make("fcc", {"a": 5.43}, ("Si", 0, 0, 0), ("Si", .25, .25, .25))
AU = make("fcc", {"a": 4.08}, ("Au", 0, 0, 0))
MG = make("hex", {"a": 3.21, "c": 5.21}, ("Mg", THIRD, 2 * THIRD, .25), ("Mg", 2 * THIRD, THIRD, .75))


# volume_factor changes the volume and nothing else
def test_volume_factor():
    structure = MG
    start, bigger = build_atoms(structure), build_atoms(structure, 1.05)
    assert bigger.get_volume() == pytest.approx(1.05 * start.get_volume())
    assert np.allclose(bigger.cell.cellpar()[3:], start.cell.cellpar()[3:])     # angles
    ratio = bigger.cell.lengths() / start.cell.lengths()
    assert np.allclose(ratio, 1.05 ** (1 / 3))                                 # same c/a
    assert np.allclose(bigger.get_scaled_positions(), start.get_scaled_positions())


@pytest.mark.parametrize("factor", [0, -1, float("nan")])
def test_bad_volume_factor(factor):
    with pytest.raises(ValueError):
        build_atoms(AU, factor)


# Positions in Angstrom must give the same crystal as positions in crystal
# coordinates. Diamond Si: the second atom is at (a/4, a/4, a/4) in Angstrom,
# which is (1/4, 1/4, 1/4) in crystal coordinates of the fcc primitive cell.
def test_positions_angstrom():
    a = 5.43
    crystal = SI
    cartesian = Structure("fcc", {"a": a}, None,
                          (("Si", (0, 0, 0)), ("Si", (a / 4, a / 4, a / 4))), "angstrom")
    for factor in (1.0, 1.05):                   # also after changing the volume
        assert np.allclose(build_atoms(cartesian, factor).get_scaled_positions(),
                           build_atoms(crystal, factor).get_scaled_positions())


# After a vc-relax: the new cell becomes new parameters, the positions crystal
def test_relaxed_structure_with_lattice_name():
    start = MG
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


def test_isolated_atom_box():
    """structure.isolated_atom: an orthorhombic box d x 1.05 d x 1.10 d with the
    atom at the origin, d = the distance to the nearest image (three different
    sides: no cubic degeneracy left for an open shell, vdw_prove/box_tests)."""
    from XBulk.structure import ATOM_BOX_RATIOS, build_atoms, image_distance, isolated_atom
    box = isolated_atom("Ni", 12.0)
    cell = build_atoms(box).cell
    assert box.bravais == "ortho" and box.positions == (("Ni", (0.0, 0.0, 0.0)),)
    assert np.allclose(cell.lengths(), [12.0, 12.6, 13.2]) and np.allclose(cell.angles(), 90)
    assert image_distance(cell.array) == pytest.approx(12.0)
    assert len(set(ATOM_BOX_RATIOS)) == 3                  # three different sides
    with pytest.raises(ValueError):
        isolated_atom("Ni", 0)
