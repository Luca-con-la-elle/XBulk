"""Tests of XBulk/eos.py: the Birch-Murnaghan fit (PLAN.md, stage 6)."""

from pathlib import Path

import numpy as np
import pytest
from ase.eos import EquationOfState
from ase.units import GPa, Bohr

from XBulk.eos import (EosError, birch_murnaghan, birch_murnaghan_pressure, fit_eos,
                       pressure_deviation, scaled_parameters, shape_at_volume)
from XBulk.lattice import parameters_from_vectors, primitive_vectors, volume
from XBulk.parser import read_output

OLD = Path(__file__).resolve().parents[2] / "Au_Interface"

# Gold-like parameters: E0 eV, V0 Angstrom^3 (one atom), B0 GPa, B0'
TRUE = {"e0": -3.20, "v0": 17.29, "b0": 166.0, "b0_prime": 5.8}


def synthetic(n=9, volume_range=0.05, noise_mev=0.0, centre=1.0, seed=0):
    """Points on the exact curve, at n volumes around centre * V0, with Gaussian
    noise of noise_mev (standard deviation). A fixed seed gives the same
    "random" numbers every time, so the test is repeatable."""
    volumes = TRUE["v0"] * centre * np.linspace(1 - volume_range, 1 + volume_range, n)
    energies = birch_murnaghan(volumes, TRUE["e0"], TRUE["v0"], TRUE["b0"] * GPa,
                               TRUE["b0_prime"])
    noise = np.random.default_rng(seed).normal(0, noise_mev / 1000, n)
    return volumes, energies + noise


# ---------------------------------------------------------------- the formulas

def test_pressure_is_minus_dE_dV():
    """The analytic pressure against a numerical derivative (central difference)."""
    b0 = TRUE["b0"] * GPa
    for volume in (15.0, 17.29, 19.5):
        h = 1e-5
        numeric = -(birch_murnaghan(volume + h, 0, TRUE["v0"], b0, TRUE["b0_prime"])
                    - birch_murnaghan(volume - h, 0, TRUE["v0"], b0, TRUE["b0_prime"])) / (2 * h)
        analytic = birch_murnaghan_pressure(volume, TRUE["v0"], b0, TRUE["b0_prime"])
        assert analytic == pytest.approx(numeric, rel=1e-6, abs=1e-9)


def test_meaning_of_the_parameters():
    """At V0: P = 0, B = -V dP/dV = B0, B' = dB/dP = B0' (numerically)."""
    v0, b0, bp = TRUE["v0"], TRUE["b0"] * GPa, TRUE["b0_prime"]
    assert birch_murnaghan_pressure(v0, v0, b0, bp) == pytest.approx(0, abs=1e-12)

    def bulk(volume, h=1e-4):
        return -volume * (birch_murnaghan_pressure(volume + h, v0, b0, bp)
                          - birch_murnaghan_pressure(volume - h, v0, b0, bp)) / (2 * h)
    assert bulk(v0) == pytest.approx(b0, rel=1e-6)
    h = 1e-3
    db_dp = (bulk(v0 - h) - bulk(v0 + h)) / (birch_murnaghan_pressure(v0 - h, v0, b0, bp)
                                             - birch_murnaghan_pressure(v0 + h, v0, b0, bp))
    assert db_dp == pytest.approx(bp, rel=1e-4)


# ---------------------------------------------------------------------- fit

def test_exact_points_give_the_parameters():
    fit = fit_eos(*synthetic())
    for key, value in TRUE.items():
        assert getattr(fit, key) == pytest.approx(value, rel=1e-7)
    assert fit.rms < 1e-6 and fit.inside


def test_noisy_points():
    """0.5 meV of noise, 9 points, +-5 %: the parameters within 3 standard
    errors of the true ones, and the errors themselves small."""
    fit = fit_eos(*synthetic(noise_mev=0.5))
    for key, value in TRUE.items():
        error = getattr(fit, f"{key}_error")
        assert abs(getattr(fit, key) - value) < 3 * error
    assert fit.v0_error / fit.v0 < 1e-3 and fit.b0_error < 5     # GPa
    assert 0.1 < fit.rms < 1.0                                    # meV, about the noise


def test_same_as_ase():
    """ASE's own Birch-Murnaghan fit (ase.eos) gives the same V0 and B0."""
    volumes, energies = synthetic(noise_mev=0.5, seed=3)
    fit = fit_eos(volumes, energies)
    v0, e0, b0 = EquationOfState(volumes, energies, eos="birchmurnaghan").fit()
    assert fit.v0 == pytest.approx(v0, rel=1e-6)
    assert fit.e0 == pytest.approx(e0, abs=1e-6)
    assert fit.b0 == pytest.approx(b0 / GPa, rel=1e-5)


def test_order_of_points_does_not_matter():
    volumes, energies = synthetic(noise_mev=0.3)
    reverse = fit_eos(volumes[::-1], energies[::-1])
    assert reverse.v0 == pytest.approx(fit_eos(volumes, energies).v0)
    assert list(reverse.volumes) == sorted(reverse.volumes)


def test_minimum_outside_the_range():
    """A sweep centred 8 % above V0: V0 is an extrapolation (inside is False)."""
    fit = fit_eos(*synthetic(centre=1.08))
    assert not fit.inside
    assert fit.v0 == pytest.approx(TRUE["v0"], rel=1e-5)        # exact data: still right


def test_pressure_deviation():
    """pw.x-like pressures = the exact ones + 0.2 kbar: the deviation is 0.2."""
    volumes, energies = synthetic()
    fit = fit_eos(volumes, energies)
    exact = birch_murnaghan_pressure(volumes, TRUE["v0"], TRUE["b0"] * GPa,
                                     TRUE["b0_prime"]) / (GPa / 10)
    assert pressure_deviation(fit, volumes, exact + 0.2) == pytest.approx(np.full(9, 0.2),
                                                                         abs=1e-5)


@pytest.mark.parametrize("volumes, energies, message", [
    ([16, 17, 18, 19], [0, -1, -1, 0], "at least 5"),
    ([16, 17, 18, 19, 20], [0, 1, 1.5, 1, 0], "no minimum"),       # curves downwards
    ([16, 17, 18], [0, 1], "same length"),
])
def test_bad_points(volumes, energies, message):
    with pytest.raises(EosError, match=message):
        fit_eos(volumes, energies)


# ------------------------------------------------- lattice parameters at V0

def test_scaled_parameters():
    """8 % more volume: lengths times 1.08^(1/3), angles unchanged."""
    result = scaled_parameters({"a": 3.0, "c": 5.0, "beta": 100.0}, 10.0, 10.8)
    s = 1.08 ** (1 / 3)
    assert result == pytest.approx({"a": 3.0 * s, "c": 5.0 * s, "beta": 100.0})


def hex_cells(volumes, ratio=lambda v: 1.6 + 0.01 * (v - 20)):
    """Hexagonal cells whose c/a changes with the volume as ratio(V):
    V = (sqrt(3)/2) a^2 c = (sqrt(3)/2) a^3 (c/a), so a = (2 V / (sqrt(3) c/a))^(1/3)."""
    cells = []
    for v in volumes:
        a = (2 * v / (np.sqrt(3) * ratio(v))) ** (1 / 3)
        cells.append(primitive_vectors("hex", {"a": a, "c": a * ratio(v)}))
    return cells


def test_shape_at_volume_hex():
    """c/a linear in V: found at any volume, and the cell has exactly that volume."""
    volumes = np.linspace(20, 24, 9)
    cell = shape_at_volume("hex", hex_cells(volumes), 22.3)
    p = parameters_from_vectors("hex", cell)
    assert p["c"] / p["a"] == pytest.approx(1.6 + 0.01 * 2.3, rel=1e-10)
    assert volume(cell) == pytest.approx(22.3, rel=1e-12)


def test_shape_at_volume_cell_vectors():
    """Without a lattice name the normalized vectors are interpolated: same
    shape (to 1e-5), exact volume."""
    volumes = np.linspace(20, 24, 9)
    cell = shape_at_volume(None, hex_cells(volumes), 22.3)
    p = parameters_from_vectors("hex", cell)
    assert p["c"] / p["a"] == pytest.approx(1.623, rel=1e-5)
    assert volume(cell) == pytest.approx(22.3, rel=1e-12)


def test_shape_at_volume_cubic_and_few_points():
    """A cubic cell keeps its shape; with one or two cells the order drops (0, 1)."""
    cells = [primitive_vectors("fcc", {"a": a}) for a in (4.0, 4.1)]
    cell = shape_at_volume("fcc", cells, 17.29)
    assert parameters_from_vectors("fcc", cell)["a"] == pytest.approx((4 * 17.29) ** (1 / 3))
    one = shape_at_volume("hex", hex_cells([21.0]), 22.0)
    assert volume(one) == pytest.approx(22.0)
    with pytest.raises(EosError):
        shape_at_volume("hex", [], 22.0)


# -------------------------------------------------- the real Au data (step_1)

@pytest.mark.skipif(not OLD.is_dir(), reason="old calculations not available")
def test_au_step_1():
    """20 volumes at 100 Ry (alat 7.32-8.09 bohr): a0 = 7.7567 bohr, as in the
    table of PLAN.md, section 2; P = -dE/dV of the fit within 1.5 kbar of pw.x
    everywhere, within 0.3 kbar on the 9 points around the minimum."""
    files = sorted((OLD / "step_1").glob("Au_bulk_fcc_ecut_100_alat_*.pwo"))
    outputs = [read_output(f) for f in files]
    volumes = [o.volume for o in outputs]
    energies = [o.energy for o in outputs]
    pressures = [o.pressure for o in outputs]
    fit = fit_eos(volumes, energies)
    a0 = (4 * fit.v0) ** (1 / 3) / Bohr               # fcc: V = a^3 / 4
    assert a0 == pytest.approx(7.7567, abs=2e-4) and fit.inside
    assert 150 < fit.b0 < 180 and 5 < fit.b0_prime < 7
    assert np.abs(pressure_deviation(fit, volumes, pressures)).max() < 1.5
    centre = fit_eos(volumes[6:15], energies[6:15])
    assert np.abs(pressure_deviation(centre, volumes[6:15], pressures[6:15])).max() < 0.3
