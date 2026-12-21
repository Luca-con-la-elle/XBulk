"""Tests of XBulk/convergence.py: the convergence rule of the sweeps."""

from pathlib import Path

import pytest

from XBulk.config import EXTRA_POINTS
from XBulk.convergence import converged_index, next_step, pressure_tolerance
from XBulk.parser import read_output

# Same folder as in test_parser.py: the old Au calculations, if present
OLD = Path(__file__).resolve().parents[2] / "Au_Interface"


# --------------------------------------------------------------- converged_index

def test_distance_from_the_last_point():
    """The rule (user, 2026-12-17): every point from i on within the tolerance
    of the LAST one, not a spread below it: here the points 0.9 and -0.9 are
    both within 1 of the last (0), though 1.8 apart."""
    assert converged_index([0.9, -0.9, 0.0, 0.0, 0.0], [0.0] * 5, 1.0, 0.5) == 0


def test_first_point_that_agrees_with_all_later_ones():
    # energies (meV/atom) settle from point 2; pressures from point 2 too
    energies = [10.0, 3.0, 0.4, 0.1, 0.0, 0.2]
    pressures = [5.0, 1.0, 0.2, 0.1, 0.0, 0.1]
    assert converged_index(energies, pressures, 1.0, 0.5) == 2


def test_needs_three_later_points():
    # point 0 agrees with everything after it, but only 2 points follow
    assert converged_index([0.0, 0.1, 0.2], [0.0, 0.0, 0.0], 1.0, 0.5) is None
    assert converged_index([0.0, 0.1, 0.2, 0.3], [0.0, 0.0, 0.0, 0.0], 1.0, 0.5) == 0


def test_both_tolerances_must_hold():
    # a jump at point 1 (in pressure or in energy) excludes points 0 and 1:
    # the first converged one is point 2, which still has 3 points after it
    flat = [0.0] * 6
    assert converged_index(flat, [0.0, 0.6, 0.0, 0.0, 0.0, 0.0], 1.0, 0.5) == 2   # pressure
    assert converged_index([0.0, 1.2, 0.0, 0.0, 0.0, 0.0], flat, 1.0, 0.5) == 2   # energy
    # a spread equal to the tolerance is not enough ("below" the tolerance)
    assert converged_index([0.0, 1.0, 0.0, 0.0, 0.0, 0.0], flat, 1.0, 0.5) == 2
    assert converged_index([0.0, 0.9, 0.0, 0.0, 0.0, 0.0], flat, 1.0, 0.5) == 0


def test_a_late_jump_spoils_earlier_points():
    # neighbours agree at the start, but the last point is far: no point converges
    energies = [0.0, 0.1, 0.2, 0.3, 5.0]
    assert converged_index(energies, [0.0] * 5, 1.0, 0.5) is None


@pytest.mark.parametrize("energies, pressures", [([0.0, 1.0], [0.0]),
                                                 ([0.0, None, 1.0, 2.0], [0.0] * 4)])
def test_bad_input(energies, pressures):
    with pytest.raises(ValueError):
        converged_index(energies, pressures, 1.0, 0.5)


# --------------------------------------------------------------------- next_step

@pytest.mark.parametrize("index, extensions, expected", [
    (3, 0, ("done", 3)),
    (None, 0, ("extend", 1)),        # the first extension of 3 points
    (None, 2, ("extend", 3)),        # the third (max_extra = 3)
])
def test_next_step(index, extensions, expected):
    assert next_step(index, extensions, max_extra=3) == expected


def test_next_step_gives_up():
    action, message = next_step(None, 3, max_extra=3)
    assert action == "failed"
    assert "after 3 extensions of 3 points (max_extra = 3)" in message


# ------------------------------------------- the real Au data quoted in PLAN.md

def simulate(points, start, energy_tol=1.0, pressure_tol=0.5, max_extra=30):
    """Run the rule as the orchestrator will: compute the first `start`
    points, then add EXTRA_POINTS (3) at a time while next_step says "extend".
    points: [(value, energy meV/atom, pressure kbar), ...] in sweep order.
    Returns (chosen value, last value computed)."""
    n, extensions = start, 0
    while True:
        energies = [p[1] for p in points[:n]]
        pressures = [p[2] for p in points[:n]]
        action, result = next_step(converged_index(energies, pressures, energy_tol,
                                                   pressure_tol), extensions, max_extra)
        if action == "done":
            return points[result][0], points[n - 1][0]
        assert action == "extend"
        extensions = result
        n += EXTRA_POINTS


def au_points(folder, names):
    """(value, meV/atom, kbar) of each old Au output."""
    result = []
    for value, name in names:
        out = read_output(OLD / folder / f"{name}.pwo")
        result.append((value, out.energy_per_atom * 1000, out.pressure))
    return result


@pytest.mark.skipif(not OLD.is_dir(), reason="old calculations not available")
def test_au_cutoff_sweep():
    """PLAN.md, section 2: 80 Ry, stopping at 110 Ry (sweep 50, 60, ... from 4 points)."""
    points = au_points("step_1", [(e, f"Au_bulk_fcc_ecut_{e}_alat_7.72696198")
                                  for e in range(50, 160, 10)])
    assert simulate(points, start=4) == (80, 110)


@pytest.mark.skipif(not OLD.is_dir(), reason="old calculations not available")
def test_au_kpoint_sweep():
    """PLAN.md, section 2: sweep 10, 11, ... from 4 points. Adding one point at a
    time (until 2026-12-18) it stopped at k = 20 and chose 16; with 3 points per
    extension (user, 2026-12-18) the sweep stops at 22, and against k = 22 the
    first point with every later one within 1 meV/atom and 0.5 kbar is 19: the
    answer of the rule depends on the last point computed (the k-points of a
    metal oscillate). With the spread rule (until 2026-12-17): 19, stopping at 22."""
    points = au_points("step_2", [(n, f"Au_bulk_fcc_conv_ecut_alat_k_{n}")
                                  for n in range(10, 33)])
    assert simulate(points, start=4) == (19, 22)


# ------------------------------------------------- tolerance in P, energy only

@pytest.mark.parametrize("b, percent, kbar", [(165, 0.1, 1.65), (10, 0.1, 0.1), (100, 0.5, 5.0)])
def test_pressure_tolerance(b, percent, kbar):
    """B tau in kbar: 10 kbar per GPa, percent / 100."""
    assert pressure_tolerance(b, percent) == pytest.approx(kbar)


# The cutoff sweep of prove_XBulk/graphite_novdw_v2, 5_check_p1 (graphite without
# van der Waals at V0, k 14 14 6): 90, 100, ..., 250 Ry. Energies in meV/atom
# from -163917 meV/atom, pressures in kbar, from the real outputs.
GRAPHITE_E = [-0.532, -0.559, -0.606, -0.647, -0.657, -0.662, -0.681, -0.711, -0.736,
              -0.749, -0.752, -0.753, -0.761, -0.777, -0.801, -0.829, -0.855]
GRAPHITE_P = [-0.23, -0.15, -0.18, -0.15, -0.12, -0.14, -0.16, -0.17, -0.16,
              -0.14, -0.13, -0.14, -0.15, -0.18, -0.19, -0.20, -0.19]


def test_energy_only_on_real_graphite():
    """Without a pressure tolerance (float("inf"): before the fit, or no
    volume_percent; workflow.Replay.pressure_tol) the energy decides: 90 Ry,
    whose pressure is within 0.11 kbar of every later point."""
    energies = GRAPHITE_E                                         # meV/atom
    assert converged_index(energies, GRAPHITE_P, 1.0, float("inf")) == 0
    assert max(GRAPHITE_P) - min(GRAPHITE_P) == pytest.approx(0.11)


def test_small_b0_makes_the_pressure_noise_decide_on_real_graphite():
    """The same points with the tolerance of the run: B0 = 1.97 GPa (fit of its
    4_eos_p1) and 0.1 % give 0.0197 kbar, the size of the noise of the pressure
    (pw.x prints it with 2 decimals; 0.01-0.08 kbar from one cutoff to the
    next). With the spread rule no point converged (the failure of
    graphite_novdw_v2, why volume_percent is optional, decision of
    2026-12-15); with the distance from the last point (2026-12-17) the noise
    decides: 220 Ry, the 14th of 17 points, only because its last points
    happen to be within 0.01 kbar of each other."""
    tolerance = pressure_tolerance(1.97, 0.1)
    assert tolerance == pytest.approx(0.0197)
    assert converged_index(GRAPHITE_E, GRAPHITE_P, 1.0, tolerance) == 13
