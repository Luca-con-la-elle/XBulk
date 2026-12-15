"""Tests of XBulk/convergence.py: the convergence rule of the sweeps."""

from pathlib import Path

import pytest

from XBulk.convergence import (converged_index, next_step, pressure_tolerance,
                               probe_modulus)
from XBulk.parser import read_output

# Same folder as in test_parser.py: the old Au calculations, if present
OLD = Path(__file__).resolve().parents[2] / "Au_Interface"


# --------------------------------------------------------------- converged_index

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

@pytest.mark.parametrize("index, n_points, expected", [
    (3, 9, ("done", 3)),
    (None, 9, ("extend", 9)),        # 6 initial + 3 added < 10: one more, number 9
    (None, 15, ("extend", 15)),      # 9 added
])
def test_next_step(index, n_points, expected):
    assert next_step(index, n_points, n_initial=6, max_extra=10) == expected


def test_next_step_gives_up():
    action, message = next_step(None, 16, n_initial=6, max_extra=10)
    assert action == "failed" and "max_extra = 10" in message


# ------------------------------------------- the real Au data quoted in PLAN.md

def simulate(points, start, energy_tol=1.0, pressure_tol=0.5, max_extra=30):
    """Run the rule as the orchestrator will: compute the first `start`
    points, then add one at a time while next_step says "extend".
    points: [(value, energy meV/atom, pressure kbar), ...] in sweep order.
    Returns (chosen value, last value computed)."""
    n = start
    while True:
        energies = [p[1] for p in points[:n]]
        pressures = [p[2] for p in points[:n]]
        action, result = next_step(converged_index(energies, pressures, energy_tol,
                                                   pressure_tol), n, start, max_extra)
        if action == "done":
            return points[result][0], points[n - 1][0]
        assert action == "extend"
        n += 1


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
    """PLAN.md, section 2: k = 19, stopping at k = 22 (sweep 10, 11, ... from 4 points)."""
    points = au_points("step_2", [(n, f"Au_bulk_fcc_conv_ecut_alat_k_{n}")
                                  for n in range(10, 33)])
    assert simulate(points, start=4) == (19, 22)


# ------------------------------------------------- B of the probe, tolerance in P

@pytest.mark.parametrize("b, percent, kbar", [(165, 0.1, 1.65), (10, 0.1, 0.1), (100, 0.5, 5.0)])
def test_pressure_tolerance(b, percent, kbar):
    """B tau in kbar: 10 kbar per GPa, percent / 100."""
    assert pressure_tolerance(b, percent) == pytest.approx(kbar)


def test_probe_modulus_on_birch_murnaghan():
    """Two points at V0 (1 -+ 1 %) of a Birch-Murnaghan P(V) give B0 within
    0.1 %, and a constant offset of P (a Pulay stress) changes nothing."""
    from ase.units import GPa
    from XBulk.eos import birch_murnaghan_pressure
    v0, b0 = 17.0, 166.0
    p = lambda v: birch_murnaghan_pressure(v, v0, b0 * GPa, 5.8) / (GPa / 10)  # noqa: E731
    vm, vp = v0 * 0.99, v0 * 1.01
    assert probe_modulus(vm, p(vm), vp, p(vp)) == pytest.approx(b0, rel=1e-3)
    assert probe_modulus(vm, p(vm) + 7.0, vp, p(vp) + 7.0) == pytest.approx(b0, rel=1e-3)


@pytest.mark.skipif(not OLD.is_dir(), reason="old calculations not available")
def test_probe_modulus_on_real_au():
    """The real Au E(V) of Au_Interface/step_1 (ecut 100, k 16): two neighbouring
    points give B close to the fit's (~ 165-175 GPa with these settings)."""
    outputs = sorted((read_output(p) for p in (OLD / "step_1").glob("*.pwo")),
                     key=lambda o: o.volume or 0)
    outputs = [o for o in outputs if o.volume and o.pressure is not None]
    if len({round(o.volume, 3) for o in outputs}) < 2:
        pytest.skip("no E(V) in step_1")
    a, b = outputs[len(outputs) // 2 - 1], outputs[len(outputs) // 2]
    if abs(b.volume - a.volume) < 1e-6:
        pytest.skip("same volume")
    assert 100 < probe_modulus(a.volume, a.pressure, b.volume, b.pressure) < 250
