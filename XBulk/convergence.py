"""The convergence rule of the cutoff and k-point sweeps (PLAN.md, section 2).

A point of a sweep is converged if:
- at least `min_after` (3) later points have been computed, and
- that point and ALL later ones agree: (largest - smallest) energy per atom
  is below energy_tol (meV/atom) and (largest - smallest) pressure is below
  pressure_tol (kbar, pressure_tolerance).
The chosen value is the FIRST converged point. If there is none, one more
point is added to the sweep (at most max_extra in total), and the rule is
applied again when it has been computed.

Why "all later points" and not two neighbours: in the Au data of
Au_Interface/step_2 the pressure changes by only 0.05 kbar from k = 16 to
k = 18, but at k = 18 it is still 0.59 kbar away from k = 32. On those data
this rule chooses 80 Ry (stopping at 110 Ry) and k = 19 (stopping at k = 22):
tests/test_convergence.py checks it.

The pressure tolerance comes from a tolerance on the VOLUME (pressure_tolerance),
with the bulk modulus measured by XBulk itself (probe_modulus): decision of
2026-12-15, the user does not give B.

Only pure functions (no files, no SLURM): workflow.Replay.sweep reads the outputs with parser.read_output, passes the numbers
here, and acts on the answer of next_step (CutoffSweep.value / KpointSweep.grid give the value of an added
point).
"""

# Relative change of the volume of the two probe calculations (V (1 - PROBE),
# V (1 + PROBE)): large enough that P changes much more than its noise (Au:
# ~33 kbar against < 0.1 kbar), small enough that P(V) is still a straight
# line (the central difference below has an error of order PROBE^2).
PROBE = 0.01


def converged_index(energies, pressures, energy_tol, pressure_tol, min_after=3):
    """Index of the first converged point of a sweep, or None.

    energies:     energy per atom of each point, in meV/atom (any common
                  zero: only differences matter), in the order of the sweep
    pressures:    pressure of each point, kbar, same order
    energy_tol:   meV/atom (config.energy_tol)
    pressure_tol: kbar (workflow.Replay.pressure_tol, from pressure_tolerance)
    min_after:    later points required after a converged one

    Used by workflow.Replay.sweep.
    """
    if len(energies) != len(pressures):
        raise ValueError("energies and pressures must have the same length")
    if any(v is None for v in list(energies) + list(pressures)):
        raise ValueError("every point needs an energy and a pressure")
    # range(n - min_after): only points with at least min_after points after them
    for i in range(len(energies) - min_after):
        # energies[i:] is the point and all later ones; the spread is max - min
        if (max(energies[i:]) - min(energies[i:]) < energy_tol
                and max(pressures[i:]) - min(pressures[i:]) < pressure_tol):
            return i
    return None


def next_step(index, n_points, n_initial, max_extra):
    """What to do with a sweep after converged_index.

    index:     the result of converged_index (None: no converged point)
    n_points:  points computed so far (initial ones + added ones)
    n_initial: points of the initial sweep (nstep + 1)
    max_extra: most points that may be added (config.max_extra)

    Returns one of:
      ("done", index)        the sweep is converged at that point;
      ("extend", n_points)   compute one more point, number n_points (counting
                             from 0: its value is sweep.value(n_points) or
                             sweep.grid(n_points));
      ("failed", message)    max_extra points added and still no convergence.
    Used by workflow.Replay.sweep.
    """
    if index is not None:
        return ("done", index)
    added = n_points - n_initial
    if added < max_extra:
        return ("extend", n_points)
    return ("failed", f"not converged after {added} added points (max_extra = {max_extra}): "
                      "widen the sweep or relax the tolerances")


def probe_modulus(volume_minus, pressure_minus, volume_plus, pressure_plus):
    """Bulk modulus (GPa) from two scf at volumes a little below and above V.

    Derivation:
      1. B = -V dP/dV (definition);
      2. central difference at the mean volume V = (V- + V+) / 2:
         dP/dV ~ (P+ - P-) / (V+ - V-), error of order ((V+ - V-) / V)^2;
      3. B ~ -V (P+ - P-) / (V+ - V-), in kbar; / 10 -> GPa (1 GPa = 10 kbar).
    Why the pressure and not the curvature of E: one derivative less, so two
    points are enough. The Pulay stress of an unconverged cutoff is almost the
    same at the two volumes (same basis size per volume) and cancels in P+ - P-.
    volumes in Angstrom^3 (any common amount of matter), pressures in kbar.
    Used by workflow.Replay.sweep (the probe of the cutoff sweep)."""
    volume = (volume_minus + volume_plus) / 2
    return -volume * (pressure_plus - pressure_minus) / (volume_plus - volume_minus) / 10


def pressure_tolerance(bulk_modulus, volume_percent):
    """Pressure tolerance (kbar) equivalent to a tolerance on the volume.

    Derivation:
      1. near equilibrium P(V) ~ -B (V - V0) / V0, so V0 ~ V (1 + P / B);
      2. two points of a sweep at the same cell, pressures P1, P2:
         their V0 differ by dV0 / V0 ~ (P2 - P1) / B;
      3. |dV0 / V0| < tau  <=>  |P2 - P1| < B tau.
    Units: B in GPa (x 10 -> kbar), tau = volume_percent / 100:
      tolerance [kbar] = 10 B tau = B * volume_percent / 10.
    E.g. Au, 166 GPa, 0.1 %: 1.66 kbar; B = 10 GPa: 0.1 kbar.
    Used by workflow.Replay.pressure_tol (B from probe_modulus, then B0 of the fit)."""
    return bulk_modulus * volume_percent / 10
