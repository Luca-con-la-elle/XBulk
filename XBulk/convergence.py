"""The convergence rule of the cutoff and k-point sweeps (PLAN.md, section 2).

A point of a sweep is converged if:
- at least `min_after` (3) later points have been computed, and
- that point and ALL later ones are within the tolerance of the most
  converged one, the last: |E_j - E_last| < energy_tol (meV/atom) and
  |P_j - P_last| < pressure_tol (kbar, pressure_tolerance; infinite = energy
  only) for every j from that point on (user, 2026-12-17; until then the
  spread max - min < tol, stricter by up to a factor 2).
The chosen value is the FIRST converged point. If there is none,
config.EXTRA_POINTS (3) points are added to the sweep with the same step, all
together (one job array, one wait in the queue; user, 2026-12-18), at most
max_extra times, and the rule is applied again when they have been computed.

Why the last point: it is the most converged value computed, the best estimate
of the limit; the difference from it is what the user checks by hand (the
notebooks of Au_Interface). Why all later points and not only the chosen one:
a sweep that oscillates (k-points of a metal) may cross the last value by
chance. Why not two neighbours: in the Au data of
Au_Interface/step_2 the pressure changes by only 0.05 kbar from k = 16 to
k = 18, but at k = 18 it is still 0.59 kbar away from k = 32. On those data
this rule chooses 80 Ry (stopping at 110 Ry) and k = 19 (stopping at k = 22):
tests/test_convergence.py checks it.

The pressure tolerance comes from a tolerance on the VOLUME (pressure_tolerance)
and B0 of the E(V) fit (decision of 2026-12-15, revised the same day): the
sweeps before the fit use the energy alone (B is not known yet; a guess of B
made the criterion unstable), the recheck at V0 and the sweeps after it also
use the pressure, but only if the user gives volume_percent
(workflow.Replay.pressure_tol). The user never gives B.

Only pure functions (no files, no SLURM): workflow.Replay.sweep reads the outputs with parser.read_output, passes the numbers
here, and acts on the answer of next_step (CutoffSweep.value / KpointSweep.grid give the value of an added
point).
"""

from .config import EXTRA_POINTS


def converged_index(energies, pressures, energy_tol, pressure_tol, min_after=3):
    """Index of the first converged point of a sweep, or None.

    energies:     energy per atom of each point, in meV/atom (any common
                  zero: only differences matter), in the order of the sweep
    pressures:    pressure of each point, kbar, same order
    energy_tol:   meV/atom (config.energy_tol)
    pressure_tol: kbar (workflow.Replay.pressure_tol, from pressure_tolerance);
                  float("inf"): only the energy decides
    min_after:    later points required after a converged one

    Used by workflow.Replay.sweep.
    """
    if len(energies) != len(pressures):
        raise ValueError("energies and pressures must have the same length")
    if any(v is None for v in list(energies) + list(pressures)):
        raise ValueError("every point needs an energy and a pressure")
    # range(n - min_after): only points with at least min_after points after them
    for i in range(len(energies) - min_after):
        # the point and every later one within the tolerance of the last
        if (all(abs(e - energies[-1]) < energy_tol for e in energies[i:])
                and all(abs(p - pressures[-1]) < pressure_tol for p in pressures[i:])):
            return i
    return None


def next_step(index, extensions, max_extra):
    """What to do with a sweep after converged_index.
    index:      the result of converged_index (None: no converged point)
    extensions: extensions of the sweep already made (0 for the initial sweep)
    max_extra:  most extensions (config.max_extra)
    Returns one of:
      ("done", index)          the sweep is converged at that point;
      ("extend", extensions + 1)  add config.EXTRA_POINTS points with the same
                               step, computed together (one job array: one wait
                               in the queue; user, 2026-12-18, as XSurf);
      ("failed", message)      max_extra extensions made and still no convergence.
    Used by workflow.Replay.sweep.
    """
    if index is not None:
        return ("done", index)
    if extensions < max_extra:
        return ("extend", extensions + 1)
    return ("failed", f"not converged after {extensions} extensions of {EXTRA_POINTS} points "
                      f"(max_extra = {max_extra}): widen the sweep or relax the tolerances")


def pressure_tolerance(bulk_modulus, volume_percent):
    """Pressure tolerance (kbar) equivalent to a tolerance on the volume.

    Derivation:
      1. near equilibrium P(V) ~ -B (V - V0) / V0, so V0 ~ V (1 + P / B);
      2. two points of a sweep at the same cell, pressures P1, P2:
         their V0 differ by dV0 / V0 ~ (P2 - P1) / B;
      3. |dV0 / V0| < tau  <=>  |P2 - P1| < B tau.
    Units: B in GPa (x 10 -> kbar), tau = volume_percent / 100:
      tolerance [kbar] = 10 B tau = B * volume_percent / 10.
    E.g. Au, 166 GPa, 0.1 %: 1.66 kbar; B = 10 GPa: 0.1 kbar; graphite
    without van der Waals, B0 ~ 3 GPa: 0.03 kbar, below the numerical noise of
    the pressure (prove_XBulk/graphite_novdw_v2): why volume_percent is optional.
    Used by workflow.Replay.pressure_tol (B0 of the fit) and output.text."""
    return bulk_modulus * volume_percent / 10
