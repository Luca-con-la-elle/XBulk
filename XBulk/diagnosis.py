"""The diagnosis of a calculation that failed, for <prefix>_failed.txt
(output.failed_text; user, 2026-12-29). It only describes what the outputs say: what
to change (thresholds, cutoff, mixing, ...) is the user's choice.

The numbers come from the LAST QUARTER of a series (tail): the energies of the
iterations of an scf that did not converge, or the energies and pressures of the
bfgs steps of a relax that did not. For this window:
  mean    the value around which the series is moving;
  sigma   the standard deviation: how wide it still swings around the mean;
  drift   the mean of the second half of the window minus the mean of its first
          half: is the mean itself still moving? Swings around a fixed value give a
          drift much smaller than sigma (a noise floor: more iterations give more of
          the same); a series that is still going somewhere gives one larger than sigma;
  |step|  the mean size of the change from one value to the next.
"""

import math
from dataclasses import dataclass, replace

import numpy as np

from .parser import stagnating

FRACTION = 0.25          # the part of the series that is looked at, from its end
MIN_POINTS = 4           # at least this many values; a shorter series has no statistics


@dataclass(frozen=True)
class Tail:
    """The statistics of the end of a series (module docstring). Made by tail."""
    points: int          # values in the window
    total: int           # values in the series
    mean: float
    sigma: float
    drift: float
    step: float

    @property
    def moving(self):
        """True if the mean is still moving: |drift| > sigma. For a straight line
        drift / sigma = 1.7; for noise around a fixed value it tends to 0."""
        return abs(self.drift) > self.sigma


def tail(values):
    """The Tail of a series, or None with fewer than MIN_POINTS values. Used by scf_lines,
    relax_lines, pressure_lines."""
    if len(values) < MIN_POINTS:
        return None
    points = max(MIN_POINTS, math.ceil(FRACTION * len(values)))
    window = np.array(values[-points:], float)
    half = points // 2
    return Tail(points, len(values), float(window.mean()), float(window.std()),
                float(window[-half:].mean() - window[:half].mean()),
                float(np.abs(np.diff(window)).mean()))


def _energy_lines(values, n_atoms, energy_tol, what):
    """The statistics of a series of energies (eV per cell), in meV/atom, compared
    with energy_meV_atom. what: "scf iterations" or "bfgs steps"."""
    t = tail(values)
    if t is None:
        return [f"  energy: {len(values)} {what} in the output, too few for the statistics"]
    scale = 1000 / (n_atoms or 1)
    sigma, drift, step = t.sigma * scale, t.drift * scale, t.step * scale
    verdict = ("the mean is still moving (|drift| > sigma): it had not settled" if t.moving
               else "it swings around a fixed value (|drift| <= sigma)")
    size = "within" if max(sigma, abs(drift)) <= energy_tol else "ABOVE"
    return [f"  energy, last {t.points} of {t.total} {what}: mean {t.mean:.6f} eV per cell; "
            "in meV/atom:",
            f"    sigma {sigma:.3g}, drift {drift:+.3g}, mean |step| {step:.3g}   "
            f"(energy_meV_atom {energy_tol:g}: {size})",
            f"    {verdict}"]


def no_progress(outputs, maxstep):
    """Is a calculation restarted after every max_seconds still going somewhere? outputs: the
    parser.PwOutput of its jobs, in order. (why, output) if not, None if a restart
    makes sense (user, 2026-12-30; prove_XSurf/limits/surf_Fe_110_soc: 11 jobs, ~40 GPU
    hours, on two scf that could not converge).
    Not going anywhere: no job finished an scf, so all of them worked on the same one; it
    has had at least maxstep (electron_maxstep) iterations in all; and it is stagnating
    (parser.stagnating). An scf that improves goes on for as long as it needs.
    output: the last job as an scf that did not converge, with the energies of the
    iterations of every job, for scf_lines. Used by workflow.Replay.stalled."""
    parts = [o.open_scf for o in outputs]
    if any(o.energies for o in outputs) or None in parts:
        return None
    accuracies = [a for part in parts for a in part.accuracies]
    if len(accuracies) < maxstep or not stagnating(accuracies):
        return None
    threshold = parts[-1].threshold
    why = (f"no progress: {len(parts)} job(s) on the same scf, {len(accuracies)} iterations "
           f"(electron_maxstep {maxstep}), best accuracy {min(accuracies):.1e} Ry"
           + (f", conv_thr {threshold:.1e} Ry" if threshold is not None else "")
           + f"; no gain in the last {len(accuracies) - len(accuracies) // 2} iterations")
    return why, replace(outputs[-1], scf_converged=False,
                        failed_scf_energies=tuple(e for part in parts for e in part.energies))


def scf_lines(output, energy_tol):
    """An scf that did not converge: the statistics of its energies (its iterations and
    accuracy, parser.scf_diagnosis, are already in the cause). [] if every scf converged. Used by lines."""
    if output.scf_converged:
        return []
    return _energy_lines(output.failed_scf_energies, output.n_atoms, energy_tol,
                         "scf iterations")


def relax_lines(output, energy_tol, press_tol):
    """A relax or vc-relax that did not converge: the statistics of the energy, and for
    a vc-relax of the pressure, of its steps (what stopped it, parser.relax_diagnosis,
    is already in the cause). [] otherwise. Used by lines."""
    if output.calculation == "scf" or output.relax_converged:
        return []
    out = _energy_lines(output.energies, output.n_atoms, energy_tol, "bfgs steps")
    if output.calculation.startswith("vc-relax") and len(output.pressures) >= MIN_POINTS:
        out += _pressure_statistics(output.pressures, press_tol)
        if output.calculation == "vc-relax-shape":
            out.append("    (at fixed volume P is not zero and is not a criterion: only its "
                       "swings count)")
    return out


def _pressure_statistics(pressures, press_tol):
    """The statistics of a series of pressures (kbar); [] if it is too short."""
    t = tail(pressures)
    if t is None:
        return []
    return [f"  pressure, last {t.points} of {t.total} values: mean {t.mean:.2f} kbar, "
            f"sigma {t.sigma:.2f}, drift {t.drift:+.2f}, mean |step| {t.step:.2f}   "
            f"(press_conv_thr {press_tol:g}: sigma "
            f"{'within' if t.sigma <= press_tol else 'ABOVE'})"]


def pressure_lines(chain, press_tol):
    """The vc-relaxes 'all' done one after the other whose final scf stays above
    press_conv_thr (workflow.Replay.repeat_vc_relax): chain = [(name, output)].
    A table, then the last one: the pressure of the last bfgs step and that of the
    final scf are of the same cell, computed twice. The final scf builds the plane
    waves again: if their number changed, the difference is (also) the change of the
    basis; if not, it is the noise of the stress with these conv_thr, cutoff and
    grid, and a press_conv_thr below it is met only by chance. Engine mlip: there is
    no final scf, only the table. Used by lines."""
    out = [f"  {'calculation':16s} {'steps':>5s} {'V (A^3)':>10s} {'P last step':>11s} "
           f"{'P final scf':>11s} {'G-vectors':>17s}   (kbar; press_conv_thr {press_tol:g})"]
    for name, o in chain:
        last = f"{o.pressures[-2]:11.2f}" if len(o.pressures) > 1 else f"{'-':>11s}"
        waves = f"{o.g_vectors[0]} -> {o.g_vectors[-1]}" if o.g_vectors else "-"
        out.append(f"  {name:16s} {max(len(o.energies) - 1, 0):5d} {o.volume:10.4f} {last} "
                   f"{o.pressure:11.2f} {waves:>17s}")
    output = chain[-1][1]
    if len(output.pressures) < 2:
        return out
    out += _pressure_statistics(output.pressures, press_tol)
    jump = abs(output.pressures[-1] - output.pressures[-2])
    if len(set(output.g_vectors)) == 1:
        out.append(f"  noise of the pressure: the same cell with the same number of plane waves "
                   f"gives two values {jump:.2f} kbar apart: "
                   + ("press_conv_thr is BELOW this noise" if jump > press_tol else
                      "press_conv_thr is above this noise"))
    else:
        out.append(f"  the final scf differs from the last bfgs step by {jump:.2f} kbar, with "
                   "another number of plane waves: a change of the basis (Pulay stress) and "
                   "noise together")
    return out


def lines(output, energy_tol, press_tol):
    """The diagnosis of one calculation that failed: its scf, its relax; [] when the
    output says nothing more than the cause (a crash, a time limit in an scf).
    output: parser.PwOutput or None (no output). Used by output.failed_text."""
    if output is None:
        return []
    return scf_lines(output, energy_tol) + relax_lines(output, energy_tol, press_tol)
