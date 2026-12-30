"""The results file of a run: <run folder>/<prefix>_results.txt.

Written once, when the walk of workflow.py reaches its end (workflow.advance,
before "DONE" in the log). Plain text, for a person to read:
  1. the run: the version of XBulk that wrote the file (code_version), mode,
     crystal, pseudopotentials, and the magnetization of the
     crystal at V0 with a note on the rule of PLAN.md (magnetization_lines);
  2. the equilibrium at V0, from the Birch-Murnaghan fit: V0, E0, B0, B0' with
     their errors, and the lattice parameters and atoms of the structure at V0
     (the result of the calculations at V0; for mode scf the input cell scaled);
  3. the cohesive energy (workflow.Result.cohesive) with its cutoff and k-point
     errors, and the isolated atoms (energies, magnetization found by pw.x,
     flagged if it is not your value: MOMENT_TOLERANCE, fixed in collinear;
     NONCOLLINEAR_TOLERANCE, expected in noncollinear, where it is free);
  4. the errors compared with the convergence tolerances: rms of the E(V)
     energies (meV/atom) with energy_meV_atom; as volume errors dV/V = dP/B0
     (convergence.pressure_tolerance), the largest difference between pw.x's
     pressure and the fit's, and the pressure differences of the last recheck
     at V0 (cutoff, k-points), compared with volume_percent only if the user
     gives it (otherwise the pressure is only reported, decision of 2026-12-15).
     What to do with them is the user's choice;
  5. the E(V) points;
  6. the plots (plots.write: their folder and number, or why they were not made)
     and the cost (cost_lines: elapsed, running and compute time per phase);
  7. every convergence parameter: cutoff, ecutrho and dual (with what the
     pseudopotential files suggest: upf_note), grid and its spacings, the most
     converged values computed, tolerances, max_extra, pw.x thresholds, passes.

Engine mlip (user, 2026-12-22): mlip_text, the same sections without what
belongs to pw.x (pseudopotentials, cutoff, k-points, convergence of the
parameters, magnetism), with the model (model_record: from the outputs) and the
isolated atom as the model gives it (its reference energy E0).

A run that stops writes <prefix>_failed.txt instead (failed_text).

The UPF files are read here and only here, and only for the notes on dual
(decision of 2026-12-12) and on spin and relativity (relativity_lines): nothing
of the calculation depends on them.
"""

import json
import re
import subprocess
import time
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np

from .config import ANGLES, EXTRA_POINTS, by_tag, element_of, start_moments
from . import log as run_log
from . import diagnosis, mlip
from .convergence import pressure_tolerance
from .kpoints import spacings
from .parser import run_interval
from .structure import build_atoms, image_distance, isolated_atom

# Bohr magnetons: a moment found by pw.x farther than this from the fixed one
# (isolated_atoms.tot_magnetization) is flagged in the results file (text).
MOMENT_TOLERANCE = 0.05
# Bohr magnetons: in noncollinear the moment of an isolated atom is free
# (workflow.Replay.calc_config); with integer occupations it is Hund's value
# (prove_XBulk/smearing_tests: Au 1.000, C 2.000; Ni 1.985-1.996 with spin-orbit;
# with the old smearing Au was 0.93); a collapse to another state (Au v2: 0.05)
# is far beyond this. Used by text.
NONCOLLINEAR_TOLERANCE = 0.25

# Bohr magnetons per cell: an absolute magnetization below this, after a start
# with some starting_magnetization, means that the moment vanished: the crystal
# is non-magnetic with these settings (magnetization_lines; user, 2026-12-15).
# The order of MOMENT_TOLERANCE; a real moment is tenths of a Bohr magneton or more.
VANISHED_MOMENT = 0.05

# An antiferromagnetic start (compensated_start) should end with total
# magnetization ~0; a total above this fraction of the absolute one means that
# the order was lost, the moments are mostly parallel (order_lines, only
# without the moments per atom; user, 2026-12-21). 1 = a perfect ferromagnet, 0 = a perfect antiferromagnet.
LOST_ORDER = 0.5

# Usual ecutrho / ecutwfc per kind of pseudopotential (UPF pseudo_type).
USUAL_DUAL = {"NC": "4", "SL": "4", "US": "8-12", "PAW": "8-12"}


def upf_note(path):
    """What a UPF file says about its cutoffs, in one line: its kind
    (pseudo_type, or the old UPF v1 header) with the usual dual, and the
    suggested cutoffs if the file gives them ("Suggested minimum cutoff for
    wavefunctions / charge density" of PP_INFO, else wfc_cutoff / rho_cutoff
    of PP_HEADER when wfc_cutoff is there and > 0). Used by write."""
    try:
        text = path.read_text(errors="replace")
    except OSError as error:
        return f"{path.name}: not readable ({error.strerror})"
    kind = re.search(r'pseudo_type\s*=\s*"\s*(\w+)', text)
    if kind is None:                                   # UPF v1: "  US  ..." in PP_HEADER
        kind = re.search(r"<PP_HEADER>\s*\n.*\n\s*(NC|US|PAW|SL)\b", text)
    kind = kind[1].upper() if kind else "?"
    note = f"{path.name}: {kind}"
    if kind in USUAL_DUAL:
        note += f" (usual dual {USUAL_DUAL[kind]})"
    wfc = re.search(r"Suggested minimum cutoff for wavefunctions:\s*([\d.]+)", text)
    rho = re.search(r"Suggested minimum cutoff for charge density:\s*([\d.]+)", text)
    if wfc is None:
        header_wfc = re.search(r'wfc_cutoff\s*=\s*"\s*([-+\d.eEdD]+)', text)
        header_rho = re.search(r'rho_cutoff\s*=\s*"\s*([-+\d.eEdD]+)', text)
        if header_wfc and float(header_wfc[1].replace("D", "e")) > 0:
            wfc, rho = header_wfc, header_rho
    if wfc is None:
        return note + "; no suggested cutoffs in the file"
    ecut = float(wfc[1].replace("D", "e"))
    note += f"; suggested ecutwfc {ecut:g} Ry"
    if rho is not None:
        ecutrho = float(rho[1].replace("D", "e"))
        note += f", ecutrho {ecutrho:g} Ry (dual {ecutrho / ecut:.1f})"
    return note


# What a UPF file says of its relativity -> how the results file calls it
RELATIVITY = {"no": "non-relativistic (nr)", "scalar": "scalar relativistic (sr)",
              "full": "fully relativistic (fr)"}


def upf_relativity(path):
    """"no", "scalar" or "full" (spin-orbit) from a UPF file, or None if it cannot be
    read or does not say: has_so and relativistic of PP_HEADER (UPF v2), else
    PP_ADDINFO (UPF v1, only with spin-orbit) or the words of PP_INFO. Used by
    relativity_lines."""
    try:
        text = path.read_text(errors="replace")
    except OSError:
        return None
    if re.search(r'has_so\s*=\s*"\s*\.?T', text, re.I) or "<PP_ADDINFO>" in text:
        return "full"
    kind = re.search(r'relativistic\s*=\s*"\s*(\w+)', text) or \
        re.search(r"generated with an? (\w+)[- ]relativistic", text, re.I)
    kind = kind[1].lower() if kind else None
    return {"non": "no", "nonrelativistic": "no", "fully": "full"}.get(kind, kind) \
        if kind in ("no", "non", "nonrelativistic", "scalar", "full", "fully") else None


def relativity_lines(config):
    """Do the spin of the run and its pseudopotentials go together? Always written
    (user, 2026-12-29), and only a note: nr or sr <-> spin none or collinear, fr <->
    spin noncollinear (XBulk's noncollinear always asks for spin-orbit, lspinorb).
    Why: with fr pseudopotentials and spin none every scf of lim_Au_minimal crashed
    in c_bands. Used by settings_lines."""
    out = ["spin and pseudopotentials (the rule: nr or sr with spin none / collinear, fr with "
           "spin noncollinear):"]
    for element in config.elements:
        name = config.pseudos[element]
        kind = upf_relativity(config.pseudo_dir / name)
        if kind is None:
            verdict = "relativity not found in the file: check it"
        elif (kind == "full") == (config.spin == "noncollinear"):
            verdict = f"{RELATIVITY[kind]}, spin {config.spin}: compatible"
        else:
            verdict = f"NOTE: {RELATIVITY[kind]} with spin {config.spin}: NOT compatible"
        out.append(f"  {element} {name}: {verdict}")
    return out


def _check(value, tolerance):
    """"within" or "ABOVE" a tolerance."""
    return "within" if abs(value) <= tolerance else "ABOVE"


def _volume_error(dp, b0, volume_tol):
    """A pressure difference dp (kbar) as a volume error dV/V = dP/B0 in %
    (B0 in GPa, 1 GPa = 10 kbar; convergence.pressure_tolerance), with its
    judgement against volume_tol (%) if the user gives it. Used by text."""
    percent = abs(dp) / (10 * b0) * 100
    note = "" if volume_tol is None else \
        f"   tolerance {volume_tol:g} %   {_check(percent, volume_tol)}"
    return f"{abs(dp):8.4f} kbar = {percent:.3f} % of V0{note}"


def compensated_start(config):
    """True if the starting moments are those of an antiferromagnet: not all
    zero, and summing to zero over the atoms of EACH element (vectors with
    magnetization_angles in noncollinear, signs along z otherwise). Per element
    because starting_magnetization is a fraction of the valence electrons: values
    of different elements are different moments and do not cancel. A ferromagnet
    or a ferrimagnet is False. Used by order_lines."""
    moments = start_moments(config)
    sums = {}
    for tag, _ in config.structure.positions if moments else ():
        element = element_of(tag)
        sums[element] = sums.get(element, 0.0) + np.atleast_1d(moments[tag])
    return bool(moments) and all(np.linalg.norm(total) < 1e-6 for total in sums.values())


def changed_order(species, sites, moments):
    """How the moments of the atoms (sites: parser.PwOutput.site_moments) differ from
    the order of the start (moments: config.start_moments, by tag). Returns
    (turned, vanished), numbers of atoms from 1, only atoms that started magnetic:
    - vanished: |m| < VANISHED_MOMENT;
    - turned: atoms whose moment is parallel to one it should be opposite to, or
      the contrary. Only RELATIVE orientations count (the sign of m_i . m_j against
      s_i . s_j): with every spin reversed, or all turned together as spin-orbit can
      do, the order is the same. Reference: the atom that agrees with most others.
    As XSurf's. Used by order_lines."""
    start = np.array([np.atleast_1d(moments[s]) for s in species], float)
    found = np.array([np.atleast_1d(m) for m in sites], float)
    magnetic = np.linalg.norm(start, axis=1) > 0
    alive = magnetic & (np.linalg.norm(found, axis=1) >= VANISHED_MOMENT)
    vanished = [int(i) + 1 for i in np.flatnonzero(magnetic & ~alive)]
    index = np.flatnonzero(alive)
    if len(index) < 2:
        return [], vanished
    wanted, real = start[index] @ start[index].T, found[index] @ found[index].T
    agree = wanted * real >= 0                      # perpendicular at the start: anything goes
    reference = int(np.argmax(agree.sum(axis=1)))
    return [int(i) + 1 for i, ok in zip(index, agree[reference]) if not ok], vanished


def order_lines(config, result):
    """The NOTEs on the magnetic state of every calculation of the crystal
    (Result.magnetic_states: sweeps, relaxes, E(V), rechecks), a list of lines, []
    if they all have the state of the start (user, 2026-12-21). The energies of a
    sweep or of an E(V) that mix two magnetic states are not one curve: a kink in
    the fit, a wrong B0.
    - tags (or an antiferromagnet): atoms turned against the others, or without
      moment (changed_order); without the moments per atom in the output, the total
      magnetization of an antiferromagnet (LOST_ORDER);
    - any magnetic start: calculations with no moment at all while others have
      one (e.g. the small volumes of an E(V), where the bands are wider).
    A crystal without moment everywhere is magnetization_lines' NOTE. Used by text."""
    moments = start_moments(config)
    states = result.magnetic_states
    if not moments or not any((s.absolute or 0.0) >= VANISHED_MOMENT for s in states):
        return []
    species = [tag for tag, _ in config.structure.positions]
    antiferromagnet = compensated_start(config)
    ordered = antiferromagnet or config.species != config.elements
    lost, dead = [], []
    for state in states:
        where = f"  {state.phase}/{state.name}"
        if state.absolute is not None and state.absolute < VANISHED_MOMENT:
            dead.append(f"{where}: no moment at all")
        elif ordered and state.sites is not None:
            turned, vanished = changed_order(species, state.sites, moments)
            if turned:
                lost.append(f"{where}: atoms {', '.join(map(str, turned))} against the others")
            if vanished:
                dead.append(f"{where}: atoms {', '.join(map(str, vanished))}")
        elif antiferromagnet and state.absolute and state.total is not None \
                and state.total > LOST_ORDER * state.absolute:
            lost.append(f"{where}: total {state.total:.2f} of {state.absolute:.2f}")
    lines = []
    if lost:
        lines += ["NOTE: the magnetic order of the start was LOST in the calculations below: their "
                  "energies are those of another state (in an E(V) or a sweep they spoil the "
                  "whole curve):"] + lost
    if dead:
        lines += [f"NOTE: moments vanished (< {VANISHED_MOMENT:g} Bohr mag) in:"] + dead
    return lines


def site_lines(config, sites):
    """The moments per atom of the crystal at V0 (Result.crystal_sites), in the order
    of the positions; [] if there is nothing magnetic. Used by text."""
    if sites is None or max(np.linalg.norm(np.atleast_1d(m)) for m in sites) < VANISHED_MOMENT:
        return []
    lines = ["magnetic moments per atom at V0 (Bohr mag, integrated by pw.x on a sphere: their "
             "sum is not exactly the total):"]
    for i, ((tag, _), m) in enumerate(zip(config.structure.positions, sites), start=1):
        value = f"{m:+9.4f}" if np.ndim(m) == 0 else \
            " ".join(f"{x:+9.4f}" for x in m) + f"   |m| {np.linalg.norm(m):.4f}"
        lines.append(f"  atom {i:3d}  {tag:3s} {value}")
    return lines


def magnetization_lines(spin, starting_magnetization, absolute, what="the crystal",
                        total=None):
    """The lines on the magnetization of `what` for the results file: its
    absolute magnetization and a note from the rule of PLAN.md (user,
    2026-12-15). The rule: in doubt, start magnetic. A start with every
    starting_magnetization 0 is not a starting point but a constraint (pw.x
    then has no magnetization density in noncollinear, and in collinear the
    two spins stay equal): a magnetic state can never appear. A magnetic start
    can lose its moment; if it did, the system is non-magnetic with these
    settings, and the same result comes faster without the magnetization.
    spin: config.spin; absolute: Bohr mag. per cell or None (not computed).
    total: the total magnetization (its length in noncollinear), written if given.
    The magnetic order: order_lines.
    [] for spin none. Used by text (and by XSurf's output, copied)."""
    if spin == "none":
        return []
    started = any(value for value in starting_magnetization.values())
    if not started:
        return [f"magnetization of {what}: not computed (every starting_magnetization 0: "
                "non-magnetic by construction, a magnetic state cannot appear)"]
    if absolute is None:
        return [f"magnetization of {what}: ? (not found in the pw.x output)"]
    lines = [f"magnetization of {what}: absolute {absolute:.2f} Bohr mag per cell"
             + (f", total {total:.2f}" if total is not None else "")]
    if absolute < VANISHED_MOMENT:
        faster = ("starting_magnetization 0 (no magnetization density, time reversal: "
                  "~10x faster, and no scf noise of m(r) in a vacuum)"
                  if spin == "noncollinear" else "spin: none (about 2x faster)")
        lines.append(f"NOTE: the magnetization vanished (absolute < {VANISHED_MOMENT:g}): "
                     f"{what} is non-magnetic with these settings. Starting magnetic was "
                     f"right (in doubt, start magnetic); for this system {faster} gives the "
                     "same result.")
    return lines


def code_version():
    """The version of XBulk that runs, for the results file (text): the package
    version (pyproject.toml) and, when the package is a git clone, the branch,
    the commit and its date, and "uncommitted changes" if tracked files differ
    from it. E.g. "XBulk 0.1.0, git slim 41c3058 (2026-12-16)".

    Why (user, 2026-12-16): results computed by different versions of the code
    (the same prefix run again after a git pull, a clone on another cluster)
    must not be confused. Note: it is the version that WROTE the file; the
    calculations of a long run may have been submitted by an earlier one (the
    daemon follows the code: daemon.code_mtime). Never raises: without git, or
    outside a clone, only the package version.
    """
    try:
        text = f"XBulk {version('xbulk')}"
    except PackageNotFoundError:            # run from the sources, not installed
        text = "XBulk (version unknown)"
    folder = Path(__file__).resolve().parent

    def git(*args):
        result = subprocess.run(["git", "-C", str(folder), *args], capture_output=True,
                                text=True, timeout=10)
        if result.returncode != 0:
            raise OSError(result.stderr)
        return result.stdout.strip()

    try:
        commit = git("log", "-1", "--format=%h (%cd)", "--date=short")
        branch = git("rev-parse", "--abbrev-ref", "HEAD")
        dirty = git("status", "--porcelain", "--untracked-files=no")
    except (OSError, subprocess.SubprocessError):
        return text
    return f"{text}, git {branch} {commit}" + (", uncommitted changes" if dirty else "")


def _union(intervals):
    """Seconds covered by at least one of the intervals [(start, end)]: the
    time with at least one pw.x run active (parallel runs counted once)."""
    total, current = 0.0, None
    for start, end in sorted(intervals):
        if current is None or start > current[1]:
            if current is not None:
                total += (current[1] - current[0]).total_seconds()
            current = [start, end]
        else:
            current[1] = max(current[1], end)
    if current is not None:
        total += (current[1] - current[0]).total_seconds()
    return total


def cost_lines(config, log_path=None):
    """The cost of the run, per phase and in all (user, 2026-12-17: the
    calculations of a phase run in parallel, so its time is not the sum):
      elapsed  first SUBMIT of the phase (log.times) -> end of its last pw.x
               run: the time to solution, queue included;
      running  the union of the [start, end] of its pw.x runs (parser.run_interval;
               every .pwo and .part<k>.pwo is one run): time with one running;
      compute  the sum of the pw.x runs: what the allocation pays (x the GPUs or
               cores the job script asks for).
    The run's line: elapsed from the first RUN START.
    Engine mlip: the same from the .mlo outputs (mlip.run_interval: the times
    written by mlip.compute); the calculations of a group run one after the
    other in one task, so there running = compute. Used by text and mlip_text."""
    folder = Path(config.run_folder)
    started, submits = run_log.times(config.prefix, log_path)
    phases = {}                            # phase -> [(start, end)], calculations, parts
    approximate = False
    engine = "mlip" if config.engine == "mlip" else "pw.x"
    pattern, interval = (f"*/*/*{mlip.OUTPUT}", mlip.run_interval) if engine == "mlip" \
        else ("*/*/*.pwo", run_interval)
    for pwo in folder.glob(pattern):
        phase = pwo.parent.parent.name
        begin, end, approx = interval(pwo)
        if begin is None:
            continue
        approximate |= approx
        runs, calcs, parts = phases.setdefault(phase, ([], set(), [0]))
        runs.append((begin, end))
        calcs.add(pwo.parent.name)
        parts[0] += ".part" in pwo.name
    if not phases:
        return []
    order = sorted(phases, key=lambda ph: min(s for s, _ in phases[ph][0]))
    clock = lambda seconds: f"{duration(seconds):>10s}"      # noqa: E731
    out = ["", f"== Cost (time of the {engine} runs, h:mm:ss) ==",
           f"{'phase':14s} {'calcs':>5s} {'restarts':>8s} {'elapsed':>10s} {'running':>10s} "
           f"{'compute':>10s}"]
    every = []
    for phase in order:
        runs, calcs, parts = phases[phase]
        every += runs
        last = max(e for _, e in runs)
        first = submits.get(phase, min(s for s, _ in runs))
        out.append(f"{phase:14s} {len(calcs):5d} {parts[0]:8d} "
                   f"{clock((last - first).total_seconds())} {clock(_union(runs))} "
                   f"{clock(sum((e - s).total_seconds() for s, e in runs))}")
    last = max(e for _, e in every)
    first = started or min(s for s, _ in every)
    out.append(f"{'run':14s} {sum(len(phases[p][1]) for p in order):5d} "
               f"{sum(phases[p][2][0] for p in order):8d} "
               f"{clock((last - first).total_seconds())} {clock(_union(every))} "
               f"{clock(sum((e - s).total_seconds() for s, e in every))}")
    out.append("elapsed: first submission -> last end (queue included; the run: from RUN "
               f"START, pauses after a FAILED too); running: at least one {engine} run active; "
               "compute: sum of the runs (x the resources of your job script)")
    if approximate:
        out.append("~ some run has no end stamp (killed or still running): it ends at the "
                   "time its output was last written")
    return out


def duration(seconds):
    """Seconds as hours:minutes:seconds, e.g. 3725.4 -> "1:02:05" (user,
    2026-12-22: minutes and seconds too, not only hours with 2 decimals, which
    showed 0.00 for the short calculations of the engine mlip). Hours are not
    limited to 24 ("26:00:00"). Rounded to the second. Used by cost_lines."""
    total = int(round(seconds))
    return f"{total // 3600}:{total % 3600 // 60:02d}:{total % 60:02d}"


def plots_line(made):
    """One line on the plots: their folder and how many, or why not made."""
    if isinstance(made, str):
        return f"plots: {made}"
    if not made:
        return "plots: none (no complete sweep or fit)"
    return f"plots: {Path(made[0]).parent}  ({len(made)} files)"


def equilibrium_lines(result):
    """Section 2 of the results file: the Birch-Murnaghan fit (V0, E0, B0, B0')
    and the structure at V0. The same for both engines. Used by text and
    mlip_text."""
    fit, n = result.fit, result.n_atoms
    structure = result.structure
    atoms = build_atoms(structure)
    out = []
    add = out.append
    add("\n== Equilibrium (Birch-Murnaghan fit) ==")
    add(f"V0  = {fit.v0:.4f} +- {fit.v0_error:.4f} A^3 per cell"
        f"   ({fit.v0 / n:.4f} A^3/atom)")
    add(f"E0  = {fit.e0:.6f} +- {fit.e0_error:.6f} eV per cell   ({fit.e0 / n:.6f} eV/atom)")
    add(f"B0  = {fit.b0:.2f} +- {fit.b0_error:.2f} GPa")
    add(f"B0' = {fit.b0_prime:.3f} +- {fit.b0_prime_error:.3f}")
    if not fit.inside:
        add("NOTE: V0 is outside the computed volumes (an extrapolation): choose a centre "
            "closer to it")
    add("structure at V0:")
    if structure.bravais is not None:
        add(f"  bravais {structure.bravais}: " + ", ".join(
            f"{k} = {v:.3f} deg" if k in ANGLES else f"{k} = {v:.5f} A"
            for k, v in structure.parameters.items()))
    add("  primitive vectors (A):")
    for row in atoms.cell.array:
        add("    " + "  ".join(f"{x:12.6f}" for x in row))
    add("  atoms (crystal coordinates):")
    for symbol, x in zip([tag for tag, _ in structure.positions], atoms.get_scaled_positions()):
        add(f"    {symbol:3s}" + "".join(f"{c:12.6f}" for c in x))
    return out


def eos_lines(result):
    """Section 5: the E(V) points (with the absolute magnetization of each, if
    the crystal has one). The same for both engines. Used by text and
    mlip_text."""
    fit, n = result.fit, result.n_atoms
    structure = result.structure
    atoms = build_atoms(structure)
    out = []
    add = out.append
    add("\n== E(V) points ==")
    # the absolute magnetization of each point, if the crystal has one: a jump with
    # the volume (a moment that collapses) is a kink in the E(V)
    magnetic = any((m or 0.0) >= VANISHED_MOMENT for m in result.eos_magnetizations)
    add(f"{'V (A^3/cell)':>14s} {'E (eV/cell)':>16s} {'P (kbar)':>10s} {'P - P_fit':>10s}"
        + (f" {'abs. mag.':>10s}" if magnetic else ""))
    moments = result.eos_magnetizations if magnetic else (None,) * len(result.volumes)
    for v, e, p, d, m in sorted(zip(result.volumes, result.energies, result.pressures,
                                    result.deviation, moments), key=lambda row: row[0]):
        add(f"{v:14.4f} {e:16.6f} {p:10.3f} {d:10.3f}" + (f" {m:10.2f}" if m is not None else ""))
    return out


def text(config, result, plots=None):
    """The text of the results file (see the module docstring); engine mlip:
    mlip_text. Used by write."""
    if config.engine == "mlip":
        return mlip_text(config, result, plots)
    out = [f"XBulk results: {config.prefix}    ({time.strftime('%Y-%m-%d %H:%M')})",
           f"written by: {code_version()}", f"input: {config.source}"]
    out += settings_lines(config) + crystal_lines(config, result)
    # the plots and the cost (both after everything else: they describe the run)
    out += ["", plots_line(plots) if plots is not None else "plots: XBulk plot <file>.yaml"]
    return "\n".join(out + cost_lines(config)) + "\n"


def settings_lines(config):
    """Mode, spin, pseudopotentials (with relativity_lines) and species of a run of
    pw.x. Used by text and failed_text."""
    out = []
    add = out.append
    add(f"mode: {config.mode}    spin: {config.spin}    "
        f"atoms per cell: {len(config.structure.positions)}")
    add("pseudopotentials: " + ", ".join(f"{e} {config.pseudos[e]}" for e in config.elements)
        + f"  (folder {config.pseudo_dir})")
    out.extend(relativity_lines(config))
    if config.species != config.elements:
        # tags (config.TAG): one pw.x species each, in this order (index i of
        # starting_magnetization(i), angle1(i), angle2(i))
        def describe(i, tag):
            start = by_tag(config.starting_magnetization, tag)
            angles = by_tag(config.magnetization_angles, tag)
            text = f"{i} {tag} ({element_of(tag)}"
            text += f", start {start:g}" if start is not None else ""
            text += (f", angles {angles[0]:g} {angles[1]:g}"
                     if angles is not None and config.spin == "noncollinear" else "")
            return text + ")"
        add("species (tags): " + ", ".join(describe(i, tag) for i, tag in
                                           enumerate(config.species, start=1)))
    return out


def crystal_lines(config, result):
    """Every section on the results of a run of pw.x, from the magnetization at V0
    to the convergence parameters. An isolated atom missing from
    result.atom_energies (failed_text: its calculation failed) is said in its place.
    Used by text and failed_text."""
    fit, n = result.fit, result.n_atoms
    structure = result.structure
    atoms = build_atoms(structure)
    out = []
    add = out.append
    for line in magnetization_lines(config.spin, config.starting_magnetization,
                                    result.crystal_magnetization, "the crystal at V0",
                                    result.crystal_total):
        add(line)
    for line in site_lines(config, result.crystal_sites) + order_lines(config, result):
        add(line)

    out.extend(equilibrium_lines(result))

    # the energies of the atoms at the chosen cutoff and at the most converged one;
    # None where the calculation failed (only in failed_text)
    found = {e: result.atom_energies.get(e, (None, None)) for e in config.elements}
    add("\n== Cohesive energy ==")
    if any(chosen is None for chosen, _ in found.values()):
        add("NOTE: not computed: an isolated atom failed at the chosen cutoff (see the cause above)")
    else:
        coh = result.cohesive_energy(result.bulk_energies[0])
        add(f"E_coh = (E_bulk - sum_i n_i E_atom,i) / N = {coh:.4f} eV/atom"
            "   (negative: the crystal is bound)")
        add("  E_bulk: scf at the structure at V0; crystal and atoms at the chosen cutoff")
        if any(best is None for _, best in found.values()):
            add(f"  NOTE: cutoff error not computed: an isolated atom failed at "
                f"{result.ecut_max:g} Ry (see the cause above)")
        else:
            error = result.cohesive_energy(result.bulk_energies[1], 1) - coh
            add(f"  cutoff error:  {error * 1000:+.2f} meV/atom   (both at {result.ecut_max:g} Ry)")
        k_max = " ".join(str(k) for k in result.kpoints_max)
        k_error = (result.bulk_energies[2] - result.bulk_energies[0]) / n
        add(f"  k-point error: {k_error * 1000:+.2f} meV/atom   (crystal at {k_max})")
        add(f"  with E0 of the fit instead of the scf: "
            f"{result.cohesive_energy(fit.e0):.4f} eV/atom")
    box = isolated_atom(config.elements[0], config.atom_distance)
    cell = build_atoms(box).cell
    sides = " x ".join(f"{box.parameters[k]:.2f}" for k in ("a", "b", "c"))
    spin = "noncollinear" if config.spin == "noncollinear" else "nspin = 2"
    add(f"isolated atoms: orthorhombic box {sides} A ({cell.volume:.1f} A^3), "
        f"{image_distance(cell.array):.2f} A between images; Gamma only, nosym, {spin}")
    scf = ", ".join(f"{k} = {v:g}" if isinstance(v, float) else f"{k} = {v}"
                    for k, v in config.atom_electrons.items())
    add(f"  integer occupations (occupations = 'fixed', no smearing); scf of the atoms: {scf}")
    add("  (the box is NOT converged: try a larger isolated_atoms.image_distance to check)")
    for element in config.elements:
        e_chosen, e_max = (f"{e:.6f}" if e is not None else "FAILED" for e in found[element])
        moment = result.atom_magnetizations.get(element)
        value = "?" if moment is None else f"{moment:.2f}"
        fixed = config.atom_moment[element]
        if config.spin == "noncollinear":
            # free moment, your value is the expected one (workflow.Replay.calc_config)
            how = f"free, noncollinear; expected {fixed:g}"
            if moment is not None and abs(abs(moment) - abs(fixed)) > NONCOLLINEAR_TOLERANCE:
                how += "; NOT the expected one: another magnetic state? check the .pwo"
        else:
            how = f"fixed by your tot_magnetization {fixed:g}"
            # pw.x may not apply the constraint: then the moment it found
            # differs from the fixed one, and the user must know
            if moment is not None and abs(abs(moment) - abs(fixed)) > MOMENT_TOLERANCE:
                how += "; NOT the fixed one: pw.x did not apply tot_magnetization, check the .pwo"
        add(f"  {element:3s} x {result.composition[element]}: E = {e_chosen} eV "
            f"({e_max} at {result.ecut_max:g} Ry); magnetization {value} Bohr mag ({how})")

    rms = fit.rms / n
    deviation = max(abs(d) for d in result.deviation)
    chosen, best_ecut, best_k = result.bulk_pressures
    add("\n== Errors vs the convergence tolerances ==")
    add(f"rms of E - E_fit:        {rms:8.4f} meV/atom   tolerance {config.energy_tol:g}"
        f"   {_check(rms, config.energy_tol)}")
    add(f"pressure differences as volume errors, dV/V = dP / B0 (B0 = {fit.b0:.2f} GPa)"
        + ("" if config.volume_tol is not None else
           ": only reported (no volume_percent in the input)"))
    grids = f"{' '.join(map(str, result.kpoints))} vs {' '.join(map(str, result.kpoints_max))}"
    rows = [("largest |P_pw - P_fit|:", deviation),
            (f"recheck at V0, cutoff {result.ecut:g} vs {result.ecut_max:g} Ry:", best_ecut - chosen),
            (f"recheck at V0, k {grids}:", best_k - chosen)]
    width = max(len(label) for label, _ in rows)
    for label, dp in rows:                         # aligned labels
        add(f"  {label:<{width}s} {_volume_error(dp, fit.b0, config.volume_tol)}")

    out.extend(eos_lines(result))

    add("\n== Convergence parameters ==")
    add(f"ecutwfc  = {result.ecut:g} Ry   (most converged computed: {result.ecut_max:g} Ry)")
    add(f"ecutrho  = {config.dual * result.ecut:g} Ry   (dual = {config.dual:g}, your choice)")
    for element in config.elements:
        add(f"  note: {upf_note(config.pseudo_dir / config.pseudos[element])}")
    grid = " ".join(str(k) for k in result.kpoints)
    best = " ".join(str(k) for k in result.kpoints_max)
    add(f"k-points = {grid}, no shift   (most converged computed: {best})")
    add("  spacings at V0: " + ", ".join(f"{s:.4f}" for s in
                                         spacings(atoms.cell.array, result.kpoints))
        + " 1/A")
    add(f"tolerances: {config.energy_tol:g} meV/atom (every sweep and recheck);"
        f"  max_extra = {config.max_extra} extensions of {EXTRA_POINTS} points")
    if config.volume_tol is None:
        add("  pressure: not a criterion (no volume_percent): only reported above")
    else:
        add(f"  pressure, at V0 only (recheck and sweeps there): {config.volume_tol:g} % of V0"
            f" = {pressure_tolerance(fit.b0, config.volume_tol):.3g} kbar with B0 of the fit")
    add("pw.x thresholds: " + "; ".join(
        f"{group}: " + ", ".join(f"{k} = {v:g}" for k, v in values.items())
        for group, values in config.thresholds.items()))
    add(f"E(V): {config.eos_points} points, volume_range {config.volume_range:g}")
    add(f"passes: relax {result.relax_passes}, E(V) {result.eos_passes}"
        "   (more than 1: the convergence was lost and found again)")
    if config.qe:
        add("qe settings: " + "; ".join(
            f"{namelist}: " + ", ".join(f"{k} = {v}" for k, v in values.items())
            for namelist, values in config.qe.items()))
    return out


def model_record(config):
    """What identifies the model of an engine-mlip run, as mlip.compute wrote it in
    the outputs (mlip.model_info): its settings, the sha256 of the model file, the
    library versions; and the devices the jobs ran on (all of them: "auto" may
    have given cuda to a job and cpu to another). From the outputs in their
    order of phase and name; None if none can be read. Used by mlip_text."""
    record, devices = None, []
    for path in sorted(Path(config.run_folder).glob(f"*/*/*{mlip.OUTPUT}")):
        try:
            model = json.loads(path.read_text()).get("model") or {}
        except (OSError, ValueError):
            continue
        record = record or model
        if model.get("device") and model["device"] not in devices:
            devices.append(model["device"])
    return None if record is None else {**record, "devices": devices}


def mlip_text(config, result, plots=None):
    """The results file of a run of the engine mlip (user, 2026-12-22): the
    sections of text without what belongs to pw.x (pseudopotentials, cutoff,
    k-points, convergence of the parameters, magnetism):
      1. the run, the model and how it was used (model_record);
      2. the equilibrium (equilibrium_lines, as pw.x);
      3. the cohesive energy, with the isolated atom as the model gives it: one
         atom alone without a cell, i.e. its reference energy E0 (no errors of
         cutoff or k-points: there are none);
      4. the quality of the fit: rms of E - E_fit against energy_meV_atom, the
         largest |P - P_fit| as a volume error;
      5. the E(V) points (eos_lines);
      6. the settings: criteria of the optimizer (pw.x's thresholds in eV/A),
         E(V), passes;
      7. plots and cost (cost_lines).
    Nothing is corrected: what the model gives is reported as it is.
    Used by text."""
    fit, n = result.fit, result.n_atoms
    out = []
    add = out.append
    add(f"XBulk results: {config.prefix}    ({time.strftime('%Y-%m-%d %H:%M')})")
    add(f"written by: {code_version()}")
    add(f"input: {config.source}")
    add(f"engine: mlip    mode: {config.mode}    atoms per cell: {n}")
    m = config.mlip
    add(f"model: {m.model}")
    record = model_record(config)
    if record is not None:
        if record.get("sha256"):
            add(f"  sha256 {record['sha256']}")
        versions = ", ".join(f"{k} {v}" for k, v in (record.get("versions") or {}).items() if v)
        add(f"  devices: {', '.join(record['devices']) or '?'};  {versions}")
    add(f"  backend {m.backend}, dtype {m.dtype}, device {m.device}, "
        f"D3 dispersion {'on' if m.dispersion else 'off'}, optimizer {m.optimizer}"
        + (f", launcher '{config.launcher}'" if config.launcher else ""))
    add("  the model is used as it is (its training limits are not corrected); "
        "no magnetism: spin and starting magnetization are not used")

    out.extend(equilibrium_lines(result))

    coh, _, _ = result.cohesive
    add("\n== Cohesive energy ==")
    add(f"E_coh = (E_bulk - sum_i n_i E_atom,i) / N = {coh:.4f} eV/atom"
        "   (negative: the crystal is bound)")
    add("  E_bulk: scf at the structure at V0")
    add(f"  with E0 of the fit instead of the scf: "
        f"{result.cohesive_energy(fit.e0):.4f} eV/atom")
    add("isolated atoms: one atom alone without a cell, no neighbour within the cutoff of "
        "the model: its energy is the model's reference energy E0 of the element, as the "
        "model gives it (a parameter of its training, not a computed free atom)")
    for element in config.elements:
        energy, _ = result.atom_energies[element]
        add(f"  {element:3s} x {result.composition[element]}: E = {energy:.6f} eV")

    rms = fit.rms / n
    deviation = max(abs(d) for d in result.deviation)
    add("\n== Quality of the fit ==")
    add(f"rms of E - E_fit:        {rms:8.4f} meV/atom   tolerance {config.energy_tol:g}"
        f"   {_check(rms, config.energy_tol)}")
    add(f"largest |P - P_fit| as a volume error, dV/V = dP / B0 (B0 = {fit.b0:.2f} GPa): "
        + _volume_error(deviation, fit.b0, config.volume_tol))

    out.extend(eos_lines(result))

    add("\n== Settings ==")
    c = mlip.criteria(config)
    add(f"optimizer criteria (the same as a relax with QE): every force component <= {c['fmax']:.3g} eV/A "
        f"(forc_conv_thr {config.thresholds['relax']['forc_conv_thr']:g} Ry/bohr), "
        f"energy change <= {c['etot']:.3g} eV "
        f"(etot_conv_thr {config.thresholds['relax']['etot_conv_thr']:g} Ry), "
        f"stress <= {c['press']:g} kbar (press_conv_thr), at most {c['max_steps']} steps")
    add(f"E(V): {config.eos_points} points, volume_range {config.volume_range:g}")
    add(f"passes: relax {result.relax_passes}, E(V) {result.eos_passes}")
    add("")
    add(plots_line(plots) if plots is not None else "plots: XBulk plot <file>.yaml")
    out.extend(cost_lines(config))
    return "\n".join(out) + "\n"


def progress_lines(replay):
    """What a run that failed had found: the values chosen by each sweep and the fit
    of each E(V) (Replay.records), then every good calculation, by phase
    (Replay.outputs). Used by failed_text."""
    out = ["\n== Completed before the failure =="]
    for r in replay.records:
        if r.kind == "eos_fit" and r.fit is not None:
            out.append(f"{r.phase}: V0 = {r.fit.v0:.4f} A^3 per cell, B0 = {r.fit.b0:.2f} GPa, "
                       f"B0' = {r.fit.b0_prime:.3f}, E0 = {r.fit.e0:.6f} eV per cell")
        elif r.kind != "eos_fit":
            show = (lambda v: f"{v:g} Ry") if r.kind == "ecut_sweep" else \
                (lambda v: " ".join(map(str, v)))
            what = "cutoff" if r.kind == "ecut_sweep" else "k-points"
            chosen = "not converged" if r.chosen is None else show(r.values[r.chosen])
            out.append(f"{r.phase}: {what} {chosen}   (computed up to {show(r.values[-1])})")
    if not replay.outputs:
        return out + ["no good calculation"]
    width = max(len(name) for _, name in replay.outputs)
    current = None
    for (phase, name), o in replay.outputs.items():
        if phase != current:
            out.append(f"{phase:{width + 2}s} {'E (eV/cell)':>16s} {'P (kbar)':>10s} "
                       f"{'V (A^3)':>12s}")
            current = phase
        out.append(f"  {name:{width}s} {o.energy:16.6f} "
                   + (f"{o.pressure:10.3f}" if o.pressure is not None else f"{'-':>10s}")
                   + (f" {o.volume:12.4f}" if o.volume is not None else f" {'-':>12s}"))
    return out


def failed_text(config, replay, failure):
    """The text of <prefix>_failed.txt (user, 2026-12-29), for a run that stopped:
    the cause, with the diagnosis of every calculation that failed (diagnosis.py);
    the settings; the results of the crystal if V0 was done (only an isolated atom
    failed: E_coh if its energy at the chosen cutoff is there); every calculation
    completed; the cost. XBulk changes nothing: the choice is the user's.
    replay: the workflow.Replay that stopped; failure: its workflow.Failed.
    Used by write_failed."""
    press_tol = config.thresholds["vc_relax"]["press_conv_thr"]
    out = [f"XBulk FAILED: {config.prefix}    ({time.strftime('%Y-%m-%d %H:%M')})",
           f"written by: {code_version()}", f"input: {config.source}",
           "\n== Cause =="]
    if not failure.failures:
        out += [str(failure)]
    for f in failure.failures:
        out += [f"{f.phase}/{f.name}: {f.why}"]
        out += diagnosis.lines(f.output, config.energy_tol, press_tol)
    # once each: the calculations of a group often fail on the same node
    for advice in dict.fromkeys(f.advice for f in failure.failures if f.advice):
        out += ["  " + line for line in advice.splitlines()]
    if failure.chain:
        out += [""] + diagnosis.pressure_lines(failure.chain, press_tol)
    if any(f.output is not None and not (f.output.scf_converged and f.output.relax_converged
                                         in (None, True)) for f in failure.failures) \
            or failure.chain:
        out += ["", "statistics on the last quarter of the values. sigma: standard deviation; "
                "drift: mean of the second half of that window minus mean of the first half, "
                "i.e. whether the mean itself is still moving"]
    out += ["\n== Settings =="]
    if config.engine == "mlip":
        out += [f"engine: mlip    mode: {config.mode}    model: {config.mlip.model}"]
    else:
        out += settings_lines(config)
    result = replay.crystal
    if result is not None:
        out += ["\nThe results of the crystal are complete: only an isolated atom failed."]
        out += equilibrium_lines(result) + eos_lines(result) if config.engine == "mlip" \
            else crystal_lines(config, result)
    out += progress_lines(replay)
    out += ["", f"plots of what is complete: XBulk plot {config.run_folder}"]
    return "\n".join(out + cost_lines(config)) + "\n"


def failed_path(config):
    """<run folder>/<prefix>_failed.txt. Removed by "XBulk run" (cli.cmd_run): it is
    there only while the last start of the run is a failure."""
    return config.run_folder / f"{config.prefix}_failed.txt"


def write_failed(config, replay, failure):
    """Write <prefix>_failed.txt (failed_text) and return its path. Used by
    workflow.advance."""
    path = failed_path(config)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(failed_text(config, replay, failure))
    return path


def results_path(config):
    """<run folder>/<prefix>_results.txt."""
    return config.run_folder / f"{config.prefix}_results.txt"


def write(config, result, plots=None):
    """Write the results file and return its path. plots: what plots.write
    returned (the files), or a string saying why there are none. Used by
    workflow.advance."""
    path = results_path(config)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text(config, result, plots))
    return path

