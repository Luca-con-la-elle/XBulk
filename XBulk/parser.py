"""Read the text output of pw.x (.pwo): results, and whether the run went well.

What is read (all units converted to XBulk's: eV, Angstrom, kbar):
- the final total energy (last line starting with "!"), and all of them;
- the final pressure (last "P="), volume, number of atoms, k-points, symmetries;
- for relax and vc-relax: whether BFGS converged, and the final geometry
  (the block between "Begin final coordinates" and "End final coordinates");
- when it ran: pw.x's own start and end stamps (started, ended, run_interval:
  the cost of a run, output.cost_lines);
- the health of the run: JOB DONE, scf convergence, time limit, pw.x errors;
  for a failure, WHY (scf_diagnosis, relax_diagnosis, 2026-12-16): which scf,
  its best accuracy against the conv_thr in force (lowered by the relax?),
  what stopped the bfgs and where it stood; they go into the FAILED line.

Why the LAST energy: in a vc-relax pw.x runs one more scf at the end, with the
plane-wave basis rebuilt for the final cell (see PLAN.md, section 2). That one
is consistent with a normal scf at the same geometry, so it is the E(V) value.

Why not only "JOB DONE": pw.x also prints it after "convergence NOT achieved"
(tests/data/CH4_relax_scf_failed.pwo). PwOutput.problems collects every reason
to reject a run.

Plain regular expressions on the text, no ASE reader: we control exactly which
line each value comes from, and the failure flags are not reported by ASE.

Who uses this module: workflow.Replay.group, through
read_output, for every calculation: it knows what it submitted.
guess_calculation is for outputs of unknown kind.
Tests: tests/test_parser.py.
"""

import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
from ase.units import Bohr, Ry          # 1 bohr in Angstrom, 1 Ry in eV (ASE's values)

from .qe_input import CALCULATIONS

# ------------------------------------------------------------------- patterns
# A number as pw.x writes it: sign, digits, optional decimals and exponent.
# (?:...) is a group that is not captured; Fortran may write the exponent with D.
NUMBER = r"[-+]?\d+(?:\.\d*)?(?:[eEdD][-+]?\d+)?"

# re.M (MULTILINE): ^ matches at the start of every line, not only of the text.
# "!+" also accepts "!!", which pw.x prints for the last energy of some runs.
ENERGY = re.compile(rf"^!+\s*total energy\s*=\s*({NUMBER})\s*Ry", re.M)
# "total   stress  (Ry/bohr**3)   (kbar)     P=       19.49"
PRESSURE = re.compile(rf"P=\s*({NUMBER})")
# The energy of one scf iteration (no "!" in front), and the plane waves of the
# density: a vc-relax prints them for the starting cell and again for its final scf
ITERATION_ENERGY = re.compile(rf"^\s+total energy\s*=\s*({NUMBER})\s*Ry", re.M)
G_VECTORS = re.compile(r"Dense\s+grid:\s*(\d+)\s+G-vectors")
# "unit-cell volume = 115.3364 (a.u.)^3" at the start, and in a vc-relax
# "new unit-cell volume = 115.33640 a.u.^3 ( 17.09107 Ang^3 )" at each step
VOLUME = re.compile(rf"unit-cell volume\s*=\s*({NUMBER})\s*\(?a\.u\.\)?\^3")
ATOMS = re.compile(r"number of atoms/cell\s*=\s*(\d+)")
KPOINTS = re.compile(r"number of k points\s*=\s*(\d+)")
CUTOFF = re.compile(rf"kinetic-energy cutoff\s*=\s*({NUMBER})\s*Ry")
SYMMETRIES = re.compile(r"(\d+)\s+Sym\. Ops\.")
# "total magnetization = 1.00 Bohr mag/cell" (nspin = 2) or with three numbers,
# the vector (noncollinear); printed at every scf iteration: the last is the final one
MAGNETIZATION = re.compile(rf"total magnetization\s*=\s*((?:{NUMBER}\s+){{1,3}})Bohr mag/cell")
# "absolute magnetization = 0.54 Bohr mag/cell": the integral of |m(r)|, at every
# scf iteration (nspin = 2 and noncollinear with magnetization); 0 only if there
# is no moment anywhere (the total is 0 also for an antiferromagnet)
ABS_MAGNETIZATION = re.compile(rf"absolute magnetization\s*=\s*({NUMBER})\s*Bohr mag/cell")
# The moment of each atom, integrated on a sphere around it (its radius R in alat),
# printed at the end of every scf. nspin = 2: a header, then one row per atom
#      atom   1 (R=0.412)  charge=  9.4064  magn= -0.0000
# noncollinear: a block per atom, "atom number    1 relative position : ...", its
# charge, "magnetization :   mx   my   mz" (_site_moments).
SITE_HEADER = "Magnetic moment per site"
SITE_ROW = re.compile(rf"^\s*atom:?\s+(\d+)\s.*?magn[=:]\s*({NUMBER})", re.M)
SITE_BLOCK = re.compile(rf"atom number\s+(\d+)\s+relative position[^\n]*\n[^\n]*\n"
                        rf"\s*magnetization\s*:\s*({NUMBER})\s+({NUMBER})\s+({NUMBER})")
# celldm(1) is alat in bohr with 6 decimals ("lattice parameter (alat)" has only 4)
ALAT = re.compile(rf"celldm\(1\)\s*=\s*({NUMBER})")
# "a(1) = (  -0.500000   0.000000   0.500000 )", in units of alat
AXIS = re.compile(rf"a\([123]\)\s*=\s*\(\s*({NUMBER})\s+({NUMBER})\s+({NUMBER})\s*\)")
# re.S (DOTALL): "." also matches newlines, so the block can span many lines.
# .*? is "as little as possible": it stops at the first "End final coordinates".
FINAL_BLOCK = re.compile(r"Begin final coordinates(.*?)End final coordinates", re.S)
# Header of the cell card: "(alat=  7.72696198)", "(angstrom)" or "(bohr)"
CELL_HEADER = re.compile(rf"CELL_PARAMETERS\s*\(\s*(?:(alat)\s*=\s*({NUMBER})|(angstrom|bohr))\s*\)",
                         re.I)
POSITIONS_HEADER = re.compile(r"ATOMIC_POSITIONS\s*\(\s*(\w+)\s*\)", re.I)
# One atom: label, three numbers, then possibly the "0 0 0" of fixed atoms
ATOM_LINE = re.compile(rf"^\s*([A-Za-z]\w*)\s+({NUMBER})\s+({NUMBER})\s+({NUMBER})")
# Error block of pw.x: "Error in routine read_cards (31):" + one line of message
ERROR = re.compile(r"Error in routine\s+(\S+)\s*\(\s*-?\d+\s*\):\s*\n\s*(.+)")

# For the diagnosis of a failure (scf_diagnosis, relax_diagnosis; 2026-12-16):
# "convergence NOT achieved after 500 iterations: stopping"
NOT_CONVERGED = re.compile(r"convergence NOT achieved after\s+(\d+)\s+iterations")
# "estimated scf accuracy    <       0.00000006 Ry" (or "< 8.6E-09 Ry")
ACCURACY = re.compile(rf"estimated scf accuracy\s*<\s*({NUMBER})\s*Ry")
# the conv_thr of the input: "scf convergence threshold =      1.0E-08"
START_THRESHOLD = re.compile(rf"scf convergence threshold\s*=\s*({NUMBER})")
# a relax lowers it near the minimum, down to conv_thr / upscale (&IONS, default 100):
# "new conv_thr            =            1.0E-10 Ry"
NEW_THRESHOLD = re.compile(rf"new conv_thr\s*=\s*({NUMBER})\s*Ry")
SCF_START = "Self-consistent Calculation"
# where the bfgs stands: "Energy error = 3.8E-05 Ry", "Gradient error = 8.6E-04 Ry/Bohr"
ENERGY_ERROR = re.compile(rf"Energy error\s*=\s*({NUMBER})\s*Ry")
GRADIENT_ERROR = re.compile(rf"Gradient error\s*=\s*({NUMBER})\s*Ry/Bohr")
BFGS_STEPS = re.compile(r"number of bfgs steps\s*=\s*(\d+)")
# why pw.x ends a bfgs that did not converge
NSTEP_REACHED = "maximum number of steps has been reached"
BFGS_GAVE_UP = ("history already reset at previous step", "bfgs failed")

SCF_FAILED = "convergence NOT achieved"
BFGS_CONVERGED = "bfgs converged"
TIME_LIMIT = "Maximum CPU time exceeded"           # printed when max_seconds is reached
# "Program PWSCF v.7.4.1 starts on 16Dec2026 at  3:19:53" and
# "This run was terminated on:   5: 8: 0  16Dec2026": pw.x pads the hours,
# minutes and seconds with blanks, not zeros
STARTED = re.compile(r"starts on\s+(\d{1,2}[A-Za-z]{3}\d{4})\s+at\s+([\d:\s]+?)\s*$", re.M)
ENDED = re.compile(r"terminated on:\s+([\d:\s]+?)\s+(\d{1,2}[A-Za-z]{3}\d{4})")
JOB_DONE = "JOB DONE."


# ------------------------------------------------------------- data container

@dataclass(frozen=True)
class OpenScf:
    """The scf that max_seconds interrupted (_open_scf): a restart goes on with it.
    One value per iteration. Used by diagnosis.no_progress."""
    accuracies: tuple              # Ry, "estimated scf accuracy"
    energies: tuple                # eV
    threshold: float | None        # Ry, the conv_thr in force


@dataclass(frozen=True)
class PwOutput:
    """Everything read from one pw.x output. Made by parse_text.

    A value that is not in the output is None (e.g. pressure without tstress,
    energy of a run that crashed). Units: eV, Angstrom, kbar, Ry for the cutoff.
    """
    calculation: str               # "scf", "relax" or "vc-relax": what was asked
    finished: bool                 # "JOB DONE." found
    scf_converged: bool            # no "convergence NOT achieved" anywhere
    relax_converged: bool | None   # "bfgs converged" found; None for scf
    time_limit: bool               # stopped by max_seconds
    error: str | None              # pw.x error message, e.g. "read_cards: end of file ..."
    energies: tuple                # every "!" energy, in order (eV)
    pressure: float | None         # last pressure (kbar)
    volume: float | None           # last volume (Angstrom^3)
    n_atoms: int | None
    n_kpoints: int | None          # irreducible k-points used by pw.x
    n_symmetries: int | None       # symmetry operations found by pw.x
    ecutwfc: float | None          # Ry
    cell: np.ndarray | None        # final cell, rows (Angstrom)
    positions: tuple | None        # final ((label, (x, y, z)), ...) in crystal coordinates;
                                   # only for relax and vc-relax
    magnetization: float | None = None  # last total magnetization, Bohr magnetons per cell
                                   # (the length of the vector if noncollinear); None
                                   # without spin. Shown for the isolated atoms (output.text)
    site_moments: tuple | None = None  # moment of each atom, in the order of the input, at the
                                   # end of the last scf (_site_moments, as XSurf): numbers
                                   # with nspin = 2, (mx, my, mz) in noncollinear. For
                                   # output.order_lines and output.site_lines
    abs_magnetization: float | None = None  # last absolute magnetization, Bohr magnetons
                                   # per cell; None if pw.x computed no magnetization
                                   # (nspin = 1, or noncollinear with every
                                   # starting_magnetization 0). For workflow.Result and
                                   # output.magnetization_lines (the rule of PLAN.md)
    scf_detail: str | None = None  # why the failed scf failed (scf_diagnosis), or None
    relax_detail: str | None = None  # why the bfgs did not converge (relax_diagnosis), or None
    pressures: tuple = ()          # every pressure, in order (kbar): one per bfgs step, and the
                                   # final scf of a vc-relax (diagnosis.py)
    failed_scf_energies: tuple = ()  # eV, one per iteration of the scf that did not converge
                                   # (diagnosis.scf_lines); () if every scf converged
    g_vectors: tuple = ()          # G-vectors of the density, every time pw.x builds them
    open_scf: OpenScf | None = None  # the scf interrupted by max_seconds; None if none was
    started: datetime | None = None  # pw.x's start stamp (output.cost_lines)
    ended: datetime | None = None  # pw.x's end stamp; None if it was killed
    engine: str = "pw.x"           # who computed it: "pw.x", or "mlip" when made by
                                   # mlip.read_output (engine mlip, 2026-12-22); named in problems

    @property
    def energy(self):
        """Final total energy (eV): the last "!" line. For a vc-relax it is the
        final scf. Used by the workflow (convergence rule, E(V) fit)."""
        return self.energies[-1] if self.energies else None

    @property
    def energy_per_atom(self):
        """eV/atom: the convergence tolerances are per atom (config.energy_tol)."""
        if self.energy is None or not self.n_atoms:
            return None
        return self.energy / self.n_atoms

    @property
    def problems(self):
        """List of reasons not to trust this run; [] if it went well.

        Used by ok, and by the workflow to write in the log why a
        calculation failed. The order goes from the most specific reason.
        The reasons follow who computed it (engine): an output of the engine
        mlip (mlip.read_output) has no JOB DONE, no scf, no max_seconds and no
        tstress, so only what its calculation can lack is reported (mlip_problems).
        """
        if self.engine == "mlip":
            return self.mlip_problems()
        found = []
        if self.error:
            found.append(f"{self.engine} error: {self.error}")
        if self.time_limit:
            found.append("stopped by max_seconds before the end")
        if not self.finished:
            found.append("no JOB DONE: the run crashed, was killed, or is still running")
        if not self.scf_converged:
            found.append("an scf did not converge"
                         + (f" ({self.scf_detail})" if self.scf_detail else ""))
        if self.calculation != "scf" and not self.relax_converged:
            found.append("the geometry optimization (bfgs) did not converge"
                         + (f" ({self.relax_detail})" if self.relax_detail else ""))
        if self.energy is None:
            found.append("no final total energy")
        # XBulk always writes tstress = .true.: the pressure is part of the
        # convergence test, so its absence is a problem
        if self.pressure is None:
            found.append("no pressure (is tstress on?)")
        return found

    def mlip_problems(self):
        """problems of an output of the engine mlip (mlip.read_output, 2026-12-22):
          - an error of the calculation (an element unknown to the model, the model
            that could not be loaded, ...): that alone, since nothing else was
            computed;
          - an output that could not be read (finished False);
          - a relax whose optimizer did not converge (mlip.converged: pw.x's
            criteria), with why (relax_detail);
          - no energy or no pressure without an error: a broken output (mlip.run
            always writes both; an isolated atom has pressure 0).
        Used by problems."""
        if self.error:
            return [f"mlip error: {self.error}"]
        found = []
        if not self.finished:
            found.append("the calculation did not finish (the job crashed or was killed)")
        if self.calculation != "scf" and not self.relax_converged:
            found.append("the geometry optimization did not converge"
                         + (f" ({self.relax_detail})" if self.relax_detail else ""))
        if self.finished and (self.energy is None or self.pressure is None):
            found.append("no final energy or pressure in the output")
        return found

    @property
    def ok(self):
        """True if the run can be used. Used by workflow.Replay.group."""
        return not self.problems


# ------------------------------------------------------------------ helpers

def _stamp(date, clock):
    """datetime from pw.x's "16Dec2026" and " 5: 8: 0" (blank-padded), or None.
    Used by parse_text (PwOutput.started, ended)."""
    try:
        h, m, s = (int(x) for x in clock.replace(" ", "").split(":"))
        return datetime.strptime(date, "%d%b%Y").replace(hour=h, minute=m, second=s)
    except ValueError:
        return None


def _floats(match):
    """All the groups of a regex match as floats. Fortran's D exponent becomes E."""
    return [float(g.replace("D", "E").replace("d", "e")) for g in match.groups()]


def _last(pattern, text, kind=float):
    """Value of the last match of pattern (first group), or None. Used by parse_text."""
    matches = pattern.findall(text)
    return kind(matches[-1]) if matches else None


def _initial_cell(text):
    """Starting cell (Angstrom) from "crystal axes", which pw.x prints in units of
    alat. Used by parse_text for scf and relax, where the cell does not change."""
    alat = _last(ALAT, text)
    axes = [_floats(m) for m in AXIS.finditer(text)][:3]      # a(1), a(2), a(3)
    if alat is None or len(axes) < 3:
        return None
    return np.array(axes) * alat * Bohr


def _final_cell(block):
    """Cell (Angstrom) from the CELL_PARAMETERS card of the final block of a
    vc-relax, or None if the card is not there (relax). Used by parse_text."""
    header = CELL_HEADER.search(block)
    if header is None:
        return None
    # the three rows follow the header
    rows = block[header.end():].strip().splitlines()[:3]
    vectors = np.array([[float(x) for x in row.split()[:3]] for row in rows])
    if header[1]:                                  # (alat= X): X is in bohr
        return vectors * float(header[2]) * Bohr
    return vectors * (Bohr if header[3].lower() == "bohr" else 1.0)


def _final_positions(block, cell, alat):
    """Atoms of the final block, converted to crystal coordinates of cell.

    pw.x writes them in the units of the input: XBulk's inputs use crystal, the
    other units are converted for older outputs (e.g. tests/data/H2O_relax.pwo
    uses angstrom). Cartesian r (row) = x @ cell, so x = r @ cell^-1.
    alat (bohr) is used only for positions in alat units. Used by parse_text.
    """
    header = POSITIONS_HEADER.search(block)
    if header is None:
        return None
    labels, coords = [], []
    for line in block[header.end():].strip().splitlines():
        match = ATOM_LINE.match(line)
        if match is None:                          # end of the card
            break
        labels.append(match[1])
        coords.append([float(match[i]) for i in (2, 3, 4)])
    coords = np.array(coords)
    unit = header[1].lower()
    if unit != "crystal":
        scale = {"angstrom": 1.0, "bohr": Bohr, "alat": (alat or 0) * Bohr}[unit]
        coords = coords * scale @ np.linalg.inv(cell)
    return tuple((label, tuple(x)) for label, x in zip(labels, coords.tolist()))


def _site_moments(text, n_atoms):
    """The moment of every atom in the last report of the output (SITE_ROW,
    SITE_BLOCK), Bohr magnetons, or None: without spin, or if the report is not of
    all the n_atoms atoms (an output cut in the middle). Integrated on a sphere:
    the sum is close to the total magnetization, not equal (on the user's runs ~6 %
    more, median: the density between the atoms is polarized the other way); the
    signs and the differences between planes are what matters. Used by parse_text."""
    if not n_atoms:
        return None
    start = text.rfind(SITE_HEADER)
    if start >= 0:
        rows = SITE_ROW.findall(text, start)[:n_atoms]
        found = [(int(i), float(m)) for i, m in rows]
    else:
        rows = SITE_BLOCK.findall(text)[-n_atoms:]
        found = [(int(i), tuple(float(x) for x in m)) for i, *m in rows]
    if [i for i, _ in found] != list(range(1, n_atoms + 1)):
        return None
    return tuple(m for _, m in found)


def _failed_scf(text):
    """(start, end, match of NOT_CONVERGED) of the last scf that did not converge,
    in the text; None if every scf converged. Used by scf_diagnosis, parse_text."""
    failures = list(NOT_CONVERGED.finditer(text))
    if not failures:
        return None
    end = failures[-1].start()
    return max(text.rfind(SCF_START, 0, end), 0), end, failures[-1]


def _threshold(text, end):
    """The conv_thr (Ry) in force at position `end` of the text: the last one lowered by
    the relax, else the input's; None if not printed. Used by scf_diagnosis, _open_scf."""
    lowered = _last(NEW_THRESHOLD, text[:end])
    return lowered if lowered is not None else _last(START_THRESHOLD, text[:end])


def _open_scf(text):
    """The OpenScf of a run stopped by max_seconds in the middle of an scf: the last
    "Self-consistent Calculation", if no final energy ("!") follows it. None if the run
    was not stopped by max_seconds, or was between two scf. Used by parse_text."""
    begin = text.rfind(SCF_START)
    if TIME_LIMIT not in text or begin < 0 or ENERGY.search(text, begin):
        return None
    return OpenScf(tuple(float(a.replace("D", "E")) for a in ACCURACY.findall(text, begin)),
                   tuple(float(e.replace("D", "E")) * Ry
                         for e in ITERATION_ENERGY.findall(text, begin)),
                   _threshold(text, len(text)))


def stagnating(accuracies):
    """True if an scf has stopped improving: the best accuracy of the second half of its
    iterations is no 10x better than the first half's. False with fewer than 4. Used by
    scf_diagnosis and diagnosis.no_progress."""
    half = len(accuracies) // 2
    return len(accuracies) >= 4 and min(accuracies[half:]) >= 0.1 * min(accuracies[:half])


def scf_diagnosis(text):
    """Why the last scf that did not converge failed, in one line, or None if
    every scf converged (2026-12-16: "an scf did not converge" alone did not
    say that the relax had lowered conv_thr below the noise floor of the
    noncollinear slabs, prove_XSurf/Au_111_smoke_v2):
      which scf (the k-th of a relax: the energies printed before it + 1),
      the iterations, the best and the last estimated accuracy of THAT scf,
      the conv_thr in force (the last "new conv_thr" before it, else the
      input's) and whether the relax had lowered it (upscale), and whether it
      was stagnating (the second half of the iterations no 10x better than the
      first: a floor) or still improving (more iterations, a better mixing).
    Used by parse_text (PwOutput.scf_detail, in PwOutput.problems)."""
    failed = _failed_scf(text)
    if failed is None:
        return None
    begin, end, failure = failed
    accuracies = [float(a.replace("D", "E")) for a in ACCURACY.findall(text, begin, end)]
    start = _last(START_THRESHOLD, text[:end])
    threshold = _threshold(text, end)
    which = len(ENERGY.findall(text, 0, end)) + 1
    parts = [f"scf {which}, {failure[1]} iterations"]
    if accuracies:
        parts.append(f"best accuracy {min(accuracies):.1e} Ry, last {accuracies[-1]:.1e} Ry")
    if threshold is not None:
        note = f"conv_thr {threshold:.1e} Ry"
        if start is not None and threshold < start * 0.999:
            note += f" (lowered by the relax from {start:.1e}: upscale)"
        parts.append(note)
    if len(accuracies) >= 4:
        parts.append(f"stagnating: no gain in the last {len(accuracies) - len(accuracies) // 2} "
                     "iterations" if stagnating(accuracies) else "still improving")
    return "; ".join(parts)


def relax_diagnosis(text):
    """Why a relax did not converge, in one line: what stopped it (nstep
    reached, pw.x gave up on the bfgs, the failed scf, max_seconds, the run
    ended), the bfgs steps made, and the last energy and gradient errors.
    Used by parse_text (PwOutput.relax_detail, for relaxes only)."""
    if NSTEP_REACHED in text:
        why = "nstep reached"
    elif any(phrase in text for phrase in BFGS_GAVE_UP):
        why = "pw.x gave up: bfgs history reset twice in a row (trust radius too small)"
    elif SCF_FAILED in text:
        why = "stopped by the scf that did not converge"
    elif TIME_LIMIT in text:
        why = "stopped by max_seconds"
    else:
        why = "the run ended before"
    parts = [why]
    steps = _last(BFGS_STEPS, text, int)
    if steps is not None:
        parts.append(f"{steps} bfgs steps")
    energy, gradient = _last(ENERGY_ERROR, text), _last(GRADIENT_ERROR, text)
    if energy is not None and gradient is not None:
        parts.append(f"last energy error {energy:.1e} Ry, gradient error {gradient:.1e} Ry/Bohr")
    return "; ".join(parts)


# ------------------------------------------------------------- main functions

def parse_text(text, calculation="scf"):
    """Read the text of a pw.x output and return a PwOutput.

    calculation is what XBulk asked for (one of qe_input.CALCULATIONS): the
    output alone cannot say it, e.g. a relax that crashed before its first bfgs
    step looks like an scf. Used by read_output and by tests/test_parser.py.
    """
    if calculation not in CALCULATIONS:
        raise ValueError(f"calculation must be one of {CALCULATIONS}, got {calculation!r}")

    # Final geometry: only relax and vc-relax print the final block
    cell = _initial_cell(text)
    positions = None
    block = FINAL_BLOCK.search(text)
    if block is not None:
        # vc-relax: the block has the new cell; relax: the cell did not change
        final = _final_cell(block[1])
        cell = final if final is not None else cell
        if cell is not None:
            positions = _final_positions(block[1], cell, _last(ALAT, text))

    error = ERROR.search(text)
    volume = _last(VOLUME, text)
    moments = MAGNETIZATION.findall(text)
    failed = _failed_scf(text)
    magnetization = float(np.linalg.norm([float(x) for x in moments[-1].split()])) \
        if moments else None
    return PwOutput(
        calculation=calculation,
        finished=JOB_DONE in text,
        scf_converged=SCF_FAILED not in text,
        relax_converged=None if calculation == "scf" else BFGS_CONVERGED in text,
        time_limit=TIME_LIMIT in text,
        error=f"{error[1]}: {error[2].strip()}" if error else None,
        energies=tuple(float(e) * Ry for e in ENERGY.findall(text)),
        pressure=_last(PRESSURE, text),
        volume=None if volume is None else volume * Bohr ** 3,
        n_atoms=_last(ATOMS, text, int),
        n_kpoints=_last(KPOINTS, text, int),
        # "No symmetry found" means only the identity
        n_symmetries=_last(SYMMETRIES, text, int) or (1 if "No symmetry found" in text else None),
        ecutwfc=_last(CUTOFF, text),
        cell=cell,
        positions=positions,
        magnetization=magnetization,
        abs_magnetization=_last(ABS_MAGNETIZATION, text),
        site_moments=_site_moments(text, _last(ATOMS, text, int)),
        scf_detail=scf_diagnosis(text),
        relax_detail=None if calculation == "scf" or BFGS_CONVERGED in text
        else relax_diagnosis(text),
        pressures=tuple(float(p.replace("D", "E")) for p in PRESSURE.findall(text)),
        failed_scf_energies=() if failed is None else tuple(
            float(e.replace("D", "E")) * Ry
            for e in ITERATION_ENERGY.findall(text, failed[0], failed[1])),
        g_vectors=tuple(int(g) for g in G_VECTORS.findall(text)),
        open_scf=_open_scf(text),
        started=_stamp(*start.groups()) if (start := STARTED.search(text)) else None,
        ended=_stamp(end[2], end[1]) if (end := ENDED.search(text)) else None,
    )


def guess_calculation(output_text, input_text=None):
    """Return XBulk's kind of calculation (one of qe_input.CALCULATIONS) for an
    output whose kind is not known, e.g. a file given on the command line.

    1. If the pw.x input is available, it says it: calculation = '...' and,
       for a vc-relax, cell_dofree = 'shape' (-> "vc-relax-shape").
    2. Otherwise from the output, which is less sure:
       - "new unit-cell volume" -> a vc-relax; if every volume printed is the
         same as the first one, the volume was fixed: "vc-relax-shape";
       - bfgs lines without a new cell -> "relax";
       - nothing of these -> "scf".
       A run that stopped before its first bfgs step looks like an scf.
    For outputs of unknown kind (tests, by hand): the workflow does not need
    it, it knows what it submitted.
    """
    if input_text is not None:
        match = re.search(r"calculation\s*=\s*['\"]([\w-]+)['\"]", input_text, re.I)
        kind = match[1].lower() if match else "scf"
        if kind == "vc-relax" and re.search(r"cell_dofree\s*=\s*['\"]shape['\"]", input_text, re.I):
            return "vc-relax-shape"
        return kind if kind in CALCULATIONS else "scf"
    if "new unit-cell volume" in output_text:
        volumes = [float(v) for v in VOLUME.findall(output_text)]
        same = all(abs(v - volumes[0]) < 1e-4 * volumes[0] for v in volumes)
        return "vc-relax-shape" if same else "vc-relax"
    if "number of bfgs steps" in output_text or BFGS_CONVERGED in output_text:
        return "relax"
    return "scf"


def run_interval(path):
    """(start, end, approximate) of one pw.x run, from its own stamps, reading
    only the head and the tail of the file (outputs can be large). A run with
    no end stamp (killed, or still running) ends at the file's modification
    time: approximate = True. (None, None, True) without a start stamp.
    Used by output.cost_lines."""
    path = Path(path)
    with path.open("rb") as file:
        head = file.read(4096).decode(errors="replace")
        file.seek(max(0, path.stat().st_size - 8192))
        tail = file.read().decode(errors="replace")
    start = STARTED.search(head)
    if start is None:
        return None, None, True
    begin = _stamp(*start.groups())
    end = ENDED.search(tail)
    if end is not None:
        return begin, _stamp(end[2], end[1]), False
    return begin, datetime.fromtimestamp(path.stat().st_mtime), True


def read_output(path, calculation="scf"):
    """Read a .pwo file. The entry point of this module: workflow.Replay.group
    calls it for every calculation.

    errors="replace": a broken byte (e.g. a job killed while writing) does not
    stop the reading.
    """
    return parse_text(Path(path).read_text(errors="replace"), calculation)
