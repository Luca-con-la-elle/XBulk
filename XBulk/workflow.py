"""The sequence of the calculations of a run, REPLAYED from the files at every
beat of the daemon (decision of 2026-12-12: no state file).

advance(config, log, states) starts from the beginning every time and walks
the sequence: each step asks for a group of calculations (Replay.group); a
group whose outputs are all there and good gives its results, and the walk
goes on, computing the next group from them; a group with calculations still
missing submits them (one job array, slurm.submit) and the walk stops there
until the next beat. The same files always give the same walk, so a daemon
that restarts goes on by itself.

The sequence (PLAN.md; config.MODES says which calculations each mode uses):
  1. cutoff sweep, scf at the input cell, middle grid of the k-point sweep   1_ecut
  2. k-point sweep, scf at the chosen cutoff                                2_kpoints
     (each sweep: convergence.converged_index; while no point has 3
     converged ones after it, config.EXTRA_POINTS (3) points added with the
     same step in one job array, at most max_extra times (user, 2026-12-18);
     energy only: B is not known before the fit, Replay.pressure_tol)
  3. after the sweeps (mode): vc-relax 'all' and/or relax, in order       3_relax_p<n>
     (the vc-relax 'all' repeated from its result while its final scf has
     |P| > press_conv_thr, at most MAX_VC_REPEATS times: Replay.repeat_vc_relax)
     then the recheck at the new geometry                                   3_check_p<n>
     (lost -> new sweeps from the chosen values there, then 3 again)
  4. E(V): one calculation per volume, the centre cell scaled isotropically 4_eos_p<n>
     Birch-Murnaghan fit (eos.fit_eos) -> V0
  5. at V0 (mode): vc-relax 'shape' and/or relax                            5_v0_p<n>
     then the recheck at V0                                                 5_check_p<n>
     (lost -> new sweeps from the chosen values, then 4 again, same volumes)
  6. isolated atoms: one scf per element, alone in an orthorhombic box     6_atoms
     d x 1.05 d x 1.10 d, d = isolated_atoms.image_distance (structure.isolated_atom), at
     Gamma, at the chosen cutoff and at the most converged one
     -> cohesive energy (Result.cohesive)
  -> Result, written by output.write in <run folder>/<prefix>_results.txt

The recheck (Replay.recheck): at the new geometry, scf at (E*, K*) compared
with (Emax, K*) and with (E*, Kmax), where E*, K* are the chosen values and
Emax, Kmax the most converged points computed (the last of each sweep). A
difference above energy_meV_atom, or (only at V0 and only if the user gives
volume_percent) above the pressure tolerance (Replay.pressure_tol, from
volume_percent and B0 of the fit) = convergence lost; the
sweep(s) of the lost parameter are done again at that geometry, in the same
folder, starting from the chosen value. At most MAX_PASSES passes of 3 and of
4-5, so that a run never submits jobs for ever.

Each calculation lives in <run folder>/<phase>/<name>/ (<name>.pwi, <name>.pwo);
its pw.x outdir is <outdir>/<prefix>/<phase>/<name>/ (Replay.outdir: the user's
outdir, e.g. on $SCRATCH), created at submission and NEVER removed by XBulk
(decision of 2026-12-14: the scratch filesystem cleans itself, and the files
stay there for the user, e.g. for a later calculation from a .save folder);
<name> is Calc.name. Every event goes to the global log (log.Log)
and to the run's own <run folder>/<prefix>.log (log.run_log_path).

Restarts (as XSurf and the user's scripts/true_restart.sh, 2026-12-15: short
jobs wait little in the queue, a long calculation is done in pieces): a
calculation that pw.x stopped at max_seconds ("Maximum CPU time exceeded",
every scf converged so far, and for a relax / vc-relax no "bfgs converged") is
submitted again with the same input and restart_mode = 'restart', so that pw.x
goes on from the files it left in its outdir (one per calculation, never
removed). The output of each stopped part is kept as <name>.part<k>.pwo. The
log says "SUBMIT <job>_<task> restart <k>": at most config.Config.max_restarts
restarts per start of the run (log.Log.restarts); then the run stops, and a new
"XBulk run" (e.g. with more time in the job script) goes on restarting the same
calculation from where it is. Restarts do not count in the MAX_SUBMISSIONS
submissions from scratch. Every kind is restarted (scf included: pw.x restarts
it from its charge density and wavefunctions). A calculation stopped by
max_seconds with "convergence NOT achieved" in its output is not restarted:
going on would only repeat the same scf (Replay.group, FAILED). Nor is one whose
restarts lead nowhere (the same scf, stagnating, over electron_maxstep iterations in
all: diagnosis.no_progress): the run stops, max_restarts or not (Replay.stalled; user,
2026-12-30).

A job array SLURM may or may not have (sbatch too slow, daemon killed before it wrote the
SUBMIT lines): the log has its SENDING line, written before sbatch, and the next beats
look for the job before anything else (Replay.recover; user, 2026-12-30).

A run that stops writes <run folder>/<prefix>_failed.txt (output.failed_text; user,
2026-12-29): the cause, the diagnosis (diagnosis.py) and everything computed so
far. XBulk only reports: what to change is the user's choice.

Records (Replay.records, 2026-12-17): every group of calculations that is
complete adds what it produced (the points of a sweep with their status, the
E(V) points and their fit); a group with anything missing adds nothing, so the
plots (plots.write) never mix done and pending points. Replay(dry=True) reads
only the files: no squeue, no log, no submission (the "XBulk plot" command).
Used by daemon.beat and cli.cmd_plot.

Engine mlip (config.ENGINES; user, 2026-12-22): the same walk with the
calculations made by a machine-learning potential (mlip.py). What changes:
  - each calculation has <name>.json / <name>.mlo (mlip.write_input,
    mlip.read_output, which gives a parser.PwOutput as pw.x's) and its name has
    no cutoff and no grid (Calc.name); a group is ONE task of a job
    array (slurm.submit, one_task: the model loaded once), every name logged as
    SUBMIT <job>_0; no outdir, no restarts (time_limit is never set);
  - steps 1-2 and the rechecks after step 3 are skipped (nothing to converge:
    the values are None); at V0 the "recheck" is one scf (5_check_p<n>, reconverge):
    the energy of the crystal for the cohesive energy; the passes end after one;
  - step 6: each element as ONE atom without a cell (pbc False), one scf: the
    energy is the model's reference E0 (config.REQUIRED_MLIP); no spin.
"""

import subprocess
from collections import Counter
from dataclasses import dataclass, replace
from datetime import datetime

import numpy as np
from ase import Atoms

from . import diagnosis, mlip, output, plots, slurm
from .config import EXTRA_POINTS, MODES, element_of
from .convergence import converged_index, next_step, pressure_tolerance
from .eos import EosError, fit_eos, pressure_deviation, shape_at_volume
from .lattice import volume as cell_volume
from .parser import read_output
from .qe_input import DEFAULTS, point_name, pw_input
from .structure import build_atoms, isolated_atom, relaxed_structure

# Most passes of the relax (3) and of the E(V) + V0 (4-5) before the run stops.
MAX_PASSES = 3

# Most submissions from scratch of one calculation (a failed calculation is
# submitted again by a new "XBulk run"; restarts after max_seconds do not count).
# 11 = the old 1 + max_extra with max_extra 10 (max_extra now counts the
# extensions of a sweep, user 2026-12-18; as XSurf).
MAX_SUBMISSIONS = 11

# Seconds after the SENDING line of a job array that nobody can find before it counts as
# never submitted (Replay.recover): well over slurm.SBATCH_TIMEOUT, so that a slow sbatch
# has long ended and squeue shows its job.
LOST_AFTER = 300

# starting_magnetization written for an isolated atom whose moment
# (isolated_atoms.tot_magnetization) is not zero (Replay.calc_config; not asked
# to the user, decision of 2026-12-15). Collinear: only the start, the moment is
# fixed by tot_magnetization. Noncollinear: the moment is FREE (pw.x 7.4.1
# refuses tot_magnetization without nspin = 2, prove_XBulk/spin_tests), and 0.5
# is the start that reached Hund's moment there for Au (0.93 at 100 and
# 160 Ry, 6s1) and C (2.00, 2p2).
ATOM_START = 0.5

# Most repetitions of a vc-relax 'all' whose final scf is above press_conv_thr
# (Replay.repeat_vc_relax). 1-2 are normally enough: each starts closer to the
# minimum; still above after 3 = the cause is another one, the run stops.
MAX_VC_REPEATS = 3

# Angstrom: a vc-relax that changed every component of the cell vectors by less
# than this did not move the cell (repeat_vc_relax).
CELL_MOVED = 1e-4


class Wait(Exception):
    """Some calculation of the current group is not done: stop the walk here."""


class Failed(Exception):
    """The run cannot go on: a calculation failed, a sweep did not converge,
    the fit failed. The message goes to the log ("FAILED <why>"); the rest to
    <prefix>_failed.txt (output.failed_text):
    failures: the Failure of every calculation that failed;
    chain: the vc-relaxes 'all' done one after the other, [(name, output)], when
           the pressure of the final scf stays too high (repeat_vc_relax)."""

    def __init__(self, message, failures=(), chain=()):
        super().__init__(message)
        self.failures, self.chain = tuple(failures), tuple(chain)


@dataclass(frozen=True)
class Failure:
    """One calculation that failed (Replay.group)."""
    phase: str
    name: str
    output: object                 # parser.PwOutput, or None: no output at all
    why: str
    advice: str = ""               # what the user can do, for <prefix>_failed.txt only


@dataclass(frozen=True)
class Record:
    """A complete group of calculations, for the plots (plots.write).
    kind: "ecut_sweep", "kpoints_sweep" or "eos_fit".
      sweeps: values (Ry, or grids), energies (meV/atom), pressures (kbar),
              chosen (index of the chosen point, or None: still extending),
              tolerance (meV/atom);
      eos:    values = volumes (A^3 per cell), energies (eV per cell),
              pressures (kbar), fit (eos.EosFit or None if it failed), n_atoms,
              structure (the structure at V0, Replay.start_at_v0: the lattice
              parameters of the legend)."""
    phase: str
    kind: str
    values: tuple
    energies: tuple
    pressures: tuple
    chosen: int | None = None
    tolerance: float | None = None
    fit: object = None
    n_atoms: int = 1
    structure: object = None       # eos: config.Structure at V0 (its lattice parameters)
    pressure_tolerance: float | None = None   # sweeps: kbar, when the pressure counts
                                   # (Replay.pressure_tol finite: at V0 with volume_percent)


@dataclass(frozen=True)
class Calc:
    """One calculation: name, kind (qe_input.CALCULATIONS), cutoff (Ry), grid,
    structure; atom = the element of an isolated atom (step 6), None for the crystal.
    name: the calculation's folder and files and the pw.x prefix. The phase folder
    (run folder and outdir) already says the phase, so it has only what tells the
    calculation from the others of its phase (user, 2026-12-29: pw.x cuts its paths
    at 256 characters, and P2I4 crashed with the prefix, the cell and the kind twice):
      1_ecut, 2_kpoints, *_check_p<n>   ecut_80_k_8_8_5   (qe_input.point_name);
                                        engine mlip: scf
      3_relax_p<n>                      vc-relax-all_1 (_2, ... repeated), relax
      4_eos_p<n>                        V_45.3048         (Angstrom^3 per cell)
      5_v0_p<n>                         vc-relax-shape, relax
      6_atoms                           Ga_ecut_90;  engine mlip: Ga
    Everything else is the same for the whole run: a changed input needs a new
    prefix (the user's care: nothing is checked).
    Engine mlip: cutoff and grid None; an isolated atom has no structure (None)."""
    name: str
    kind: str
    ecut: float
    kpoints: tuple
    structure: object              # config.Structure
    atom: str | None = None


@dataclass(frozen=True)
class MagneticState:
    """The magnetization of one calculation of the crystal (Replay.keep), for
    output.order_lines. None where pw.x printed nothing (spin none)."""
    phase: str
    name: str
    absolute: float | None         # Bohr mag. per cell
    total: float | None            # Bohr mag. per cell (length of the vector in noncollinear)
    sites: tuple | None            # one per atom (parser._site_moments)


@dataclass(frozen=True)
class Result:
    """What the run found. Made by Replay.walk; written by output.write."""
    ecut: float | None             # chosen cutoff, Ry (None: engine mlip, for all four)
    kpoints: tuple | None          # chosen grid
    ecut_max: float | None         # most converged cutoff computed
    kpoints_max: tuple | None      # most converged grid computed
    fit: object                    # eos.EosFit, per cell
    n_atoms: int
    volumes: tuple                 # E(V) points, Angstrom^3 per cell
    energies: tuple                # eV per cell
    pressures: tuple               # kbar
    deviation: tuple               # pw.x pressure - fit pressure, kbar (eos.pressure_deviation)
    structure: object              # config.Structure at V0 (after the calculations at V0)
    relax_passes: int              # passes of step 3 (0: the mode has no relax)
    eos_passes: int                # passes of steps 4-5
    bulk_energies: tuple           # eV per cell, scf at `structure` (the last recheck;
                                   # engine mlip: its one scf, a single value):
                                   # (ecut, kpoints), (ecut_max, kpoints), (ecut, kpoints_max)
    bulk_pressures: tuple          # kbar, the same three scf: their differences are
                                   # reported as volume errors (output.text)
    atom_energies: dict            # element -> (eV at ecut, eV at ecut_max), isolated atom
                                   # (engine mlip: (eV, None), the model's E0)
    atom_magnetizations: dict      # element -> total magnetization found by pw.x (Bohr mag.)
    crystal_magnetization: float | None = None   # absolute magnetization of the crystal at
                                   # V0 (the scf of the last recheck at the chosen values,
                                   # Bohr mag. per cell); None if pw.x computed none.
                                   # For output.magnetization_lines
    crystal_total: float | None = None   # total magnetization of the same scf (its length in
                                   # noncollinear): ~0 for an antiferromagnet
                                   # (output.magnetization_lines, output.compensated_start)
    crystal_sites: tuple | None = None   # moment of each atom in the same scf (output.site_lines)
    eos_magnetizations: tuple = ()  # absolute magnetization of each E(V) point (None: no spin)
    magnetic_states: tuple = ()    # MagneticState of every calculation of the crystal

    @property
    def composition(self):
        """element -> number of atoms in the cell (of `structure`); tags counted
        with their element (config.element_of: Fe1 and Fe2 are both Fe)."""
        return dict(Counter(element_of(tag) for tag, _ in self.structure.positions))

    def cohesive_energy(self, bulk, column=0):
        """(E_bulk - sum_i n_i E_atom,i) / N in eV/atom, N = atoms in the cell,
        n_i = atoms of element i. bulk: eV per cell; column: 0 = the atoms at
        the chosen cutoff, 1 = at the most converged one (atom_energies).
        Negative for a bound crystal (the user's definition, 2026-12-15)."""
        atoms = sum(n * self.atom_energies[e][column] for e, n in self.composition.items())
        return (bulk - atoms) / sum(self.composition.values())

    @property
    def cohesive(self):
        """The cohesive energy and its convergence errors, eV/atom:
        (E_coh, cutoff error, k-point error).
          E_coh:  scf of the crystal at V0 (bulk_energies[0]) and the atoms,
                  all at the chosen cutoff: the same basis on both sides;
          cutoff: E_coh with crystal AND atoms at ecut_max, minus E_coh;
          k:      the crystal at kpoints_max minus at kpoints, per atom
                  (the atoms are computed at Gamma only: no k error there).
        Engine mlip: one bulk energy (the scf at V0) and no convergence
        parameters, so (E_coh, None, None).
        Used by output.text."""
        coh = self.cohesive_energy(self.bulk_energies[0])
        if len(self.bulk_energies) == 1:
            return coh, None, None
        return (coh, self.cohesive_energy(self.bulk_energies[1], 1) - coh,
                (self.bulk_energies[2] - self.bulk_energies[0]) / sum(self.composition.values()))


def restartable(output):
    """True if pw.x stopped this calculation at max_seconds and a restart can
    go on from where it is: "Maximum CPU time exceeded", no pw.x error, no
    "convergence NOT achieved" (that scf would only stagnate again), and
    for a relax / vc-relax no "bfgs converged" yet. Used by Replay.group."""
    return (output.time_limit and output.error is None and output.scf_converged
            and not output.relax_converged)


def scaled(structure, factor):
    """The structure with its volume times factor (same shape, same crystal
    coordinates), as a new config.Structure (positions in crystal coordinates)."""
    atoms = build_atoms(structure, factor)
    # the tags of structure, not ASE's elements (Fe1 must stay Fe1)
    positions = tuple(zip([tag for tag, _ in structure.positions],
                          map(tuple, atoms.get_scaled_positions().tolist())))
    return relaxed_structure(structure, atoms.cell.array, positions)


def volume_of(structure):
    """Volume of the cell of a structure, Angstrom^3."""
    return cell_volume(build_atoms(structure).cell.array)


def job_name(config, phase):
    """The name of the job arrays of a phase, as squeue shows it. Used by
    Replay._submit and confirm."""
    return f"XB_{config.prefix}_{phase}"


def confirm(config, log, phase, sending, run):
    """Look for the job of a SENDING line without its SUBMIT lines (log.Sending), and if
    SLURM has it (slurm.find) write them. Returns True if they are written. Used by
    Replay.recover and by cli.cmd_stop."""
    job = sending.job or slurm.find(job_name(config, phase), config.run_folder / phase,
                                    sending.time, sending.newest, run)
    if job is None:
        return False
    for name, (task, note) in sending.tasks.items():
        task = 0 if config.engine == "mlip" else task    # engine mlip: one task for all
        log.write(config, phase, name, f"SUBMIT {job}_{task}{note}")
    return True


class Replay:
    """One walk of the sequence of a run (see the module docstring).

    config: config.Config; log: log.Log; states: slurm.queue() of this beat;
    run: subprocess.run (the tests give a fake cluster).
    bulk_modulus: GPa, the B of the pressure tolerance (pressure_tol): None
    until the first fit, then B0 of the fit after each E(V) (walk). Rebuilt
    at every replay from the same files: no state."""

    def __init__(self, config, log, states, run=subprocess.run, dry=False):
        self.config, self.log, self.states, self.run = config, log, states, run
        self.folder = config.run_folder
        self.bulk_modulus = None
        self.dry = dry                 # read only (XBulk plot): no squeue, log, submission
        self.mlip = config.engine == "mlip"    # engine mlip (module docstring)
        self.records = []              # complete groups, for plots.write (Record)
        self.magnetic = {}             # (phase, name) -> MagneticState of every calculation read (keep)
        self.outputs = {}              # (phase, name) -> PwOutput of every good calculation read
        self.crystal = None            # Result without (all) the isolated atoms, once V0 is done
        self.pending = None            # dry: (phase, done, of) where the walk stopped

    @property
    def pressure_tol(self):
        """kbar: the pressure tolerance equivalent to volume_percent with B0 of
        the last fit (convergence.pressure_tolerance), or infinite, so that only
        the energy decides: before the first fit (no B yet: the sweeps and the
        recheck after step 3), and always if the user gives no volume_percent
        (decision of 2026-12-15: a B guessed before the fit, the old probe, and
        a small B0, e.g. graphite without van der Waals, made the pressure
        criterion unstable; the energy alone already converges the pressure
        within ~0.1 kbar on the real runs). Used by sweep and recheck."""
        if self.bulk_modulus is None or self.config.volume_tol is None:
            return float("inf")
        return pressure_tolerance(self.bulk_modulus, self.config.volume_tol)

    # ----------------------------------------------------- one group of calculations

    def outdir(self, phase, name):
        """pw.x's outdir of a calculation: <outdir>/<prefix>/<phase>/<name>
        (config.Config.scratch_folder). One folder per calculation, as in the
        run folder: two calculations never share pw.x's files. XBulk creates it
        and never removes anything in it. Used by _submit."""
        return self.config.scratch_folder / phase / name

    def calc_config(self, calc):
        """The config.Config that writes this calculation: the run's one
        with the calculation's structure; for an isolated atom also only its
        pseudopotential, and:
          spin: always spin-polarized (a free atom usually is, even when the
              crystal is not, e.g. Au 6s1): nspin = 2 if the crystal has spin
              none / collinear, noncollinear with spin-orbit as the crystal if
              noncollinear (the same physics on both sides of E_coh);
          the moment: the user's value for this element (isolated_atoms.
              tot_magnetization, config.Config.atom_moment, required; Hund's
              moment, e.g. Au 1 (6s1), C 2 (2p2)), read by the spin (user's
              decision of 2026-12-15, after prove_XBulk/spin_tests):
              - collinear (nspin = 2): tot_magnetization = the value, the moment
                is FIXED, the same state at every cutoff (why: a free moment
                collapsed in prove_XBulk/Au_fcc_vdw_v2, 160 Ry: 1.00 -> 0.05);
              - noncollinear: pw.x 7.4.1 refuses tot_magnetization ("requires
                nspin=2"), so the moment is FREE from ATOM_START and the value is
                the EXPECTED moment, compared with the one found in the results
                file (output.text); in the spin tests the free moment kept
                Hund's state at both cutoffs (Au 0.93 / 0.92, C 2.00);
              starting_magnetization: ATOM_START for a moment that is not zero
              (with noncolin pw.x computes the magnetization only if one is not
              zero), none for a closed shell (moment 0);
          occupations = 'fixed' (decision of 2026-12-15, prove_XBulk/smearing_tests):
              integer occupations, for every element and spin. In an atom there
              is no Brillouin zone to integrate, so the crystal's smearing has no
              physical role, and it changes the state: with gauss 0.02 Ry a
              degenerate open shell stays spherical with fractional occupations
              (C 2p-up 2/3 x 3: 147 meV above the integer state; Si 61 meV) and
              pw.x's energy is the free energy F = E - TS (C: -TS = -0.21 eV);
              with a gap (Au 6s1) a small smearing and 'fixed' agree exactly;
          the scf (config.Config.atom_electrons = config.ATOM_ELECTRONS with the
              user's isolated_atoms.electrons): conv_thr into thresholds.scf
              (qe_input._settings applies the thresholds after qe, so a conv_thr
              in qe.electrons alone would be overwritten), every other key into
              qe.electrons, on top of the crystal's (e.g. mixing_beta for an atom
              that does not converge: the algorithm, never the physics);
          nosym = .true.: pw.x uses no symmetry at all, the density of the atom
              is free to take any shape (the box, structure.isolated_atom, is
              orthorhombic with three different sides: no degenerate orbitals
              left to wander among). Why not the spherical atom: with
              the approximate functionals an open shell (C 3P) is LOWER in energy
              with a non-spherical density and integer occupations of its p (or
              d) orbitals; that symmetry-broken atom is the usual reference of
              cohesive energies. An s shell (Au 6s1) is spherical anyway.
        Every other setting (qe, vdW, the other thresholds) is the crystal's.
        Used by _submit."""
        config = replace(self.config, structure=calc.structure)
        if calc.atom is None:
            return config
        element = calc.atom
        spin = "noncollinear" if config.spin == "noncollinear" else "collinear"
        system = {k: v for k, v in config.qe.get("system", {}).items()
                  if k not in ("smearing", "degauss")}
        system.update(nosym=True, occupations="fixed")
        if spin == "collinear":                  # noncollinear: free, see above
            system["tot_magnetization"] = config.atom_moment[element]
        start = {element: ATOM_START} if config.atom_moment[element] else {}
        # the atoms' scf: keys of thresholds.scf (conv_thr) there, the rest in qe.electrons
        scf_keys = config.thresholds["scf"].keys()
        thresholds = {**config.thresholds, "scf": {
            **config.thresholds["scf"],
            **{k: v for k, v in config.atom_electrons.items() if k in scf_keys}}}
        electrons = {**config.qe.get("electrons", {}),
                     **{k: v for k, v in config.atom_electrons.items() if k not in scf_keys}}
        return replace(config, pseudos={element: config.pseudos[element]}, spin=spin,
                       starting_magnetization=start, magnetization_angles={},
                       thresholds=thresholds,
                       qe={**config.qe, "system": system, "electrons": electrons})

    def output_path(self, phase, name):
        """The output file of a calculation: <name>.pwo, or <name>.mlo with engine
        mlip (mlip.OUTPUT). Used by group and _read_only."""
        suffix = mlip.OUTPUT if self.mlip else ".pwo"
        return self.folder / phase / name / f"{name}{suffix}"

    def read(self, path, kind):
        """An output as a parser.PwOutput: parser.read_output for pw.x,
        mlip.read_output for the engine mlip. Used by group and _read_only."""
        return (mlip.read_output if self.mlip else read_output)(path, kind)

    def group(self, phase, calcs):
        """The outputs (parser.PwOutput) of calcs, in order, once all are good.

        For each calculation, from its files, the log and the queue:
          in the queue                 -> wait (RUNNING written once);
          good output                  -> kept (OK written once);
          stopped by max_seconds       -> restarted (module docstring, restartable),
                                          at most max_restarts times per start
                                          and as long as it gets somewhere (stalled);
          never submitted, or submitted
          before the last RUN START    -> (re)submitted with the others missing,
                                          at most MAX_SUBMISSIONS times in all;
          else (ended without a good output) -> FAILED: nothing else is submitted
                                          and the run stops, once the others of the
                                          group have left the queue (they run anyway:
                                          <prefix>_failed.txt has them all).
        Missing calculations are written (<name>.pwi) and submitted as one
        job array; then Wait."""
        if self.dry:
            return self._read_only(phase, calcs)
        prefix = self.config.prefix
        outputs, missing, failures, waiting = {}, [], [], False
        restarts = set()                   # names of the calculations to restart
        self.recover(phase, calcs)
        for calc in calcs:
            name = calc.name
            pwo = self.output_path(phase, name)
            submit = self.log.last_submit(prefix, phase, name)
            state = None if submit is None else slurm.task_state(self.states, submit[1], submit[2])
            last = self.log.last_event(prefix, phase, name)
            if state is not None:
                if state == "RUNNING" and last.startswith("SUBMIT"):
                    self.log.write(self.config, phase, name, "RUNNING")
                waiting = True
                continue
            output = self.read(pwo, calc.kind) if pwo.exists() else None
            if output is not None and output.ok:
                if last != "OK":
                    self.log.write(self.config, phase, name, "OK")
                outputs[name] = output
            elif output is not None and restartable(output):
                done = self.log.restarts(prefix, phase, name, self.log.last_start(prefix))
                stalled = self.stalled(phase, calc, output)
                if stalled or done >= self.config.max_restarts:
                    why, output = stalled or (
                        f"stopped by max_seconds after {done} restarts (max_restarts)", output)
                    if not (last or "").startswith("FAILED"):
                        self.log.write(self.config, phase, name, f"FAILED {why}")
                    failures.append(Failure(phase, name, output, why))
                    continue
                restarts.add(name)
                missing.append((calc, name))
            elif submit is None or submit[0] < self.log.last_start(prefix):
                # submitted again only up to MAX_SUBMISSIONS times (decision of
                # 2026-12-12)
                times = self.log.submissions(prefix, phase, name)
                if times >= MAX_SUBMISSIONS:
                    failures.append(Failure(phase, name, output, f"submitted {times} times "
                                            f"(at most {MAX_SUBMISSIONS})"))
                    continue
                missing.append((calc, name))
            else:
                why = "; ".join(output.problems) if output else \
                    f"no output (see {phase}/slurm-{submit[1]}_{submit[2]}.out)"
                advice, where = "", (self.folder / phase, submit[1], submit[2])
                empty = not self.mlip and (output is None or pwo.stat().st_size == 0)
                if empty and (unstarted := slurm.start_failure(*where)):
                    why, advice = unstarted
                elif output is None or not output.finished:
                    # what SLURM said about the task (time limit, memory, crash)
                    said = slurm.task_report(*where)
                    if said:
                        why += f"; slurm: {said}"
                if not (last or "").startswith("FAILED"):
                    self.log.write(self.config, phase, name, f"FAILED {why}")
                failures.append(Failure(phase, name, output, why, advice))
        if failures:
            if waiting:
                raise Wait
            self.outputs.update({(phase, name): o for name, o in outputs.items()})
            others = ", ".join(f.name for f in failures[1:])
            raise Failed(f"{phase}/{failures[0].name}: {failures[0].why}"
                         + (f" (failed too: {others})" if others else ""), failures)
        if missing:
            self._submit(phase, missing, restarts)
            waiting = True
        if waiting:
            raise Wait
        return self.keep(phase, calcs, [outputs[calc.name] for calc in calcs])

    def recover(self, phase, calcs):
        """Before anything else in a phase: a job array given to sbatch without an answer
        (log.Log.unconfirmed). Submitting it again at once would put two pw.x in the same
        files if SLURM had taken it, so:
          SLURM has it (confirm)       -> its SUBMIT lines are written; Wait, because the
                                          queue of this beat may be older than the job;
          squeue fails, or not found   -> Wait: a slow sbatch may still end;
          not found after LOST_AFTER s -> never submitted: the same calculations again,
                                          with the same restarts (their outputs are already
                                          .part<k>.pwo: group could not tell).
        calcs: those of the group; the ones of an input changed since are left to it. Used
        by group."""
        sending = self.log.unconfirmed(self.config.prefix).get(phase)
        if sending is None:
            return
        try:
            found = confirm(self.config, self.log, phase, sending, self.run)
        except slurm.SlurmError:
            raise Wait from None
        if found or (datetime.now() - sending.time).total_seconds() < LOST_AFTER:
            raise Wait
        again = {c.name: c for c in calcs if c.name in sending.tasks}
        if again:
            self._submit(phase, [(calc, name) for name, calc in again.items()],
                         {name for name in again if sending.tasks[name][1]})
            raise Wait

    def stalled(self, phase, calc, output):
        """(why, output for the statistics) if the jobs of this calculation since the last
        "XBulk run" are getting nowhere (diagnosis.no_progress), else None. Only those jobs:
        after a change of the mixing the count starts again. output: the last one, the
        others are its last parts. Used by group."""
        prefix = self.config.prefix
        jobs = self.log.jobs(prefix, phase, calc.name, self.log.last_start(prefix))
        if jobs == 0:
            return None
        parts = self.part_paths(phase, calc.name)[-(jobs - 1):] if jobs > 1 else []
        electrons = {**DEFAULTS["electrons"], **self.config.qe.get("electrons", {})}
        return diagnosis.no_progress([self.read(p, calc.kind) for p in parts] + [output],
                                     int(electrons["electron_maxstep"]))

    def _read_only(self, phase, calcs):
        """group for a dry replay: the outputs if every calculation has a good
        .pwo, otherwise Wait (self.pending says where). Nothing is written."""
        outputs = []
        for calc in calcs:
            pwo = self.output_path(phase, calc.name)
            output = self.read(pwo, calc.kind) if pwo.exists() else None
            if output is not None and output.ok:
                outputs.append(output)
        if len(outputs) < len(calcs):
            self.pending = (phase, len(outputs), len(calcs))
            raise Wait
        return self.keep(phase, calcs, outputs)

    def keep(self, phase, calcs, outputs):
        """outputs as they are, after noting them (self.outputs) and the magnetic state of each crystal
        (self.magnetic -> Result.magnetic_states -> output.order_lines): every
        energy compared or fitted in the run must come from the same state. Not
        the isolated atoms (their moment has its own check). Used by group."""
        for calc, output in zip(calcs, outputs):
            name = calc.name
            self.outputs[(phase, name)] = output
            if phase != "6_atoms":
                self.magnetic[(phase, name)] = MagneticState(
                    phase, name, output.abs_magnetization, output.magnetization,
                    output.site_moments)
        return outputs

    def parts(self, phase, name):
        """How many stopped parts of a calculation are kept (<name>.part<k>.pwo):
        the restarts already made. Used by part_paths and _submit."""
        folder = self.folder / phase / name
        return sum(1 for _ in folder.glob(f"{name}.part*.pwo")) if folder.exists() else 0

    def part_paths(self, phase, name):
        """The stopped parts of a calculation, in the order they ran (part 10 after part 9).
        Used by stalled."""
        folder = self.folder / phase / name
        return [folder / f"{name}.part{k}.pwo" for k in range(1, self.parts(phase, name) + 1)]

    def _submit(self, phase, missing, restarts=()):
        """Write the inputs of the missing calculations and submit them as one
        job array; SENDING <names> in the log before anything is touched (recover),
        SUBMIT <job>_<task> for each when sbatch has answered. Used by group and recover.
        restarts: names of calculations stopped by max_seconds: their output
        becomes <name>.part<k>.pwo and their input gets restart_mode = 'restart'
        (log: "SUBMIT <job>_<task> restart <k>"). The others start from scratch:
        an old output and old parts are removed (a new start, e.g. after a
        FAILED and a new "XBulk run").
        Engine mlip: <name>.json (mlip.write_input, the atoms of mlip_atoms)
        instead of the .pwi, an old .mlo removed, no outdir, no restarts; the
        group is ONE task (slurm.submit, one_task), so every name gets
        "SUBMIT <job>_0"."""
        # restart k = the parts already kept + the output that becomes one now (already done
        # if this is a job sent and lost: recover)
        notes = {name: f" restart {self.parts(phase, name) + self.output_path(phase, name).exists()}"
                 if name in restarts else "" for _, name in missing}
        self.log.sending(self.config, phase, notes)
        for calc, name in missing:
            folder = self.folder / phase / name
            folder.mkdir(parents=True, exist_ok=True)
            if self.mlip:
                (folder / f"{name}{mlip.OUTPUT}").unlink(missing_ok=True)
                atoms, labels = self.mlip_atoms(calc)
                mlip.write_input(folder / f"{name}{mlip.INPUT}", self.config, calc.kind,
                                 atoms, labels)
                continue
            pwo = folder / f"{name}.pwo"
            restart = name in restarts
            if restart:
                if pwo.exists():
                    pwo.rename(folder / f"{name}.part{self.parts(phase, name) + 1}.pwo")
            else:
                pwo.unlink(missing_ok=True)                      # an old, failed output
                for old in folder.glob(f"{name}.part*.pwo"):
                    old.unlink()
            # pw.x's outdir: created here (pw.x may not create missing parents).
            # Nothing in it is removed: a restart needs its files, and a new
            # start (restart_mode = 'from_scratch') overwrites them.
            outdir = self.outdir(phase, name)
            outdir.mkdir(parents=True, exist_ok=True)
            text = pw_input(self.calc_config(calc), calc.ecut, calc.kpoints, calc.kind,
                            outdir=outdir, restart=restart, name=name)
            (folder / f"{name}.pwi").write_text(text)
        job = slurm.submit(self.folder / slurm.JOB_SCRIPT, self.folder / phase,
                           job_name(self.config, phase), notes, run=self.run,
                           one_task=self.mlip)
        for task, (name, note) in enumerate(notes.items()):
            task = 0 if self.mlip else task          # engine mlip: one task for all
            self.log.write(self.config, phase, name, f"SUBMIT {job}_{task}{note}")

    @staticmethod
    def mlip_atoms(calc):
        """(ASE Atoms, labels) of a calculation of the engine mlip: the crystal
        (structure.build_atoms) with its tags as labels, or an isolated atom
        alone without a cell (pbc False: no neighbour within the model's cutoff,
        so its energy is the model's E0). Used by _submit."""
        if calc.atom is not None:
            return Atoms(calc.atom, pbc=False), [calc.atom]
        return build_atoms(calc.structure), [tag for tag, _ in calc.structure.positions]

    # ----------------------------------------------------------------- the sweeps

    def sweep(self, phase, parameter, structure, start, fixed):
        """A convergence sweep of `parameter` ("ecut" or "kpoints") from `start`,
        with the other parameter `fixed`. Returns (chosen value, most converged
        value computed). Points: start + i * step (same step as the input,
        config.CutoffSweep / KpointSweep), first nstep + 1 of them, then
        config.EXTRA_POINTS more at a time, in one job array (convergence.next_step),
        while none is converged, at most max_extra times. The
        pressure counts only after a fit and with volume_percent (pressure_tol)."""
        config = self.config
        if parameter == "ecut":
            sweep = replace(config.ecutwfc, start=start)
            point = lambda i: (sweep.value(i), fixed)                        # noqa: E731
            value = sweep.value
        else:
            sweep = replace(config.kpoints, start=tuple(start))
            point = lambda i: (fixed, sweep.grid(i))                         # noqa: E731
            value = sweep.grid
        n = sweep.nstep + 1
        extensions = 0
        while True:
            outputs = self.group(phase, [Calc(point_name(*point(i)), "scf", *point(i), structure)
                                         for i in range(n)])
            energies = [o.energy_per_atom * 1000 for o in outputs]           # meV/atom
            pressures = [o.pressure for o in outputs]
            index = converged_index(energies, pressures, config.energy_tol, self.pressure_tol)
            action, detail = next_step(index, extensions, config.max_extra)
            # one record per sweep: the last complete iteration replaces the others
            self.records = [r for r in self.records
                            if (r.phase, r.kind) != (phase, f"{parameter}_sweep")]
            self.records.append(Record(
                phase, f"{parameter}_sweep", tuple(value(i) for i in range(n)), tuple(energies),
                tuple(pressures), detail if action == "done" else None, config.energy_tol,
                pressure_tolerance=None if self.pressure_tol == float("inf") else self.pressure_tol))
            if action == "done":
                return value(detail), value(n - 1)
            if action == "failed":
                raise Failed(f"{phase}: {parameter} {detail}")
            extensions = detail
            n += EXTRA_POINTS

    def recheck(self, phase, structure, ecut, kpoints, ecut_max, kpoints_max):
        """Is the convergence kept at this structure? Computes (E*, K*), (Emax, K*)
        and (E*, Kmax); returns (cutoff lost, grid lost, their three outputs, in
        that order: the last recheck's give Result.bulk_energies / bulk_pressures).
        The pressure counts only after a fit and with volume_percent (pressure_tol)."""
        calcs = [Calc(point_name(*point), "scf", *point, structure)
                 for point in ((ecut, kpoints), (ecut_max, kpoints), (ecut, kpoints_max))]
        chosen, best_ecut, best_k = self.group(phase, calcs)

        def lost(a, b):
            return (abs(a.energy_per_atom - b.energy_per_atom) * 1000 > self.config.energy_tol
                    or abs(a.pressure - b.pressure) > self.pressure_tol)
        return lost(chosen, best_ecut), lost(chosen, best_k), (chosen, best_ecut, best_k)

    def reconverge(self, phase, structure, values):
        """After a recheck: (cutoff lost, grid lost) -> new values, swept again at
        this structure from the chosen ones, in the recheck's folder (its points
        are reused). Returns (values, changed?, the recheck's three outputs)."""
        if self.mlip:
            # engine mlip: nothing to converge; one scf at this structure (its
            # energy is E_bulk of the cohesive energy, Result.bulk_energies)
            output, = self.group(phase, [Calc("scf", "scf", None, None, structure)])
            return values, False, (output,)
        ecut, kpoints, ecut_max, kpoints_max = values
        ecut_lost, k_lost, checked = self.recheck(phase, structure, *values)
        if ecut_lost:
            ecut, ecut_max = self.sweep(phase, "ecut", structure, ecut, kpoints)
        if k_lost:
            kpoints, kpoints_max = self.sweep(phase, "kpoints", structure, kpoints, ecut)
        return (ecut, kpoints, ecut_max, kpoints_max), ecut_lost or k_lost, checked

    def isolated_atoms(self, structure, ecut, ecut_max):
        """Step 6: every element alone in a box: orthorhombic, d x 1.05 d x 1.10 d
        with d the distance between images config.Config.atom_distance
        (structure.isolated_atom; 2026-12-16, after vdw_prove: a box of low
        symmetry lifts the degeneracies of open shells; until then the bulk
        cell `structure` scaled, which is no longer used here),
        at the chosen cutoff and at the most converged one, as the crystal.
        Gamma only (user's decision, 2026-12-15): an atom in a large box has no
        dispersion, every grid gives the energy of Gamma, so the bulk's grid
        would only multiply the cost (14x14x14 without symmetry = 2744 k-points);
        Gamma is also the bulk's k-point density in a box s times larger, n/s,
        in the limit of a large box. The k-point error is the crystal's alone
        (Result.cohesive). Spin as in calc_config. One job array, folder 6_atoms.
        Returns ({element: (eV at ecut, eV at ecut_max)}, {element: magnetization}).
        Engine mlip: one atom alone without a cell per element (mlip_atoms), one
        scf: ({element: (eV, None)}, {element: None}) (no cutoff, no spin)."""
        config = self.config
        if self.mlip:
            calcs = [Calc(element, "scf", None, None, None, atom=element) for element in config.elements]
            outputs = self.group("6_atoms", calcs)
            return ({e: (o.energy, None) for e, o in zip(config.elements, outputs)},
                    {e: None for e in config.elements})
        calcs = [Calc(f"{element}_ecut_{e:g}", "scf", e, (1, 1, 1),
                      isolated_atom(element, config.atom_distance), atom=element)
                 for element in config.elements for e in (ecut, ecut_max)]
        try:
            outputs = self.group("6_atoms", calcs)
        except Failed:
            # the atoms that are good, for <prefix>_failed.txt: None where it failed
            good = {name: o for (phase, name), o in self.outputs.items() if phase == "6_atoms"}
            pairs = {e: [good.get(f"{e}_ecut_{cut:g}") for cut in (ecut, ecut_max)]
                     for e in config.elements}
            self.crystal = replace(
                self.crystal,
                atom_energies={e: tuple(o and o.energy for o in pair) for e, pair in pairs.items()},
                atom_magnetizations={e: a.magnetization for e, (a, _) in pairs.items() if a})
            raise
        # outputs come in the order of calcs: two per element
        pairs = dict(zip(config.elements, zip(outputs[::2], outputs[1::2])))
        return ({e: (a.energy, b.energy) for e, (a, b) in pairs.items()},
                {e: a.magnetization for e, (a, b) in pairs.items()})

    # ------------------------------------------------------------------- the walk

    def relaxations(self, phase, kinds, structure, ecut, kpoints):
        """The calculations `kinds`, one after the other, each from the result
        of the previous one; returns the final structure. A vc-relax 'all' is
        repeated from its own result while the final scf is above press_conv_thr
        (repeat_vc_relax). Used by walk (steps 3 and 5)."""
        for kind in kinds:
            calc = Calc("vc-relax-all_1" if kind == "vc-relax" else kind,
                        kind, ecut, kpoints, structure)
            output, = self.group(phase, [calc])
            structure = relaxed_structure(structure, output.cell, output.positions)
            if kind == "vc-relax":
                structure = self.repeat_vc_relax(phase, calc, output, structure)
        return structure

    def repeat_vc_relax(self, phase, calc, output, structure):
        """The vc-relax 'all' again, from its final structure, while the
        pressure of its final scf (the last "P=" of the output) is above
        press_conv_thr; at most MAX_VC_REPEATS times. Returns the final structure.

        Why (decision of 2026-12-15): during a vc-relax pw.x keeps the plane
        waves of the STARTING cell; the final scf rebuilds them on the new cell,
        and if the cell changed a lot it finds a residual (Pulay) stress after
        "bfgs converged". prove_XBulk/graphite_novdw: P = 0.15 kbar at the end of
        the BFGS, 2.54 kbar in the final scf (c +14 %); that volume became the
        centre of the E(V) and V0 fell outside it. A new vc-relax from there
        starts with the right plane waves and moves the cell little: the
        residual stress shrinks fast (standard QE practice).
        Only the vc-relax 'all': at fixed volume (vc-relax 'shape') the energy
        comes from the final scf anyway and a residual deviatoric stress
        changes it only at second order (user's decision).

        calc, output: the vc-relax just done and its output; structure: its result.
        Each repetition is a new calculation in the same phase folder
        (vc-relax-all_2, ...). Fails if the last one did not move the cell
        (CELL_MOVED: the residual is not due to the basis, but e.g. to the noise of
        the stress) or if the pressure is still too high after MAX_VC_REPEATS; the
        diagnosis (diagnosis.pressure_lines) is in <prefix>_failed.txt."""
        limit = self.config.thresholds["vc_relax"]["press_conv_thr"]
        chain = [(calc.name, output)]
        for repeat in range(MAX_VC_REPEATS + 1):
            if abs(output.pressure) <= limit:
                return structure
            why = (f"{phase}/{calc.name}: P = {output.pressure:.2f} kbar in the final "
                   f"scf, above press_conv_thr = {limit} kbar")
            if repeat == MAX_VC_REPEATS:
                raise Failed(f"{why} after {MAX_VC_REPEATS} repetitions of the vc-relax",
                             chain=chain)
            moved = build_atoms(structure).cell.array - build_atoms(calc.structure).cell.array
            if np.abs(moved).max() < CELL_MOVED:
                raise Failed(f"{why}, and the vc-relax did not move the cell: the residual "
                             "stress is not due to the plane waves (is the cutoff enough "
                             "for the stress?)", chain=chain)
            calc = replace(calc, name=f"vc-relax-all_{repeat + 2}", structure=structure)
            output, = self.group(phase, [calc])
            chain.append((calc.name, output))
            structure = relaxed_structure(structure, output.cell, output.positions)

    def walk(self):
        """The whole sequence (module docstring); returns a Result."""
        config = self.config
        after, point_kind, at_v0 = MODES[config.mode]
        structure = config.structure

        # 1-2. convergence sweeps at the input cell (engine mlip: none, nothing
        #      to converge)
        if self.mlip:
            values = (None, None, None, None)
        else:
            middle = config.kpoints.grid(config.kpoints.nstep // 2)
            ecut, ecut_max = self.sweep("1_ecut", "ecut", structure, config.ecutwfc.start,
                                        middle)
            kpoints, kpoints_max = self.sweep("2_kpoints", "kpoints", structure,
                                              config.kpoints.start, ecut)
            values = (ecut, kpoints, ecut_max, kpoints_max)

        # 3. relax / vc-relax after the convergence, until the convergence holds there
        relax_passes = 0
        if after:
            for relax_passes in range(1, MAX_PASSES + 1):
                structure = self.relaxations(f"3_relax_p{relax_passes}", after, structure,
                                             *values[:2])
                if self.mlip:              # no convergence to recheck
                    break
                values, changed, _ = self.reconverge(f"3_check_p{relax_passes}", structure,
                                                     values)
                if not changed:
                    break
            else:
                raise Failed(f"convergence lost after every relax ({MAX_PASSES} passes)")

        # 4-5. E(V) around the centre, fit, calculations and recheck at V0
        centre = structure
        for eos_passes in range(1, MAX_PASSES + 1):
            points = [Calc(f"V_{volume_of(at):.4f}", point_kind, values[0], values[1], at)
                      for at in (scaled(centre, f) for f in config.volume_factors)]
            outputs = self.group(f"4_eos_p{eos_passes}", points)
            volumes = [o.volume for o in outputs]
            energies = [o.energy for o in outputs]
            pressures = [o.pressure for o in outputs]
            try:
                fit = fit_eos(volumes, energies)
            except EosError as error:
                self.records.append(Record(f"4_eos_p{eos_passes}", "eos_fit", tuple(volumes),
                                           tuple(energies), tuple(pressures),
                                           n_atoms=outputs[0].n_atoms))
                raise Failed(f"4_eos_p{eos_passes}: {error}") from None
            # from here on the pressure counts (pressure_tol), with B0 of the fit,
            # if the user gives volume_percent: recheck at V0, new sweeps there
            self.bulk_modulus = fit.b0
            at = self.start_at_v0(centre, outputs, fit.v0, point_kind)
            # the E(V) with its fit and the lattice at V0 (plots: the legend)
            self.records.append(Record(f"4_eos_p{eos_passes}", "eos_fit", tuple(volumes),
                                       tuple(energies), tuple(pressures), fit=fit,
                                       n_atoms=outputs[0].n_atoms, structure=at))
            at = self.relaxations(f"5_v0_p{eos_passes}", at_v0, at, *values[:2])
            values, changed, checked = self.reconverge(f"5_check_p{eos_passes}", at, values)
            if not changed:
                break
        else:
            raise Failed(f"convergence lost at V0 every time ({MAX_PASSES} passes)")

        # `checked` is the last recheck, which kept the convergence: its values are
        # final. Kept without the atoms: if one fails, <prefix>_failed.txt still has
        # the results of the crystal
        self.crystal = Result(
            ecut=values[0], kpoints=None if values[1] is None else tuple(values[1]),
            ecut_max=values[2], kpoints_max=None if values[3] is None else tuple(values[3]),
            fit=fit, n_atoms=outputs[0].n_atoms,
            volumes=tuple(volumes), energies=tuple(energies), pressures=tuple(pressures),
            deviation=tuple(pressure_deviation(fit, volumes, pressures).tolist()),
            structure=at, relax_passes=relax_passes, eos_passes=eos_passes,
            bulk_energies=tuple(o.energy for o in checked),
            bulk_pressures=tuple(o.pressure for o in checked), atom_energies={},
            atom_magnetizations={}, crystal_magnetization=checked[0].abs_magnetization,
            crystal_total=checked[0].magnetization, crystal_sites=checked[0].site_moments,
            eos_magnetizations=tuple(o.abs_magnetization for o in outputs),
            magnetic_states=tuple(self.magnetic.values()))

        # 6. isolated atoms at the final values: the cohesive energy
        atom_energies, moments = self.isolated_atoms(at, values[0], values[2])
        return replace(self.crystal, atom_energies=atom_energies, atom_magnetizations=moments)

    def start_at_v0(self, centre, outputs, v0, point_kind):
        """The structure at V0 where the calculations at V0 start: with vc-relax
        'shape' E(V) points, the shape interpolated from their relaxed cells
        (eos.shape_at_volume) with the centre's crystal coordinates; otherwise
        the centre scaled isotropically."""
        if point_kind != "vc-relax-shape":
            return scaled(centre, v0 / volume_of(centre))
        cell = shape_at_volume(centre.bravais, [o.cell for o in outputs], v0)
        start = scaled(centre, 1.0)                    # crystal coordinates
        return relaxed_structure(start, cell, start.positions)


def advance(config, log, states, run=subprocess.run):
    """One beat for one run: replay its sequence and act. Returns
    ("running", None), ("failed", why) or ("done", Result); on failed / done
    the run event (FAILED <why> / DONE <results file>) is written in the log,
    after <prefix>_failed.txt (output.write_failed) / the results file (output.write).
    states: slurm.queue() of this beat (one squeue for all runs).
    Used by daemon.beat."""
    replay = Replay(config, log, states, run)
    try:
        result = replay.walk()
    except Wait:
        return "running", None
    except Failed as failure:
        try:
            where = f"see {output.write_failed(config, replay, failure).name}"
        except Exception as error:                   # the report never blocks FAILED
            where = f"report not made ({type(error).__name__}: {error})"
        log.run_event(config, f"FAILED {failure} ({where})")
        return "failed", str(failure)
    try:
        made = plots.write(config, replay.records)
    except Exception as error:                       # a plot never blocks DONE
        made = f"not made ({type(error).__name__}: {error})"
    path = output.write(config, result, made)        # before DONE: a failure here is retried
    log.run_event(config, f"DONE {path}")
    return "done", result
