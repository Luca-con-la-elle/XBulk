"""Read the YAML input file into a Config.

XBulk does NOT check the input (decision of 2026-12-12): a wrong value is the
user's responsibility, and pw.x or SLURM will say what is wrong. load_config
only checks that everything NEEDED is there (the required entries, a
pseudopotential file for every element, one of the four modes) and that the
k-point grids of the sweep respect the symmetry of the lattice
(kpoints.check_sweep). Everything else is read as it is.

Who uses this module:
- load_config: the commands of cli.py and every beat of daemon.beat
- structure.build_atoms reads Config.structure; qe_input.py reads most of Config
- kpoints.check_sweep reads KpointSweep; workflow.py
  reads the sweeps, the eos settings and the mode
- lattice.py, eos.py and qe_input.py import LATTICE_PARAMETERS and ANGLES;
  structure.py and kpoints.py raise ConfigError

An entry left empty in the YAML ("spin:" with nothing after it) counts as not
given: an optional one gets its default, a required one is reported missing.
This is what makes input_template.yaml usable as it is.
"""

import os
import re
from dataclasses import dataclass, field
from math import cos, radians, sin
from pathlib import Path

import yaml

# ------------------------------------------------------------------- constants

# Lattice name -> parameters the user gives (lengths in Angstrom, angles in
# degrees). The same names are the keys of lattice.CENTRING, where the vectors
# are built; lattice.parameters_from_vectors returns exactly these.
LATTICE_PARAMETERS = {
    "sc": ("a",),
    "bcc": ("a",),
    "fcc": ("a",),
    "tet": ("a", "c"),
    "bct": ("a", "c"),
    "ortho": ("a", "b", "c"),
    "ortho_c": ("a", "b", "c"),
    "ortho_bc": ("a", "b", "c"),
    "ortho_fc": ("a", "b", "c"),
    "hex": ("a", "c"),
    "rhombo": ("a", "alpha"),
    "mono": ("a", "b", "c", "beta"),
    "mono_c": ("a", "b", "c", "beta"),
    "tric": ("a", "b", "c", "alpha", "beta", "gamma"),
}

# Parameters that are angles: they do not scale with the volume
# (qe_input.calculation_name, eos.scaled_parameters).
ANGLES = ("alpha", "beta", "gamma")

# Values of "spin" -> what qe_input._settings writes in &SYSTEM.
# noncollinear always includes spin-orbit (lspinorb).
SPIN = {
    "none": {},                                         # nspin = 1, pw.x default
    "collinear": {"nspin": 2},
    "noncollinear": {"noncolin": True, "lspinorb": True},
}

# The two ways to write the atoms: crystal coordinates of the primitive cell,
# or Cartesian coordinates in Angstrom (converted by structure.build_atoms).
POSITION_KEYS = {"positions_crystal": "crystal", "positions_angstrom": "angstrom"}

# Tags of the atoms (user, 2026-12-18): in the positions an atom is written with
# its element ("Fe") or with a TAG as pw.x allows it, the element followed by a
# suffix ("Fe1", "Fe2", "Fe_", "Cr-a"), at most 3 characters in all. Every tag is
# one pw.x species (ATOMIC_SPECIES): e.g. the two sublattices of an
# antiferromagnet, Fe1 with starting magnetization +0.5 and Fe2 with -0.5. The
# suffix must start with a digit, "_" or "-", so that "Co" is cobalt and not
# C + "o" (pw.x would read it the same way; a letter right after the symbol is
# refused here). element_of reads the element of a tag with this pattern.
TAG = re.compile(r"^([A-Z][a-z]?)([0-9_-][0-9A-Za-z_-]*)?$")
TAG_LENGTH = 3                 # pw.x's limit on the length of a species label

# pw.x namelists (the "&..." blocks) of the "qe" section; qe_input._settings
# fills the same five.
NAMELISTS = ("control", "system", "electrons", "ions", "cell")

# The four modes (PLAN.md): mode -> (calculations after the convergence
# sweeps, calculation of every E(V) point, calculations at V0). The names are
# those of qe_input.CALCULATIONS. With "scf", nothing is computed at V0 but
# the recheck of the convergence (workflow.Replay.walk).
MODES = {
    "scf": ((), "scf", ()),
    "relax+scf": (("relax",), "scf", ("relax",)),
    "vc-relax": (("vc-relax",), "vc-relax-shape", ("vc-relax-shape",)),
    "vc-relax+relax": (("vc-relax", "relax"), "vc-relax-shape", ("vc-relax-shape", "relax")),
}

# Convergence thresholds of pw.x, used when the "thresholds" section does not
# give them (the values of the user's hand-written inputs). qe_input._settings
# puts each one in its namelist and only in the calculations it concerns:
# scf -> every calculation; relax -> relax and both vc-relax; vc_relax -> both vc-relax.
# conv_thr 1e-8 (user's decision, 2026-12-15; was 1e-10, a few orders stricter
# than needed): the energy error is quadratic in the error of the density, so
# 1e-8 Ry is ~4 orders below 1 meV/atom; the stress is linear in it, and the
# pressure is only judged at the end (workflow.Replay.pressure_tol). The same
# value for every calculation, the isolated atoms included.
THRESHOLDS = {
    "scf": {"conv_thr": 1.0e-8},                                   # Ry, &ELECTRONS
    "relax": {"etot_conv_thr": 1.0e-4, "forc_conv_thr": 1.0e-3},   # Ry, Ry/bohr, &CONTROL
    "vc_relax": {"press_conv_thr": 0.5},                           # kbar, &CELL
}

# The scf of the isolated atoms (step 6, workflow.Replay.calc_config): defaults of
# the optional section isolated_atoms.electrons, written in the template, put on
# top of the crystal's &ELECTRONS (qe.electrons and thresholds.scf). Decisions
# of 2026-12-15 (user), from prove_XBulk/smearing_tests and mixing_tests_Ni:
# - the atoms have integer occupations (occupations 'fixed', the physics, the same
#   for every element); then a d shell with a small HOMO-LUMO gap (Ni: 66 meV)
#   flips its occupations during the scf and stagnates at ~1e-7 Ry, while the
#   crystal's conv_thr is 1e-8: no mixing setting fixed it;
# - conv_thr 1e-6 Ry: stopping there changes the energy of the atom by <= 80
#   micro-eV (Ni, Au), more than 10 times below a tolerance of 1 meV/atom;
# - electron_maxstep: 500 for EVERY calculation (qe_input.DEFAULTS; user, 2026-12-15):
#   Ni noncollinear crosses 1e-6 at iteration 205-266; a cap, not a cost (Ni
#   collinear stops at 55), so no atom-specific value is needed.
# A missing convergence of an atom is fixed by the user in that section, by the
# algorithm only (mixing_beta, mixing_mode, diagonalization, ...), never by
# changing the physics (user's principle, 2026-12-15).
ATOM_ELECTRONS = {"conv_thr": 1.0e-6}

# pw.x's max_seconds is this fraction of the time of the job (Config.max_seconds):
# pw.x stops before SLURM kills the job, so that it writes its files and its
# output ends cleanly. A fraction, not a fixed margin (user's choice, 2026-12-14):
# a fixed "time - 900 s" was negative for jobs shorter than 15 min, a fraction
# is always positive and grows with the job (10 % of a 30 min job = 3 min).
MAX_SECONDS_FRACTION = 0.9


# Default number of restarts of a calculation stopped by max_seconds, per
# "XBulk run" (Config.max_restarts, workflow.Replay.group). 10 (user,
# 2026-12-17; was 20, as scripts/true_restart.sh): with 2-hour jobs ~20 hours of
# one calculation, enough for a costly relax. electron_maxstep and nstep keep
# pw.x's meaning (per job: the user's choice, 2026-12-17).
DEFAULT_MAX_RESTARTS = 10

# Extensions of a sweep that has no converged point (workflow.Replay.sweep,
# convergence.next_step; user, 2026-12-18, as XSurf): each one adds
# EXTRA_POINTS points with the same step, computed together (one job array: one
# wait in the queue instead of three); at most max_extra extensions, then FAILED.
EXTRA_POINTS = 3
DEFAULT_MAX_EXTRA = 3

# The engines that compute energies, forces and stress (user, 2026-12-22):
# "qe" = pw.x (the default, everything above); "mlip" = a machine-learning
# interatomic potential (a MACE foundation model) through ASE, run by
# the jobs (mlip.compute, "python -m XBulk.mlip" written by XBulk in job.sh: the
# user still runs "XBulk run"). The sequence of the run is the same;
# with "mlip" there is nothing to converge (no cutoff, no k-points: the
# sweeps and the rechecks are skipped, workflow.Replay.walk) and the magnetism
# is ignored (spin "none"). The model is used as it is: its limits (training,
# softening) are not corrected (user's rule, 2026-12-22).
ENGINES = ("qe", "mlip")

# The "mlip" section: entry -> (default, allowed values or None = any). Only the
# entries the code branches on have a list (as mode and spin); model and
# cluster are required (MLIP_REQUIRED).
#   dtype:      precision of the model; float64 by default: the run compares
#               small differences of energy (meV/atom, sigma in meV/A^2), and
#               float32 noise is of the same order
#   backend:    "ase" (one structure at a time, symmetry kept by FixSymmetry,
#               BFGS or FIRE) or "torchsim" (every calculation of a kind of the
#               group in one batch on the GPU, the same criteria and optimizers:
#               mlip.compute_torchsim, dispersion included; not with the model emt)
#   device:     "auto" = cuda if the job sees a GPU (the gres of mlip.cluster),
#               otherwise cpu; or "cuda" / "cpu"
#   dispersion: True = D3(BJ) added to the model (mace_mp); a choice of the
#               physics, as vdw_corr with pw.x: False by default
#   optimizer:  "bfgs" (as pw.x) or "fire": the algorithm, tunable when a relax
#               does not converge (never the physics)
MLIP_DEFAULTS = {
    "dtype": ("float64", ("float32", "float64")),
    "backend": ("ase", ("ase", "torchsim")),
    "device": ("auto", ("auto", "cuda", "cpu")),
    "dispersion": (False, (False, True)),
    "optimizer": ("bfgs", ("bfgs", "fire")),
}
MLIP_REQUIRED = ("model", "cluster")

# mlip.launcher (optional, user, 2026-12-22): free text that XBulk puts in front of
# the command it adds at the end of job.sh ("<launcher> <python> -m XBulk.mlip";
# slurm.mlip_command), e.g. "srun" or "time". The user writes only the
# header and the setup (module load, export) in mlip.cluster: the command itself is
# always the same (the python of XBulk's venv), so XBulk writes it; whatever must
# go in front of it on the same line goes here. Default: nothing.
DEFAULT_LAUNCHER = ""

# The model "emt": ASE's EMT calculator (effective medium theory: Al, Cu, Ag,
# Au, Ni, Pd, Pt, plus H, C, N, O), instead of a MACE model. Only to test the
# chain of a run (the tests, a first try on a cluster) in seconds and without
# a GPU: not a physics choice.
EMT_MODEL = "emt"


class ConfigError(ValueError):
    """Something needed is missing from the input (or a k-point grid breaks
    the symmetry). Raised here, in structure.build_atoms and in
    kpoints.check_grid; the CLI shows its message without a traceback."""


# ------------------------------------------------------------- data containers
# @dataclass writes __init__ from the list of fields; frozen=True forbids
# changing a field by accident.

@dataclass(frozen=True)
class Structure:
    """The crystal. Made by _structure, used by structure.build_atoms; also
    made by structure.relaxed_structure from the result of a relax / vc-relax.
    Either bravais + parameters are filled, or cell_vectors."""
    bravais: str | None            # lattice name; None if cell_vectors is given
    parameters: dict               # e.g. {"a": 4.08}; {} if cell_vectors is given
    cell_vectors: tuple | None     # three rows, Angstrom
    positions: tuple               # ((symbol, (x, y, z)), ...), in `units`
    units: str = "crystal"         # "crystal" or "angstrom"; see POSITION_KEYS


@dataclass(frozen=True)
class CutoffSweep:
    """Cutoffs of the sweep, Ry. Points added to a sweep that has not converged
    keep the same step (value(i) with i > nstep)."""
    start: float
    step: float
    nstep: int

    def value(self, i):
        """Cutoff number i (from 0); i may exceed nstep (added points)."""
        return self.start + i * self.step

    @property                      # sweep.values, without ()
    def values(self):
        """The nstep + 1 cutoffs of the initial sweep."""
        return [self.value(i) for i in range(self.nstep + 1)]


@dataclass(frozen=True)
class KpointSweep:
    """K-point grids of the sweep: grid i adds i * step to all three numbers."""
    start: tuple                   # (n1, n2, n3)
    step: int
    nstep: int

    def grid(self, i):
        """Grid number i (from 0); i may exceed nstep (added points)."""
        return tuple(n + i * self.step for n in self.start)

    @property
    def grids(self):
        """The nstep + 1 grids of the initial sweep. Used by kpoints.check_sweep."""
        return [self.grid(i) for i in range(self.nstep + 1)]


@dataclass(frozen=True)
class Mlip:
    """The "mlip" section (engine mlip; MLIP_DEFAULTS). Made by _mlip; written into
    every input of a calculation by mlip.write_input, read by
    mlip.compute in the job."""
    model: str                     # absolute path of a model file, a name known to
                                   # mace_mp (downloaded: needs internet), or EMT_MODEL
    dtype: str = "float64"
    backend: str = "ase"
    device: str = "auto"
    dispersion: bool = False
    optimizer: str = "bfgs"


@dataclass(frozen=True)
class Config:
    """The whole input: the result of load_config."""
    structure: Structure           # -> structure.build_atoms
    prefix: str                    # start of every calculation name (qe_input.calculation_name)
    pseudo_dir: Path | None        # -> qe_input._settings; None with engine mlip
    pseudos: dict                  # element -> file name; -> qe_input.pw_input
    dual: float | None             # ecutrho / ecutwfc; -> qe_input._settings; None with mlip
    spin: str                      # key of SPIN; -> qe_input._settings
    starting_magnetization: dict   # tag or element -> value; {} if not given (by_tag);
                                   # -> qe_input._set_magnetization
    mode: str                      # key of MODES
    ecutwfc: CutoffSweep | None    # None with engine mlip: nothing to converge
    kpoints: KpointSweep | None    # None with engine mlip
    energy_tol: float              # meV/atom, convergence rule (convergence.converged_index)
    volume_tol: float | None       # percent: |dV0/V0| tolerated at V0 (convergence.pressure_tolerance);
                                   # None: the pressure is only reported (workflow.Replay.pressure_tol)
    max_extra: int                 # extensions of EXTRA_POINTS points of a sweep (convergence.next_step)
    max_restarts: int              # restarts of a calculation stopped by max_seconds (workflow.Replay.group)
    eos_points: int                # number of volumes of the E(V)
    volume_range: float            # 0.05: volumes from 0.95 to 1.05 x the centre
    thresholds: dict               # {"scf": {...}, "relax": {...}, "vc_relax": {...}}, see THRESHOLDS
    qe: dict                       # {namelist: {key: value}}: free pw.x settings
    cluster: str                   # the job script of the engine, as written by the user:
                                   # "cluster" for qe, "mlip.cluster" for mlip
    run_dir: Path                  # parent of the run folder
    outdir: Path | None            # parent of pw.x's outdirs (e.g. on $SCRATCH): see scratch_folder;
                                   # optional with engine mlip, which writes nothing there
    atom_moment: dict              # element -> tot_magnetization of its isolated atom (Bohr
                                   # magnetons): the moment is FIXED, one per element (required)
    atom_distance: float | None    # Angstrom, shortest distance between an isolated atom and
                                   # its images: the box is the bulk cell at V0 scaled to it
                                   # (structure.isolated_atom); None with engine mlip: the
                                   # atom is alone without a cell (REQUIRED_MLIP)
    # &ELECTRONS of the isolated atoms on top of the crystal's: ATOM_ELECTRONS
    # with the user's isolated_atoms.electrons over it (workflow.Replay.calc_config)
    atom_electrons: dict = field(default_factory=lambda: dict(ATOM_ELECTRONS))
    source: Path | None = None     # the YAML file that was read
    # tag or element -> (angle1, angle2) in degrees: the direction of the starting
    # moment with spin noncollinear (by_tag; qe_input._set_magnetization); {} if not given
    magnetization_angles: dict = field(default_factory=dict)
    engine: str = "qe"             # key of ENGINES
    mlip: Mlip | None = None       # the "mlip" section with engine mlip, else None
    launcher: str = DEFAULT_LAUNCHER   # mlip.launcher: in front of the command of the job
                                   # (engine mlip; slurm.mlip_command)

    @property
    def elements(self):
        """The elements of the crystal (tags read by element_of), in order of
        first appearance: the keys of pseudos and isolated_atoms."""
        # dict.fromkeys removes repeated elements and keeps the order
        return tuple(dict.fromkeys(element_of(tag) for tag, _ in self.structure.positions))

    @property
    def species(self):
        """The tags of the crystal in order of first appearance: one pw.x species
        each, and this order is their index i in starting_magnetization(i),
        angle1(i), ... (qe_input._set_species, _set_magnetization). Without tags
        the same as elements."""
        return tuple(dict.fromkeys(tag for tag, _ in self.structure.positions))

    @property
    def run_folder(self):
        """<run_dir>/<prefix>: the folders of the calculations, job.sh, the results."""
        return self.run_dir / self.prefix

    @property
    def scratch_folder(self):
        """<outdir>/<prefix>: pw.x's files of the run. Each calculation gets
        <scratch_folder>/<phase>/<name>/ as its pw.x outdir (workflow.Replay.outdir):
        the user chooses where (decision of 2026-12-14: on $SCRATCH, not in the
        run folder, which may be on a filesystem with a small quota). XBulk never
        removes anything there: the scratch filesystem cleans itself."""
        return self.outdir / self.prefix

    @property
    def volume_factors(self):
        """The eos_points values of V / V_centre, equally spaced from
        1 - volume_range to 1 + volume_range (odd number: the middle one is 1).
        Each one goes to qe_input.pw_input as volume_factor, which scales the
        primitive vectors by volume_factor^(1/3)."""
        step = 2 * self.volume_range / (self.eos_points - 1)
        return [1 - self.volume_range + i * step for i in range(self.eos_points)]

    @property
    def max_seconds(self):
        """pw.x's max_seconds: the time of the job (the "#SBATCH --time" or
        "-t" line of the job script, walltime_seconds) times MAX_SECONDS_FRACTION,
        in whole seconds (pw.x reads a number; int() rounds down, so pw.x
        stops a little earlier, never later); None if the script gives no time.
        Used by qe_input._settings, where the user's own control.max_seconds wins."""
        seconds = walltime_seconds(self.cluster)
        return None if seconds is None else int(seconds * MAX_SECONDS_FRACTION)


# --------------------------------------------------------------------- helpers

def element_of(tag):
    """The element of an atom's tag: "Fe1" -> "Fe", "Cr-a" -> "Cr", "Co" -> "Co"
    (TAG). ConfigError if the tag is longer than TAG_LENGTH or its symbol is not
    an element. Used by Config.elements, load_config, structure.build_atoms,
    qe_input._set_species, workflow.Result.composition."""
    from ase.data import chemical_symbols
    match = TAG.match(str(tag))
    if len(str(tag)) > TAG_LENGTH or match is None or match[1] not in chemical_symbols[1:]:
        raise ConfigError(f"structure: {tag!r} is not an element or a tag of one (element + "
                          f"suffix starting with a digit, _ or -, at most {TAG_LENGTH} "
                          "characters, e.g. Fe1)")
    return match[1]


def by_tag(values, tag):
    """The value of a per-tag entry (starting_magnetization, magnetization_angles)
    for one tag: its own value, else the value of its element, else None
    ({"Fe": 0.5} applies to Fe1 and Fe2; {"Fe1": 0.5, "Fe2": -0.5} sets each).
    Used by qe_input._set_magnetization."""
    if tag in values:
        return values[tag]
    return values.get(element_of(tag))


def start_moments(config):
    """{tag: starting moment} of every species; {} for spin none, or if nothing starts
    magnetic. collinear: a number, starting_magnetization (its sign is up / down);
    noncollinear: a vector (x, y, z), starting_magnetization along
    magnetization_angles (default z), on the axes of the cell. As XSurf's.
    Used by output.compensated_start, output.changed_order (through order_lines)."""
    if config.spin == "none":
        return {}
    out = {}
    for tag in config.species:
        value = by_tag(config.starting_magnetization, tag) or 0.0
        if config.spin == "noncollinear":
            polar, azimuth = (radians(a) for a in by_tag(config.magnetization_angles, tag) or (0, 0))
            out[tag] = (value * sin(polar) * cos(azimuth), value * sin(polar) * sin(azimuth),
                        value * cos(polar))
        else:
            out[tag] = float(value)
    return out if any(by_tag(config.starting_magnetization, t) for t in config.species) else {}


def walltime_seconds(script):
    """Seconds of the "#SBATCH --time=..." (or "-t ...") line of a job script,
    or None. SLURM formats: "minutes", "minutes:seconds", "hours:minutes:seconds",
    "days-hours", "days-hours:minutes", "days-hours:minutes:seconds".
    Used by Config.max_seconds."""
    match = re.search(r"^#SBATCH\s+(?:--time[=\s]|-t\s*)\s*(\S+)", script, re.M)
    if match is None:
        return None
    text = match[1].strip("\"'")
    days, _, clock = text.rpartition("-")         # "1-12:00" -> "1", "12:00"
    parts = [int(p) for p in clock.split(":")]
    if days:
        # with days the first number is hours: d-h, d-h:m, d-h:m:s
        hours, minutes, seconds = (parts + [0, 0])[:3]
        return ((int(days) * 24 + hours) * 60 + minutes) * 60 + seconds
    # without days: m, m:s, h:m:s
    if len(parts) == 3:
        return (parts[0] * 60 + parts[1]) * 60 + parts[2]
    if len(parts) == 2:
        return parts[0] * 60 + parts[1]
    return parts[0] * 60


def _given(data):
    """The entries of a mapping that are not empty (None = left empty)."""
    return {k: v for k, v in (data or {}).items() if v is not None}


def _need(data, keys, where):
    """Raise ConfigError if one of keys is missing from data. Used for the
    required entries; nothing else is checked."""
    missing = [k for k in keys if k not in data]
    if missing:
        raise ConfigError(f"{where}: missing {', '.join(missing)}")


def _value(value):
    """A value of the YAML as pw.x needs it: PyYAML reads 1e-10 (and Fortran's
    1d-10) as text, which would be written between quotes; make it a number."""
    if isinstance(value, str) and re.fullmatch(r"[+-]?[\d.]+[eEdD][+-]?\d+", value):
        return float(re.sub("[dD]", "e", value))
    return value


def _structure(data):
    """The "structure" section -> Structure. Needs bravais (with its
    parameters) or cell_vectors, and positions_crystal or positions_angstrom."""
    data = _given(data)
    if "bravais" not in data and "cell_vectors" not in data:
        raise ConfigError("structure: give bravais (with its parameters) or cell_vectors")
    given = [key for key in POSITION_KEYS if key in data]
    if not given:
        raise ConfigError("structure: give positions_crystal or positions_angstrom")
    key = given[0]
    if "bravais" in data:
        bravais = data["bravais"]
        if bravais not in LATTICE_PARAMETERS:
            raise ConfigError(f"structure: bravais must be one of {', '.join(LATTICE_PARAMETERS)}")
        _need(data, LATTICE_PARAMETERS[bravais], f"structure ({bravais})")
        parameters = {p: float(data[p]) for p in LATTICE_PARAMETERS[bravais]}
        vectors = None
    else:
        bravais, parameters = None, {}
        vectors = tuple(tuple(float(x) for x in row) for row in data["cell_vectors"])
    # each row is [symbol, x, y, z]; the star collects the three numbers
    positions = tuple((symbol, tuple(float(x) for x in xyz)) for symbol, *xyz in data[key])
    return Structure(bravais, parameters, vectors, positions, POSITION_KEYS[key])


def _folder(value, base):
    """A folder of the YAML: $VARIABLES and ~ expanded, a relative path starts
    from the YAML's folder (base). Used for pseudo_dir, outdir and run_dir.
    The variables are expanded by the process that reads the YAML (the daemon,
    started from the user's shell or a login shell of cron), so e.g. $SCRATCH
    becomes an absolute path in the pw.x inputs."""
    return (base / os.path.expanduser(os.path.expandvars(str(value)))).resolve()


# ------------------------------------------------------------------ main function

REQUIRED = ("structure", "pseudo_dir", "pseudos", "dual", "spin", "mode", "convergence",
            "isolated_atoms", "outdir", "cluster")

# Required with engine mlip (user, 2026-12-22): no pseudopotentials, dual, spin or
# sweeps (they are pw.x's: if written they are ignored, as any entry XBulk does not
# use), and the job script is mlip.cluster instead of cluster. No isolated_atoms
# either (user, 2026-12-22): with a local potential the isolated atom is ONE atom
# without a cell (pbc False, workflow.Replay.mlip_atoms). It has no neighbour within
# the cutoff of the model, so its energy is exactly the model's reference E0(Z),
# with no box to converge; a periodic box would add nothing for MACE (images
# beyond r_cut = 6 A are not seen) and would be wrong with D3, whose cutoff
# (~50 A) reaches the images.
# outdir neither: it is the folder of pw.x's temporary files (Replay.outdir),
# the engine mlip writes nothing there; read if given (the same file for both engines).
REQUIRED_MLIP = ("structure", "mode", "mlip")


def _model(value, base, check):
    """mlip.model -> Mlip.model. EMT_MODEL stays as it is. A path (it has a "/" or
    ends in ".model") is expanded as the folders (_folder: $VARIABLES, ~, relative to
    the YAML) and, if check, must exist, as a pseudopotential file. Anything else is a
    name for mace_mp (e.g. "medium-mpa-0"), downloaded by mace in the job: the compute
    nodes of leonardo have no internet, so a file is the safe choice.
    Used by _mlip."""
    text = str(value)
    if text == EMT_MODEL:
        return text
    if "/" in text or text.endswith(".model"):
        path = _folder(text, base)
        if check and not path.is_file():
            raise ConfigError(f"mlip.model: file not found: {path}")
        return str(path)
    return text


def _mlip(data, base, check):
    """The "mlip" section -> (Mlip, its job script, its launcher). Needs
    MLIP_REQUIRED; launcher is free text (DEFAULT_LAUNCHER); every
    other entry gets its default from MLIP_DEFAULTS and must be one of its allowed
    values (the code branches on them, as on mode and spin: a typo would otherwise
    silently pick a branch). check: as load_config's check_pseudos, for the model
    file. Used by load_config."""
    data = _given(data)
    _need(data, MLIP_REQUIRED, "mlip")
    values = {}
    for key, (default, allowed) in MLIP_DEFAULTS.items():
        value = data.get(key, default)
        if value not in allowed:
            raise ConfigError(f"mlip.{key}: choose one of {', '.join(map(str, allowed))}")
        values[key] = value
    # **values passes the dict as keyword arguments: dtype=..., backend=..., ...
    return (Mlip(model=_model(data["model"], base, check), **values), str(data["cluster"]),
            str(data.get("launcher", DEFAULT_LAUNCHER)))


def load_config(path, check_pseudos=True):
    """Read a YAML file and return a Config.

    check_pseudos=False skips the checks on files outside the YAML (that each
    pseudopotential exists; with engine mlip, that the model file exists):
    "XBulk plot" (cli.cmd_plot) reads only the outputs, so it works on any
    machine, without the UPF files (user, 2026-12-17).

    engine (ENGINES, default "qe") decides what is needed:
    - qe: checks only that the needed entries are there (REQUIRED, the sweeps, a
      pseudopotential file per element, a known mode and spin) and that the
      k-point grids of the sweep respect the lattice symmetry. Required inside the
      sections: the two sweeps in convergence, the tot_magnetization of every
      element and the image_distance of the box in isolated_atoms (cohesive
      energy, workflow.Replay.calc_config, structure.isolated_atom);
    - mlip (user, 2026-12-22): REQUIRED_MLIP, a known mode, the "mlip" section
      (_mlip: model and cluster required). No isolated_atoms (the atom has no
      box: atom_distance None, REQUIRED_MLIP), no pseudopotentials, sweeps (ecutwfc and kpoints None) or k-point check;
      the magnetism is ignored: spin "none", no starting_magnetization,
      magnetization_angles or atom moments, whatever the YAML says. cluster =
      mlip.cluster. thresholds and qe are still read: the relax thresholds and
      qe.control.nstep are converted for the optimizer (mlip.criteria).
    Relative folders start from the folder of the YAML (pseudo_dir, outdir,
    run_dir, a model file; outdir is not checked nor created here:
    workflow.Replay creates each calculation's folder in it).
    Optional entries get their default:
    prefix (file name), starting_magnetization ({}), energy tolerance
    (1 meV/atom), volume_percent (None: the pressure is only reported),
    max_extra (DEFAULT_MAX_EXTRA), magnetization_angles ({}), max_restarts (DEFAULT_MAX_RESTARTS), eos (9 points, 0.05),
    thresholds (THRESHOLDS), qe ({}), run_dir (the YAML's folder),
    isolated_atoms.electrons (ATOM_ELECTRONS, the user's keys over it).
    """
    path = Path(path).resolve()
    base = path.parent
    data = _given(yaml.safe_load(path.read_text()))   # safe_load never runs code
    engine = data.get("engine", "qe")
    if engine not in ENGINES:
        raise ConfigError(f"engine: choose one of {', '.join(ENGINES)}")
    mlip = engine == "mlip"
    _need(data, REQUIRED_MLIP if mlip else REQUIRED, path.name)

    structure = _structure(data["structure"])
    # element_of: the element of each tag (ConfigError for a wrong one)
    elements = tuple(dict.fromkeys(element_of(tag) for tag, _ in structure.positions))

    if data["mode"] not in MODES:
        raise ConfigError(f"mode: choose one of {', '.join(MODES)}")
    conv = _given(data.get("convergence"))
    eos = _given(data.get("eos"))
    atoms = _given(data.get("isolated_atoms"))

    if mlip:
        settings, cluster, launcher = _mlip(data["mlip"], base, check_pseudos)
        pseudo_dir, pseudos, dual, spin = None, {}, None, "none"
        ecut_sweep = k_sweep = None
        moment, start, angles, distance = {}, {}, {}, None
    else:
        settings, cluster, launcher = None, str(data["cluster"]), DEFAULT_LAUNCHER
        # pseudopotentials: one existing file per element (the file is not read)
        pseudo_dir = _folder(data["pseudo_dir"], base)
        pseudos = _given(data["pseudos"])
        _need(pseudos, elements, "pseudos")
        for element in elements:
            if check_pseudos and not (pseudo_dir / pseudos[element]).is_file():
                raise ConfigError(f"pseudos.{element}: file not found: "
                                  f"{pseudo_dir / pseudos[element]}")
        pseudos = {element: pseudos[element] for element in elements}
        dual = float(data["dual"])
        spin = data["spin"]
        if spin not in SPIN:
            raise ConfigError(f"spin: choose one of {', '.join(SPIN)}")
        _need(conv, ("ecutwfc", "kpoints"), "convergence")
        ecut, kpts = _given(conv["ecutwfc"]), _given(conv["kpoints"])
        _need(ecut, ("start", "step", "nstep"), "convergence.ecutwfc")
        _need(kpts, ("start", "step", "nstep"), "convergence.kpoints")
        ecut_sweep = CutoffSweep(float(ecut["start"]), float(ecut["step"]), int(ecut["nstep"]))
        k_sweep = KpointSweep(tuple(int(n) for n in kpts["start"]), int(kpts["step"]),
                              int(kpts["nstep"]))
        # isolated atoms (cohesive energy): the moment of each one is FIXED by the
        # user (tot_magnetization, decision of 2026-12-15: a free moment collapsed
        # in prove_XBulk/Au_fcc_vdw_v2); its starting magnetization is written by
        # XBulk (workflow.ATOM_START); the box from the distance between images
        _need(atoms, ("tot_magnetization", "image_distance"), "isolated_atoms")
        distance = float(atoms["image_distance"])
        given = _given(atoms["tot_magnetization"])
        _need(given, elements, "isolated_atoms.tot_magnetization")
        moment = {element: given[element] for element in elements}
        start = _given(data.get("starting_magnetization"))
        angles = {k: tuple(float(a) for a in v) for k, v in
                  _given(data.get("magnetization_angles")).items()}

    # the atoms' scf: ATOM_ELECTRONS with the user's isolated_atoms.electrons over it
    atom_electrons = {**ATOM_ELECTRONS, **{str(k).lower(): _value(v)
                                           for k, v in _given(atoms.get("electrons")).items()}}

    # thresholds: the user's values over THRESHOLDS, group by group
    user = _given(data.get("thresholds"))
    thresholds = {group: {**defaults, **{k: _value(v) for k, v in _given(user.get(group)).items()}}
                  for group, defaults in THRESHOLDS.items()}
    qe = {namelist: {str(k).lower(): _value(v) for k, v in _given(values).items()}
          for namelist, values in _given(data.get("qe")).items()}

    config = Config(
        structure=structure,
        prefix=str(data.get("prefix", path.stem)),
        pseudo_dir=pseudo_dir,
        pseudos=pseudos,
        dual=dual,
        spin=spin,
        starting_magnetization=start,
        magnetization_angles=angles,
        mode=data["mode"],
        ecutwfc=ecut_sweep,
        kpoints=k_sweep,
        energy_tol=float(conv.get("energy_meV_atom", 1.0)),
        volume_tol=float(conv["volume_percent"]) if "volume_percent" in conv else None,
        max_extra=int(conv.get("max_extra", DEFAULT_MAX_EXTRA)),
        max_restarts=int(data.get("max_restarts", DEFAULT_MAX_RESTARTS)),
        eos_points=int(eos.get("n_points", 9)),
        volume_range=float(eos.get("volume_range", 0.05)),
        thresholds=thresholds,
        qe=qe,
        cluster=cluster,
        run_dir=_folder(data.get("run_dir", "."), base),
        outdir=_folder(data["outdir"], base) if "outdir" in data else None,
        atom_moment=moment,
        atom_distance=distance,
        atom_electrons=atom_electrons,
        source=path,
        engine=engine,
        mlip=settings,
        launcher=launcher,
    )
    if not mlip:
        # The k-point grids must respect the symmetry of the lattice. Imported
        # here: structure.py and kpoints.py import this module.
        from .kpoints import check_sweep
        from .structure import build_atoms
        check_sweep(build_atoms(structure).cell.array, config.kpoints)
    return config
