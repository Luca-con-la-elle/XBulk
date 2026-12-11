"""Read the YAML input file and check it.

Flow: load_config (bottom of the file) reads the YAML, calls one function per
section, and puts everything in a Config object.

Who uses this module:
- cli.py (through cli.resolve) and examples/write_test_input.py call load_config
- structure.py reads Config.structure; qe_input.py reads most of Config
- kpoints.py reads KpointSweep; phases.py the sweeps, eos, verification, recheck
- orchestrator.py and slurm.py read the run settings (run_folder, cluster, ...)
- structure.py, kpoints.py and qe_input.py raise ConfigError for their own checks
  (qe_input: the pw.x settings against data/pw_input.yaml, via pw_keys.py)

Every mistake in the input raises ConfigError with a message saying what to fix.

An entry left empty in the YAML ("spin:" with nothing after it) counts as not
given: an optional one gets its default, a required one is reported as missing.
This is what makes input_template.yaml usable (see _mapping).
"""

import hashlib
import json
import os
import re
from dataclasses import dataclass, field, replace
from pathlib import Path

import yaml
from ase.data import chemical_symbols

from .pw_keys import check_entry
from .sbatch_keys import OPTIONS as SBATCH_OPTIONS
from .sbatch_keys import check_launch, check_option, check_options, parse_time

# ------------------------------------------------------------------- constants

# Lattice name -> parameters the user must give (lengths in Angstrom, angles in
# degrees). Used by _structure to ask for exactly these. The same names are the
# keys of CENTRING in lattice.py, where the vectors are built.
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

# Parameters that are angles: _structure limits them to 0-180 degrees.
ANGLES = ("alpha", "beta", "gamma")

# pw.x keys that the user cannot set in qe_overrides (checked by _overrides).
# XBulk decides them: qe_input.py and ASE write most of them, the lattice keys
# (a, b, c, ...) would clash with ibrav = 0, cell_dofree is fixed by XBulk for
# the vc-relax, and the spin keys come from the "spin" option (see SPIN).
RESERVED_KEYS = {
    "calculation", "prefix", "outdir", "pseudo_dir", "ibrav", "nat", "ntyp",
    "ecutwfc", "ecutrho", "a", "b", "c", "cosab", "cosac", "cosbc", "cell_dofree",
    "nspin", "noncolin", "lspinorb",
}

# Values of the "spin" option -> what qe_input._settings writes in &SYSTEM.
# "noncollinear" always includes spin-orbit, so it needs at least one fully
# relativistic pseudopotential (checked by _spin). "spin" is required: there
# is no default (decision of 2026-12-11), as for the structure.
SPIN = {
    "none": {},                                         # nspin = 1, pw.x default
    "collinear": {"nspin": 2},
    "noncollinear": {"noncolin": True, "lspinorb": True},
}

# The two ways to write the atoms: crystal coordinates of the primitive cell,
# or Cartesian coordinates in Angstrom (converted by structure.build_atoms).
POSITION_KEYS = {"positions_crystal": "crystal", "positions_angstrom": "angstrom"}

# XBulk's kinds of calculation (the keys of qe_input.PW_CALCULATION; a test
# checks that the two agree). Defined here, not imported from qe_input, which
# imports this module: cluster.sbatch_by_kind is keyed by them (_cluster).
# The sbatch options XBulk writes itself, or does not allow, are the
# "reserved" ones of data/sbatch_options.yaml (sbatch_keys.RESERVED).
KINDS = ("scf", "relax", "vc-relax", "vc-relax-shape")

# The watchdog job (orchestrator._submit_watchdog): a tiny job submitted after
# each job array, which runs when the array has ended and moves the run on if
# no task did (PLAN.md, section 1). It inherits these groups of options of
# cluster.sbatch (data/sbatch_options.yaml, "group"): where to run and whom to
# mail, not the resources of pw.x. Then WATCHDOG_DEFAULTS, then cluster.watchdog.
WATCHDOG_GROUPS = ("queue",)
WATCHDOG_DEFAULTS = {"time": "00:10:00", "ntasks": 1, "cpus-per-task": 1}

# E-mails come only from the "notify" section (_notify): with an address, every
# job and watchdog gets these options, and SLURM's controller sends a mail when
# a task FAILS, i.e. when XBulk needs the user (its advance failed: exit code 1,
# or it stopped the run: exit code 3; cli.py). Written by hand in the cluster
# section they are refused, so that notifications have one place only.
NOTIFY_OPTIONS = ("mail-type", "mail-user")

# The old, flat keys of the cluster section (before slurm.py), with where they go now
OLD_CLUSTER_KEYS = {"partition": "sbatch.partition", "nodes": "sbatch.nodes",
                    "ntasks": "sbatch.ntasks", "walltime": "sbatch.time",
                    "modules": "setup (as 'module load ...' lines)"}

# Top-level keys that were renamed, with their new name. load_config refuses
# the old ones with a message, instead of the generic "unknown key": the
# relax and vc-relax are not only "initial" (a final one runs at V0, and the
# verification may repeat them), so the "initial_" was dropped.
OLD_KEYS = {"initial_relax": "relax", "initial_vc_relax": "vc_relax"}

# pw.x namelists (the "&..." blocks) that qe_overrides may contain.
# qe_input._settings handles the same five; data/pw_input.yaml lists their keys.
NAMELISTS = ("control", "system", "electrons", "ions", "cell")


class ConfigError(ValueError):
    """The input contains a mistake.

    Raised here, in structure.build_atoms and in kpoints.check_grid. Having our
    own error class lets cli.py show a short message for user mistakes
    and keep the full error report for real bugs.
    """


# ------------------------------------------------------------- data containers
# @dataclass writes __init__ for us from the list of fields.
# frozen=True forbids assigning a new value to a field by accident.

@dataclass(frozen=True)
class Structure:
    """The crystal. Made by _structure, used by structure.build_atoms.

    Either bravais + parameters are filled, or cell_vectors; never both.
    Also made by structure.relaxed_structure, from the result of a relax/vc-relax.
    """
    bravais: str | None            # lattice name; None if cell_vectors is given
    parameters: dict               # e.g. {"a": 4.08}; {} if cell_vectors is given
    cell_vectors: tuple | None     # three rows, Angstrom
    positions: tuple               # ((symbol, (x, y, z)), ...), in `units`
    units: str = "crystal"         # "crystal" or "angstrom" (Cartesian); see POSITION_KEYS


@dataclass(frozen=True)
class CutoffSweep:
    """Cutoffs to try, in Ry. Made by load_config."""
    start: float
    step: float
    nstep: int

    def value(self, i):
        """Cutoff number i. i may be larger than nstep: orchestrator.py
        will use this to add points when the sweep has not converged."""
        return self.start + i * self.step

    @property                      # lets us write sweep.values without ()
    def values(self):
        """The nstep + 1 cutoffs of the initial sweep.
        Used by examples/write_test_input.py and orchestrator.py."""
        return [self.value(i) for i in range(self.nstep + 1)]


@dataclass(frozen=True)
class KpointSweep:
    """K-point grids to try. Made by load_config."""
    start: tuple                   # (n1, n2, n3)
    step: int
    nstep: int

    def grid(self, i):
        """Grid number i: i * step is added to all three numbers. As in
        CutoffSweep.value, i may be larger than nstep to add points."""
        return tuple(n + i * self.step for n in self.start)

    @property
    def grids(self):
        """The nstep + 1 grids of the initial sweep.
        Used by kpoints.check_sweep and examples/write_test_input.py."""
        return [self.grid(i) for i in range(self.nstep + 1)]


@dataclass(frozen=True)
class Verification:
    """Phase C (PLAN.md, section 2): the E(V) fit is repeated with the next
    cutoff and with the next k-grid; the result is accepted if V0 and B0 change
    by less than the tolerances, otherwise the parameter that failed is raised
    and the check is repeated, at most max_rounds times. Made by load_config,
    used by phases._decide_round."""
    enabled: bool = True
    volume_tol: float = 0.1        # percent: largest |V0' - V0| / V0
    bulk_tol: float = 1.0          # percent: largest |B0' - B0| / B0
    max_rounds: int = 3            # times a parameter may be raised


@dataclass(frozen=True)
class Recheck:
    """The convergence sweeps are valid for the cell where they were done
    (PLAN.md, section 2). After the vc-relax, and on V0 after the E(V) fit,
    the new geometry is compared with that cell: if the volume, or the k-point
    spacing along some axis, changes by more than the tolerance (percent), the
    cutoff and k-point sweeps are repeated at the new cell (a new "pass"), at
    most max_passes passes in all. Made by load_config, used by phases.py."""
    enabled: bool = True
    volume_tol: float = 5.0        # percent
    spacing_tol: float = 5.0       # percent, largest change along one axis
    max_passes: int = 3            # passes in all (the first one included)


@dataclass(frozen=True)
class Cluster:
    """How to run pw.x with SLURM. Made by _cluster, used by slurm.job_script.

    Every field may be empty: the YAML can be loaded on a machine without
    SLURM (e.g. by examples/write_test_input.py); missing_for_submit says what
    is still needed before a job can be submitted (orchestrator._submit).
    """
    sbatch: dict = None            # option (long name, no "--") -> value, e.g. {"time": "02:00:00"}
    setup: tuple = ()              # shell lines run before pw.x (modules, exports)
    pw_command: str | None = None  # e.g. "mpirun -np $SLURM_NTASKS pw.x -nk 1" (no -input, no >)
    by_kind: dict = None           # kind (KINDS) -> options that replace those of sbatch
    watchdog: dict | None = None   # options of the watchdog job on top of the inherited
                                   # ones (watchdog_options); None: no watchdog job
    mail: dict = None              # {"mail-type": "FAIL", "mail-user": address} from the
                                   # notify section (load_config), or {}: no e-mails
                                   # for that kind, e.g. {"vc-relax": {"time": "06:00:00"}}

    def __post_init__(self):
        # a dict cannot be a default value of a dataclass field (it would be
        # shared by every Cluster): None becomes a new empty dict here.
        # object.__setattr__ is needed because the dataclass is frozen.
        for name in ("sbatch", "by_kind", "mail"):
            if getattr(self, name) is None:
                object.__setattr__(self, name, {})

    def options(self, kind=None):
        """The sbatch options of a job of this kind: sbatch, with the entries
        of by_kind[kind] in place of the same ones (kind None: sbatch alone).
        {**a, **b} is a new dict with a's entries, then b's (b wins).
        The mail options of the notify section come last (mail).
        Used by _cluster (checks), time_seconds, slurm.job_script."""
        return {**self.sbatch, **self.by_kind.get(kind, {}), **self.mail}

    def watchdog_options(self):
        """The sbatch options of the watchdog job: the WATCHDOG_GROUPS options of
        sbatch (account, partition, qos, mail-type, ...), then
        WATCHDOG_DEFAULTS (10 minutes, one task, one CPU: the watchdog only runs
        "XBulk advance"), then cluster.watchdog, then the mail options of
        notify (a failed watchdog needs the user too). None if disabled
        (watchdog: false). Used by _cluster (checks), slurm.watchdog_script."""
        if self.watchdog is None:
            return None
        inherited = {key: value for key, value in self.sbatch.items()
                     if SBATCH_OPTIONS[key]["group"] in WATCHDOG_GROUPS}
        return {**inherited, **WATCHDOG_DEFAULTS, **self.watchdog, **self.mail}

    def time_seconds(self, kind=None):
        """The time limit (sbatch "time") of a job of this kind, in seconds, or
        None if not given. Used by qe_input.check_config (max_seconds must be
        shorter)."""
        options = self.options(kind)
        if "time" not in options:
            return None
        return walltime_seconds(options["time"])

    def missing_for_submit(self):
        """What must still be given before submitting a job: [] if nothing.
        Every kind needs a time limit (in sbatch, or in its sbatch_by_kind).
        Used by orchestrator._submit before calling slurm.submit_job."""
        missing = []
        without = [kind for kind in KINDS if "time" not in self.options(kind)]
        if len(without) == len(KINDS):
            missing.append("cluster.sbatch.time")
        elif without:
            missing.append(f"cluster.sbatch.time (or a time in sbatch_by_kind for "
                           f"{', '.join(without)})")
        if not self.pw_command:
            missing.append("cluster.pw_command")
        return missing


@dataclass(frozen=True)
class Config:
    """The whole checked input: the result of load_config."""
    structure: Structure           # -> structure.build_atoms
    prefix: str                    # start of every calculation name; -> qe_input.calculation_name
    spin: str                      # key of SPIN; -> qe_input._settings
    pseudo_dir: Path               # -> qe_input._settings
    pseudos: dict                  # element -> file name; -> qe_input.pw_input
    ecutwfc: CutoffSweep           # -> phases.py (cutoff sweep, verification); write_test_input.py
    kpoints: KpointSweep           # -> kpoints.check_sweep; phases.py (k-point sweep, verification)
    cluster: Cluster               # -> slurm.job_script; qe_input.check_config (time)
    dual: float                    # ecutrho / ecutwfc; -> qe_input._settings
    energy_tol: float              # meV/atom; -> phases._decide_convergence (convergence rule)
    pressure_tol: float            # kbar; -> phases._decide_convergence (convergence rule)
    eos_points: int                # number of volumes; -> phases.py (E(V) sweep)
    volume_range: float            # 0.05 means +-5 %; -> phases.py (E(V) sweep)
    relax: bool                    # relax after the k-points (and again after a raise of
                                   # the verification) and at V0; -> phases.phase_list
    vc_relax: bool                 # vc-relax 'all' after the k-points (and again after a
                                   # raise of the verification), vc-relax 'shape' at each
                                   # volume and at V0; -> phases.phase_list, phases.eos_kind
    max_extra: int                 # -> phases._decide_convergence (convergence.next_step),
                                   #    phases._fit_or_extend (E(V) points added)
    starting_magnetization: dict   # {} if not given; -> qe_input._set_magnetization
    qe_overrides: dict             # -> qe_input._settings
    # Where and how a run is done (orchestrator.py). Defaults, so that a
    # Config made by hand in the tests needs none of them.
    source: Path | None = None     # the YAML file that was read: the user's, or the copy
                                   # <run folder>/input.yaml (orchestrator.INPUT_FILE)
    fingerprint: str = ""          # hash of the physics of the YAML (load_config, _fingerprint)
    run_dir: Path | None = None    # parent of the run folder (default: the YAML's folder)
    scratch_dir: Path | None = None   # parent of pw.x's outdirs (default: $SCRATCH/XBulk)
    max_restarts: int = 5          # restarts of a run stopped by max_seconds
    verification: Verification = Verification()   # phase C settings
    recheck: Recheck = Recheck()   # repeat the convergence sweeps if the geometry moves
    keep_tmp: bool = False         # keep pw.x's files in the scratch after a good run
    # sha256 of the content of each pseudopotential file, {element: hex}: part of
    # the fingerprint; orchestrator._new_state stores it, results.build writes it.
    # field(default_factory=dict): a new {} for each Config (a dict default would
    # be shared by all of them)
    pseudo_hashes: dict = field(default_factory=dict)

    @property
    def run_folder(self):
        """<run_dir>/<prefix>: inputs, outputs, state.json, xbulk.log, jobs/.
        Used by orchestrator.py and cli.py."""
        return (self.run_dir or Path.cwd()) / self.prefix

    @property
    def scratch_folder(self):
        """<scratch_dir>/<prefix>, or <run folder>/tmp without a scratch_dir:
        parent of pw.x's outdir of every phase. Used by orchestrator.py."""
        if self.scratch_dir is None:
            return self.run_folder / "tmp"
        return self.scratch_dir / self.prefix

    @property
    def volume_factors(self):
        """The eos_points values of V / V_start of the E(V) sweep, equally spaced
        from 1 - volume_range to 1 + volume_range. With an odd number of points
        the middle one is 1 (the starting cell itself).
        Each one is given as volume_factor to qe_input.pw_input, which scales the
        primitive vectors by volume_factor^(1/3). Used by
        examples/write_test_input.py and phases.py (E(V) sweep)."""
        step = 2 * self.volume_range / (self.eos_points - 1)
        return [1 - self.volume_range + i * step for i in range(self.eos_points)]


# ---------------------------------------------------------------- small checks
# Used by the section functions below and by load_config. Each one checks a
# single value and returns it; `name` is only used in the error message.
# The initial underscore means "for use inside this module only".

def _mapping(value, name, required=(), optional=()):
    """Check that value is a dict with all required keys and no unknown ones,
    and return it WITHOUT the empty entries (callers use the returned dict).

    Refusing unknown keys catches typos: "nstpe" would otherwise be ignored.
    Empty entries (YAML reads them as None) are removed first, so they count as
    not given (e.g. the blank fields of input_template.yaml).
    """
    if not isinstance(value, dict):
        raise ConfigError(f"{name}: expected a set of 'key: value' lines")
    value = {k: v for k, v in value.items() if v is not None}
    missing = [k for k in required if k not in value]
    if missing:
        raise ConfigError(f"{name}: missing {', '.join(missing)}")
    unknown = [str(k) for k in value if k not in required and k not in optional]
    if unknown:
        raise ConfigError(f"{name}: unknown or not allowed: {', '.join(unknown)}")
    return value


def _number(value, name, low=None, high=None, strict=True):
    """Check a number and return it as float.

    The value must lie between low and high. With strict=True the limits
    themselves are refused; _magnetization uses strict=False to allow -1 and 1.
    """
    # PyYAML reads 1e-10 as text (it wants 1.0e-10), so numeric text is accepted.
    # bool is excluded because in Python True counts as the number 1.
    try:
        if isinstance(value, bool):
            raise ValueError
        number = float(value)
    except (TypeError, ValueError):
        # "from None" hides the original Python error: ours is easier to read
        raise ConfigError(f"{name}: expected a number, got {value!r}") from None
    # Comparisons with nan are always False, so "not <" refuses both inf and nan
    if not abs(number) < float("inf"):
        raise ConfigError(f"{name}: must be finite, got {value!r}")
    too_low = low is not None and (number <= low if strict else number < low)
    too_high = high is not None and (number >= high if strict else number > high)
    if too_low or too_high:
        raise ConfigError(f"{name}: {number} is out of range")
    return number


def _integer(value, name, low):
    """Check an integer not smaller than low."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigError(f"{name}: expected an integer, got {value!r}")
    if value < low:
        raise ConfigError(f"{name}: must be at least {low}, got {value}")
    return value


def _boolean(value, name):
    """Check true/false. Used for relax, vc_relax, keep_tmp, verification.enabled
    and recheck.enabled."""
    if not isinstance(value, bool):
        raise ConfigError(f"{name}: expected true or false, got {value!r}")
    return value


def _list(value, name, length):
    """Check a list with a given number of elements."""
    if not isinstance(value, list) or len(value) != length:
        raise ConfigError(f"{name}: expected a list of {length} values")
    return value


# -------------------------------------------------------------------- sections
# One function per section of the YAML file, all called by load_config.

def _structure(data):
    """Check the "structure" section and return a Structure."""
    if not isinstance(data, dict):
        raise ConfigError("structure: expected a set of 'key: value' lines")
    # Empty entries count as not given (template: all parameters are listed)
    data = {k: v for k, v in data.items() if v is not None}
    # The two tests are equal if both options are present or both are missing
    if ("bravais" in data) == ("cell_vectors" in data):
        raise ConfigError("structure: give either bravais or cell_vectors (one of them)")
    # Exactly one of positions_crystal and positions_angstrom
    given = [key for key in POSITION_KEYS if key in data]
    if len(given) != 1:
        raise ConfigError("structure: give either positions_crystal or positions_angstrom "
                          "(one of them)")
    position_key = given[0]

    bravais, parameters, vectors = None, {}, None
    if "bravais" in data:
        # Option 1: lattice name + exactly the parameters it needs
        bravais = data["bravais"]
        if not isinstance(bravais, str) or bravais not in LATTICE_PARAMETERS:
            raise ConfigError(f"structure: unknown bravais {bravais!r}; "
                              f"choose from {', '.join(LATTICE_PARAMETERS)}")
        needed = LATTICE_PARAMETERS[bravais]
        _mapping(data, f"structure ({bravais})", ("bravais", position_key) + needed)
        for key in needed:
            high = 180 if key in ANGLES else None
            parameters[key] = _number(data[key], f"structure.{key}", 0, high)
    else:
        # Option 2: the three primitive vectors, written by the user
        _mapping(data, "structure", ("cell_vectors", position_key))
        rows = _list(data["cell_vectors"], "structure.cell_vectors", 3)
        vectors = tuple(
            tuple(_number(x, "structure.cell_vectors") for x in
                  _list(row, "structure.cell_vectors", 3))
            for row in rows)

    # Atoms: each row is [symbol, x, y, z]. The numbers are kept as written;
    # structure.build_atoms converts Angstrom to crystal coordinates, because
    # that needs the cell.
    positions = []
    name = f"structure.{position_key}"
    rows = data[position_key]
    if not isinstance(rows, list) or not rows:
        raise ConfigError(f"{name}: give at least one atom")
    for row in rows:
        # The star collects the three numbers after the symbol in the list xyz
        symbol, *xyz = _list(row, name, 4)
        # chemical_symbols[0] is the dummy atom "X", so it is skipped
        if symbol not in chemical_symbols[1:]:
            raise ConfigError(f"{name}: unknown element {symbol!r}")
        positions.append((symbol, tuple(_number(x, name) for x in xyz)))
    return Structure(bravais, parameters, vectors, tuple(positions), POSITION_KEYS[position_key])


def _pseudos(data, folder, elements):
    """Check that every element of the crystal has an existing pseudopotential.

    folder comes from pseudo_dir. The result goes to default_dual and to Config.
    """
    data = _mapping(data, "pseudos", required=elements)
    for element in elements:
        if not isinstance(data[element], str):
            raise ConfigError(f"pseudos.{element}: expected a file name")
        if not (folder / data[element]).is_file():
            raise ConfigError(f"pseudos.{element}: file not found: {folder / data[element]}")
    return dict(data)


def pseudo_hashes(folder, pseudos):
    """{element: sha256 of the file's content}. The content, not the name or
    the folder: a pseudopotential copied elsewhere (another cluster) is the
    same, one edited or replaced under the same name is not. Used by
    load_config (Config.pseudo_hashes, _fingerprint)."""
    return {element: hashlib.sha256((folder / name).read_bytes()).hexdigest()
            for element, name in pseudos.items()}


def default_dual(files):
    """The usual ecutrho / ecutwfc for these pseudopotentials: 4 if all are
    norm-conserving, 8 otherwise. Only a SUGGESTION in the message of a missing
    dual (_dual): dual is required, XBulk does not choose it.

    Norm-conserving (NC, or SL = semilocal) pseudopotentials need 4. Ultrasoft
    and PAW need more, so 8 is returned if at least one file is of that kind.
    """
    for file in files:
        # The UPF header contains, for example, pseudo_type="NC".
        # (\w+) captures the word, which is then available as match[1].
        match = re.search(r'pseudo_type\s*=\s*"\s*(\w+)', file.read_text(errors="replace"))
        if match is None:
            raise ConfigError(f"{file.name}: pseudopotential type not found; set dual")
        if match[1].upper() not in ("NC", "SL"):
            return 8.0
    return 4.0


def fully_relativistic(file):
    """True if the UPF file contains spin-orbit (fully relativistic).

    UPF v2 writes relativistic="full" and has_so="T" in PP_HEADER; old UPF v1
    files have a PP_ADDINFO section only when they are fully relativistic.
    Used by _spin.
    """
    text = file.read_text(errors="replace")
    return bool(re.search(r'relativistic\s*=\s*"\s*full', text, re.I)
                or re.search(r'has_so\s*=\s*"\s*(T|\.?true\.?)\s*"', text, re.I)
                or "<PP_ADDINFO>" in text)


def _spin(value, files):
    """Check the "spin" option: none, collinear or noncollinear (see SPIN).

    noncollinear switches on spin-orbit (lspinorb), which only makes sense with
    at least one fully relativistic pseudopotential. files: paths of the
    pseudopotentials. The result goes to Config.spin, then qe_input._settings.
    """
    if value not in SPIN:
        raise ConfigError(f"spin: choose one of {', '.join(SPIN)}; got {value!r}")
    if value == "noncollinear" and not any(fully_relativistic(f) for f in files):
        raise ConfigError("spin: noncollinear switches on spin-orbit, which "
                          "needs at least one fully relativistic pseudopotential; "
                          "set spin: collinear or none")
    return value


def _dual(data, files):
    """Check the required "dual" (ecutrho = dual * ecutwfc): a number > 1.
    pw.x stops with dual <= 1 and only warns below 4 ('ecutrho < 4*ecutwfc, are
    you sure?', PW/src/input.f90, set_cutoff, QE 7.4.1): the same limits here.
    A missing dual gets a suggestion read from the files (default_dual).
    Used by load_config; the result goes to qe_input._settings."""
    if "dual" not in data:
        try:
            usual = default_dual(files)
            kind = "all norm-conserving" if usual == 4 else "ultrasoft or PAW"
            hint = f" Your pseudopotentials are {kind}: usually {usual:g}."
        except ConfigError:
            hint = ""
        raise ConfigError("dual: required (ecutrho = dual x ecutwfc; no default)." + hint)
    return _number(data["dual"], "dual", 1)


def _required_spin(data, files):
    """The required "spin", checked by _spin. A missing spin gets a hint read
    from the files (fully_relativistic). Used by load_config."""
    if "spin" not in data:
        if any(fully_relativistic(f) for f in files):
            hint = ("at least one pseudopotential is fully relativistic: noncollinear "
                    "(with spin-orbit) is possible")
        else:
            hint = "no pseudopotential is fully relativistic: none or collinear"
        raise ConfigError(f"spin: required (none, collinear or noncollinear; no default); {hint}")
    return _spin(data["spin"], files)


def _prefix(value):
    """Check the prefix: letters, digits, "_", "-" and "." only, because it
    becomes part of file and folder names (qe_input.calculation_name)."""
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9_.-]+", value):
        raise ConfigError(f"prefix: use only letters, digits, _ - . (got {value!r})")
    return value


def walltime_seconds(text):
    """Seconds of a SLURM time limit ("02:00:00", "1-12:00:00", "90" minutes, ...),
    or ConfigError. The formats and their checks are in sbatch_keys.parse_time
    (text only: YAML reads 02:00:00 without quotes as the number 7200; zero is
    refused). Used by _cluster (check) and Cluster.time_seconds."""
    try:
        return parse_time(text)
    except ValueError as error:
        raise ConfigError(f"cluster.sbatch.time: {error}") from None


def _lines(value, name):
    """A list of shell lines (cluster.setup) -> tuple."""
    if value is None:
        return ()
    if not isinstance(value, list) or not all(isinstance(x, str) for x in value):
        raise ConfigError(f"{name}: expected a list of shell lines, e.g. [\"module load ...\"]")
    return tuple(value)


def _sbatch_options(value, name):
    """One set of sbatch options (cluster.sbatch, or one kind of
    cluster.sbatch_by_kind) -> dict, each option checked alone against
    data/sbatch_options.yaml (sbatch_keys.check_option: name, type, value).
    Empty entries count as not given. Used by _cluster."""
    options = _mapping(value if value is not None else {}, name,
                       optional=tuple(value or ()))
    for key, entry in options.items():
        if key in NOTIFY_OPTIONS:
            raise ConfigError(f"{name}.{key}: e-mails are set in the notify section "
                              "(notify: {email: <address>}), not here")
        problem = check_option(key, entry)
        if problem:
            raise ConfigError(f"{name}.{key}: {problem}")
    return dict(options)


def _notify(data):
    """Check the "notify" section and return the mail options for every job, or
    {}. Empty or missing (also an empty email): no notifications, the user's
    choice. With an address: mail-type FAIL and mail-user, sent by SLURM.
    The address may also be a user name of the cluster (SLURM adds its mail
    domain). Used by load_config; the result goes to Cluster.mail."""
    data = _mapping(data if data is not None else {}, "notify", optional=("email",))
    if "email" not in data:
        return {}
    email = data["email"]
    if (not isinstance(email, str) or re.search(r"\s", email)
            or ("@" in email and not re.fullmatch(r"[^@]+@[^@]+\.[^@]+", email))):
        raise ConfigError(f"notify.email: expected an e-mail address (or a user name of "
                          f"the cluster), got {email!r}")
    return {"mail-type": "FAIL", "mail-user": email}


def _cluster(data):
    """Check the "cluster" section and return a Cluster.

    1. each option alone (_sbatch_options), in sbatch, sbatch_by_kind and
       watchdog;
    2. for every kind of calculation, the options of its jobs together
       (Cluster.options): the relations of the database
       (sbatch_keys.check_options), then the agreement with pw_command and
       setup (sbatch_keys.check_launch: MPI processes, pools, threads, GPUs);
    3. the options of the watchdog job together (Cluster.watchdog_options).
    Whether everything needed to submit is there is Cluster.missing_for_submit,
    so that a YAML without cluster details can still be used to write inputs.
    The result goes to slurm.job_script, called by orchestrator._submit.
    """
    if not isinstance(data, dict):
        raise ConfigError("cluster: expected a set of 'key: value' lines")
    data = {k: v for k, v in data.items() if v is not None}
    old = [k for k in data if k in OLD_CLUSTER_KEYS]
    if old:
        moves = "; ".join(f"{k} -> {OLD_CLUSTER_KEYS[k]}" for k in old)
        raise ConfigError(f"cluster: the format has changed ({moves}); "
                          "see input_template.yaml")
    # No python settings: the job scripts call the same python that runs XBulk
    # (slurm.job_script), so the virtual environment is never activated by hand
    data = _mapping(data, "cluster",
                    optional=("sbatch", "sbatch_by_kind", "setup", "pw_command", "watchdog"))

    # 1. Each option alone
    sbatch = _sbatch_options(data.get("sbatch"), "cluster.sbatch")
    kinds = _mapping(data.get("sbatch_by_kind", {}), "cluster.sbatch_by_kind",
                     optional=KINDS)
    by_kind = {kind: _sbatch_options(options, f"cluster.sbatch_by_kind.{kind}")
               for kind, options in kinds.items()}

    command = data.get("pw_command")
    if command is not None:
        if not isinstance(command, str) or "pw.x" not in command:
            raise ConfigError("cluster.pw_command: expected the command that runs pw.x, "
                              "e.g. \"mpirun -np $SLURM_NTASKS pw.x -nk 1\"")
        # XBulk adds "-input <name>.pwi > <name>.pwo" itself (slurm.job_script)
        if re.search(r"(^|\s)-(i|in|inp|input)(\s|$)|[<>]", command):
            raise ConfigError("cluster.pw_command: leave out -input and the redirections "
                              "(< >): XBulk adds them for each calculation")
    # watchdog: not given -> on, with the inherited options; false -> off;
    # a set of options -> on, with these on top
    watchdog = data.get("watchdog", {})
    if watchdog is False:
        watchdog = None
    elif watchdog is True:
        watchdog = {}
    else:
        watchdog = _sbatch_options(watchdog, "cluster.watchdog")
    cluster = Cluster(sbatch=sbatch, setup=_lines(data.get("setup"), "cluster.setup"),
                      pw_command=command, by_kind=by_kind, watchdog=watchdog)
    if cluster.watchdog is not None:
        problem = check_options(cluster.watchdog_options())
        if problem:
            raise ConfigError(f"cluster.watchdog (with the options it inherits from "
                              f"cluster.sbatch): {problem}")

    # 2. The options of each kind together. Kinds without an override have the
    #    same options as sbatch alone: checked once, as "cluster.sbatch".
    for kind in [None] + [k for k in KINDS if k in by_kind]:
        where = "cluster.sbatch" if kind is None else \
            f"cluster.sbatch + sbatch_by_kind.{kind}"
        options = cluster.options(kind)
        problem = check_options(options)
        if problem:
            raise ConfigError(f"{where}: {problem}")
        problem = check_launch(options, cluster.setup, command)
        if problem:
            raise ConfigError(f"{where}, setup and pw_command: {problem}")
    return cluster


def _verification(data):
    """Check the optional "verification" section and return a Verification."""
    data = _mapping(data, "verification",
                    optional=("enabled", "volume_tol", "bulk_tol", "max_rounds"))
    default = Verification()
    return Verification(
        enabled=_boolean(data.get("enabled", default.enabled), "verification.enabled"),
        volume_tol=_number(data.get("volume_tol", default.volume_tol), "verification.volume_tol", 0),
        bulk_tol=_number(data.get("bulk_tol", default.bulk_tol), "verification.bulk_tol", 0),
        max_rounds=_integer(data.get("max_rounds", default.max_rounds),
                            "verification.max_rounds", 1))


def _recheck(data):
    """Check the optional "recheck" section and return a Recheck."""
    data = _mapping(data, "recheck", optional=("enabled", "volume_tol", "spacing_tol",
                                               "max_passes"))
    default = Recheck()
    return Recheck(
        enabled=_boolean(data.get("enabled", default.enabled), "recheck.enabled"),
        volume_tol=_number(data.get("volume_tol", default.volume_tol), "recheck.volume_tol", 0),
        spacing_tol=_number(data.get("spacing_tol", default.spacing_tol), "recheck.spacing_tol", 0),
        max_passes=_integer(data.get("max_passes", default.max_passes), "recheck.max_passes", 1))


def _folder(value, name, base):
    """A folder of the YAML: environment variables ($WORK, $SCRATCH) and ~ are
    expanded on the machine that reads the YAML (the cluster); a relative path
    starts from the YAML's folder (base). Used for run_dir and scratch_dir."""
    if not isinstance(value, str):
        raise ConfigError(f"{name}: expected a folder name")
    expanded = os.path.expanduser(os.path.expandvars(value))
    if "$" in expanded:
        raise ConfigError(f"{name}: {value!r} uses an environment variable that is not "
                          "defined on this machine")
    return (base / expanded).resolve()


# Top-level entries that only say WHERE and HOW the run is done: they may
# change while a run is going on (e.g. more time), the others may not.
OPERATIONAL = ("cluster", "run_dir", "scratch_dir", "max_restarts", "keep_tmp", "max_extra",
               "verification", "recheck", "notify")


def _fingerprint(data, hashes):
    """Short hash of the YAML without OPERATIONAL entries, with the CONTENT of
    the pseudopotentials (hashes, from pseudo_hashes) in place of pseudo_dir
    and the file names: moving or renaming the files changes nothing, editing
    or replacing one does. orchestrator.py stores it when a run starts and
    stops if it changes: results computed with other settings must not be
    mixed (PLAN.md, section 5: a new input needs a new prefix). json.dumps
    with sort_keys gives the same text for the same content, whatever the
    order of the lines in the YAML."""
    physics = {k: v for k, v in data.items() if k not in OPERATIONAL + ("pseudo_dir",)}
    physics["pseudos"] = hashes
    text = json.dumps(physics, sort_keys=True, default=str)
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def _overrides(data):
    """Check "qe_overrides": free pw.x settings, grouped by namelist.

    Each entry is checked against what pw.x accepts (pw_keys.check_entry):
    the name in that namelist, the type of the value (true/false, integer,
    number, text) and, for keys with a fixed list of values (smearing,
    mixing_mode, ...), the value itself. A mistake is refused here instead of
    stopping pw.x on the cluster. The result goes to _magnetization and,
    through Config, to qe_input._settings.
    """
    data = _mapping(data, "qe_overrides", optional=NAMELISTS)
    result = {}
    for namelist, settings in data.items():
        if not isinstance(settings, dict):
            raise ConfigError(f"qe_overrides.{namelist}: expected 'key: value' lines")
        result[namelist] = {}
        for key, value in settings.items():
            if value is None:                # left empty: not given
                continue
            key = str(key).lower()           # pw.x ignores upper/lower case
            if key in RESERVED_KEYS or key.startswith("celldm"):
                raise ConfigError(f"qe_overrides.{namelist}.{key}: XBulk sets this itself")
            # Its own section is needed because ASE would replace it with 0.0:
            # see qe_input._set_magnetization
            if key.startswith("starting_magnetization"):
                raise ConfigError("use the starting_magnetization section, not qe_overrides")
            # YAML reads 1e-10 (or Fortran's 1d-10) as text: make it a number,
            # otherwise it would be written in the pw.x input between quotes
            if isinstance(value, str) and re.fullmatch(r"[+-]?[\d.]+[eEdD][+-]?\d+", value):
                value = float(re.sub("[dD]", "e", value))
            if isinstance(value, (dict, list)):
                raise ConfigError(f"qe_overrides.{namelist}.{key}: expected a single value")
            # Name, type and value against INPUT_PW (after the conversion above,
            # so that 1e-9 counts as a number)
            problem = check_entry(namelist, key, value)
            if problem:
                raise ConfigError(f"qe_overrides.{namelist}.{key}: {problem}")
            result[namelist][key] = value
    return result


def _magnetization(data, elements, spin, system):
    """Check "starting_magnetization": one value from -1 to 1 per element.

    spin is the checked "spin" option, system the "system" part of qe_overrides.
    - spin none: no magnetization is possible, so a value here is a mistake;
    - spin collinear: pw.x refuses nspin = 2 without any starting magnetization
      (or tot_magnetization), so that mistake is caught before the queue;
    - spin noncollinear: optional; without it the run is non-magnetic.
    The result goes to qe_input._set_magnetization.
    """
    data = _mapping(data, "starting_magnetization", optional=elements)
    values = {el: _number(v, f"starting_magnetization.{el}", -1, 1, strict=False)
              for el, v in data.items()}
    if spin == "none" and values:
        raise ConfigError("starting_magnetization needs spin: collinear or noncollinear")
    if spin == "collinear" and not values and "tot_magnetization" not in system:
        raise ConfigError("spin collinear: give starting_magnetization "
                          "(or tot_magnetization in qe_overrides.system)")
    return values


# ------------------------------------------------------------------ main function

def load_config(path, base=None, default_prefix=None):
    """Read a YAML file and return a checked Config.

    path:           the YAML file: the user's, or the copy <run folder>/input.yaml
                    that orchestrator.advance keeps in every run folder
    base:           folder from which relative paths (pseudo_dir, run_dir,
                    scratch_dir) start; default: the folder of `path`. For the
                    copy, cli.resolve gives the folder of the user's YAML (from
                    state.json), so the copy means exactly what the original means.
    default_prefix: prefix when the YAML does not write one; default: the file
                    name without ".yaml". For the copy, the prefix of the run
                    (otherwise every copy would be called "input").

    This is the entry point of the module: cli.py (through cli.resolve) and
    examples/write_test_input.py call it. The k-point symmetry is not checked
    here, because it needs the cell: see kpoints.check_sweep.
    """
    path = Path(path).resolve()
    base = path.parent if base is None else Path(base).resolve()
    try:
        # safe_load only builds plain data: it never runs code from the file
        data = yaml.safe_load(path.read_text())
    except yaml.YAMLError as error:
        raise ConfigError(f"{path.name} is not valid YAML: {error}") from error

    # 1. The top-level sections. Renamed keys get their own message first.
    if isinstance(data, dict):
        old = [k for k in data if k in OLD_KEYS]
        if old:
            raise ConfigError("renamed: " + ", ".join(f"{k} -> {OLD_KEYS[k]}" for k in old)
                              + " (see input_template.yaml)")
    # spin and dual are required too, but checked after the pseudopotentials
    # (_required_spin, _dual), so that the message can suggest a value
    data = _mapping(data, "input file",
             required=("structure", "pseudo_dir", "pseudos", "convergence", "cluster"),
             optional=("prefix", "spin", "dual", "tolerances", "eos", "relax",
                       "vc_relax", "max_extra", "starting_magnetization",
                       "qe_overrides", "run_dir", "scratch_dir", "max_restarts", "keep_tmp",
                       "verification", "recheck", "notify"))

    # 2. Crystal and pseudopotentials
    structure = _structure(data["structure"])
    # dict.fromkeys removes repeated elements and keeps their order
    elements = tuple(dict.fromkeys(symbol for symbol, _ in structure.positions))

    if not isinstance(data["pseudo_dir"], str):
        raise ConfigError("pseudo_dir: expected a folder name")
    # A relative folder starts from the folder of the YAML file (base), so the
    # result does not depend on where the program is launched
    folder = (base / Path(data["pseudo_dir"]).expanduser()).resolve()
    pseudos = _pseudos(data["pseudos"], folder, elements)

    # 3. Sweeps
    conv = _mapping(data["convergence"], "convergence", ("ecutwfc", "kpoints"))
    ecut = _mapping(conv["ecutwfc"], "ecutwfc", ("start", "step", "nstep"))
    cutoff = CutoffSweep(_number(ecut["start"], "ecutwfc.start", 0),
                         _number(ecut["step"], "ecutwfc.step", 0),
                         _integer(ecut["nstep"], "ecutwfc.nstep", 0))
    kpts = _mapping(conv["kpoints"], "kpoints", ("start", "step", "nstep"))
    grid = tuple(_integer(n, "kpoints.start", 1)
                 for n in _list(kpts["start"], "kpoints.start", 3))
    kpoints = KpointSweep(grid,
                          _integer(kpts["step"], "kpoints.step", 1),
                          _integer(kpts["nstep"], "kpoints.nstep", 0))

    # 4. dual and spin: required, with a hint from the pseudopotentials if missing.
    #    Optional sections: data.get(key, {}) gives {} if the section is absent
    files = [folder / file for file in pseudos.values()]
    dual = _dual(data, files)
    tol = _mapping(data.get("tolerances", {}), "tolerances",
                   optional=("energy_meV_atom", "pressure_kbar"))
    eos = _mapping(data.get("eos", {}), "eos", optional=("n_points", "volume_range"))
    overrides = _overrides(data.get("qe_overrides", {}))
    spin = _required_spin(data, files)
    hashes = pseudo_hashes(folder, pseudos)
    relax = _boolean(data.get("relax", False), "relax")
    # Both can be true: the vc-relax runs first, then the relax in its cell
    # (PLAN.md, section 2; template: when to use which)
    vc_relax = _boolean(data.get("vc_relax", False), "vc_relax")

    # 5. Everything together
    config = Config(
        structure=structure,
        # default prefix: the name of the YAML file without ".yaml"
        prefix=_prefix(data.get("prefix", default_prefix or path.stem)),
        spin=spin,
        pseudo_dir=folder,
        pseudos=pseudos,
        ecutwfc=cutoff,
        kpoints=kpoints,
        # the mail options of notify go into every job (Cluster.mail)
        cluster=replace(_cluster(data["cluster"]), mail=_notify(data.get("notify"))),
        dual=dual,
        energy_tol=_number(tol.get("energy_meV_atom", 1.0), "energy_meV_atom", 0),
        pressure_tol=_number(tol.get("pressure_kbar", 0.5), "pressure_kbar", 0),
        # The fit has 4 parameters, so 5 points is the minimum
        eos_points=_integer(eos.get("n_points", 9), "eos.n_points", 5),
        volume_range=_number(eos.get("volume_range", 0.05), "eos.volume_range", 0, 1),
        relax=relax,
        vc_relax=vc_relax,
        max_extra=_integer(data.get("max_extra", 10), "max_extra", 0),
        starting_magnetization=_magnetization(
            data.get("starting_magnetization", {}), elements, spin, overrides.get("system", {})),
        qe_overrides=overrides,
        source=path,
        fingerprint=_fingerprint(data, hashes),
        pseudo_hashes=hashes,
        run_dir=_folder(data.get("run_dir", "."), "run_dir", base),
        # default: $SCRATCH/XBulk where $SCRATCH exists (leonardo), else None
        # (Config.scratch_folder then uses the run folder)
        scratch_dir=(_folder(data["scratch_dir"], "scratch_dir", base)
                     if "scratch_dir" in data
                     else Path(os.environ["SCRATCH"]) / "XBulk" if os.environ.get("SCRATCH")
                     else None),
        max_restarts=_integer(data.get("max_restarts", 5), "max_restarts", 0),
        keep_tmp=_boolean(data.get("keep_tmp", False), "keep_tmp"),
        verification=_verification(data.get("verification", {})),
        recheck=_recheck(data.get("recheck", {})),
    )
    # 6. The relations between pw.x keys (pw_keys.check_settings) need the
    #    complete settings of each calculation, which qe_input builds from
    #    Config. Imported here, not at the top: qe_input imports this module.
    from .qe_input import check_config
    check_config(config)
    return config
