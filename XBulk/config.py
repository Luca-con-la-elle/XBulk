"""Read the YAML input file and check it.

Flow: load_config (bottom of the file) reads the YAML, calls one function per
section, and puts everything in a Config object.

Who uses this module:
- examples/write_test_input.py calls load_config; cli.py will too (planned)
- structure.py reads Config.structure; qe_input.py reads most of Config
- kpoints.py reads KpointSweep
- structure.py, kpoints.py and qe_input.py raise ConfigError for their own checks
  (qe_input: the pw.x settings against data/pw_input.yaml, via pw_keys.py)

Every mistake in the input raises ConfigError with a message saying what to fix.

An entry left empty in the YAML ("spin:" with nothing after it) counts as not
given: an optional one gets its default, a required one is reported as missing.
This is what makes examples/input_template.yaml usable (see _mapping).
"""

import re
from dataclasses import dataclass
from pathlib import Path

import yaml
from ase.data import chemical_symbols

from .pw_keys import check_entry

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
# relativistic pseudopotential (checked by _spin). It is the default
# (DEFAULT_SPIN): a crystal with only scalar-relativistic pseudopotentials must
# say spin: none or collinear.
SPIN = {
    "none": {},                                         # nspin = 1, pw.x default
    "collinear": {"nspin": 2},
    "noncollinear": {"noncolin": True, "lspinorb": True},
}
DEFAULT_SPIN = "noncollinear"       # used by load_config when "spin" is not given

# The two ways to write the atoms: crystal coordinates of the primitive cell,
# or Cartesian coordinates in Angstrom (converted by structure.build_atoms).
POSITION_KEYS = {"positions_crystal": "crystal", "positions_angstrom": "angstrom"}

# pw.x namelists (the "&..." blocks) that qe_overrides may contain.
# qe_input._settings handles the same five; data/pw_input.yaml lists their keys.
NAMELISTS = ("control", "system", "electrons", "ions", "cell")


class ConfigError(ValueError):
    """The input contains a mistake.

    Raised here, in structure.build_atoms and in kpoints.check_grid. Having our
    own error class lets cli.py (planned) show a short message for user mistakes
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
        """Cutoff number i. i may be larger than nstep: convergence.py (planned)
        will use this to add points when the sweep has not converged."""
        return self.start + i * self.step

    @property                      # lets us write sweep.values without ()
    def values(self):
        """The nstep + 1 cutoffs of the initial sweep.
        Used by examples/write_test_input.py; convergence.py (planned)."""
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
class Config:
    """The whole checked input: the result of load_config."""
    structure: Structure           # -> structure.build_atoms
    prefix: str                    # start of every calculation name; -> qe_input.calculation_name
    spin: str                      # key of SPIN; -> qe_input._settings
    pseudo_dir: Path               # -> qe_input._settings
    pseudos: dict                  # element -> file name; -> qe_input.pw_input
    ecutwfc: CutoffSweep           # -> write_test_input.py; convergence.py (planned)
    kpoints: KpointSweep           # -> kpoints.check_sweep; convergence.py (planned)
    cluster: dict                  # -> slurm.py (planned)
    dual: float                    # ecutrho / ecutwfc; -> qe_input._settings
    energy_tol: float              # meV/atom; -> convergence.py (planned)
    pressure_tol: float            # kbar; -> convergence.py (planned)
    eos_points: int                # number of volumes; -> EOS phase (planned)
    volume_range: float            # 0.05 means +-5 %; -> EOS phase (planned)
    initial_relax: bool            # relax before the E(V) sweep and at the minimum; -> orchestrator.py (planned)
    initial_vc_relax: bool         # vc-relax 'all' before the sweep, then vc-relax 'shape'
                                   # at each volume; -> orchestrator.py (planned)
    max_extra: int                 # -> convergence.py (planned)
    starting_magnetization: dict   # {} if not given; -> qe_input._set_magnetization
    qe_overrides: dict             # -> qe_input._settings

    @property
    def volume_factors(self):
        """The eos_points values of V / V_start of the E(V) sweep, equally spaced
        from 1 - volume_range to 1 + volume_range. With an odd number of points
        the middle one is 1 (the starting cell itself).
        Each one is given as volume_factor to qe_input.pw_input, which scales the
        primitive vectors by volume_factor^(1/3). Used by
        examples/write_test_input.py; by the E(V) phase (planned)."""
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
    not given (e.g. the blank fields of examples/input_template.yaml).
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
    """Check true/false. Used for initial_relax."""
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


def default_dual(files):
    """Choose ecutrho / ecutwfc from the pseudopotentials. Used by load_config
    when the user does not give dual.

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
        raise ConfigError("spin: noncollinear (the default) switches on spin-orbit, which "
                          "needs at least one fully relativistic pseudopotential; "
                          "set spin: collinear or none")
    return value


def _prefix(value):
    """Check the prefix: letters, digits, "_", "-" and "." only, because it
    becomes part of file and folder names (qe_input.calculation_name)."""
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9_.-]+", value):
        raise ConfigError(f"prefix: use only letters, digits, _ - . (got {value!r})")
    return value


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

def load_config(path):
    """Read a YAML file and return a checked Config.

    This is the entry point of the module: examples/write_test_input.py calls it,
    and cli.py will (planned). The k-point symmetry is not checked here, because
    it needs the cell: see kpoints.check_sweep.
    """
    path = Path(path).resolve()
    try:
        # safe_load only builds plain data: it never runs code from the file
        data = yaml.safe_load(path.read_text())
    except yaml.YAMLError as error:
        raise ConfigError(f"{path.name} is not valid YAML: {error}") from error

    # 1. The top-level sections
    data = _mapping(data, "input file",
             required=("structure", "pseudo_dir", "pseudos", "convergence", "cluster"),
             optional=("prefix", "spin", "dual", "tolerances", "eos", "initial_relax",
                       "initial_vc_relax", "max_extra", "starting_magnetization",
                       "qe_overrides"))

    # 2. Crystal and pseudopotentials
    structure = _structure(data["structure"])
    # dict.fromkeys removes repeated elements and keeps their order
    elements = tuple(dict.fromkeys(symbol for symbol, _ in structure.positions))

    if not isinstance(data["pseudo_dir"], str):
        raise ConfigError("pseudo_dir: expected a folder name")
    # A relative folder starts from the folder of the YAML file, so the result
    # does not depend on where the program is launched
    folder = (path.parent / Path(data["pseudo_dir"]).expanduser()).resolve()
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

    # 4. Optional sections: data.get(key, {}) gives {} if the section is absent
    if "dual" in data:
        dual = _number(data["dual"], "dual", 1)
    else:
        dual = default_dual([folder / file for file in pseudos.values()])
    tol = _mapping(data.get("tolerances", {}), "tolerances",
                   optional=("energy_meV_atom", "pressure_kbar"))
    eos = _mapping(data.get("eos", {}), "eos", optional=("n_points", "volume_range"))
    overrides = _overrides(data.get("qe_overrides", {}))
    spin = _spin(data.get("spin", DEFAULT_SPIN), [folder / file for file in pseudos.values()])
    initial_relax = _boolean(data.get("initial_relax", False), "initial_relax")
    # Both can be true: the vc-relax runs first, then the relax (PLAN.md, section 2)
    initial_vc_relax = _boolean(data.get("initial_vc_relax", False), "initial_vc_relax")

    # 5. Everything together
    config = Config(
        structure=structure,
        # default prefix: the name of the YAML file without ".yaml"
        prefix=_prefix(data.get("prefix", path.stem)),
        spin=spin,
        pseudo_dir=folder,
        pseudos=pseudos,
        ecutwfc=cutoff,
        kpoints=kpoints,
        # Any key is accepted for now: slurm.py (planned) will check them
        cluster=_mapping(data["cluster"], "cluster",
                         optional=tuple(data["cluster"] if isinstance(data["cluster"], dict) else ())),
        dual=dual,
        energy_tol=_number(tol.get("energy_meV_atom", 1.0), "energy_meV_atom", 0),
        pressure_tol=_number(tol.get("pressure_kbar", 0.5), "pressure_kbar", 0),
        # The fit has 4 parameters, so 5 points is the minimum
        eos_points=_integer(eos.get("n_points", 9), "eos.n_points", 5),
        volume_range=_number(eos.get("volume_range", 0.05), "eos.volume_range", 0, 1),
        initial_relax=initial_relax,
        initial_vc_relax=initial_vc_relax,
        max_extra=_integer(data.get("max_extra", 10), "max_extra", 0),
        starting_magnetization=_magnetization(
            data.get("starting_magnetization", {}), elements, spin, overrides.get("system", {})),
        qe_overrides=overrides,
    )
    # 6. The relations between pw.x keys (pw_keys.check_settings) need the
    #    complete settings of each calculation, which qe_input builds from
    #    Config. Imported here, not at the top: qe_input imports this module.
    from .qe_input import check_config
    check_config(config)
    return config
