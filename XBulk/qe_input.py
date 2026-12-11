"""Write pw.x input files with ASE, and name each calculation.

The four kinds of calculation (CALCULATIONS) and where they are used
(PLAN.md, section 2; order: cutoff -> k-points -> [vc-relax] -> [relax] -> E(V) -> fit
-> [verification] -> [final at V0]):
- "scf":            cutoff and k-point sweeps; E(V) points when vc_relax is false
- "vc-relax":       vc_relax: after the k-points (again if the verification raises
                    the cutoff or the grid), cell_dofree = 'all': shape, volume
                    and atoms move. Its cell is the start of the E(V) sweep.
- "vc-relax-shape": vc_relax: every E(V) point, and the final calculation at V0:
                    pw.x vc-relax with cell_dofree = 'shape': the volume stays
                    the one of the point, shape and atoms move
- "relax":          relax: after the k-points (and the vc-relax; again if the
                    verification raises a value), and at V0 when vc_relax is
                    false; the cell is fixed, the atoms move

pw_input writes the text, calculation_name gives the name used as pw.x prefix
(and, by orchestrator.py, as file name). Used by orchestrator._submit (every
input), phases.signature (hash of the input: identical calculations are run
once) and examples/write_test_input.py.
"""

import hashlib
import io
import re

import numpy as np
from ase.io.espresso import write_espresso_in

from .config import ANGLES, LATTICE_PARAMETERS, NAMELISTS, SPIN, ConfigError
from .kpoints import check_grid
from .lattice import volume
from .pw_keys import check_settings
from .structure import build_atoms

# XBulk's kinds of calculation -> (pw.x "calculation", cell_dofree or None).
# The kind, not the pw.x name, is used in calculation_name: the two vc-relax
# kinds must not get the same name. Checked by pw_input and parser.parse_text.
PW_CALCULATION = {
    "scf": ("scf", None),
    "relax": ("relax", None),
    "vc-relax": ("vc-relax", "all"),             # lengths, angles AND volume free
    "vc-relax-shape": ("vc-relax", "shape"),     # lengths and angles free, volume fixed
}
CALCULATIONS = tuple(PW_CALCULATION)

# Seconds between max_seconds and the SLURM time limit (check_config): pw.x
# checks max_seconds only between scf iterations and then writes its restart
# files, which together may take a few minutes for a large system.
TIME_MARGIN = 300

# Seconds between the SLURM time limit of a kind and the max_seconds XBulk
# writes when the user does not give one (_settings): 2 hours -> 6300 s, the
# value of the user's hand-written inputs. More than TIME_MARGIN, so that a
# large system has time to stop and write its files.
MAX_SECONDS_MARGIN = 900

# Shortest max_seconds XBulk derives (s): a shorter time limit is refused
# (_settings), unless the user gives max_seconds (e.g. 60 to test the restarts).
MIN_MAX_SECONDS = 60

# Settings used in EVERY calculation when the user says nothing.
# config.qe_overrides can change any of them (see _settings).
# - control: tstress and tprnfor print pressure and forces: parser.py needs the
#   pressure (PwOutput.problems flags it if missing). disk_io = 'low' saves the
#   wavefunctions only at the end of the run. max_seconds (s) makes pw.x stop
#   cleanly before the SLURM walltime kills it (parser.py flags the time limit,
#   orchestrator.py restarts the run). 6300 s is used only without a time
#   limit in the cluster section: with one, _settings writes time - 900 s for
#   each kind (MAX_SECONDS_MARGIN).
# - system: smearing for metals (degauss in Ry; changing it means repeating the
#   k-point sweep, PLAN.md section 2) and the D3 van der Waals correction with
#   Becke-Johnson damping (dftd3_version = 4) and the three-body term. A crystal
#   without vdW can set vdw_corr: none in qe_overrides.system.
# - electrons: Davidson diagonalization, at most 200 scf iterations, local-TF
#   mixing (good for inhomogeneous systems) with beta = 0.33; conv_thr in Ry.
DEFAULTS = {
    "control": {"restart_mode": "from_scratch", "disk_io": "low", "max_seconds": 6300,
                "tstress": True, "tprnfor": True},
    "system": {"occupations": "smearing", "smearing": "gauss", "degauss": 0.02,
               "vdw_corr": "dft-d3", "dftd3_version": 4, "dftd3_threebody": True},
    "electrons": {"diagonalization": "david", "electron_maxstep": 200, "conv_thr": 1.0e-10,
                  "mixing_mode": "local-TF", "mixing_beta": 0.33},
}

# Settings added to DEFAULTS only for the pw.x calculations that move atoms
# (relax) or atoms and cell (vc-relax), keyed by the pw.x name (the first item
# of PW_CALCULATION), so both vc-relax kinds get them. An scf input does not
# get them: pw.x would ignore them there. The user's qe_overrides still win.
# - control: at most 200 ionic steps (nstep); the run stops when, between two
#   steps, the energy changes by less than etot_conv_thr (Ry) AND every force
#   component is below forc_conv_thr (Ry/bohr). These are pw.x's own values,
#   written explicitly so that the input says what is used.
# - ions / cell: BFGS minimization for the atoms and for the cell; for the
#   cell the stress must also go below press_conv_thr (kbar).
RELAX_DEFAULTS = {
    "relax": {
        "control": {"nstep": 200, "etot_conv_thr": 1.0e-4, "forc_conv_thr": 1.0e-3},
        "ions": {"ion_dynamics": "bfgs"},
    },
    "vc-relax": {
        "control": {"nstep": 200, "etot_conv_thr": 1.0e-4, "forc_conv_thr": 1.0e-3},
        "ions": {"ion_dynamics": "bfgs"},
        "cell": {"cell_dynamics": "bfgs", "press_conv_thr": 0.5},
    },
}


def _settings(config, ecutwfc, calculation, prefix, outdir="./tmp", restart=False):
    """Return the pw.x settings, grouped by namelist. Used by pw_input.

    outdir:  where pw.x keeps its files (orchestrator.py: a folder in the scratch)
    restart: True for a run stopped by max_seconds and submitted again:
             restart_mode = 'restart', so pw.x goes on from its files in outdir

    Later steps win: DEFAULTS, then RELAX_DEFAULTS of this calculation (if
    any), then max_seconds from the time limit of this kind of jobs (time -
    MAX_SECONDS_MARGIN; Cluster.time_seconds, if given), then the user's
    overrides, then XBulk's own keys (which config._overrides has already
    forbidden to the user).
    The result is checked against the pw.x database (pw_keys.check_settings):
    every entry, and the relations between keys, which may involve a key of
    the user and one of XBulk (e.g. ion_dynamics and cell_dynamics). A problem
    raises ConfigError, before any input is written.
    """
    pw_calculation, cell_dofree = PW_CALCULATION[calculation]
    # dict(...) makes a copy, so that DEFAULTS itself never changes
    settings = {name: dict(DEFAULTS.get(name, {})) for name in NAMELISTS}
    # .get(..., {}) gives nothing to add for scf
    for namelist, values in RELAX_DEFAULTS.get(pw_calculation, {}).items():
        settings[namelist].update(values)
    # pw.x stops MAX_SECONDS_MARGIN s before SLURM would kill the job, so that
    # the orchestrator can restart it; each kind has its own time limit
    # (cluster.sbatch_by_kind). The user's max_seconds, if any, wins below.
    limit = config.cluster.time_seconds(calculation)
    user = "max_seconds" in config.qe_overrides.get("control", {})
    if limit is not None and not user:
        if limit - MAX_SECONDS_MARGIN < MIN_MAX_SECONDS:
            raise ConfigError(
                f"the time of the {calculation} jobs ({limit} s) is too short: XBulk keeps "
                f"{MAX_SECONDS_MARGIN} s for pw.x to stop and write its files (max_seconds). "
                f"Give at least {MAX_SECONDS_MARGIN + MIN_MAX_SECONDS} s, or set max_seconds "
                "in qe_overrides.control")
        settings["control"]["max_seconds"] = limit - MAX_SECONDS_MARGIN
    for namelist, values in config.qe_overrides.items():
        settings[namelist].update(values)
    settings["control"].update(calculation=pw_calculation, prefix=prefix, outdir=str(outdir),
                               pseudo_dir=str(config.pseudo_dir))
    if restart:
        settings["control"]["restart_mode"] = "restart"
    settings["system"].update(ecutwfc=ecutwfc, ecutrho=config.dual * ecutwfc)   # Ry
    # none: nothing; collinear: nspin = 2; noncollinear: noncolin + lspinorb
    settings["system"].update(SPIN[config.spin])
    if cell_dofree is not None:
        # pw.x keeps the symmetry in a vc-relax, so e.g. a hex cell stays hex.
        # The atoms are free in both vc-relax kinds (no "0 0 0" flags).
        settings["cell"]["cell_dofree"] = cell_dofree
    problem = check_settings(settings)
    if problem:
        raise ConfigError(f"qe_overrides, {calculation} inputs: {problem}")
    return settings


def check_config(config):
    """Build (and so check, see _settings) the settings of every kind of
    calculation, so that a relation broken only in, e.g., the vc-relax inputs
    is reported when the YAML is read, not when that step is reached.
    Called by config.load_config. The cutoff is the first of the sweep: no
    relation depends on its value (ecutrho / ecutwfc = dual is the same for all).

    Also checks max_seconds (the user's: the one XBulk derives always fits)
    against the time limit of the SLURM jobs of each kind (cluster.sbatch.time, or the one of cluster.sbatch_by_kind, if
    given: Cluster.time_seconds): pw.x must stop by itself, and write its
    restart files, before SLURM kills the job; otherwise the orchestrator
    cannot restart it (PLAN.md, section 1). TIME_MARGIN seconds are kept free.
    """
    for calculation in CALCULATIONS:
        # the time limit of this kind (cluster.sbatch_by_kind may change it)
        limit = config.cluster.time_seconds(calculation)
        settings = _settings(config, config.ecutwfc.start, calculation, config.prefix)
        max_seconds = settings["control"].get("max_seconds")
        if limit is not None and max_seconds is not None and max_seconds > limit - TIME_MARGIN:
            raise ConfigError(
                f"max_seconds = {max_seconds:g} s must be at most the time of the "
                f"{calculation} jobs ({limit} s, cluster.sbatch or sbatch_by_kind) minus "
                f"{TIME_MARGIN} s, so that pw.x stops cleanly and can be "
                f"restarted: lower max_seconds (qe_overrides.control) or raise the time")


def _set_magnetization(text, values):
    """Put the user's starting magnetization in the input text. Used by pw_input.

    Needed because ASE replaces it with 0.0 without any warning.
    values is config.starting_magnetization, e.g. {"Au": 0.1}.
    """
    # 1. Remove the lines written by ASE. flags=re.M makes ^ match at the start
    #    of every line, not only at the start of the text.
    text = re.sub(r"^\s*starting_magnetization\(\d+\).*\n", "", text, flags=re.M)
    # 2. Read the species: the index in starting_magnetization(i) is the
    #    position (from 1) of the element in this list
    species = text.split("ATOMIC_SPECIES\n")[1].split("\n\n")[0].splitlines()
    # 3. Write one line per element that has a value
    lines = "".join(
        f"   starting_magnetization({i}) = {values[row.split()[0]]}\n"
        for i, row in enumerate(species, start=1) if row.split()[0] in values)
    return text.replace("&SYSTEM\n", "&SYSTEM\n" + lines)


def calculation_name(config, calculation, ecutwfc, kpoints, volume_factor=1.0):
    """Name of one calculation, e.g. "Au_ecut_100_a_4.0800_k_16_16_16".

    It is the pw.x prefix, and orchestrator.py uses it as the name
    of the input/output files: a calculation whose name already has a good
    output is not run again. So the name contains what changes from one
    calculation to the next in a run:
    - the cutoff (Ry, without useless decimals: 100, 62.5);
    - the cell: with a lattice name, its parameters at this volume (lengths in
      Angstrom with 4 decimals, angles in degrees with 3); with cell_vectors,
      the volume and a short code (hash) of the vectors, because many cells
      have the same volume;
    - the k-point grid;
    - the kind at the end ("_relax", "_vc-relax", "_vc-relax-shape"); nothing for scf.
    Positions, spin and qe_overrides are not in the name: they are the same for
    every calculation with the same prefix (a new input needs a new prefix).
    """
    if calculation not in CALCULATIONS:
        raise ValueError(f"calculation must be one of {CALCULATIONS}, got {calculation!r}")
    structure = config.structure
    if structure.bravais is not None:
        # lengths scale with the volume (s = factor^(1/3)), angles do not
        s = volume_factor ** (1 / 3)
        cell = "_".join(
            f"{key}_{structure.parameters[key]:.3f}" if key in ANGLES
            else f"{key}_{structure.parameters[key] * s:.4f}"
            for key in LATTICE_PARAMETERS[structure.bravais])
    else:
        vectors = build_atoms(structure, volume_factor).cell.array
        # sha1 turns any text into a long hex code; 6 characters are enough to
        # tell apart the few cells of one run. Rounding removes numerical noise.
        code = hashlib.sha1(np.round(vectors, 5).tobytes()).hexdigest()[:6]
        cell = f"V_{volume(vectors):.4f}_cell_{code}"
    grid = "_".join(str(n) for n in kpoints)
    suffix = "" if calculation == "scf" else f"_{calculation}"
    return f"{config.prefix}_ecut_{ecutwfc:g}_{cell}_k_{grid}{suffix}"


def pw_input(config, ecutwfc, kpoints, calculation="scf", volume_factor=1.0, outdir="./tmp",
             restart=False):
    """Return the text of one pw.x input file.

    config:        from config.load_config
    ecutwfc:       Ry
    kpoints:       (n1, n2, n3)
    calculation:   one of CALCULATIONS
    volume_factor: volume / starting volume (see structure.build_atoms)
    outdir:        pw.x's outdir (orchestrator.py gives a folder in the scratch)
    restart:       True to continue a run stopped by max_seconds (orchestrator.py)
    The pw.x prefix is calculation_name(...) with the same arguments.
    """
    prefix = calculation_name(config, calculation, ecutwfc, kpoints, volume_factor)
    atoms = build_atoms(config.structure, volume_factor)
    # Last check before writing: it also covers grids added after the start
    check_grid(atoms.cell.array, kpoints)

    # ASE writes to a file; StringIO is a "file" that lives in memory.
    # No constraints on the atoms: in relax and vc-relax they are all free.
    buffer = io.StringIO()
    write_espresso_in(
        buffer, atoms,
        input_data=_settings(config, ecutwfc, calculation, prefix, outdir, restart),
        pseudopotentials=config.pseudos,
        kpts=kpoints, koffset=(0, 0, 0),     # no shift: the grid contains Gamma
        crystal_coordinates=True)
    return _set_magnetization(buffer.getvalue(), config.starting_magnetization)
