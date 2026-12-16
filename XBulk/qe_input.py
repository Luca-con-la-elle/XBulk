"""Write pw.x input files with ASE, and name each calculation.

The four kinds of calculation (CALCULATIONS); which ones a run uses depends on
its mode (config.MODES, PLAN.md):
- "scf":            convergence sweeps, rechecks of the convergence, E(V)
                    points of the modes scf and relax+scf
- "relax":          the cell is fixed, the atoms move: after the convergence
                    (relax+scf, vc-relax+relax) and at V0
- "vc-relax":       cell_dofree = 'all': shape, volume and atoms move; after the
                    convergence (vc-relax, vc-relax+relax): its cell is the
                    centre of the E(V)
- "vc-relax-shape": pw.x vc-relax with cell_dofree = 'shape': the volume stays
                    the one given, shape and atoms move; E(V) points and V0 of
                    the modes vc-relax and vc-relax+relax

pw_input writes the text, calculation_name gives the name used as pw.x prefix
and as name of the folder and of the .pwi / .pwo files (workflow.Replay.group).
No setting is checked: what the user writes in the "qe" section goes to pw.x
as it is.
"""

import hashlib
import io
import re

import numpy as np
from ase.io.espresso import write_espresso_in

from .config import ANGLES, LATTICE_PARAMETERS, NAMELISTS, SPIN
from .kpoints import check_grid
from .lattice import volume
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

# pw.x settings used when the "qe" section of the input does not give them:
# the same values written in input_template.yaml (the user's hand-written
# inputs). The "qe" section changes any of them (see _settings).
# - control: tstress and tprnfor print pressure and forces (parser.py needs the
#   pressure); disk_io = 'low' saves the wavefunctions only at the end;
#   nstep = at most 200 ionic steps of a relax / vc-relax (ignored by scf).
# - system: smearing for metals (degauss in Ry). No van der Waals correction
#   (decision of 2026-12-12): it is a choice of the functional, not needed by a
#   bulk calculation as such; add vdw_corr in qe.system to use it.
# - electrons: Davidson, at most 500 scf iterations (a cap, not a cost: an scf
#   stops when it converges; 500 after prove_XBulk/mixing_tests_Ni, where the Ni
#   atom needed 205-266; user, 2026-12-15), local-TF mixing, beta 0.33.
# - ions / cell: BFGS for the atoms and the cell; written only in the
#   calculations that move them (_settings).
# No dipole correction: a bulk cell is periodic in 3D and has no vacuum.
DEFAULTS = {
    "control": {"restart_mode": "from_scratch", "disk_io": "low", "tstress": True,
                "tprnfor": True, "nstep": 200},
    "system": {"occupations": "smearing", "smearing": "gauss", "degauss": 0.02},
    "electrons": {"diagonalization": "david", "electron_maxstep": 500,
                  "mixing_mode": "local-TF", "mixing_beta": 0.33},
    # upscale 1 (user, 2026-12-16): pw.x keeps the user's conv_thr for the
    # whole relax. Its default (100) lowers conv_thr near the minimum down to
    # conv_thr / 100, below the noise floor of noncollinear slabs with a
    # vanished moment (prove_XSurf/Au_111_smoke_v2: 1e-8 -> 1e-10, stuck at
    # ~1e-9 for 500 iterations): the precision is the user's choice.
    "ions": {"ion_dynamics": "bfgs", "upscale": 1},
    "cell": {"cell_dynamics": "bfgs"},
}

# Group of config.THRESHOLDS -> (namelist where pw.x reads it, pw.x calculations
# that use it). conv_thr: every calculation; etot_conv_thr and forc_conv_thr:
# relax and vc-relax; press_conv_thr: vc-relax.
THRESHOLD_PLACE = {
    "scf": ("electrons", ("scf", "relax", "vc-relax")),
    "relax": ("control", ("relax", "vc-relax")),
    "vc_relax": ("cell", ("vc-relax",)),
}

# Namelists written only for the pw.x calculations that read them.
ONLY_FOR = {"ions": ("relax", "vc-relax"), "cell": ("vc-relax",)}


def _settings(config, ecutwfc, calculation, prefix, outdir, restart=False):
    """Return the pw.x settings, grouped by namelist. Used by pw_input.

    outdir: where pw.x keeps its files (workflow.Replay.outdir: in the user's
    outdir, config.Config.scratch_folder).
    restart: restart_mode = 'restart' (a calculation stopped by max_seconds,
    workflow.Replay.group), after everything else: it wins over the "qe" section.
    Later steps win: DEFAULTS, then max_seconds (Config.max_seconds: the time
    of the job script times config.MAX_SECONDS_FRACTION), then the "qe" section,
    then the "thresholds" section, then XBulk's own keys (calculation, prefix,
    outdir, pseudo_dir, ecutwfc, ecutrho, spin, cell_dofree). &IONS and &CELL
    get values only in the calculations that move atoms / cell (ONLY_FOR).
    """
    pw_calculation, cell_dofree = PW_CALCULATION[calculation]
    # dict(...) makes a copy, so that DEFAULTS itself never changes
    settings = {name: dict(DEFAULTS.get(name, {})) for name in NAMELISTS}
    if config.max_seconds is not None:
        settings["control"]["max_seconds"] = config.max_seconds
    for namelist, values in config.qe.items():
        settings[namelist].update(values)
    for group, values in config.thresholds.items():
        namelist, used_by = THRESHOLD_PLACE[group]
        if pw_calculation in used_by:
            settings[namelist].update(values)
    for namelist, used_by in ONLY_FOR.items():
        if pw_calculation not in used_by:
            settings[namelist] = {}
    # Integer occupations (the isolated atoms, workflow.Replay.calc_config): the
    # smearing of DEFAULTS has no meaning there; pw.x would ignore it, but the
    # input shows only what is used
    if settings["system"].get("occupations") == "fixed":
        settings["system"].pop("smearing", None)
        settings["system"].pop("degauss", None)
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
    return settings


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

    It is the pw.x prefix and the name of the calculation's folder and files
    (workflow.Replay.group): a calculation whose name already has a good output
    is not run again. So the name contains what changes from one calculation
    to the next in a run:
    - the cutoff (Ry, without useless decimals: 100, 62.5);
    - the cell: with a lattice name, its parameters at this volume (lengths in
      Angstrom with 4 decimals, angles in degrees with 3); with cell_vectors,
      the volume and a short code (hash) of the vectors, because many cells
      have the same volume;
    - the k-point grid;
    - the kind at the end ("_relax", "_vc-relax", "_vc-relax-shape"); nothing for scf.
    Positions, spin and the "qe" settings are not in the name: they are the same for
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


# Namelists that ASE (3.29) writes even when empty, and that neither XBulk nor
# XSurf ever fills: &FCP (fictitious charge particle) and &RISM (solvation)
# exist only since QE 7.1, so an empty one is at best useless and at worst an
# error ("reading namelist ...") for an older pw.x (user, 2026-12-16).
UNUSED_NAMELISTS = ("FCP", "RISM")


def _drop_unused_namelists(text):
    """The pw.x input `text` without the EMPTY namelists UNUSED_NAMELISTS
    ("&FCP" followed directly by its closing "/"). A namelist with content is
    kept. Used by pw_input on ASE's text."""
    names = "|".join(UNUSED_NAMELISTS)
    return re.sub(rf"^&(?:{names})[ \t]*\n\s*/[ \t]*\n", "", text, flags=re.M | re.I)


def pw_input(config, ecutwfc, kpoints, calculation="scf", volume_factor=1.0, outdir="./tmp",
             restart=False):
    """Return the text of one pw.x input file.

    config:        from config.load_config
    ecutwfc:       Ry
    kpoints:       (n1, n2, n3)
    calculation:   one of CALCULATIONS
    volume_factor: volume / starting volume (see structure.build_atoms)
    outdir:        pw.x's outdir; the workflow always gives the calculation's
                   folder in the user's outdir (workflow.Replay.outdir); the
                   default "./tmp" is only for inputs written by hand or by tests
    restart:       restart_mode = 'restart': pw.x goes on from the files it left
                   in outdir when max_seconds stopped it (workflow.Replay._submit;
                   the input is otherwise the same as the first one)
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
    return _set_magnetization(_drop_unused_namelists(buffer.getvalue()),
                              config.starting_magnetization)
