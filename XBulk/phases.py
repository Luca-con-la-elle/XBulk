"""The phases of a run: which calculations each one needs, and what to decide
when they have all ended (PLAN.md, section 2).

    cutoff    scf per cutoff at the middle k-grid -> convergence rule
    kpoints   scf per grid at the chosen cutoff   -> convergence rule
    vc-relax  (vc_relax) cell_dofree 'all' -> the relaxed structure is the new start
    relax     (relax) atoms only               -> the relaxed structure is the new start
    eos       one point per volume (vc-relax-shape if vc_relax, else scf)
              -> Birch-Murnaghan fit; V0 outside the volumes -> one more point on that side
    verify    (verification.enabled) E(V) at (ecut + step, k) and (ecut, k + step):
              V0 and B0 within the tolerances -> accepted; else the failing parameter
              is raised and the check repeated (phase C). With vc_relax or relax,
              the run first goes back to the vc-relax / relax with the raised
              values (a new "generation" of the geometry, see below)
    final     (vc_relax or relax) one calculation AT V0:
              vc-relax-shape from the shape interpolated from the E(V) points
              (eos.shape_at_volume, "A"), or relax of the structure scaled to V0
then "done".

Passes (the "recheck", PLAN.md section 2): the convergence sweeps hold for the
cell where they were done, the START cell (the YAML's at first). After the
vc-relax, and on V0 after the E(V) fit, the new geometry is compared with it
(volume, and k-point spacing along each axis with the chosen grid); if one
changes by more than config.recheck's tolerances, the new geometry becomes the
start cell and everything is repeated from the cutoff sweep: a new pass.
Calculations and E(V) sweeps belong to one pass; decisions only look at the
current one (state["pass"]).

Generations (state["geometry"]): the vc-relax and the relax are done with the
cutoff and grid in use. When the verification raises one of them, the relaxed
structure is no longer the right one for the new values: the run goes back to
the vc-relax (or the relax), then E(V) and verification again, with the raised
values. Each such return starts a new generation (1, 2, ...; back to 1 in a
new pass). The calculations of the phases after the k-points, and the E(V)
sweeps ("g2_..." keys), belong to one generation; phase_calculations shows only
the current one. The convergence sweeps belong to the whole pass.

Calculations computed twice are avoided (add_calculation): each one has a
signature, the hash of its pw.x input; if a calculation with the same
signature has already ended well, its results are copied and nothing is
submitted. This happens e.g. for the k-point sweep at the middle grid (the
cutoff sweep already has that point) and for the E(V) point at V x 1 of an scf
sweep (the k-point sweep already has it).

orchestrator.py owns the files (state.json, inputs, outputs, SLURM): it calls
start() to begin a phase and decide() when every calculation of the current
phase has ended well. Both only change the state dictionary.

The state is a plain dict described in state.py (state.RunState). Entries
used here (besides "calculations", "phase", "chosen"):
    pass          the current pass (1, 2, ...)
    start         the start cell of this pass: None (the YAML's) or a key of structures
    rechecks      one entry per recheck: where, the changes found, the new pass
    geometry      the current generation (1, 2, ...)
    structures    {"vc-relax" | "relax" | "final_start" | "final" | "start.<n>":
                   Structure as dict}
    eos           {sweep key: {"ecutwfc", "kpoints", "fit": {...} or None, "deviation"}}
    main          {"ecutwfc", "kpoints", "sweep", "round", "factors", "targets"}
    verification  [one entry per round: the comparisons and their result]
"""

import hashlib
import logging
import re
from dataclasses import replace

import numpy as np
from ase.units import Bohr

from .config import ANGLES, Structure
from .convergence import converged_index, next_step
from .eos import EosError, fit_eos, pressure_deviation, scaled_parameters, shape_at_volume
from .kpoints import spacings
from .lattice import volume as cell_volume
from .qe_input import calculation_name, pw_input
from .state import new_calculation
from .structure import build_atoms, relaxed_structure

log = logging.getLogger("XBulk")


# --------------------------------------------------------------- the phases

def phase_list(config):
    """The phases of this run, in order (they depend on the YAML options)."""
    phases = ["cutoff", "kpoints"]
    if config.vc_relax:
        phases.append("vc-relax")
    if config.relax:
        phases.append("relax")
    phases.append("eos")
    if config.verification.enabled:
        phases.append("verify")
    if config.vc_relax or config.relax:
        phases.append("final")
    return phases


def phase_folder(config, phase):
    """Folder name of a phase, numbered among the phases present: "3_eos"."""
    return f"{phase_list(config).index(phase) + 1}_{phase}"


def eos_kind(config):
    """The calculation of an E(V) point: the shape relaxes at fixed volume if
    vc_relax (PLAN.md, phase B), otherwise a plain scf."""
    return "vc-relax-shape" if config.vc_relax else "scf"


def kinds_used(config):
    """The kinds of calculation (config.KINDS) this run will submit: scf
    always (sweeps, E(V) without vc_relax); relax with relax; vc-relax and
    vc-relax-shape with vc_relax (phase_list, eos_kind). Moved here from
    check.py (2026-12-11): it follows the phases. Used by check.start and
    orchestrator._test_options (one sbatch --test-only per different set of
    options)."""
    kinds = ["scf"]
    if config.relax:
        kinds.append("relax")
    if config.vc_relax:
        kinds += ["vc-relax", "vc-relax-shape"]
    return kinds


# Phases whose calculations belong to the whole pass, not to one generation
# of the geometry (they are not repeated when the verification raises a value)
PASS_PHASES = ("cutoff", "kpoints")

# Results of a calculation, copied from an identical one (add_calculation)
RESULT_KEYS = ("energy", "pressure", "energy_total", "volume", "cell", "positions")


def phase_calculations(state, phase):
    """The calculations of a phase in the current pass (and, after the k-points,
    in the current generation), in order (sweep, then index). Used here, by
    orchestrator._step / status_text and by results.py."""
    current, generation = state["pass"], state["geometry"]
    calcs = [c for c in state["calculations"].values()
             if c["phase"] == phase and c["pass"] == current
             and (phase in PASS_PHASES or c["generation"] == generation)]
    return sorted(calcs, key=lambda c: (c["sweep"] or "", c["index"]))


def describe(calc):
    """Short label of a calculation for logs and status: '50 Ry', '8x8x8',
    'V x 0.9625 (e70_k8x8x8)', 'vc-relax'."""
    if calc["phase"] == "cutoff":
        return f"{calc['ecutwfc']:g} Ry"
    if calc["phase"] == "kpoints":
        return "x".join(str(n) for n in calc["kpoints"])
    if calc["sweep"]:
        return f"V x {calc['volume_factor']:.4f} ({calc['sweep']})"
    return calc["kind"]


# --------------------------------------------------------------- structures

def structure_to_dict(structure):
    """A config.Structure as plain JSON data (for state.json)."""
    return {"bravais": structure.bravais, "parameters": dict(structure.parameters),
            "cell_vectors": [list(v) for v in structure.cell_vectors] if structure.cell_vectors
            else None,
            "positions": [[s, list(x)] for s, x in structure.positions],
            "units": structure.units}


def structure_from_dict(data):
    """The way back from structure_to_dict."""
    vectors = data["cell_vectors"]
    return Structure(bravais=data["bravais"], parameters=dict(data["parameters"]),
                     cell_vectors=tuple(tuple(v) for v in vectors) if vectors else None,
                     positions=tuple((s, tuple(x)) for s, x in data["positions"]),
                     units=data["units"])


def get_structure(config, state, key):
    """The structure called `key` in the state; None is the user's (the YAML)."""
    if key is None:
        return config.structure
    return structure_from_dict(state["structures"][key])


def config_for(config, state, key):
    """The Config with structure `key` in place of the user's: then
    qe_input.pw_input and calculation_name work unchanged, and the names of
    the files show the relaxed parameters. dataclasses.replace copies the
    (frozen) Config with one field changed. Used here and by orchestrator._submit."""
    return config if key is None else replace(config, structure=get_structure(config, state, key))


def base_key(state):
    """The starting structure of the E(V) sweep: the result of the relax if
    present, else of the vc-relax, else the start cell of the pass (None: the YAML's)."""
    for key in ("relax", "vc-relax"):
        if key in state["structures"]:
            return key
    return state["start"]


def _relaxed(config, state, calc):
    """Structure from the output of a relax / vc-relax (stored in calc by
    orchestrator._collect), with the parameters of the structure it started from."""
    start = get_structure(config, state, calc["structure"])
    positions = tuple((label, tuple(x)) for label, x in calc["positions"])
    try:
        return relaxed_structure(start, np.array(calc["cell"]), positions)
    except ValueError as error:
        # pw.x keeps the symmetry it finds; it finds less than the lattice has
        # when the atoms or a magnetization break it, and then the cell can
        # leave its lattice (e.g. a hex cell with a != b). orchestrator._step
        # stops the run with this message.
        raise ValueError(f"{calc['kind']} {calc['name']}: the relaxed cell is no longer a "
                         f"{start.bravais} lattice ({error}); pw.x kept less symmetry "
                         "(atomic positions, magnetization). Give the structure as "
                         "cell_vectors, with a new prefix") from None


# ------------------------------------------------------- adding calculations

def signature(config, state, kind, ecutwfc, kpoints, volume_factor=1.0, structure=None):
    """Hash of the pw.x input of a calculation (qe_input.pw_input), with a fixed
    outdir and no restart: two calculations with the same signature have the
    same cell, atoms, k-points, cutoff and settings, so the same result. The
    name alone is not enough: a relax changes the positions, not the name.
    Left out, because they do not change the result and may change during a run:
    - max_seconds: it follows the time limit of the cluster section;
    - where the pseudopotentials are (pseudo_dir) and their file names: the
      run fingerprint holds their CONTENT (config._fingerprint), so moving or
      renaming them is allowed, and must not look like a new input.
    Used by add_calculation and changed_inputs."""
    text = pw_input(config_for(config, state, structure), ecutwfc, tuple(kpoints), kind,
                    volume_factor=volume_factor, outdir="OUTDIR")
    text = re.sub(r"^\s*(max_seconds|pseudo_dir)\s*=.*\n", "", text, flags=re.M)
    for element, name in config.pseudos.items():
        # the file name as a whole word of ATOMIC_SPECIES ("Au 196.97 Au.upf")
        text = re.sub(rf"(?<=\s){re.escape(name)}(?=\s|$)", f"<pseudo of {element}>", text)
    return hashlib.sha1(text.encode()).hexdigest()


def changed_inputs(config, state):
    """A message if the code now writes, for a calculation already computed,
    another pw.x input than the one it was run with; else None.

    The YAML fingerprint (config._fingerprint) sees changes of the user's
    input, not of XBulk's own code: a "git pull" that changes a default of
    qe_input, or an upgrade of ASE (which writes the input text), would change
    the inputs in the middle of a run, and results of different inputs would
    be mixed (review of 2026-12-11). So the signature of one calculation of
    each kind is computed again and compared with the one stored when it was
    added. A change of code that does not touch the inputs (a fix of the
    daemon, of the plots) passes.
    Only calculations whose structure is still the one they used: the user's
    (None), a start cell of a pass ("start.<n>"), or a key of the current pass
    and generation (older generations overwrote "vc-relax", "relax", ...).
    Used by orchestrator.advance, on a run that has already started."""
    checked = set()
    for key, calc in state["calculations"].items():
        if calc["kind"] in checked or calc["status"] != "done" or calc["reused"]:
            continue
        where = calc["structure"]
        current = calc["pass"] == state["pass"] and calc["generation"] == state["geometry"]
        if not (where is None or where.startswith("start.")
                or (current and where in state["structures"])):
            continue
        checked.add(calc["kind"])
        if signature(config, state, calc["kind"], calc["ecutwfc"], calc["kpoints"],
                     calc["volume_factor"], where) != calc["signature"]:
            code = state["code"]
            return (f"the pw.x input XBulk writes for {key} is no longer the one it was run "
                    f"with: the code of XBulk or ASE has changed since this run started (it "
                    f"started with XBulk {code['xbulk'] or '(unknown version)'}, ASE "
                    f"{code['ase']}). Results of different inputs must not be mixed: go back "
                    "to that version (git checkout), or start again with a new prefix")
    return None


def add_calculation(config, state, phase, index, kind, ecutwfc, kpoints, volume_factor=1.0,
                    structure=None, sweep=None):
    """Add one calculation. Its name (qe_input.calculation_name) is computed
    with the structure it will use; the key in the state is "<phase>/<name>",
    because the same name can appear in two phases ("p<n>/..." from pass 2).

    If a calculation with the same signature has already ended well (in any
    phase, pass or generation), the new one is born "done" with a copy of its
    results and "reused" = the key of that one: nothing is submitted
    (orchestrator._step then decides at once). Otherwise it is "pending".
    Used by start, _add_convergence_point, _add_eos_sweep, _fit_or_extend,
    _start_final."""
    name = calculation_name(config_for(config, state, structure), kind, ecutwfc, kpoints,
                            volume_factor)
    current = state["pass"]
    key = f"{phase}/{name}" if current == 1 else f"p{current}/{phase}/{name}"
    sign = signature(config, state, kind, ecutwfc, kpoints, volume_factor, structure)
    # two different calculations under one key would share their files: a bug
    old = state["calculations"].get(key)
    if old is not None and old["signature"] != sign:
        raise ValueError(f"two different calculations named {key} (a bug of XBulk: the "
                         "calculation name does not tell them apart)")
    # every key of state.Calculation, results None
    calc = new_calculation(phase=phase, index=index, name=name, kind=kind, ecutwfc=ecutwfc,
                           kpoints=kpoints, volume_factor=volume_factor, structure=structure,
                           sweep=sweep, run_pass=current, generation=state["geometry"],
                           signature=sign)
    # the source is always a calculation that pw.x really ran (never a copy)
    source = next((k for k, c in state["calculations"].items()
                   if c["signature"] == sign and c["status"] == "done"
                   and not c["reused"] and k != key), None)
    if source is not None:
        done = state["calculations"][source]
        calc.update({k: done[k] for k in RESULT_KEYS}, status="done", reused=source)
        log.info("%s %s: same input as %s, result reused", phase, describe(calc), source)
    state["calculations"][key] = calc


def _sweep_key(state, ecutwfc, kpoints):
    """Name of an E(V) sweep: "e70_k6x6x6", with "g2_" in front from the second
    generation of the geometry and "p2_" from the second pass ("p2_g2_e70_...").
    Two sweeps at the same values but from another relaxed structure must not
    share a key: _start_round reuses a sweep by its key."""
    key = f"e{ecutwfc:g}_k{'x'.join(str(n) for n in kpoints)}"
    generation, current = state["geometry"], state["pass"]
    if generation > 1:
        key = f"g{generation}_{key}"
    return key if current == 1 else f"p{current}_{key}"


def _add_eos_sweep(config, state, phase, ecutwfc, kpoints, factors):
    """An E(V) sweep: one point per volume factor, at the starting structure
    of the E(V) (base_key), with the given cutoff and grid. Returns its key."""
    key = _sweep_key(state, ecutwfc, kpoints)
    state["eos"][key] = {"ecutwfc": ecutwfc, "kpoints": list(kpoints), "fit": None,
                         "deviation": None}
    for index, factor in enumerate(factors):
        add_calculation(config, state, phase, index, eos_kind(config), ecutwfc, kpoints,
                        factor, base_key(state), key)
    return key


def sweep_calculations(state, key):
    """The points of an E(V) sweep, by volume factor (they may be in two phases)."""
    calcs = [c for c in state["calculations"].values() if c["sweep"] == key]
    return sorted(calcs, key=lambda c: c["volume_factor"])


# ------------------------------------------------------------ start, decide

def start(config, state, phase):
    """Begin a phase: add its calculations (pending) and make it current."""
    state["phase"] = phase
    if phase in ("cutoff", "kpoints"):
        sweep = config.ecutwfc if phase == "cutoff" else config.kpoints
        for index in range(sweep.nstep + 1):
            _add_convergence_point(config, state, phase, index)
    elif phase == "vc-relax":
        add_calculation(config, state, phase, 0, "vc-relax", *current_parameters(state),
                        structure=state["start"])
    elif phase == "relax":
        add_calculation(config, state, phase, 0, "relax", *current_parameters(state),
                        structure=base_key(state))
    elif phase == "eos":
        ecutwfc, kpoints = current_parameters(state)
        key = _add_eos_sweep(config, state, phase, ecutwfc, kpoints, config.volume_factors)
        if state["main"]:
            # back here after the verification raised a value (new generation):
            # keep the round and the raised values, the E(V) is the new main one
            state["main"].update(sweep=key, factors=None, targets=None)
        else:
            state["main"] = {"ecutwfc": ecutwfc, "kpoints": list(kpoints), "sweep": key,
                             "round": 0, "factors": None, "targets": None}
    elif phase == "verify":
        _start_round(config, state)
    elif phase == "final":
        _start_final(config, state)
    log.info("%s: started (%d calculation(s))", phase, len(phase_calculations(state, phase)))


def decide(config, state, phase):
    """Every calculation of the phase has ended well: decide what comes next.
    Returns a message if the run must stop, else None (points were added,
    or the next phase was started, or the run is done)."""
    if phase in ("cutoff", "kpoints"):
        return _decide_convergence(config, state, phase)
    if phase in ("vc-relax", "relax"):
        calc = phase_calculations(state, phase)[0]
        relaxed = _relaxed(config, state, calc)
        state["structures"][phase] = structure_to_dict(relaxed)
        log.info("%s: new starting structure %s, V = %.4f A^3", phase,
                 relaxed.parameters or "(cell vectors)", calc["volume"])
        if phase == "vc-relax":
            moved = _recheck(config, state, "vc-relax", relaxed)
            if moved:
                return None if moved is True else moved
        return _next_phase(config, state, phase)
    if phase == "eos":
        status, message = _fit_or_extend(config, state, state["main"]["sweep"])
        if status != "ok":
            return message
        state["main"]["factors"] = [c["volume_factor"]
                                    for c in sweep_calculations(state, state["main"]["sweep"])]
        moved = _recheck(config, state, "V0", _at_v0(config, state))
        if moved:
            return None if moved is True else moved
        return _next_phase(config, state, phase)
    if phase == "verify":
        return _decide_round(config, state)
    if phase == "final":
        calc = phase_calculations(state, phase)[0]
        state["structures"]["final"] = structure_to_dict(_relaxed(config, state, calc))
        log.info("final: structure at V0 computed")
        return _next_phase(config, state, phase)
    raise ValueError(f"unknown phase {phase!r}")


def _next_phase(config, state, phase):
    phases = phase_list(config)
    position = phases.index(phase)
    if position == len(phases) - 1:
        state["phase"] = "done"
        log.info(done_message(config, state))
    else:
        start(config, state, phases[position + 1])
    return None


# ------------------------------------------------------------------ recheck

def geometry_change(config, state, structure):
    """How much `structure` differs from the start cell of the pass, where the
    convergence sweeps were done: (volume change %, largest change % of the
    k-point spacing along one axis, with the chosen grid). The spacing also
    sees a change of shape (e.g. c/a) at the same volume (kpoints.spacings)."""
    old = build_atoms(get_structure(config, state, state["start"])).cell.array
    new = build_atoms(structure).cell.array
    dv = abs(cell_volume(new) - cell_volume(old)) / cell_volume(old) * 100
    grid = state["chosen"]["kpoints"]
    dk = max(abs(n - o) / o * 100 for n, o in zip(spacings(new, grid), spacings(old, grid)))
    return float(dv), float(dk)


def _at_v0(config, state):
    """The start structure of the E(V) sweep scaled to V0 of the main fit, as a
    Structure (crystal coordinates): the geometry checked after the fit, and
    the start cell of the next pass if it has moved."""
    fit, _ = main_fit(state)
    base = get_structure(config, state, base_key(state))
    atoms = build_atoms(base, fit["v0"] / cell_volume(build_atoms(base).cell.array))
    positions = tuple((s, tuple(x)) for s, x in zip(atoms.get_chemical_symbols(),
                                                    atoms.get_scaled_positions().tolist()))
    return relaxed_structure(base, atoms.cell.array, positions)


def _recheck(config, state, where, structure):
    """Compare `structure` with the start cell (geometry_change). Small change,
    or recheck disabled: False. Larger than the tolerances: True, after making
    `structure` the start cell of a new pass that begins with the cutoff sweep;
    or a stop message if config.recheck.max_passes passes have been done."""
    settings = config.recheck
    if not settings.enabled:
        return False
    dv, dk = geometry_change(config, state, structure)
    if dv <= settings.volume_tol and dk <= settings.spacing_tol:
        log.info("recheck %s: volume %.2f %%, k-spacing %.2f %% from the cell of the "
                 "convergence sweeps: within the tolerances", where, dv, dk)
        return False
    current = state["pass"]
    if current >= settings.max_passes:
        return (f"recheck {where}: the geometry still moves (volume {dv:.2f} %, k-spacing "
                f"{dk:.2f} %) after {current} pass(es) (recheck.max_passes): check the starting "
                "structure, or raise the tolerances")
    new = current + 1
    key = f"start.{new}"
    state["structures"][key] = structure_to_dict(structure)
    state["rechecks"].append(
        {"pass": current, "where": where, "volume_change_percent": dv,
         "spacing_change_percent": dk, "new_pass": new})
    log.info("recheck %s: volume %.2f %%, k-spacing %.2f %% from the cell of the convergence "
             "sweeps (> %g %%, %g %%): pass %d repeats the cutoff and k-point sweeps at the new "
             "cell", where, dv, dk, settings.volume_tol, settings.spacing_tol, new)
    # a new pass: new start cell, nothing chosen or relaxed yet, first generation
    state["pass"], state["start"], state["geometry"] = new, key, 1
    state["chosen"] = {"ecutwfc": None, "kpoints": None}
    state["main"] = None
    for old in ("vc-relax", "relax", "final_start", "final"):
        state["structures"].pop(old, None)
    start(config, state, "cutoff")
    return True


def current_parameters(state):
    """(ecutwfc, kpoints) in use: the converged ones, or those raised by the
    verification (state["main"])."""
    main = state["main"]
    if main:
        return main["ecutwfc"], tuple(main["kpoints"])
    return state["chosen"]["ecutwfc"], tuple(state["chosen"]["kpoints"])


# ------------------------------------------------------- cutoff and k-points

def _add_convergence_point(config, state, phase, index):
    """Point `index` of a convergence sweep: cutoff value(index) at the middle
    grid (as examples/write_test_input.py), or grid(index) at the chosen cutoff."""
    if phase == "cutoff":
        grids = config.kpoints.grids
        ecutwfc, grid = config.ecutwfc.value(index), grids[len(grids) // 2]
    else:
        ecutwfc, grid = state["chosen"]["ecutwfc"], config.kpoints.grid(index)
    add_calculation(config, state, phase, index, "scf", ecutwfc, grid,
                    structure=state["start"])


def _decide_convergence(config, state, phase):
    """The convergence rule (convergence.py) on a finished sweep."""
    calcs = phase_calculations(state, phase)
    sweep = config.ecutwfc if phase == "cutoff" else config.kpoints
    index = converged_index([c["energy"] * 1000 for c in calcs],      # meV/atom
                            [c["pressure"] for c in calcs],
                            config.energy_tol, config.pressure_tol)
    action, value = next_step(index, len(calcs), sweep.nstep + 1, config.max_extra)
    if action == "extend":
        _add_convergence_point(config, state, phase, value)
        log.info("%s: not converged yet, adding point %d", phase, value)
        return None
    if action == "failed":
        return f"{phase}: {value}"
    chosen, last = calcs[value], calcs[-1]
    log.info("%s: %s converged (computed up to %s)", phase, describe(chosen), describe(last))
    if phase == "cutoff":
        state["chosen"]["ecutwfc"] = _with_floor(state, "ecutwfc", chosen["ecutwfc"])
    else:
        state["chosen"]["kpoints"] = _with_floor(state, "kpoints", chosen["kpoints"])
    return _next_phase(config, state, phase)


def _with_floor(state, name, value):
    """The value chosen by a convergence sweep, or the one the verification
    raised it to in an earlier pass (state["floor"]), whichever is higher
    (decision of 2026-12-11). A recheck starts a new pass from the sweeps,
    which choose again at the new cell: without this, a raise of the
    verification would be forgotten and found again, one round later.
    name: "ecutwfc" (a number) or "kpoints" (a grid). Grids are compared by
    their place in the sweep, start + i * step: a raise adds step to every
    number, so both grids are on it and the later one has every number
    larger or equal, and it is a grid of the sweep (its symmetry was checked).
    A pair that is not ordered like this (not expected) keeps the chosen
    grid, with a warning. Used by _decide_convergence."""
    floor = (state["floor"] or {}).get(name)
    if floor is None:
        return value
    if name == "ecutwfc":
        higher = floor > value
    else:
        higher = all(f >= v for f, v in zip(floor, value)) and list(floor) != list(value)
        if not higher and not all(f <= v for f, v in zip(floor, value)):
            log.warning("kpoints: grid %s and the one raised earlier, %s, are not in the "
                        "same sweep: keeping %s", value, floor, value)
            return value
    if not higher:
        return value
    log.info("%s: using %s, the value the verification raised it to in an earlier pass "
             "(the sweep chose %s)", name, floor if name == "kpoints" else f"{floor:g} Ry",
             value if name == "kpoints" else f"{value:g} Ry")
    return list(floor) if name == "kpoints" else floor


# ------------------------------------------------------------------- E(V)

def fit_sweep(state, key):
    """Birch-Murnaghan fit (eos.fit_eos) of a finished E(V) sweep: volume and
    total energy of each point (per cell, as pw.x prints them; for a
    vc-relax-shape the energy of the final scf). Raises eos.EosError."""
    calcs = sweep_calculations(state, key)
    return fit_eos([c["volume"] for c in calcs], [c["energy_total"] for c in calcs]), calcs


def _fit_or_extend(config, state, key):
    """Fit an E(V) sweep whose points have all ended. Returns
      ("ok", None)        fitted, V0 inside: the fit is stored in state["eos"][key];
      ("extend", None)    V0 outside: one more volume added on that side;
      ("stop", message)   the fit failed, or max_extra points already added."""
    try:
        fit, calcs = fit_sweep(state, key)
    except EosError as error:
        return "stop", f"E(V) {key}: {error}"
    if not fit.inside:
        added = len(calcs) - config.eos_points
        if added >= config.max_extra:
            return "stop", (f"E(V) {key}: V0 = {fit.v0:.4f} A^3 is still outside the volumes "
                            f"after {added} added points (max_extra): change volume_range")
        factors = [c["volume_factor"] for c in calcs]
        step = 2 * config.volume_range / (config.eos_points - 1)
        factor = max(factors) + step if fit.v0 > fit.volumes[-1] else min(factors) - step
        if factor <= 0:
            return "stop", f"E(V) {key}: V0 = {fit.v0:.4f} A^3 is far below the sampled volumes"
        add_calculation(config, state, state["phase"], len(calcs), eos_kind(config),
                        calcs[0]["ecutwfc"], calcs[0]["kpoints"], factor, calcs[0]["structure"],
                        key)
        log.info("E(V) %s: V0 = %.4f A^3 outside the volumes, adding V x %.4f",
                 key, fit.v0, factor)
        return "extend", None
    deviation = pressure_deviation(fit, [c["volume"] for c in calcs],
                                   [c["pressure"] for c in calcs])
    state["eos"][key]["fit"] = fit_summary(fit)
    state["eos"][key]["deviation"] = [float(d) for d in deviation]
    log.info("E(V) %s: V0 = %.4f +- %.4f A^3, B0 = %.2f +- %.2f GPa, B0' = %.3f +- %.3f, "
             "rms %.3f meV, |P_pw.x - P_fit| <= %.2f kbar", key, fit.v0, fit.v0_error, fit.b0,
             fit.b0_error, fit.b0_prime, fit.b0_prime_error, fit.rms, np.abs(deviation).max())
    return "ok", None


def fit_summary(fit):
    """The numbers of an eos.EosFit as JSON data (plain float and bool: the
    json module does not know numpy's types)."""
    summary = {k: float(getattr(fit, k)) for k in ("e0", "v0", "b0", "b0_prime", "e0_error",
                                                    "v0_error", "b0_error", "b0_prime_error",
                                                    "rms")}
    summary["inside"] = bool(fit.inside)
    return summary


# ------------------------------------------------------------ verification

def _start_round(config, state):
    """One round of phase C around the current main values (e, k): the E(V)
    sweeps at (e, k), (e + step, k), (e, k + step), at the volume factors of
    the first E(V) sweep. Sweeps already computed (e.g. in an earlier round)
    are reused, not computed again."""
    main = state["main"]
    ecutwfc, kpoints = main["ecutwfc"], tuple(main["kpoints"])
    higher_k = tuple(n + config.kpoints.step for n in kpoints)
    targets = {"main": (ecutwfc, kpoints), "ecutwfc": (ecutwfc + config.ecutwfc.step, kpoints),
               "kpoints": (ecutwfc, higher_k)}
    main["targets"] = {}
    for role, (e, k) in targets.items():
        key = _sweep_key(state, e, k)
        if key not in state["eos"]:
            _add_eos_sweep(config, state, "verify", e, k, main["factors"])
        main["targets"][role] = key
    main["sweep"] = main["targets"]["main"]


def compare_fits(reference, other, name, tol):
    """Compare one quantity (name: "v0" or "b0") of two E(V) fits (dicts of
    fit_summary) with a tolerance in percent, taking the noise of the fits
    into account (decision of 2026-12-11, PLAN.md, phase C).

        d = 100 |q_other - q_ref| / q_ref                  the difference, %
        s = 100 sqrt(err_ref^2 + err_other^2) / q_ref      its standard error, %

    err: the standard errors of the fits (covariance of curve_fit, eos.fit_eos).
    The squares add because the two fits are independent: different cutoff or
    grid, so their noise (scf convergence, a vc-relax-shape stopped at
    press_conv_thr) is not the same. Verdict:
        "ok"     d < tol
        "raise"  d >= tol and d > 2 s: a real difference, raise the parameter
        "noise"  d >= tol and d <= 2 s: the difference may be all noise (then
                 2 s >= tol too): raising cannot be judged, stop
    resolved: 2 s < tol, i.e. the fits can tell a difference of size tol
    from zero (an "ok" that is not resolved is accepted with a warning).
    Returns {"percent": d, "sigma_percent": s, "verdict": ..., "resolved": ...}.
    Used by _decide_round."""
    q = reference[name]
    percent = abs(other[name] - q) / q * 100
    sigma = float(np.hypot(reference[f"{name}_error"], other[f"{name}_error"]) / q * 100)
    if percent < tol:
        verdict = "ok"
    elif percent > 2 * sigma:
        verdict = "raise"
    else:
        verdict = "noise"
    return {"percent": float(percent), "sigma_percent": sigma, "verdict": verdict,
            "resolved": bool(2 * sigma < tol)}


def _decide_round(config, state):
    """All sweeps of the round have ended: fit them (adding points if needed),
    then compare V0 and B0 with those of the main sweep (compare_fits, with
    the noise of the fits). Passed: next phase. A difference within the noise
    (verdict "noise"): a stop message, raising would not help.
    Failed: raise the failing value(s) in state["main"]; with vc_relax / relax
    go back to that phase (new generation), else start the next round here.
    Too many rounds: a stop message."""
    main, settings = state["main"], config.verification
    for key in main["targets"].values():
        if state["eos"][key]["fit"] is None:
            status, message = _fit_or_extend(config, state, key)
            if status == "stop":
                return message
            if status == "extend":
                return None                      # wait for the added point
    reference = state["eos"][main["targets"]["main"]]["fit"]
    result = {"round": main["round"], "main": main["targets"]["main"]}
    failed, noisy = [], []
    for role in ("ecutwfc", "kpoints"):
        other = state["eos"][main["targets"][role]]["fit"]
        checks = {name: compare_fits(reference, other, name, tol)
                  for name, tol in (("v0", settings.volume_tol), ("b0", settings.bulk_tol))}
        verdicts = {c["verdict"] for c in checks.values()}
        verdict = "noise" if "noise" in verdicts else "raise" if "raise" in verdicts else "ok"
        resolved = all(c["resolved"] for c in checks.values())
        result[role] = {"sweep": main["targets"][role],
                        "dV0_percent": checks["v0"]["percent"],
                        "dB0_percent": checks["b0"]["percent"],
                        "sigma_V0_percent": checks["v0"]["sigma_percent"],
                        "sigma_B0_percent": checks["b0"]["sigma_percent"],
                        "passed": verdict == "ok", "verdict": verdict, "resolved": resolved}
        log.info("verify %s: %s vs %s: dV0 = %.4f +- %.4f %%, dB0 = %.3f +- %.3f %% -> %s",
                 role, main["targets"][role], main["targets"]["main"],
                 checks["v0"]["percent"], checks["v0"]["sigma_percent"],
                 checks["b0"]["percent"], checks["b0"]["sigma_percent"],
                 {"ok": "ok", "raise": "NOT converged",
                  "noise": "NOT resolved (within the noise of the fits)"}[verdict])
        if verdict == "ok" and not resolved:
            log.warning("verify %s: accepted, but twice the noise of the fits is larger than "
                        "a tolerance: the agreement is not resolved at that level", role)
        if verdict == "raise":
            failed.append(role)
        if verdict == "noise":
            noisy.append(role)
    state["verification"].append(result)
    if noisy:
        # raising a value would not help: the difference may be all noise
        details = "; ".join(
            f"{role}: dV0 = {result[role]['dV0_percent']:.4f} +- "
            f"{result[role]['sigma_V0_percent']:.4f} %, dB0 = {result[role]['dB0_percent']:.3f}"
            f" +- {result[role]['sigma_B0_percent']:.3f} %" for role in noisy)
        return (f"verify: the differences are within the noise of the E(V) fits ({details}; "
                f"tolerances {settings.volume_tol:g} % and {settings.bulk_tol:g} %), so "
                "raising the cutoff or the grid cannot be judged. Reduce the noise (conv_thr; "
                "press_conv_thr with vc_relax; more E(V) points with eos.n_points), or widen "
                "verification.volume_tol / bulk_tol; then XBulk run")
    if not failed:
        return _next_phase(config, state, "verify")
    main["round"] += 1
    if main["round"] >= settings.max_rounds:
        return (f"verify: not converged after {settings.max_rounds} round(s) "
                f"({', '.join(failed)} still change V0 or B0 too much): raise the sweeps, or "
                "the tolerances in the verification section")
    if "ecutwfc" in failed:
        main["ecutwfc"] += config.ecutwfc.step
    if "kpoints" in failed:
        main["kpoints"] = [n + config.kpoints.step for n in main["kpoints"]]
    log.info("verify: raising %s; new main values %s Ry, %s", " and ".join(failed),
             f"{main['ecutwfc']:g}", "x".join(str(n) for n in main["kpoints"]))
    # the raised values are the least that may be used from now on, also in a
    # later pass (a recheck repeats the sweeps, which would choose again):
    # _decide_convergence keeps them
    state["floor"] = {"ecutwfc": main["ecutwfc"], "kpoints": list(main["kpoints"])}
    relaxing = [p for p in ("vc-relax", "relax") if p in phase_list(config)]
    if relaxing:
        # the relaxed structure was found with the old values: a new generation
        # repeats the vc-relax / relax with the raised ones (from the start cell
        # of the pass), then the E(V) and this check
        state["geometry"] += 1
        for old in relaxing:
            state["structures"].pop(old, None)
        log.info("verify: %s again with the raised values (generation %d)",
                 " and ".join(relaxing), state["geometry"])
        start(config, state, relaxing[0])
        return None
    _start_round(config, state)
    return None


# ------------------------------------------------------- final calculation

def main_fit(state):
    """The accepted E(V) fit (dict of fit_summary) and the points of its sweep."""
    key = state["main"]["sweep"]
    return state["eos"][key]["fit"], sweep_calculations(state, key)


def _start_final(config, state):
    """One calculation at V0 with the accepted cutoff and grid (option "B"):
    - vc_relax: vc-relax-shape (volume fixed at V0, shape and atoms
      free), starting from the cell interpolated from the relaxed cells of the
      E(V) points (eos.shape_at_volume), with the positions of the point
      nearest to V0. Its result gives the lattice parameters at V0;
    - only relax: relax of the starting structure scaled to V0."""
    fit, calcs = main_fit(state)
    ecutwfc, kpoints = current_parameters(state)
    base = get_structure(config, state, base_key(state))
    if config.vc_relax:
        cell = shape_at_volume(base.bravais, [np.array(c["cell"]) for c in calcs], fit["v0"])
        nearest = min(calcs, key=lambda c: abs(c["volume"] - fit["v0"]))
        positions = tuple((label, tuple(x)) for label, x in nearest["positions"])
        state["structures"]["final_start"] = structure_to_dict(
            relaxed_structure(base, cell, positions))
        add_calculation(config, state, "final", 0, "vc-relax-shape", ecutwfc, kpoints,
                        structure="final_start")
    else:
        factor = fit["v0"] / cell_volume(build_atoms(base).cell.array)
        add_calculation(config, state, "final", 0, "relax", ecutwfc, kpoints, factor,
                        base_key(state))


# ------------------------------------------------------------------ summary

def final_parameters(config, state):
    """Lattice parameters at V0 (Angstrom, degrees), or the cell vectors:
    from the final calculation if there is one, else the starting ones scaled
    to V0 (scf E(V): the shape does not change). Also the interpolated ones
    ("A") when a final vc-relax-shape was run, as a cross-check.
    Returns {"parameters": ..., "interpolated": ... or None, "source": ...}."""
    fit, _ = main_fit(state)
    if "final" in state["structures"]:
        final = structure_from_dict(state["structures"]["final"])
        start = state["structures"].get("final_start")
        interpolated = structure_from_dict(start) if start else None
        return {"parameters": final.parameters or final.cell_vectors,
                "interpolated": (interpolated.parameters or interpolated.cell_vectors)
                if interpolated else None,
                "source": "final calculation at V0"}
    base = get_structure(config, state, base_key(state))
    v_base = cell_volume(build_atoms(base).cell.array)
    if base.bravais is not None:
        parameters = scaled_parameters(base.parameters, v_base, fit["v0"])
    else:
        s = (fit["v0"] / v_base) ** (1 / 3)
        parameters = tuple(tuple(x * s for x in v) for v in base.cell_vectors)
    return {"parameters": parameters, "interpolated": None,
            "source": "starting structure scaled to V0"}


def done_message(config, state):
    """One-line result of a finished run."""
    fit, _ = main_fit(state)
    ecutwfc, kpoints = current_parameters(state)
    atoms = len(config.structure.positions)
    result = final_parameters(config, state)
    if isinstance(result["parameters"], dict):
        cell = ", ".join(f"{k} = {v:.3f} deg" if k in ANGLES else
                         f"{k} = {v:.4f} A ({v / Bohr:.4f} bohr)"
                         for k, v in result["parameters"].items())
    else:
        cell = "cell vectors in results"
    return (f"done: ecutwfc = {ecutwfc:g} Ry, k-points = {'x'.join(str(n) for n in kpoints)}; "
            f"V0 = {fit['v0'] / atoms:.4f} A^3/atom, B0 = {fit['b0']:.1f} +- {fit['b0_error']:.1f} "
            f"GPa, B0' = {fit['b0_prime']:.2f} +- {fit['b0_prime_error']:.2f}; {cell}")
