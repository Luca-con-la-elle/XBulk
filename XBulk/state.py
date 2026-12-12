"""The memory of a run: <run folder>/state.json, its schema, and error.json.

Everything XBulk has computed and decided about a run lives in state.json,
never only in memory (PLAN.md, section 1): a command or the daemon reads it,
changes it under the lock of the run (lock.Lock) and writes it back
atomically (save_state).

The schema is written below as TypedDicts. A TypedDict is only a description
for the reader (and for type checkers): at run time the state is a plain dict,
read and written with json, so state["phase"] works as before. Every key
listed is always present (new_state and new_calculation write them all); the
few written only at some moments are in the "total=False" classes.

No old state is read: load_state refuses a state.json of another
STATE_VERSION (XBulk has never run a real calculation before version 4, so
there is nothing to convert; decision of 2026-12-11). A run started by an
older XBulk needs a new prefix.

Used by orchestrator.py (advance, stop), phases.py (add_calculation,
new_calculation), status.py, runs.py (resolve, register), results.py,
daemon.py (cycle) and cli.py.
"""

import json
import os
import subprocess
from pathlib import Path

import ase
from typing import TypedDict

from .lock import now, who
from .validate import ConfigError

STATE_FILE = "state.json"
ERROR_FILE = "error.json"     # the last failure of an advance of the daemon
STATE_VERSION = 4


# ------------------------------------------------------------------ schema

# One pw.x calculation, state["calculations"]["<key>"] (phases.add_calculation;
# key "<phase>/<name>", "p<n>/<phase>/<name>" from pass 2). Written with the
# call syntax of TypedDict because one key, "pass", is a Python keyword.
Calculation = TypedDict("Calculation", {
    "phase": str,  # cutoff, kpoints, vc-relax, relax, eos, verify, final
    "index": int,  # place in its sweep (0, 1, ...)
    "name": str,  # qe_input.calculation_name: file names and pw.x prefix
    "kind": str,  # scf, relax, vc-relax, vc-relax-shape (qe_input.CALCULATIONS)
    "ecutwfc": float,  # Ry
    "kpoints": list,  # [n1, n2, n3]
    "volume_factor": float,  # V / V of its structure (E(V) points), else 1
    "structure": str | None,  # key of state["structures"], None = the YAML's
    "sweep": str | None,  # key of state["eos"] for E(V) points, else None
    "status": str,  # pending, submitted, done, failed
    "restarts": int,  # restarts after max_seconds (orchestrator._collect)
    "retries": int,  # runs again after a failure of the cluster (orchestrator._retry)
    "retry_log": list,  # why each retry was made: ["<date>: <problems>", ...]
    "job": str | None,  # "<array id>_<task>" while submitted
    "problems": list,  # why it failed (texts)
    "exit_code": int | None,  # pw.x's exit code, from its marker <name>.end
    "pass": int,  # the pass it belongs to (phases, "Passes")
    "generation": int,  # the generation of the geometry (phases, "Generations")
    "signature": str,  # sha1 of its pw.x input (phases.signature)
    "reused": str | None,  # key of the calculation whose result was copied
    # results (orchestrator._collect), None until it is done
    "energy": float | None,  # eV/atom
    "energy_total": float | None,  # eV per cell
    "pressure": float | None,  # kbar
    "volume": float | None,  # Angstrom^3 per cell
    "cell": list | None,  # final cell (rows, Angstrom)
    "positions": list | None,  # final positions [[label, [x, y, z]], ...], crystal
})


class _CalculationMoment(TypedDict, total=False):
    """Keys a calculation has only for a moment."""
    retry_output: bool          # rename the old .pwo before running again (orchestrator._submit)
    unseen_since: float         # time.time() when the task was first found ended without
                                # its marker (orchestrator._step: MARKER_GRACE)


class EosSweep(TypedDict):
    """One E(V) sweep, state["eos"]["<key>"] (phases._add_eos_sweep)."""
    ecutwfc: float
    kpoints: list
    fit: dict | None            # phases.fit_summary of eos.fit_eos, once fitted
    deviation: list | None      # P_pw.x - P_fit at each point (kbar)


class Main(TypedDict):
    """The E(V) in use, state["main"] (phases.start, phase eos; phases._decide_round)."""
    ecutwfc: float              # the cutoff in use (raised by the verification)
    kpoints: list               # the grid in use
    sweep: str                  # key of the main E(V) sweep
    round: int                  # rounds of the verification done
    factors: list | None        # volume factors of the main sweep, once fitted
    targets: dict | None        # {"main", "ecutwfc", "kpoints": sweep key} of a round


class Job(TypedDict):
    """One submitted job array, an entry of state["jobs"] (orchestrator._submit)."""
    id: str                     # SLURM id, or "lost<n>" (orchestrator._recover)
    phase: str
    tasks: int
    script: str
    submitted: str              # date
    job_name: str               # <prefix>_<tag>_<nnn>_<phase> (orchestrator.run_tag):
                                # squeue shows it, _recover finds it


class Submitting(TypedDict):
    """A submission whose id is not saved yet, state["submitting"]
    (orchestrator._submit, _recover)."""
    number: int
    job_name: str
    phase: str
    script: str
    keys: list                  # keys of its calculations, in task order
    time: str


# The whole state.json (new_state); call syntax for the key "pass".
RunState = TypedDict("RunState", {
    "version": int,  # STATE_VERSION
    "prefix": str,
    "yaml": str,  # the user's YAML
    "source_dir": str,  # its folder: relative paths of input.yaml start here
    "pseudos": dict,  # {element: {"file", "sha256"}} when the run started
    "fingerprint": str,  # config._fingerprint: the physics of the YAML
    "created": str,
    "phase": str | None,  # the current phase, or "done"
    "stop_reason": str | None,  # why the run stopped, None while it goes on
    "chosen": dict,  # {"ecutwfc", "kpoints"} chosen by the sweeps of this pass
    "jobs": list,  # [Job]
    "calculations": dict,  # {key: Calculation}
    "structures": dict,  # {"vc-relax" | "relax" | "final_start" | "final" | "start.<n>":
    #  phases.structure_to_dict}
    "eos": dict,  # {sweep key: EosSweep}
    "main": Main | None,
    "verification": list,  # one entry per round of phase C (phases._decide_round)
    "pass": int,  # the current pass (phases, "Passes")
    "start": str | None,  # start cell of this pass: a key of structures, None = the YAML's
    "rechecks": list,  # one entry per recheck (phases._recheck)
    "geometry": int,  # the current generation
    "floor": dict | None,  # values raised by the verification (phases._with_floor)
    "code": dict,  # {"xbulk", "ase"}: versions the run started with (code_version)
    "scratch_folder": str,  # parent of pw.x's outdirs (orchestrator.scratch_root)
})


class _RunMoment(TypedDict, total=False):
    """Keys the state has only at some moments."""
    submitting: Submitting      # orchestrator._submit, until the job id is saved
    results_error: str          # results.json / plots could not be written (orchestrator._results)


# ------------------------------------------------------------- new entries

def code_version():
    """{"xbulk": git describe of the XBulk folder (commit, "-dirty" with
    uncommitted changes) or None outside git, "ase": ASE's version}: the code
    a run started with, kept in state.json and results.json, and named by
    phases.changed_inputs when the code has changed. Used by new_state."""
    try:
        result = subprocess.run(["git", "describe", "--always", "--dirty", "--abbrev=10"],
                                cwd=Path(__file__).parent, capture_output=True, text=True,
                                timeout=10)
        xbulk = result.stdout.strip() if result.returncode == 0 else None
    except (OSError, subprocess.TimeoutExpired):
        xbulk = None
    return {"xbulk": xbulk or None, "ase": ase.__version__}


def new_state(config):
    """The state of a new run (its first phase is added by phases.start).
    yaml, source_dir: the user's YAML and its folder, from which the relative
    paths of the copy input.yaml start (runs.resolve). pseudos: file and
    sha256 of each pseudopotential, to say which one changed
    (orchestrator._changed_pseudos). Used by orchestrator.advance."""
    return {"version": STATE_VERSION, "prefix": config.prefix, "yaml": str(config.source),
            "source_dir": str(Path(config.source).parent),
            "pseudos": {el: {"file": config.pseudos[el], "sha256": sha}
                        for el, sha in config.pseudo_hashes.items()},
            "fingerprint": config.fingerprint, "created": now(), "phase": None,
            "stop_reason": None, "chosen": {"ecutwfc": None, "kpoints": None},
            "jobs": [], "calculations": {}, "structures": {}, "eos": {}, "main": None,
            "verification": [], "pass": 1, "start": None, "rechecks": [], "geometry": 1,
            # values raised by the verification: the least the sweeps may choose,
            # also in a later pass (phases._with_floor)
            "floor": None, "code": code_version(),
            # resolved now: the default comes from $SCRATCH, which the daemon's
            # environment may not have (orchestrator.scratch_root)
            "scratch_folder": str(config.scratch_folder)}


def new_calculation(*, phase, index, name, kind, ecutwfc, kpoints, volume_factor, structure,
                    sweep, run_pass, generation, signature):
    """A pending Calculation with every key (results None). Used by
    phases.add_calculation."""
    return {"phase": phase, "index": index, "name": name, "kind": kind, "ecutwfc": ecutwfc,
            "kpoints": list(kpoints), "volume_factor": volume_factor, "structure": structure,
            "sweep": sweep, "status": "pending", "restarts": 0, "retries": 0, "retry_log": [],
            "job": None, "problems": [],
            "exit_code": None, "pass": run_pass, "generation": generation,
            "signature": signature, "reused": None, "energy": None, "energy_total": None,
            "pressure": None, "volume": None, "cell": None, "positions": None}


# ------------------------------------------------------------- read, write

def load_state(folder):
    """The state of the run in this folder, or None if there is none yet.
    Raises ConfigError for a state.json of another STATE_VERSION, and
    ValueError (json) for a file that is not JSON."""
    path = Path(folder) / STATE_FILE
    if not path.exists():
        return None
    state = json.loads(path.read_text())
    if state.get("version") != STATE_VERSION:
        raise ConfigError(f"{path} was written by another version of XBulk (state version "
                          f"{state.get('version')}, this one reads {STATE_VERSION}): start the "
                          "run again with a new prefix")
    return state


def save_state(folder, state):
    """Write state.json atomically: first a temporary file, then os.replace,
    which swaps it in one step. A crash while writing cannot leave half a file."""
    path = Path(folder) / STATE_FILE
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(state, indent=1))
    os.replace(temporary, path)


# ------------------------------------------------------------------ errors

def record_error(folder, message):
    """Write <run>/error.json: when, who, what. Called by daemon.cycle when
    an advance of the daemon fails: nobody is watching that process, so the
    failure must be visible in "XBulk status". A file of its own, written
    atomically without the lock: the failure may be that the lock could not
    be taken. The next advance that succeeds removes it (orchestrator.advance)."""
    path = Path(folder) / ERROR_FILE
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps({"when": now(), "who": who(), "message": message}, indent=1))
    os.replace(temporary, path)


def read_error(folder):
    """The content of error.json, or None. Used by status.status_text,
    status.run_summary and daemon.cycle."""
    path = Path(folder) / ERROR_FILE
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None
