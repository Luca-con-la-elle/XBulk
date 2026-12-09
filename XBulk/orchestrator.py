"""Run the sequence of calculations on SLURM: state, phases, decisions.

This round covers the two convergence phases (PLAN.md, section 2):
    cutoff   scf at the starting cell, middle grid of the k-point sweep, one
             calculation per cutoff; then the convergence rule chooses one
    kpoints  scf at the chosen cutoff, one calculation per grid; then the rule
After them the run is "done" (the E(V) phase comes with eos.py, planned).

How the run moves forward (PLAN.md, section 1): each phase is one SLURM job
array (slurm.job_script). Each task, after pw.x, writes <name>.end and runs
"XBulk advance", i.e. advance(..., from_job=True). Only when every task of
the phase has its marker does advance do something: read the outputs,
restart the runs stopped by max_seconds, apply the convergence rule (add a
point, or choose and start the next phase), submit. "XBulk run" calls the
same function by hand (from_job=False): it starts a run, resumes a stopped
one, and asks SLURM about tasks that died without a marker.

Files of a run, in config.run_folder (<run_dir>/<prefix>/):
    state.json          everything decided so far (written atomically)
    xbulk.log           what every command did (cli.py sets up the logging)
    1_cutoff/, 2_kpoints/   <name>.pwi, .pwo, .end (and .pwo.1, ... of restarts)
    jobs/               job scripts and SLURM logs
    lock/               exists while someone works on the run
pw.x's own files (outdir) go to config.scratch_folder/<phase folder>.

Used by cli.py (advance, stop, status_text, run_summary, register,
registered_runs). Calls slurm.py, convergence.py, qe_input.py, parser.py.
"""

import getpass
import json
import logging
import os
import shutil
import socket
import subprocess
import time
from datetime import datetime
from pathlib import Path

from .config import ConfigError
from .convergence import converged_index, next_step
from .kpoints import check_sweep
from .parser import read_output
from .qe_input import calculation_name, pw_input
from .slurm import cancel_jobs, is_finished, job_script, job_states, submit_job
from .structure import build_atoms

# Messages go to the logger "XBulk"; cli.setup_logging sends them to xbulk.log
log = logging.getLogger("XBulk")

PHASES = ("cutoff", "kpoints")                       # in order; then "done"
FOLDERS = {"cutoff": "1_cutoff", "kpoints": "2_kpoints"}
STATE_FILE = "state.json"
LOG_FILE = "xbulk.log"
STATE_VERSION = 1

# Lock: how long to wait for another XBulk working on the same run, and after
# how long a lock is considered left behind by a process that died (an
# advance takes seconds; writing the inputs of a big sweep, less than a minute)
LOCK_WAIT = 300          # s
LOCK_STALE = 900         # s


class BusyError(RuntimeError):
    """Another XBulk kept the run locked for longer than LOCK_WAIT."""


# ------------------------------------------------------------------- helpers

def now():
    """Date and time as text, for the state file."""
    return datetime.now().isoformat(timespec="seconds")


def who():
    """Who is acting, for the log: the SLURM task, or user@host on the login node."""
    task = os.environ.get("SLURM_ARRAY_TASK_ID")
    if task is not None:
        return f"job {os.environ.get('SLURM_ARRAY_JOB_ID', '?')}_{task}"
    return f"{getpass.getuser()}@{socket.gethostname()}"


def phase_dir(config, phase):
    """Folder of the inputs and outputs of a phase, e.g. <run>/1_cutoff."""
    return config.run_folder / FOLDERS[phase]


def scratch_dir(config, phase):
    """pw.x's outdir for the calculations of a phase."""
    return config.scratch_folder / FOLDERS[phase]


class Lock:
    """Exclusive access to a run folder, as a "with" block.

    The lock is a folder: os.mkdir either creates it or fails if it exists, in
    one step, also on network file systems (GPFS, Lustre) where file locks
    (flock) are not always available. Whoever finds it taken WAITS (polling
    every second): giving up could leave a phase where every task has ended
    but none has moved the run forward. A lock older than `stale` seconds was
    left by a process that died, and is removed.
    """

    def __init__(self, folder, wait=LOCK_WAIT, stale=LOCK_STALE, sleep=time.sleep):
        self.path = Path(folder) / "lock"
        self.wait, self.stale, self.sleep = wait, stale, sleep

    def __enter__(self):
        waited = 0
        while True:
            try:
                self.path.mkdir()
                (self.path / "owner").write_text(f"{who()} {now()}\n")
                return self
            except FileExistsError:
                pass
            try:
                age = time.time() - self.path.stat().st_mtime
            except FileNotFoundError:        # released in the meantime: try again
                continue
            if age > self.stale:
                log.warning("removing a lock left %.0f s ago by a process that died", age)
                shutil.rmtree(self.path, ignore_errors=True)
                continue
            if waited >= self.wait:
                raise BusyError(f"{self.path} is held by another XBulk since {age:.0f} s; "
                                f"if no XBulk is running, remove that folder")
            self.sleep(1)
            waited += 1

    def __exit__(self, *exc):
        shutil.rmtree(self.path, ignore_errors=True)


# --------------------------------------------------------------------- state

def load_state(folder):
    """The state of the run in this folder, or None if there is none yet."""
    path = Path(folder) / STATE_FILE
    if not path.exists():
        return None
    return json.loads(path.read_text())


def save_state(folder, state):
    """Write state.json atomically: first a temporary file, then os.replace,
    which swaps it in one step. A crash while writing cannot leave half a file."""
    path = Path(folder) / STATE_FILE
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(state, indent=1))
    os.replace(temporary, path)


def _new_state(config):
    return {"version": STATE_VERSION, "prefix": config.prefix, "yaml": str(config.source),
            "fingerprint": config.fingerprint, "created": now(), "phase": PHASES[0],
            "stop_reason": None, "chosen": {"ecutwfc": None, "kpoints": None},
            "jobs": [], "calculations": {}}


def phase_calculations(state, phase):
    """The calculations of a phase, in sweep order (index 0, 1, ...)."""
    calcs = [c for c in state["calculations"].values() if c["phase"] == phase]
    return sorted(calcs, key=lambda c: c["index"])


def _add_point(config, state, phase, index):
    """Add point number `index` of a sweep, to be submitted. Its values:
    cutoff: CutoffSweep.value(index) at the middle grid of the k-point sweep
    (as in examples/write_test_input.py); kpoints: KpointSweep.grid(index) at
    the chosen cutoff."""
    if phase == "cutoff":
        grids = config.kpoints.grids
        ecutwfc, grid = config.ecutwfc.value(index), grids[len(grids) // 2]
    else:
        ecutwfc, grid = state["chosen"]["ecutwfc"], config.kpoints.grid(index)
    name = calculation_name(config, "scf", ecutwfc, grid)
    state["calculations"][f"{phase}/{name}"] = {
        "phase": phase, "index": index, "name": name, "kind": "scf",
        "ecutwfc": ecutwfc, "kpoints": list(grid), "status": "pending", "restarts": 0,
        "job": None, "energy": None, "pressure": None, "problems": []}


def _start_phase(config, state, phase):
    """Make the calculations of the initial sweep of a phase (nstep + 1)."""
    state["phase"] = phase
    sweep = config.ecutwfc if phase == "cutoff" else config.kpoints
    for index in range(sweep.nstep + 1):
        _add_point(config, state, phase, index)


def describe(calc):
    """'50 Ry' or '8x8x8': the value that changes along the sweep."""
    if calc["phase"] == "cutoff":
        return f"{calc['ecutwfc']:g} Ry"
    return "x".join(str(n) for n in calc["kpoints"])


# ------------------------------------------------------------- the main step

def advance(config, *, from_job=False, dry_run=False, run=subprocess.run, lock_wait=LOCK_WAIT):
    """Move the run forward as far as possible now, and return a one-line summary.

    config:   from config.load_config
    from_job: True when called by a task at the end of its job ("XBulk advance"):
              then it does nothing until every task of the phase has its
              marker, and never resumes a stopped run.
    dry_run:  only for a new run: write the inputs and the job script of the
              first phase, submit nothing, save no state.
    run:      subprocess.run, or a fake SLURM in the tests.
    Raises ConfigError (YAML changed, cluster section incomplete, bad k-point
    grid), slurm.SlurmError, BusyError. Used by cli.py (run, advance).
    """
    folder = config.run_folder
    folder.mkdir(parents=True, exist_ok=True)
    with Lock(folder, wait=lock_wait):
        state = load_state(folder)
        if state is None:
            if from_job:
                return "no run in this folder"
            # every grid of the sweep, before anything runs (kpoints.check_sweep)
            check_sweep(build_atoms(config.structure).cell.array, config.kpoints)
            state = _new_state(config)
            _start_phase(config, state, PHASES[0])
            log.info("new run %s in %s", config.prefix, folder)
            if dry_run:
                return _submit(config, state, phase_calculations(state, PHASES[0]), run,
                               dry_run=True)
        elif dry_run:
            return "--dry-run only works for a new run (this one has already started)"
        elif state["fingerprint"] != config.fingerprint:
            raise ConfigError(
                f"{config.source.name} has changed since this run started ({state['created']}): "
                "results with different settings must not be mixed. Undo the change, or set a "
                "new prefix for a new run. (cluster, run_dir, scratch_dir, max_restarts, "
                "keep_tmp and max_extra may change.)")

        if state["stop_reason"]:
            if from_job:
                return f"stopped: {state['stop_reason']}"
            _resume(state)

        message = _step(config, state, from_job, run)
        save_state(folder, state)
        return message


def _resume(state):
    """"XBulk run" on a stopped run: failed calculations of the current phase
    run again from scratch (the old output is kept as <name>.pwo.failed), and
    the rule is applied again (e.g. after max_extra was raised in the YAML)."""
    log.info("resuming after stop: %s", state["stop_reason"])
    state["stop_reason"] = None
    for calc in phase_calculations(state, state["phase"]):
        if calc["status"] == "failed":
            calc.update(status="pending", restarts=0, problems=[], job=None)
            calc["retry_output"] = True


def _step(config, state, from_job, run):
    """One pass: collect ended calculations, decide, submit. Returns the summary."""
    phase = state["phase"]
    if phase == "done":
        return _done_message(state)
    calcs = phase_calculations(state, phase)

    # 1. Have all submitted calculations ended?
    submitted = [c for c in calcs if c["status"] == "submitted"]
    if submitted:
        ended = [c for c in submitted if _marker(config, c).exists()]
        if len(ended) < len(submitted):
            if from_job:
                return f"{phase}: {len(submitted) - len(ended)} task(s) still running"
            # By hand: ask SLURM. A task that SLURM gives as finished but has
            # no marker died (walltime, node failure): collect it as it is.
            states = job_states(sorted({c["job"].split("_")[0] for c in submitted}), run)
            active = [c for c in submitted if c not in ended
                      and not is_finished(states.get(c["job"], "PENDING"))]
            if active:
                return f"{phase}: {len(active)} calculation(s) still queued or running"
        _collect(config, state, submitted)

    # 2. A failed calculation stops the run: the user must look at it
    failed = [c for c in calcs if c["status"] == "failed"]
    if failed:
        names = ", ".join(f"{describe(c)} ({'; '.join(c['problems'])})" for c in failed)
        return _stop(state, f"{phase}: failed: {names}. Fix the cause, then XBulk run "
                            "to run them again")

    # 3. Everything of the phase is done: apply the convergence rule
    if not [c for c in calcs if c["status"] in ("pending", "submitted")]:
        message = _decide(config, state, phase)
        if message:
            return message
        phase = state["phase"]
        if phase == "done":
            return _done_message(state)

    # 4. Submit what is waiting (restarts, added points, a new phase)
    pending = [c for c in phase_calculations(state, phase) if c["status"] == "pending"]
    if pending:
        # saved first: if sbatch fails, what was collected above is not lost
        save_state(config.run_folder, state)
        return _submit(config, state, pending, run)
    return f"{phase}: waiting"


def _marker(config, calc):
    return phase_dir(config, calc["phase"]) / f"{calc['name']}.end"


def _collect(config, state, calcs):
    """Read the outputs of ended calculations and set their status."""
    for calc in calcs:
        folder = phase_dir(config, calc["phase"])
        output = folder / f"{calc['name']}.pwo"
        _marker(config, calc).unlink(missing_ok=True)
        if not output.exists():
            calc.update(status="failed", problems=["no output: the task ended before pw.x "
                                                   "started (see the SLURM log in jobs/)"])
            log.error("%s %s: no output", calc["phase"], describe(calc))
            continue
        out = read_output(output, calc["kind"])
        if out.ok:
            calc.update(status="done", energy=out.energy_per_atom, pressure=out.pressure,
                        problems=[])
            log.info("%s %s: done, E = %.6f eV/atom, P = %.2f kbar", calc["phase"],
                     describe(calc), out.energy_per_atom, out.pressure)
            if not config.keep_tmp:
                _clean_scratch(config, calc)
        elif out.time_limit and calc["restarts"] < config.max_restarts:
            calc["restarts"] += 1
            # keep the stopped part: <name>.pwo.1, .2, ... (the parser must not
            # see the "Maximum CPU time exceeded" of an earlier part)
            output.rename(folder / f"{calc['name']}.pwo.{calc['restarts']}")
            calc.update(status="pending", problems=[])
            log.info("%s %s: stopped by max_seconds, restart %d/%d", calc["phase"],
                     describe(calc), calc["restarts"], config.max_restarts)
        else:
            problems = list(out.problems)
            if out.time_limit:
                problems.append(f"max_restarts ({config.max_restarts}) reached")
            calc.update(status="failed", problems=problems)
            log.error("%s %s: failed: %s", calc["phase"], describe(calc), "; ".join(problems))


def _clean_scratch(config, calc):
    """Remove pw.x's files of a good run (<prefix>.save/, wavefunctions, ...)."""
    for path in scratch_dir(config, calc["phase"]).glob(f"{calc['name']}.*"):
        if path.is_dir():
            shutil.rmtree(path, ignore_errors=True)
        else:
            path.unlink(missing_ok=True)


def _decide(config, state, phase):
    """Apply the convergence rule to a finished sweep (convergence.py).
    Returns a message if the run stops, else None (a point was added or the
    next phase was started)."""
    calcs = phase_calculations(state, phase)
    sweep = config.ecutwfc if phase == "cutoff" else config.kpoints
    index = converged_index([c["energy"] * 1000 for c in calcs],      # meV/atom
                            [c["pressure"] for c in calcs],
                            config.energy_tol, config.pressure_tol)
    action, value = next_step(index, len(calcs), sweep.nstep + 1, config.max_extra)
    if action == "extend":
        _add_point(config, state, phase, value)
        log.info("%s: not converged yet, adding point %d", phase, value)
        return None
    if action == "failed":
        return _stop(state, f"{phase}: {value}")
    chosen = calcs[value]
    if phase == "cutoff":
        state["chosen"]["ecutwfc"] = chosen["ecutwfc"]
        log.info("cutoff: %s converged (computed up to %s)", describe(chosen),
                 describe(calcs[-1]))
        _start_phase(config, state, "kpoints")
    else:
        state["chosen"]["kpoints"] = chosen["kpoints"]
        log.info("kpoints: %s converged (computed up to %s)", describe(chosen),
                 describe(calcs[-1]))
        state["phase"] = "done"
    return None


def _stop(state, reason):
    state["stop_reason"] = reason
    log.error("run stopped: %s", reason)
    return f"stopped: {reason}"


def _done_message(state):
    k = "x".join(str(n) for n in state["chosen"]["kpoints"])
    return (f"done: ecutwfc = {state['chosen']['ecutwfc']:g} Ry, k-points = {k} "
            "(the E(V) phase is not implemented yet)")


def _submit(config, state, calcs, run, dry_run=False):
    """Write the inputs and the job script of these calculations (one phase)
    and submit them as one job array."""
    missing = config.cluster.missing_for_submit()
    if missing and not dry_run:
        raise ConfigError(f"cannot submit: give {', '.join(missing)} in the YAML")
    phase = calcs[0]["phase"]
    workdir, outdir, jobs = phase_dir(config, phase), scratch_dir(config, phase), \
        config.run_folder / "jobs"
    for folder in (workdir, outdir, jobs):
        folder.mkdir(parents=True, exist_ok=True)
    for calc in calcs:
        # names contain dots (a_4.0800): never Path.with_suffix, which would
        # take ".0800_k_8_8_8" for an extension; always name + ".pwi"
        output = workdir / f"{calc['name']}.pwo"
        if calc.pop("retry_output", False) and output.exists():
            output.rename(workdir / f"{calc['name']}.pwo.failed")
        (workdir / f"{calc['name']}.pwi").write_text(pw_input(
            config, calc["ecutwfc"], tuple(calc["kpoints"]), calc["kind"], outdir=outdir,
            restart=calc["restarts"] > 0))
        _marker(config, calc).unlink(missing_ok=True)
    number = len(state["jobs"]) + 1
    script = jobs / f"{number:03d}_{phase}.sh"
    script.write_text(job_script(
        config.cluster, job_name=f"{config.prefix}_{phase}", workdir=workdir,
        names=[c["name"] for c in calcs], config_path=config.source, log_dir=jobs))
    if dry_run:
        return f"dry run: {len(calcs)} inputs in {workdir}, job script {script}"
    job_id = submit_job(script, len(calcs), run)
    for task, calc in enumerate(calcs):
        calc.update(status="submitted", job=f"{job_id}_{task}")
    state["jobs"].append({"id": job_id, "phase": phase, "tasks": len(calcs),
                          "script": str(script), "submitted": now()})
    values = ", ".join(describe(c) for c in calcs)
    log.info("%s: submitted job %s (%d task(s): %s)", phase, job_id, len(calcs), values)
    return f"{phase}: submitted job {job_id} with {len(calcs)} calculation(s)"


# --------------------------------------------------------------------- stop

def stop(config, run=subprocess.run):
    """Stop the run: cancel its submitted calculations in SLURM. "XBulk run"
    resumes it (they run again from the start). Used by cli.py ("XBulk stop")."""
    folder = config.run_folder
    with Lock(folder):
        state = load_state(folder)
        if state is None:
            return "no run to stop"
        submitted = [c for c in state["calculations"].values() if c["status"] == "submitted"]
        cancel_jobs(sorted({c["job"].split("_")[0] for c in submitted}), run)
        for calc in submitted:
            calc.update(status="pending", job=None, restarts=0)
            _marker(config, calc).unlink(missing_ok=True)
        state["stop_reason"] = "stopped by the user (XBulk run to resume)"
        log.info("cancelled %d calculation(s)", len(submitted))
        save_state(folder, state)
        return f"cancelled {len(submitted)} calculation(s)"


# ------------------------------------------------------------------ status

def run_summary(folder):
    """One line about a run, from its state.json only (fast: no SLURM call).
    Used by "XBulk status" without arguments."""
    state = load_state(folder)
    if state is None:
        return f"{Path(folder).name:<16} (no state.json)  {folder}"
    count = {}
    for calc in state["calculations"].values():
        count[calc["status"]] = count.get(calc["status"], 0) + 1
    tasks = " ".join(f"{k} {count[k]}" for k in ("submitted", "pending", "done", "failed")
                     if k in count)
    if state["stop_reason"]:
        where = f"STOPPED ({state['phase']})"
    else:
        where = state["phase"]
    return f"{state['prefix']:<16} {where:<20} {tasks:<34} {folder}"


def status_text(config, run=subprocess.run, log_lines=10):
    """The detailed status of one run: phase, chosen values, a table of the
    calculations (with the live SLURM state of the submitted ones), problems,
    last lines of the log. Used by "XBulk status run.yaml"."""
    folder = config.run_folder
    state = load_state(folder)
    if state is None:
        return f"no run yet in {folder} (XBulk run {config.source.name} to start)"
    lines = [f"run {state['prefix']} in {folder}", f"started {state['created']}, "
             f"phase {state['phase']}"]
    chosen = state["chosen"]
    if chosen["ecutwfc"] is not None:
        lines.append(f"chosen ecutwfc: {chosen['ecutwfc']:g} Ry")
    if chosen["kpoints"] is not None:
        lines.append(f"chosen k-points: {'x'.join(str(n) for n in chosen['kpoints'])}")
    if state["stop_reason"]:
        lines.append(f"STOPPED: {state['stop_reason']}")
    if state["phase"] == "done":
        lines.append(_done_message(state))

    submitted = [c for c in state["calculations"].values() if c["status"] == "submitted"]
    try:
        live = job_states(sorted({c["job"].split("_")[0] for c in submitted}), run)
    except Exception as error:                     # sacct missing or slow: still show the rest
        live, lines = {}, lines + [f"(SLURM state not available: {error})"]
    for phase in PHASES:
        calcs = phase_calculations(state, phase)
        if not calcs:
            continue
        done = [c for c in calcs if c["status"] == "done"]
        reference = done[-1]["energy"] if done else None
        lines += ["", f"{phase}:",
                  f"  {'value':<12} {'status':<10} {'slurm':<11} {'dE meV/at':>10} "
                  f"{'P kbar':>9} {'restarts':>8}"]
        for c in calcs:
            slurm = live.get(c["job"], "") if c["status"] == "submitted" else ""
            de = f"{(c['energy'] - reference) * 1000:10.3f}" if c["energy"] is not None \
                and reference is not None else " " * 10
            p = f"{c['pressure']:9.2f}" if c["pressure"] is not None else " " * 9
            lines.append(f"  {describe(c):<12} {c['status']:<10} {slurm:<11} {de} {p} "
                         f"{c['restarts']:>8}")
            for problem in c["problems"]:
                lines.append(f"      ! {problem}")
    logfile = folder / LOG_FILE
    if logfile.exists() and log_lines:
        lines += ["", f"last lines of {logfile}:"]
        lines += ["  " + line for line in logfile.read_text().splitlines()[-log_lines:]]
    return "\n".join(lines)


# ---------------------------------------------------------------- registry

def registry_path():
    """~/.xbulk/runs.json (or $XBULK_HOME/runs.json): the runs started here."""
    return Path(os.environ.get("XBULK_HOME", "~/.xbulk")).expanduser() / "runs.json"


def registered_runs():
    """{run folder: YAML file} of every run started with "XBulk run"."""
    path = registry_path()
    return json.loads(path.read_text()) if path.exists() else {}


def register(config):
    """Add this run to the registry, so that "XBulk status" lists it."""
    runs = registered_runs()
    if runs.get(str(config.run_folder)) == str(config.source):
        return
    runs[str(config.run_folder)] = str(config.source)
    path = registry_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(runs, indent=1))
    os.replace(temporary, path)
