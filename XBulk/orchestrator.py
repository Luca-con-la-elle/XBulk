"""Run the sequence of calculations on SLURM: state, files, jobs.

The phases themselves (cutoff, kpoints, vc-relax, relax, eos, verify, final;
which calculations, what to decide) are in phases.py. This module does
everything around them: the state file, the lock, writing inputs and job
scripts, submitting, reading the outputs (restarts, failures), status.

How the run moves forward (PLAN.md, section 1): each phase is one SLURM job
array (slurm.job_script). Each task, after pw.x, writes <name>.end and runs
"XBulk advance", i.e. advance(..., from_job=True). Only when every task of
the phase has its marker does advance do something: read the outputs,
restart the runs stopped by max_seconds, apply the convergence rule (add a
point, or choose and start the next phase), submit. "XBulk run" calls the
same function by hand (from_job=False): it starts a run, resumes a stopped
one, and asks SLURM about tasks that died without a marker.

Files of a run, in config.run_folder (<run_dir>/<prefix>/):
    input.yaml          a copy of the user's YAML, refreshed by every "XBulk run"
                        on it; the jobs read this one (cli.resolve)
    state.json          everything decided so far (written atomically)
    xbulk.log           what every command did (cli.py sets up the logging)
    1_cutoff/, 2_kpoints/, ...  one folder per phase (phases.phase_folder):
                        <name>.pwi, .pwo, .end (and .pwo.1, ... of restarts)
    jobs/               job scripts and SLURM logs
    lock/               exists while someone works on the run (owner: token, who, when)
    lock.break/         exists for a moment while a stale lock is removed (Lock._break)
    error.json          the last failure of "XBulk advance" run by a job
                        (record_error): shown by status, removed by "XBulk run"
pw.x's own files (outdir) go to config.scratch_folder/<phase folder>.

Used by cli.py (advance, stop, status_text, run_summary, register,
registered_runs, record_error, JOB_LOCK_WAIT). Calls phases.py, slurm.py, qe_input.py, parser.py.
"""

import getpass
import json
import logging
import os
import shutil
import socket
import subprocess
import time
import uuid
from datetime import datetime
from pathlib import Path

from . import phases
from .config import ConfigError
from .kpoints import check_sweep
from .parser import read_output
from .phases import describe, phase_calculations
from .qe_input import pw_input
from .results import write_results
from .slurm import (SlurmError, cancel_jobs, is_finished, job_script, job_states, submit_job,
                    submit_watchdog, watchdog_script)
from .structure import build_atoms

# Messages go to the logger "XBulk"; cli.setup_logging sends them to xbulk.log
log = logging.getLogger("XBulk")

STATE_FILE = "state.json"
LOG_FILE = "xbulk.log"
INPUT_FILE = "input.yaml"     # copy of the user's YAML in the run folder
ERROR_FILE = "error.json"     # the last failure of an "XBulk advance" run by a job
STATE_VERSION = 3

# Lock: how long to wait for another XBulk working on the same run, and after
# how long a lock is considered left behind by a process that died (an
# advance takes seconds; writing the inputs of a big sweep, less than a minute)
LOCK_WAIT = 300          # s
LOCK_STALE = 900         # s
# A task must never give up while the lock is legitimately held (it may be
# the last task: nobody else would move the run forward): it waits longer than
# a stale lock lives, so a lock left by a dead process is removed first.
# Used by cli.py for "XBulk advance".
JOB_LOCK_WAIT = LOCK_STALE + 60     # s
# A lock.break (Lock._break) older than this was left by a process that died
# while removing a stale lock, which takes milliseconds
BREAK_STALE = 60    # s


class BusyError(RuntimeError):
    """Another XBulk kept the run locked for longer than LOCK_WAIT."""


# ------------------------------------------------------------------- helpers

def now():
    """Date and time as text, for the state file."""
    return datetime.now().isoformat(timespec="seconds")


def who():
    """Who is acting, for the log: the SLURM task, the daemon (daemon.py sets
    XBULK_DAEMON in its own environment), or user@host on the login node."""
    task = os.environ.get("SLURM_ARRAY_TASK_ID")
    if task is not None:
        return f"job {os.environ.get('SLURM_ARRAY_JOB_ID', '?')}_{task}"
    user = f"{getpass.getuser()}@{socket.gethostname()}"
    return f"daemon {user}" if os.environ.get("XBULK_DAEMON") else user


def phase_dir(config, phase):
    """Folder of the inputs and outputs of a phase, e.g. <run>/1_cutoff."""
    return config.run_folder / phases.phase_folder(config, phase)


def scratch_dir(config, phase):
    """pw.x's outdir for the calculations of a phase."""
    return config.scratch_folder / phases.phase_folder(config, phase)


class Lock:
    """Exclusive access to a run folder, as a "with" block.

    The lock is a folder: os.mkdir either creates it or fails if it exists, in
    one step, also on network file systems (GPFS, Lustre) where file locks
    (flock) are not always available. Whoever finds it taken WAITS (polling
    every second): giving up could leave a phase where every task has ended
    but none has moved the run forward. A lock older than `stale` seconds was
    left by a process that died, and is removed (_break).

    Two rules keep two processes from ever holding it together:
    - Removing a stale lock is done by one process at a time, under a second
      lock, <run>/lock.break (also a mkdir), and only after checking its age
      AGAIN under it. Without this, two processes could both see the same old
      lock: the first removes it and takes a new one, the second, which had
      already decided, removes the new one, and both go on.
    - Each lock holds a random token (uuid4) in lock/owner, and its holder
      removes it on release only if the token is still its own: a process that
      held it longer than `stale` (its lock was taken as dead and broken) must
      not remove the lock of the process that came after.
    """

    def __init__(self, folder, wait=LOCK_WAIT, stale=LOCK_STALE, sleep=time.sleep):
        self.path = Path(folder) / "lock"
        self.breaking = Path(folder) / "lock.break"
        self.wait, self.stale, self.sleep = wait, stale, sleep
        self.token = None            # set while this object holds the lock

    def _age(self, path):
        """Seconds since path (a lock folder) was last modified (the owner
        file written inside counts), or None if it does not exist."""
        try:
            return time.time() - path.stat().st_mtime
        except FileNotFoundError:
            return None

    def _owner(self):
        """The token written in lock/owner, or None (no lock, no file yet)."""
        try:
            return (self.path / "owner").read_text().split()[0]
        except (OSError, IndexError):
            return None

    def __enter__(self):
        waited = 0
        while True:
            token = uuid.uuid4().hex
            try:
                self.path.mkdir()
            except FileExistsError:
                pass
            else:
                try:
                    (self.path / "owner").write_text(f"{token} {who()} {now()}\n")
                except FileNotFoundError:    # removed by hand in the meantime: try again
                    continue
                self.token = token
                return self
            age = self._age(self.path)
            if age is None:                  # released in the meantime: try again
                continue
            if age > self.stale:
                self._break()
                continue
            if waited >= self.wait:
                raise BusyError(f"{self.path} is held by another XBulk since {age:.0f} s; "
                                f"if no XBulk is running, remove that folder")
            self.sleep(1)
            waited += 1

    def _break(self):
        """Remove the lock if it is (still) stale, as the only process doing it
        (see the class docstring). If another process is breaking it, wait one
        second and let the caller look again. A lock.break left by a process
        that died while breaking (older than BREAK_STALE: breaking takes
        milliseconds) is removed. Used by __enter__."""
        try:
            self.breaking.mkdir()
        except FileExistsError:
            age = self._age(self.breaking)
            if age is not None and age > BREAK_STALE:
                shutil.rmtree(self.breaking, ignore_errors=True)
            else:
                self.sleep(1)
            return
        try:
            # again, now that nobody else can be removing it: if another
            # process broke the old lock and took a new one, this one is fresh
            age = self._age(self.path)
            if age is not None and age > self.stale:
                log.warning("removing a lock left %.0f s ago by a process that died", age)
                shutil.rmtree(self.path, ignore_errors=True)
        finally:
            shutil.rmtree(self.breaking, ignore_errors=True)

    def __exit__(self, *exc):
        if self.token is None:
            return
        token, self.token = self.token, None
        if self._owner() != token:
            log.warning("the lock of %s was taken by another XBulk (held more than %d s): "
                        "left in place", self.path.parent, self.stale)
            return
        shutil.rmtree(self.path, ignore_errors=True)


# --------------------------------------------------------------------- state

def load_state(folder):
    """The state of the run in this folder, or None if there is none yet."""
    path = Path(folder) / STATE_FILE
    if not path.exists():
        return None
    state = json.loads(path.read_text())
    # entries added in version 2 (E(V) phases) and 3 (generations, reuse,
    # copy of the input): a run started before has none
    for key, empty in (("structures", {}), ("eos", {}), ("main", None), ("verification", []),
                       ("pass", 1), ("start", None), ("rechecks", []), ("geometry", 1),
                       ("source_dir", None), ("pseudos", {}), ("floor", None)):
        state.setdefault(key, empty)
    for calc in state["calculations"].values():
        for key, empty in (("volume_factor", 1.0), ("structure", None), ("sweep", None),
                           ("pass", 1), ("generation", 1), ("signature", None),
                           ("reused", None)):
            calc.setdefault(key, empty)
    return state


def save_state(folder, state):
    """Write state.json atomically: first a temporary file, then os.replace,
    which swaps it in one step. A crash while writing cannot leave half a file."""
    path = Path(folder) / STATE_FILE
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(state, indent=1))
    os.replace(temporary, path)


def _new_state(config):
    """The state of a new run (its first phase is added by phases.start).
    yaml, source_dir: the user's YAML and its folder, from which the relative
    paths of the copy input.yaml start (cli.resolve). pseudos: file and sha256
    of each pseudopotential, to say which one changed (_changed_pseudos)."""
    return {"version": STATE_VERSION, "prefix": config.prefix, "yaml": str(config.source),
            "pseudos": {el: {"file": config.pseudos[el], "sha256": sha}
                        for el, sha in config.pseudo_hashes.items()},
            "source_dir": str(Path(config.source).parent), "fingerprint": config.fingerprint,
            "created": now(), "phase": None,
            "stop_reason": None, "chosen": {"ecutwfc": None, "kpoints": None},
            "jobs": [], "calculations": {}, "structures": {}, "eos": {}, "main": None,
            "verification": [], "pass": 1, "start": None, "rechecks": [], "geometry": 1,
            # values raised by the verification: the least the sweeps may choose,
            # also in a later pass (phases._with_floor)
            "floor": None}


def _changed_pseudos(config, state):
    """"; pseudos.Au: Au.upf has changed ..." for every pseudopotential whose
    content differs from the one stored when the run started, or "". Used by
    advance in the message of a changed fingerprint."""
    changed = [f"pseudos.{el}: {config.pseudos[el]} is not the file used so far "
               f"(content changed)" for el, sha in config.pseudo_hashes.items()
               if el in state.get("pseudos", {}) and state["pseudos"][el]["sha256"] != sha]
    return "; " + "; ".join(changed) if changed else ""


def is_copy(config):
    """True if this Config was read from the copy <run folder>/input.yaml."""
    return Path(config.source) == config.run_folder / INPUT_FILE


def copy_input(config):
    """Copy the user's YAML to <run folder>/input.yaml, as it is (comments
    included, so the fingerprint is the same). Done by advance on a new run and
    on every "XBulk run" of the user's YAML: changes of the operational entries
    (cluster, max_restarts, ...) reach the jobs, which read the copy. Nothing
    to do when the Config was read from the copy itself."""
    if not is_copy(config):
        shutil.copyfile(config.source, config.run_folder / INPUT_FILE)


# ------------------------------------------------------------- the main step

def advance(config, *, from_job=False, watchdog=None, dry_run=False, run=subprocess.run,
            lock_wait=LOCK_WAIT, resume=True):
    """Move the run forward as far as possible now, and return a one-line summary.

    config:   from config.load_config (through cli.resolve): the user's YAML, or
              the copy input.yaml of the run folder. A new run, and every
              "XBulk run" of the user's YAML, copies it there (copy_input).
    from_job: True when called by a task at the end of its job ("XBulk advance"):
              then it does nothing until every task of the phase has its
              marker, and never resumes a stopped run.
    watchdog: the id of a job array, when called by its watchdog job ("XBulk
              advance --watchdog <id>", slurm.watchdog_script), which SLURM
              starts when that array has ended. If none of the array's tasks is
              still "submitted" and no calculation waits to be submitted, a task
              has already moved the run on: nothing to do. Otherwise (tasks
              without a marker; or the last task collected them but its sbatch
              failed, leaving the next ones "pending") it acts as "XBulk run" would (asks
              SLURM, collects the tasks that died without their marker), but
              like a task it never resumes a stopped run nor copies the input.
    dry_run:  only for a new run: write the inputs and the job script of the
              first phase, submit nothing, save no state.
    run:      subprocess.run, or a fake SLURM in the tests.
    resume:   True ("XBulk run"): a stopped run is resumed. False (the daemon,
              daemon.cycle): a stopped run stays stopped, also if the user
              stopped it while the daemon was deciding to look at it (the state
              is read again here, under the lock).
    Raises ConfigError (YAML changed, cluster section incomplete, bad k-point
    grid), slurm.SlurmError, BusyError. Used by cli.py (run, advance) and
    daemon.cycle.
    """
    folder = config.run_folder
    folder.mkdir(parents=True, exist_ok=True)
    # called by a job (a task or a watchdog), not by the user
    by_job = from_job or watchdog is not None
    with Lock(folder, wait=lock_wait):
        state = load_state(folder)
        if state is None:
            if by_job:
                return "no run in this folder"
            # every grid of the sweep, before anything runs (kpoints.check_sweep)
            check_sweep(build_atoms(config.structure).cell.array, config.kpoints)
            state = _new_state(config)
            copy_input(config)
            log.info("new run %s in %s (phases: %s)", config.prefix, folder,
                     ", ".join(phases.phase_list(config)))
            phases.start(config, state, "cutoff")
            if dry_run:
                return _submit(config, state, phase_calculations(state, "cutoff"), run,
                               dry_run=True)
        elif dry_run:
            return "--dry-run only works for a new run (this one has already started)"
        elif state["fingerprint"] != config.fingerprint:
            raise ConfigError(
                f"{config.source.name} has changed since this run started ({state['created']})"
                f"{_changed_pseudos(config, state)}: "
                "results with different settings must not be mixed. Undo the change, or set a "
                "new prefix for a new run. (cluster, run_dir, scratch_dir, max_restarts, "
                "keep_tmp, max_extra, verification and recheck may change.)")
        elif not by_job:
            copy_input(config)
        if not by_job:
            # "XBulk run": the user has seen the problem, this run tries again
            (folder / ERROR_FILE).unlink(missing_ok=True)

        if state["stop_reason"]:
            if by_job or not resume:
                return f"stopped: {state['stop_reason']}"
            _resume(state)

        if watchdog is not None:
            waiting = [c for c in state["calculations"].values()
                       if c["status"] == "submitted" and c["job"].split("_")[0] == watchdog]
            unsent = [c for c in phase_calculations(state, state["phase"])
                      if c["status"] == "pending"]
            if not waiting and not unsent:
                return f"watchdog of job {watchdog}: the run has already moved on"
            log.warning("watchdog of job %s: the run did not move on (%d task(s) without "
                        "their marker, %d calculation(s) not submitted); moving it forward",
                        watchdog, len(waiting), len(unsent))

        before = (state["phase"], state["stop_reason"])
        # a watchdog asks SLURM about tasks without a marker, as "XBulk run" does
        message = _step(config, state, from_job, run)
        _cancel_spent_watchdogs(state, run, own=watchdog)
        save_state(folder, state)
        # the run has just ended or stopped: results.json, tables and plots
        # (results.py); "XBulk results" writes them again on request
        if (state["phase"], state["stop_reason"]) != before and (
                state["phase"] == "done" or state["stop_reason"]):
            write_results(config, state)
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
        return phases.done_message(config, state)
    calcs = phase_calculations(state, phase)

    # 1. Have all submitted calculations ended?
    submitted = [c for c in calcs if c["status"] == "submitted"]
    if submitted:
        ended = [c for c in submitted if _marker(config, c).exists()]
        if len(ended) < len(submitted):
            if from_job:
                return f"{phase}: {len(submitted) - len(ended)} task(s) still running"
            # By hand (or the watchdog): ask SLURM (squeue). A task that has
            # left the queue, or is listed as ended, but has no marker died
            # (walltime, node failure): collect it as it is. If squeue fails,
            # SlurmError goes up: no task is taken for dead on a missing answer.
            states = job_states(sorted({c["job"].split("_")[0] for c in submitted}), run)
            active = [c for c in submitted if c not in ended
                      and not is_finished(states.get(c["job"]))]
            if active:
                return f"{phase}: {len(active)} calculation(s) still queued or running"
        _collect(config, state, submitted)

    # 2. A failed calculation stops the run: the user must look at it
    failed = [c for c in calcs if c["status"] == "failed"]
    if failed:
        names = ", ".join(f"{describe(c)} ({'; '.join(c['problems'])})" for c in failed)
        return _stop(state, f"{phase}: failed: {names}. Fix the cause, then XBulk run "
                            "to run them again")

    # 3. Everything of the phase is done: decide (phases.decide). A decision
    #    may start a phase with nothing to compute (e.g. a verification round
    #    that reuses sweeps already done): then decide again, at most a few times.
    for _ in range(20):
        unfinished = [c for c in phase_calculations(state, phase)
                      if c["status"] in ("pending", "submitted")]
        if unfinished:
            break
        message = phases.decide(config, state, phase)
        if message:
            return _stop(state, message)
        phase = state["phase"]
        if phase == "done":
            return phases.done_message(config, state)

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
        # the marker holds pw.x's exit code (slurm.job_script): kept in the
        # state, and explained among the problems of a failed run
        calc["exit_code"] = _exit_code(_marker(config, calc))
        _marker(config, calc).unlink(missing_ok=True)
        if not output.exists():
            calc.update(status="failed", problems=["no output: the task ended before pw.x "
                                                   "started (see the SLURM log in jobs/)"])
            log.error("%s %s: no output", calc["phase"], describe(calc))
            continue
        out = read_output(output, calc["kind"])
        if out.ok:
            # energy: eV/atom (convergence rule); energy_total, volume: per cell
            # (E(V) fit); cell, positions: the final geometry (relaxed structures,
            # interpolation of the shape at V0)
            calc.update(status="done", energy=out.energy_per_atom, pressure=out.pressure,
                        energy_total=out.energy, volume=out.volume,
                        cell=None if out.cell is None else out.cell.tolist(),
                        positions=None if out.positions is None
                        else [[label, list(x)] for label, x in out.positions],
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
            if calc["exit_code"]:
                problems.append(exit_meaning(calc["exit_code"]))
            if out.time_limit:
                problems.append(f"max_restarts ({config.max_restarts}) reached")
            calc.update(status="failed", problems=problems)
            log.error("%s %s: failed: %s", calc["phase"], describe(calc), "; ".join(problems))


def _exit_code(marker):
    """The integer in <name>.end, or None (no marker: the task died; or not a number)."""
    try:
        return int(marker.read_text().split()[0])
    except (OSError, ValueError, IndexError):
        return None


def exit_meaning(code):
    """pw.x's exit code in words, for the problems of a failed calculation.
    Above 128 the process was killed by signal (code - 128): 9 (137) is
    SIGKILL, sent e.g. when the memory limit of the job is exceeded; 11 a
    segmentation fault; 15 SIGTERM (the job cancelled or out of time).
    Used by _collect."""
    signals = {6: "aborted (SIGABRT)", 9: "killed (SIGKILL: out of memory?)",
               11: "segmentation fault (SIGSEGV)", 15: "terminated (SIGTERM: cancelled "
               "or out of time?)"}
    if code > 128:
        return f"pw.x exit code {code}: {signals.get(code - 128, f'killed by signal {code - 128}')}"
    return f"pw.x exit code {code}"


def _clean_scratch(config, calc):
    """Remove pw.x's files of a good run (<prefix>.save/, wavefunctions, ...)."""
    for path in scratch_dir(config, calc["phase"]).glob(f"{calc['name']}.*"):
        if path.is_dir():
            shutil.rmtree(path, ignore_errors=True)
        else:
            path.unlink(missing_ok=True)


def _stop(state, reason):
    state["stop_reason"] = reason
    log.error("run stopped: %s", reason)
    return f"stopped: {reason}"


def _submit(config, state, calcs, run, dry_run=False):
    """Write the inputs and the job script of these calculations (one phase)
    and submit them as one job array."""
    missing = config.cluster.missing_for_submit()
    if missing and not dry_run:
        raise ConfigError(f"cannot submit: give {', '.join(missing)} in the YAML")
    phase, kind = calcs[0]["phase"], calcs[0]["kind"]
    # one job = one kind: its sbatch options (cluster.sbatch_by_kind) are those
    # of that kind. Every phase has one kind (phases.py), so this is a bug check.
    if any(c["kind"] != kind for c in calcs):
        raise ValueError(f"{phase}: calculations of different kinds in one job")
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
        # the structure of this calculation (the user's, or a relaxed one) and
        # its volume factor (E(V) points): phases.config_for
        (workdir / f"{calc['name']}.pwi").write_text(pw_input(
            phases.config_for(config, state, calc["structure"]), calc["ecutwfc"],
            tuple(calc["kpoints"]), calc["kind"], volume_factor=calc["volume_factor"],
            outdir=outdir, restart=calc["restarts"] > 0))
        _marker(config, calc).unlink(missing_ok=True)
    number = len(state["jobs"]) + 1
    script = jobs / f"{number:03d}_{phase}.sh"
    # the jobs call "XBulk advance <run folder>": cli.resolve reads input.yaml there
    script.write_text(job_script(
        config.cluster, job_name=f"{config.prefix}_{phase}", workdir=workdir,
        names=[c["name"] for c in calcs], config_path=config.run_folder, log_dir=jobs,
        kind=kind))
    if dry_run:
        return f"dry run: {len(calcs)} inputs in {workdir}, job script {script}"
    job_id = submit_job(script, len(calcs), run)
    for task, calc in enumerate(calcs):
        calc.update(status="submitted", job=f"{job_id}_{task}")
    entry = {"id": job_id, "phase": phase, "tasks": len(calcs), "script": str(script),
             "submitted": now(), "watchdog": None}
    state["jobs"].append(entry)
    values = ", ".join(describe(c) for c in calcs)
    log.info("%s: submitted job %s (%d task(s): %s)", phase, job_id, len(calcs), values)
    _submit_watchdog(config, entry, jobs, run)
    return f"{phase}: submitted job {job_id} with {len(calcs)} calculation(s)"


def _submit_watchdog(config, entry, jobs, run):
    """Submit the watchdog of the job array of `entry` (an item of
    state["jobs"]) and store its id there. If sbatch refuses it, the array is
    already in the queue: the run goes on, with a warning in the log and in
    entry["watchdog_error"] (shown by status). Used by _submit."""
    if config.cluster.watchdog is None:
        return
    script = jobs / f"{Path(entry['script']).stem}_watchdog.sh"
    script.write_text(watchdog_script(
        config.cluster, job_name=f"{config.prefix}_watchdog", array_id=entry["id"],
        config_path=config.run_folder, log_dir=jobs))
    try:
        entry["watchdog"] = submit_watchdog(script, entry["id"], run)
        log.info("%s: watchdog job %s (starts when job %s has ended)", entry["phase"],
                 entry["watchdog"], entry["id"])
    except SlurmError as error:
        entry["watchdog_error"] = str(error)
        log.warning("%s: the watchdog of job %s could not be submitted: %s", entry["phase"],
                    entry["id"], error)


def _cancel_spent_watchdogs(state, run, own=None):
    """Cancel the watchdogs no longer needed: those of job arrays with no task
    still "submitted" (a task, or "XBulk run", has collected them all and moved
    the run on). Best effort: a failed scancel only leaves a watchdog that will
    start, find nothing to do and end. own: the watchdog calling this (never
    cancelled: it is the running process). Used by advance."""
    busy = {c["job"].split("_")[0] for c in state["calculations"].values()
            if c["status"] == "submitted"}
    for entry in state["jobs"]:
        watchdog = entry.get("watchdog")
        if not watchdog or entry.get("watchdog_done") or entry["id"] in busy:
            continue
        entry["watchdog_done"] = True
        if watchdog == own:
            continue
        try:
            cancel_jobs([watchdog], run)
        except SlurmError as error:
            log.warning("could not cancel the watchdog job %s: %s", watchdog, error)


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
        # the watchdogs too: they would start when the cancelled arrays end
        watchdogs = [e["watchdog"] for e in state["jobs"]
                     if e.get("watchdog") and not e.get("watchdog_done")]
        cancel_jobs(sorted({c["job"].split("_")[0] for c in submitted}) + watchdogs, run)
        for entry in state["jobs"]:
            if entry.get("watchdog"):
                entry["watchdog_done"] = True
        for calc in submitted:
            calc.update(status="pending", job=None, restarts=0)
            _marker(config, calc).unlink(missing_ok=True)
        state["stop_reason"] = "stopped by the user (XBulk run to resume)"
        log.info("cancelled %d calculation(s)", len(submitted))
        save_state(folder, state)
        return f"cancelled {len(submitted)} calculation(s)"


# ------------------------------------------------------------------ errors

def record_error(folder, message):
    """Write <run>/error.json: when, who (the SLURM task), what. Called by
    cli.py when "XBulk advance" run by a job fails: nobody is watching that
    terminal, so the failure must be visible in "XBulk status". A file of its
    own, written atomically without the lock: the failure may be that the lock
    could not be taken. "XBulk run" removes it (advance)."""
    path = Path(folder) / ERROR_FILE
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps({"when": now(), "who": who(), "message": message}, indent=1))
    os.replace(temporary, path)


def read_error(folder):
    """The content of error.json, or None. Used by status_text and run_summary."""
    path = Path(folder) / ERROR_FILE
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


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
    if read_error(folder):
        where = f"ERROR ({state['phase']})"
    elif state["stop_reason"]:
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
    # notify section: SLURM e-mails when a task fails (the run needs the user)
    mail = config.cluster.mail.get("mail-user")
    lines.append(f"e-mails: to {mail} when the run needs you (notify)" if mail
                 else "e-mails: off (notify is empty)")
    chosen = state["chosen"]
    if chosen["ecutwfc"] is not None:
        lines.append(f"chosen ecutwfc: {chosen['ecutwfc']:g} Ry")
    if chosen["kpoints"] is not None:
        lines.append(f"chosen k-points: {'x'.join(str(n) for n in chosen['kpoints'])}")
    floor = state.get("floor")
    if floor:
        lines.append(f"least values (raised by the verification, kept across passes): "
                     f"{floor['ecutwfc']:g} Ry, {'x'.join(str(n) for n in floor['kpoints'])}")
    if state["stop_reason"]:
        lines.append(f"STOPPED: {state['stop_reason']}")
    error = read_error(folder)
    if error:
        lines.append(f"PROBLEM: XBulk advance failed in a job ({error['who']}, {error['when']}): "
                     f"{error['message']} (XBulk run {config.source.name} to retry)")
    for r in state.get("rechecks", []):
        lines.append(f"recheck {r['where']} (pass {r['pass']}): volume {r['volume_change_percent']:.2f} %, "
                     f"k-spacing {r['spacing_change_percent']:.2f} % -> pass {r['new_pass']} at the "
                     "new cell (tables below: current pass)")
    if state.get("main"):
        main = state["main"]
        lines.append(f"E(V) at {main['ecutwfc']:g} Ry, "
                     f"{'x'.join(str(n) for n in main['kpoints'])} (verification round "
                     f"{main['round']})")
    for key, sweep in state["eos"].items():
        if sweep["fit"]:
            f = sweep["fit"]
            lines.append(f"  fit {key}: V0 = {f['v0']:.4f} +- {f['v0_error']:.4f} A^3, "
                         f"B0 = {f['b0']:.2f} +- {f['b0_error']:.2f} GPa, "
                         f"B0' = {f['b0_prime']:.3f}, rms {f['rms']:.3f} meV")
    for result in state["verification"]:
        for role in ("ecutwfc", "kpoints"):
            r = result[role]
            # +- the noise of the difference (phases.compare_fits; absent in
            # rounds of runs started before 2026-12-11)
            sv = f" +- {r['sigma_V0_percent']:.4f}" if "sigma_V0_percent" in r else ""
            sb = f" +- {r['sigma_B0_percent']:.3f}" if "sigma_B0_percent" in r else ""
            verdict = {"ok": "ok", "raise": "not converged", "noise": "within the noise"}[
                r.get("verdict", "ok" if r["passed"] else "raise")]
            if r.get("resolved") is False and verdict == "ok":
                verdict = "ok, but not resolved: noise of the fits > tolerance"
            lines.append(f"  verify round {result['round']} {role}: dV0 = "
                         f"{r['dV0_percent']:.4f}{sv} %, dB0 = {r['dB0_percent']:.3f}{sb} % "
                         f"({verdict})")
    if state["phase"] == "done":
        lines.append(phases.done_message(config, state))

    submitted = [c for c in state["calculations"].values() if c["status"] == "submitted"]
    arrays = sorted({c["job"].split("_")[0] for c in submitted})
    watchdogs = {e["id"]: e for e in state["jobs"] if e["id"] in arrays}
    # live: the tasks squeue still lists (job_states: a missing one has ended),
    # or None if SLURM could not be asked: then nothing is said about them
    try:
        live = job_states(arrays + [e["watchdog"] for e in watchdogs.values()
                                    if e.get("watchdog")], run)
    except Exception as error:                     # squeue missing or slow: still show the rest
        live, lines = None, lines + [f"(SLURM state not available: {error})"]
    # Stalled: every submitted task has ended for SLURM, but the run has not
    # moved on (the advance of the last task failed, or tasks died without
    # their marker). Only "XBulk run" (or the watchdog job) moves it now.
    if (submitted and not state["stop_reason"] and live is not None
            and all(is_finished(live.get(c["job"])) for c in submitted)):
        # a watchdog still waiting or running will move it on by itself
        coming = [e["watchdog"] for e in watchdogs.values() if e.get("watchdog")
                  and not is_finished(live.get(e["watchdog"]))]
        if coming:
            lines.insert(2, f"every task of {state['phase']} has ended: the watchdog job "
                            f"{coming[0]} will move the run on")
        else:
            lines.insert(2, f"STALLED: every task of {state['phase']} has ended but the run "
                            f"has not moved on: XBulk run {config.source.name} to move it "
                            "forward")
    # Also stalled: calculations waiting to be submitted and nothing in the queue
    # (the sbatch of the last task failed, and so did its watchdog's)
    unsent = [c for c in phase_calculations(state, state["phase"]) if c["status"] == "pending"] \
        if state["phase"] != "done" else []
    if unsent and not submitted and not state["stop_reason"]:
        lines.insert(2, f"STALLED: {len(unsent)} calculation(s) of {state['phase']} wait to be "
                        f"submitted: XBulk run {config.source.name} to submit them")
    for entry in state["jobs"]:
        if entry.get("watchdog_error") and entry["id"] in arrays:
            lines.append(f"(no watchdog for job {entry['id']}: {entry['watchdog_error']})")
    for phase in phases.phase_list(config):
        calcs = phase_calculations(state, phase)
        if not calcs:
            continue
        done = [c for c in calcs if c["status"] == "done"]
        reference = done[-1]["energy"] if done else None
        lines += ["", f"{phase}:",
                  f"  {'value':<28} {'status':<10} {'slurm':<11} {'dE meV/at':>10} "
                  f"{'P kbar':>9} {'restarts':>8}"]
        for c in calcs:
            # a submitted task no longer listed by squeue has ended ("ended":
            # its marker is read by the next advance)
            slurm = ("?" if live is None else live.get(c["job"], "ended")) \
                if c["status"] == "submitted" else "reused" if c.get("reused") else ""
            de = f"{(c['energy'] - reference) * 1000:10.3f}" if c["energy"] is not None \
                and reference is not None else " " * 10
            p = f"{c['pressure']:9.2f}" if c["pressure"] is not None else " " * 9
            lines.append(f"  {describe(c):<28} {c['status']:<10} {slurm:<11} {de} {p} "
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
    """Add this run to the registry, so that "XBulk status" lists it, with the
    user's YAML (state.json's "yaml" when the Config was read from the copy)."""
    runs = registered_runs()
    source = str(config.source)
    if is_copy(config):
        state = load_state(config.run_folder)
        source = state["yaml"] if state else source
    if runs.get(str(config.run_folder)) == source:
        return
    runs[str(config.run_folder)] = source
    path = registry_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(runs, indent=1))
    os.replace(temporary, path)
