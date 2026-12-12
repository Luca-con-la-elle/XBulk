"""Run the sequence of calculations on SLURM: inputs, jobs, outputs.

The phases themselves (cutoff, kpoints, vc-relax, relax, eos, verify, final;
which calculations, what to decide) are in phases.py; the state file and its
schema in state.py; the lock in lock.py; the run folder and the registry in
runs.py; "XBulk status" in status.py. This module moves a run forward:
writing inputs and job scripts, submitting, reading the outputs (restarts,
failures).

How the run moves forward (PLAN.md, section 1): each phase is one SLURM job
array (slurm.job_script). Each task runs pw.x and writes <name>.end. The
XBulk daemon (daemon.py) calls advance on every run at each of its cycles,
and "XBulk run" calls it by hand (to start a run, or resume a stopped one).
When every task of the phase has ended (its marker, or squeue no longer lists
it), advance reads the outputs, restarts the runs stopped by max_seconds,
applies the convergence rule (add a point, or choose and start the next
phase) and submits.

Files of a run, in config.run_folder (<run_dir>/<prefix>/):
    input.yaml          a copy of the user's YAML, refreshed by every "XBulk run"
                        on it; the daemon reads this one (runs.resolve)
    state.json          everything decided so far (state.py)
    xbulk.log           what every command did (runs.setup_logging)
    1_cutoff/, 2_kpoints/, ...  one folder per phase (phases.phase_folder):
                        <name>.pwi, .pwo, .end (and .pwo.1, ... of restarts)
    jobs/               job scripts and SLURM logs
    lock/               exists while someone works on the run (lock.Lock)
    lock.break/         exists for a moment while a stale lock is removed
    error.json          the last failure of an advance of the daemon
                        (state.record_error): shown by status, removed by the
                        next advance that succeeds
pw.x's own files (outdir) go to <scratch folder>/<phase folder>, the scratch
folder being the one the run started with (scratch_root).

Used by cli.py (advance, stop) and daemon.py (advance).
Calls phases.py, slurm.py, qe_input.py, parser.py, state.py, runs.py.
"""

import hashlib
import logging
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np

from . import phases
from .config import ConfigError
from .kpoints import check_sweep
from .lock import LOCK_WAIT, Lock, now
from .parser import read_output
from .phases import describe, phase_calculations
from .qe_input import pw_input
from .results import write_results
from .runs import LOG_FILE, copy_input
from .slurm import (cancel_jobs, find_job, is_finished, job_script, job_states, option_scripts,
                    submit_job, test_only)
from .state import ERROR_FILE, load_state, new_state, save_state
from .structure import build_atoms

# Messages go to the logger "XBulk"; runs.setup_logging sends them to xbulk.log
log = logging.getLogger("XBulk")

# A task that has left the queue without its marker is collected only after
# this many seconds (review of 2026-12-11): the marker is written on the node,
# and the login node may see the file a little later (attribute caches of a
# network file system), so a task that ended well must not be taken for dead
# at once. About one cycle of the daemon.
MARKER_GRACE = 120          # s
# The clock of MARKER_GRACE: time.time, replaced in the tests
clock = time.time

# SLURM states of a task that ended without its marker because of the
# CLUSTER, not of the calculation (decision of 2026-12-11): it is run again
# from scratch, at most max_retries times (_collect, _retry). A task squeue
# no longer lists (state unknown) counts too: the usual cause of a task
# without its marker. Not retried, because running it again would end the same
# way or because someone chose it: CANCELLED (scancel), TIMEOUT (the time
# limit, before max_seconds stopped pw.x), OUT_OF_MEMORY, DEADLINE (--deadline
# passed), FAILED (the job script itself failed: a folder, the setup lines).
INFRASTRUCTURE_STATES = {"NODE_FAIL", "PREEMPTED", "BOOT_FAIL", "REVOKED"}


# ------------------------------------------------------------------- helpers

def phase_dir(config, phase):
    """Folder of the inputs and outputs of a phase, e.g. <run>/1_cutoff."""
    return config.run_folder / phases.phase_folder(config, phase)


def scratch_root(config, state):
    """The scratch folder of the run, <scratch_dir>/<prefix>: the parent of
    pw.x's outdirs, of every restart, and removed when the run is done.

    Without scratch_dir in the YAML the default is $SCRATCH/XBulk, read from
    the environment of whoever reads the YAML: the daemon, started by crontab,
    may see another $SCRATCH, or none (then <run folder>/tmp), and a restart
    after max_seconds would look for pw.x's files in the wrong place (review
    of 2026-12-11). So the folder is resolved when the run starts and kept in
    state["scratch_folder"]:
    - scratch_dir not in the YAML: always the stored folder;
    - scratch_dir in the YAML and changed (an operational entry): the new one,
      stored, with a warning (calculations stopped by max_seconds that restart
      after the change do not find their files there).
    Used by scratch_dir, advance (removed at the end) and _clean_scratch."""
    stored = Path(state["scratch_folder"])
    if not config.scratch_given or config.scratch_folder == stored:
        return stored
    log.warning("scratch_dir changed: pw.x's files go to %s from now on (before: %s; "
                "restarts after max_seconds there begin from scratch)",
                config.scratch_folder, stored)
    state["scratch_folder"] = str(config.scratch_folder)
    return config.scratch_folder


def scratch_dir(config, state, phase):
    """pw.x's outdir for the calculations of a phase. Used by _submit, _clean_scratch."""
    return scratch_root(config, state) / phases.phase_folder(config, phase)


def run_tag(config):
    """Six hex digits of the sha1 of the run folder, in the name of every job of
    the run (_submit): <prefix>_<tag>_<nnn>_<phase>. Two runs with the same
    prefix in two folders (e.g. test/Au and prod/Au) must not have jobs of the
    same name, or _recover could adopt the job of the other run (it finds a
    job by its name, slurm.find_job)."""
    return hashlib.sha1(str(config.run_folder).encode()).hexdigest()[:6]


def _changed_pseudos(config, state):
    """"; pseudos.Au: Au.upf has changed ..." for every pseudopotential whose
    content differs from the one stored when the run started, or "". Used by
    advance in the message of a changed fingerprint."""
    changed = [f"pseudos.{el}: {config.pseudos[el]} is not the file used so far "
               f"(content changed)" for el, sha in config.pseudo_hashes.items()
               if el in state["pseudos"] and state["pseudos"][el]["sha256"] != sha]
    return "; " + "; ".join(changed) if changed else ""


# ------------------------------------------------------------- the main step

def advance(config, *, dry_run=False, run=subprocess.run, lock_wait=LOCK_WAIT, resume=True):
    """Move the run forward as far as possible now, and return a one-line summary.

    config:   from config.load_config (through runs.resolve): the user's YAML, or
              the copy input.yaml of the run folder. A new run, and every
              "XBulk run" of the user's YAML, copies it there (runs.copy_input).
    dry_run:  only for a new run: write the inputs and the job script of the
              first phase, submit nothing, save no state.
    run:      subprocess.run, or a fake SLURM in the tests.
    lock_wait: seconds to wait for the lock of the run (daemon.cycle waits
              little and looks again at its next cycle).
    resume:   True ("XBulk run"): a stopped run is resumed, and the job
              scripts go to sbatch --test-only first (_test_options; not with
              dry_run, not on a run that is done). False (the daemon,
              daemon.cycle): a stopped run stays stopped, also if the user
              stopped it while the daemon was deciding to look at it (the state
              is read again here, under the lock); no --test-only.
    error.json is removed when an advance succeeds: it says what is wrong
    while it is wrong. Raises ConfigError (YAML changed, inputs changed by new
    code: phases.changed_inputs, cluster section incomplete, options refused
    by sbatch --test-only, bad k-point grid), slurm.SlurmError, BusyError. Used by
    cli.py ("XBulk run") and daemon.cycle.
    """
    folder = config.run_folder
    folder.mkdir(parents=True, exist_ok=True)
    with Lock(folder, wait=lock_wait):
        state = load_state(folder)
        if state is None:
            # every grid of the sweep, before anything runs (kpoints.check_sweep)
            check_sweep(build_atoms(config.structure).cell.array, config.kpoints)
            state = new_state(config)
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
                "keep_tmp, max_extra, verification, recheck and notify may change.)")
        else:
            # the code of XBulk or ASE may have changed since the run started
            # (git pull, upgrade): the inputs it writes must be the same
            changed = phases.changed_inputs(config, state)
            if changed:
                raise ConfigError(changed)
            # a scratch_dir changed in the YAML is taken (and logged) now, once
            scratch_root(config, state)
            # the user's YAML: its operational changes reach the daemon
            copy_input(config)

        if resume and state["phase"] != "done":
            # "XBulk run", typed by the user: SLURM checks the options of every
            # job the run will submit, now that someone reads the answer. A
            # refusal raises before anything is saved (a new run leaves no state)
            _test_options(config, run)

        if state["stop_reason"]:
            if not resume:
                return f"stopped: {state['stop_reason']}"
            _resume(config, state)

        before = (state["phase"], state["stop_reason"])
        message = _step(config, state, run)
        save_state(folder, state)
        # this advance went well: an earlier failure is no longer the news
        (folder / ERROR_FILE).unlink(missing_ok=True)
        # the run has just ended or stopped: results.json, tables and plots
        # (results.py); "XBulk results" writes them again on request
        if (state["phase"], state["stop_reason"]) != before and (
                state["phase"] == "done" or state["stop_reason"]):
            _results(config, state)
        if state["phase"] == "done" and before[0] != "done" and not config.keep_tmp:
            # nothing will run again: all of pw.x's files of this run go (also
            # those of calculations that failed and ran again from scratch)
            scratch = scratch_root(config, state)
            shutil.rmtree(scratch, ignore_errors=True)
            log.info("scratch folder %s removed (keep_tmp: false)", scratch)
        return message


def _test_options(config, run):
    """sbatch --test-only on the job scripts of the run: one per different set
    of options among the kinds it uses (phases.kinds_used,
    slurm.option_scripts), written to <run>/jobs/test_<kind>.sh. SLURM checks
    what XBulk does not (sbatch_keys.py checks only names and the values XBulk
    reads): account, partition, qos, gres, memory, the combinations of
    options, the limits of the partition. Nothing is submitted.

    Done at every "XBulk run" typed by the user (advance with resume=True),
    not by the daemon: from the second phase on, sbatch is called by the
    daemon, in the background, and a refused option would only show as an
    error.json later. Raises ConfigError with what sbatch said (also when
    sbatch is missing or does not answer: no run should start then), or when
    the cluster section cannot submit at all (missing_for_submit). Used by
    advance."""
    missing = config.cluster.missing_for_submit()
    if missing:
        raise ConfigError(f"cannot submit: give {', '.join(missing)} in the YAML")
    folder = config.run_folder / "jobs"
    folder.mkdir(parents=True, exist_ok=True)
    scripts = option_scripts(config.cluster, phases.kinds_used(config), folder,
                             f"{config.prefix}_{run_tag(config)}_test")
    for path, kinds in scripts:
        accepted, said = test_only(path, run)
        if not accepted:
            raise ConfigError(f"sbatch --test-only refused the job of {', '.join(kinds)} "
                              f"({path}): {said or 'no message'}. Fix the cluster section "
                              "of the YAML, then XBulk run again")
        log.info("sbatch --test-only accepts the job of %s: %s", ", ".join(kinds), said)


def _results(config, state):
    """write_results, which must never fail the run: the results are only a
    view of state.json, and "XBulk results" can write them again. A failure
    (e.g. matplotlib, a full disk) goes to the log and to state["results_error"],
    shown by status. Used by advance."""
    try:
        write_results(config, state)
        state.pop("results_error", None)
    except Exception as error:                     # noqa: BLE001 (see the docstring)
        log.exception("results.json, tables or plots could not be written")
        state["results_error"] = f"{type(error).__name__}: {error}"
    save_state(config.run_folder, state)


def _resume(config, state):
    """"XBulk run" on a stopped run: failed calculations of the current phase
    run again from scratch (the old output is kept as <name>.pwo.failed; their
    files in the scratch, useless now, are removed), and the rule is applied
    again (e.g. after max_extra was raised in the YAML)."""
    log.info("resuming after stop: %s", state["stop_reason"])
    state["stop_reason"] = None
    for calc in phase_calculations(state, state["phase"]):
        if calc["status"] == "failed":
            # the user has looked at it: the retries start again from 0
            calc.update(status="pending", restarts=0, retries=0, problems=[], job=None)
            calc["retry_output"] = True
            _clean_scratch(config, state, calc)


def _step(config, state, run):
    """One pass: collect ended calculations, decide, submit. Returns the summary."""
    _recover(config, state, run)
    phase = state["phase"]
    if phase == "done":
        return phases.done_message(config, state)
    calcs = phase_calculations(state, phase)

    # 1. Have all submitted calculations ended?
    submitted = [c for c in calcs if c["status"] == "submitted"]
    if submitted:
        ended = [c for c in submitted if _marker(config, c).exists()]
        states = {}                     # SLURM states of the tasks without a marker
        if len(ended) < len(submitted):
            # Ask SLURM (squeue: once per cycle of the daemon). A task that has
            # left the queue, or is listed as ended, but has no marker died
            # (node failure, time limit) or its marker is not visible yet: it
            # is collected after MARKER_GRACE seconds, as it is. If squeue
            # fails, SlurmError goes up: no task is taken for dead on a
            # missing answer.
            states = job_states(sorted({c["job"].split("_")[0] for c in submitted}), run)
            active = [c for c in submitted if c not in ended
                      and not is_finished(states.get(c["job"]))]
            unseen = [c for c in submitted if c not in ended and c not in active]
            for calc in unseen:
                calc.setdefault("unseen_since", clock())
            if active:
                return f"{phase}: {len(active)} calculation(s) still queued or running"
            waiting = [c for c in unseen if clock() - c["unseen_since"] < MARKER_GRACE]
            if waiting:
                return (f"{phase}: {len(waiting)} task(s) left the queue without their marker: "
                        f"waiting up to {MARKER_GRACE} s for it before collecting them")
        _collect(config, state, submitted, states)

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
        try:
            message = phases.decide(config, state, phase)
        except (ValueError, np.linalg.LinAlgError) as error:
            # a result XBulk cannot use (e.g. a relaxed cell that is no longer
            # of its lattice): stop with the reason, instead of failing in the
            # same way at every cycle of the daemon. Other errors are bugs.
            log.exception("%s: XBulk could not decide", phase)
            return _stop(state, f"{phase}: XBulk could not decide: {error} (details in "
                                f"{LOG_FILE})")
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


def _collect(config, state, calcs, states=None):
    """Read the outputs of ended calculations and set their status.
    states: what squeue said about the tasks without a marker (_step); a task
    that failed gets, among its problems, the SLURM state if squeue still
    lists it and the last lines of its SLURM log (_slurm_problems)."""
    states = states or {}
    for calc in calcs:
        folder = phase_dir(config, calc["phase"])
        output = folder / f"{calc['name']}.pwo"
        # the marker holds pw.x's exit code (slurm.job_script): kept in the
        # state, and explained among the problems of a failed run
        had_marker = _marker(config, calc).exists()
        calc["exit_code"] = _exit_code(_marker(config, calc))
        _marker(config, calc).unlink(missing_ok=True)
        calc.pop("unseen_since", None)
        # lost to the cluster (no marker, a state of INFRASTRUCTURE_STATES or
        # none): run it again from scratch instead of stopping the run
        lost = not had_marker and (states.get(calc["job"]) is None
                                   or states.get(calc["job"]) in INFRASTRUCTURE_STATES)
        if not output.exists():
            problems = ["no output: the task ended before pw.x started"]
            problems += _slurm_problems(config, state, calc, had_marker, states)
            if not (lost and _retry(config, state, calc, problems)):
                calc.update(status="failed", problems=problems)
                log.error("%s %s: failed: %s", calc["phase"], describe(calc), "; ".join(problems))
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
                _clean_scratch(config, state, calc)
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
            if calc["exit_code"] or not had_marker:
                problems += _slurm_problems(config, state, calc, had_marker, states)
            if lost and not out.time_limit and _retry(config, state, calc, problems):
                continue
            calc.update(status="failed", problems=problems)
            log.error("%s %s: failed: %s", calc["phase"], describe(calc), "; ".join(problems))


def _retry(config, state, calc, problems):
    """Run a calculation lost to the cluster again, from scratch, if it has
    retries left (config.max_retries; decision of 2026-12-11: only failures
    of the cluster, see INFRASTRUCTURE_STATES). Returns True if it is pending
    again, False if the retries are over (then _collect marks it failed and
    the run stops, as before). Its old output becomes <name>.pwo.failed
    (_submit), its files in the scratch are removed, and the reason goes to
    calc["retry_log"] (status.status_text shows it). Used by _collect."""
    if calc["retries"] >= config.max_retries:
        problems.append(f"max_retries ({config.max_retries}) reached")
        return False
    calc["retries"] += 1
    calc["retry_log"].append(f"{now()}: {'; '.join(problems)}")
    calc.update(status="pending", restarts=0, problems=[], job=None, retry_output=True)
    _clean_scratch(config, state, calc)
    log.warning("%s %s: lost to the cluster (%s): running it again, retry %d/%d",
                calc["phase"], describe(calc), "; ".join(problems), calc["retries"],
                config.max_retries)
    return True


# Lines of the SLURM log of a failed task put among its problems
LOG_TAIL = 5


def _slurm_problems(config, state, calc, had_marker, states):
    """What SLURM knows about a failed task, as problems:
    - without a marker: the state squeue still gives (TIMEOUT, OUT_OF_MEMORY,
      NODE_FAIL, ...), or, when squeue no longer lists it, the usual causes;
    - the last LOG_TAIL non-empty lines of its SLURM log, jobs/<job name>-<array
      id>_<task>.err (the .out if the .err is empty): a module that does not
      load, an MPI error, an exceeded memory limit are written there, not in
      the output of pw.x. The file name follows slurm.job_script (%x-%A_%a).
    Used by _collect."""
    problems = []
    array, _, task = calc["job"].rpartition("_")
    if not had_marker:
        slurm = states.get(calc["job"])
        problems.append(f"the task ended without its marker (SLURM state {slurm})" if slurm
                        else "the task ended without its marker: time limit, node failure "
                             "or out of memory")
    entry = next((e for e in state["jobs"] if e["id"] == array), None)
    if entry is None:
        return problems
    for suffix in (".err", ".out"):
        path = config.run_folder / "jobs" / f"{entry['job_name']}-{array}_{task}{suffix}"
        try:
            lines = [line.strip() for line in path.read_text(errors="replace").splitlines()
                     if line.strip()]
        except OSError:
            continue
        if lines:
            problems.append(f"SLURM log {path.name}: " + " | ".join(lines[-LOG_TAIL:]))
            break
    return problems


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


def _clean_scratch(config, state, calc):
    """Remove pw.x's files of a calculation (<prefix>.save/, wavefunctions, ...):
    after a good run (unless keep_tmp), or before one that starts again from
    scratch (_resume)."""
    for path in scratch_dir(config, state, calc["phase"]).glob(f"{calc['name']}.*"):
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
    and submit them as one job array.

    In two steps, so that a process killed in between (the daemon, by a
    reboot of the login node) never makes XBulk submit the same calculations
    twice (two jobs writing the same files):
      1. before sbatch, state["submitting"] = what is being submitted (its job
         name, unique: <prefix>_<tag>_<nnn>_<phase>, run_tag), saved;
      2. as soon as sbatch gives the id: the calculations "submitted", the job
         in state["jobs"], "submitting" removed, saved.
    If the process dies between the two, the next advance finds "submitting"
    and asks squeue for that name (_recover). A failed sbatch leaves
    "submitting" too: a timeout may hide a job the controller did accept."""
    missing = config.cluster.missing_for_submit()
    if missing and not dry_run:
        raise ConfigError(f"cannot submit: give {', '.join(missing)} in the YAML")
    phase, kind = calcs[0]["phase"], calcs[0]["kind"]
    # one job = one kind: its sbatch options (cluster.sbatch_by_kind) are those
    # of that kind. Every phase has one kind (phases.py), so this is a bug check.
    if any(c["kind"] != kind for c in calcs):
        raise ValueError(f"{phase}: calculations of different kinds in one job")
    workdir, outdir, jobs = phase_dir(config, phase), scratch_dir(config, state, phase), \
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
    # the name of THIS submission (squeue shows it; _recover looks for it)
    job_name = f"{config.prefix}_{run_tag(config)}_{number:03d}_{phase}"
    script.write_text(job_script(
        config.cluster, job_name=job_name, workdir=workdir,
        names=[c["name"] for c in calcs], log_dir=jobs,
        kind=kind))
    if dry_run:
        return f"dry run: {len(calcs)} inputs in {workdir}, job script {script}"
    # 1. what is about to be submitted, saved before sbatch
    keys = [next(k for k, c in state["calculations"].items() if c is calc) for calc in calcs]
    state["submitting"] = {"number": number, "job_name": job_name, "phase": phase,
                           "script": str(script), "keys": keys, "time": now()}
    save_state(config.run_folder, state)
    job_id = submit_job(script, len(calcs), run)
    # 2. the id, saved at once
    for task, calc in enumerate(calcs):
        calc.update(status="submitted", job=f"{job_id}_{task}")
    entry = {"id": job_id, "phase": phase, "tasks": len(calcs), "script": str(script),
             "submitted": now(), "job_name": job_name}
    state["jobs"].append(entry)
    del state["submitting"]
    save_state(config.run_folder, state)
    values = ", ".join(describe(c) for c in calcs)
    log.info("%s: submitted job %s (%d task(s): %s)", phase, job_id, len(calcs), values)
    return f"{phase}: submitted job {job_id} with {len(calcs)} calculation(s)"


def _recover(config, state, run):
    """A submission whose id was never saved (state["submitting"]: the
    process died after, or during, sbatch; or sbatch failed): find out
    whether the job exists, before anything is submitted again.
    - squeue lists a job with its name: adopt it (the calculations are
      "submitted" to it, the job goes into state["jobs"]);
    - not listed, but markers of its calculations exist: it ran and has
      already left the queue: adopt it with a made-up id ("lost<n>", which
      squeue never lists, so its tasks count as ended) and collect;
    - neither: it was never submitted, the calculations stay "pending" and
      are submitted now.
    Used by _step, at the start of every advance."""
    pending = state.get("submitting")
    if not pending:
        return
    calcs = [state["calculations"][key] for key in pending["keys"]]
    job_id = find_job(pending["job_name"], run)
    markers = any(_marker(config, calc).exists() for calc in calcs)
    if job_id is None and markers:
        job_id = f"lost{pending['number']}"
    if job_id is not None:
        for task, calc in enumerate(calcs):
            calc.update(status="submitted", job=f"{job_id}_{task}")
        state["jobs"].append({"id": job_id, "phase": pending["phase"], "tasks": len(calcs),
                              "script": pending["script"], "submitted": pending["time"],
                              "job_name": pending["job_name"], "recovered": True})
        log.warning("%s: job %s (%s) had been submitted but not saved: taken back",
                    pending["phase"], job_id, pending["job_name"])
    else:
        log.info("%s: %s was not submitted (no such job in the queue): submitting it again",
                 pending["phase"], pending["job_name"])
    del state["submitting"]
    save_state(config.run_folder, state)


def stop(config, run=subprocess.run):
    """Stop the run: cancel its submitted calculations in SLURM. "XBulk run"
    resumes it (they run again from the start). Used by cli.py ("XBulk stop")."""
    folder = config.run_folder
    with Lock(folder):
        state = load_state(folder)
        if state is None:
            return "no run to stop"
        # a job submitted but not saved must be cancelled too
        _recover(config, state, run)
        submitted = [c for c in state["calculations"].values() if c["status"] == "submitted"]
        cancel_jobs(sorted({c["job"].split("_")[0] for c in submitted}), run)
        for calc in submitted:
            calc.update(status="pending", job=None, restarts=0)
            _marker(config, calc).unlink(missing_ok=True)
        state["stop_reason"] = "stopped by the user (XBulk run to resume)"
        log.info("cancelled %d calculation(s)", len(submitted))
        save_state(folder, state)
        return f"cancelled {len(submitted)} calculation(s)"
