"""Talk to SLURM: write the job script of a phase, submit it, read job states.

One phase of the sequence (e.g. the cutoff sweep) is ONE job array: task i
runs calculation number i. Each task, after pw.x, writes a marker file
<name>.end and runs "XBulk advance": the last task to finish moves
the run forward (orchestrator.py; PLAN.md, section 1). So no extra
job is needed, and nothing heavy runs on the login node.

Every function that calls a SLURM command takes run=subprocess.run: the tests
pass a fake one, so SLURM is never needed to run pytest.

Each job array also gets a WATCHDOG job (watchdog_script, submit_watchdog):
a tiny job that SLURM starts only when the whole array has ended
(--dependency=afterany), whatever happened to its tasks. It runs "XBulk
advance --watchdog <array id>": if no task moved the run forward (the last one
died at the walltime, its advance failed, ...), the watchdog does. In the
normal case the last task cancels it, so it never runs.

Who uses this module: orchestrator.py: job_script, watchdog_script,
submit_job, submit_watchdog, job_states, cancel_jobs, is_finished. The cluster settings come from
config.Cluster (checked by cluster.read_cluster against data/sbatch_options.yaml);
each "#SBATCH" line is written by sbatch_keys.format_option.
"""

import getpass
import os
import re
import shlex
import subprocess
import sys
import time

from .sbatch_keys import format_option

# Job states (squeue %T) after which a job will not run any more; squeue shows
# them for a few minutes after the end, then the job disappears (job_states:
# missing = ended). Any other state (PENDING, RUNNING, COMPLETING, REQUEUED,
# SUSPENDED, ...) means "still active".
FINISHED_STATES = {"COMPLETED", "FAILED", "CANCELLED", "TIMEOUT", "NODE_FAIL",
                   "OUT_OF_MEMORY", "BOOT_FAIL", "DEADLINE", "PREEMPTED", "REVOKED"}

# Seconds before a SLURM command is given up: the CLI must end quickly
# (CLAUDE.md, "Cluster"), even if the scheduler is slow.
TIMEOUT = 60

# sbatch is tried again after these pauses (s) when the error is TRANSIENT (the
# controller busy or unreachable for a moment): from a job, a lost sbatch
# would leave the run stalled (PLAN.md, section 1). At most ~40 s more.
RETRY_PAUSES = (10, 30)

# Words of SLURM errors that go away by themselves (stderr of sbatch); any
# other error (a refused option, an unknown account) is final at once.
TRANSIENT = ("socket timed out", "resource temporarily unavailable",
             "unable to contact slurm controller", "connection refused",
             "slurm_persist_conn", "transport endpoint", "try again")


class SlurmError(RuntimeError):
    """A SLURM command failed (sbatch refused the job, squeue not found, ...).
    Not a mistake in the YAML (that is config.ConfigError): the message
    contains what SLURM printed. transient: True if trying again later may
    work (timeout, controller busy); used by submit_job."""

    def __init__(self, message, transient=False):
        super().__init__(message)
        self.transient = transient


def _call(command, run):
    """Run a SLURM command, return its standard output; SlurmError if it fails.

    capture_output keeps what the command prints; text=True gives str, not
    bytes; check=False because the return code is checked here, to put
    SLURM's own message in the error.
    """
    try:
        result = run(command, capture_output=True, text=True, timeout=TIMEOUT, check=False)
    except FileNotFoundError:
        raise SlurmError(f"{command[0]} not found: is this a SLURM machine?") from None
    except subprocess.TimeoutExpired:
        raise SlurmError(f"{command[0]} did not answer within {TIMEOUT} s",
                         transient=True) from None
    if result.returncode != 0:
        error = result.stderr.strip()
        raise SlurmError(f"{' '.join(command)} failed: {error}",
                         transient=any(word in error.lower() for word in TRANSIENT))
    return result.stdout


# --------------------------------------------------------------- job script

def job_script(cluster, *, job_name, workdir, names, config_path, log_dir, kind=None,
               python=sys.executable, library_path=None):
    """Text of the job-array script of one phase.

    cluster:     config.Cluster (sbatch options, setup lines, pw_command)
    kind:        the kind of calculation of every task (qe_input.CALCULATIONS):
                 the job gets cluster.options(kind), i.e. cluster.sbatch with
                 the entries of cluster.sbatch_by_kind for that kind. None:
                 cluster.sbatch alone.
    job_name:    e.g. "Au_1_cutoff" (seen in squeue)
    workdir:     folder of the phase, with the <name>.pwi files
    names:       calculation names, in task order: task i runs names[i]
    config_path: what "python -m XBulk advance" gets: the run folder
                 (orchestrator._submit), where cli.resolve reads input.yaml
    log_dir:     folder of the SLURM logs (%x = job name, %A = array id, %a = task)

    python:      the python that runs XBulk now (default: this one). Its
                 absolute path is written in the script, so the job uses the
                 same virtual environment without activating it.
    library_path: LD_LIBRARY_PATH for that python (default: the current one).
                 A python from a module may need the module's libraries; the
                 script's "module purge" would remove them. The value is given
                 to the advance command only, so pw.x's environment is untouched.

    Each task: setup lines, pw.x on its input, the marker <name>.end with
    pw.x's exit code, "XBulk advance". There is no "set -e", so advance runs
    even when pw.x fails: the orchestrator then reads the output and decides
    (restart, failure, ...).
    Paths and names are quoted with shlex.quote, so spaces cannot break them.
    """
    if library_path is None:
        library_path = os.environ.get("LD_LIBRARY_PATH", "")
    if not names:
        raise ValueError("a job needs at least one calculation")
    q = shlex.quote
    lines = ["#!/bin/bash",
             f"#SBATCH --job-name={job_name}",
             f"#SBATCH --output={log_dir}/%x-%A_%a.out",
             f"#SBATCH --error={log_dir}/%x-%A_%a.err"]
    # the user's options, in the order of the YAML (override entries last);
    # a flag given false gives no line (format_option returns None)
    options = [format_option(key, value) for key, value in cluster.options(kind).items()]
    lines += [line for line in options if line is not None]
    lines += [
        "",
        "# Written by XBulk (slurm.job_script). One task per calculation:",
        "# task i (0, 1, ...) runs names[i]. Submitted with sbatch --array.",
        f"# Kind of calculation: {kind or 'any'} (cluster.sbatch"
        + (" + sbatch_by_kind)." if kind in cluster.by_kind else ")."),
        "names=(" + " ".join(q(n) for n in names) + ")",
        'name="${names[$SLURM_ARRAY_TASK_ID]}"',
        f"cd {q(str(workdir))} || exit 1",
        "",
        "# --- environment of pw.x (cluster.setup)",
        *cluster.setup,
        "",
        "# --- the calculation; the marker tells the orchestrator this task has ended",
        f'{cluster.pw_command} -input "$name.pwi" > "$name.pwo"',
        'echo $? > "$name.end"',
        "",
        "# --- move the run forward: only the last task to finish does something.",
        "# Same python (and libraries) as the XBulk that submitted this job.",
        f"LD_LIBRARY_PATH={q(library_path)} {q(str(python))} -m XBulk advance "
        f"{q(str(config_path))}",
        "# The task ends with the exit code of advance: 0 normally, not 0 if XBulk",
        "# failed or stopped the run. SLURM then marks the task FAILED, and with",
        "# cluster.sbatch mail-type: FAIL you get an e-mail. A failed pw.x does not",
        "# count: advance reads its output and decides (restart, stop, ...).",
        "exit $?",
        "",
    ]
    return "\n".join(lines)


def watchdog_script(cluster, *, job_name, array_id, config_path, log_dir,
                    python=sys.executable, library_path=None):
    """Text of the watchdog script of one job array (see the module docstring).

    cluster:     config.Cluster; its watchdog_options() are written as #SBATCH
                 lines (queue and mail options of cluster.sbatch, 10 minutes,
                 1 task, 1 CPU, cluster.watchdog)
    array_id:    the job array it watches (passed to advance --watchdog)
    config_path, log_dir, python, library_path: as in job_script.
    No setup lines and no pw.x: only "XBulk advance", with the same python.
    It ends with the exit code of advance: not 0 if it failed or stopped the
    run (a mail with mail-type FAIL). Used by orchestrator._submit_watchdog.
    """
    if library_path is None:
        library_path = os.environ.get("LD_LIBRARY_PATH", "")
    q = shlex.quote
    options = [format_option(k, v) for k, v in cluster.watchdog_options().items()]
    return "\n".join([
        "#!/bin/bash",
        f"#SBATCH --job-name={job_name}",
        f"#SBATCH --output={log_dir}/%x-%j.out",
        f"#SBATCH --error={log_dir}/%x-%j.err",
        *[line for line in options if line is not None],
        "",
        f"# Written by XBulk (slurm.watchdog_script). Starts when job array {array_id}",
        "# has ended (sbatch --dependency=afterany): if no task moved the run forward,",
        "# this does. Normally the last task cancels it before it starts.",
        f"LD_LIBRARY_PATH={q(library_path)} {q(str(python))} -m XBulk advance "
        f"--watchdog {array_id} {q(str(config_path))}",
        "exit $?",
        "",
    ])


def check_script(*, options, setup, job_name, report, log_dir, tested_script, run_folder,
                 scratch=None, pw_program=None, python=sys.executable, library_path=None):
    """Text of a job of "XBulk check" (check.py): it tests, ON A COMPUTE NODE,
    what the jobs of a run need, and writes one line per test, "OK ..." or
    "FAIL ...", to the file `report`.

    options:       sbatch options of the job (check.start: those of the
                   tasks, check.task_options, or those of the watchdog), written
                   as #SBATCH lines
    setup:         cluster.setup lines, run first as in a task ([] for the
                   watchdog, which has none): the tests after them see the
                   environment the real job would see (e.g. after "module purge")
    pw_program:    pw.x as written in pw_command (check.pw_program), looked up
                   with "command -v" after setup; None: not tested
    tested_script: a job script given to "sbatch --test-only" from the node:
                   can a job submit the next phase from there?
    run_folder:    must be writable from the node (markers, state.json)
    scratch:       pw.x's outdir parent, must be writable; None: not tested
    python, library_path: as in job_script (the python of "XBulk advance").

    Plain bash, no python needed: the report is written even when python
    itself does not start, which is one of the things tested. It is written
    to report.tmp and renamed at the end (mv in one folder is atomic): a
    report that exists is complete. No "set -e": every test runs.
    """
    if library_path is None:
        library_path = os.environ.get("LD_LIBRARY_PATH", "")
    q = shlex.quote
    tmp = f"{report}.tmp"
    lines = ["#!/bin/bash",
             f"#SBATCH --job-name={job_name}",
             f"#SBATCH --output={log_dir}/%x-%j.out",
             f"#SBATCH --error={log_dir}/%x-%j.err"]
    lines += [line for line in (format_option(k, v) for k, v in options.items())
              if line is not None]
    lines += [
        "",
        "# Written by XBulk (slurm.check_script) for \"XBulk check\": tests on a",
        "# compute node what the jobs of a run need. One line per test in the report.",
        f"report={q(tmp)}",
        ': > "$report"',
        'ok()   { echo "OK    $*" >> "$report"; }',
        'fail() { echo "FAIL  $*" >> "$report"; }',
        "# the first line of a command's error output, for the report",
        'first() { head -n 1 | cut -c 1-300; }',
        f'echo "job $SLURM_JOB_ID on $(hostname), $(date \'+%Y-%m-%d %H:%M:%S\')" >> "$report"',
        "",
    ]
    if setup:
        lines += ["# --- environment of pw.x (cluster.setup), as in a task", *setup, ""]
    if pw_program:
        lines += [
            # not quoted: written as in pw_command, where bash expands it
            # ($HOME/bin/pw.x); one token without spaces (check.pw_program)
            f"if where=$(command -v {pw_program} 2>/dev/null); then",
            '    ok "pw.x found: $where"',
            "else",
            f'    fail "{pw_program} not found after the setup lines (cluster.setup, pw_command)"',
            "fi",
        ]
    lines += [
        "# --- the python of \"XBulk advance\" (after the setup lines, as in a task)",
        f"if out=$(LD_LIBRARY_PATH={q(library_path)} {q(str(python))} -m XBulk --help 2>&1); then",
        f'    ok "python starts XBulk: {python}"',
        "else",
        f'    fail "python cannot start XBulk ({python}): $(echo "$out" | tail -n 1 | cut -c 1-300)"',
        "fi",
        "# --- SLURM from the node: squeue (the watchdog asks it), sbatch (next phase)",
        'if out=$(squeue -h -u "$(id -un)" -o %i 2>&1); then',
        '    ok "squeue works on the node"',
        "else",
        '    fail "squeue fails on the node: $(echo "$out" | first)"',
        "fi",
        f"if out=$(sbatch --test-only {q(str(tested_script))} 2>&1); then",
        '    ok "sbatch accepts a job from the node: $(echo "$out" | first)"',
        "else",
        '    fail "sbatch refuses from the node: $(echo "$out" | first)"',
        "fi",
        "# --- folders: markers and state in the run folder, pw.x's files in the scratch",
    ]
    folders = [("run folder", run_folder)] + ([("scratch", scratch)] if scratch else [])
    for label, folder in folders:
        # $$ (the PID of this shell) outside the quotes, so bash expands it
        probe = f"{q(str(folder))}/.xbulk_check_$$"
        lines += [
            f"if mkdir -p {q(str(folder))} 2>/dev/null && touch {probe} 2>/dev/null "
            f"&& rm -f {probe}; then",
            f'    ok "{label} writable: {folder}"',
            "else",
            f'    fail "{label} not writable from the node: {folder}"',
            "fi",
        ]
    lines += ['mv "$report" ' + q(str(report)), ""]
    return "\n".join(lines)


def test_only(script, run=subprocess.run):
    """sbatch --test-only on a job script: SLURM checks its options (account,
    partition, gres, time, ...) and says when it would start, submitting
    nothing. Returns (True, what sbatch said) or (False, its error). Used by
    check.start (on the login node)."""
    try:
        result = run(["sbatch", "--test-only", str(script)], capture_output=True, text=True,
                     timeout=TIMEOUT, check=False)
    except FileNotFoundError:
        return False, "sbatch not found: is this a SLURM machine?"
    except subprocess.TimeoutExpired:
        return False, f"sbatch did not answer within {TIMEOUT} s"
    # sbatch --test-only writes its answer to stderr, also when it accepts
    said = (result.stderr.strip() or result.stdout.strip()).splitlines()
    return result.returncode == 0, said[0] if said else ""


def submit_single(script, run=subprocess.run, sleep=time.sleep):
    """Submit a job that is not an array (the jobs of "XBulk check") and
    return its id. Used by check.start."""
    return _sbatch(["sbatch", "--parsable", str(script)], run, sleep)


# --------------------------------------------------------- SLURM commands

def _sbatch(command, run, sleep):
    """Run an sbatch command and return the job id. A transient error
    (SlurmError.transient) is tried again after each pause of RETRY_PAUSES;
    any other error, or the last one, is raised. --parsable makes sbatch print
    only "<id>" (or "<id>;<cluster>"). Used by submit_job, submit_watchdog."""
    for pause in RETRY_PAUSES + (None,):
        try:
            output = _call(command, run)
            break
        except SlurmError as error:
            if not error.transient or pause is None:
                raise
            sleep(pause)
    job_id = output.strip().split(";")[0]
    if not job_id.isdigit():
        raise SlurmError(f"sbatch gave no job id: {output!r}")
    return job_id


def submit_job(script, n_tasks, run=subprocess.run, sleep=time.sleep):
    """Submit a job array of n_tasks tasks (0 ... n_tasks - 1) and return its id.
    sleep: time.sleep, or a fake in the tests (pauses between attempts)."""
    if n_tasks < 1:
        raise ValueError("n_tasks must be at least 1")
    return _sbatch(["sbatch", "--parsable", f"--array=0-{n_tasks - 1}", str(script)], run, sleep)


def submit_watchdog(script, array_id, run=subprocess.run, sleep=time.sleep):
    """Submit the watchdog of job array array_id and return its id.
    --dependency=afterany: it starts when every task of the array has ended,
    in any state; --kill-on-invalid-dep=yes: if the array is gone (e.g.
    cancelled by XBulk stop) the watchdog is removed instead of waiting forever."""
    return _sbatch(["sbatch", "--parsable", f"--dependency=afterany:{array_id}",
                    "--kill-on-invalid-dep=yes", str(script)], run, sleep)


def _expand(task_list):
    """Task numbers of a pending array line: "0-3,5%2" -> [0, 1, 2, 3, 5]
    (%2 is the limit of tasks running together, not a task)."""
    tasks = []
    for part in task_list.split("%")[0].split(","):
        first, _, last = part.partition("-")
        tasks += range(int(first), int(last or first) + 1)
    return tasks


def job_states(job_ids, run=subprocess.run, user=None):
    """State of the tasks of the given jobs that SLURM still lists:
    {"123_0": "RUNNING", "123_1": "PENDING", "124": "PENDING", ...}.

    Asked with squeue (decision of 2026-12-11: squeue, not sacct, which needs
    the accounting database and is not configured on every cluster). squeue
    lists only the jobs still in the queue (PENDING, RUNNING, COMPLETING,
    SUSPENDED, ...) and, for a few minutes (MinJobAge), the ones just ended. So:
        A TASK MISSING FROM THE RESULT HAS ENDED (is_finished(None) is True).
    This is safe only because sbatch returns after the controller has stored
    the job (a task just submitted is always listed), and because a failure of
    squeue (controller unreachable, timeout) raises SlurmError instead of
    giving an empty answer that would mean "everything ended".

    squeue options: -h no title line; -r one line per array task (pending
    tasks would otherwise be printed together, as "123_[0-5]"); -u the jobs of
    this user (not -j: squeue fails with "Invalid job id" when a job has left
    the queue, which would look like a broken SLURM); -o the two columns, job
    id (%i: "<array>_<task>", or "<id>" for a single job) and state (%T, in
    full). The jobs of other runs of the user are filtered out here.
    user: whose jobs (default: the user running XBulk, getpass.getuser()).
    Used by orchestrator._step (tasks that died without a marker) and
    orchestrator.status_text (SLURM column, STALLED).
    """
    if not job_ids:
        return {}
    output = _call(["squeue", "-h", "-r", "-u", user or getpass.getuser(),
                    "-o", "%i|%T"], run)
    wanted = set(job_ids)
    states = {}
    for line in output.splitlines():
        if "|" not in line:
            continue
        job, state = (part.strip() for part in line.split("|", 1))
        state = state.split()[0] if state.split() else "UNKNOWN"
        # still grouped (an old squeue without -r): "123_[0-5%2]" -> 123_0 ... 123_5
        pending = re.fullmatch(r"(\d+)_\[(.+)\]", job)
        if pending:
            if pending[1] in wanted:
                for task in _expand(pending[2]):
                    states[f"{pending[1]}_{task}"] = state
        elif job.split("_")[0] in wanted:
            states[job] = state
    return states


def is_finished(state):
    """True if a job in this state will not run any more. None (the job is no
    longer listed by squeue, see job_states) means ended. Used by
    orchestrator._step and orchestrator.status_text."""
    return state is None or state in FINISHED_STATES


def cancel_jobs(job_ids, run=subprocess.run):
    """Cancel the given jobs (all their tasks) with scancel."""
    if job_ids:
        _call(["scancel", *job_ids], run)
