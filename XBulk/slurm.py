"""Talk to SLURM: write the job script of a phase, submit it, read job states.

One phase of the sequence (e.g. the cutoff sweep) is ONE job array: task i
runs calculation number i. Each task runs pw.x and writes a marker file
<name>.end with pw.x's exit code, and nothing else: the XBulk daemon, on the
login node, sees the markers and moves the run forward (daemon.py,
orchestrator.py; PLAN.md, section 1). So the compute nodes need neither
python nor sbatch, and every SLURM command of this module runs on the login
node.

Every function that calls a SLURM command takes run=subprocess.run: the tests
pass a fake one, so SLURM is never needed to run pytest.

Who uses this module: orchestrator.py: job_script, submit_job, job_states,
find_job, cancel_jobs, is_finished, option_scripts, test_only; check.py:
check_script, option_scripts, test_only, submit_single, job_states, cancel_jobs. The cluster settings come from
config.Cluster (checked by cluster.read_cluster against data/sbatch_options.yaml);
each "#SBATCH" line is written by sbatch_keys.format_option.
"""

import getpass
import json
import re
import shlex
import subprocess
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
# controller busy or unreachable for a moment), so that a cycle of the daemon
# does not fail for a hiccup of the scheduler. At most ~40 s more.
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

def job_script(cluster, *, job_name, workdir, names, log_dir, kind=None):
    """Text of the job-array script of one phase.

    cluster:     config.Cluster (sbatch options, setup lines, pw_command)
    kind:        the kind of calculation of every task (qe_input.CALCULATIONS):
                 the job gets cluster.options(kind), i.e. cluster.sbatch with
                 the entries of cluster.sbatch_by_kind for that kind. None:
                 cluster.sbatch alone.
    job_name:    e.g. "Au_3f9a1c_001_cutoff" (seen in squeue)
    workdir:     folder of the phase, with the <name>.pwi files
    names:       calculation names, in task order: task i runs names[i]
    log_dir:     folder of the SLURM logs (%x = job name, %A = array id, %a = task)

    Each task: setup lines, pw.x on its input, the marker <name>.end with
    pw.x's exit code, and it ends with that code (a failed pw.x shows as a
    FAILED task in SLURM). The marker is written whatever pw.x did: the
    daemon reads the output and decides (restart, failure, ...). No python
    runs here. Paths and names are quoted with shlex.quote.
    Used by orchestrator._submit, option_scripts, examples/write_test_input.py.
    """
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
        "# --- the calculation; the marker tells the XBulk daemon this task has ended",
        f'{cluster.pw_command} -input "$name.pwi" > "$name.pwo"',
        "code=$?",
        'echo $code > "$name.end"',
        "exit $code",
        "",
    ]
    return "\n".join(lines)


def check_script(*, options, setup, job_name, report, log_dir, run_folder, scratch=None,
                 pw_program=None):
    """Text of the job of "XBulk check" (check.py): it tests, ON A COMPUTE NODE,
    what the jobs of a run need, and writes one line per test, "OK ..." or
    "FAIL ...", to the file `report`. Since the daemon (2026-12-11) a task only
    runs pw.x and writes its marker, so that is all there is to test: no
    python and no SLURM command run on the nodes.

    options:    sbatch options of the job (check.task_options: those of an scf
                task, with 10 minutes), written as #SBATCH lines
    setup:      cluster.setup lines, run first as in a task: the tests after them
                see the environment the real job would see (e.g. after "module purge")
    pw_program: pw.x as written in pw_command (check.pw_program), looked up with
                "command -v" after setup; None: not tested
    run_folder: must be writable from the node (outputs, markers)
    scratch:    pw.x's outdir parent, must be writable; None: not tested

    Plain bash. The report is written to report.tmp and renamed at the end (mv
    in one folder is atomic): a report that exists is complete. No "set -e":
    every test runs. Used by check.start.
    """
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
    lines += ["# --- folders: outputs and markers in the run folder, pw.x's files in the scratch"]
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


def option_scripts(cluster, kinds, folder, job_name):
    """Write the job scripts that sbatch --test-only will read: one per
    DIFFERENT set of sbatch options among these kinds (sbatch_by_kind may
    change them per kind; kinds with the same options share one script).
    The scripts are those of a real phase (job_script, one task "check"), so
    SLURM sees exactly the options the run will submit.

    cluster: config.Cluster; kinds: e.g. phases.kinds_used(config);
    folder:  where the scripts go (test_<kind>.sh, <kind> = the first kind
             with those options); job_name: the name written in them.
    Returns [(path, [kinds])], in the order of kinds. Used by check.start and
    orchestrator._test_options."""
    scripts = {}
    for kind in kinds:
        # json.dumps with sort_keys: the same options give the same text, in
        # any order (a dict cannot be a key of another dict)
        key = json.dumps(cluster.options(kind), sort_keys=True)
        if key in scripts:
            scripts[key][1].append(kind)
            continue
        path = folder / f"test_{kind}.sh"
        path.write_text(job_script(cluster, job_name=job_name, workdir=folder,
                                   names=["check"], log_dir=folder, kind=kind))
        scripts[key] = (path, [kind])
    return list(scripts.values())


def test_only(script, run=subprocess.run):
    """sbatch --test-only on a job script: SLURM checks its options (account,
    partition, gres, time, the combinations of options, ...) and says when it
    would start, submitting nothing. Returns (True, what sbatch said) or
    (False, its error). Used by check.start and orchestrator._test_options
    (on the login node)."""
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
    only "<id>" (or "<id>;<cluster>"). Used by submit_job, submit_single."""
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


def _expand(task_list):
    """Task numbers of a pending array line: "0-3,5%2" -> [0, 1, 2, 3, 5]
    (%2 is the limit of tasks running together, not a task)."""
    tasks = []
    for part in task_list.split("%")[0].split(","):
        first, _, last = part.partition("-")
        tasks += range(int(first), int(last or first) + 1)
    return tasks


def _queue(run, user=None):
    """Every job of the user that squeue lists, one entry per array task:
    [(job id, job name, state), ...], e.g. ("123_0", "Au_001_cutoff", "RUNNING").

    squeue options: -h no title line; -r one line per array task (pending
    tasks would otherwise be printed together, as "123_[0-5]": expanded here
    anyway, for an old squeue); -u the jobs of this user (not -j: squeue fails
    with "Invalid job id" when a job has left the queue, which would look like
    a broken SLURM); -o three columns: job id (%i: "<array>_<task>", or "<id>"),
    job name (%j) and state (%T, in full). The name sits between the first and
    the last "|", so a "|" inside a name of another job does no harm.
    One command, always the same: the daemon asks it once per cycle
    (daemon.CachedRun). Used by job_states and find_job."""
    output = _call(["squeue", "-h", "-r", "-u", user or getpass.getuser(),
                    "-o", "%i|%j|%T"], run)
    rows = []
    for line in output.splitlines():
        parts = [part.strip() for part in line.split("|")]
        if len(parts) < 2:
            continue
        job, name, state = parts[0], "|".join(parts[1:-1]), parts[-1]
        state = state.split()[0] if state.split() else "UNKNOWN"
        # still grouped: "123_[0-5%2]" -> 123_0 ... 123_5
        pending = re.fullmatch(r"(\d+)_\[(.+)\]", job)
        if pending:
            rows += [(f"{pending[1]}_{task}", name, state) for task in _expand(pending[2])]
        else:
            rows.append((job, name, state))
    return rows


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
    The jobs of other runs of the user are filtered out here (_queue lists
    them all). user: whose jobs (default: the user running XBulk).
    Used by orchestrator._step (tasks that died without a marker),
    status.status_text (SLURM column) and check.py.
    """
    if not job_ids:
        return {}
    wanted = set(job_ids)
    return {job: state for job, _, state in _queue(run, user) if job.split("_")[0] in wanted}


def find_job(job_name, run=subprocess.run, user=None):
    """The id of the job (array) of the user with this name that squeue still
    lists, or None. XBulk gives every submission a name of its own
    (<prefix>_<tag>_<nnn>_<phase>, orchestrator._submit), so the name finds a job
    that was submitted but whose id was never saved (the daemon killed right
    after sbatch). Used by orchestrator._recover."""
    for job, name, _ in _queue(run, user):
        if name == job_name:
            return job.split("_")[0]
    return None


def is_finished(state):
    """True if a job in this state will not run any more. None (the job is no
    longer listed by squeue, see job_states) means ended. Used by
    orchestrator._step and status.status_text."""
    return state is None or state in FINISHED_STATES


def cancel_jobs(job_ids, run=subprocess.run):
    """Cancel the given jobs (all their tasks) with scancel."""
    if job_ids:
        _call(["scancel", *job_ids], run)
