"""SLURM: the job script of a run, submission of job arrays, the queue, scancel.

The job script is the user's "cluster" block (config.Config.cluster), the same
for the whole run, written once to <run folder>/job.sh (write_job_script).
XBulk adds only two lines, right after the #SBATCH lines:

    XBULK_NAME=$(echo "$XBULK_NAMES" | cut -d: -f$((SLURM_ARRAY_TASK_ID+1)))
    cd "$XBULK_NAME"

Every group of calculations (the points of a sweep, a relax) is ONE job array
(submit): task i runs calculation i. sbatch gets the names of the group in the
variable XBULK_NAMES (--export=ALL,XBULK_NAMES=name0:name1:...) and the phase
folder as working folder (--chdir); task i picks name i, enters its folder
<phase folder>/<name>/ and runs the user's pw.x line, which reads
$XBULK_NAME.pwi and writes $XBULK_NAME.pwo. SLURM's own output of task i is
<phase folder>/slurm-<job>_<i>.out (sbatch opens it before the script runs,
so it cannot be inside the task's folder).

Engine mlip (user, 2026-12-22): job.sh is mlip.cluster (header and setup only)
with the line of mlip_command at its end, and every group is an array of ONE
task (submit, one_task) that computes all its calculations in one process.

Job states come from squeue only, never sacct (the user's choice, 2026-12-11):
a task that squeue no longer lists has ended (whether it went well is read in
its .pwo); a squeue that fails raises SlurmError, never an empty answer, so a
running task is never taken for ended.

Every function takes `run` (default subprocess.run) so the tests can play
SLURM. Used by workflow.py (submit, find, task_state, task_report, start_failure),
daemon.beat (queue, once per beat for all runs) and cli.py (write_job_script, queue
and cancel).
"""

import getpass
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path

JOB_SCRIPT = "job.sh"

# The two lines XBulk adds to the user's script (see the module docstring).
# SLURM_ARRAY_TASK_ID counts from 0, cut counts fields from 1.
TASK_LINES = ('XBULK_NAME=$(echo "$XBULK_NAMES" | cut -d: -f$((SLURM_ARRAY_TASK_ID+1)))\n'
              'cd "$XBULK_NAME"\n')

# Seconds squeue and scancel may take before they count as failed.
TIMEOUT = 60
# The same for sbatch, longer: a sbatch that is only slow may have given the job to SLURM
# (prove_XSurf/limits/surf_Fe_001, 2026-12-29: the same sweep submitted twice). What was
# sent is in the log before sbatch is called, and find looks for the job.
SBATCH_TIMEOUT = 120

# Seconds by which the clock of the file system may be behind this machine's (find).
CLOCK_SKEW = 60

# The line of "sbatch --parsable" with the job id: "<id>" or "<id>;<cluster>".
# re.M: ^ and $ match at every line. Used by submit.
JOB_ID = re.compile(r"^\s*(\d+)(?:;\S*)?\s*$", re.M)


class SlurmError(RuntimeError):
    """A SLURM command failed (sbatch refused the job, squeue not found, ...).
    The message contains what SLURM printed."""


def job_environment():
    """The environment for sbatch: this process's, without the thread variables
    that XBulk/__init__.py set for the package itself (XBulk.THREAD_VARIABLES_SET;
    a value the user had set is kept). sbatch --export=ALL passes it to the
    jobs, whose threads are the job script's business. Used by submit."""
    from . import THREAD_MARK, THREAD_VARIABLES_SET
    drop = set(THREAD_VARIABLES_SET) | {THREAD_MARK}
    return {k: v for k, v in os.environ.items() if k not in drop}


def _call(command, run, env=None, timeout=TIMEOUT):
    """Run a SLURM command and return its standard output; SlurmError if it
    fails or does not answer within `timeout` seconds. env: the environment of the
    command (None: this process's). Used by submit, queue, cancel."""
    try:
        extra = {"env": env} if env is not None else {}
        done = run(command, capture_output=True, text=True, timeout=timeout, **extra)
    except FileNotFoundError:
        raise SlurmError(f"{command[0]} not found: is this a SLURM machine?") from None
    except subprocess.TimeoutExpired:
        raise SlurmError(f"{command[0]} did not answer within {timeout} s") from None
    if done.returncode != 0:
        error = (done.stderr or done.stdout or "").strip()
        raise SlurmError(f"{' '.join(command)} failed: {error}")
    return done.stdout


def mlip_command(config):
    """The line XBulk adds at the end of the job script with engine mlip (user,
    2026-12-22): "<launcher> <python> -m XBulk.mlip". The python is the one
    running XBulk now (sys.executable: the python of XBulk's virtual
    environment, where mace is installed), so the job never depends on which
    python the node has; launcher = mlip.launcher (config.Config.launcher), e.g.
    "srun" or "time srun", or nothing. The user writes only the header and the
    setup (module load, export) in mlip.cluster. shlex.quote: a path with spaces
    stays one word. Used by write_job_script."""
    command = f"{shlex.quote(sys.executable)} -m XBulk.mlip"
    return f"{config.launcher} {command}".strip()


def job_script(cluster, command=None):
    """The text of job.sh.

    pw.x (command None): the user's script with TASK_LINES after its header. The
    header is the first lines that are comments or empty: the "#!" line and the
    #SBATCH lines, which sbatch reads only BEFORE the first command. So the two
    lines go right after it, before the user's first command.
    engine mlip (command = mlip_command): the user's script, then the command as
    its last line. No TASK_LINES: the one task of the job computes every
    calculation of the group (mlip.main reads XBULK_NAMES) in the phase folder,
    its working folder (--chdir).
    Used by write_job_script."""
    lines = cluster.splitlines(keepends=True)
    if lines and not lines[-1].endswith("\n"):
        lines[-1] += "\n"
    if command is not None:
        return "".join(lines) + command + "\n"
    header = 0
    while header < len(lines) and (not lines[header].strip()
                                   or lines[header].lstrip().startswith("#")):
        header += 1
    return "".join(lines[:header]) + TASK_LINES + "".join(lines[header:])


def write_job_script(config):
    """Write <run folder>/job.sh (job_script of config.Config.cluster, with the
    command of mlip_command for engine mlip) and return its path. Written by
    "XBulk run" (cli.cmd_run), and the same for every job of the run."""
    path = Path(config.run_folder) / JOB_SCRIPT
    path.parent.mkdir(parents=True, exist_ok=True)
    command = mlip_command(config) if config.engine == "mlip" else None
    path.write_text(job_script(config.cluster, command))
    return path


def submit(script, folder, job_name, names, run=subprocess.run, one_task=False):
    """Submit one job array, task i = calculation names[i], and return its id.
    one_task (engine mlip): an array of ONE task (--array=0-0) that computes
    every name (mlip.main, the model loaded once); an array and not a plain job,
    so that squeue still shows "<job>_0" and task_state, task_report and the log
    ("SUBMIT <job>_0" for every name) work as for pw.x.

    script:   path of job.sh (write_job_script)
    folder:   the phase folder; each name has its subfolder there, with
              <name>.pwi already written
    job_name: shown by squeue, e.g. "XB_Au_1_ecut_0"
    names:    calculation names (workflow.Calc.name): letters, digits,
              "_", "-", ".", so ":" can separate them and "," (the separator
              of --export) never appears
    --parsable makes sbatch print "<id>" (or "<id>;<cluster>"). Some clusters
    print more: leonardo (CINECA) adds "sbatch: no partition specified, using
    default partition ..." and "sbatch: no gres/tmpfs specified ..." (on stderr
    in principle, but a wrapper may put them on stdout). So the id is the LAST
    line that is only a number (JOB_ID); none: SlurmError with what sbatch
    printed, never a wrong id (squeue would never find it and the task would
    look ended).
    """
    names = list(names)
    last = 0 if one_task else len(names) - 1
    output = _call(["sbatch", "--parsable", f"--array=0-{last}",
                    f"--job-name={job_name}", f"--chdir={folder}",
                    f"--export=ALL,XBULK_NAMES={':'.join(names)}", str(script)], run,
                   env=job_environment(), timeout=SBATCH_TIMEOUT)
    ids = JOB_ID.findall(output)
    if not ids:
        raise SlurmError(f"sbatch gave no job id: {output.strip()!r}")
    return ids[-1]


def queue(run=subprocess.run, user=None):
    """{"<job>_<task>": state} for every job of the user in the queue.

    squeue -h (no header) -r (one line per array task, also pending ones)
    -u <user> -o "%i|%T" (job id, state). A pending array that squeue still
    shows as "<job>_[0-3]" is expanded into its tasks. A single job (not an
    array) would be "<job>": XBulk only submits arrays.
    Its answer goes to task_state; called once per beat by daemon.beat."""
    user = user or os.environ.get("USER") or getpass.getuser()
    states = {}
    for line in _call(["squeue", "-h", "-r", "-u", user, "-o", "%i|%T"], run).splitlines():
        if "|" not in line:
            continue
        job, state = (part.strip() for part in line.split("|", 1))
        for task in _expand(job):
            states[task] = state
    return states


def find(job_name, folder, since, newest, run=subprocess.run, user=None):
    """The id of a job array that sbatch may have submitted without telling us, or None.

    job_name: its name (workflow.job_name), as squeue knows it; folder: its phase folder;
    since: the datetime of its SENDING line; newest: the highest job id the run had logged
    before that line (log.Sending). SLURM's ids grow, so only a higher one can be it.
    In the queue it is found by name; already ended, by SLURM's own output in the phase
    folder (slurm-<job>_<task>.out), written after `since` (CLOCK_SKEW apart).
    Two candidates: the first one. A squeue that fails raises SlurmError: nobody knows.
    Used by workflow.confirm."""
    user = user or os.environ.get("USER") or getpass.getuser()
    shown = _call(["squeue", "-h", "-u", user, f"--name={job_name}", "-o", "%i"], run)
    jobs = {line.strip().partition("_")[0] for line in shown.splitlines()}
    oldest = since.timestamp() - CLOCK_SKEW
    for path in Path(folder).glob("slurm-*_*.out"):
        if path.stat().st_mtime >= oldest:
            jobs.add(path.name[len("slurm-"):].partition("_")[0])
    new = [int(job) for job in jobs if job.isdigit() and int(job) > newest]
    return str(min(new)) if new else None


def _expand(job):
    """"123_[0-2,5]" -> ["123_0", "123_1", "123_2", "123_5"]; anything else
    as it is (the limit "%4" of a pending array is dropped). Used by queue."""
    if "_[" not in job:
        return [job]
    base, tasks = job.split("_[", 1)
    result = []
    for part in tasks.rstrip("]").split("%")[0].split(","):
        first, _, last = part.partition("-")
        result += [f"{base}_{i}" for i in range(int(first), int(last or first) + 1)]
    return result


def task_state(states, job_id, task):
    """State of task `task` of job array `job_id` in a queue() answer, or None
    if it is not in the queue any more: it has ended (well or not: its .pwo
    says)."""
    return states.get(f"{job_id}_{task}")


# Lines of SLURM's own output of a task (slurm-<job>_<task>.out) that say why a
# task ended badly: SLURM's messages (time limit, cancel, memory, node), the
# MPI launcher's, and the signals of a crash. The module loads and pw.x's
# floating-point warnings ("Warning: ieee_inexact is signaling") never match.
TROUBLE = re.compile(r"CANCELLED|TIME LIMIT|oom[-_ ]kill|out of memory|NODE[ _]FAIL|PREEMPT"
                     r"|slurmstepd: error|srun: error|exited on signal|Segmentation fault"
                     r"|SIGSEGV|Bus error|Killed|core dumped|error", re.I)


def task_report(folder, job, task):
    """The last line of <folder>/slurm-<job>_<task>.out that says why the task
    ended badly (TROUBLE), shortened to 200 characters, or None (no file, or
    nothing there). Added to the FAILED line of a calculation without JOB
    DONE or without output (workflow.Replay.group; 2026-12-16)."""
    path = Path(folder) / f"slurm-{job}_{task}.out"
    if not path.exists():
        return None
    lines = [line.strip() for line in path.read_text(errors="replace").splitlines()
             if TROUBLE.search(line)]
    return lines[-1][:200] if lines else None


# A pw.x that never started because MPI could not start (or its node died): what SLURM's
# output of the task says. Looked for only when the .pwo is empty: pw.x's own crashes
# (MPI_ABORT) come after its first lines, and never match.
NOT_STARTED = re.compile(r"PMIX ERROR: [\w-]+|MPI_Init\w*|NODE[ _]FAIL\w*", re.I)
# The node: "[lrdn2354.leonardo.local:2675723] PMIX ERROR ..." (Open MPI) or
# "*** JOB 621896 ON lrdn2354 CANCELLED AT ..." (SLURM)
NODE = re.compile(r"^\[([\w-]+)[\w.-]*:\d+\]|\bON ([\w-]+) CANCELLED", re.M)


def start_failure(folder, job, task):
    """(why, advice) if <folder>/slurm-<job>_<task>.out says that pw.x never started
    (NOT_STARTED: a bad node, usually, not a result of the calculation), else None.
    why goes in the log and in <prefix>_failed.txt, advice only in the latter: nothing is
    tried again by itself (user, 2026-12-30). First seen in prove_XSurf/limits: 4 runs
    stopped by the nodes lrdn2354 and lrdn3305. Used by workflow.Replay.group, for a
    calculation whose .pwo is missing or empty."""
    path = Path(folder) / f"slurm-{job}_{task}.out"
    text = path.read_text(errors="replace") if path.exists() else ""
    said = NOT_STARTED.search(text)
    if said is None:
        return None
    where = NODE.search(text)
    node = where and (where[1] or where[2])
    what = "the node failed" if said[0].upper().startswith("NODE") else "MPI failed to start"
    why = f"pw.x never started: {what}" + (f" on node {node}" if node else "") + f" ({said[0]})"
    exclude = f"#SBATCH --exclude={node}" if node else "#SBATCH --exclude=<node>"
    return why, (f"not a result of the calculation. If it is always this node: {exclude} and run "
                 "again;\nif it happens on every node: look at the job script")


def cancel(job_ids, run=subprocess.run):
    """scancel the given jobs (all their tasks). Used by "XBulk stop" (cli.cmd_stop)."""
    job_ids = [str(j) for j in job_ids]
    if job_ids:
        _call(["scancel"] + job_ids, run)
