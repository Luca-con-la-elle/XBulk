"""XBulk check: test a cluster before the first run (PLAN.md, section 1).

A run needs, on the LOGIN node, sbatch and squeue (the daemon submits and
watches from there), a python that starts XBulk by itself (the daemon is a
detached process), and a mail command if notify has an address; on the
COMPUTE nodes, pw.x after the setup lines ("module purge" may hide it) and a
run folder and scratch they can write. On a cluster never used before none of
this is known, and a failure would show only in the middle of a run.

"XBulk check file.yaml" tests it, without waiting (CLAUDE.md, "Cluster"):

1. the first call, on the login node, at once:
   - squeue answers;
   - sbatch --test-only accepts the job script of every kind of calculation
     the run will use (its options: account, partition, gres, time, ...);
     nothing is submitted;
   - python starts XBulk in a new, detached process (as the daemon will);
   - a mail command exists (only with notify.email);
   - crontab exists (a NOTE only: it can restart the daemon after a reboot);
   then it submits one small job (slurm.check_script) with the options of the
   scf tasks (10 minutes), which writes a report from the node;
2. every later call shows what is known: the tests of step 1, and the report
   of the job, or that it is still in the queue, or that it ended without a
   report (then its SLURM log says why);
3. "XBulk check --new" removes the old results and starts again.

Everything goes to <run folder>/check/: check.json (what step 1 found, the
id of the job), the scripts, the report, the SLURM logs. The run itself is not
touched: no state.json, nothing of the run is submitted.

Used by cli.py ("XBulk check"). Calls slurm.py (check_script, test_only,
submit_single, job_states, job_script, cancel_jobs) and daemon.py
(find_mailer, status_line).
"""

import json
import re
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

from . import daemon
from .config import ConfigError
from .slurm import (SlurmError, cancel_jobs, check_script, job_script, job_states,
                    submit_single, test_only)

CHECK_FOLDER = "check"     # in the run folder
CHECK_FILE = "check.json"
# Time limit of the job that stands in for a task: the tests take seconds
CHECK_TIME = "00:10:00"


def check_folder(config):
    """<run folder>/check: everything of "XBulk check"."""
    return config.run_folder / CHECK_FOLDER


def pw_program(pw_command):
    """The pw.x program in pw_command, as written ("pw.x", "$HOME/bin/pw.x"),
    or None if there is no token ending in pw.x (then the job does not look
    for it). The program is the token, not the whole command: mpirun is not
    what is missing on a new cluster. Used by start."""
    match = re.search(r"(?:^|\s)(\S*pw\.x)(?=\s|$)", pw_command or "")
    return match[1] if match else None


def kinds_used(config):
    """The kinds of calculation (config.KINDS) this run will submit: scf
    always (sweeps, E(V) without vc_relax); relax with relax; vc-relax and
    vc-relax-shape with vc_relax (phases.phase_list, phases.eos_kind).
    Used by start (one sbatch --test-only per different set of options)."""
    kinds = ["scf"]
    if config.relax:
        kinds.append("relax")
    if config.vc_relax:
        kinds += ["vc-relax", "vc-relax-shape"]
    return kinds


def task_options(config):
    """sbatch options of the job that stands in for a task: those of an scf
    task (the first phase), with CHECK_TIME as time limit (time-min, which
    must not exceed it, dropped). Used by start."""
    options = {k: v for k, v in config.cluster.options("scf").items() if k != "time-min"}
    options["time"] = CHECK_TIME
    return options


def daemon_checks(config, runner=subprocess.run):
    """The login-node tests for the daemon, as report lines:
    - python starts XBulk in a new session with stdin closed, as daemon.start
      launches the daemon ("XBulk daemon status": imports everything, and
      changes nothing);
    - with notify.email, a mail command (daemon.find_mailer);
    - crontab, as a NOTE: with it, "*/10 * * * * XBulk daemon start --quiet"
      restarts the daemon after a logout or a reboot of the login node.
    runner: subprocess.run (a fake in the tests). Used by start."""
    lines = []
    command = [sys.executable, "-m", "XBulk", "daemon", "status"]
    try:
        result = runner(command, capture_output=True, text=True, timeout=120,
                        stdin=subprocess.DEVNULL, start_new_session=True)
        ok, said = result.returncode == 0, (result.stderr or result.stdout).strip()
    except (OSError, subprocess.TimeoutExpired) as error:
        ok, said = False, str(error)
    lines.append(f"OK    python starts XBulk in a detached process: {sys.executable}" if ok
                 else f"FAIL  python cannot start XBulk ({sys.executable}): "
                      f"{said.splitlines()[-1] if said else 'no message'}")
    if config.notify_email:
        mailer = daemon.find_mailer()
        lines.append(f"OK    mail command for notify: {mailer[1]}" if mailer
                     else "FAIL  no mail command (mail, mailx, sendmail): the daemon cannot "
                          f"write to {config.notify_email}")
    cron = shutil.which("crontab")
    lines.append(f"NOTE  crontab available ({cron}): '*/10 * * * * XBulk daemon start --quiet' "
                 "restarts the daemon after a reboot" if cron
                 else "NOTE  no crontab: after a reboot of the login node, restart the daemon "
                      "by hand (XBulk daemon start)")
    return lines


def _now():
    return datetime.now().isoformat(timespec="seconds")


def start(config, run=subprocess.run):
    """The first "XBulk check": tests on the login node, then the job.
    Returns the text to print (show). Raises ConfigError if the cluster
    section cannot submit anything (missing time or pw_command)."""
    missing = config.cluster.missing_for_submit()
    if missing:
        raise ConfigError(f"cannot submit: give {', '.join(missing)} in the YAML")
    folder = check_folder(config)
    folder.mkdir(parents=True, exist_ok=True)
    record = {"started": _now(), "login": [], "jobs": {}}
    login = record["login"]

    # 1. squeue on the login node (status, XBulk run)
    try:
        job_states(["0"], run)
        login.append("OK    squeue works on the login node")
    except SlurmError as error:
        login.append(f"FAIL  squeue: {error}")

    # 2. sbatch --test-only of the scripts the run will submit, one per
    #    different set of options (sbatch_by_kind may change them per kind)
    scripts = {}
    for kind in kinds_used(config):
        options = config.cluster.options(kind)
        key = json.dumps(options, sort_keys=True)
        if key in scripts:
            scripts[key][1].append(kind)
            continue
        path = folder / f"test_{kind}.sh"
        path.write_text(job_script(config.cluster, job_name=f"{config.prefix}_check",
                                   workdir=folder, names=["check"], log_dir=folder,
                                   kind=kind))
        scripts[key] = (path, [kind])
    for path, kinds in scripts.values():
        accepted, said = test_only(path, run)
        login.append(f"{'OK  ' if accepted else 'FAIL'}  sbatch --test-only, job of "
                     f"{', '.join(kinds)}: {said}")
    # 3. what the daemon needs on this node: python on its own, mail, crontab
    login += daemon_checks(config)

    # 4. the job of the test: where the tasks run (with setup and pw.x)
    path = folder / "check_task.sh"
    path.write_text(check_script(
        options=task_options(config), setup=list(config.cluster.setup),
        job_name=f"{config.prefix}_check_task", report=folder / "report_task.txt",
        log_dir=folder, run_folder=config.run_folder, scratch=config.scratch_folder,
        pw_program=pw_program(config.cluster.pw_command)))
    try:
        record["jobs"]["task"] = {"id": submit_single(path, run), "script": str(path)}
    except SlurmError as error:
        record["jobs"]["task"] = {"id": None, "error": str(error)}
    if pw_program(config.cluster.pw_command) is None:
        login.append("NOTE  no pw.x in pw_command: the job does not look for it")
    (folder / CHECK_FILE).write_text(json.dumps(record, indent=1))
    return show(config, run)


def show(config, run=subprocess.run):
    """The text of "XBulk check" once started: the login tests, and for each
    job its report, or where it is. Used by start and cli.py."""
    folder = check_folder(config)
    record = json.loads((folder / CHECK_FILE).read_text())
    lines = [f"check of the cluster for {config.prefix}, started {record['started']} "
             f"(files in {folder})", "", "login node:"]
    lines += ["  " + line for line in record["login"]]
    lines.append("  " + daemon.status_line())     # informative: not a test
    ids = [job["id"] for job in record["jobs"].values() if job.get("id")]
    try:
        live = job_states(ids, run)
    except SlurmError as error:
        live = None
        lines.append(f"  (squeue not available now: {error})")
    for role, job in record["jobs"].items():
        lines += ["", "compute node, where the tasks run (pw.x):"]
        report = folder / f"report_{role}.txt"
        if job.get("id") is None:
            lines.append(f"  FAIL  the check job could not be submitted: {job['error']}")
        elif report.exists():
            lines += ["  " + line for line in report.read_text().splitlines()]
        elif live is None or job["id"] in live:
            state = "?" if live is None else live[job["id"]]
            lines.append(f"  job {job['id']} is {state}: XBulk check again later")
        else:
            lines.append(f"  FAIL  job {job['id']} ended without a report: see "
                         f"{folder}/{config.prefix}_check_{role}-{job['id']}.err and .out")
    # the tests that failed: lines that start with FAIL (not the word inside
    # a message of SLURM)
    failures = sum(line.strip().startswith("FAIL") for line in lines)
    waiting = any(job.get("id") and not (folder / f"report_{role}.txt").exists()
                  and (live is None or job["id"] in live)
                  for role, job in record["jobs"].items())
    lines.append("")
    if failures:
        lines.append(f"{failures} problem(s): fix them, then XBulk check --new")
    elif waiting:
        lines.append("no problem so far; the jobs above have not run yet")
    else:
        lines.append("everything works: XBulk run to start the run")
    return "\n".join(lines)


def check(config, new=False, run=subprocess.run):
    """"XBulk check [--new]": start the check (first time, or with new), or
    show it. Used by cli.py."""
    folder = check_folder(config)
    if new and folder.exists():
        record = folder / CHECK_FILE
        if record.exists():
            # jobs of the old check still in the queue would write old reports
            ids = [job["id"] for job in json.loads(record.read_text())["jobs"].values()
                   if job.get("id")]
            try:
                cancel_jobs(ids, run)
            except SlurmError:
                pass
        shutil.rmtree(folder)
    if (folder / CHECK_FILE).exists():
        return show(config, run)
    return start(config, run)
