"""XBulk check: test a cluster before the first run (PLAN.md, section 1).

A run needs more than pw.x: its jobs must submit the next phase (sbatch from a
compute node), the watchdog must ask squeue, the python of XBulk must start
after the setup lines ("module purge" may break it), and the run folder and
the scratch must be writable from the nodes. On a cluster never used before
none of this is known, and a failure would show only in the middle of a run.

"XBulk check file.yaml" tests it, without waiting (CLAUDE.md, "Cluster"):

1. the first call, on the login node, at once:
   - squeue answers;
   - sbatch --test-only accepts the job script of every kind of calculation
     the run will use (its options: account, partition, gres, time, ...) and
     the script of the watchdog; nothing is submitted;
   then it submits two small jobs (slurm.check_script), each of which writes
   a report: one with the options of the tasks (it runs where pw.x and the
   advance of the tasks run; the time is cut to 10 minutes) and one with the
   options of the watchdog (if enabled), where "XBulk advance --watchdog" runs;
2. every later call shows what is known: the tests of step 1, and the report
   of each job, or that it is still in the queue, or that it ended without
   a report (then its SLURM log says why);
3. "XBulk check --new" removes the old results and starts again.

Everything goes to <run folder>/check/: check.json (what step 1 found, the
ids of the jobs), the scripts, the reports, the SLURM logs. The run itself is
not touched: no state.json, nothing of the run is submitted.

Used by cli.py ("XBulk check"). Calls slurm.py (check_script, test_only,
submit_single, job_states, job_script, watchdog_script, cancel_jobs).
"""

import json
import re
import shutil
import subprocess
from datetime import datetime
from pathlib import Path

from .config import ConfigError
from .slurm import (SlurmError, cancel_jobs, check_script, job_script, job_states,
                    submit_single, test_only, watchdog_script)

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


def _now():
    return datetime.now().isoformat(timespec="seconds")


def start(config, run=subprocess.run):
    """The first "XBulk check": tests on the login node, then the two jobs.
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
                                   workdir=folder, names=["check"],
                                   config_path=config.run_folder, log_dir=folder, kind=kind))
        scripts[key] = (path, [kind])
    for path, kinds in scripts.values():
        accepted, said = test_only(path, run)
        login.append(f"{'OK  ' if accepted else 'FAIL'}  sbatch --test-only, job of "
                     f"{', '.join(kinds)}: {said}")
    watchdog = config.cluster.watchdog_options()
    if watchdog is not None:
        path = folder / "test_watchdog.sh"
        path.write_text(watchdog_script(config.cluster, job_name=f"{config.prefix}_check",
                                        array_id="0", config_path=config.run_folder,
                                        log_dir=folder))
        accepted, said = test_only(path, run)
        login.append(f"{'OK  ' if accepted else 'FAIL'}  sbatch --test-only, watchdog: {said}")
    # the script the nodes give to sbatch --test-only: the first one above
    tested = next(iter(scripts.values()))[0]

    # 3. the two jobs: where the tasks run (with setup and pw.x), and where
    #    the watchdog runs (no setup, as in slurm.watchdog_script)
    roles = {"task": (task_options(config), list(config.cluster.setup),
                      pw_program(config.cluster.pw_command), config.scratch_folder)}
    if watchdog is not None:
        roles["watchdog"] = (watchdog, [], None, None)
    for role, (options, setup, program, scratch) in roles.items():
        path = folder / f"check_{role}.sh"
        path.write_text(check_script(
            options=options, setup=setup, job_name=f"{config.prefix}_check_{role}",
            report=folder / f"report_{role}.txt", log_dir=folder, tested_script=tested,
            run_folder=config.run_folder, scratch=scratch, pw_program=program))
        try:
            record["jobs"][role] = {"id": submit_single(path, run), "script": str(path)}
        except SlurmError as error:
            record["jobs"][role] = {"id": None, "error": str(error)}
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
    ids = [job["id"] for job in record["jobs"].values() if job.get("id")]
    try:
        live = job_states(ids, run)
    except SlurmError as error:
        live = None
        lines.append(f"  (squeue not available now: {error})")
    for role, job in record["jobs"].items():
        where = "where the tasks run (pw.x)" if role == "task" else "where the watchdog runs"
        lines += ["", f"compute node, {where}:"]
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
