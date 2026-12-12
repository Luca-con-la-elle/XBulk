"""Tests of XBulk/check.py ("XBulk check") and of slurm.check_script.

SLURM is faked (FakeSlurm). The script of the check jobs is also RUN, with
bash, as SLURM would run it on a node: a fake pw.x program
in a folder put first in PATH stands in for the cluster's, so the
report is written by the real script.
"""

import json
import os
import subprocess

import pytest

from XBulk.check import CHECK_FILE, check, check_folder, pw_program, task_options
from XBulk.cli import main
from XBulk.config import load_config
from XBulk.phases import kinds_used


class FakeSlurm:
    """subprocess.run for check.py: squeue lists the jobs in self.queue;
    sbatch --test-only accepts (or refuses, with refuse_test); sbatch
    --parsable gives ids 500, 501, ...; scancel empties the queue."""

    def __init__(self, refuse_test=False):
        self.commands, self.queue, self.next_id = [], {}, 500
        self.refuse_test = refuse_test

    def __call__(self, command, **kwargs):
        self.commands.append(command)
        out, err, code = "", "", 0
        if command[0] == "squeue":
            out = "".join(f"{job}|{state}\n" for job, state in self.queue.items())
        elif command[:2] == ["sbatch", "--test-only"]:
            if self.refuse_test:
                err, code = "sbatch: error: Invalid account or account/partition combination", 1
            else:
                err = "sbatch: Job 77 to start at 2026-12-11T18:00:00 using 8 processors"
        elif command[0] == "sbatch":
            out = f"{self.next_id}\n"
            self.queue[str(self.next_id)] = "PENDING"
            self.next_id += 1
        elif command[0] == "scancel":
            for job in command[1:]:
                self.queue.pop(job, None)
        return subprocess.CompletedProcess(command, code, out, err)


@pytest.fixture
def config(make_yaml):
    """The run of conftest.RUN_YAML, with a setup line bash can run."""
    def change(data):
        data["cluster"]["setup"] = ["export XBULK_CHECK_SETUP=1"]
    return load_config(make_yaml(change))


def fake_programs(folder, pw=True):
    """Programs that stand in for the cluster's (first in PATH): only pw.x,
    the one thing the node needs (pw=False: missing)."""
    folder.mkdir()
    programs = {"pw.x": "exit 0"} if pw else {}
    for name, body in programs.items():
        path = folder / name
        path.write_text(f"#!/bin/bash\n{body}\n")
        path.chmod(0o755)
    return folder


def run_node_script(script, programs):
    """Run a check script as SLURM would on a node (with the fake programs)."""
    env = {**os.environ, "PATH": f"{programs}:{os.environ['PATH']}", "SLURM_JOB_ID": "500"}
    subprocess.run(["bash", str(script)], env=env, check=True, capture_output=True)


# ------------------------------------------------------------- small pieces

@pytest.mark.parametrize("command, program", [
    ("mpirun -np $SLURM_NTASKS --map-by socket:PE=8 pw.x -nk 1", "pw.x"),
    ("srun $HOME/qe/bin/pw.x -nk 2", "$HOME/qe/bin/pw.x"),
    ("pw.x", "pw.x"),
    ("mpirun ./my_code -nk 1", None),
    ("mpirun pw.xyz", None)])
def test_pw_program(command, program):
    assert pw_program(command) == program


def test_kinds_and_task_options(make_yaml):
    """One test-only per kind the run uses; the job standing in for a task
    keeps the options of an scf task, with 10 minutes."""
    plain = load_config(make_yaml())
    assert kinds_used(plain) == ["scf"]
    both = load_config(make_yaml(lambda d: d.update(relax=True, vc_relax=True), name="b.yaml"))
    assert kinds_used(both) == ["scf", "relax", "vc-relax", "vc-relax-shape"]
    assert task_options(plain) == {"account": "ABC", "time": "00:10:00"}


# --------------------------------------------------------------- the check

def test_first_call_tests_login_and_submits_the_job(config):
    slurm = FakeSlurm()
    text = check(config, run=slurm)
    folder = check_folder(config)
    record = json.loads((folder / CHECK_FILE).read_text())
    assert record["jobs"]["task"]["id"] == "500" and list(record["jobs"]) == ["task"]
    assert "OK    squeue works on the login node" in text
    assert "OK    sbatch --test-only, job of scf: sbatch: Job 77" in text
    assert "job 500 is PENDING" in text and "have not run yet" in text
    # the task job: the options of the tasks, 10 minutes, the setup lines, pw.x
    task = (folder / "check_task.sh").read_text()
    assert "#SBATCH --account=ABC" in task and "#SBATCH --time=00:10:00" in task
    assert "export XBULK_CHECK_SETUP=1" in task and "command -v pw.x" in task
    result = subprocess.run(["bash", "-n", str(folder / "check_task.sh")],
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    # nothing of the run itself
    assert not (config.run_folder / "state.json").exists()


def test_reports_of_the_nodes(config, tmp_path):
    """The scripts run "on a node": every test OK, then the reports are shown."""
    slurm = FakeSlurm()
    check(config, run=slurm)
    programs = fake_programs(tmp_path / "bin")
    folder = check_folder(config)
    run_node_script(folder / "check_task.sh", programs)
    slurm.queue.clear()                                  # the job has ended
    text = check(config, run=slurm)
    task = (folder / "report_task.txt").read_text()
    assert "OK    pw.x found" in task
    assert f"OK    scratch writable: {config.scratch_folder}" in task
    # the node runs no python and no SLURM command any more (the daemon does)
    assert "python" not in task and "squeue" not in task and "sbatch" not in task
    assert "OK    python starts XBulk in a detached process" in text
    assert "OK    run folder writable" in task
    assert "everything works: XBulk run" in text and "FAIL" not in text
    # the temporary report was renamed, the probe files removed
    assert not list(folder.glob("*.tmp")) and not list(config.run_folder.glob(".xbulk_check*"))


def test_failures_on_the_node(config, tmp_path):
    """No pw.x after the setup lines: a FAIL line, and the count of problems."""
    slurm = FakeSlurm()
    check(config, run=slurm)
    folder = check_folder(config)
    run_node_script(folder / "check_task.sh",
                    fake_programs(tmp_path / "bin", pw=False))
    slurm.queue.clear()
    text = check(config, run=slurm)
    assert "FAIL  pw.x not found after the setup lines" in text
    assert "1 problem(s): fix them, then XBulk check --new" in text


def test_job_without_report(config):
    """The job left the queue without writing its report: its SLURM log says why."""
    slurm = FakeSlurm()
    check(config, run=slurm)
    slurm.queue.clear()
    assert "FAIL  job 500 ended without a report: see" in check(config, run=slurm)


def test_options_refused_on_the_login_node(config):
    text = check(config, run=FakeSlurm(refuse_test=True))
    assert "FAIL  sbatch --test-only, job of scf: sbatch: error: Invalid account" in text


def test_new_cancels_and_starts_again(config):
    slurm = FakeSlurm()
    check(config, run=slurm)
    check(config, new=True, run=slurm)
    assert ["scancel", "500"] in slurm.commands
    assert json.loads((check_folder(config) / CHECK_FILE).read_text())["jobs"]["task"]["id"] \
        == "501"


def test_command(config, capsys):
    """XBulk check from the command line: start, then show."""
    slurm = FakeSlurm()
    assert main(["check", str(config.source)], run=slurm) == 0
    assert "check of the cluster for Au" in capsys.readouterr().out
    assert main(["check", str(config.source)], run=slurm) == 0
    assert sum(c[:2] == ["sbatch", "--parsable"] for c in slurm.commands) == 1


# ------------------------------------------------------ what the daemon needs

class Runner:
    """Stands in for subprocess.run in check.daemon_checks."""

    def __init__(self, returncode=0, stderr=""):
        self.returncode, self.stderr, self.kwargs = returncode, stderr, None

    def __call__(self, command, **kwargs):
        self.kwargs = kwargs
        return subprocess.CompletedProcess(command, self.returncode, "", self.stderr)


def test_daemon_checks(config, make_yaml, monkeypatch):
    """python in a detached process (as daemon.start launches it), the mail
    command only with notify, crontab as a NOTE."""
    from XBulk import check as check_module
    from XBulk import daemon
    from XBulk.config import load_config
    runner = Runner()
    lines = check_module.daemon_checks(config, runner)
    assert lines[0].startswith("OK    python starts XBulk in a detached process")
    assert runner.kwargs["start_new_session"] and runner.kwargs["stdin"] == subprocess.DEVNULL
    assert not any("mail" in line for line in lines)                 # no notify
    assert lines[-1].startswith("NOTE")
    broken = check_module.daemon_checks(config, Runner(1, "Traceback\nImportError: numpy"))
    assert broken[0].endswith("ImportError: numpy") and broken[0].startswith("FAIL")

    mailed = load_config(make_yaml(lambda d: (d["cluster"].update(setup=["true"]),
                                              d.update(notify={"email": "me@uni.it"})),
                                   name="mailed.yaml"))
    monkeypatch.setattr(daemon, "find_mailer", lambda: None)
    assert "FAIL  no mail command" in "\n".join(check_module.daemon_checks(mailed, runner))
    monkeypatch.setattr(daemon, "find_mailer", lambda: ("mail", "/usr/bin/mail"))
    assert "OK    mail command for notify: /usr/bin/mail" in check_module.daemon_checks(
        mailed, runner)
    monkeypatch.setattr(check_module.shutil, "which", lambda name: None)
    assert "NOTE  no crontab" in check_module.daemon_checks(config, runner)[-1]
