"""Tests of XBulk/check.py ("XBulk check") and of slurm.check_script.

SLURM is faked (FakeSlurm). The script of the check jobs is also RUN, with
bash, as SLURM would run it on a node: fake pw.x / squeue / sbatch programs
in a folder put first in PATH stand in for those of the cluster, so the
report is written by the real script.
"""

import json
import os
import subprocess

import pytest

from XBulk.check import CHECK_FILE, check, check_folder, kinds_used, pw_program, task_options
from XBulk.cli import main
from XBulk.config import load_config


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


def fake_programs(folder, pw=True, sbatch_ok=True):
    """Programs that stand in for the cluster's (first in PATH)."""
    folder.mkdir()
    programs = {"squeue": "exit 0",
                "sbatch": ('echo "sbatch: Job 9 to start at now" >&2; exit 0' if sbatch_ok else
                           'echo "sbatch: error: submission from compute nodes is disabled" '
                           '>&2; exit 1')}
    if pw:
        programs["pw.x"] = "exit 0"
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

def test_first_call_tests_login_and_submits_two_jobs(config):
    slurm = FakeSlurm()
    text = check(config, run=slurm)
    folder = check_folder(config)
    record = json.loads((folder / CHECK_FILE).read_text())
    assert record["jobs"]["task"]["id"] == "500" and record["jobs"]["watchdog"]["id"] == "501"
    assert "OK    squeue works on the login node" in text
    assert "OK    sbatch --test-only, job of scf: sbatch: Job 77" in text
    assert "OK    sbatch --test-only, watchdog" in text
    assert "job 500 is PENDING" in text and "have not run yet" in text
    # the task job: the options of the tasks, 10 minutes, the setup lines, pw.x
    task = (folder / "check_task.sh").read_text()
    assert "#SBATCH --account=ABC" in task and "#SBATCH --time=00:10:00" in task
    assert "export XBULK_CHECK_SETUP=1" in task and "command -v pw.x" in task
    # the watchdog job: no setup, no pw.x
    watchdog = (folder / "check_watchdog.sh").read_text()
    assert "XBULK_CHECK_SETUP" not in watchdog and "command -v" not in watchdog
    for script in ("check_task.sh", "check_watchdog.sh"):
        result = subprocess.run(["bash", "-n", str(folder / script)], capture_output=True,
                                text=True)
        assert result.returncode == 0, result.stderr
    # nothing of the run itself
    assert not (config.run_folder / "state.json").exists()


def test_reports_of_the_nodes(config, tmp_path):
    """The scripts run "on a node": every test OK, then the reports are shown."""
    slurm = FakeSlurm()
    check(config, run=slurm)
    programs = fake_programs(tmp_path / "bin")
    folder = check_folder(config)
    for role in ("task", "watchdog"):
        run_node_script(folder / f"check_{role}.sh", programs)
    slurm.queue.clear()                                  # both jobs have ended
    text = check(config, run=slurm)
    task = (folder / "report_task.txt").read_text()
    assert "OK    pw.x found" in task and "OK    python starts XBulk" in task
    assert "OK    squeue works on the node" in task
    assert "OK    sbatch accepts a job from the node" in task
    assert f"OK    scratch writable: {config.scratch_folder}" in task
    assert "OK    run folder writable" in task
    assert "scratch" not in (folder / "report_watchdog.txt").read_text()
    assert "everything works: XBulk run" in text and "FAIL" not in text
    # the temporary report was renamed, the probe files removed
    assert not list(folder.glob("*.tmp")) and not list(config.run_folder.glob(".xbulk_check*"))


def test_failures_on_the_node(config, tmp_path):
    """No pw.x after the setup lines, sbatch refused from the node: FAIL
    lines with SLURM's message, and the count of problems."""
    slurm = FakeSlurm()
    check(config, run=slurm)
    folder = check_folder(config)
    run_node_script(folder / "check_task.sh",
                    fake_programs(tmp_path / "bin", pw=False, sbatch_ok=False))
    slurm.queue.clear()
    text = check(config, run=slurm)
    assert "FAIL  pw.x not found after the setup lines" in text
    assert "FAIL  sbatch refuses from the node: sbatch: error: submission from compute" in text
    # the watchdog job never wrote its report and left the queue
    assert "FAIL  job 501 ended without a report: see" in text
    assert "3 problem(s): fix them, then XBulk check --new" in text


def test_options_refused_on_the_login_node(config):
    text = check(config, run=FakeSlurm(refuse_test=True))
    assert "FAIL  sbatch --test-only, job of scf: sbatch: error: Invalid account" in text


def test_new_cancels_and_starts_again(config):
    slurm = FakeSlurm()
    check(config, run=slurm)
    check(config, new=True, run=slurm)
    assert ["scancel", "500", "501"] in slurm.commands
    assert json.loads((check_folder(config) / CHECK_FILE).read_text())["jobs"]["task"]["id"] \
        == "502"


def test_command(config, capsys):
    """XBulk check from the command line: start, then show."""
    slurm = FakeSlurm()
    assert main(["check", str(config.source)], run=slurm) == 0
    assert "check of the cluster for Au" in capsys.readouterr().out
    assert main(["check", str(config.source)], run=slurm) == 0
    assert sum(c[:2] == ["sbatch", "--parsable"] for c in slurm.commands) == 2
