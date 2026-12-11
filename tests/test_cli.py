"""Tests of XBulk/cli.py: the command XBulk, on the fake cluster of conftest.py."""

import json
import logging

import pytest
from conftest import converging

from XBulk.cli import STOPPED_BY_ADVANCE, main
from XBulk.orchestrator import load_state


@pytest.fixture(autouse=True)
def no_leftover_handlers():
    """setup_logging adds handlers to the logger "XBulk": remove them after
    each test, so that one test does not write into the log of another."""
    yield
    logging.getLogger("XBulk").handlers.clear()


def test_run_status_log(make_yaml, cluster, config_of, capsys):
    path = make_yaml()
    assert main(["run", str(path)], run=cluster) == 0
    assert "cutoff: submitted job 1000 with 4 calculation(s)" in capsys.readouterr().out

    # status without a YAML: the registered runs, one line each
    assert main(["status"], run=cluster) == 0
    out = capsys.readouterr().out
    assert "Au" in out and "submitted 4" in out and str(config_of(path).run_folder) in out

    # the jobs do the rest; then the detailed status and the log
    cluster.run_all(config_of(path), converging)
    assert main(["status", str(path)], run=cluster) == 0
    assert "chosen k-points: 6x6x6" in capsys.readouterr().out
    assert main(["log", str(path)], run=cluster) == 0
    log = capsys.readouterr().out
    assert "cutoff: submitted job 1000" in log and "cutoff: 70 Ry converged" in log
    assert main(["log", str(path), "-n", "1"], run=cluster) == 0
    assert len(capsys.readouterr().out.strip().splitlines()) == 1


def test_log_says_who(make_yaml, cluster, config_of, monkeypatch):
    path = make_yaml()
    main(["run", str(path)], run=cluster)
    # a task of a SLURM job runs "XBulk advance": the log names the task
    monkeypatch.setenv("SLURM_ARRAY_JOB_ID", "1000")
    monkeypatch.setenv("SLURM_ARRAY_TASK_ID", "3")
    for job_task in cluster.active():
        cluster.finish(config_of(path), job_task, converging, advance_now=False)
    assert main(["advance", str(path)], run=cluster) == 0
    text = (config_of(path).run_folder / "xbulk.log").read_text()
    assert "job 1000_3" in text and "adding point 4" in text


def test_stop(make_yaml, cluster, capsys):
    path = make_yaml()
    main(["run", str(path)], run=cluster)
    assert main(["stop", str(path)], run=cluster) == 0
    assert "cancelled 4" in capsys.readouterr().out


def test_dry_run_does_not_register(make_yaml, cluster, capsys):
    path = make_yaml()
    assert main(["run", str(path), "--dry-run"], run=cluster) == 0
    assert main(["status"], run=cluster) == 0
    assert "no runs yet" in capsys.readouterr().out


@pytest.mark.parametrize("args, message", [
    (["run", "missing.yaml"], "No such file"),
    (["status", "missing.yaml"], "No such file"),
])
def test_user_errors(args, message, cluster, capsys, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert main(args, run=cluster) == 1
    assert message in capsys.readouterr().err


def test_config_error_is_short_and_logged(make_yaml, cluster, capsys, config_of):
    path = make_yaml(lambda d: d["cluster"].pop("pw_command"))
    assert main(["run", str(path)], run=cluster) == 1
    err = capsys.readouterr().err
    assert err.startswith("XBulk: error: cannot submit") and "Traceback" not in err
    assert "cluster.pw_command" in (config_of(path).run_folder / "xbulk.log").read_text()


# --------------------------------------------------------- the run folder

def test_run_folder_has_the_input(make_yaml, cluster, config_of, capsys):
    """The run folder keeps a copy of the YAML (input.yaml); every command
    also takes the folder; the jobs advance the folder, and the relative
    pseudo_dir of the copy still points to the user's folder."""
    path = make_yaml()
    folder = config_of(path).run_folder
    assert main(["run", str(path)], run=cluster) == 0
    assert (folder / "input.yaml").read_text() == path.read_text()
    assert main(["status", str(folder)], run=cluster) == 0
    assert f"run Au in {folder}" in capsys.readouterr().out
    # the tasks end; the last "XBulk advance <run folder>" submits the next point
    for job_task in cluster.active():
        cluster.finish(config_of(path), job_task, converging, advance_now=False)
    assert main(["advance", str(folder)], run=cluster) == 0
    assert "adding point 4" in (folder / "xbulk.log").read_text()
    assert main(["status", str(folder / "input.yaml")], run=cluster) == 0
    # the registry keeps the user's YAML
    assert main(["status"], run=cluster) == 0
    assert str(folder) in capsys.readouterr().out


def test_run_refreshes_the_copy(make_yaml, cluster, config_of):
    """An operational change of the user's YAML (here the time limit) reaches
    the copy, so the next jobs use it; the run goes on."""
    path = make_yaml()
    main(["run", str(path)], run=cluster)
    path = make_yaml(lambda d: d["cluster"]["sbatch"].update(time="03:00:00"))
    assert main(["run", str(path)], run=cluster) == 0
    assert '03:00:00' in (config_of(path).run_folder / "input.yaml").read_text()


def test_moved_run_folder(make_yaml, cluster, config_of, capsys, tmp_path):
    path = make_yaml()
    main(["run", str(path)], run=cluster)
    moved = tmp_path / "elsewhere"
    config_of(path).run_folder.rename(moved)
    assert main(["status", str(moved)], run=cluster) == 1
    assert "was moved" in capsys.readouterr().err
    assert main(["status", str(tmp_path)], run=cluster) == 1
    assert "not a run folder" in capsys.readouterr().err


# ------------------------------------------- failures of the jobs are not silent

def test_failed_advance_of_a_job_is_recorded(make_yaml, cluster, config_of, capsys):
    """The last task cannot submit the next phase (sbatch refused): its
    advance ends with code 1 (the task FAILED in SLURM: mail-type FAIL), the
    failure goes to error.json, "XBulk status" shows PROBLEM and STALLED, the
    list of runs ERROR; "XBulk run" removes it and moves the run on."""
    path = make_yaml()
    config = config_of(path)
    assert main(["run", str(path)], run=cluster) == 0
    tasks = cluster.active()
    for task in tasks[:-1]:
        cluster.finish(config, task)
    cluster.finish(config, tasks[-1], advance_now=False)
    cluster.refuse_sbatch = 1
    assert main(["advance", str(config.run_folder)], run=cluster) == 1
    error = json.loads((config.run_folder / "error.json").read_text())
    assert "Access denied" in error["message"]
    capsys.readouterr()
    assert main(["status", str(path)], run=cluster) == 0
    out = capsys.readouterr().out
    assert "PROBLEM: XBulk advance failed in a job" in out
    assert "STALLED: 3 calculation(s) of kpoints wait to be submitted" in out
    assert main(["status"], run=cluster) == 0
    # the state was saved before sbatch: the run is in kpoints, nothing submitted
    assert "ERROR (kpoints)" in capsys.readouterr().out
    # the user resumes: the error is gone, the next phase is submitted
    before = cluster.submissions
    assert main(["run", str(path)], run=cluster) == 0
    assert not (config.run_folder / "error.json").exists() and cluster.submissions == before + 1


def test_stalled_run(make_yaml, cluster, config_of, capsys):
    """Every task has ended for SLURM, nobody moved the run on (e.g. the
    advance of the last one never ran): with its watchdog still waiting,
    status says the watchdog will do it; without (cluster.watchdog: false,
    or the watchdog failed too), STALLED."""
    path = make_yaml()
    config = config_of(path)
    main(["run", str(path)], run=cluster)
    for task in cluster.active():
        cluster.finish(config, task, advance_now=False)
    capsys.readouterr()
    main(["status", str(path)], run=cluster)
    assert "the watchdog job 1001 will move the run on" in capsys.readouterr().out
    cluster.jobs["1001"] = ["FAILED"]
    main(["status", str(path)], run=cluster)
    assert "STALLED: every task of cutoff has ended" in capsys.readouterr().out


def test_advance_that_stops_the_run_fails_the_task(make_yaml, cluster, config_of):
    """A calculation fails (pw.x killed, exit code 137): the advance of the
    last task stops the run and ends with code 3, so the task is FAILED in
    SLURM; the exit code of pw.x is explained among the problems."""
    path = make_yaml()
    config = config_of(path)
    main(["run", str(path)], run=cluster)
    tasks = cluster.active()
    for task in tasks[:-1]:
        cluster.finish(config, task)
    cluster.finish(config, tasks[-1], kind="error", exit_code=137, advance_now=False)
    assert main(["advance", str(config.run_folder)], run=cluster) == STOPPED_BY_ADVANCE
    state = load_state(config.run_folder)
    failed = [c for c in state["calculations"].values() if c["status"] == "failed"]
    assert failed[0]["exit_code"] == 137
    assert "pw.x exit code 137: killed (SIGKILL: out of memory?)" in failed[0]["problems"]
    # a second advance on the stopped run does not fail again
    assert main(["advance", str(config.run_folder)], run=cluster) == 0
