"""Tests of XBulk/cli.py: the command XBulk, on the fake cluster of conftest.py."""

import json
import logging

import pytest
from conftest import converging

from XBulk import daemon
from XBulk.cli import main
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

    # the jobs and the daemon do the rest; then the detailed status and the log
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
    # the daemon (daemon.serve sets XBULK_DAEMON): the log says it was the daemon
    monkeypatch.setenv("XBULK_DAEMON", "1")
    for job_task in cluster.active():
        cluster.finish(config_of(path), job_task, converging, advance_now=False)
    daemon.cycle(cluster)
    text = (config_of(path).run_folder / "xbulk.log").read_text()
    assert "  daemon " in text and "adding point 4" in text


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
    also takes the folder; the daemon reads the copy in the folder, and the
    relative pseudo_dir of the copy still points to the user's folder."""
    path = make_yaml()
    folder = config_of(path).run_folder
    assert main(["run", str(path)], run=cluster) == 0
    assert (folder / "input.yaml").read_text() == path.read_text()
    assert main(["status", str(folder)], run=cluster) == 0
    assert f"run Au in {folder}" in capsys.readouterr().out
    # the tasks end; the daemon (which reads <run folder>/input.yaml) submits the next point
    for job_task in cluster.active():
        cluster.finish(config_of(path), job_task, converging, advance_now=False)
    daemon.cycle(cluster)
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


# ------------------------------------------- failures are not silent

def test_failed_cycle_is_recorded(make_yaml, cluster, config_of, capsys):
    """The daemon cannot submit the next phase (sbatch refused): the failure
    goes to error.json, "XBulk status" shows PROBLEM, the list of runs ERROR.
    The next cycle that succeeds submits it and removes error.json."""
    path = make_yaml()
    config = config_of(path)
    assert main(["run", str(path)], run=cluster) == 0
    for task in cluster.active():
        cluster.finish(config, task, advance_now=False)
    cluster.refuse_sbatch = 1
    result = daemon.cycle(cluster)[str(config.run_folder)]
    assert result.startswith("error: SlurmError")
    error = json.loads((config.run_folder / "error.json").read_text())
    assert "Access denied" in error["message"]
    capsys.readouterr()
    assert main(["status", str(path)], run=cluster) == 0
    out = capsys.readouterr().out
    assert "PROBLEM: the daemon could not move the run on" in out
    # the state was saved before sbatch: the next phase waits to be submitted
    assert "calculation(s) of kpoints wait to be submitted" in out
    assert main(["status"], run=cluster) == 0
    assert "ERROR (kpoints)" in capsys.readouterr().out
    before = cluster.submissions
    assert "submitted job" in daemon.cycle(cluster)[str(config.run_folder)]
    assert not (config.run_folder / "error.json").exists() and cluster.submissions == before + 1


def test_status_between_cycles(make_yaml, cluster, config_of, capsys):
    """Every task has ended, the daemon has not looked yet: status says so."""
    path = make_yaml()
    config = config_of(path)
    main(["run", str(path)], run=cluster)
    for task in cluster.active():
        cluster.finish(config, task, advance_now=False)
    capsys.readouterr()
    main(["status", str(path)], run=cluster)
    assert "every task of cutoff has ended: the daemon collects them" in capsys.readouterr().out


def test_failed_calculation_stops_the_run(make_yaml, cluster, config_of):
    """A calculation fails (pw.x killed, exit code 137): the daemon stops the
    run, the exit code of pw.x is explained among the problems, and the next
    cycles leave the stopped run alone."""
    path = make_yaml()
    config = config_of(path)
    main(["run", str(path)], run=cluster)
    tasks = cluster.active()
    for task in tasks[:-1]:
        cluster.finish(config, task, advance_now=False)
    cluster.finish(config, tasks[-1], kind="error", exit_code=137, advance_now=False)
    assert daemon.cycle(cluster)[str(config.run_folder)].startswith("stopped")
    state = load_state(config.run_folder)
    failed = [c for c in state["calculations"].values() if c["status"] == "failed"]
    assert failed[0]["exit_code"] == 137
    assert "pw.x exit code 137: killed (SIGKILL: out of memory?)" in failed[0]["problems"]
    assert daemon.cycle(cluster) == {}
