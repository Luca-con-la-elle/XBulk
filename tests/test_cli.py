"""Tests of XBulk/cli.py: the command XBulk, on the fake cluster of conftest.py."""

import logging

import pytest
from conftest import converging

from XBulk.cli import main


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
