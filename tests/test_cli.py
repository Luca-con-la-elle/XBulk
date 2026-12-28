"""Tests of XBulk/cli.py: run, stop, status, daemon, on the fake cluster
(conftest.py). No real daemon is ever started (conftest.FakePopen)."""

import yaml

from XBulk import daemon
from XBulk.cli import main
from XBulk.log import Log

from conftest import FakePopen, RUN_YAML


def test_run_writes_job_script_and_start(make_config, cluster, capsys):
    config = make_config()
    assert main(["run", str(config.source)], run=cluster) == 0
    assert (config.run_folder / "job.sh").read_text().startswith("#!/bin/bash\n#SBATCH --time")
    assert Log().active_runs() == {"Au": str(config.source)}
    assert len(FakePopen.calls) == 1                          # the daemon was started
    assert cluster.submitted == []                            # only the daemon submits
    assert "started" in capsys.readouterr().out


def test_missing_entry_is_one_line(make_config, tmp_path, capsys):
    config = make_config()
    data = {k: v for k, v in RUN_YAML.items() if k != "mode"}
    config.source.write_text(yaml.safe_dump(data))
    assert main(["run", str(config.source)]) == 1
    assert capsys.readouterr().err.strip() == "XBulk: Au.yaml: missing mode"
    assert Log().active_runs() == {}


def test_stop_cancels_the_jobs_in_the_queue(make_config, cluster, capsys):
    config = make_config()
    main(["run", str(config.source)], run=cluster)
    daemon.beat(run=cluster)                                  # the first sweep: job 1000
    cluster.queue["999_0"] = "RUNNING"                        # someone else's job
    assert main(["stop", str(config.source)], run=cluster) == 0
    assert cluster.cancelled == ["1000"]
    assert Log().active_runs() == {}
    assert "1 job(s) cancelled" in capsys.readouterr().out
    # restart: the cancelled calculations are submitted again
    main(["run", str(config.source)], run=cluster)
    daemon.beat(run=cluster)
    assert len(cluster.submitted) == 2 and cluster.submitted[1] == cluster.submitted[0]


def test_status(make_config, cluster, capsys):
    config = make_config()
    main(["status"], run=cluster)
    out = capsys.readouterr().out
    assert "daemon: not running" in out and "no active run" in out
    main(["run", str(config.source)], run=cluster)
    daemon.beat(run=cluster)
    capsys.readouterr()
    main(["status"], run=cluster)
    out = capsys.readouterr().out
    assert "== Au: " in out and "NOT advancing: the daemon is not running" in out
    # the table of the run, as "XBulk status <file>" (user, 2026-12-28): its log lines
    assert " | Au | Au | Au.upf | 1_ecut | " in out and "SUBMIT 1000_3" in out
    assert "in the queue: 4; ended, not read yet by the daemon: 0" in out
    cluster.queue.clear()                                     # the jobs ended, no beat since
    main(["status"], run=cluster)
    out = capsys.readouterr().out
    assert "in the queue: 0; ended, not read yet by the daemon: 4" in out
    main(["status", str(config.source), "-n", "2"], run=cluster)
    lines = capsys.readouterr().out.strip().splitlines()
    assert len(lines) == 2 and all(" | Au | " in line for line in lines)
    assert lines[-1].endswith("SUBMIT 1000_3")          # 4 cutoffs


def test_status_shows_every_run_and_n(make_config, cluster, capsys):
    """Two active runs: each one with its own table, at most -n lines each."""
    first = make_config()
    second = first.source.with_name("Ag.yaml")              # a second input, its own file
    second.write_text(yaml.safe_dump({**RUN_YAML, "prefix": "Ag"}))
    for path in (first.source, second):
        main(["run", str(path)], run=cluster)
    daemon.beat(run=cluster)
    capsys.readouterr()
    main(["status", "-n", "1"], run=cluster)
    out = capsys.readouterr().out
    for prefix in ("Au", "Ag"):
        block = out.split(f"== {prefix}: ")[1].split("\n== ")[0].splitlines()
        assert sum(f" | {prefix} | " in line for line in block) == 1     # its last line only
        assert block[1].endswith("SUBMIT " + block[1].split("SUBMIT ")[-1])


def test_daemon_beat_prints_the_mlip_mark(tmp_path, capsys):
    """"XBulk daemon beat" prints daemon.MLIP_MARK when an active run has engine mlip
    (the daemon then keeps the fast rhythm), nothing otherwise."""
    assert main(["daemon", "beat"]) == 0
    assert daemon.MLIP_MARK not in capsys.readouterr().out
    yaml = tmp_path / "m.yaml"
    yaml.write_text("engine: mlip\n")
    Log().run_event(type("C", (), {"prefix": "M", "elements": (), "pseudos": {},
                                   "run_folder": tmp_path / "M", "engine": "qe"})(),
                    f"RUN START {yaml}")
    main(["daemon", "beat", "--mlip-only"])
    assert daemon.MLIP_MARK in capsys.readouterr().out


def test_daemon_commands(capsys):
    assert main(["daemon", "status"]) == 0
    assert "not running" in capsys.readouterr().out
    assert main(["daemon", "start", "--interval", "30"]) == 0
    assert FakePopen.calls[-1][-2:] == ["--interval", "30"]
    assert main(["daemon", "stop"]) == 0
    assert "not running" in capsys.readouterr().out


def test_daemon_beat_is_one_beat(make_config, cluster):
    """"XBulk daemon beat": what the daemon runs in its child process."""
    config = make_config()
    main(["run", str(config.source)], run=cluster)
    assert main(["daemon", "beat"], run=cluster) == 0
    assert len(cluster.submitted) == 1                        # the cutoff sweep
