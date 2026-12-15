"""Tests of XBulk/daemon.py: the beat on the fake cluster (conftest.py), the
loop, start / stop / alive. No real daemon is ever started (conftest.FakePopen)."""

import os
import socket
import sys

import pytest

from XBulk import daemon
from XBulk.log import Log
from XBulk.structure import build_atoms

from conftest import FakePopen, Model


def start_run(config):
    """What "XBulk run" writes in the log."""
    Log().run_event(config, f"RUN START {config.source}")


def test_beat_moves_active_runs_to_the_end(make_config, cluster):
    config = make_config()
    assert daemon.beat(run=cluster) == {}                     # no active run: no squeue
    start_run(config)
    reference = build_atoms(config.structure).cell.array
    for _ in range(60):
        status = daemon.beat(run=cluster)
        assert status in ({"Au": "running"}, {"Au": "done"})
        if status == {"Au": "done"}:
            break
        cluster.finish(Model(), reference)
    assert daemon.beat(run=cluster) == {}                     # no longer active
    assert Log().entries[-1][1:3] == ("-", "-") and Log().entries[-1][3].startswith("DONE ")
    assert Log().active_runs() == {}


def test_squeue_failure_skips_the_beat(make_config, cluster):
    start_run(make_config())
    cluster.squeue_fails = True
    assert daemon.beat(run=cluster) == {}
    assert cluster.submitted == []                            # nothing done without squeue
    assert "squeue failed" in Log().entries[-1][3]


def test_error_of_one_run_is_written_once(make_config, cluster, tmp_path):
    config = make_config()
    start_run(config)
    config.source.write_text("structure: {")                  # no longer a valid YAML
    for _ in range(3):
        assert daemon.beat(run=cluster) == {"Au": "error"}
    errors = [e for e in Log().entries if e[3].startswith("ERROR")]
    assert len(errors) == 1 and Log().active_runs() == {"Au": str(config.source)}


def test_serve_writes_and_removes_the_pid_file(make_config, cluster):
    seen = []
    daemon.serve(interval=2, run=cluster, sleep=lambda s: seen.append(daemon.read_pid()),
                 max_beats=2)
    assert seen and seen[0][0] == os.getpid() and seen[0][1] == socket.gethostname()
    assert daemon.read_pid() is None                          # removed at the end
    notes = [e[3] for e in Log().entries]
    assert notes[0].startswith("daemon started") and notes[-1] == "daemon stopped"


def test_serve_stops_on_the_stop_file(cluster):
    def sleep(seconds):
        (daemon.home() / "daemon.stop").touch()               # "XBulk daemon stop" from elsewhere
    daemon.serve(interval=100, run=cluster, sleep=sleep)      # returns: no max_beats needed
    assert not (daemon.home() / "daemon.stop").exists()


def test_start_is_idempotent():
    assert daemon.start(interval=60) is True
    assert FakePopen.calls == [[sys.executable, "-m", "XBulk", "daemon", "start",
                                "--foreground", "--interval", "60"]]
    # a live daemon (this process) in daemon.pid: nothing started
    (daemon.home() / "daemon.pid").write_text(f"{os.getpid()} {socket.gethostname()}\n")
    assert daemon.start() is False and len(FakePopen.calls) == 1
    assert "running" in daemon.status_line()


@pytest.mark.parametrize("host, age, alive", [
    ("this", 0, False),            # this host, process gone (pid of no process)
    ("other", 10, True),           # another login node, recent beat
    ("other", 10_000, False),      # another login node, old beat
])
def test_is_alive(host, age, alive):
    daemon.home().mkdir(parents=True, exist_ok=True)
    path = daemon.home() / "daemon.pid"
    host = socket.gethostname() if host == "this" else "another-node"
    path.write_text(f"999999999 {host}\n")
    os.utime(path, (path.stat().st_mtime - age,) * 2)
    assert daemon.is_alive() is alive


def test_stop():
    assert daemon.stop() is False                             # nothing to stop
    daemon.home().mkdir(parents=True, exist_ok=True)
    (daemon.home() / "daemon.pid").write_text("1 another-node\n")
    assert daemon.stop() is True
    assert (daemon.home() / "daemon.stop").exists()


def test_serve_restarts_itself_when_the_code_changes(cluster, monkeypatch):
    """A newer .py file of the package after a beat (git pull): the daemon
    writes the note, keeps daemon.pid (the new process has the same pid) and
    calls restart with its interval; without a change it never does."""
    times = iter([100.0, 100.0, 200.0])          # start, after beat 1, after beat 2
    monkeypatch.setattr(daemon, "code_mtime", lambda: next(times))
    restarted = []
    daemon.serve(interval=5, run=cluster, sleep=lambda s: None, max_beats=10,
                 restart=restarted.append)
    assert restarted == [5]
    assert daemon.read_pid()[0] == os.getpid()           # kept for the new process
    notes = [e[3] for e in Log().entries]
    assert notes[-1] == f"code changed: daemon restarting (pid {os.getpid()})"
    assert "daemon stopped" not in notes


def test_no_restart_without_a_change(cluster):
    restarted = []
    daemon.serve(interval=2, run=cluster, sleep=lambda s: None, max_beats=3,
                 restart=restarted.append)
    assert restarted == [] and daemon.read_pid() is None


def test_code_mtime_is_the_newest_file():
    from pathlib import Path
    files = list(Path(daemon.__file__).parent.glob("*.py"))
    assert daemon.code_mtime() == max(f.stat().st_mtime for f in files)


def test_restarted_daemon_is_itself():
    """After os.execv the pid file names this process: "daemon start
    --foreground" must go on (cli.cmd_daemon), while start() still sees a
    live daemon and starts nothing."""
    daemon.home().mkdir(parents=True, exist_ok=True)
    (daemon.home() / "daemon.pid").write_text(f"{os.getpid()} {socket.gethostname()}\n")
    assert daemon.is_self() and daemon.is_alive()
    (daemon.home() / "daemon.pid").write_text(f"{os.getpid() + 1} {socket.gethostname()}\n")
    assert not daemon.is_self()
