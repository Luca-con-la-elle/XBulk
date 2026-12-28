"""Tests of XBulk/daemon.py: the beat on the fake cluster (conftest.py), the
loop, start / stop / alive. No real daemon is ever started (conftest.FakePopen)."""

import os
import socket
import sys

import pytest

from XBulk import daemon
from XBulk.log import Log
from XBulk.structure import build_atoms

import signal

from conftest import FakeChild, FakePopen, Model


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
    daemon.serve(interval=2, beat_once=lambda mlip_only=False: daemon.beat(cluster, mlip_only=mlip_only),
                 sleep=lambda s: seen.append(daemon.read_pid()),
                 max_beats=2)
    assert seen and seen[0][0] == os.getpid() and seen[0][1] == socket.gethostname()
    assert daemon.read_pid() is None                          # removed at the end
    notes = [e[3] for e in Log().entries]
    assert notes[0].startswith("daemon started") and notes[-1] == "daemon stopped"


def test_serve_stops_on_the_stop_file(cluster):
    def sleep(seconds):
        (daemon.home() / "daemon.stop").touch()               # "XBulk daemon stop" from elsewhere
    daemon.serve(interval=100, beat_once=lambda mlip_only=False: daemon.beat(cluster, mlip_only=mlip_only), sleep=sleep)      # returns: no max_beats needed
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
    daemon.serve(interval=5, beat_once=lambda mlip_only=False: daemon.beat(cluster, mlip_only=mlip_only), sleep=lambda s: None,
                 max_beats=10,
                 restart=restarted.append)
    assert restarted == [5]
    assert daemon.read_pid()[0] == os.getpid()           # kept for the new process
    notes = [e[3] for e in Log().entries]
    assert notes[-1] == f"code changed: daemon restarting (pid {os.getpid()})"
    assert "daemon stopped" not in notes


def test_no_restart_without_a_change(cluster):
    restarted = []
    daemon.serve(interval=2, beat_once=lambda mlip_only=False: daemon.beat(cluster, mlip_only=mlip_only), sleep=lambda s: None,
                 max_beats=3,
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


# ------------------------------------------------ the beat in a child process

def test_serve_runs_each_beat_in_a_child():
    """The default beat is a child process "python -m XBulk daemon beat": the
    CPU-time limit of the login node (600 s on leonardo) counts per process."""
    daemon.serve(interval=2, sleep=lambda s: None, max_beats=3)
    assert daemon.run_child.calls == [[sys.executable, "-m", "XBulk", "daemon", "beat"]] * 3


@pytest.mark.parametrize("child, note", [
    (FakeChild(code=-signal.SIGKILL), "beat failed (killed by SIGKILL)"),
    (FakeChild(code=1, stderr="Traceback\nKeyError: 'x'\n"), "beat failed (exit code 1): KeyError: 'x'"),
    (FakeChild(timeout=True), f"beat killed: longer than {daemon.BEAT_TIMEOUT} s")])
def test_a_failed_child_is_a_note(monkeypatch, child, note):
    monkeypatch.setattr(daemon, "run_child", child)
    daemon.serve(interval=2, sleep=lambda s: None, max_beats=2)
    notes = [e[3] for e in Log().entries]
    assert notes.count(note) == 2 and notes[-1] == "daemon stopped"   # the daemon goes on


def test_a_good_child_writes_nothing():
    assert daemon.child_beat() is False                       # no mlip run: the normal rhythm
    assert Log().entries == []


# ------------------------------------------------ fast beats for the engine mlip (2026-12-28)

def test_child_says_when_an_mlip_run_is_active(monkeypatch):
    """child_beat is True when the child printed daemon.MLIP_MARK; a fast beat is
    "XBulk daemon beat --mlip-only"."""
    monkeypatch.setattr(daemon, "run_child", FakeChild(stdout=daemon.MLIP_MARK + "\n"))
    assert daemon.child_beat(mlip_only=True) is True
    assert daemon.run_child.calls == [[sys.executable, "-m", "XBulk", "daemon", "beat",
                                       "--mlip-only"]]


def test_serve_beats_fast_while_an_mlip_run_is_active():
    """With an mlip run active: a full beat, then fast mlip-only beats every
    FAST_INTERVAL s, a full one again after `interval` s; when no mlip run is left,
    back to `interval`. The clock is the fake sleep (1 s per call)."""
    clock, beats = [0], []
    active = lambda: clock[0] < 100                            # noqa: E731 - mlip runs until t = 100 s

    def beat_once(mlip_only=False):
        beats.append((clock[0], mlip_only))
        return active()
    daemon.serve(interval=60, beat_once=beat_once, sleep=lambda s: clock.__setitem__(0, clock[0] + 1),
                 max_beats=12)
    fast = daemon.FAST_INTERVAL
    assert beats[:5] == [(0, False), (fast, True), (2 * fast, True), (3 * fast, True), (4 * fast, False)]
    full = [t for t, only in beats if not only]
    assert all(b - a <= 60 for a, b in zip(full, full[1:]))   # a full beat at least every interval
    # the last fast beat (t = 105) finds no mlip run: the next is the full beat due at
    # t = 120 (not 105 + 60), then one every `interval` s
    after = [(t, only) for t, only in beats if t >= 100]
    assert after[:3] == [(105, True), (120, False), (180, False)]
    assert all(b[0] - a[0] == 60 and not b[1] for a, b in zip(after[1:], after[2:]))


def test_beat_mlip_only_advances_only_mlip_runs(make_config, cluster, tmp_path):
    """daemon.mlip_runs reads only "engine" of each active YAML; a fast beat
    advances those runs and leaves the pw.x runs to the full beats."""
    qe = make_config()
    start_run(qe)
    mlip_yaml = tmp_path / "m.yaml"
    mlip_yaml.write_text("engine: mlip\nprefix: M\n")
    Log().run_event(type("C", (), {"prefix": "M", "elements": ("Au",), "pseudos": {"Au": "x"},
                                   "run_folder": tmp_path / "M", "engine": "qe"})(),
                    f"RUN START {mlip_yaml}")
    assert daemon.mlip_runs(Log()) == {"M": str(mlip_yaml)}
    results = daemon.beat(run=cluster, mlip_only=True)
    assert set(results) == {"M"}                              # the pw.x run Au is not touched
    assert set(daemon.beat(run=cluster)) == {"Au", "M"}


def test_a_dead_daemon_is_noted_and_shown(monkeypatch):
    """A daemon killed without "daemon stop" leaves daemon.pid: status_line
    says DEAD, and the next daemon writes it in the log before starting."""
    daemon.home().mkdir(parents=True, exist_ok=True)
    path = daemon.home() / "daemon.pid"
    path.write_text(f"999999999 {socket.gethostname()}\n")   # no such process
    os.utime(path, (path.stat().st_mtime - 7200,) * 2)
    assert daemon.status_line().startswith("daemon: DEAD (pid 999999999")
    assert "2.0 h ago" in daemon.status_line()
    daemon.serve(interval=2, sleep=lambda s: None, max_beats=1)
    notes = [e[3] for e in Log().entries]
    assert notes[0].startswith("the previous daemon (pid 999999999 on")
    assert "ended without stopping" in notes[0] and notes[1].startswith("daemon started")
    assert daemon.status_line() == "daemon: not running (XBulk daemon start)"


def test_a_restarted_daemon_is_not_a_death():
    """os.execv keeps the pid: the pid file of this very process is no death."""
    daemon.home().mkdir(parents=True, exist_ok=True)
    (daemon.home() / "daemon.pid").write_text(f"{os.getpid()} {socket.gethostname()}\n")
    assert daemon.previous_death() is None
