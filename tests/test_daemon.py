"""Tests of XBulk/daemon.py: the background process that moves every run forward.

The tasks of the fake cluster (tests/conftest.py) only write their output and
marker (finish(..., advance_now=False)), as the jobs do now: daemon.cycle does
the rest. No real daemon is ever started (conftest.no_real_daemon), and serve
gets a fake sleep, so nothing waits.
"""

import json
import logging
import os
import signal
import socket
import sys
import time

import pytest

from XBulk import daemon
from XBulk.cli import main
from XBulk.orchestrator import advance, stop
from XBulk.runs import register, setup_logging
from XBulk.state import ERROR_FILE, load_state


def start_run(make_yaml, cluster, config_of, name="Au.yaml", change=lambda d: None):
    """A run started by hand (its first phase submitted) and registered, as
    "XBulk run" does."""
    def changed(data):
        data["prefix"] = name.removesuffix(".yaml")
        change(data)
    config = config_of(make_yaml(changed, name=name))
    advance(config, run=cluster)
    register(config)
    return config


def finish_tasks(cluster, configs, physics=None):
    """Every task in the queue ends (output and marker, no advance), as on a node."""
    for job_task in cluster.active():
        config = next(c for c in configs
                      if any(x["job"] == job_task
                             for x in load_state(c.run_folder)["calculations"].values()))
        cluster.finish(config, job_task, physics, advance_now=False)


def drive(cluster, configs, physics=None, limit=200):
    """The cluster works and the daemon cycles until nothing is left to do."""
    for _ in range(limit):
        if not cluster.active():
            daemon.cycle(cluster)          # one more look: the last phase may end here
            if not cluster.active():
                return
        finish_tasks(cluster, configs, physics)
        daemon.cycle(cluster)
    raise AssertionError("the run did not end")


# ------------------------------------------------------------------- cycle

def test_cycles_bring_a_run_to_done(make_yaml, cluster, config_of):
    """The tasks call nothing: the daemon's cycles collect, decide and submit."""
    config = start_run(make_yaml, cluster, config_of)
    drive(cluster, [config])
    state = load_state(config.run_folder)
    assert state["phase"] == "done" and not state["stop_reason"]
    assert (config.run_folder / "results" / "results.json").exists()


def test_two_runs_one_squeue_per_cycle(make_yaml, cluster, config_of):
    """Two runs whose tasks died without their marker: one cycle asks squeue
    once (CachedRun) and collects both."""
    configs = [start_run(make_yaml, cluster, config_of, name) for name in ("A.yaml", "B.yaml")]
    for job_task in cluster.active():
        config = next(c for c in configs if any(
            x["job"] == job_task for x in load_state(c.run_folder)["calculations"].values()))
        cluster.finish(config, job_task, marker=False, advance_now=False)
    before = len(cluster.commands)
    results = daemon.cycle(cluster)
    squeues = [c for c in cluster.commands[before:] if c[0] == "squeue"]
    assert len(squeues) == 1
    assert all("submitted job" in message for message in results.values())


def test_one_failing_run_does_not_stop_the_others(make_yaml, cluster, config_of):
    """A run whose input.yaml is broken: error.json there, the other run goes on."""
    good = start_run(make_yaml, cluster, config_of, "A.yaml")
    bad = start_run(make_yaml, cluster, config_of, "B.yaml")
    (bad.run_folder / "input.yaml").write_text("structure: [not, valid\n")
    finish_tasks(cluster, [good, bad])
    results = daemon.cycle(cluster)
    assert results[str(bad.run_folder)].startswith("error: ConfigError")
    assert "not valid YAML" in json.loads((bad.run_folder / ERROR_FILE).read_text())["message"]
    assert "submitted job" in results[str(good.run_folder)]


def test_busy_run_is_skipped(make_yaml, cluster, config_of, monkeypatch):
    """A user command holds the lock: the run waits for the next cycle."""
    monkeypatch.setattr(daemon, "DAEMON_LOCK_WAIT", 0)
    config = start_run(make_yaml, cluster, config_of)
    (config.run_folder / "lock").mkdir()
    assert daemon.cycle(cluster)[str(config.run_folder)].startswith("busy")
    (config.run_folder / "lock").rmdir()


def test_stopped_and_done_runs_are_left_alone(make_yaml, cluster, config_of):
    """The daemon never resumes a stopped run (only "XBulk run" does), also if
    the stop came after it decided to look (advance with resume=False)."""
    config = start_run(make_yaml, cluster, config_of)
    stop(config, run=cluster)
    assert daemon.cycle(cluster) == {}
    assert advance(config, run=cluster, resume=False).startswith("stopped")
    assert load_state(config.run_folder)["stop_reason"]


def test_setup_logging_closes_the_old_file(tmp_path):
    """A daemon goes from run to run for weeks: the log files must be closed."""
    setup_logging(tmp_path / "a", echo=False)
    first = logging.getLogger("XBulk").handlers[0]
    setup_logging(tmp_path / "b", echo=False)
    assert first.stream is None                       # closed
    assert logging.getLogger("XBulk").handlers[0].baseFilename.endswith("b/xbulk.log")


# ------------------------------------------------------------ one daemon only

def info(pid, beat_age=0, interval=120):
    return {"pid": pid, "host": socket.gethostname(), "interval": interval, "started": "x",
            "beat": time.time() - beat_age, "beat_text": "x"}


def test_alive_and_claim():
    """A fresh beat of another live process: refused. An old beat, or a pid
    that no longer exists on this host: the place is free."""
    daemon.home().mkdir(parents=True, exist_ok=True)
    other = os.getppid()                              # a process that exists
    daemon._write_info(info(other))
    assert daemon.is_alive(daemon.read_info())
    assert daemon.claim(120)["pid"] == other
    daemon._write_info(info(other, beat_age=3 * 120 + 61))
    assert not daemon.is_alive(daemon.read_info())
    assert daemon.claim(120) is None and daemon.read_info()["pid"] == os.getpid()
    daemon._write_info(info(2 ** 22 + 12345))         # no such process here
    assert not daemon.is_alive(daemon.read_info())


def test_serve_cycles_and_cleans_up(make_yaml, cluster, config_of):
    config = start_run(make_yaml, cluster, config_of)
    finish_tasks(cluster, [config])
    sleeps = []
    message = daemon.serve(60, run=cluster, sleep=sleeps.append, max_cycles=2)
    assert message == "daemon stopped after 2 cycle(s)"
    assert len(sleeps) == 60                          # one interval, in slices of 1 s
    assert daemon.read_info() is None                 # nobody runs now
    assert "daemon started" in (daemon.home() / daemon.LOG_FILE).read_text()


@pytest.mark.parametrize("how", ["file", "signal"])
def test_serve_stops_between_cycles(cluster, how):
    """A stop request (daemon.stop file, or SIGTERM) is seen within the sleep;
    the daemon ends after the cycle it was in, never in the middle."""
    def sleep(seconds):
        if how == "file":
            (daemon.home() / daemon.STOP_FILE).write_text("stop\n")
        else:
            os.kill(os.getpid(), signal.SIGTERM)
    before = signal.getsignal(signal.SIGTERM)
    assert daemon.serve(60, run=cluster, sleep=sleep) == "daemon stopped after 1 cycle(s)"
    assert signal.getsignal(signal.SIGTERM) == before        # handler given back
    assert not (daemon.home() / daemon.STOP_FILE).exists()


def test_serve_refuses_a_second_daemon(cluster):
    daemon.home().mkdir(parents=True, exist_ok=True)
    daemon._write_info(info(os.getppid()))
    assert daemon.serve(60, run=cluster, max_cycles=1).startswith("a daemon is already running")


# --------------------------------------------------------------- commands

def test_start_is_idempotent(no_real_daemon):
    started, message = daemon.start(120)
    assert started and "daemon started" in message
    command = no_real_daemon.calls[0]
    assert command[1:] == ["-m", "XBulk", "daemon", "start", "--foreground", "--interval", "120"]
    started, message = daemon.start(120)
    assert not started and message.startswith("daemon already running")
    assert len(no_real_daemon.calls) == 1
    with pytest.raises(ValueError):
        daemon.start(10)


def test_stop_and_status_lines():
    assert daemon.status_line().startswith("daemon: NOT RUNNING")
    assert daemon.stop() == "no daemon is running"
    daemon.home().mkdir(parents=True, exist_ok=True)
    daemon._write_info(info(os.getppid(), beat_age=5))
    assert "running on" in daemon.status_line() and "last cycle 5 s ago" in daemon.status_line()


def test_run_command_registers_and_starts_the_daemon(make_yaml, cluster, no_real_daemon, capsys):
    """XBulk run: first phase submitted at once, run registered, daemon started;
    XBulk status shows the daemon; a second XBulk run starts nothing."""
    path = make_yaml()
    assert main(["run", str(path)], run=cluster) == 0
    assert "daemon started" in capsys.readouterr().out
    assert main(["status"], run=cluster) == 0
    out = capsys.readouterr().out
    assert out.splitlines()[0].startswith("daemon: running") and "Au" in out
    assert main(["run", str(path)], run=cluster) == 0
    assert len(no_real_daemon.calls) == 1


def test_run_command_registers_even_if_sbatch_fails(make_yaml, cluster, no_real_daemon):
    """The first sbatch is refused: the run is registered anyway and the
    daemon started, so the next cycle tries again."""
    cluster.refuse_sbatch = 1
    path = make_yaml()
    assert main(["run", str(path)], run=cluster) == 1
    assert len(no_real_daemon.calls) == 1
    results = daemon.cycle(cluster)
    assert any("submitted job" in message for message in results.values())


def test_daemon_command(no_real_daemon, capsys):
    assert main(["daemon", "status"]) == 0
    assert "NOT RUNNING" in capsys.readouterr().out
    assert main(["daemon", "start"]) == 0
    assert "daemon started" in capsys.readouterr().out
    assert main(["daemon", "start", "--quiet"]) == 0
    assert capsys.readouterr().out == ""                    # already running: silent
    assert main(["daemon", "start", "--interval", "5"]) == 1


# ----------------------------------------------------------------- e-mails

class Mailbox:
    """Stands in for daemon.notify: keeps (address, subject, body)."""

    def __init__(self):
        self.mails = []

    def __call__(self, address, subject, body):
        self.mails.append((address, subject, body))
        return True

    @property
    def subjects(self):
        return [subject for _, subject, _ in self.mails]


def with_mail(data):
    data["notify"] = {"email": "me@uni.it"}


def test_mail_when_the_run_is_done(make_yaml, cluster, config_of):
    """One mail when the daemon brings the run to "done", none at later cycles."""
    config = start_run(make_yaml, cluster, config_of, change=with_mail)
    box = Mailbox()
    for _ in range(100):
        finish_tasks(cluster, [config])
        daemon.cycle(cluster, mail=box)
        if load_state(config.run_folder)["phase"] == "done":
            break
    daemon.cycle(cluster, mail=box)
    assert box.subjects == ["XBulk Au: done"]
    address, _, body = box.mails[0]
    assert address == "me@uni.it" and body.startswith("done: ecutwfc") \
        and f"XBulk status {config.run_folder}" in body


def test_mail_when_the_run_stops(make_yaml, cluster, config_of):
    """A failed calculation stops the run: one mail with the reason."""
    config = start_run(make_yaml, cluster, config_of, change=with_mail)
    first, *others = cluster.active()
    cluster.finish(config, first, kind="error", advance_now=False)
    for task in others:
        cluster.finish(config, task, advance_now=False)
    box = Mailbox()
    daemon.cycle(cluster, mail=box)
    daemon.cycle(cluster, mail=box)
    assert box.subjects == ["XBulk Au: stopped"]
    assert "pw.x error" in box.mails[0][2] and "XBulk run to resume" in box.mails[0][2]


def test_one_mail_per_new_error(make_yaml, cluster, config_of):
    """The same error at every cycle: one mail. Another error: one more. The
    address is the one seen at the last good cycle, also when the error is
    that input.yaml cannot be read."""
    config = start_run(make_yaml, cluster, config_of, change=with_mail)
    box = Mailbox()
    daemon.cycle(cluster, mail=box)                            # a good cycle: address known
    (config.run_folder / "input.yaml").write_text("structure: [not, valid\n")
    for _ in range(3):
        daemon.cycle(cluster, mail=box)
    assert box.subjects == ["XBulk Au: error"]
    assert "not valid YAML" in box.mails[0][2]
    (config.run_folder / "input.yaml").write_text("structure: {}\n")
    daemon.cycle(cluster, mail=box)
    assert box.subjects == ["XBulk Au: error", "XBulk Au: error"]


def test_no_notify_no_mail(make_yaml, cluster, config_of):
    config = start_run(make_yaml, cluster, config_of)
    first, *others = cluster.active()
    cluster.finish(config, first, kind="error", advance_now=False)
    for task in others:
        cluster.finish(config, task, advance_now=False)
    box = Mailbox()
    daemon.cycle(cluster, mail=box)
    assert load_state(config.run_folder)["stop_reason"] and box.mails == []


class FakeCommand:
    def __init__(self, returncode=0):
        self.returncode, self.calls = returncode, []

    def __call__(self, command, **kwargs):
        self.calls.append((command, kwargs["input"]))
        import subprocess
        return subprocess.CompletedProcess(command, self.returncode, "", "relay refused")


def test_notify_with_mail_and_sendmail(monkeypatch):
    """mail / mailx: -s subject address, body on stdin; sendmail -t: headers
    and body on stdin. A refused mail is False, never an exception."""
    run = FakeCommand()
    monkeypatch.setattr(daemon, "find_mailer", lambda: ("mail", "/usr/bin/mail"))
    assert daemon.notify("me@uni.it", "XBulk Au: done", "body", run=run)
    assert run.calls[-1] == (["/usr/bin/mail", "-s", "XBulk Au: done", "me@uni.it"], "body\n")
    monkeypatch.setattr(daemon, "find_mailer", lambda: ("sendmail", "/usr/sbin/sendmail"))
    assert daemon.notify("me@uni.it", "XBulk Au: done", "body", run=run)
    assert run.calls[-1] == (["/usr/sbin/sendmail", "-t"],
                             "To: me@uni.it\nSubject: XBulk Au: done\n\nbody\n")
    assert not daemon.notify("me@uni.it", "s", "b", run=FakeCommand(returncode=1))


def test_no_mail_command(monkeypatch, make_yaml, cluster, capsys):
    """No mail command on this host: notify says False (a warning in the
    daemon's log), and "XBulk status" of a run with notify warns."""
    monkeypatch.setattr(daemon, "find_mailer", lambda: None)
    assert not daemon.notify("me@uni.it", "s", "b")
    path = make_yaml(with_mail)
    main(["run", str(path)], run=cluster)
    capsys.readouterr()
    main(["status", str(path)], run=cluster)
    assert "WARNING: no mail command" in capsys.readouterr().out


# ------------------------------------------- the environment of the jobs

class Recorder:
    """A fake SLURM that records the environment of every command."""

    def __init__(self, cluster):
        self.cluster, self.envs = cluster, []

    def __call__(self, command, **kwargs):
        self.envs.append((command[0], kwargs.get("env")))
        return self.cluster(command, **kwargs)


def test_environment_is_kept_private_and_clean():
    """environment.json: no variables of a SLURM job or of the shell, readable
    by the user only."""
    daemon.save_environment({"PATH": "/opt/slurm/bin:/usr/bin", "MODULEPATH": "/m",
                             "SLURM_JOB_ID": "77", "PWD": "/somewhere", "XBULK_DAEMON": "1"})
    assert daemon.load_environment() == {"PATH": "/opt/slurm/bin:/usr/bin", "MODULEPATH": "/m"}
    assert (daemon.home() / daemon.ENV_FILE).stat().st_mode & 0o777 == 0o600


def test_environment_drops_the_login_session():
    """Variables of the login session (per-session TMPDIR, ssh agent, X11,
    Kerberos ticket, terminal) never reach the jobs, which start days later;
    those of the modules and the cluster's own folders do."""
    kept = {"PATH": "/usr/bin", "LD_LIBRARY_PATH": "/opt/qe/lib", "LOADEDMODULES": "qe",
            "MODULEPATH": "/m", "SCRATCH": "/scratch/u", "OMP_NUM_THREADS": "8"}
    session = {"TMPDIR": "/tmp/session-42", "XDG_RUNTIME_DIR": "/run/user/1000",
               "SSH_AUTH_SOCK": "/tmp/ssh-x/agent", "SSH_CONNECTION": "1.2.3.4 5 6.7.8.9 22",
               "KRB5CCNAME": "FILE:/tmp/krb5cc_1000", "DISPLAY": "localhost:10.0",
               "DBUS_SESSION_BUS_ADDRESS": "unix:path=/run/user/1000/bus",
               "SESSION_MANAGER": "local/x", "TERM": "xterm-256color",
               "TERM_PROGRAM": "vscode", "COLORTERM": "truecolor"}
    daemon.save_environment({**kept, **session})
    assert daemon.load_environment() == kept


def test_slurm_commands_get_the_users_environment(make_yaml, cluster, config_of):
    """The daemon gives sbatch and squeue the environment of the last
    "XBulk run", whatever its own (e.g. started by crontab)."""
    config = start_run(make_yaml, cluster, config_of)
    daemon.save_environment({"PATH": "/opt/slurm/bin:/usr/bin", "LOADEDMODULES": "qe"})
    for task in cluster.active():
        cluster.finish(config, task, advance_now=False)
    recorder = Recorder(cluster)
    daemon.cycle(recorder)
    assert recorder.envs and all(env["LOADEDMODULES"] == "qe" for _, env in recorder.envs)
    assert "sbatch" in [name for name, _ in recorder.envs]


def test_run_keeps_the_environment_and_start_uses_it(make_yaml, cluster, no_real_daemon,
                                                     monkeypatch):
    """XBulk run keeps the environment of its shell; the daemon is started
    with it; a "daemon start --quiet" (crontab) does not overwrite it."""
    monkeypatch.setenv("LOADEDMODULES", "python/3.11")
    main(["run", str(make_yaml())], run=cluster)
    assert daemon.load_environment()["LOADEDMODULES"] == "python/3.11"
    assert no_real_daemon.envs[0]["LOADEDMODULES"] == "python/3.11"
    monkeypatch.setenv("LOADEDMODULES", "")
    daemon.home().joinpath(daemon.DAEMON_FILE).unlink()      # the daemon has died
    main(["daemon", "start", "--quiet"])
    assert daemon.load_environment()["LOADEDMODULES"] == "python/3.11"
    assert no_real_daemon.envs[1]["LOADEDMODULES"] == "python/3.11"


def test_daemon_without_slurm_refuses_to_start(cluster, monkeypatch, tmp_path):
    """sbatch / squeue / scancel not in PATH (e.g. crontab's environment): the
    daemon does not start, and says how to start it."""
    import conftest
    folder = tmp_path / "bin"
    folder.mkdir()
    for name in daemon.SLURM_COMMANDS:
        (folder / name).write_text("#!/bin/sh\n")
        (folder / name).chmod(0o755)
    assert conftest.REAL_MISSING_COMMANDS({"PATH": str(folder)}) == []
    assert conftest.REAL_MISSING_COMMANDS({"PATH": "/nowhere"}) == list(daemon.SLURM_COMMANDS)
    monkeypatch.setattr(daemon, "missing_commands", lambda env: ["sbatch"])
    message = daemon.serve(60, run=cluster, max_cycles=1)
    assert message.startswith("sbatch not found in PATH") and "bash -lc" in message
    assert daemon.read_info() is None


# ------------------------------------------------------- new code: reload

def test_code_stamp_follows_the_files(tmp_path, monkeypatch):
    """code_stamp changes when a file of the package changes (an edit, a git
    pull), and not otherwise."""
    (tmp_path / "data").mkdir()
    (tmp_path / "a.py").write_text("x = 1\n")
    (tmp_path / "data" / "db.yaml").write_text("a: 1\n")
    monkeypatch.setattr(daemon, "PACKAGE", tmp_path)
    first = daemon.code_stamp()
    assert daemon.code_stamp() == first
    (tmp_path / "data" / "db.yaml").write_text("a: 22\n")
    assert daemon.code_stamp() != first


def reloading(monkeypatch, works=True):
    """serve with code that changes after the first cycle: code_stamp gives
    "old" until the first sleep, then "new". Returns the list of execv calls."""
    stamps = ["old"]
    calls = []
    monkeypatch.setattr(daemon, "code_stamp", lambda: stamps[-1])
    monkeypatch.setattr(daemon, "_new_code_works",
                        lambda: (True, "") if works else (False, "SyntaxError: bad"))
    monkeypatch.setattr(daemon, "execv", lambda path, args: calls.append(args))
    return stamps, calls


def test_daemon_reloads_new_code(cluster, monkeypatch):
    """After a git pull the daemon replaces itself between two cycles: execv of
    "python -m XBulk daemon start --foreground --quiet" (quiet: the jobs keep the
    environment of the user's XBulk run), and daemon.json still names it."""
    stamps, calls = reloading(monkeypatch)
    message = daemon.serve(60, run=cluster, sleep=lambda s: stamps.append("new"))
    assert message == "daemon reloading with the new code"
    assert calls == [[sys.executable, "-m", "XBulk", "daemon", "start", "--foreground",
                      "--quiet", "--interval", "60"]]
    assert daemon.read_info()["pid"] == os.getpid()           # not removed: same process
    assert "reloading after 1 cycle(s)" in (daemon.home() / daemon.LOG_FILE).read_text()
    # the same process claims again (os.execv keeps the pid)
    assert daemon.claim(60) is None


def test_daemon_keeps_old_code_that_works(cluster, monkeypatch):
    """New code that does not import is not loaded: the daemon goes on with
    the old one, says why once, and does not try that code again."""
    stamps, calls = reloading(monkeypatch, works=False)
    message = daemon.serve(60, run=cluster, sleep=lambda s: stamps.append("new"), max_cycles=3)
    assert message == "daemon stopped after 3 cycle(s)" and calls == []
    log = (daemon.home() / daemon.LOG_FILE).read_text()
    assert log.count("does not import (SyntaxError: bad)") == 1


def test_new_code_works_in_a_new_python():
    """The real check: this code imports in a new python."""
    assert daemon._new_code_works() == (True, "")


def test_status_says_the_daemon_runs_old_code(monkeypatch):
    daemon.home().mkdir(parents=True, exist_ok=True)
    daemon._write_info({**info(os.getpid()), "code": daemon.code_stamp()})
    assert "older code" not in daemon.status_line()
    daemon._write_info({**info(os.getpid()), "code": "something else"})
    assert daemon.status_line().endswith("it runs older code and reloads at its next cycle")


# ------------------------------------------------ a daemon that does not die

def test_cycle_error_outside_the_runs_does_not_kill_the_daemon(cluster):
    """runs.json unreadable: the cycle fails, the daemon logs it and goes on."""
    daemon.home().mkdir(parents=True, exist_ok=True)
    (daemon.home() / "runs.json").write_text("{not json")
    assert daemon.serve(60, run=cluster, sleep=lambda s: None, max_cycles=2) \
        == "daemon stopped after 2 cycle(s)"
    log = (daemon.home() / daemon.LOG_FILE).read_text()
    assert "the cycle failed" in log and "runs.json is not valid JSON" in log


def test_a_daemon_that_finds_another_in_its_place_stops(cluster):
    """It looked dead (a long cycle), another one started: the old one sees
    daemon.json name the other at its next beat, and stops, leaving it alone."""
    def sleep(seconds):
        daemon._write_info(info(os.getppid()))      # another live daemon took over
    message = daemon.serve(60, run=cluster, sleep=sleep, max_cycles=5)
    assert message == "daemon stopped after 1 cycle(s)"
    assert daemon.read_info()["pid"] == os.getppid()
    assert "this one stops" in (daemon.home() / daemon.LOG_FILE).read_text()


def test_beat_after_each_run(make_yaml, cluster, config_of):
    configs = [start_run(make_yaml, cluster, config_of, name) for name in ("A.yaml", "B.yaml")]
    beats = []
    daemon.cycle(cluster, beat=lambda: beats.append(1))
    assert len(beats) == len(configs)


# ------------------------------------------ SLURM unreachable for a moment

class Unreachable:
    """squeue fails as when the controller restarts (a transient error)."""

    def __init__(self, cluster):
        self.cluster = cluster

    def __call__(self, command, **kwargs):
        if command[0] == "squeue":
            import subprocess
            return subprocess.CompletedProcess(command, 1, "", "slurm_load_jobs error: "
                                               "Unable to contact slurm controller")
        return self.cluster(command, **kwargs)


def test_transient_slurm_error_waits_before_complaining(make_yaml, cluster, config_of):
    """For TRANSIENT_GRACE seconds: "try again", no error.json, no mail; then
    an error like the others (one mail)."""
    config = start_run(make_yaml, cluster, config_of, change=with_mail)
    box = Mailbox()
    message = daemon.cycle(Unreachable(cluster), mail=box)[str(config.run_folder)]
    assert message.startswith("SLURM not reachable")
    assert not (config.run_folder / ERROR_FILE).exists() and box.mails == []
    daemon._transient_since[str(config.run_folder)] -= daemon.TRANSIENT_GRACE + 1
    daemon.cycle(Unreachable(cluster), mail=box)
    assert (config.run_folder / ERROR_FILE).exists() and box.subjects == ["XBulk Au: error"]
    # SLURM is back: the clock starts again next time
    daemon.cycle(cluster, mail=box)
    assert str(config.run_folder) not in daemon._transient_since


# ----------------------------------------------------------------- registry

def test_registry_keeps_every_run_and_names_a_broken_file(make_yaml, cluster, config_of):
    for name in ("A.yaml", "B.yaml", "C.yaml"):
        start_run(make_yaml, cluster, config_of, name)
    assert len(json.loads((daemon.home() / "runs.json").read_text())) == 3
    assert not list(daemon.home().glob("*.tmp"))
    (daemon.home() / "runs.json").write_text("{")
    from XBulk.runs import registered_runs
    with pytest.raises(ValueError, match="runs.json is not valid JSON"):
        registered_runs()


def test_start_reports_a_daemon_that_ended_at_once(monkeypatch, capsys):
    """The new process ends before its first beat (e.g. no sbatch in PATH):
    "XBulk daemon start" says why at once, with exit code 1."""
    class Ended:
        def __init__(self, command, **kwargs):
            self.pid = 2 ** 22 + 1
            kwargs["stdout"].write("sbatch, squeue, scancel not found in PATH (/usr/bin)\n")

        def poll(self):
            return 1
    monkeypatch.setattr(daemon, "spawn", Ended)
    started, message = daemon.start(120, sleep=lambda s: None)
    assert not started
    assert message == "the daemon did not start: sbatch, squeue, scancel not found in PATH (/usr/bin)"
    assert main(["daemon", "start", "--quiet"]) == 1
    assert "did not start" in capsys.readouterr().out
