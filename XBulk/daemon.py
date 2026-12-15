"""The daemon: one background process per user, on the login node, that moves
every run forward (decision of 2026-12-11, kept by the slim rewrite).

Every `interval` seconds (default 120) it does one BEAT (beat):
  1. reads the global log (log.Log): the active runs and their YAML files;
  2. one squeue for all of them (slurm.queue);
  3. for each run: reads its YAML (config.load_config) and calls
     workflow.advance, which checks the calculations of the current step,
     submits the next ones, or ends the run (DONE / FAILED in the log).
An error of one run (e.g. its YAML no longer readable) is written once in the
log as "ERROR <why>" and does not stop the others; a failing squeue is a note
of the daemon in the log and the beat is skipped (a running task must never
be taken for ended).

Everything the daemon knows is on disk (the files of the calculations and
the log), so a daemon that stops (logout, reboot, "XBulk daemon stop") and is
started again goes on where the old one was.

A new version of XBulk (git pull, pip install) is picked up by itself
(2026-12-15): a running Python process keeps the code it imported at its
start, so the daemon, alive for days, would go on with the OLD code while
"XBulk run" uses the new one (it happened: prove_XBulk/*_v3, started 2 minutes
after the commit, were computed by a daemon of the night before). Between two
beats the daemon compares the newest modification time of its package's .py
files (code_mtime) with the one at its start; if it is newer, it writes
"code changed: daemon restarting" in the log and replaces itself
(os.execv, restart) with a new "python -m XBulk daemon start --foreground":
same pid, the new code. Never in the middle of a beat.

Files, in ~/.xbulk ($XBULK_HOME in the tests): daemon.pid ("<pid> <host>",
touched at every beat: its age says when the last beat was) and daemon.stop
(asks a running daemon to stop at its next second of sleep). Nothing else:
what the daemon has to say goes to the log.

Started by "XBulk run" and "XBulk daemon start" (cli.py), idempotent: a live
daemon is left alone. For restarts after a reboot, a crontab line:
    */10 * * * * bash -lc "$HOME/.local/bin/XBulk daemon start"
(a login shell and the full path: cron knows neither ~/.local/bin nor modules).
"""

import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

from . import slurm
from .config import load_config
from .log import Log
from .workflow import advance

DEFAULT_INTERVAL = 120          # s between two beats

# The function that starts the detached daemon; the tests replace it
# (conftest.FakePopen), so that no real daemon is ever started by them.
spawn = subprocess.Popen


def home():
    """The folder of the log and of the daemon's files (log.default_path)."""
    from .log import default_path
    return default_path().parent


def _pid_file():
    return home() / "daemon.pid"


def _stop_file():
    return home() / "daemon.stop"


def command(interval):
    """The command line of a detached daemon: this python, the package as a
    module, in the foreground. Used by start and restart."""
    return [sys.executable, "-m", "XBulk", "daemon", "start", "--foreground",
            "--interval", str(interval)]


def code_mtime():
    """The newest modification time (s since the epoch) of the .py files of
    the XBulk package (the folder of this file: the git checkout for an
    editable install). Used by serve: newer than at the daemon's start = new code."""
    return max(path.stat().st_mtime for path in Path(__file__).parent.glob("*.py"))


def restart(interval):
    """Replace this process with a new daemon (command): os.execv runs the new
    program in the same process (same pid, so daemon.pid stays right) and
    never returns. Used by serve when the code changed; the tests give a fake."""
    os.execv(sys.executable, command(interval))


def is_self():
    """True if daemon.pid names this very process on this host: the daemon
    after restart (os.execv keeps the pid). Used by "XBulk daemon start
    --foreground" (cli.cmd_daemon), which otherwise refuses to start next to
    a live daemon."""
    info = read_pid()
    return info is not None and info[0] == os.getpid() and info[1] == socket.gethostname()


def read_pid():
    """(pid, host, seconds since the last beat) from daemon.pid, or None."""
    path = _pid_file()
    try:
        pid, host = path.read_text().split()
        return int(pid), host, time.time() - path.stat().st_mtime
    except (OSError, ValueError):
        return None


def is_alive(interval=DEFAULT_INTERVAL):
    """True if a daemon is running. On this host: its process exists. On
    another login node (shared home): its last beat is younger than three
    intervals + 60 s (its process cannot be seen from here)."""
    info = read_pid()
    if info is None:
        return False
    pid, host, age = info
    if host != socket.gethostname():
        return age < 3 * interval + 60
    try:
        os.kill(pid, 0)                 # signal 0: only asks whether the process exists
    except ProcessLookupError:
        return False
    except PermissionError:             # exists, but belongs to someone else
        return True
    return True


def beat(run=subprocess.run):
    """One beat: advance every active run (module docstring). Returns
    {prefix: status of workflow.advance, or "error"}. Used by serve and the tests."""
    log = Log()
    runs = log.active_runs()
    if not runs:
        return {}
    try:
        states = slurm.queue(run=run)
    except slurm.SlurmError as error:
        log.note(f"squeue failed, beat skipped: {error}")
        return {}
    results = {}
    for prefix, yaml in runs.items():
        try:
            config = load_config(yaml)
            results[prefix], _ = advance(config, log, states, run=run)
        except Exception as error:      # noqa: BLE001 - one run must not stop the others
            why = f"ERROR {type(error).__name__}: {error}"
            if log.last_event(prefix, "-", "-") != why.replace("|", "/").replace("\n", " "):
                log.write(SimpleNamespace(prefix=prefix, elements=(), pseudos={}), "-", "-", why)
            results[prefix] = "error"
    return results


def serve(interval=DEFAULT_INTERVAL, run=subprocess.run, sleep=time.sleep, max_beats=None,
          restart=restart):
    """The daemon's loop (in the detached process): write daemon.pid, then a
    beat every `interval` s until SIGTERM / SIGINT or daemon.stop. Only
    between two beats: never in the middle of an advance. After each beat,
    if the code changed (code_mtime newer than at the start), restart(interval):
    the new code in the same process (module docstring); daemon.pid is kept for
    it. max_beats, restart: for the tests. Called by "XBulk daemon start
    --foreground" (cli.py)."""
    stop = {"now": False}
    started = code_mtime()                  # the code this process has imported
    changed = False

    def ask_to_stop(number, frame):
        stop["now"] = True
    for number in (signal.SIGTERM, signal.SIGINT):
        signal.signal(number, ask_to_stop)
    _stop_file().unlink(missing_ok=True)
    home().mkdir(parents=True, exist_ok=True)
    _pid_file().write_text(f"{os.getpid()} {socket.gethostname()}\n")
    Log().note(f"daemon started (pid {os.getpid()}, every {interval} s)")
    beats = 0
    try:
        while not stop["now"]:
            try:
                beat(run)
            except Exception as error:      # noqa: BLE001 - the daemon never dies of a beat
                Log().note(f"beat failed: {type(error).__name__}: {error}")
            _pid_file().touch()             # the time of the last beat
            beats += 1
            if code_mtime() > started:
                changed = True
                break
            if max_beats is not None and beats >= max_beats:
                break
            for _ in range(int(interval)):  # one second at a time: stop at once
                if stop["now"] or _stop_file().exists():
                    stop["now"] = True
                    break
                sleep(1)
    finally:
        if not changed:
            _pid_file().unlink(missing_ok=True)
            _stop_file().unlink(missing_ok=True)
            Log().note("daemon stopped")
    if changed:
        Log().note(f"code changed: daemon restarting (pid {os.getpid()})")
        restart(interval)


def start(interval=DEFAULT_INTERVAL):
    """Start a detached daemon, unless one is alive. Returns True if started.

    The new process runs "python -m XBulk daemon start --foreground" with the
    python of this command; start_new_session: it survives the end of this
    command and of the login shell. Its output goes nowhere: what it has to
    say goes to the log. Used by cli.py ("XBulk run", "XBulk daemon start")."""
    if is_alive(interval):
        return False
    home().mkdir(parents=True, exist_ok=True)
    spawn(command(interval),
          stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
          start_new_session=True, cwd=str(home()))
    return True


def stop():
    """Ask the daemon to stop: daemon.stop (seen within a second, also from
    another login node), and SIGTERM if it runs on this host. Returns False
    if no daemon was alive. Used by "XBulk daemon stop" (cli.py)."""
    info = read_pid()
    if info is None or not is_alive():
        return False
    _stop_file().touch()
    pid, host, _ = info
    if host == socket.gethostname():
        try:
            os.kill(pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    return True


def status_line():
    """One line on the daemon, for "XBulk status" and "XBulk daemon status"."""
    info = read_pid()
    if info is None or not is_alive():
        return "daemon: not running (XBulk daemon start)"
    pid, host, age = info
    return f"daemon: running, pid {pid} on {host}, last beat {age:.0f} s ago"
