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

Each beat runs in a CHILD process ("python -m XBulk daemon beat", child_beat;
2026-12-16): the login nodes of leonardo kill any process after 600 s of CPU
time (ulimit -t 600, soft = hard: SIGKILL, nothing can be written), and a
daemon that did every beat itself (~3 s of CPU each, the replay reads every
.pwo of every run) was killed after ~7 hours (XSurf's daemon, 2026-12-16
09:53: its Si_001 looked "RUNNING" for hours; this one had 3 min after 19 h). The limit counts per process and a child starts from 0,
so the daemon itself only sleeps and waits. A beat that fails (an exception
outside the runs, a crash, a kill, longer than BEAT_TIMEOUT) is a note in the
log, with the reason, and the next beat comes as usual.

Fast beats for the engine mlip (user, 2026-12-28): a calculation of a model
takes seconds, so with a beat every 120 s a run of 5 phases took 10 minutes for
1 s of computing (prove_XBulk/limits/mlip_Au_emt on leonardo). While some active
run has engine mlip (mlip_runs, told by the child of the beat: MLIP_MARK), the
next beat comes after FAST_INTERVAL s and advances ONLY those runs ("XBulk daemon
beat --mlip-only"); a full beat (every run) still comes every `interval` s; with
no mlip run left the daemon is back to `interval`. ONE daemon, two rhythms: a
second daemon could advance the same run at the same time and submit a group
twice (the log is the only lock).

A daemon that dies without "XBulk daemon stop" (killed, reboot) leaves
daemon.pid behind: status_line says DEAD with the time of its last beat, and
the next daemon writes in the log that the previous one ended without stopping
(serve). The crontab line below starts it again within 10 minutes.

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

import yaml

from . import slurm
from .config import load_config
from .log import Log
from .workflow import advance

DEFAULT_INTERVAL = 120          # s between two beats
FAST_INTERVAL = 15              # s between two beats while an mlip run is active (module docstring)
# printed by "XBulk daemon beat" (cli.cmd_daemon) when some active run has engine
# mlip: child_beat reads it and serve takes the fast rhythm
MLIP_MARK = "mlip runs active"
BEAT_TIMEOUT = 1800             # s: a beat (child process) longer than this is killed

# The function that runs the child of a beat (child_beat); the tests replace it
# (conftest), so that no test ever starts a real child.
run_child = subprocess.run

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


def beat_command(mlip_only=False):
    """The command line of one beat in a child process: this python, the
    package as a module ("XBulk daemon beat", cli.cmd_daemon -> beat), with
    --mlip-only for a fast beat (module docstring). Used by child_beat."""
    return [sys.executable, "-m", "XBulk", "daemon", "beat"] + (["--mlip-only"] if mlip_only else [])


def child_beat(mlip_only=False):
    """One beat in a child process (module docstring: the CPU-time limit of
    the login node counts per process). Waits for it, at most BEAT_TIMEOUT s.
    A beat that does not end well is a note in the log with the reason (the
    signal that killed it, its exit code and the last line it printed, or the
    timeout); the daemon goes on. Returns True if the child said that some
    active run has engine mlip (MLIP_MARK: the next beat is a fast one), else
    False. Used by serve (the default beat)."""
    try:
        done = run_child(beat_command(mlip_only), capture_output=True, text=True,
                         timeout=BEAT_TIMEOUT, cwd=str(home()))
    except subprocess.TimeoutExpired:
        Log().note(f"beat killed: longer than {BEAT_TIMEOUT} s")
        return False
    if done.returncode != 0:
        if done.returncode < 0:            # subprocess: -N = killed by signal N
            how = f"killed by {signal.Signals(-done.returncode).name}"
        else:
            how = f"exit code {done.returncode}"
        lines = (done.stderr or done.stdout or "").strip().splitlines()
        Log().note(f"beat failed ({how})" + (f": {lines[-1]}" if lines else ""))
        return False
    return MLIP_MARK in (done.stdout or "").splitlines()


def mlip_runs(log):
    """{prefix: YAML} of the active runs whose input has engine mlip. Only the
    "engine" entry is read (yaml.safe_load, no config.load_config: cheap, it runs
    at every beat); a YAML that cannot be read is not counted (beat reports it).
    Used by beat (mlip_only) and cli.cmd_daemon (MLIP_MARK)."""
    out = {}
    for prefix, path in log.active_runs().items():
        try:
            data = yaml.safe_load(Path(path).read_text()) or {}
        except (OSError, yaml.YAMLError):
            continue
        if isinstance(data, dict) and data.get("engine") == "mlip":
            out[prefix] = path
    return out


def beat(run=subprocess.run, mlip_only=False):
    """One beat: advance every active run (module docstring), or only those with
    engine mlip (mlip_only: a fast beat, mlip_runs). Returns {prefix: status of
    workflow.advance, or "error"}. Used by serve and the tests."""
    log = Log()
    runs = mlip_runs(log) if mlip_only else log.active_runs()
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


def previous_death():
    """The note on a daemon that ended without stopping, or None.

    A daemon stopped normally removes daemon.pid (serve); one that was killed
    (SIGKILL of the CPU-time limit, a reboot) leaves it, with the time of its
    last beat. A pid file of THIS process is not a death: the same daemon
    after restart (os.execv keeps the pid). Used by serve, before it writes
    its own pid file."""
    info = read_pid()
    if info is None or (info[0] == os.getpid() and info[1] == socket.gethostname()):
        return None
    pid, host, age = info
    last = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(time.time() - age))
    return (f"the previous daemon (pid {pid} on {host}) ended without stopping: last beat "
            f"{last}; killed? (the CPU-time limit of the login node, a reboot)")


def serve(interval=DEFAULT_INTERVAL, beat_once=child_beat, sleep=time.sleep, max_beats=None,
          restart=restart):
    """The daemon's loop (in the detached process): write daemon.pid, then a
    beat every `interval` s until SIGTERM / SIGINT or daemon.stop. Only
    between two beats: never in the middle of an advance. Each beat is
    beat_once(mlip_only): child_beat, a child process (module docstring); the
    tests give one in this process. When it returns True (an mlip run is
    active) the next beat comes after FAST_INTERVAL s and is mlip_only, until
    `interval` s have passed since the last full beat (module docstring). After each beat, if the code changed (code_mtime
    newer than at the start), restart(interval): the new code in the same
    process (module docstring); daemon.pid is kept for it. A daemon pid file
    left by a daemon that died: a note first (previous_death).
    max_beats, restart: for the tests. Called by "XBulk daemon start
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
    death = previous_death()
    if death is not None:
        Log().note(death)
    _pid_file().write_text(f"{os.getpid()} {socket.gethostname()}\n")
    Log().note(f"daemon started (pid {os.getpid()}, every {interval} s)")
    beats = 0
    fast = False                            # an mlip run was active at the last beat
    since_full = interval                   # s since the last full beat: the first is full
    try:
        while not stop["now"]:
            full = not fast or since_full >= interval
            try:
                fast = beat_once(mlip_only=not full) is True
            except Exception as error:      # noqa: BLE001 - the daemon never dies of a beat
                Log().note(f"beat failed: {type(error).__name__}: {error}")
                fast = False
            if full:
                since_full = 0
            _pid_file().touch()             # the time of the last beat
            beats += 1
            if code_mtime() > started:
                changed = True
                break
            if max_beats is not None and beats >= max_beats:
                break
            wait = FAST_INTERVAL if fast else max(1, int(interval) - since_full)
            for _ in range(int(wait)):      # one second at a time: stop at once
                if stop["now"] or _stop_file().exists():
                    stop["now"] = True
                    break
                sleep(1)
                since_full += 1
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
    """One line on the daemon, for "XBulk status" and "XBulk daemon status".
    Three cases: running; not running (stopped normally: no daemon.pid); DEAD
    (daemon.pid left behind: it died without "XBulk daemon stop", e.g. killed
    by the CPU-time limit of the login node; nothing advances)."""
    info = read_pid()
    if info is None:
        return "daemon: not running (XBulk daemon start)"
    pid, host, age = info
    if not is_alive():
        last = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(time.time() - age))
        return (f"daemon: DEAD (pid {pid} on {host}, last beat {last}, {age / 3600:.1f} h ago; "
                f"it ended without 'XBulk daemon stop'): XBulk daemon start")
    return f"daemon: running, pid {pid} on {host}, last beat {age:.0f} s ago"
