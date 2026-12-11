"""The XBulk daemon: one background process per user that moves every run forward.

How a run moves (PLAN.md, section 1; decision of 2026-12-11): the jobs only
run pw.x and write <name>.end. This daemon, on the login node, wakes up every
`interval` seconds and does one CYCLE: for every registered run that is not
done and not stopped it calls orchestrator.advance, the same step that
"XBulk run" does by hand: collect the calculations that have ended (their
marker, or squeue no longer lists them), restart, decide, submit. Then it
sleeps again. sbatch and squeue run only here, on the login node.

One daemon for all the runs of the user (not one per run): one process to
keep alive, one squeue per cycle for every run (CachedRun), and a run started
or resumed with "XBulk run" is picked up at the next cycle without starting
anything.

Files, in the folder of the registry ($XBULK_HOME, default ~/.xbulk; the home
is shared by the login nodes, so the daemon is seen from all of them):
    daemon.json    who runs the daemon: pid, host, started, last beat, interval
    daemon.log     what the daemon did (rotated: 1 MB x 3)
    daemon.out     its standard output and error (crashes before the log starts)
    daemon.stop    a request to stop, written by "XBulk daemon stop"
    environment.json  the environment of the user's last "XBulk run" (or
                   "XBulk daemon start"), readable by the user only: the daemon
                   gives it to sbatch / squeue / scancel at every cycle, so the
                   jobs get the environment of a login shell (PATH, the
                   "module" command, ...) also when the daemon itself was
                   started by crontab, whose environment is almost empty
    lock/          taken while a daemon starts (lock.Lock): never two

Alive: the last beat is younger than 3 intervals + 60 s, and, when it runs on
this host, its process exists. "XBulk daemon start" is idempotent (a live
daemon: nothing to do, exit code 0), so a crontab line can restart it after
a logout or a reboot of the login node (a login shell, bash -l, and the full
path: cron knows neither ~/.local/bin nor the modules):
    */10 * * * * bash -lc "$HOME/.local/bin/XBulk daemon start --quiet"

E-mails (notify section of the YAML, Config.notify_email): the daemon writes
when a run ends, when it stops (the reason), and when an advance fails with
an error different from the last one (notify, with the mail command of the
login node: mail / mailx, else sendmail). One mail per event: a run stuck on
the same error does not write at every cycle.

New code (review of 2026-12-11): XBulk is installed with "pip install -e", so
a "git pull" changes the files at once, but a running daemon keeps the
modules it imported when it started: the commands would use the new code
and the daemon the old one, on the same state.json. So at the start of each
cycle the daemon compares code_stamp with the one it started with; when the
files have changed it checks that the new code imports (_new_code_works) and
replaces itself with a fresh process of the same pid (os.execv), between two
cycles. Code that does not import is not loaded: the old daemon goes on and
says why in its log.

Used by cli.py ("XBulk daemon start | stop | status"; "XBulk run" starts it if
it is not alive; "XBulk status" shows status_line, and find_mailer).
"""

import hashlib
import json
import logging
import logging.handlers
import os
import shutil
import signal
import socket
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

from .lock import BusyError, Lock, process_alive
from .orchestrator import advance
from .runs import registered_runs, registry_path, resolve, setup_logging
from .slurm import SlurmError
from .state import load_state, read_error, record_error

DAEMON_FILE = "daemon.json"
LOG_FILE = "daemon.log"
OUT_FILE = "daemon.out"
STOP_FILE = "daemon.stop"
ENV_FILE = "environment.json"
CRONTAB_LINE = '*/10 * * * * bash -lc "$HOME/.local/bin/XBulk daemon start --quiet"'

DEFAULT_INTERVAL = 120       # s between two cycles
MIN_INTERVAL = 30            # s: schedulers ask users not to call squeue too often
# How long a cycle waits for the lock of one run (a user command working on
# it): then the run is skipped and looked at again at the next cycle
DAEMON_LOCK_WAIT = 10        # s
# Seconds to wait, after starting a detached daemon, for its first beat
START_WAIT = 10
# A TRANSIENT SLURM error (the controller busy or unreachable, slurm.SlurmError
# .transient) of a run is only "try again" for this long; then it is an error
# like the others (error.json, a mail). A restart of the controller must not
# send one mail per run.
TRANSIENT_GRACE = 900        # s
# Commands the daemon needs in its PATH
SLURM_COMMANDS = ("sbatch", "squeue", "scancel")
# Variables of the environment not to keep (environment.json). The jobs start
# hours or days after the "XBulk run" that saved them, from another session,
# so nothing that belongs to THAT login session may reach them:
# - the current shell: PWD, OLDPWD, SHLVL, _ ;
# - a SLURM job ("XBulk run" typed inside an allocation must not give its
#   job's variables to every later job): SLURM_* ;
# - the login session (review of 2026-12-11): TMPDIR and XDG_* (on many
#   clusters per-session folders, removed at logout: MPI or pw.x would fail
#   to write there), SSH_* and KRB5* (agent sockets, tickets that expire),
#   DISPLAY, DBUS_SESSION_BUS_ADDRESS, SESSION_MANAGER (the desktop / X11 of
#   the session), TERM* and COLORTERM (the terminal: a job has none);
# - the daemon's own mark, XBULK_DAEMON.
ENV_DROP = ("PWD", "OLDPWD", "SHLVL", "_", "XBULK_DAEMON", "TMPDIR", "DISPLAY",
            "DBUS_SESSION_BUS_ADDRESS", "SESSION_MANAGER", "COLORTERM")
ENV_DROP_PREFIXES = ("SLURM_", "XDG_", "SSH_", "KRB5", "TERM")


class TakenOver(Exception):
    """daemon.json names another live daemon: this one must stop (_beat)."""

# The program that starts a detached daemon: subprocess.Popen, replaced in the
# tests (tests/conftest.py) so that no real daemon is ever started there
spawn = subprocess.Popen
# The call that replaces the daemon with a fresh process (serve, new code):
# os.execv, replaced in the tests (tests/test_daemon.py), which must go on
execv = os.execv
# The files whose change means new code (code_stamp): the package itself
PACKAGE = Path(__file__).parent

# The daemon's own logger: not "XBulk", whose handlers point to the log of the
# run being advanced (runs.setup_logging), and not propagated to it
dlog = logging.getLogger("xbulk_daemon")


# ------------------------------------------------------------------ files

def home():
    """The folder of the registry and of the daemon's files ($XBULK_HOME)."""
    return registry_path().parent


def read_info():
    """The content of daemon.json, or None (no daemon ever started, or unreadable)."""
    try:
        return json.loads((home() / DAEMON_FILE).read_text())
    except (OSError, ValueError):
        return None


def _write_info(info):
    """Write daemon.json atomically (temporary file + os.replace)."""
    path = home() / DAEMON_FILE
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(info, indent=1))
    os.replace(temporary, path)


def code_stamp():
    """A short fingerprint of the code of XBulk as it is on disk now: sha1 of
    the name, modification time (ns) and size of every XBulk/*.py and
    XBulk/data/*.yaml. Any edit or "git pull" changes it; reading it takes
    milliseconds (no file is read, only their stat). Stored in daemon.json by
    claim; compared by serve (reload) and status_line."""
    digest = hashlib.sha1()
    for path in sorted([*PACKAGE.glob("*.py"), *PACKAGE.glob("data/*.yaml")]):
        info = path.stat()
        digest.update(f"{path.relative_to(PACKAGE)} {info.st_mtime_ns} {info.st_size}\n".encode())
    return digest.hexdigest()[:12]


def _new_code_works():
    """(True, "") if the code on disk imports in a new python (the whole
    command: XBulk.cli imports every module), else (False, the last line of
    the error). Run before the daemon replaces itself (serve): a "git pull"
    that leaves a syntax error must not kill the only process that moves the
    runs. Replaced in the tests."""
    try:
        result = subprocess.run([sys.executable, "-c", "import XBulk.cli"], capture_output=True,
                                text=True, timeout=120, stdin=subprocess.DEVNULL)
    except (OSError, subprocess.TimeoutExpired) as error:
        return False, str(error)
    if result.returncode == 0:
        return True, ""
    lines = (result.stderr or result.stdout).strip().splitlines()
    return False, lines[-1] if lines else f"exit code {result.returncode}"


def is_alive(info, clock=time.time):
    """True if the daemon described by info (read_info) is running: its last
    beat is younger than 3 intervals + 60 s, and, if it runs on this host, its
    process exists. Used by start, status_line, cli.py."""
    if not info:
        return False
    if clock() - info["beat"] > 3 * info["interval"] + 60:
        return False
    if info["host"] == socket.gethostname() and not process_alive(info["pid"]):
        return False
    return True


# ------------------------------------------------------------- environment

def save_environment(env=None):
    """Keep the environment of this command (default os.environ) in
    environment.json, without ENV_DROP and SLURM_*, readable and writable by
    the user only (0600: it may hold tokens). Called by cli.py for "XBulk run"
    and "XBulk daemon start" typed by the user (not with --quiet: crontab's
    environment is the one NOT to keep). Read by load_environment."""
    data = {key: value for key, value in (os.environ if env is None else env).items()
            if key not in ENV_DROP and not key.startswith(ENV_DROP_PREFIXES)}
    folder = home()
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / ENV_FILE
    temporary = folder / f"{ENV_FILE}.{os.getpid()}.tmp"
    # os.open with mode 0o600: the file is born private (no window where
    # others could read it)
    descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(descriptor, "w") as file:
        json.dump(data, file)
    os.replace(temporary, path)


def load_environment():
    """The environment kept by save_environment, or None. Used by start (the
    daemon's own environment) and cycle (the SLURM commands, every cycle: the
    last "XBulk run" counts)."""
    try:
        return json.loads((home() / ENV_FILE).read_text())
    except (OSError, ValueError):
        return None


def missing_commands(env):
    """The SLURM_COMMANDS not found in the PATH of env. Used by serve: a daemon
    that cannot submit or ask the queue refuses to start, with the reason."""
    return [name for name in SLURM_COMMANDS if shutil.which(name, path=env.get("PATH", "")) is None]


# ------------------------------------------------------------------ e-mails

# Where sendmail usually is when it is not in PATH
SENDMAIL_PLACES = ("/usr/sbin/sendmail", "/usr/lib/sendmail")
# The address of each run seen in a good cycle: for the mail of an error that
# prevents reading its input.yaml (then the address is not known otherwise)
_addresses = {}
_no_mailer_warned = []


def find_mailer():
    """The mail command of this host: ("mail", path) for mail or mailx (they
    take -s <subject> <address> and the body on stdin), ("sendmail", path)
    (headers and body on stdin, -t: the address from the To: header), or
    None. Used by notify and cli.py (status warns if there is none)."""
    for name in ("mail", "mailx"):
        path = shutil.which(name)
        if path:
            return "mail", path
    path = shutil.which("sendmail") or next(
        (place for place in SENDMAIL_PLACES if os.access(place, os.X_OK)), None)
    return ("sendmail", path) if path else None


def notify(address, subject, body, run=subprocess.run):
    """Send one e-mail; True if the mail command accepted it. Never raises: a
    mail that cannot be sent is a warning in the daemon's log (no mail command
    on this host: said once). Used by cycle (the events of the runs)."""
    mailer = find_mailer()
    if mailer is None:
        if not _no_mailer_warned:
            dlog.warning("no mail command (mail, mailx, sendmail) on this host: e-mails of "
                         "the notify section are not sent")
            _no_mailer_warned.append(True)
        return False
    kind, path = mailer
    if kind == "mail":
        command, text = [path, "-s", subject, address], body + "\n"
    else:
        command, text = [path, "-t"], f"To: {address}\nSubject: {subject}\n\n{body}\n"
    try:
        result = run(command, input=text, text=True, capture_output=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired) as error:
        dlog.warning("mail to %s not sent: %s", address, error)
        return False
    if result.returncode != 0:
        dlog.warning("mail to %s not sent: %s", address, result.stderr.strip())
        return False
    dlog.info("mail to %s: %s", address, subject)
    return True


def _events(folder, before, after, message):
    """The e-mails one advance calls for: (subject, body) for a run that has
    just ended, or just stopped. Used by cycle."""
    events = []
    where = f"run folder: {folder}\nXBulk status {folder}  (details; the log: XBulk log {folder})"
    if after["phase"] == "done" and before["phase"] != "done":
        events.append((f"XBulk {folder.name}: done", f"{message}\n\n{where}"))
    if after["stop_reason"] and not before["stop_reason"]:
        events.append((f"XBulk {folder.name}: stopped",
                       f"The run has stopped: {after['stop_reason']}\n\n{where}\n"
                       "Fix the cause, then XBulk run to resume it."))
    return events


# ------------------------------------------------------------------ one cycle

class CachedRun:
    """subprocess.run that answers the same squeue command once per cycle.

    Every run asks "squeue -h -r -u <user> ..." (slurm.job_states), the same
    command: the first answer is kept and given to the others, so one cycle
    calls squeue once whatever the number of runs. Other commands (sbatch,
    scancel) always run. A failure is not kept: the next run asks again.
    env: the environment of every command (load_environment), or None (the
    daemon's own)."""

    def __init__(self, run, env=None):
        self.run, self.answers, self.env = run, {}, env

    def __call__(self, command, **kwargs):
        if self.env is not None:
            kwargs.setdefault("env", self.env)
        if command[0] != "squeue":
            return self.run(command, **kwargs)
        key = tuple(command)
        if key not in self.answers:
            result = self.run(command, **kwargs)
            if result.returncode != 0:
                return result
            self.answers[key] = result
        return self.answers[key]


def _beat(info):
    """Update the beat in daemon.json. Done at the start of each cycle and
    after each run (a long cycle must not look like a dead daemon). If
    daemon.json names another daemon that is alive (one started while this
    one looked dead), raise TakenOver: this one stops, never two at once.
    Used by serve."""
    current = read_info()
    if (current and (current["pid"], current["host"]) != (info["pid"], info["host"])
            and is_alive(current)):
        raise TakenOver(current)
    info["beat"] = time.time()
    info["beat_text"] = datetime.now().isoformat(timespec="seconds")
    _write_info(info)


# when each run first met the transient SLURM error it still has (cycle)
_transient_since = {}


def cycle(run=subprocess.run, mail=None, beat=None):
    """One look at every registered run: advance those that are neither done
    nor stopped. Returns {run folder: what advance said, or the error}.

    A run whose lock is held (a user command is working on it) is skipped: the
    next cycle looks again. An error of one run is written to its error.json
    (state.record_error, shown by "XBulk status") and to the daemon's
    log, and the other runs go on. advance gets resume=False: the daemon never
    resumes a run the user, or XBulk, has stopped.
    mail(address, subject, body): notify, or a fake in the tests; called for
    the events of runs with an address (_events; a new error).
    beat(): called after each run (serve: _beat), may raise TakenOver.
    A transient SLURM error (the controller unreachable for a moment) is only
    "try again" during TRANSIENT_GRACE seconds: no error.json, no mail.
    SLURM commands get the environment of the user's last "XBulk run"
    (load_environment, read at every cycle).
    Used by serve and the tests.
    """
    mail = mail or notify
    cached = CachedRun(run, load_environment())
    results = {}
    for name in registered_runs():
        folder = Path(name)
        try:
            state = load_state(folder)
        except (OSError, ValueError) as error:
            dlog.warning("%s: state.json unreadable (%s): skipped", folder, error)
            continue
        if state is None or state["phase"] == "done" or state["stop_reason"]:
            continue
        logged = False                  # the "XBulk" logger points to this run's xbulk.log
        try:
            config = resolve(folder)
            _addresses[str(folder)] = config.notify_email
            setup_logging(config.run_folder, echo=False)
            logged = True
            message = advance(config, run=cached, lock_wait=DAEMON_LOCK_WAIT, resume=False)
            _transient_since.pop(str(folder), None)
            address = config.notify_email
            if address:
                after = load_state(folder)
                for subject, body in _events(folder, state, after, message):
                    mail(address, subject, body)
        except BusyError:
            message = "busy (another XBulk holds its lock): next cycle"
        except Exception as error:                     # noqa: BLE001 (one run must not stop the others)
            if isinstance(error, SlurmError) and error.transient:
                since = _transient_since.setdefault(str(folder), time.time())
                if time.time() - since < TRANSIENT_GRACE:
                    message = f"SLURM not reachable ({error}): next cycle"
                    results[str(folder)] = message
                    dlog.warning("%s: %s", folder.name, message)
                    if beat:
                        beat()
                    continue
            dlog.exception("%s: advance failed", folder)
            if logged:                  # else the handler still points to the previous run
                logging.getLogger("XBulk").exception("the daemon could not move the run on")
            text = f"{type(error).__name__}: {error}"
            previous = read_error(folder)
            record_error(folder, text)
            message = f"error: {text}"
            address = _addresses.get(str(folder))
            # one mail per new error, not one per cycle
            if address and not (previous and previous["message"] == text):
                mail(address, f"XBulk {folder.name}: error",
                     f"The daemon could not move the run on:\n{text}\n\nrun folder: {folder}\n"
                     "It tries again at every cycle; fix the cause (XBulk status for details).")
        results[str(folder)] = message
        dlog.info("%s: %s", folder.name, message)
        if beat:
            beat()
    return results


# --------------------------------------------------------------- the loop

def _setup_log():
    """daemon.log, rotated at 1 MB with 3 old copies (the daemon runs for weeks)."""
    for handler in list(dlog.handlers):
        dlog.removeHandler(handler)
        handler.close()
    home().mkdir(parents=True, exist_ok=True)          # the first daemon of a new account
    handler = logging.handlers.RotatingFileHandler(home() / LOG_FILE, maxBytes=1_000_000,
                                                   backupCount=3)
    handler.setFormatter(logging.Formatter("%(asctime)s  %(levelname)-7s %(message)s",
                                           "%Y-%m-%d %H:%M:%S"))
    dlog.addHandler(handler)
    dlog.setLevel(logging.INFO)
    dlog.propagate = False


def claim(interval):
    """Become THE daemon: under the lock of the daemon's folder, refuse if a
    live daemon exists (return its info), else write daemon.json with this
    process and remove an old stop request (return None). A daemon that
    replaced itself with new code (serve) has the same pid: it claims again.
    Used by serve."""
    folder = home()
    folder.mkdir(parents=True, exist_ok=True)
    with Lock(folder, wait=START_WAIT):
        info = read_info()
        if is_alive(info) and not (info["host"] == socket.gethostname()
                                   and info["pid"] == os.getpid()):
            return info
        (folder / STOP_FILE).unlink(missing_ok=True)
        now = time.time()
        # code: the code this process runs (code_stamp; status_line, serve)
        _write_info({"pid": os.getpid(), "host": socket.gethostname(), "interval": interval,
                     "started": datetime.now().isoformat(timespec="seconds"), "beat": now,
                     "beat_text": datetime.now().isoformat(timespec="seconds"),
                     "code": code_stamp()})
    return None


def serve(interval=DEFAULT_INTERVAL, run=subprocess.run, sleep=time.sleep, max_cycles=None):
    """Be the daemon: claim, then cycle and sleep until stopped. Returns a
    one-line message. Stops on SIGTERM / SIGINT or a daemon.stop file, always
    BETWEEN two cycles (never in the middle of an advance): the signal only
    sets a flag. When the code on disk changes (code_stamp) and imports
    (_new_code_works), the daemon replaces itself between two cycles with
    "python -m XBulk daemon start --foreground --quiet" (execv: same pid, so
    daemon.json stays valid; --quiet: environment.json is not overwritten with
    the daemon's own environment). max_cycles: for the tests. Used by cli.py
    ("XBulk daemon start --foreground")."""
    _setup_log()
    missing = missing_commands(os.environ)
    if missing:
        message = (f"{', '.join(missing)} not found in PATH ({os.environ.get('PATH', '')}): "
                   "the daemon could not submit or watch jobs. Start it from a login shell "
                   f"(XBulk run, XBulk daemon start; in crontab: {CRONTAB_LINE})")
        dlog.error(message)
        return message
    other = claim(interval)
    if other is not None:
        return f"a daemon is already running on {other['host']} (pid {other['pid']})"
    os.environ["XBULK_DAEMON"] = "1"           # lock.who: "daemon user@host" in the logs
    info = read_info()
    stopping = []
    previous = {}

    def ask_to_stop(number, frame):
        stopping.append(number)

    for number in (signal.SIGTERM, signal.SIGINT):
        previous[number] = signal.signal(number, ask_to_stop)
    dlog.info("daemon started on %s (pid %d), a cycle every %d s", info["host"], info["pid"],
              interval)
    cycles = 0
    running = info["code"]           # the code this process imported (claim)
    refused = set()                  # new code that did not import: not tried again
    reload = False
    try:
        while not stopping and not (home() / STOP_FILE).exists():
            stamp = code_stamp()
            if stamp != running and stamp not in refused:
                works, why = _new_code_works()
                if works:
                    reload = True
                    break
                refused.add(stamp)
                dlog.error("the code of XBulk has changed but does not import (%s): this "
                           "daemon goes on with the old code; fix it, it reloads by itself", why)
            try:
                _beat(info)
                cycle(run, beat=lambda: _beat(info))
            except TakenOver as other:
                dlog.warning("another daemon runs on %s (pid %s): this one stops",
                             other.args[0]["host"], other.args[0]["pid"])
                break
            except Exception:                  # noqa: BLE001 (the daemon must not die)
                # outside the runs (runs.json unreadable, the home full, ...):
                # logged, and the next cycle tries again
                dlog.exception("the cycle failed; trying again at the next one")
            cycles += 1
            if max_cycles is not None and cycles >= max_cycles:
                break
            # sleep in slices of 1 s: a stop request is seen at once
            for _ in range(int(interval)):
                if stopping or (home() / STOP_FILE).exists():
                    break
                sleep(1)
    finally:
        for number, handler in previous.items():
            signal.signal(number, handler)
        if reload:
            # the same process goes on with the new code: daemon.json stays
            dlog.info("new code of XBulk (%s -> %s): reloading after %d cycle(s)",
                      running, code_stamp(), cycles)
        else:
            # daemon.json says "nobody" only if it still names this process
            current = read_info()
            if current and current["pid"] == info["pid"] and current["host"] == info["host"]:
                (home() / DAEMON_FILE).unlink(missing_ok=True)
            (home() / STOP_FILE).unlink(missing_ok=True)
            dlog.info("daemon stopped after %d cycle(s)", cycles)
    if reload:
        for handler in list(dlog.handlers):        # flushed and closed before the exec
            dlog.removeHandler(handler)
            handler.close()
        execv(sys.executable, [sys.executable, "-m", "XBulk", "daemon", "start", "--foreground",
                               "--quiet", "--interval", str(int(interval))])
        return "daemon reloading with the new code"      # only when execv is a fake
    return f"daemon stopped after {cycles} cycle(s)"


# --------------------------------------------------------------- commands

def start(interval=DEFAULT_INTERVAL, clock=time.time, sleep=time.sleep):
    """Start a detached daemon if none is alive; return (started, message).

    The new process is "python -m XBulk daemon start --foreground", with the
    same python (absolute path) and environment, in a new session
    (start_new_session: it survives the end of this command and of the
    terminal), stdin from /dev/null, output appended to daemon.out, with the
    environment of environment.json (load_environment). Then wait
    up to START_WAIT s for its first beat; if it ends before (e.g. no sbatch in
    its PATH), its last line is the answer. Idempotent: with a live daemon,
    nothing is started. Used by cli.py ("XBulk daemon start", "XBulk run")."""
    if interval < MIN_INTERVAL:
        raise ValueError(f"interval: at least {MIN_INTERVAL} s (schedulers ask users not to "
                         "call squeue too often)")
    info = read_info()
    if is_alive(info, clock):
        return False, f"daemon already running on {info['host']} (pid {info['pid']})"
    folder = home()
    folder.mkdir(parents=True, exist_ok=True)
    # the environment of the user's last "XBulk run" (save_environment), also
    # when this command comes from crontab: the daemon's python may need the
    # libraries of a module (LD_LIBRARY_PATH), and its SLURM commands a PATH
    environment = load_environment() or dict(os.environ)
    with open(folder / OUT_FILE, "a") as out:
        process = spawn([sys.executable, "-m", "XBulk", "daemon", "start", "--foreground",
                         "--interval", str(int(interval))],
                        stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT,
                        cwd=folder, start_new_session=True, env=environment)
    for _ in range(START_WAIT):
        info = read_info()
        if info and info["pid"] == process.pid:
            return True, f"daemon started on {info['host']} (pid {process.pid}), " \
                         f"a cycle every {int(interval)} s"
        if process.poll() is not None:
            # it has already ended: its reason is the last line it printed
            lines = (folder / OUT_FILE).read_text(errors="replace").strip().splitlines()
            return False, ("the daemon did not start: " + (lines[-1] if lines else
                                                            f"see {folder / OUT_FILE}"))
        sleep(1)
    return True, (f"daemon launched (pid {process.pid}) but it has not reported yet: "
                  f"XBulk daemon status, and {folder / OUT_FILE} if it does not start")


def stop():
    """Ask the daemon to stop: the file daemon.stop (seen from any login node,
    within 1 s), and SIGTERM if it runs on this host. It ends its cycle first.
    Used by cli.py ("XBulk daemon stop")."""
    info = read_info()
    if not is_alive(info):
        return "no daemon is running"
    (home() / STOP_FILE).write_text(f"stop requested {datetime.now().isoformat()}\n")
    if info["host"] == socket.gethostname():
        try:
            os.kill(info["pid"], signal.SIGTERM)
        except ProcessLookupError:
            pass
    return f"daemon on {info['host']} (pid {info['pid']}) asked to stop"


def status_line(clock=time.time):
    """One line about the daemon, for every "XBulk status" and "XBulk daemon
    status". Used by cli.py."""
    info = read_info()
    if not is_alive(info, clock):
        return ("daemon: NOT RUNNING, no run moves forward (XBulk daemon start, "
                "or XBulk run <file.yaml>)")
    age = clock() - info["beat"]
    line = (f"daemon: running on {info['host']} (pid {info['pid']}), last cycle {age:.0f} s ago, "
            f"every {info['interval']} s")
    # daemon.json of a daemon is runtime data, not a run: .get, a daemon of an
    # older XBulk may not have written it
    if info.get("code") and info["code"] != code_stamp():
        line += "; it runs older code and reloads at its next cycle"
    return line
