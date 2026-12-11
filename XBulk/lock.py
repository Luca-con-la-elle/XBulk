"""Exclusive access to a folder, shared by every process of XBulk (PLAN.md, section 1).

A run folder is changed by the user's commands ("XBulk run", "XBulk stop") and by
the daemon (daemon.cycle); the folder of the registry and of the daemon's files
(~/.xbulk) by "XBulk run" (runs.register) and by a daemon that starts
(daemon.claim). Each of them takes the Lock of that folder first, so two
processes never change the same files at the same time.

Also here: who acts (who, written in the lock and in every log line), the time
as text (now), and whether a process exists (process_alive).

Used by orchestrator.py (advance, stop), runs.py (register, setup_logging),
state.py (record_error, new_state), daemon.py (claim, cycle, is_alive) and
cli.py ("XBulk results").
"""

import getpass
import logging
import os
import shutil
import socket
import time
import uuid
from datetime import datetime
from pathlib import Path

# Messages go to the logger "XBulk"; runs.setup_logging sends them to xbulk.log
log = logging.getLogger("XBulk")

# How long to wait for another XBulk working on the same folder, and after how
# long a lock is considered left behind by a process that died (an advance
# takes seconds; writing the inputs of a big sweep, less than a minute)
LOCK_WAIT = 300          # s
LOCK_STALE = 900         # s
# A lock.break (Lock._break) older than this was left by a process that died
# while removing a stale lock, which takes milliseconds
BREAK_STALE = 60    # s


class BusyError(RuntimeError):
    """Another XBulk kept the folder locked for longer than the wait."""


def now():
    """Date and time as text, for state.json, the lock and error.json."""
    return datetime.now().isoformat(timespec="seconds")


def who():
    """Who is acting, for the lock and the logs: the daemon (daemon.serve sets
    XBULK_DAEMON in its own environment), or user@host (a command typed on the
    login node). The jobs never run python, so a SLURM task is never "who"."""
    user = f"{getpass.getuser()}@{socket.gethostname()}"
    return f"daemon {user}" if os.environ.get("XBULK_DAEMON") else user


def process_alive(pid):
    """True if a process with this pid exists on this host. os.kill with
    signal 0 sends nothing: it only checks (PermissionError: it exists, but
    belongs to someone else). Used by Lock._abandoned and daemon.is_alive."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


class Lock:
    """Exclusive access to a folder, as a "with" block.

    The lock is a folder: os.mkdir either creates it or fails if it exists, in
    one step, also on network file systems (GPFS, Lustre) where file locks
    (flock) are not always available. Whoever finds it taken waits (polling
    every second) up to `wait` seconds, then gives up with BusyError (the
    daemon waits little and tries again at its next cycle, daemon.cycle; a
    user command waits LOCK_WAIT). A lock is ABANDONED (_abandoned), and
    removed (_break), when it is older than `stale` seconds, or at once when
    its owner ran on this host and its process no longer exists (the daemon
    killed in the middle of an advance, a reboot): a run must not wait
    `stale` seconds for a process that is gone. lock/owner holds: token, host,
    pid, who, when.

    Two rules keep two processes from ever holding it together:
    - Removing a stale lock is done by one process at a time, under a second
      lock, <folder>/lock.break (also a mkdir), and only after checking its age
      AGAIN (_abandoned) under it. Without this, two processes could both see
      the same old lock: the first removes it and takes a new one, the second,
      which had already decided, removes the new one, and both go on.
    - Each lock holds a random token (uuid4) in lock/owner, and its holder
      removes it on release only if the token is still its own: a process that
      held it longer than `stale` (its lock was taken as dead and broken) must
      not remove the lock of the process that came after.
    """

    def __init__(self, folder, wait=LOCK_WAIT, stale=LOCK_STALE, sleep=time.sleep):
        self.path = Path(folder) / "lock"
        self.breaking = Path(folder) / "lock.break"
        self.wait, self.stale, self.sleep = wait, stale, sleep
        self.token = None            # set while this object holds the lock

    def _age(self, path):
        """Seconds since path (a lock folder) was last modified (the owner
        file written inside counts), or None if it does not exist."""
        try:
            return time.time() - path.stat().st_mtime
        except FileNotFoundError:
            return None

    def _owner_fields(self):
        """The words of lock/owner (token, host, pid, who..., when), or []."""
        try:
            return (self.path / "owner").read_text().split()
        except OSError:
            return []

    def _owner(self):
        """The token written in lock/owner, or None (no lock, no file yet)."""
        fields = self._owner_fields()
        return fields[0] if fields else None

    def _abandoned(self):
        """True if the lock was left by a process that is gone: older than
        `stale`, or written on this host by a process that no longer exists
        (a pid of another host cannot be checked: only the age counts there).
        None if there is no lock. Used by __enter__ and _break."""
        age = self._age(self.path)
        if age is None:
            return None
        if age > self.stale:
            return True
        fields = self._owner_fields()
        return (len(fields) >= 3 and fields[1] == socket.gethostname()
                and fields[2].isdigit() and not process_alive(int(fields[2])))

    def __enter__(self):
        waited = 0
        while True:
            token = uuid.uuid4().hex
            try:
                self.path.mkdir()
            except FileExistsError:
                pass
            else:
                try:
                    (self.path / "owner").write_text(
                        f"{token} {socket.gethostname()} {os.getpid()} {who()} {now()}\n")
                except FileNotFoundError:    # removed by hand in the meantime: try again
                    continue
                self.token = token
                return self
            abandoned = self._abandoned()
            if abandoned is None:            # released in the meantime: try again
                continue
            if abandoned:
                self._break()
                continue
            age = self._age(self.path) or 0
            if waited >= self.wait:
                raise BusyError(f"{self.path} is held by another XBulk since {age:.0f} s; "
                                f"if no XBulk is running, remove that folder")
            self.sleep(1)
            waited += 1

    def _break(self):
        """Remove the lock if it is (still) abandoned, as the only process doing it
        (see the class docstring). If another process is breaking it, wait one
        second and let the caller look again. A lock.break left by a process
        that died while breaking (older than BREAK_STALE: breaking takes
        milliseconds) is removed. Used by __enter__."""
        try:
            self.breaking.mkdir()
        except FileExistsError:
            age = self._age(self.breaking)
            if age is not None and age > BREAK_STALE:
                shutil.rmtree(self.breaking, ignore_errors=True)
            else:
                self.sleep(1)
            return
        try:
            # again, now that nobody else can be removing it: if another
            # process broke the old lock and took a new one, this one is fresh
            if self._abandoned():
                log.warning("removing a lock left by a process that is gone (%s)",
                            " ".join(self._owner_fields()[1:]) or "no owner")
                shutil.rmtree(self.path, ignore_errors=True)
        finally:
            shutil.rmtree(self.breaking, ignore_errors=True)

    def __exit__(self, *exc):
        if self.token is None:
            return
        token, self.token = self.token, None
        if self._owner() != token:
            log.warning("the lock of %s was taken by another XBulk (held more than %d s): "
                        "left in place", self.path.parent, self.stale)
            return
        shutil.rmtree(self.path, ignore_errors=True)
