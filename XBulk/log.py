"""The global log of XBulk: ~/.xbulk/xbulk.log, one file for every run.

Besides the runs' own folders it is the only file XBulk keeps (decision of
2026-12-12): no state file. Each line of a run is ALSO appended to the run's own
log, <run folder>/<prefix>.log (user, 2026-12-15, as in XSurf: the history of a
run next to its calculations; run_log_path). The global log stays the one that
is read back (active runs, submissions): the run log is only for the user. The
messages of the daemon itself (Log.note) and the ERROR of a run whose YAML
cannot be read (no run folder known) go only to the global log.
One line per event:

    2026-12-12 10:00:00 | Au | Au | Au.upf | 1_ecut | Au_ecut_50_a_4.0800_k_6_6_6 | SUBMIT 1000_0
    time                | prefix | elements | pseudopotentials | phase | point | event
    (engine mlip: "mlip:<model>" instead of the pseudopotentials, potentials)

- run events have phase and point "-": "RUN START <yaml>", "DONE <results file>", "FAILED <why>",
  "STOP"; the latest one says whether the run is active (active_runs: the
  daemon's list of runs, daemon.beat);
- calculation events: "SUBMIT <job>_<task>" ("SUBMIT <job>_<task> restart <k>" for
  the k-th restart of a calculation stopped by max_seconds), "RUNNING", "OK", "FAILED <why>";
  the phase is the folder of the calculation (workflow.py), the point its name;
- "SENDING <name1>:restart <k> <name2>:..." (a phase, point "-"): the job array of these
  calculations is about to be given to sbatch. Their SUBMIT lines follow when sbatch has
  answered; if they do not (sbatch too slow, daemon killed), nobody knows whether SLURM took the
  job: the workflow looks for it before anything else (Log.unconfirmed, workflow.Replay.recover);
- "ERROR <why>": a run that cannot be advanced (e.g. its YAML cannot be read),
  written once by the daemon; the run stays active and is tried at every beat;
- messages of the daemon itself (Log.note): prefix "-", phase "daemon".

What the workflow reads back (workflow.Replay.group): the last SUBMIT of a
calculation (its job, to ask squeue), whether it came before the last RUN
START (a failed calculation of an earlier start is submitted again), and the
last event (so that OK, RUNNING and FAILED are written once, not at every
beat). Everything else is read from the files of the calculations.

Fields never contain "|": prefixes, names and phases are XBulk's own; the
text of an event has its "|" replaced.
"""

import os
from dataclasses import dataclass, field
from datetime import datetime
import time
from pathlib import Path

SEPARATOR = " | "
STAMP = "%Y-%m-%d %H:%M:%S"     # the time of a line
NO_POINT = "-"                  # phase and point of the run events


@dataclass
class Sending:
    """A job array given to sbatch without the SUBMIT lines of all its calculations
    (Log.unconfirmed). Used by workflow.confirm and workflow.Replay.recover."""
    time: datetime                 # of the SENDING line
    newest: int                    # the highest job id the run had logged before it (0: none)
    job: str | None = None         # the job, if some of its SUBMIT lines were written
    tasks: dict = field(default_factory=dict)    # {name: (task, " restart <k>" or "")} of the
                                   # calculations still without SUBMIT


class _NoRun:
    """Stands for a config in Log.note: no prefix, no elements."""
    prefix = NO_POINT
    elements = ()
    pseudos = {}


_NO_RUN = _NoRun()


def potentials(config):
    """The fourth field of a line: what gives the energies of the run. pw.x: its
    pseudopotential files, one per element ("Au.upf"); engine mlip (2026-12-22):
    "mlip:" and the name of the model file (or the model's name), e.g.
    "mlip:medium-mpa-0.model". Read with a default: the log also gets stand-ins
    for a config without an engine (_NoRun, the ERROR of an unreadable YAML in
    daemon.beat). Used by Log.write."""
    if getattr(config, "engine", "qe") == "mlip":
        return f"mlip:{Path(config.mlip.model).name}"
    return ",".join(config.pseudos[e] for e in config.elements)


def run_log_path(config):
    """<run folder>/<prefix>.log: the log of one run (config.Config.run_folder),
    or None for an object without a run folder (Log.note, the ERROR of a run
    whose YAML cannot be read, daemon.beat). Used by Log.write."""
    folder = getattr(config, "run_folder", None)
    return None if folder is None else Path(folder) / f"{config.prefix}.log"


def default_path():
    """~/.xbulk/xbulk.log, or $XBULK_HOME/xbulk.log (the tests set XBULK_HOME)."""
    return Path(os.environ.get("XBULK_HOME") or Path.home() / ".xbulk") / "xbulk.log"


def times(prefix, path=None):
    """When a run started and when each of its phases was first submitted:
    (first "RUN START" of `prefix`, {phase: first SUBMIT}), datetimes from the
    log's own time stamps (Log.entries keeps none). Reads the global log (or
    `path`). Used by output.cost_lines (the elapsed time of each phase)."""
    path = Path(path) if path else default_path()
    start, submits = None, {}
    if not path.exists():
        return start, submits
    for line in path.read_text(errors="replace").splitlines():
        fields = line.split(SEPARATOR)
        if len(fields) != 7 or fields[1] != prefix:
            continue
        try:
            stamp = datetime.strptime(fields[0], STAMP)
        except ValueError:
            continue
        if fields[6].startswith("RUN START") and start is None:
            start = stamp
        elif fields[6].startswith("SUBMIT"):
            submits.setdefault(fields[4], stamp)
    return start, submits


class Log:
    """The log, read once when made (the daemon makes one per beat) and kept
    in memory together with what this process writes. Used by workflow.py
    daemon.py and cli.py."""

    def __init__(self, path=None):
        self.path = Path(path) if path else default_path()
        self.entries = []                  # (prefix, phase, point, event), in order
        self.stamps = []                   # the time of each entry, as written (unconfirmed)
        if self.path.exists():
            for line in self.path.read_text(errors="replace").splitlines():
                fields = line.split(SEPARATOR)
                if len(fields) == 7:
                    self.entries.append((fields[1], fields[4], fields[5], fields[6]))
                    self.stamps.append(fields[0])

    def write(self, config, phase, point, event):
        """Append one line to the global log and to the run's log (run_log_path):
        config gives prefix, elements, potentials (potentials) and the run folder."""
        event = event.replace("|", "/").replace("\n", " ")
        fields = [time.strftime(STAMP), config.prefix, ",".join(config.elements),
                  potentials(config), phase, point, event]
        line = SEPARATOR.join(fields) + "\n"
        for path in (self.path, run_log_path(config)):
            if path is not None:
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open("a") as file:
                    file.write(line)
        self.entries.append((config.prefix, phase, point, event))
        self.stamps.append(fields[0])

    def sending(self, config, phase, notes):
        """The line written just before sbatch (module docstring). notes: {name: " restart
        <k>" or ""} in the order of the tasks. Used by workflow.Replay._submit."""
        self.write(config, phase, NO_POINT, "SENDING " + ":".join(
            f"{note.strip()} {name}".strip() for name, note in notes.items()))

    def note(self, text):
        """A message of the daemon itself, of no run (e.g. squeue failed):
        prefix, elements and pseudopotentials "-", phase "daemon". Used by daemon.py."""
        self.write(_NO_RUN, "daemon", NO_POINT, text)

    def run_event(self, config, event):
        """A run event: "RUN START <yaml>", "DONE <results file>", "FAILED <why>", "STOP"."""
        self.write(config, NO_POINT, NO_POINT, event)

    # ------------------------------------------------------------- reading

    def _last(self, prefix, phase, point, start=""):
        """(index, event) of the last entry of (prefix, phase, point) whose
        event starts with `start`, or (-1, None)."""
        for i in range(len(self.entries) - 1, -1, -1):
            p, ph, pt, event = self.entries[i]
            if p == prefix and ph == phase and pt == point and event.startswith(start):
                return i, event
        return -1, None

    def last_event(self, prefix, phase, point):
        """The last event of a calculation, or None."""
        return self._last(prefix, phase, point)[1]

    def last_start(self, prefix):
        """Index of the last "RUN START" of the run (-1: never started)."""
        return self._last(prefix, NO_POINT, NO_POINT, "RUN START")[0]

    def last_submit(self, prefix, phase, point):
        """(index, job id, task) of the last SUBMIT of a calculation, or None."""
        i, event = self._last(prefix, phase, point, "SUBMIT ")
        if event is None:
            return None
        job, _, task = event.split()[1].partition("_")
        return i, job, int(task)

    def submissions(self, prefix, phase, point):
        """How many times a calculation has been submitted from scratch (SUBMIT
        lines, the restarts excluded: they have their own limit, max_restarts).
        Used by workflow.Replay.group: at most workflow.MAX_SUBMISSIONS."""
        return sum(1 for p, ph, pt, event in self.entries
                   if p == prefix and ph == phase and pt == point
                   and event.startswith("SUBMIT ") and " restart " not in event)

    def restarts(self, prefix, phase, point, since=-1):
        """How many restarts of a calculation were submitted after the entry
        `since` (Log.last_start: the current start of the run). Used by
        workflow.Replay.group: at most max_restarts per start."""
        return sum(1 for i, (p, ph, pt, event) in enumerate(self.entries)
                   if i > since and p == prefix and ph == phase and pt == point
                   and event.startswith("SUBMIT ") and " restart " in event)

    def jobs(self, prefix, phase, point, since=-1):
        """How many jobs of a calculation (restarts or not) were submitted after the
        entry `since` (Log.last_start). Used by workflow.Replay.stalled."""
        return sum(1 for i, (p, ph, pt, event) in enumerate(self.entries)
                   if i > since and p == prefix and ph == phase and pt == point
                   and event.startswith("SUBMIT "))

    def unconfirmed(self, prefix):
        """{phase: Sending} of the job arrays of a run whose SENDING line is not followed
        by the SUBMIT of every calculation; {} almost always. Only the last SENDING of a
        phase counts: a new one is written when the old job was given up for lost. Used by
        workflow.Replay.recover and cli.cmd_stop."""
        pending, newest = {}, 0
        for stamp, (p, phase, point, event) in zip(self.stamps, self.entries):
            if p != prefix:
                continue
            if event.startswith("SENDING "):
                pending[phase] = Sending(datetime.strptime(stamp, STAMP), newest)
                for task, text in enumerate(event[len("SENDING "):].split(":")):
                    note, _, name = text.rpartition(" ")
                    pending[phase].tasks[name] = (task, f" {note}" if note else "")
            elif event.startswith("SUBMIT "):
                job = event.split()[1].partition("_")[0]
                newest = max(newest, int(job))
                if phase in pending:
                    pending[phase].job = job
                    pending[phase].tasks.pop(point, None)
                    if not pending[phase].tasks:
                        del pending[phase]
        return pending

    def active_runs(self):
        """{prefix: yaml path} of the runs whose last run event is RUN START."""
        runs = {}
        for prefix, phase, point, event in self.entries:
            if phase == NO_POINT and point == NO_POINT:
                if event.startswith("RUN START "):
                    runs[prefix] = event[len("RUN START "):]
                elif event.split()[0] in ("DONE", "FAILED", "STOP"):
                    runs.pop(prefix, None)
        return runs

    def submitted_jobs(self, prefix):
        """Every job id the run has submitted (for "XBulk stop": scancel)."""
        return sorted({event.split()[1].split("_")[0] for p, _, _, event in self.entries
                       if p == prefix and event.startswith("SUBMIT ")})
