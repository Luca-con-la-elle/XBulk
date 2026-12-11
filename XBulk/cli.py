"""The command XBulk (installed by pip from pyproject.toml, [project.scripts]).

    XBulk run run.yaml [--dry-run]      start a run, or resume a stopped one
    XBulk status [run.yaml]             all runs (one line each), or one run in detail
    XBulk log run.yaml [-n N]           the log of a run (last N lines)
    XBulk results run.yaml              write results.json, tables and plots again
                                        (they are written by the run itself when it
                                        ends; this is for a new plot layout)
    XBulk stop run.yaml                 stop a run: cancel its calculations in SLURM
    XBulk check run.yaml [--new]        test the cluster before the first run (check.py):
                                        tests on the login node, two small jobs; called
                                        again, shows their reports
    XBulk daemon start [--interval S] [--foreground] [--quiet]
    XBulk daemon stop | status          the background process that moves every run
                                        forward (daemon.py); "XBulk run" starts it
    XBulk advance <run folder>          used by the job scripts (slurm.job_script)
    XBulk advance --watchdog ID <run folder>   used by the watchdog of job array ID
                                        (slurm.watchdog_script)

Every "run.yaml" may also be the run folder (<run_dir>/<prefix>/), or the copy
<run folder>/input.yaml that XBulk keeps there (resolve).

Every command returns quickly (CLAUDE.md, "Cluster"): the calculations run in
SLURM jobs, and the jobs move the run forward themselves (orchestrator.py).
What every command does is appended to <run folder>/xbulk.log.

A mistake of the user (config.ConfigError: YAML, cluster section; a SLURM
command that fails; a run locked too long) gives a short message and exit
code 1; anything else is a bug, and shows the full Python traceback.

"XBulk advance", run by a job, has nobody watching it: when it fails, the
failure is also written to <run folder>/error.json (orchestrator.record_error,
shown by "XBulk status"), and the exit code is not 0, so SLURM marks the task
FAILED (an e-mail with mail-type: FAIL). Exit code 3: this advance stopped
the run (a failed calculation, a sweep that does not converge, ...).
Also callable as "python -m XBulk ..." (__main__.py).
"""

import argparse
import logging
import subprocess
import sys
from pathlib import Path

from . import daemon
from .check import check
from .config import ConfigError, load_config
from .orchestrator import (INPUT_FILE, JOB_LOCK_WAIT, LOCK_WAIT, LOG_FILE, STATE_FILE, BusyError,
                           advance, load_state, record_error, register, registered_runs,
                           run_summary, status_text, stop, who)
from .results import results_folder, summary_text, write_results
from .slurm import SlurmError

log = logging.getLogger("XBulk")

# Errors that are not bugs: short message, exit code 1
USER_ERRORS = (ConfigError, SlurmError, BusyError, FileNotFoundError)

# Exit code of "XBulk advance" when it has just stopped the run (see above)
STOPPED_BY_ADVANCE = 3


def setup_logging(folder, echo):
    """Send the messages of the logger "XBulk" to <folder>/xbulk.log (always)
    and, with echo, to the screen. Each line: date, who (user@host or SLURM
    task), level, message. Called once per command, after the YAML is read,
    and by daemon.cycle before each run: the old handlers are CLOSED, not only
    removed, or a daemon that goes from run to run for days would keep every
    log file open."""
    for handler in list(log.handlers):
        log.removeHandler(handler)
        handler.close()
    log.setLevel(logging.INFO)
    log.propagate = False                 # do not print twice through the root logger
    folder.mkdir(parents=True, exist_ok=True)
    to_file = logging.FileHandler(folder / LOG_FILE)
    to_file.setFormatter(logging.Formatter(f"%(asctime)s  {who()}  %(levelname)-7s %(message)s",
                                           "%Y-%m-%d %H:%M:%S"))
    log.addHandler(to_file)
    if echo:
        to_screen = logging.StreamHandler(sys.stdout)
        to_screen.setFormatter(logging.Formatter("%(message)s"))
        log.addHandler(to_screen)


def resolve(target):
    """The Config of a command line argument, which may be:
    - the user's YAML: read as it is;
    - a run folder, or <run folder>/input.yaml: the copy kept by the run
      (orchestrator.copy_input), read with the folder of the user's YAML as
      the start of relative paths and with the prefix of the run, both from
      state.json. So "XBulk status Au/" works, and the jobs ("XBulk advance
      <run folder>") do not depend on the user's YAML staying where it was.
    Raises FileNotFoundError for a folder that is not a run folder, and
    ConfigError if the folder was moved (its YAML would put the run elsewhere).
    Used by main."""
    path = Path(target).expanduser().resolve()
    if path.is_dir():
        folder = path
    elif path.name == INPUT_FILE and (path.parent / STATE_FILE).exists():
        folder = path.parent
    else:
        return load_config(path)
    state = load_state(folder)
    copy = folder / INPUT_FILE
    if state is None or not copy.exists():
        raise FileNotFoundError(f"{folder} is not a run folder (no {STATE_FILE} and "
                                f"{INPUT_FILE}): give the YAML file")
    base = state.get("source_dir") or Path(state["yaml"]).parent
    config = load_config(copy, base=base, default_prefix=state["prefix"])
    if config.run_folder != folder:
        raise ConfigError(f"{folder} was moved: its input puts the run in {config.run_folder}. "
                          "Move it back, or set run_dir in the YAML")
    return config


def parse_arguments(argv):
    parser = argparse.ArgumentParser(
        prog="XBulk", description="Bulk structure optimization with Quantum ESPRESSO on SLURM.")
    commands = parser.add_subparsers(dest="command", required=True, metavar="command")

    # "yaml": the user's YAML, or a run folder (see resolve)
    start = commands.add_parser("run", help="start a run, or resume a stopped one")
    start.add_argument("yaml", type=Path)
    start.add_argument("--dry-run", action="store_true",
                       help="optional check, new run only: write the inputs and the job "
                            "script of the first phase, submit nothing")

    status = commands.add_parser("status", help="all runs, or one run in detail")
    status.add_argument("yaml", type=Path, nargs="?")

    show_log = commands.add_parser("log", help="the log of a run")
    show_log.add_argument("yaml", type=Path)
    show_log.add_argument("-n", type=int, default=None, help="only the last N lines")

    redo = commands.add_parser("results", help="write the results and plots again "
                                                "(after a change of the plot layout)")
    redo.add_argument("yaml", type=Path)

    halt = commands.add_parser("stop", help="stop a run (cancel its calculations in SLURM)")
    halt.add_argument("yaml", type=Path)

    test = commands.add_parser("check", help="test the cluster before the first run: "
                                             "sbatch, squeue, python, pw.x, folders "
                                             "(again: show the reports)")
    test.add_argument("yaml", type=Path)
    test.add_argument("--new", action="store_true",
                      help="forget the last check and start a new one")

    background = commands.add_parser("daemon", help="the background process that moves every "
                                                    "run forward: start, stop, status")
    background.add_argument("action", choices=("start", "stop", "status"))
    background.add_argument("--interval", type=int, default=daemon.DEFAULT_INTERVAL,
                            help=f"seconds between two cycles (default {daemon.DEFAULT_INTERVAL}, "
                                 f"at least {daemon.MIN_INTERVAL})")
    background.add_argument("--foreground", action="store_true",
                            help="run in this terminal instead of detached (e.g. in tmux)")
    background.add_argument("--quiet", action="store_true",
                            help="print nothing when a daemon is already running (for crontab)")

    # used by the job scripts: without help= it is not listed by "XBulk --help"
    step = commands.add_parser("advance")
    step.add_argument("yaml", type=Path)
    # the job array whose watchdog is calling (orchestrator.advance, watchdog=)
    step.add_argument("--watchdog", default=None, help=argparse.SUPPRESS)
    return parser.parse_args(argv)


def _status_all():
    """XBulk status without a YAML: one line per registered run."""
    runs = registered_runs()
    if not runs:
        return "no runs yet (XBulk run <file.yaml> starts one)"
    header = f"{'prefix':<16} {'phase':<20} {'calculations':<34} folder"
    return "\n".join([header] + [run_summary(Path(folder)) for folder in runs])


def _record(target, error):
    """error.json in the run folder of "XBulk advance <target>" (a folder, or
    its input.yaml). Best effort: if even that fails, the SLURM log of the task
    still has the message. Used by main."""
    folder = Path(target).expanduser().resolve()
    folder = folder.parent if folder.is_file() else folder
    try:
        record_error(folder, f"{type(error).__name__}: {error}")
    except OSError:
        pass


def _daemon(args, run):
    """XBulk daemon start | stop | status (daemon.py). Returns the exit code.
    start is idempotent: a live daemon means nothing to do (exit code 0), so
    crontab can call it every few minutes. Used by main."""
    if args.action == "status":
        print(daemon.status_line())
        return 0
    if args.action == "stop":
        print(daemon.stop())
        return 0
    if args.interval < daemon.MIN_INTERVAL:
        raise ConfigError(f"--interval: at least {daemon.MIN_INTERVAL} s")
    if args.foreground:
        print(daemon.serve(args.interval, run=run))
        return 0
    started, message = daemon.start(args.interval)
    if started or not args.quiet:
        print(message)
    return 0


def _register_and_watch(config):
    """After "XBulk run": register the run (XBulk status lists it, the daemon
    moves it on) and start the daemon if it is not alive. Done whenever the run
    has a state, also when the command failed (e.g. sbatch refused once): the
    daemon tries again at its next cycle. Used by main."""
    if load_state(config.run_folder) is None:
        return
    register(config)
    started, message = daemon.start()
    print(message if started else daemon.status_line())


def main(argv=None, run=subprocess.run):
    """Entry point of the command. argv: the arguments (default: the command
    line); run: subprocess.run, or a fake SLURM in tests/test_cli.py.
    Returns the exit code."""
    args = parse_arguments(argv)
    try:
        if args.command == "daemon":
            return _daemon(args, run)
        if args.command == "status" and args.yaml is None:
            print(daemon.status_line())
            print(_status_all())
            return 0
        config = resolve(args.yaml)
        if args.command == "status":
            print(daemon.status_line())
            print(status_text(config, run))
            return 0
        if args.command == "results":
            state = load_state(config.run_folder)
            if state is None:
                print(f"no run yet in {config.run_folder}")
                return 0
            paths = write_results(config, state)
            print(summary_text(config, state))
            print(f"{len(paths)} files in {results_folder(config)}")
            return 0
        if args.command == "check":
            # no log and no lock: the check does not touch the run (check.py)
            print(check(config, new=args.new, run=run))
            return 0
        if args.command == "log":
            path = config.run_folder / LOG_FILE
            if not path.exists():
                print(f"no log yet: {path}")
                return 0
            lines = path.read_text().splitlines()
            print("\n".join(lines[-args.n:] if args.n else lines))
            return 0

        setup_logging(config.run_folder, echo=args.command != "advance")
        from_job = args.command == "advance"
        before = load_state(config.run_folder)
        try:
            if args.command == "stop":
                message = stop(config, run)
            else:
                # a task waits for the lock longer than a stale lock lives:
                # it may be the last one, nobody else would move the run on
                watchdog = getattr(args, "watchdog", None)
                message = advance(config, from_job=from_job and watchdog is None,
                                  watchdog=watchdog, dry_run=getattr(args, "dry_run", False),
                                  run=run, lock_wait=JOB_LOCK_WAIT if from_job else LOCK_WAIT)
        except Exception:
            # also into the log: from a job, this is the only readable trace
            log.exception("XBulk %s failed", args.command)
            raise
        finally:
            # registered and watched by the daemon, also if this attempt failed
            if args.command == "run" and not args.dry_run:
                _register_and_watch(config)
        print(message)
        after = load_state(config.run_folder)
        if (from_job and after and after["stop_reason"]
                and not (before and before["stop_reason"])):
            return STOPPED_BY_ADVANCE              # the task fails: SLURM can send a mail
        return 0
    except USER_ERRORS as error:
        if args.command == "advance":
            _record(args.yaml, error)
        print(f"XBulk: error: {error}", file=sys.stderr)
        return 1
    except Exception as error:
        # a bug: recorded for "XBulk status" too when no one is watching (a job),
        # then the full traceback
        if args.command == "advance":
            _record(args.yaml, error)
        raise
