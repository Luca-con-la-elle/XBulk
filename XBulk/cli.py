"""The command XBulk (installed by pip from pyproject.toml, [project.scripts]).

    XBulk run run.yaml [--dry-run]      start a run, or resume a stopped one
    XBulk status [run.yaml]             all runs (one line each), or one run in detail
    XBulk log run.yaml [-n N]           the log of a run (last N lines)
    XBulk results run.yaml              write results.json, tables and plots again
                                        (they are written by the run itself when it
                                        ends; this is for a new plot layout)
    XBulk stop run.yaml                 stop a run: cancel its calculations in SLURM
    XBulk check run.yaml [--new]        test the cluster before the first run (check.py):
                                        tests on the login node, a small job; called
                                        again, shows its report
    XBulk daemon start [--interval S] [--foreground] [--quiet]
    XBulk daemon stop | status          the background process that moves every run
                                        forward (daemon.py); "XBulk run" starts it

Every "run.yaml" may also be the run folder (<run_dir>/<prefix>/), or the copy
<run folder>/input.yaml that XBulk keeps there (runs.resolve).

Every command returns quickly (CLAUDE.md, "Cluster"): the calculations run in
SLURM jobs, and the XBulk daemon (daemon.py), the only long-lived process,
moves every run forward. What every command does is appended to
<run folder>/xbulk.log.

A mistake of the user (config.ConfigError: YAML, cluster section; a SLURM
command that fails; a run locked too long) gives a short message and exit
code 1; anything else is a bug, and shows the full Python traceback.
Also callable as "python -m XBulk ..." (__main__.py).
"""

import argparse
import logging
import subprocess
import sys
from pathlib import Path

from . import daemon
from .check import check
from .config import ConfigError
from .lock import BusyError, Lock
from .orchestrator import advance, stop
from .results import results_folder, summary_text, write_results
from .runs import LOG_FILE, register, registered_runs, resolve, setup_logging
from .slurm import SlurmError
from .state import load_state, save_state
from .status import run_summary, status_text

log = logging.getLogger("XBulk")

# Errors that are not bugs: short message, exit code 1
USER_ERRORS = (ConfigError, SlurmError, BusyError, FileNotFoundError)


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
                                             "sbatch, squeue, python, mail, pw.x, "
                                             "folders (again: show the report)")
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

    return parser.parse_args(argv)


def _status_all():
    """XBulk status without a YAML: one line per registered run."""
    runs = registered_runs()
    if not runs:
        return "no runs yet (XBulk run <file.yaml> starts one)"
    header = f"{'prefix':<16} {'phase':<20} {'calculations':<34} folder"
    return "\n".join([header] + [run_summary(Path(folder)) for folder in runs])


def _daemon(args, run):
    """XBulk daemon start | stop | status (daemon.py). Returns the exit code.
    start is idempotent: a live daemon means nothing to do (exit code 0), so
    crontab can call it every few minutes (with --quiet: then the environment
    is not kept, it is cron's). Used by main."""
    if args.action == "status":
        print(daemon.status_line())
        return 0
    if args.action == "stop":
        print(daemon.stop())
        return 0
    if args.interval < daemon.MIN_INTERVAL:
        raise ConfigError(f"--interval: at least {daemon.MIN_INTERVAL} s")
    if not args.quiet:
        # typed by the user: this environment is the one for the jobs
        # (daemon.save_environment); --quiet is crontab's, almost empty
        daemon.save_environment()
    if args.foreground:
        print(daemon.serve(args.interval, run=run))
        return 0
    started, message = daemon.start(args.interval)
    if started or not args.quiet or message.startswith("the daemon did not start"):
        print(message)
    return 1 if message.startswith("the daemon did not start") else 0


def _register_and_watch(config):
    """After "XBulk run": register the run (XBulk status lists it, the daemon
    moves it on) and start the daemon if it is not alive. Done whenever the run
    has a state, also when the command failed (e.g. sbatch refused once): the
    daemon tries again at its next cycle. The environment of this shell is
    kept for the daemon's SLURM commands (daemon.save_environment). Used by
    main."""
    if load_state(config.run_folder) is None:
        return
    register(config)
    # the environment of this shell is the one the daemon gives to the jobs
    daemon.save_environment()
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
            if config.notify_email and daemon.find_mailer() is None:
                print("WARNING: no mail command (mail, mailx, sendmail) on this host: the "
                      "daemon cannot send the e-mails of notify")
            print(status_text(config, run))
            return 0
        if args.command == "results":
            state = load_state(config.run_folder)
            if state is None:
                print(f"no run yet in {config.run_folder}")
                return 0
            paths = write_results(config, state)
            if state.get("results_error"):
                # written now: the error of the run's own attempt is old news
                with Lock(config.run_folder):
                    state = load_state(config.run_folder)
                    state.pop("results_error", None)
                    save_state(config.run_folder, state)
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

        setup_logging(config.run_folder, echo=True)
        try:
            if args.command == "stop":
                message = stop(config, run)
            else:
                message = advance(config, dry_run=args.dry_run, run=run)
        except Exception:
            log.exception("XBulk %s failed", args.command)
            raise
        finally:
            # registered and watched by the daemon, also if this attempt failed
            if args.command == "run" and not args.dry_run:
                _register_and_watch(config)
        print(message)
        return 0
    except USER_ERRORS as error:
        print(f"XBulk: error: {error}", file=sys.stderr)
        return 1
    except Exception:
        # a bug: the full traceback
        raise
