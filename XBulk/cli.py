"""The XBulk command (installed by install.sh in ~/.local/bin; also
"python -m XBulk ..."). Every command ends at once: the work is done by the
daemon (daemon.py), in the background.

    XBulk run file.yaml            start (or restart) a run: reads the YAML (only
                                   what is needed is checked, config.load_config),
                                   writes <run folder>/job.sh, writes "RUN START"
                                   in the log and starts the daemon if needed
    XBulk stop file.yaml           scancel the run's jobs still in the queue; "STOP"
    XBulk status [file.yaml] [-n N]
                                   the daemon and every active run; or the last N
                                   lines of the log of one run
    XBulk daemon start [--interval S] [--foreground] | stop | status

A run that FAILED or was STOPped is restarted by "XBulk run": its good
calculations are kept, the failed or cancelled ones are submitted again
(workflow.Replay.group).
"""

import argparse
import subprocess
import sys
from pathlib import Path

from . import daemon, slurm
from .config import ConfigError, load_config
from .log import SEPARATOR, Log


def cmd_run(args, run=subprocess.run):
    """XBulk run: job.sh, RUN START, daemon. The first jobs are submitted by
    the daemon's next beat (at once if it has just started): only the daemon
    submits, so two processes never submit the same calculation."""
    config = load_config(args.file)
    slurm.write_job_script(config)
    Log().run_event(config, f"RUN START {config.source}")
    started = daemon.start()
    print(f"{config.prefix}: started, folder {config.run_folder}")
    print("daemon started" if started else daemon.status_line())
    return 0


def cmd_stop(args, run=subprocess.run):
    """XBulk stop: cancel the jobs of the run that are still in the queue."""
    config = load_config(args.file)
    log = Log()
    queued = {key.split("_")[0] for key in slurm.queue(run=run)}
    jobs = [job for job in log.submitted_jobs(config.prefix) if job in queued]
    slurm.cancel(jobs, run=run)
    log.run_event(config, "STOP")
    print(f"{config.prefix}: stopped, {len(jobs)} job(s) cancelled; XBulk run to restart it")
    return 0


def cmd_status(args, run=subprocess.run):
    """XBulk status: the daemon and the active runs, or one run's log."""
    log = Log()
    if args.file is None:
        print(daemon.status_line())
        runs = log.active_runs()
        if not runs:
            print("no active run")
        for prefix, yaml in runs.items():
            last = next((e for e in reversed(log.entries) if e[0] == prefix), None)
            print(f"{prefix}: {yaml}\n    last: {last[1]} {last[2]} {last[3]}")
        return 0
    config = load_config(args.file)
    lines = [line for line in log.path.read_text().splitlines()
             if line.split(SEPARATOR)[1:2] == [config.prefix]] if log.path.exists() else []
    print("\n".join(lines[-args.n:]) if lines else f"{config.prefix}: nothing in the log")
    return 0


def cmd_daemon(args, run=subprocess.run):
    """XBulk daemon start | stop | status."""
    if args.action == "status":
        print(daemon.status_line())
    elif args.action == "stop":
        print("daemon: asked to stop" if daemon.stop() else "daemon: not running")
    elif args.foreground:
        # a live daemon elsewhere: refuse; this very process (daemon.is_self:
        # a daemon that restarted itself with the new code) goes on
        if daemon.is_alive(args.interval) and not daemon.is_self():
            print(daemon.status_line())
            return 1
        daemon.serve(args.interval, run=run)
    else:
        print("daemon started" if daemon.start(args.interval) else daemon.status_line())
    return 0


def parser():
    """The command line (argparse). Used by main."""
    top = argparse.ArgumentParser(prog="XBulk", description="Bulk EOS with Quantum ESPRESSO "
                                  "on SLURM: convergence, E(V), Birch-Murnaghan fit.")
    sub = top.add_subparsers(dest="command", required=True)
    p = sub.add_parser("run", help="start or restart a run")
    p.add_argument("file", type=Path)
    p.set_defaults(func=cmd_run)
    p = sub.add_parser("stop", help="cancel the jobs of a run")
    p.add_argument("file", type=Path)
    p.set_defaults(func=cmd_stop)
    p = sub.add_parser("status", help="the daemon and the runs, or the log of one run")
    p.add_argument("file", type=Path, nargs="?")
    p.add_argument("-n", type=int, default=20, help="lines of the log (default 20)")
    p.set_defaults(func=cmd_status)
    p = sub.add_parser("daemon", help="the background process that moves the runs")
    p.add_argument("action", choices=("start", "stop", "status"))
    p.add_argument("--interval", type=int, default=daemon.DEFAULT_INTERVAL,
                   help=f"seconds between two beats (default {daemon.DEFAULT_INTERVAL})")
    p.add_argument("--foreground", action="store_true",
                   help="run the daemon in this process (what 'start' launches)")
    p.set_defaults(func=cmd_daemon)
    return top


def main(argv=None, run=subprocess.run):
    """Entry point of the XBulk command. A ConfigError (something needed is
    missing from the YAML) or a SlurmError is one line, not a traceback."""
    args = parser().parse_args(argv)
    try:
        return args.func(args, run=run)
    except (ConfigError, slurm.SlurmError, FileNotFoundError) as error:
        print(f"XBulk: {error}", file=sys.stderr)
        return 1
