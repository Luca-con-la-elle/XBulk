"""The XBulk command (installed by install.sh in ~/.local/bin; also
"python -m XBulk ..."). Every command ends at once: the work is done by the
daemon (daemon.py), in the background.

    XBulk run file.yaml            start (or restart) a run: reads the YAML (only
                                   what is needed is checked, config.load_config),
                                   writes <run folder>/job.sh, writes "RUN START"
                                   in the log and starts the daemon if needed
    XBulk stop file.yaml           scancel the run's jobs still in the queue; "STOP"
    XBulk status [file.yaml] [-n N]
                                   the daemon and every active run (with its
                                   calculations in the queue, and those that
                                   ended but the daemon has not read yet); or
                                   the last N lines of the log of one run
    XBulk plot file.yaml | folder  the plots of what is complete so far, in
                                   <run folder>/plots/ (a read-only replay of the
                                   files: no squeue, log, submission, nor UPF
                                   files; the run folder alone is enough, it
                                   holds a copy of the input)
    XBulk daemon start [--interval S] [--foreground] | stop | status | beat
                                   beat: one beat in this process (what the
                                   daemon runs as a child process at every beat)

A run that FAILED or was STOPped is restarted by "XBulk run": its good
calculations are kept, the failed or cancelled ones are submitted again
(workflow.Replay.group).
"""

import argparse
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

from . import daemon, output, plots, slurm, workflow
from .config import ConfigError, load_config
from .log import NO_POINT, SEPARATOR, Log


def cmd_run(args, run=subprocess.run):
    """XBulk run: job.sh, RUN START, daemon. The first jobs are submitted by
    the daemon's next beat (at once if it has just started): only the daemon
    submits, so two processes never submit the same calculation."""
    config = load_config(args.file)
    slurm.write_job_script(config)
    # the input as used, next to the calculations: "XBulk plot <run folder>" reads
    # it on any machine (user, 2026-12-17); rewritten at every start
    input_copy(config).write_text(Path(config.source).read_text())
    output.failed_path(config).unlink(missing_ok=True)      # of the previous start
    Log().run_event(config, f"RUN START {config.source}")
    started = daemon.start()
    print(f"{config.prefix}: started, folder {config.run_folder}")
    print("daemon started" if started else daemon.status_line())
    return 0


def cmd_stop(args, run=subprocess.run):
    """XBulk stop: cancel the jobs of the run that are still in the queue, also the ones
    sbatch has not confirmed (log.Log.unconfirmed; workflow.confirm writes their SUBMIT)."""
    config = load_config(args.file)
    log = Log()
    lost = [phase for phase, sending in log.unconfirmed(config.prefix).items()
            if not workflow.confirm(config, log, phase, sending, run)]
    queued = {key.split("_")[0] for key in slurm.queue(run=run)}
    jobs = [job for job in log.submitted_jobs(config.prefix) if job in queued]
    slurm.cancel(jobs, run=run)
    log.run_event(config, "STOP")
    print(f"{config.prefix}: stopped, {len(jobs)} job(s) cancelled; XBulk run to restart it")
    for phase in lost:
        print(f"  the last job of {phase} was sent but never confirmed by sbatch: check with "
              f"squeue --me --name={workflow.job_name(config, phase)}")
    return 0


def waiting(log, prefix):
    """The calculations of a run whose last event is SUBMIT or RUNNING:
    [(phase, name, job, task)], in the order of the log. Used by cmd_status."""
    last = {}
    for p, phase, point, event in log.entries:
        if p == prefix and phase != NO_POINT:
            last[(phase, point)] = event
    out = []
    for (phase, point), event in last.items():
        if event.startswith("SUBMIT ") or event == "RUNNING":
            _, job, task = log.last_submit(prefix, phase, point)
            out.append((phase, point, job, task))
    return out


def run_lines(log, prefix):
    """The lines of the global log of one run (field 2 = prefix), in order: the
    table that "XBulk status" prints. Used by cmd_status."""
    if not log.path.exists():
        return []
    return [line for line in log.path.read_text(errors="replace").splitlines()
            if line.split(SEPARATOR)[1:2] == [prefix]]


def cmd_status(args, run=subprocess.run):
    """XBulk status: the daemon and, for EVERY active run, its table (the last -n
    lines of its log, as "XBulk status <file>" gives for one run; user, 2026-12-28:
    the one-line summary per run said too little), or the table of one run.

    The log says only what the daemon has seen, so its last event may be
    "RUNNING" long after the job ended (a dead daemon: XSurf's Si_001, 2026-12-16).
    So, under each active run: a warning if the daemon is not running, and the
    calculations whose last event is SUBMIT / RUNNING split by squeue (one
    call; skipped if it fails) into "in the queue" and "ended, not read yet
    by the daemon" (named)."""
    log = Log()
    if args.file is None:
        print(daemon.status_line())
        alive = daemon.is_alive()
        runs = log.active_runs()
        if not runs:
            print("no active run")
            return 0
        try:
            states = slurm.queue(run=run)
        except slurm.SlurmError as error:
            states = None
            print(f"(squeue failed: {error})")
        for prefix, yaml in runs.items():
            print(f"\n== {prefix}: {yaml}")
            print("\n".join(run_lines(log, prefix)[-args.n:]))
            if not alive:
                print("    NOT advancing: the daemon is not running")
            if states is None:
                continue
            calcs = waiting(log, prefix)
            ended = [(phase, name) for phase, name, job, task in calcs
                     if slurm.task_state(states, job, task) is None]
            if calcs:
                print(f"    in the queue: {len(calcs) - len(ended)}; "
                      f"ended, not read yet by the daemon: {len(ended)}")
            for phase, name in ended:
                print(f"      {phase}/{name}")
        return 0
    config = load_config(args.file)
    lines = run_lines(log, config.prefix)
    print("\n".join(lines[-args.n:]) if lines else f"{config.prefix}: nothing in the log")
    return 0


def input_copy(config):
    """<run folder>/<prefix>.yaml: the copy of the input that "XBulk run" keeps
    next to the calculations (cmd_run), read by cmd_plot when it is given the
    run folder."""
    return config.run_folder / f"{config.prefix}.yaml"


def plot_config(target):
    """The Config of a run for "XBulk plot": `target` is the YAML, or the run
    folder (its name is the prefix), whose input copy (input_copy) is read and
    whose own location replaces run_dir (the folder may have been copied to
    another machine). The pseudopotential files are not needed (load_config,
    check_pseudos=False). Used by cmd_plot."""
    target = Path(target)
    if not target.is_dir():
        return load_config(target, check_pseudos=False)
    copy = target / f"{target.name}.yaml"
    if not copy.exists():
        raise FileNotFoundError(f"{copy}: no copy of the input in this run folder (made by "
                                f"'XBulk run' since 2026-12-17): give the YAML instead")
    config = load_config(copy, check_pseudos=False)
    # the run folder is the one given, wherever the run was computed
    return replace(config, run_dir=target.resolve().parent, prefix=target.name)


def cmd_plot(args, run=subprocess.run):
    """XBulk plot <file.yaml | run folder>: the state of the run from its files,
    as the daemon replays it but without squeue or the log (workflow.Replay with
    dry=True: nothing is submitted or written but the plots), so it works on any
    machine and without the UPF files; then every complete group of
    calculations is drawn (plots.write). Says how far the run is."""
    config = plot_config(args.file)
    replay = workflow.Replay(config, None, {}, run, dry=True)
    try:
        replay.walk()
        where = "the run is complete"
    except workflow.Wait:
        phase, done, of = replay.pending
        where = f"stopped at {phase}: {done} of {of} calculations done"
    except workflow.Failed as failure:
        where = f"stopped: {failure}"
    files = plots.write(config, replay.records)
    print(f"{config.prefix}: {len(files)} plot(s) in {plots.folder(config)}  ({where})")
    for path in files:
        print(f"  {path.name}")
    return 0


def cmd_daemon(args, run=subprocess.run):
    """XBulk daemon start | stop | status | beat."""
    if args.action == "status":
        print(daemon.status_line())
    elif args.action == "beat":
        # one beat, here: the child process of the daemon (daemon.child_beat);
        # an exception gives a traceback and exit code 1, which the daemon notes.
        # --mlip-only: a fast beat; MLIP_MARK tells the daemon to keep the fast rhythm
        daemon.beat(run=run, mlip_only=args.mlip_only)
        if daemon.mlip_runs(Log()):
            print(daemon.MLIP_MARK)
    elif args.action == "stop":
        print("daemon: asked to stop" if daemon.stop() else "daemon: not running")
    elif args.foreground:
        # a live daemon elsewhere: refuse; this very process (daemon.is_self:
        # a daemon that restarted itself with the new code) goes on
        if daemon.is_alive(args.interval) and not daemon.is_self():
            print(daemon.status_line())
            return 1
        daemon.serve(args.interval)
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
    p = sub.add_parser("status", help="the daemon and the log of every active run, or of one run")
    p.add_argument("file", type=Path, nargs="?")
    p.add_argument("-n", type=int, default=20, help="lines of the log of each run (default 20)")
    p.set_defaults(func=cmd_status)
    p = sub.add_parser("plot", help="plot the sweeps and fits complete so far")
    p.add_argument("file", type=Path, help="the YAML, or the run folder (<run_dir>/<prefix>)")
    p.set_defaults(func=cmd_plot)
    p = sub.add_parser("daemon", help="the background process that moves the runs")
    p.add_argument("action", choices=("start", "stop", "status", "beat"))
    p.add_argument("--interval", type=int, default=daemon.DEFAULT_INTERVAL,
                   help=f"seconds between two beats (default {daemon.DEFAULT_INTERVAL})")
    p.add_argument("--foreground", action="store_true",
                   help="run the daemon in this process (what 'start' launches)")
    p.add_argument("--mlip-only", action="store_true",
                   help="beat: only the runs of the engine mlip (the daemon's fast beats)")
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
