"""What "XBulk status" prints: one line per run, or one run in detail.

Only reads: state.json, error.json, xbulk.log, and squeue for the live state
of the submitted tasks. Nothing here changes a run, so no lock is taken.

Used by cli.py ("XBulk status" with and without a YAML).
"""

import subprocess
from pathlib import Path

from . import phases
from .phases import describe, phase_calculations
from .runs import LOG_FILE
from .slurm import is_finished, job_states
from .state import load_state, read_error


def run_summary(folder):
    """One line about a run, from its state.json only (fast: no SLURM call).
    Used by "XBulk status" without arguments (cli._status_all)."""
    state = load_state(folder)
    if state is None:
        return f"{Path(folder).name:<16} (no state.json)  {folder}"
    count = {}
    for calc in state["calculations"].values():
        count[calc["status"]] = count.get(calc["status"], 0) + 1
    tasks = " ".join(f"{k} {count[k]}" for k in ("submitted", "pending", "done", "failed")
                     if k in count)
    if read_error(folder):
        where = f"ERROR ({state['phase']})"
    elif state["stop_reason"]:
        where = f"STOPPED ({state['phase']})"
    else:
        where = state["phase"]
    return f"{state['prefix']:<16} {where:<20} {tasks:<34} {folder}"


def status_text(config, run=subprocess.run, log_lines=10):
    """The detailed status of one run: phase, chosen values, a table of the
    calculations (with the live SLURM state of the submitted ones), problems,
    last lines of the log. Used by "XBulk status run.yaml" (cli.main)."""
    folder = config.run_folder
    state = load_state(folder)
    if state is None:
        return f"no run yet in {folder} (XBulk run {config.source.name} to start)"
    lines = [f"run {state['prefix']} in {folder}", f"started {state['created']}, "
             f"phase {state['phase']}"]
    # notify section: the daemon writes when the run ends, stops, or has an error
    mail = config.notify_email
    lines.append(f"e-mails: to {mail} when the run ends, stops or meets an error (notify)"
                 if mail else "e-mails: off (notify is empty)")
    chosen = state["chosen"]
    if chosen["ecutwfc"] is not None:
        lines.append(f"chosen ecutwfc: {chosen['ecutwfc']:g} Ry")
    if chosen["kpoints"] is not None:
        lines.append(f"chosen k-points: {'x'.join(str(n) for n in chosen['kpoints'])}")
    if state.get("results_error"):
        lines.append(f"results.json / plots not written: {state['results_error']} "
                     f"(XBulk results {config.source.name} to try again)")
    floor = state["floor"]
    if floor:
        lines.append(f"least values (raised by the verification, kept across passes): "
                     f"{floor['ecutwfc']:g} Ry, {'x'.join(str(n) for n in floor['kpoints'])}")
    if state["stop_reason"]:
        lines.append(f"STOPPED: {state['stop_reason']}")
    error = read_error(folder)
    if error:
        lines.append(f"PROBLEM: the daemon could not move the run on ({error['when']}): "
                     f"{error['message']} (it tries again at every cycle; fix the cause, "
                     f"or XBulk run {config.source.name})")
    for r in state["rechecks"]:
        lines.append(f"recheck {r['where']} (pass {r['pass']}): volume {r['volume_change_percent']:.2f} %, "
                     f"k-spacing {r['spacing_change_percent']:.2f} % -> pass {r['new_pass']} at the "
                     "new cell (tables below: current pass)")
    if state["main"]:
        main = state["main"]
        lines.append(f"E(V) at {main['ecutwfc']:g} Ry, "
                     f"{'x'.join(str(n) for n in main['kpoints'])} (verification round "
                     f"{main['round']})")
    for key, sweep in state["eos"].items():
        if sweep["fit"]:
            f = sweep["fit"]
            lines.append(f"  fit {key}: V0 = {f['v0']:.4f} +- {f['v0_error']:.4f} A^3, "
                         f"B0 = {f['b0']:.2f} +- {f['b0_error']:.2f} GPa, "
                         f"B0' = {f['b0_prime']:.3f}, rms {f['rms']:.3f} meV")
    for result in state["verification"]:
        for role in ("ecutwfc", "kpoints"):
            r = result[role]
            # +- the noise of the difference (phases.compare_fits)
            verdict = {"ok": "ok", "raise": "not converged",
                       "noise": "within the noise"}[r["verdict"]]
            if r["resolved"] is False and verdict == "ok":
                verdict = "ok, but not resolved: noise of the fits > tolerance"
            lines.append(f"  verify round {result['round']} {role}: dV0 = "
                         f"{r['dV0_percent']:.4f} +- {r['sigma_V0_percent']:.4f} %, "
                         f"dB0 = {r['dB0_percent']:.3f} +- {r['sigma_B0_percent']:.3f} % "
                         f"({verdict})")
    if state["phase"] == "done":
        lines.append(phases.done_message(config, state))

    submitted = [c for c in state["calculations"].values() if c["status"] == "submitted"]
    arrays = sorted({c["job"].split("_")[0] for c in submitted})
    # live: the tasks squeue still lists (job_states: a missing one has ended),
    # or None if SLURM could not be asked: then nothing is said about them
    try:
        live = job_states(arrays, run)
    except Exception as error:                     # squeue missing or slow: still show the rest
        live, lines = None, lines + [f"(SLURM state not available: {error})"]
    # Nothing moves the run between two cycles of the daemon (daemon.py, whose
    # line cli.py prints above): say what it will find at the next one
    if (submitted and not state["stop_reason"] and live is not None
            and all(is_finished(live.get(c["job"])) for c in submitted)):
        lines.insert(2, f"every task of {state['phase']} has ended: the daemon collects them "
                        "at its next cycle")
    unsent = [c for c in phase_calculations(state, state["phase"]) if c["status"] == "pending"] \
        if state["phase"] != "done" else []
    if unsent and not submitted and not state["stop_reason"]:
        lines.insert(2, f"{len(unsent)} calculation(s) of {state['phase']} wait to be submitted "
                        "(the last sbatch failed?): the daemon tries again at its next cycle")
    for phase in phases.phase_list(config):
        calcs = phase_calculations(state, phase)
        if not calcs:
            continue
        done = [c for c in calcs if c["status"] == "done"]
        reference = done[-1]["energy"] if done else None
        lines += ["", f"{phase}:",
                  f"  {'value':<28} {'status':<10} {'slurm':<11} {'dE meV/at':>10} "
                  f"{'P kbar':>9} {'restarts':>8}"]
        for c in calcs:
            # a submitted task no longer listed by squeue has ended ("ended":
            # its marker is read by the next advance)
            slurm = ("?" if live is None else live.get(c["job"], "ended")) \
                if c["status"] == "submitted" else "reused" if c["reused"] else ""
            de = f"{(c['energy'] - reference) * 1000:10.3f}" if c["energy"] is not None \
                and reference is not None else " " * 10
            p = f"{c['pressure']:9.2f}" if c["pressure"] is not None else " " * 9
            lines.append(f"  {describe(c):<28} {c['status']:<10} {slurm:<11} {de} {p} "
                         f"{c['restarts']:>8}")
            for problem in c["problems"]:
                lines.append(f"      ! {problem}")
            # run again after a failure of the cluster (orchestrator._retry)
            for retry in c["retry_log"]:
                lines.append(f"      ~ run again: {retry}")
    logfile = folder / LOG_FILE
    if logfile.exists() and log_lines:
        lines += ["", f"last lines of {logfile}:"]
        lines += ["  " + line for line in logfile.read_text().splitlines()[-log_lines:]]
    return "\n".join(lines)
