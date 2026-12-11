"""Tests of XBulk/orchestrator.py on a fake cluster (tests/conftest.py):
SLURM and pw.x are played by FakeCluster, everything else is real (inputs,
job scripts, outputs read by the parser, state.json, convergence rule)."""

import os
import time

import pytest
from conftest import converging

from XBulk.config import ConfigError
from XBulk.slurm import SlurmError
from XBulk.orchestrator import (BusyError, Lock, advance, load_state,
                                phase_calculations, status_text, stop)


def start(make_yaml, cluster, config_of, change=lambda d: None):
    config = config_of(make_yaml(change))
    advance(config, run=cluster)
    return config


# ------------------------------------------------------------------ whole run

def test_whole_run(make_yaml, cluster, config_of):
    """Cutoff: 50-80 Ry, then 90 and 100 added, 70 Ry chosen. K-points: 4-10,
    then 12 added, 6x6x6 chosen. Then E(V) (scf, 9 volumes) and its
    verification (two more sweeps, one job). 7 job arrays in total.
    (The phases after the k-points are tested in detail in test_phases.py.)"""
    config = start(make_yaml, cluster, config_of)
    cluster.run_all(config, converging)
    state = load_state(config.run_folder)
    assert state["phase"] == "done" and state["stop_reason"] is None
    assert state["chosen"] == {"ecutwfc": 70.0, "kpoints": [6, 6, 6]}
    assert [c["ecutwfc"] for c in phase_calculations(state, "cutoff")] == \
        [50, 60, 70, 80, 90, 100]
    # the k-point sweep runs at the chosen cutoff, the cutoff sweep at the middle grid
    assert {c["ecutwfc"] for c in phase_calculations(state, "kpoints")} == {70.0}
    assert {tuple(c["kpoints"]) for c in phase_calculations(state, "cutoff")} == {(8, 8, 8)}
    assert cluster.submissions == 7
    assert "done: ecutwfc = 70 Ry, k-points = 6x6x6" in advance(config, run=cluster)
    assert [p.name for p in sorted(config.run_folder.glob("[0-9]_*"))] == \
        ["1_cutoff", "2_kpoints", "3_eos", "4_verify"]


def test_files_of_a_run(make_yaml, cluster, config_of):
    config = start(make_yaml, cluster, config_of)
    inputs = sorted((config.run_folder / "1_cutoff").glob("*.pwi"))
    assert len(inputs) == 4
    text = inputs[0].read_text()
    # pw.x's outdir is in the scratch folder, one per phase
    assert f"outdir           = '{config.scratch_folder / '1_cutoff'}'" in text
    assert "restart_mode     = 'from_scratch'" in text
    script = (config.run_folder / "jobs" / "001_cutoff.sh").read_text()
    assert "#SBATCH --account=ABC" in script and "-m XBulk advance" in script
    # the jobs advance the run folder, where the copy of the YAML is
    # the last command is advance, and the task ends with its exit code
    assert f"-m XBulk advance {config.run_folder}\n" in script and script.rstrip().endswith("exit $?")
    assert (config.run_folder / "input.yaml").read_text() == config.source.read_text()
    # every name the job will run has its input: names contain dots (a_4.0800),
    # which once made the inputs be written as "..._a_4.pwi"
    names = script.split("names=(")[1].split(")")[0].split()
    assert sorted(f"{n}.pwi" for n in names) == [p.name for p in inputs]


def test_only_the_last_task_moves_on(make_yaml, cluster, config_of):
    config = start(make_yaml, cluster, config_of)
    tasks = cluster.active()
    for job_task in tasks[:-1]:
        assert "still running" in cluster.finish(config, job_task, converging)
    assert cluster.submissions == 1
    cluster.finish(config, tasks[-1], converging)
    assert cluster.submissions == 2                 # the added point 90 Ry


def test_tasks_ending_together(make_yaml, cluster, config_of):
    """All markers written before any advance: the second advance finds the
    work done and must not submit again."""
    config = start(make_yaml, cluster, config_of)
    for job_task in cluster.active():
        cluster.finish(config, job_task, converging, advance_now=False)
    advance(config, from_job=True, run=cluster)
    advance(config, from_job=True, run=cluster)
    assert cluster.submissions == 2


# --------------------------------------------------------------- restarts

def test_restart_after_max_seconds(make_yaml, cluster, config_of):
    config = start(make_yaml, cluster, config_of)
    first, *others = cluster.active()
    name = cluster.task(config, first)["name"]
    cluster.finish(config, first, converging, kind="time")
    for job_task in others:
        cluster.finish(config, job_task, converging)
    folder = config.run_folder / "1_cutoff"
    # submitted again, alone, with restart_mode = 'restart'; the stopped part kept
    assert cluster.submissions == 2 and len(cluster.active()) == 1
    assert (folder / f"{name}.pwo.1").exists() and not (folder / f"{name}.pwo").exists()
    assert "restart_mode     = 'restart'" in (folder / f"{name}.pwi").read_text()
    assert cluster.task(config, cluster.active()[0])["restarts"] == 1


def test_too_many_restarts(make_yaml, cluster, config_of):
    config = start(make_yaml, cluster, config_of, lambda d: d.update(max_restarts=0))
    first, *others = cluster.active()
    cluster.finish(config, first, converging, kind="time")
    for job_task in others:
        cluster.finish(config, job_task, converging)
    state = load_state(config.run_folder)
    assert "max_restarts (0) reached" in state["stop_reason"]


# ---------------------------------------------------------- failures, resume

def test_failure_stops_and_submit_retries(make_yaml, cluster, config_of):
    config = start(make_yaml, cluster, config_of)
    first, *others = cluster.active()
    cluster.finish(config, first, kind="error")
    for job_task in others:
        cluster.finish(config, job_task, converging)
    state = load_state(config.run_folder)
    assert "50 Ry (pw.x error" in state["stop_reason"]
    assert cluster.submissions == 1
    # a job does not resume a stopped run; XBulk run (by hand) does
    assert advance(config, from_job=True, run=cluster).startswith("stopped")
    assert "submitted" in advance(config, run=cluster)
    assert cluster.submissions == 2
    assert list((config.run_folder / "1_cutoff").glob("*.pwo.failed"))


def test_task_died_without_marker(make_yaml, cluster, config_of):
    """A task killed by SLURM never runs advance: the run waits until XBulk
    run asks SLURM, sees the task finished, and stops on it."""
    config = start(make_yaml, cluster, config_of)
    first, *others = cluster.active()
    cluster.finish(config, first, kind="nothing", marker=False, advance_now=False)
    for job_task in others:
        assert "still running" in cluster.finish(config, job_task, converging)
    message = advance(config, run=cluster)
    assert "no output" in message and message.startswith("stopped")


def test_submit_while_running(make_yaml, cluster, config_of):
    config = start(make_yaml, cluster, config_of)
    assert "still queued or running" in advance(config, run=cluster)
    assert cluster.submissions == 1


def test_not_converged_after_max_extra(make_yaml, cluster, config_of):
    config = start(make_yaml, cluster, config_of, lambda d: d.update(max_extra=1))
    cluster.run_all(config, lambda calc: (50.0 * calc["index"], 0.0))   # never converges
    state = load_state(config.run_folder)
    assert "not converged after 1 added points" in state["stop_reason"]


def test_stop_and_resume(make_yaml, cluster, config_of):
    config = start(make_yaml, cluster, config_of)
    assert stop(config, run=cluster) == "cancelled 4 calculation(s)"
    # the array 1000 and its watchdog 1001
    assert ["scancel", "1000", "1001"] in cluster.commands
    assert "stopped by the user" in load_state(config.run_folder)["stop_reason"]
    assert "submitted job 1002" in advance(config, run=cluster)


# ------------------------------------------------------------- YAML changes

def test_changed_yaml_is_refused(make_yaml, cluster, config_of):
    config = start(make_yaml, cluster, config_of)
    changed = config_of(make_yaml(lambda d: d.update(tolerances={"pressure_kbar": 0.1})))
    with pytest.raises(ConfigError, match="has changed since this run started"):
        advance(changed, run=cluster)
    # operational entries may change, e.g. a longer time limit
    longer = config_of(make_yaml(lambda d: d["cluster"]["sbatch"].update(time="03:00:00")))
    assert "still queued" in advance(longer, run=cluster)


def test_incomplete_cluster_section(make_yaml, cluster, config_of):
    config = config_of(make_yaml(lambda d: d["cluster"].pop("pw_command")))
    with pytest.raises(ConfigError, match="cluster.pw_command"):
        advance(config, run=cluster)


def test_bad_grid_stops_before_submitting(make_yaml, cluster, config_of):
    def change(d):
        d["structure"] = {"bravais": "hex", "a": 2.9, "c": 4.7,
                          "positions_crystal": [["Au", 0, 0, 0]]}
        d["convergence"]["kpoints"] = {"start": [4, 6, 4], "step": 1, "nstep": 2}
    config = config_of(make_yaml(change))
    with pytest.raises(ConfigError, match="symmetry"):
        advance(config, run=cluster)
    assert cluster.submissions == 0


def test_dry_run(make_yaml, cluster, config_of):
    config = config_of(make_yaml())
    message = advance(config, dry_run=True, run=cluster)
    assert message.startswith("dry run: 4 inputs")
    assert cluster.commands == [] and load_state(config.run_folder) is None
    assert (config.run_folder / "jobs" / "001_cutoff.sh").exists()


# --------------------------------------------------------------------- lock

def test_lock_busy_and_stale(tmp_path):
    with Lock(tmp_path):
        with pytest.raises(BusyError):
            with Lock(tmp_path, wait=0):
                pass
    # a lock left by a dead process (old modification time) is removed
    (tmp_path / "lock").mkdir()
    old = time.time() - 3600
    os.utime(tmp_path / "lock", (old, old))
    with Lock(tmp_path, wait=0):
        assert (tmp_path / "lock").is_dir()
    assert not (tmp_path / "lock").exists()


def make_old(path, seconds=3600):
    old = time.time() - seconds
    os.utime(path, (old, old))


def test_late_breaker_leaves_the_new_lock(tmp_path):
    """The race of two processes that both saw the same old lock: A removed
    it and took a new one; B, which had decided before, breaks only after
    checking the age again under lock.break, so A keeps its lock."""
    (tmp_path / "lock").mkdir()
    make_old(tmp_path / "lock")
    with Lock(tmp_path, wait=0) as a:
        late = Lock(tmp_path, wait=0, sleep=lambda s: None)
        late._break()                                  # B, too late
        assert (tmp_path / "lock" / "owner").read_text().split()[0] == a.token
        assert not (tmp_path / "lock.break").exists()
    assert not (tmp_path / "lock").exists()


def test_break_waits_for_another_breaker(tmp_path):
    """While another process removes a stale lock (lock.break exists), nobody
    else touches it; a lock.break left by a dead process is removed."""
    (tmp_path / "lock").mkdir()
    make_old(tmp_path / "lock")
    (tmp_path / "lock.break").mkdir()
    pauses = []
    breaker = Lock(tmp_path, wait=0, sleep=pauses.append)
    breaker._break()
    assert (tmp_path / "lock").exists() and pauses == [1]
    make_old(tmp_path / "lock.break", 120)             # its breaker died
    breaker._break()
    assert not (tmp_path / "lock.break").exists() and (tmp_path / "lock").exists()
    with Lock(tmp_path, wait=0):                       # now the stale lock goes
        pass
    assert not (tmp_path / "lock").exists()


def test_release_keeps_a_lock_taken_over(tmp_path):
    """A process that held the lock too long (it was broken as dead and taken
    by another) must not remove the other's lock when it ends."""
    with Lock(tmp_path):
        (tmp_path / "lock" / "owner").write_text("someone-else job 7_1\n")
    assert (tmp_path / "lock" / "owner").read_text().startswith("someone-else")


# -------------------------------------------------------------------- status

def test_status_text(make_yaml, cluster, config_of):
    config = start(make_yaml, cluster, config_of)
    text = status_text(config, run=cluster)
    assert "phase cutoff" in text and "50 Ry" in text and "PENDING" in text
    cluster.run_all(config, converging)
    text = status_text(config, run=cluster)
    assert "chosen ecutwfc: 70 Ry" in text and "chosen k-points: 6x6x6" in text


def test_one_kind_per_job(make_yaml, config_of):
    """A job gets the sbatch options of one kind (cluster.sbatch_by_kind): a
    phase mixing kinds would be a bug of phases.py, stopped before writing."""
    from XBulk.orchestrator import _submit
    config = config_of(make_yaml())
    calcs = [{"phase": "eos", "kind": "scf"}, {"phase": "eos", "kind": "vc-relax-shape"}]
    with pytest.raises(ValueError, match="different kinds"):
        _submit(config, {"jobs": []}, calcs, run=None)


def test_changed_pseudopotential_is_named(make_yaml, cluster, config_of):
    """The content of the pseudopotentials is in the fingerprint: a run whose
    Au.upf is edited after the start is refused, and the message says which
    file changed. state.json and results.json keep file and sha256."""
    path = make_yaml()
    config = config_of(path)
    advance(config, run=cluster)
    state = load_state(config.run_folder)
    assert state["pseudos"]["Au"] == {"file": "Au.upf", "sha256": config.pseudo_hashes["Au"]}
    upf = path.parent / "Au.upf"
    upf.write_text(upf.read_text() + "\n<!-- another version -->\n")
    with pytest.raises(ConfigError, match="pseudos.Au: Au.upf is not the file used so far"):
        advance(config_of(path), run=cluster)


# ------------------------------------------------------------------ watchdog

def test_watchdog_is_cancelled_when_a_task_moves_on(make_yaml, cluster, config_of):
    """Normal case: each array has its watchdog (afterany), and the last task,
    moving the run on, cancels it: it never runs."""
    config = start(make_yaml, cluster, config_of)
    assert cluster.watchdogs == {"1001": "1000"}
    script = (config.run_folder / "jobs" / "001_cutoff_watchdog.sh").read_text()
    assert "--watchdog 1000" in script and "#SBATCH --time=00:10:00" in script
    assert "#SBATCH --account=ABC" in script and "--gres" not in script
    for task in cluster.active():
        cluster.finish(config, task)
    assert cluster.jobs["1001"] == ["CANCELLED"] and cluster.run_watchdogs(config) == []
    state = load_state(config.run_folder)
    assert state["jobs"][0]["watchdog"] == "1001" and state["jobs"][0]["watchdog_done"]


def test_watchdog_collects_a_task_that_died(make_yaml, cluster, config_of):
    """The last task dies at the walltime (no output, no marker, no advance):
    when the array has ended, the watchdog collects it (failed: the run
    stops with the reason) instead of leaving the run stalled."""
    config = start(make_yaml, cluster, config_of)
    *others, last = cluster.active()
    for task in others:
        cluster.finish(config, task)
    cluster.finish(config, last, kind="nothing", marker=False, advance_now=False)
    cluster.jobs[last.split("_")[0]][int(last.split("_")[1])] = "TIMEOUT"
    messages = cluster.run_watchdogs(config)
    assert messages and messages[0].startswith("stopped: cutoff: failed")
    assert "no output" in load_state(config.run_folder)["stop_reason"]


def test_watchdog_moves_on_when_the_last_advance_failed(make_yaml, cluster, config_of):
    """The advance of the last task could not submit the next phase (sbatch
    refused from the node): the watchdog submits it, and the run goes to the end."""
    config = start(make_yaml, cluster, config_of)
    *others, last = cluster.active()
    for task in others:
        cluster.finish(config, task)
    cluster.refuse_sbatch = 1
    with pytest.raises(SlurmError):
        cluster.finish(config, last)
    assert cluster.submissions == 1
    assert "submitted job" in cluster.run_watchdogs(config)[0]
    assert cluster.submissions == 2
    cluster.run_all(config, converging)
    assert load_state(config.run_folder)["phase"] == "done"


def test_watchdog_can_be_switched_off(make_yaml, cluster, config_of):
    """cluster.watchdog: false -> no watchdog jobs."""
    config = start(make_yaml, cluster, config_of, lambda d: d["cluster"].update(watchdog=False))
    assert cluster.watchdogs == {} and load_state(config.run_folder)["jobs"][0]["watchdog"] is None


def test_watchdog_that_cannot_be_submitted(make_yaml, cluster, config_of):
    """sbatch refuses the watchdog (not the array): the run goes on, with a warning."""
    config = start(make_yaml, cluster, config_of)
    for task in cluster.active():
        cluster.finish(config, task, advance_now=False)
    cluster.refuse_sbatch = 0
    original = cluster.__call__

    def refuse_watchdogs(command, **kwargs):
        if command[0] == "sbatch" and any("--dependency" in a for a in command):
            import subprocess
            return subprocess.CompletedProcess(command, 1, "", "Invalid qos specification")
        return original(command, **kwargs)
    advance(config, run=refuse_watchdogs)
    entry = load_state(config.run_folder)["jobs"][-1]
    assert entry["watchdog"] is None and "Invalid qos" in entry["watchdog_error"]


def test_notify_reaches_every_job(make_yaml, cluster, config_of):
    """notify.email: the job scripts and their watchdogs ask SLURM for an
    e-mail when a task fails; status says so. Without it, no mail lines."""
    config = start(make_yaml, cluster, config_of, lambda d: d.update(notify={"email": "me@uni.it"}))
    jobs = config.run_folder / "jobs"
    for name in ("001_cutoff.sh", "001_cutoff_watchdog.sh"):
        text = (jobs / name).read_text()
        assert "#SBATCH --mail-type=FAIL" in text and "#SBATCH --mail-user=me@uni.it" in text
    assert "e-mails: to me@uni.it when the run needs you" in status_text(config, run=cluster)


def test_no_notify_no_mail_lines(make_yaml, cluster, config_of):
    config = start(make_yaml, cluster, config_of)
    assert "--mail-" not in (config.run_folder / "jobs" / "001_cutoff.sh").read_text()
    assert "e-mails: off" in status_text(config, run=cluster)
