"""Tests of XBulk/orchestrator.py on a fake cluster (tests/conftest.py):
SLURM and pw.x are played by FakeCluster, everything else is real (inputs,
job scripts, outputs read by the parser, state.json, convergence rule)."""

import logging
import os
import time

import pytest
from conftest import converging, fake_output, read_input

from XBulk.config import ConfigError
from XBulk.slurm import SlurmError
from XBulk.structure import build_atoms
from XBulk.lock import BusyError, Lock
from XBulk.orchestrator import advance, run_tag, stop
from XBulk.phases import phase_calculations
from XBulk.runs import setup_logging
from XBulk.state import load_state
from XBulk.status import status_text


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
    # the job runs pw.x and writes the marker, nothing of XBulk (the daemon does the rest)
    assert "#SBATCH --account=ABC" in script and "XBulk advance" not in script
    assert script.rstrip().endswith("exit $code")
    assert (config.run_folder / "input.yaml").read_text() == config.source.read_text()
    # every name the job will run has its input: names contain dots (a_4.0800),
    # which once made the inputs be written as "..._a_4.pwi"
    names = script.split("names=(")[1].split(")")[0].split()
    assert sorted(f"{n}.pwi" for n in names) == [p.name for p in inputs]


def test_the_run_moves_on_when_every_task_has_ended(make_yaml, cluster, config_of):
    """The daemon looks after each task (FakeCluster.finish): nothing happens
    until the last one has ended."""
    config = start(make_yaml, cluster, config_of)
    tasks = cluster.active()
    for job_task in tasks[:-1]:
        assert "still queued or running" in cluster.finish(config, job_task, converging)
    assert cluster.submissions == 1
    cluster.finish(config, tasks[-1], converging)
    assert cluster.submissions == 2                 # the added point 90 Ry


def test_tasks_ending_together(make_yaml, cluster, config_of):
    """All markers written before the daemon looks: the second look finds the
    work done and must not submit again."""
    config = start(make_yaml, cluster, config_of)
    for job_task in cluster.active():
        cluster.finish(config, job_task, converging, advance_now=False)
    advance(config, run=cluster, resume=False)
    advance(config, run=cluster, resume=False)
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
    # the daemon does not resume a stopped run; XBulk run (by hand) does
    assert advance(config, run=cluster, resume=False).startswith("stopped")
    assert "submitted" in advance(config, run=cluster)
    assert cluster.submissions == 2
    assert list((config.run_folder / "1_cutoff").glob("*.pwo.failed"))


def test_task_died_without_marker(make_yaml, cluster, config_of):
    """A task killed by SLURM writes no marker: when squeue no longer lists it
    and the others have ended, the daemon collects it. Without retries
    (max_retries: 0) the run stops on it."""
    config = start(make_yaml, cluster, config_of, lambda d: d.update(max_retries=0))
    first, *others = cluster.active()
    cluster.finish(config, first, kind="nothing", marker=False, advance_now=False)
    for job_task in others[:-1]:
        assert "still queued or running" in cluster.finish(config, job_task, converging)
    message = cluster.finish(config, others[-1], converging)
    assert "no output" in message and message.startswith("stopped")
    assert "max_retries (0) reached" in message


def test_a_task_lost_to_the_cluster_runs_again(make_yaml, cluster, config_of):
    """No marker and squeue no longer lists it (a node failure, the usual
    case): the calculation runs again from scratch, at most max_retries times
    (default 2); the reason of each retry is kept and shown by status; then
    the run stops as before."""
    config = start(make_yaml, cluster, config_of)
    first, *others = cluster.active()
    cluster.finish(config, first, kind="error", marker=False, advance_now=False)
    for task in others:
        cluster.finish(config, task, converging)
    for retry in (1, 2):
        calc = cluster.task(config, cluster.active()[0])
        assert calc["retries"] == retry and calc["status"] == "submitted"
        assert len(calc["retry_log"]) == retry and "without its marker" in calc["retry_log"][-1]
        assert list((config.run_folder / "1_cutoff").glob("*.pwo.failed"))
        message = cluster.finish(config, cluster.active()[0], kind="nothing", marker=False)
    assert message.startswith("stopped") and "max_retries (2) reached" in message
    assert "~ run again:" in status_text(config, cluster)
    # the user looks at it and resumes: the retries start again
    advance(config, run=cluster)
    assert cluster.task(config, cluster.active()[0])["retries"] == 0


@pytest.mark.parametrize("slurm_state, retried", [
    ("NODE_FAIL", True), ("PREEMPTED", True), ("BOOT_FAIL", True),
    ("CANCELLED", False), ("TIMEOUT", False), ("OUT_OF_MEMORY", False), ("FAILED", False)])
def test_only_failures_of_the_cluster_are_retried(make_yaml, cluster, config_of, slurm_state,
                                                  retried):
    """While squeue still lists the ended task (MinJobAge), its state says why:
    a node failure or a preemption is the cluster's (run again); a scancel,
    the time limit, the memory, a failed job script are not (the run stops)."""
    config = start(make_yaml, cluster, config_of)
    cluster.linger = True
    first, *others = cluster.active()
    cluster.finish(config, first, kind="nothing", marker=False, advance_now=False,
                   slurm_state=slurm_state)
    for task in others:
        message = cluster.finish(config, task, converging)
    assert message.startswith("stopped") is not retried
    assert ("submitted job" in message) is retried


def test_a_failed_pw_x_is_not_retried(make_yaml, cluster, config_of):
    """With its marker the task ended normally, whatever pw.x did (an error, a
    killed process: exit code 137): that is the calculation's problem, not the
    cluster's. The run stops, no retry."""
    config = start(make_yaml, cluster, config_of)
    first, *others = cluster.active()
    cluster.finish(config, first, kind="error", exit_code=137, advance_now=False)
    for task in others:
        message = cluster.finish(config, task, converging)
    assert message.startswith("stopped") and "out of memory" in message


def test_marker_grace(make_yaml, cluster, config_of, monkeypatch):
    """A task that left the queue without its marker waits MARKER_GRACE s: the
    marker may only be late (a network file system). If it comes, the task
    is collected as a normal one; the wait starts when the task is first seen
    ended, also while other tasks still run."""
    from XBulk import orchestrator
    now = [1000.0]
    monkeypatch.setattr(orchestrator, "MARKER_GRACE", 120)
    monkeypatch.setattr(orchestrator, "clock", lambda: now[0])
    config = start(make_yaml, cluster, config_of)
    first, second, *others = cluster.active()
    cluster.finish(config, first, converging, marker=False, advance_now=False)
    for task in [second] + others:
        message = cluster.finish(config, task, converging)
    assert "waiting up to 120 s" in message
    now[0] += 60
    assert "waiting up to 120 s" in advance(config, run=cluster, resume=False)
    # the marker arrives: collected at once, as done
    calc = cluster.task(config, first)
    (config.run_folder / "1_cutoff" / f"{calc['name']}.end").write_text("0\n")
    advance(config, run=cluster, resume=False)
    calc = next(c for c in load_state(config.run_folder)["calculations"].values()
                if c["name"] == calc["name"])
    assert calc["status"] == "done" and "unseen_since" not in calc


def test_marker_grace_ends(make_yaml, cluster, config_of, monkeypatch):
    """No marker within MARKER_GRACE: collected as it is (here its output is
    complete: done)."""
    from XBulk import orchestrator
    now = [1000.0]
    monkeypatch.setattr(orchestrator, "MARKER_GRACE", 120)
    monkeypatch.setattr(orchestrator, "clock", lambda: now[0])
    config = start(make_yaml, cluster, config_of)
    first, *others = cluster.active()
    name = cluster.task(config, first)["name"]
    cluster.finish(config, first, converging, marker=False, advance_now=False)
    for task in others:
        cluster.finish(config, task, converging)
    now[0] += 121
    assert "waiting" not in advance(config, run=cluster, resume=False)
    calc = next(c for c in load_state(config.run_folder)["calculations"].values()
                if c["name"] == name)
    assert calc["status"] == "done" and calc["retries"] == 0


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
    assert ["scancel", "1000"] in cluster.commands
    assert "stopped by the user" in load_state(config.run_folder)["stop_reason"]
    assert "submitted job 1001" in advance(config, run=cluster)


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


# -------------------------------------------------------- refused sbatch

def test_refused_sbatch_is_tried_again(make_yaml, cluster, config_of):
    """The daemon cannot submit the next phase (sbatch refused once): the
    state was saved before sbatch, so the next cycle submits it, and the run
    goes to the end."""
    config = start(make_yaml, cluster, config_of)
    *others, last = cluster.active()
    for task in others:
        cluster.finish(config, task)
    cluster.refuse_sbatch = 1
    with pytest.raises(SlurmError):
        cluster.finish(config, last)
    assert cluster.submissions == 1
    assert "submitted job" in advance(config, run=cluster, resume=False)
    assert cluster.submissions == 2
    cluster.run_all(config, converging)
    assert load_state(config.run_folder)["phase"] == "done"


def test_notify_is_not_in_the_jobs(make_yaml, cluster, config_of):
    """notify.email: the daemon writes (daemon.notify), not SLURM: no mail lines
    in the job scripts; status says where the e-mails go."""
    config = start(make_yaml, cluster, config_of, lambda d: d.update(notify={"email": "me@uni.it"}))
    assert "--mail-" not in (config.run_folder / "jobs" / "001_cutoff.sh").read_text()
    assert "e-mails: to me@uni.it when the run ends, stops or meets an error" in \
        status_text(config, run=cluster)


def test_no_notify_no_mail_lines(make_yaml, cluster, config_of):
    config = start(make_yaml, cluster, config_of)
    assert "--mail-" not in (config.run_folder / "jobs" / "001_cutoff.sh").read_text()
    assert "e-mails: off" in status_text(config, run=cluster)


# ---------------------------------------------- sbatch --test-only at XBulk run

def test_test_only_at_every_run_typed_by_the_user(make_yaml, cluster, config_of):
    """XBulk run (resume=True) gives the job script to sbatch --test-only
    before the first submission; the cycles of the daemon (resume=False)
    never do; XBulk run again on a running run asks again."""
    config = start(make_yaml, cluster, config_of)
    sbatch = [c for c in cluster.commands if c[0] == "sbatch"]
    assert sbatch[0][:2] == ["sbatch", "--test-only"] and "--test-only" not in sbatch[1]
    assert cluster.tests == [str(config.run_folder / "jobs" / "test_scf.sh")]
    assert f"--job-name=Au_{run_tag(config)}_test" in \
        (config.run_folder / "jobs" / "test_scf.sh").read_text()
    for task in cluster.active():
        cluster.finish(config, task, converging)          # cycles of the daemon
    assert len(cluster.tests) == 1
    advance(config, run=cluster)                          # XBulk run, typed again
    assert len(cluster.tests) == 2


def test_refused_options_stop_a_new_run_before_anything(make_yaml, cluster, config_of):
    """sbatch --test-only refuses: ConfigError with what sbatch said, no
    state, nothing submitted."""
    config = config_of(make_yaml())
    cluster.refuse_test = "sbatch: error: Invalid qos specification"
    with pytest.raises(ConfigError, match="refused the job of scf .*Invalid qos"):
        advance(config, run=cluster)
    assert load_state(config.run_folder) is None and cluster.submissions == 0
    cluster.refuse_test = None
    assert "submitted job" in advance(config, run=cluster)


def test_refused_options_on_a_running_run(make_yaml, cluster, config_of):
    """A run already going: XBulk run with options SLURM refuses fails, and
    the daemon goes on with the jobs it has (its cycles do not ask)."""
    config = start(make_yaml, cluster, config_of)
    cluster.refuse_test = "sbatch: error: Batch job submission failed: Invalid account"
    with pytest.raises(ConfigError, match="Invalid account"):
        advance(config, run=cluster)
    for task in cluster.active():
        cluster.finish(config, task, converging)
    assert cluster.submissions == 2


def test_test_only_once_per_set_of_options(make_yaml, cluster, config_of):
    """vc_relax: kinds scf, vc-relax, vc-relax-shape; only vc-relax has other
    options (sbatch_by_kind), so two scripts."""
    def change(d):
        d["vc_relax"] = True
        d["cluster"]["sbatch_by_kind"] = {"vc-relax": {"time": "06:00:00"}}
    config = start(make_yaml, cluster, config_of, change)
    jobs = config.run_folder / "jobs"
    assert cluster.tests == [str(jobs / "test_scf.sh"), str(jobs / "test_vc-relax.sh")]
    assert "#SBATCH --time=06:00:00" in (jobs / "test_vc-relax.sh").read_text()


# ------------------------------------------------- submission without doubles

class Killed(Exception):
    """The process of XBulk killed (a reboot of the login node)."""


class KillAtSbatch:
    """subprocess.run that dies at the first sbatch that submits (not
    --test-only, which submits nothing): after it reached the cluster (the
    job exists, its id is never saved), or before."""

    def __init__(self, cluster, after=True):
        self.cluster, self.after, self.done = cluster, after, False

    def __call__(self, command, **kwargs):
        if command[0] == "sbatch" and "--test-only" not in command and not self.done:
            self.done = True
            if self.after:
                self.cluster(command, **kwargs)
            raise Killed
        return self.cluster(command, **kwargs)


def test_each_submission_has_its_own_name(make_yaml, cluster, config_of):
    config = start(make_yaml, cluster, config_of)
    for task in cluster.active():
        cluster.finish(config, task, converging)
    jobs = load_state(config.run_folder)["jobs"]
    tag = run_tag(config)
    assert [j["job_name"] for j in jobs] == [f"Au_{tag}_001_cutoff", f"Au_{tag}_002_cutoff"]
    assert f"#SBATCH --job-name=Au_{tag}_002_cutoff" in (config.run_folder / "jobs" /
                                                         "002_cutoff.sh").read_text()
    assert "submitting" not in load_state(config.run_folder)


def test_two_runs_with_one_prefix_never_share_a_job_name(make_yaml, config_of):
    """test/Au and prod/Au: same prefix, other folders, other job names, so
    _recover never adopts the job of the other run."""
    first = config_of(make_yaml(lambda d: d.update(run_dir="test")))
    second = config_of(make_yaml(lambda d: d.update(run_dir="prod")))
    assert first.prefix == second.prefix
    assert run_tag(first) != run_tag(second)
    assert len(run_tag(first)) == 6 and run_tag(first) == run_tag(first)


def test_killed_after_sbatch_the_job_is_taken_back(make_yaml, cluster, config_of):
    """Killed after sbatch, before the id was saved: the next advance finds the
    job by its name and adopts it; nothing is submitted twice, the run ends."""
    config = config_of(make_yaml())
    with pytest.raises(Killed):
        advance(config, run=KillAtSbatch(cluster))
    assert load_state(config.run_folder)["submitting"]["job_name"] == \
        f"Au_{run_tag(config)}_001_cutoff"
    assert "still queued or running" in advance(config, run=cluster, resume=False)
    state = load_state(config.run_folder)
    assert cluster.submissions == 1 and "submitting" not in state
    assert state["jobs"][0]["id"] == "1000" and state["jobs"][0]["recovered"]
    cluster.run_all(config, converging)
    assert load_state(config.run_folder)["phase"] == "done"


def test_killed_before_sbatch_reached_slurm(make_yaml, cluster, config_of):
    """The job never reached the controller: no such name in the queue, no
    markers: submitted now, once."""
    config = config_of(make_yaml())
    with pytest.raises(Killed):
        advance(config, run=KillAtSbatch(cluster, after=False))
    assert cluster.submissions == 0
    assert "submitted job 1000" in advance(config, run=cluster, resume=False)
    assert cluster.submissions == 1


def test_lost_job_that_has_already_run(make_yaml, cluster, config_of):
    """The adopted job ran and left the queue before anyone looked: its markers
    are there, so it is taken back with a made-up id and collected."""
    config = config_of(make_yaml())
    with pytest.raises(Killed):
        advance(config, run=KillAtSbatch(cluster))
    state = load_state(config.run_folder)
    names = [state["calculations"][k]["name"] for k in state["submitting"]["keys"]]
    for task, name in zip(cluster.active(), names):
        folder = config.run_folder / "1_cutoff"
        inp = read_input(folder / f"{name}.pwi")
        (folder / f"{name}.pwo").write_text(fake_output(
            cluster.model, inp, build_atoms(config.structure).cell.array, converging(
                {"ecutwfc": inp["ecutwfc"], "kpoints": inp["kpoints"]})))
        (folder / f"{name}.end").write_text("0\n")
        cluster.jobs["1000"][int(task.split("_")[1])] = "COMPLETED"
    message = advance(config, run=cluster, resume=False)
    state = load_state(config.run_folder)
    assert state["jobs"][0]["id"] == "lost1"
    assert all(c["status"] == "done" for c in state["calculations"].values()
               if c["phase"] == "cutoff" and c["index"] < 4)
    assert "submitted job" in message and cluster.submissions == 2


def test_stop_cancels_a_job_not_yet_saved(make_yaml, cluster, config_of):
    config = config_of(make_yaml())
    with pytest.raises(Killed):
        advance(config, run=KillAtSbatch(cluster))
    assert stop(config, run=cluster) == "cancelled 4 calculation(s)"
    assert ["scancel", "1000"] in cluster.commands


# ------------------------------------------ clear stops, results, SLURM logs

def test_a_decision_that_fails_stops_the_run(make_yaml, cluster, config_of, monkeypatch):
    """A result XBulk cannot use (ValueError in phases.decide): the run stops
    with the reason, instead of failing at every cycle of the daemon."""
    from XBulk import phases

    def broken(config, state, phase):
        raise ValueError("these vectors are not a hex lattice")
    monkeypatch.setattr(phases, "decide", broken)
    config = start(make_yaml, cluster, config_of)
    tasks = cluster.active()
    for task in tasks:
        message = cluster.finish(config, task)
    assert message.startswith("stopped: cutoff: XBulk could not decide: these vectors")


def test_relaxed_cell_that_left_its_lattice(make_yaml, config_of):
    """pw.x broke the hex symmetry (a != b): a message that says what to do."""
    from XBulk import phases
    config = config_of(make_yaml(lambda d: d.update(structure={
        "bravais": "hex", "a": 2.9, "c": 4.7, "positions_crystal": [["Au", 0, 0, 0]]})))
    calc = {"structure": None, "positions": [["Au", [0, 0, 0]]], "kind": "vc-relax",
            "name": "Au_vc", "cell": [[2.9, 0, 0], [-1.6, 2.6, 0], [0, 0, 4.7]]}
    with pytest.raises(ValueError, match="no longer a hex lattice.*cell_vectors"):
        phases._relaxed(config, {"structures": {}}, calc)


def test_results_that_fail_do_not_fail_the_run(make_yaml, cluster, config_of, monkeypatch,
                                               capsys):
    """write_results raises (e.g. matplotlib): the run is "done" anyway, status
    says the results are missing, "XBulk results" writes them and clears it."""
    import XBulk.orchestrator as orchestrator
    from XBulk.cli import main

    def broken(config, state):
        raise OSError("disk full")
    monkeypatch.setattr(orchestrator, "write_results", broken)
    config = start(make_yaml, cluster, config_of)
    cluster.run_all(config, converging)
    state = load_state(config.run_folder)
    assert state["phase"] == "done" and state["results_error"] == "OSError: disk full"
    assert "results.json / plots not written: OSError: disk full" in status_text(config, cluster)
    monkeypatch.undo()
    assert main(["results", str(config.source)], run=cluster) == 0
    assert "results_error" not in load_state(config.run_folder)


def test_slurm_log_of_a_failed_task(make_yaml, cluster, config_of):
    """pw.x never ran (a module that does not load): the problems say so with
    the last lines of the task's SLURM log, where the reason is."""
    config = start(make_yaml, cluster, config_of)
    first, *others = cluster.active()
    name = f"Au_{run_tag(config)}_001_cutoff"
    (config.run_folder / "jobs" / f"{name}-{first}.err").write_text(
        "line 1\n\nmodule: command not found\n")
    cluster.finish(config, first, kind="nothing", exit_code=127, advance_now=False)
    for task in others:
        message = cluster.finish(config, task, converging)
    problems = next(c for c in load_state(config.run_folder)["calculations"].values()
                    if c["status"] == "failed")["problems"]
    assert "no output: the task ended before pw.x started" in problems
    assert (f"SLURM log {name}-{first}.err: line 1 | module: command not found"
            in problems)
    assert "module: command not found" in message


def test_task_without_marker_says_why(make_yaml, cluster, config_of):
    config = start(make_yaml, cluster, config_of, lambda d: d.update(max_retries=0))
    first, *others = cluster.active()
    # pw.x killed in the middle: a partial output, no marker
    cluster.finish(config, first, kind="error", marker=False, advance_now=False)
    for task in others:
        cluster.finish(config, task, converging)
    problems = next(c for c in load_state(config.run_folder)["calculations"].values()
                    if c["status"] == "failed")["problems"]
    assert ("the task ended without its marker: time limit, node failure or out of memory"
            in problems)


def test_two_calculations_with_one_key(make_yaml, config_of):
    """A guard against a bug: the same key for two different calculations."""
    from XBulk import phases
    from XBulk.state import new_state
    config = config_of(make_yaml())
    state = new_state(config)
    phases.add_calculation(config, state, "cutoff", 0, "scf", 50, (4, 4, 4))
    next(iter(state["calculations"].values()))["signature"] = "something else"
    with pytest.raises(ValueError, match="two different calculations named cutoff/"):
        phases.add_calculation(config, state, "cutoff", 0, "scf", 50, (4, 4, 4))


# ----------------------------------------------- the lock of a dead process

def test_lock_of_a_dead_process_on_this_host(tmp_path):
    """The daemon was killed while holding the lock: on this host its pid no
    longer exists, so the lock is free at once (no 15-minute wait). A fresh
    lock of another host, or of an old owner file, is respected."""
    import socket
    lock = tmp_path / "lock"
    lock.mkdir()
    (lock / "owner").write_text(f"abc {socket.gethostname()} {2 ** 22 + 12345} daemon x\n")
    with Lock(tmp_path, wait=0):
        assert (lock / "owner").read_text().split()[2] == str(os.getpid())
    for owner in (f"abc other-host {2 ** 22 + 12345} x", "abc me@host 2026-12-11T10:00:00"):
        lock.mkdir()
        (lock / "owner").write_text(owner + "\n")
        with pytest.raises(BusyError):
            with Lock(tmp_path, wait=0):
                pass
        import shutil
        shutil.rmtree(lock)


# ------------------------------------------------------------------ scratch

@pytest.mark.parametrize("keep", [False, True])
def test_scratch_removed_at_the_end(make_yaml, cluster, config_of, keep):
    """keep_tmp false: when the run is done, its whole scratch folder goes
    (also the files of calculations that failed and ran again); true: kept."""
    config = start(make_yaml, cluster, config_of, lambda d: d.update(keep_tmp=keep))
    leftover = config.scratch_folder / "1_cutoff" / "old_failed.save"
    leftover.mkdir(parents=True)
    cluster.run_all(config, converging)
    assert load_state(config.run_folder)["phase"] == "done"
    assert config.scratch_folder.exists() is keep


def test_resume_cleans_the_scratch_of_failed_calculations(make_yaml, cluster, config_of):
    """A failed calculation runs again from scratch: its old files go first."""
    config = start(make_yaml, cluster, config_of)
    first, *others = cluster.active()
    name = cluster.task(config, first)["name"]
    cluster.finish(config, first, kind="error")
    for task in others:
        cluster.finish(config, task, converging)
    files = config.scratch_folder / "1_cutoff" / f"{name}.save"
    files.mkdir(parents=True)
    assert "submitted" in advance(config, run=cluster)          # XBulk run: resume
    assert not files.exists()


# ------------------------------------- code changed in the middle of a run

def test_new_code_that_changes_the_inputs_stops_the_run(make_yaml, cluster, config_of,
                                                         monkeypatch):
    """A git pull that changes a default of qe_input (here conv_thr) would mix
    results of two different inputs: the next advance refuses, naming the
    version the run started with (phases.changed_inputs)."""
    from XBulk import qe_input
    config = start(make_yaml, cluster, config_of)
    for task in cluster.active():
        cluster.finish(config, task, converging)
    monkeypatch.setitem(qe_input.DEFAULTS["electrons"], "conv_thr", 1.0e-8)
    with pytest.raises(ConfigError, match="no longer the one it was run with.*ASE"):
        advance(config, run=cluster, resume=False)
    monkeypatch.undo()
    assert "error" not in advance(config, run=cluster, resume=False)


def test_code_version_is_kept(make_yaml, cluster, config_of):
    import ase
    config = start(make_yaml, cluster, config_of)
    assert load_state(config.run_folder)["code"]["ase"] == ase.__version__


def test_moved_and_renamed_pseudopotentials_are_the_same_input(make_yaml, cluster, config_of,
                                                               tmp_path):
    from XBulk import phases
    """The fingerprint holds the content of the UPF files, so they may move or
    change name: the inputs are the same (pseudo_dir and file names are not in
    the signature), the run goes on and identical calculations are reused."""
    config = start(make_yaml, cluster, config_of)
    for task in cluster.active():
        cluster.finish(config, task, converging)
    (tmp_path / "upf").mkdir()
    (tmp_path / "upf" / "Au_v2.upf").write_text((tmp_path / "Au.upf").read_text())
    moved = config_of(make_yaml(lambda d: d.update(pseudo_dir="upf",
                                                   pseudos={"Au": "Au_v2.upf"})))
    assert moved.fingerprint == config.fingerprint
    advance(moved, run=cluster)                       # no ConfigError
    state = load_state(config.run_folder)
    calc = next(c for c in state["calculations"].values() if c["status"] == "done")
    assert phases.signature(moved, state, calc["kind"], calc["ecutwfc"], calc["kpoints"]) \
        == calc["signature"]                          # an identical input is reused


# ------------------------------------------------ the scratch of the run

def test_default_scratch_is_the_one_the_run_started_with(make_yaml, cluster, config_of,
                                                          tmp_path, monkeypatch):
    """Without scratch_dir the default is $SCRATCH/XBulk of whoever reads the
    YAML; the daemon (crontab) may see another $SCRATCH: the run keeps the
    folder it started with, for every input and for the cleaning."""
    monkeypatch.setenv("SCRATCH", str(tmp_path / "first"))
    path = make_yaml(lambda d: d.pop("scratch_dir"))
    config = config_of(path)
    advance(config, run=cluster)
    first = tmp_path / "first" / "XBulk" / "Au"
    assert load_state(config.run_folder)["scratch_folder"] == str(first)
    monkeypatch.setenv("SCRATCH", str(tmp_path / "other"))
    later = config_of(path)
    assert later.scratch_folder != first and later.fingerprint == config.fingerprint
    for task in cluster.active():
        cluster.finish(later, task, converging, advance_now=False)
    advance(later, run=cluster, resume=False)
    inputs = (later.run_folder / "2_kpoints").glob("*.pwi")
    assert all(f"outdir           = '{first / '2_kpoints'}'" in p.read_text() for p in inputs)
    assert load_state(config.run_folder)["scratch_folder"] == str(first)


def test_a_scratch_dir_written_in_the_yaml_may_change(make_yaml, cluster, config_of, tmp_path):
    config = start(make_yaml, cluster, config_of)
    moved = config_of(make_yaml(lambda d: d.update(scratch_dir="scratch2")))
    setup_logging(moved.run_folder, echo=False)       # as "XBulk run" does (cli.main)
    advance(moved, run=cluster)
    assert load_state(config.run_folder)["scratch_folder"] == str(tmp_path / "scratch2" / "Au")
    assert "scratch_dir changed" in (config.run_folder / "xbulk.log").read_text()
    for handler in list(logging.getLogger("XBulk").handlers):    # leave no open log behind
        logging.getLogger("XBulk").removeHandler(handler)
        handler.close()
