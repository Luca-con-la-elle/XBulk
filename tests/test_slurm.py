"""Tests of XBulk/slurm.py, with a fake SLURM: no sbatch/sacct is ever run.
The checks of the cluster section itself are in tests/test_config.py."""

import subprocess

import pytest

from XBulk.config import Cluster
from XBulk.slurm import (SlurmError, cancel_jobs, is_finished, job_script, job_states,
                         submit_job, submit_watchdog, watchdog_script)

CLUSTER = Cluster(sbatch={"account": "ABC", "time": "02:00:00", "gres": "gpu:1"},
                  setup=("module purge", "module load qe"),
                  pw_command="mpirun -np $SLURM_NTASKS pw.x -nk 1")


class FakeRun:
    """Stands in for subprocess.run: records each command and answers with
    the given output (or return code and error message)."""

    def __init__(self, stdout="", returncode=0, stderr="", error=None):
        self.stdout, self.returncode, self.stderr, self.error = stdout, returncode, stderr, error
        self.commands = []

    def __call__(self, command, **kwargs):
        self.commands.append(command)
        if self.error:
            raise self.error
        return subprocess.CompletedProcess(command, self.returncode, self.stdout, self.stderr)


# ------------------------------------------------------------------ job_script

def script(**changes):
    args = dict(job_name="Au_1_cutoff", workdir="/run/Au/1_cutoff",
                names=["Au_ecut_50", "Au_ecut_60"], config_path="/home/me/Au.yaml",
                log_dir="/run/Au/jobs", python="/home/me/XBulk/.venv/bin/python",
                library_path="/opt/python/lib")
    args.update(changes)
    return job_script(CLUSTER, **args)


def test_script_header():
    lines = script().splitlines()
    assert lines[0] == "#!/bin/bash"
    assert "#SBATCH --job-name=Au_1_cutoff" in lines
    assert "#SBATCH --output=/run/Au/jobs/%x-%A_%a.out" in lines
    # the user's options, in order, after XBulk's own
    assert lines[4:7] == ["#SBATCH --account=ABC", "#SBATCH --time=02:00:00",
                          "#SBATCH --gres=gpu:1"]


def test_script_body_order():
    """setup -> pw.x -> marker -> advance, in this order."""
    text = script()
    order = ["names=(Au_ecut_50 Au_ecut_60)", 'name="${names[$SLURM_ARRAY_TASK_ID]}"',
             "cd /run/Au/1_cutoff", "module purge", "module load qe",
             'mpirun -np $SLURM_NTASKS pw.x -nk 1 -input "$name.pwi" > "$name.pwo"',
             'echo $? > "$name.end"',
             "LD_LIBRARY_PATH=/opt/python/lib /home/me/XBulk/.venv/bin/python -m XBulk "
             "advance /home/me/Au.yaml"]
    positions = [text.index(piece) for piece in order]
    assert positions == sorted(positions)
    assert "set -e" not in text                  # advance must run even if pw.x fails


def test_script_quotes_paths():
    text = script(workdir="/my runs/Au", config_path="/home/me/my Au.yaml")
    assert "cd '/my runs/Au' || exit 1" in text
    assert "-m XBulk advance '/home/me/my Au.yaml'" in text


def test_script_uses_this_python():
    """By default: the python running now, with the current LD_LIBRARY_PATH
    (empty value quoted as '' so that the line stays valid)."""
    import sys
    text = job_script(CLUSTER, job_name="j", workdir="/w", names=["a"], config_path="c.yaml",
                      log_dir="/l", library_path="")
    assert f"LD_LIBRARY_PATH='' {sys.executable} -m XBulk advance c.yaml" in text


def test_script_writes_options_as_sbatch_wants():
    """Flags (true) alone, flags given false not at all, texts with spaces
    between quotes (sbatch_keys.format_option)."""
    cluster = Cluster(sbatch={"time": "02:00:00", "exclusive": True, "contiguous": False,
                              "comment": "Au fcc"}, pw_command="pw.x")
    lines = job_script(cluster, job_name="j", workdir="/w", names=["a"], config_path="c",
                       log_dir="/l").splitlines()
    assert "#SBATCH --exclusive" in lines and '#SBATCH --comment="Au fcc"' in lines
    assert not any("contiguous" in line for line in lines)


def test_script_options_of_the_kind():
    """kind: cluster.sbatch with the entries of sbatch_by_kind for that kind;
    the other kinds (and kind None) get cluster.sbatch alone."""
    cluster = Cluster(sbatch={"account": "ABC", "time": "02:00:00"}, pw_command="pw.x",
                      by_kind={"vc-relax": {"time": "06:00:00", "nodes": 2}})

    def options(kind):
        text = job_script(cluster, job_name="j", workdir="/w", names=["a"], config_path="c",
                          log_dir="/l", kind=kind)
        return [line for line in text.splitlines() if line.startswith("#SBATCH --")][3:]
    assert options("vc-relax") == ["#SBATCH --account=ABC", "#SBATCH --time=06:00:00",
                                   "#SBATCH --nodes=2"]
    assert options("scf") == options(None) == ["#SBATCH --account=ABC",
                                               "#SBATCH --time=02:00:00"]
    vc = job_script(cluster, job_name="j", workdir="/w", names=["a"], config_path="c",
                    log_dir="/l", kind="vc-relax")
    assert "# Kind of calculation: vc-relax (cluster.sbatch + sbatch_by_kind)." in vc


def test_script_needs_calculations():
    with pytest.raises(ValueError):
        script(names=[])


def test_script_is_valid_bash():
    """bash -n reads the script without running it: no syntax errors."""
    result = subprocess.run(["bash", "-n"], input=script(), text=True, capture_output=True)
    assert result.returncode == 0, result.stderr


# ------------------------------------------------------------------ submit_job

def test_submit():
    run = FakeRun(stdout="123456\n")
    assert submit_job("/run/jobs/x.sh", 3, run=run) == "123456"
    assert run.commands == [["sbatch", "--parsable", "--array=0-2", "/run/jobs/x.sh"]]
    # with several clusters sbatch prints "<id>;<cluster>"
    assert submit_job("x.sh", 1, run=FakeRun(stdout="77;leonardo\n")) == "77"


@pytest.mark.parametrize("run, message", [
    (FakeRun(returncode=1, stderr="Invalid account"), "Invalid account"),
    (FakeRun(stdout="Submitted batch job 5"), "no job id"),
    (FakeRun(error=FileNotFoundError()), "not found"),
    (FakeRun(error=subprocess.TimeoutExpired("sbatch", 60)), "did not answer"),
])
def test_submit_errors(run, message):
    pauses = []
    with pytest.raises(SlurmError, match=message):
        submit_job("x.sh", 2, run=run, sleep=pauses.append)
    # a timeout is transient: tried 3 times (after 10 and 30 s); the others once
    assert len(run.commands) == (3 if "did not answer" in message else 1)


class Sequence(FakeRun):
    """A fake run that gives one answer per call, from a list of
    (returncode, stdout, stderr)."""

    def __init__(self, answers):
        super().__init__()
        self.answers = list(answers)

    def __call__(self, command, **kwargs):
        self.commands.append(command)
        code, out, err = self.answers.pop(0)
        return subprocess.CompletedProcess(command, code, out, err)


def test_submit_tries_again_after_transient_errors():
    """The controller busy for a moment: sbatch is tried again after 10 and
    30 s (slurm.RETRY_PAUSES), and the job id of the attempt that works is used."""
    run = Sequence([(1, "", "sbatch: error: Socket timed out on send/recv operation"),
                    (1, "", "Unable to contact slurm controller (connect failure)"),
                    (0, "4242\n", "")])
    pauses = []
    assert submit_job("x.sh", 1, run=run, sleep=pauses.append) == "4242"
    assert pauses == [10, 30] and len(run.commands) == 3


def test_submit_does_not_retry_real_errors():
    run = Sequence([(1, "", "Invalid account or account/partition combination")])
    with pytest.raises(SlurmError, match="Invalid account") as error:
        submit_job("x.sh", 1, run=run, sleep=lambda s: None)
    assert not error.value.transient and len(run.commands) == 1


def test_script_ends_with_the_code_of_advance():
    """The task fails in SLURM (mail-type FAIL) only if advance fails."""
    lines = script().rstrip().splitlines()
    assert lines[-1] == "exit $?" and "XBulk advance" in lines[-6]


# ------------------------------------------------------------------ job_states

def test_states():
    """squeue lists every job of the user, one line per task: only the asked
    jobs are kept; a grouped pending line (old squeue) is expanded; a task just
    ended (still listed for a few minutes) keeps its state."""
    run = FakeRun(stdout="100_0|COMPLETED\n100_1|RUNNING\n100_[2-4,7%2]|PENDING\n"
                         "101|PENDING\n555_0|RUNNING\n556|RUNNING\n")
    states = job_states(["100", "101"], run=run, user="me")
    assert states == {"100_0": "COMPLETED", "100_1": "RUNNING", "100_2": "PENDING",
                      "100_3": "PENDING", "100_4": "PENDING", "100_7": "PENDING",
                      "101": "PENDING"}
    assert run.commands == [["squeue", "-h", "-r", "-u", "me", "-o", "%i|%T"]]


def test_missing_task_has_ended():
    """A task that squeue no longer lists has left the queue: ended. This is
    how a task that died without its marker is found (orchestrator._step)."""
    states = job_states(["100"], run=FakeRun(stdout="100_1|RUNNING\n"), user="me")
    assert is_finished(states.get("100_0")) and not is_finished(states.get("100_1"))


def test_squeue_failure_is_an_error_not_an_empty_queue():
    """If squeue fails, nothing may be read as ended (a live task would be
    collected as dead): the error goes up."""
    run = FakeRun(returncode=1, stderr="slurm_load_jobs error: Unable to contact slurm "
                                       "controller (connect failure)")
    with pytest.raises(SlurmError) as error:
        job_states(["100"], run=run, user="me")
    assert error.value.transient


def test_states_of_nothing():
    run = FakeRun()
    assert job_states([], run=run) == {} and run.commands == []


@pytest.mark.parametrize("state, finished", [
    ("COMPLETED", True), ("TIMEOUT", True), ("CANCELLED", True), ("FAILED", True),
    (None, True), ("PENDING", False), ("RUNNING", False), ("COMPLETING", False),
    ("REQUEUED", False)])
def test_is_finished(state, finished):
    assert is_finished(state) is finished


def test_cancel():
    run = FakeRun()
    cancel_jobs(["100", "101"], run=run)
    assert run.commands == [["scancel", "100", "101"]]


# ------------------------------------------------------------------ watchdog

def test_watchdog_script_and_submission():
    """The watchdog: its own options (no pw.x, no setup), "XBulk advance
    --watchdog <array>", the exit code of advance; submitted with afterany."""
    cluster = Cluster(sbatch={"account": "ABC", "time": "02:00:00", "gres": "gpu:1"},
                      setup=("module purge",), pw_command="pw.x", watchdog={},
                      mail={"mail-type": "FAIL", "mail-user": "me@uni.it"})
    text = watchdog_script(cluster, job_name="Au_watchdog", array_id="77", config_path="/run",
                           log_dir="/run/jobs", python="/venv/python", library_path="")
    lines = text.splitlines()
    assert "#SBATCH --account=ABC" in lines and "#SBATCH --mail-type=FAIL" in lines
    assert "#SBATCH --time=00:10:00" in lines and not any("gres" in line for line in lines)
    assert "module purge" not in text and "pw.x" not in text
    assert "/venv/python -m XBulk advance --watchdog 77 /run" in text and lines[-1] == "exit $?"
    result = subprocess.run(["bash", "-n"], input=text, text=True, capture_output=True)
    assert result.returncode == 0, result.stderr
    run = FakeRun(stdout="78\n")
    assert submit_watchdog("w.sh", "77", run=run) == "78"
    assert run.commands == [["sbatch", "--parsable", "--dependency=afterany:77",
                             "--kill-on-invalid-dep=yes", "w.sh"]]
