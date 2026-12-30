"""Tests of XBulk/slurm.py, with a fake `run` in place of subprocess.run
(no SLURM needed). The job script is also RUN with bash, as a task of an
array would be, to check that each task enters its folder and runs its file."""

import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from XBulk.slurm import (SBATCH_TIMEOUT, TASK_LINES, TIMEOUT, SlurmError, cancel, job_script, queue,
                         start_failure, submit, task_state, write_job_script)

from conftest import DATA

SCRIPT = """#!/bin/bash
#SBATCH --account=ABC
#SBATCH --time=02:00:00

module load qe
mpirun pw.x -in $XBULK_NAME.pwi > $XBULK_NAME.pwo
"""


class FakeRun:
    """Records each command and answers with `stdout` (returncode `code`)."""

    def __init__(self, stdout="", code=0, stderr=""):
        self.commands = []
        self.answer = SimpleNamespace(stdout=stdout, stderr=stderr, returncode=code)

    def __call__(self, command, **kwargs):
        self.commands.append(command)
        self.kwargs = kwargs
        return self.answer


def test_task_lines_after_the_header():
    text = job_script(SCRIPT)
    assert text.startswith("#!/bin/bash\n#SBATCH --account=ABC\n#SBATCH --time=02:00:00\n\n")
    assert text.index(TASK_LINES) < text.index("module load qe")
    # the user's lines are all there, unchanged
    assert text.replace(TASK_LINES, "") == SCRIPT


def test_script_without_final_newline():
    assert job_script("#!/bin/bash\npw.x").endswith(TASK_LINES + "pw.x\n")


def test_write_job_script(tmp_path):
    config = SimpleNamespace(run_folder=tmp_path / "Au", cluster=SCRIPT, engine="qe")
    path = write_job_script(config)
    assert path == tmp_path / "Au" / "job.sh" and path.read_text() == job_script(SCRIPT)


MLIP_SCRIPT = "#!/bin/bash\n#SBATCH --time=00:30:00\n#SBATCH --gres=gpu:1\nmodule load cuda"


@pytest.mark.parametrize("launcher, start", [("", ""), ("time srun", "time srun ")])
def test_mlip_job_script(tmp_path, launcher, start):
    """Engine mlip (2026-12-22): the user's script as it is (header and setup), then
    the command XBulk adds: [launcher] <this python> -m XBulk.mlip; no TASK_LINES
    (the one task computes the whole group in the phase folder)."""
    import shlex
    import sys
    config = SimpleNamespace(run_folder=tmp_path / "Au", cluster=MLIP_SCRIPT, engine="mlip",
                             launcher=launcher)
    text = write_job_script(config).read_text()
    assert text == MLIP_SCRIPT + "\n" + f"{start}{shlex.quote(sys.executable)} -m XBulk.mlip\n"
    assert TASK_LINES not in text


def test_each_task_runs_its_calculation(tmp_path):
    """Run job.sh with bash as SLURM would (working folder = phase folder,
    XBULK_NAMES and SLURM_ARRAY_TASK_ID set); pw.x replaced by cat."""
    names = ["Au_ecut_50_a_4.0800_k_8_8_8", "Au_ecut_60_a_4.0800_k_8_8_8"]
    for name in names:
        (tmp_path / name).mkdir()
        (tmp_path / name / f"{name}.pwi").write_text(f"input of {name}")
    script = tmp_path / "job.sh"
    script.write_text(job_script("#!/bin/bash\n#SBATCH --time=10\n"
                                 "cat $XBULK_NAME.pwi > $XBULK_NAME.pwo\n"))
    for task, name in enumerate(names):
        env = {"PATH": "/usr/bin:/bin", "XBULK_NAMES": ":".join(names),
               "SLURM_ARRAY_TASK_ID": str(task)}
        subprocess.run(["bash", str(script)], cwd=tmp_path, env=env, check=True)
        assert (tmp_path / name / f"{name}.pwo").read_text() == f"input of {name}"


def test_submit():
    run = FakeRun("4242;leonardo\n")
    job = submit(Path("/run/Au/job.sh"), Path("/run/Au/1_ecut"), "XB_Au_1_ecut_0",
                 ["a", "b", "c"], run=run)
    assert job == "4242"
    assert run.commands == [["sbatch", "--parsable", "--array=0-2", "--job-name=XB_Au_1_ecut_0",
                             "--chdir=/run/Au/1_ecut", "--export=ALL,XBULK_NAMES=a:b:c",
                             "/run/Au/job.sh"]]


def test_submit_one_task():
    """Engine mlip: one task for the whole group, every name in XBULK_NAMES."""
    run = FakeRun("4243\n")
    submit(Path("/run/Au/job.sh"), Path("/run/Au/4_eos_p1"), "XB_Au_4_eos_p1",
           ["a", "b", "c"], run=run, one_task=True)
    assert run.commands[0][2] == "--array=0-0"
    assert run.commands[0][5] == "--export=ALL,XBULK_NAMES=a:b:c"


@pytest.mark.parametrize("stdout", [
    # what leonardo printed (2026-12-14), if it all ends on stdout
    "sbatch: no partition specified, using default partition lrd_all_serial\n"
    "sbatch: no gres/tmpfs specified, using default: gres/tmpfs:10g\n67019485\n",
    "67019485\n", "67019485;leonardo\n", "  67019485  \n"])
def test_submit_reads_the_id_among_other_lines(stdout):
    assert submit("job.sh", "/f", "j", ["a"], run=FakeRun(stdout)) == "67019485"


def test_submit_without_an_id_is_an_error():
    """A wrong id would never be in squeue: the task would look ended."""
    with pytest.raises(SlurmError, match="no job id"):
        submit("job.sh", "/f", "j", ["a"], run=FakeRun("sbatch: something else\n"))


def test_refused_submission():
    with pytest.raises(SlurmError, match="Invalid account"):
        submit("job.sh", "/f", "j", ["a"], run=FakeRun(code=1, stderr="Invalid account"))


def test_queue_and_task_state():
    run = FakeRun("100_0|RUNNING\n100_1|COMPLETING\n101_[0-2,5%2]|PENDING\n7|RUNNING\n")
    states = queue(run=run, user="me")
    assert run.commands == [["squeue", "-h", "-r", "-u", "me", "-o", "%i|%T"]]
    assert task_state(states, "100", 0) == "RUNNING"
    assert [task_state(states, "101", i) for i in (0, 1, 2, 5)] == ["PENDING"] * 4
    assert task_state(states, "101", 3) is None
    assert task_state(states, "100", 2) is None              # not listed: ended


def test_failing_squeue_is_an_error_not_an_empty_queue():
    with pytest.raises(SlurmError):
        queue(run=FakeRun(code=1, stderr="slurm_load_jobs error: Socket timed out"), user="me")


def test_missing_command():
    def run(command, **kwargs):
        raise FileNotFoundError(command[0])
    with pytest.raises(SlurmError, match="not found"):
        queue(run=run, user="me")


def test_cancel():
    run = FakeRun()
    cancel(["100", 101], run=run)
    cancel([], run=run)                                        # nothing to cancel: no call
    assert run.commands == [["scancel", "100", "101"]]


def test_task_report(tmp_path):
    """The line of slurm-<job>_<task>.out that says why a task ended badly;
    module loads and pw.x's floating-point warnings are not reasons."""
    from XBulk.slurm import task_report
    assert task_report(tmp_path, "7", 0) is None                       # no file
    out = tmp_path / "slurm-7_0.out"
    out.write_text("Loading quantum-espresso/7.4.1\nWarning: ieee_inexact is signaling\n"
                   "FORTRAN STOP\n")
    assert task_report(tmp_path, "7", 0) is None
    out.write_text("Loading quantum-espresso/7.4.1\n"
                   "slurmstepd: error: *** JOB 7 ON lrdn0053 CANCELLED AT 2026-12-16T10:15:43 "
                   "DUE TO TIME LIMIT ***\n")
    assert task_report(tmp_path, "7", 0).startswith("slurmstepd: error: *** JOB 7 ON lrdn0053")


def test_thread_variables_do_not_reach_the_jobs(tmp_path, monkeypatch):
    """XBulk/__init__.py sets OPENBLAS_NUM_THREADS etc. to 1 for itself (an
    OpenBLAS that cannot allocate its buffers on a login node); submit gives
    sbatch the environment without them, so the jobs never see them; a value
    the user had set is not ours and goes through."""
    import XBulk
    monkeypatch.setattr(XBulk, "THREAD_VARIABLES_SET", ("OPENBLAS_NUM_THREADS",))
    monkeypatch.setenv("OPENBLAS_NUM_THREADS", "1")
    monkeypatch.setenv("OMP_NUM_THREADS", "8")
    run = FakeRun(stdout="123\n")
    submit(tmp_path / "job.sh", tmp_path, "job", ["a"], run)
    env = run.kwargs["env"]
    assert "OPENBLAS_NUM_THREADS" not in env and env["OMP_NUM_THREADS"] == "8"
    assert XBulk.THREAD_MARK not in env


def test_child_process_knows_the_variables_are_ours(tmp_path):
    """A process started by the package (a beat of the daemon) inherits
    OPENBLAS_NUM_THREADS = 1: it must still know that the package set it."""
    import os
    import subprocess
    import sys
    env = {k: v for k, v in os.environ.items()
           if k not in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "XBULK_SET_THREADS")}
    code = "import XBulk; print(','.join(XBulk.THREAD_VARIABLES_SET))"
    first = subprocess.run([sys.executable, "-c", code + "; import subprocess, sys; "
                            "print(subprocess.run([sys.executable, '-c', " + repr(code) + "], "
                            "capture_output=True, text=True).stdout)"],
                           env=env, capture_output=True, text=True, check=True).stdout.split()
    assert first[0] == first[1] == "OPENBLAS_NUM_THREADS,MKL_NUM_THREADS,OMP_NUM_THREADS"


@pytest.mark.parametrize("name, node", [("mpi_not_started.txt", "lrdn2354"), ("mpi_abort.txt", None)])
def test_start_failure(tmp_path, name, node):
    """The real outputs of prove_XSurf/limits: MPI that could not start on a node, and a
    pw.x that stopped by itself (MPI_ABORT), which is not a failure of the node."""
    assert start_failure(tmp_path, 7, 0) is None                       # no file
    (tmp_path / "slurm-7_0.out").write_text((DATA / name).read_text())
    found = start_failure(tmp_path, 7, 0)
    if node is None:
        assert found is None
        return
    why, advice = found
    assert why == ("pw.x never started: MPI failed to start on node lrdn2354 "
                   "(PMIX ERROR: OUT-OF-RESOURCE)")
    assert "#SBATCH --exclude=lrdn2354" in advice


def test_start_failure_of_a_node_that_died(tmp_path):
    (tmp_path / "slurm-7_0.out").write_text(
        "slurmstepd: error: *** JOB 7 ON n12 CANCELLED AT 2026-12-29T10:00:00 DUE TO NODE FAILURE, "
        "SEE SLURMCTLD LOG FOR DETAILS ***\n")
    assert start_failure(tmp_path, 7, 0)[0] == \
        "pw.x never started: the node failed on node n12 (NODE FAILURE)"


def test_sbatch_has_more_time_than_squeue():
    run = FakeRun("1234\n")
    submit("job.sh", "/x", "XB_Au", ["a"], run=run)
    assert run.kwargs["timeout"] == SBATCH_TIMEOUT > TIMEOUT
