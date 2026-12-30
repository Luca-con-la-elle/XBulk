"""Tests of a job array that SLURM may have taken without telling us (log.Log.unconfirmed,
slurm.find, workflow.Replay.recover) and of the restarts that lead nowhere
(diagnosis.no_progress, workflow.Replay.stalled); user, 2026-12-30. The first comes from
prove_XSurf/limits/surf_Fe_001 (a sweep submitted twice), the second from surf_Fe_110_soc."""

import os
import time
from datetime import datetime, timedelta

import pytest

from XBulk import cli, diagnosis, slurm
from XBulk.log import STAMP, Log
from XBulk.output import failed_path
from XBulk.parser import OpenScf, parse_text
from XBulk.structure import build_atoms
from XBulk.workflow import LOST_AFTER, advance

from conftest import DATA, Model, run_to_end, unconverged


MODEL = Model()


def finish(config, cluster, kind=lambda folder: "ok"):
    """The fake nodes compute what is in the queue."""
    cluster.finish(MODEL, build_atoms(config.structure).cell.array, kind)


def beat(config, cluster):
    """One beat as the daemon does it: a sbatch without an answer is an error of the beat
    (True), not the end of the run; so is a daemon killed in the middle."""
    try:
        advance(config, Log(), dict(cluster.queue), run=cluster)
    except (slurm.SlurmError, KeyboardInterrupt):
        return True
    return False


def later(seconds):
    """The log as if everything in it had happened `seconds` earlier."""
    path = Log().path
    lines = [line.split(" | ", 1) for line in path.read_text().splitlines()]
    path.write_text("".join(
        (datetime.strptime(stamp, STAMP) - timedelta(seconds=seconds)).strftime(STAMP)
        + f" | {rest}\n" for stamp, rest in lines))


def events(phase, start):
    return [(point, e) for _, ph, point, e in Log().entries if ph == phase and e.startswith(start)]


def to_the_sweep(config, cluster):
    """The cutoff sweep done; the next beat submits the k-point sweep (job 1001)."""
    assert not beat(config, cluster)
    finish(config, cluster)


# ------------------------------------------------------------------ the double submission

def test_sending_comes_before_submit(make_config, cluster):
    config = make_config()
    assert not beat(config, cluster)
    names = cluster.submitted[0][1]
    assert events("1_ecut", "") == [("-", "SENDING " + ":".join(names))] + [
        (n, f"SUBMIT 1000_{i}") for i, n in enumerate(names)]
    assert Log().unconfirmed("Au") == {}


@pytest.mark.parametrize("how", ["slow", "killed"])
@pytest.mark.parametrize("ended", [False, True])
def test_job_taken_without_an_answer(make_config, cluster, how, ended):
    """sbatch too slow, or the daemon killed before the SUBMIT lines; at the next beat the
    job is in the queue, or has already ended. Never submitted twice."""
    config = make_config()
    to_the_sweep(config, cluster)
    cluster.sbatch = [how]
    assert beat(config, cluster)
    assert events("2_kpoints", "SUBMIT") == []
    if ended:
        finish(config, cluster)
    assert not beat(config, cluster)
    assert len(cluster.submitted) == 2
    names = cluster.submitted[1][1]
    assert events("2_kpoints", "SUBMIT") == [(n, f"SUBMIT 1001_{i}")
                                               for i, n in enumerate(names)]
    assert run_to_end(config, cluster, MODEL)[0] == "done"
    assert [job for job, _ in cluster.submitted].count("XB_Au_2_kpoints") == 1


def test_killed_between_two_submit_lines(make_config, cluster):
    config = make_config()
    to_the_sweep(config, cluster)
    assert not beat(config, cluster)
    path = Log().path
    lines = path.read_text().splitlines(keepends=True)
    path.write_text("".join(lines[:-3]))                    # the last 3 of 4 never written
    assert not beat(config, cluster)
    assert path.read_text().count("SUBMIT 1001_") == 4
    assert run_to_end(config, cluster, MODEL)[0] == "done"


def test_restart_taken_without_an_answer(make_config, cluster):
    """The output is already .part1.pwo: the run must not end with "no output"."""
    config = make_config()
    to_the_sweep(config, cluster)
    beat(config, cluster)
    finish(config, cluster, lambda folder: "timeout" if folder.name == "ecut_50_k_8_8_8" else "ok")
    cluster.sbatch = ["slow"]
    assert beat(config, cluster)
    status, _, _ = run_to_end(config, cluster, MODEL)
    assert status == "done"
    name = next(n for n in cluster.submitted[1][1] if n == "ecut_50_k_8_8_8")
    assert [e for n, e in events("2_kpoints", "SUBMIT") if n == name] == \
        ["SUBMIT 1001_2", "SUBMIT 1002_0 restart 1"]
    folder = config.run_folder / "2_kpoints" / name
    assert (folder / f"{name}.part1.pwo").exists()


@pytest.mark.parametrize("restart", [False, True])
def test_job_never_taken(make_config, cluster, restart):
    """Submitted again only after LOST_AFTER seconds, as it was (a restart too)."""
    config = make_config()
    to_the_sweep(config, cluster)
    if restart:
        beat(config, cluster)
        finish(config, cluster, lambda folder: "timeout" if folder.name == "ecut_50_k_8_8_8" else "ok")
    before = len(cluster.submitted)
    cluster.sbatch = ["lost"]
    assert beat(config, cluster)
    later(LOST_AFTER - 60)
    assert not beat(config, cluster) and len(cluster.submitted) == before
    later(120)
    assert not beat(config, cluster) and len(cluster.submitted) == before + 1
    notes = [e for _, e in events("2_kpoints", "SUBMIT")]
    if restart:
        assert notes[-1] == "SUBMIT 1002_0 restart 1"
        name = cluster.submitted[-1][1][0]
        text = (config.run_folder / "2_kpoints" / name / f"{name}.pwi").read_text()
        assert "restart_mode     = 'restart'" in text
    assert run_to_end(config, cluster, MODEL)[0] == "done"


def test_squeue_silent_while_looking(make_config, cluster):
    """No answer from squeue: nobody knows, so nothing is submitted, however late."""
    config = make_config()
    cluster.sbatch = ["slow"]
    assert beat(config, cluster)
    later(10 * LOST_AFTER)
    cluster.squeue_fails = True
    assert not beat(config, cluster) and len(cluster.submitted) == 1
    cluster.squeue_fails = False
    assert not beat(config, cluster)
    assert [e for _, e in events("1_ecut", "SUBMIT")] == [f"SUBMIT 1000_{i}" for i in range(4)]


def test_new_start_still_looks_for_the_job(make_config, cluster):
    config = make_config()
    cluster.sbatch = ["slow"]
    assert beat(config, cluster)
    cli.main(["run", str(config.source)], run=cluster)
    assert not beat(config, cluster)
    assert run_to_end(config, cluster, MODEL)[0] == "done"
    assert [job for job, _ in cluster.submitted].count("XB_Au_1_ecut") == 1


def test_stop_cancels_an_unconfirmed_job(make_config, cluster, capsys):
    config = make_config()
    cluster.sbatch = ["slow"]
    assert beat(config, cluster)
    cli.main(["stop", str(config.source)], run=cluster)
    assert cluster.cancelled == ["1000"]
    assert "never confirmed" not in capsys.readouterr().out


def test_stop_says_what_it_cannot_find(make_config, cluster, capsys):
    config = make_config()
    cluster.sbatch = ["lost"]
    assert beat(config, cluster)
    cli.main(["stop", str(config.source)], run=cluster)
    out = capsys.readouterr().out
    assert "never confirmed" in out and "--name=XB_Au_1_ecut" in out


def test_find(tmp_path, cluster):
    """Only jobs newer than the last one logged, in the queue or with a recent output."""
    since = datetime.now()
    look = lambda newest: slurm.find("XB_Au_x", tmp_path, since, newest, cluster)  # noqa: E731
    cluster.names = {"40": "XB_Au_x", "51": "XB_Au_y"}
    cluster.queue = {"40_0": "RUNNING", "51_0": "RUNNING"}
    assert look(45) is None and look(0) == "40"            # 40: an old orphan; 51: another phase
    out = tmp_path / "slurm-60_3.out"
    out.write_text("")
    assert look(45) == "60"
    old = time.time() - 3600                               # from before this log existed
    os.utime(out, (old, old))
    assert look(45) is None


# ------------------------------------------------------------------ restarts without progress

def fe_110():
    """The estimated accuracies (Ry) of the first two jobs of N = 3 of XSurf's surf_Fe_110_soc."""
    lines = (DATA / "Fe_110_soc_N_3_accuracies.txt").read_text().splitlines()
    return [tuple(float(a) for a in line.split()) for line in lines if line[0] != "#"]


def stopped(accuracies, energies=()):
    """The output of a job stopped by max_seconds in the middle of an scf."""
    out = parse_text("Maximum CPU time exceeded", "relax")
    return diagnosis.replace(out, energies=energies, open_scf=OpenScf(
        tuple(accuracies), tuple(-100.0 for _ in accuracies), 1e-8))


def test_no_progress_of_a_real_scf():
    first, second = (stopped(a) for a in fe_110())
    assert diagnosis.no_progress([first], 500) is None               # 446 iterations: too few
    why, output = diagnosis.no_progress([first, second], 500)
    assert "2 job(s) on the same scf, 886 iterations" in why and "conv_thr 1.0e-08" in why
    assert not output.scf_converged and len(output.failed_scf_energies) == 886


def test_progress():
    first, second = fe_110()
    done = stopped(second, energies=(-100.0,))                       # an scf converged
    assert diagnosis.no_progress([stopped(first), done], 500) is None
    better = stopped([a / 20 for a in second])                       # it improves, slowly
    assert diagnosis.no_progress([stopped(first), better], 500) is None


def test_open_scf_of_an_output():
    scf = unconverged(1, 5).splitlines()[:-2]
    stop = ["     Maximum CPU time exceeded", "   JOB DONE."]
    ended = ["!    total energy              =      -100.0 Ry",
             "     estimated scf accuracy    <          1.0E-09 Ry"]
    found = parse_text("\n".join(scf + ended + scf + stop), "relax").open_scf
    assert len(found.accuracies) == len(found.energies) == 5 and found.threshold == 1e-6
    assert parse_text("\n".join(scf + ended + stop), "relax").open_scf is None  # between two scf
    assert parse_text("\n".join(scf), "relax").open_scf is None                 # not max_seconds


def test_stuck_scf_stops_the_run(make_config, cluster):
    """300 iterations per job, none better: stopped after the second, not after max_restarts;
    a new start counts from zero."""
    config = make_config()
    stuck = lambda folder: "stuck" if folder.name == "ecut_50_k_8_8_8" else "ok"        # noqa: E731
    for jobs in (2, 4):
        status, why, _ = run_to_end(config, cluster, MODEL, kind=stuck)
        assert status == "failed" and "no progress: 2 job(s)" in why and "600 iterations" in why
        name = next(n for n in cluster.submitted[1][1] if n == "ecut_50_k_8_8_8")
        assert len([n for n, _ in events("2_kpoints", "SUBMIT") if n == name]) == jobs
        text = failed_path(config).read_text()
        assert "last 150 of 600 scf iterations" in text
        cli.main(["run", str(config.source)], run=cluster)
    assert run_to_end(config, cluster, MODEL)[0] == "done"
