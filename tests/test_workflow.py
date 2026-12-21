"""Tests of XBulk/workflow.py (and log.py) on the fake cluster of conftest.py:
whole runs of the four modes, the 3-points rule with added points, the
recheck after a relax and at V0, failures, restarts, and the replay (a run
that goes on beat after beat from the files and the log only)."""

from collections import Counter
from dataclasses import replace

import numpy as np
import pytest

from XBulk.lattice import parameters_from_vectors
from XBulk.log import Log
from XBulk.structure import build_atoms
from XBulk import output, workflow
from XBulk.workflow import advance

from conftest import RUN_YAML, Model, run_to_end


def converging(ecut, kpoints, volume):
    """meV/atom of a fake pw.x: the cutoff converges at 70 Ry and the grid at
    8 (a step: 10 meV below). Between 70 and 90 Ry a small error remains,
    2 meV per Angstrom^3 below 17.2 Angstrom^3/atom: negligible at the input
    cell (16.98, 0.44 meV < 1 meV), too large at 16.0 (2.4 meV): there 90 Ry
    are needed. So a geometry that moves to 16 loses the convergence."""
    offset = 10.0 if kpoints[0] < 8 else 0.0
    if ecut < 70:
        offset += 10.0
    elif ecut < 90:
        offset += 2.0 * max(0.0, 17.2 - volume)
    return offset


def phases(config):
    """{phase folder: [calculation names]} of what is on disk (not the plots/ folder,
    plots.folder, which holds no calculation)."""
    return {p.name: sorted(c.name for c in p.iterdir() if c.is_dir())
            for p in sorted(config.run_folder.iterdir()) if p.is_dir() and p.name != "plots"}


def test_scf_run(make_config, cluster):
    config = make_config()
    status, result, beats = run_to_end(config, cluster, Model(v0=17.0, offset=converging))
    assert status == "done"
    # 3 points after the chosen one: 50..80 is extended by 3 points (one job
    # array) to 110 Ry, 4..10 to 16 (user, 2026-12-18: 3 points per extension)
    assert (result.ecut, result.ecut_max) == (70, 110)
    assert (result.kpoints, result.kpoints_max) == ((8, 8, 8), (16, 16, 16))
    # 70 Ry keeps a small error, 2 meV/Angstrom^3 below 17.2 (converging): it
    # tilts E(V) and moves V0 by ~0.03 Angstrom^3, within the 1 meV/atom tolerance
    assert result.fit.v0 / result.n_atoms == pytest.approx(17.0, abs=0.05)
    assert result.fit.b0 == pytest.approx(166.0, rel=2e-2)
    assert (result.relax_passes, result.eos_passes) == (0, 1)
    # that tilt is in the fit's pressure but not in pw.x's: 2 meV/Angstrom^3 =
    # 3.2 kbar, the signal the results file compares with the pressure tolerance
    assert max(abs(d) for d in result.deviation) == pytest.approx(3.2, abs=0.1)
    assert list(phases(config)) == ["1_ecut", "2_kpoints", "4_eos_p1", "5_check_p1", "6_atoms"]
    # isolated atom: at the chosen cutoff and at the most converged one, in the
    # orthorhombic box 12 x 12.6 x 13.2 A (12 A between images, RUN_YAML;
    # structure.isolated_atom), whatever V0
    box = "a_12.0000_b_12.6000_c_13.2000"
    assert phases(config)["6_atoms"] == [f"Au_atom_Au_ecut_{e}_{box}_k_1_1_1"
                                         for e in (110, 70)]
    assert len(phases(config)["4_eos_p1"]) == 7
    # mode scf: nothing at V0 but the recheck (3 scf)
    assert len(phases(config)["5_check_p1"]) == 3
    # the cell at V0 is the input cell scaled
    a = result.structure.parameters["a"]
    assert a ** 3 / 4 == pytest.approx(result.fit.v0, rel=1e-6)
    assert "DONE" in Log().entries[-1][3]


def test_pw_outdir_in_the_users_outdir(make_config, cluster, tmp_path):
    """pw.x's outdir: <outdir>/<prefix>/<phase>/<name>, absolute in the .pwi,
    created at submission and never emptied by XBulk (decision of 2026-12-14:
    the scratch cleans itself); the run folder holds no pw.x files."""
    config = make_config()
    advance(config, Log(), dict(cluster.queue), run=cluster)      # submits 1_ecut
    _, names = cluster.submitted[0]
    scratch = tmp_path / "scratch" / "Au" / "1_ecut"
    assert config.scratch_folder == tmp_path / "scratch" / "Au"
    for name in names:
        assert (scratch / name).is_dir()
        pwi = (config.run_folder / "1_ecut" / name / f"{name}.pwi").read_text()
        assert f"outdir           = '{scratch / name}'" in pwi
    for name in names:                                            # pw.x's files
        (scratch / name / f"{name}.save").mkdir()
    cluster.finish(Model(v0=17.0), build_atoms(config.structure).cell.array)
    advance(config, Log(), dict(cluster.queue), run=cluster)      # reads them: OK
    assert all((scratch / name / f"{name}.save").is_dir() for name in names)
    assert not any(p.name == "tmp" for p in config.run_folder.rglob("*"))


def test_every_calculation_submitted_once(make_config, cluster):
    """The replay never submits a calculation twice, and a beat with nothing
    new to do submits nothing."""
    config = make_config()
    advance(config, Log(), dict(cluster.queue), run=cluster)
    first = len(cluster.submitted)
    advance(config, Log(), dict(cluster.queue), run=cluster)          # nothing has ended
    assert len(cluster.submitted) == first == 1
    run_to_end(config, cluster, Model(offset=converging))
    names = Counter(name for _, batch in cluster.submitted for name in batch)
    per_phase = Counter((job, name) for job, batch in cluster.submitted for name in batch)
    assert max(per_phase.values()) == 1, names


def test_one_array_per_group(make_config, cluster):
    """All the points of a sweep go in one job array; the 3 points of an
    extension too (config.EXTRA_POINTS: one wait in the queue)."""
    config = make_config()
    run_to_end(config, cluster, Model(offset=converging))
    sizes = [(job, len(names)) for job, names in cluster.submitted]
    assert sizes[:3] == [("XB_Au_1_ecut", 4), ("XB_Au_1_ecut", 3), ("XB_Au_2_kpoints", 4)]
    assert ("XB_Au_4_eos_p1", 7) in sizes


def test_lost_at_v0_redoes_the_eos(make_config, cluster):
    """Mode scf, equilibrium at 16.0 Angstrom^3/atom while the input cell is at
    16.98: fine at the input cell with 70 Ry, but not at V0. The cutoff is swept
    again at V0 (90 Ry) and the E(V) done again at the same volumes."""
    config = make_config()
    status, result, _ = run_to_end(config, cluster, Model(v0=16.0, offset=converging))
    assert status == "done"
    assert (result.ecut, result.kpoints) == (90, (8, 8, 8))
    assert result.eos_passes == 2
    assert result.fit.v0 / result.n_atoms == pytest.approx(16.0, rel=1e-3)
    folders = phases(config)
    assert {"4_eos_p1", "4_eos_p2", "5_check_p1", "5_check_p2"} <= set(folders)
    # same volumes in both passes, at the new cutoff
    assert [n.replace("ecut_70", "ecut_90") for n in folders["4_eos_p1"]] == folders["4_eos_p2"]


def test_lost_after_the_vc_relax(make_config, cluster):
    """Mode vc-relax: the vc-relax 'all' goes to 16.0, where 70 Ry is not enough:
    new cutoff (90) at the relaxed cell, vc-relax again, then the E(V) around it."""
    config = make_config(mode="vc-relax")
    status, result, _ = run_to_end(config, cluster, Model(v0=16.0, offset=converging))
    assert status == "done"
    assert result.ecut == 90 and result.relax_passes == 2 and result.eos_passes == 1
    folders = phases(config)
    assert all(n.endswith("_vc-relax") for n in folders["3_relax_p1"] + folders["3_relax_p2"])
    assert all(n.endswith("_vc-relax-shape") for n in folders["4_eos_p1"])
    assert all(n.endswith("_vc-relax-shape") for n in folders["5_v0_p1"])
    # the E(V) is centred on the cell of the vc-relax (16.0 per atom)
    assert np.mean(result.volumes) / result.n_atoms == pytest.approx(16.0, rel=1e-3)
    assert result.fit.v0 / result.n_atoms == pytest.approx(16.0, rel=1e-3)


def pulay_from_the_change(v_in, v_out):
    """kbar of residual stress in the final scf of a vc-relax 'all': 2000 kbar
    per unit of relative volume change. From the input cell (16.98 per atom)
    to 17.0: 0.12 % -> 2.5 kbar, above press_conv_thr (0.5); a repetition
    from 17.0 does not change the volume -> 0."""
    return 2000.0 * abs(v_out / v_in - 1)


def test_vc_relax_repeated_while_the_final_scf_is_above_press_conv_thr(make_config, cluster):
    """The first vc-relax 'all' ends with P = 2.5 kbar in its final scf: it is
    repeated once from its own cell (same folder, new name), and that one ends
    at 0. The vc-relax 'shape' (E(V), V0) are never repeated."""
    config = make_config(mode="vc-relax")
    status, result, _ = run_to_end(config, cluster, Model(v0=17.0, pulay=pulay_from_the_change))
    assert status == "done" and result.relax_passes == 1
    folders = phases(config)
    first, second = folders["3_relax_p1"]          # sorted: a_4.0800 before a_4.0817
    assert "_a_4.0800_" in first and "_a_4.0817_" in second
    assert all(n.endswith("_vc-relax") for n in (first, second))
    assert len(folders["5_v0_p1"]) == 1
    assert result.fit.v0 / result.n_atoms == pytest.approx(17.0, rel=1e-3)


def test_vc_relax_that_does_not_move_fails(make_config, cluster):
    """A residual stress that does not come from the cell change (2 kbar always):
    the repetition from 17.0 ends where it started, so a third one would be the
    same calculation: the run stops and says why."""
    config = make_config(mode="vc-relax")
    status, why, _ = run_to_end(config, cluster, Model(v0=17.0, pulay=lambda v_in, v_out: 2.0))
    assert status == "failed" and "did not move the cell" in why and "3_relax_p1" in why
    assert len(phases(config)["3_relax_p1"]) == 2


def test_vc_relax_repetitions_stop_at_the_cap(make_config, cluster, monkeypatch):
    """With no repetition allowed, the first vc-relax above press_conv_thr stops the run."""
    monkeypatch.setattr(workflow, "MAX_VC_REPEATS", 0)
    config = make_config(mode="vc-relax")
    status, why, _ = run_to_end(config, cluster, Model(v0=17.0, pulay=pulay_from_the_change))
    assert status == "failed" and "after 0 repetitions" in why


@pytest.mark.parametrize("mode, after, at_v0", [
    ("relax+scf", ["_relax"], ["_relax"]),
    ("vc-relax+relax", ["_relax", "_vc-relax"], ["_relax", "_vc-relax-shape"]),
])
def test_modes(make_config, cluster, mode, after, at_v0):
    config = make_config(mode=mode)
    status, result, _ = run_to_end(config, cluster, Model(v0=17.0, offset=converging))
    assert status == "done" and result.relax_passes == 1
    folders = phases(config)
    assert sorted("_" + n.rsplit("_", 1)[1] for n in folders["3_relax_p1"]) == after
    assert sorted("_" + n.rsplit("_", 1)[1] for n in folders["5_v0_p1"]) == at_v0
    point = "scf" if mode == "relax+scf" else "vc-relax-shape"
    assert all(n.endswith(point) == (point != "scf") for n in folders["4_eos_p1"])


def test_hex_vc_relax_shape_at_v0(make_config, cluster):
    """A hex cell whose c/a follows the volume (gamma): the vc-relax 'shape' at
    V0 starts from the interpolated shape and ends at the model's c/a."""
    structure = {"bravais": "hex", "a": 2.885, "c": 7.06677,
                 "positions_angstrom": [["Au", 0, 0, 0], ["Au", 0, 1.665656, 2.35559],
                                        ["Au", 1.4425, 0.832828, 4.71118]]}
    config = make_config(mode="vc-relax", structure=structure,
                         convergence={**RUN_YAML["convergence"], "ecutwfc": {"start": 50, "step": 10, "nstep": 3},
                                      "kpoints": {"start": [8, 8, 4], "step": 2, "nstep": 3}})
    reference = build_atoms(config.structure).cell.array
    status, result, _ = run_to_end(config, cluster, Model(v0=17.0, gamma=0.5))
    assert status == "done"
    assert result.fit.v0 / 3 == pytest.approx(17.0, rel=1e-3)
    assert max(abs(d) for d in result.deviation) < 0.05          # a clean model
    ref = parameters_from_vectors("hex", reference)
    assert result.structure.parameters["c"] / result.structure.parameters["a"] == \
        pytest.approx(ref["c"] / ref["a"], rel=1e-3)


def test_sweep_that_never_converges(make_config, cluster):
    """No converged point after max_extra extensions of 3 points: the run fails."""
    config = make_config(convergence={**RUN_YAML["convergence"], "ecutwfc": {"start": 50, "step": 10, "nstep": 3},
                                      "kpoints": {"start": [4, 4, 4], "step": 2, "nstep": 3},
                                      "max_extra": 2})
    model = Model(offset=lambda ecut, k, v: 1000.0 / ecut)
    status, why, _ = run_to_end(config, cluster, model)
    assert status == "failed" and "1_ecut" in why
    assert "after 2 extensions of 3 points (max_extra = 2)" in why
    assert Log().entries[-1][3].startswith("FAILED")
    assert len(phases(config)["1_ecut"]) == 10         # 4 + 2 x 3 added


def test_lost_task_says_what_slurm_said(make_config, cluster):
    """A task that left no .pwo: the FAILED line names SLURM's output and the
    line of it that says why (slurm.task_report; 2026-12-16)."""
    config = make_config()

    def lost(folder):
        if not folder.name.startswith("Au_ecut_60"):
            return "ok"
        job_task = next(k for k, f in cluster.tasks.items() if f == folder)
        (folder.parent / f"slurm-{job_task}.out").write_text(
            "Loading quantum-espresso\nslurmstepd: error: Detected 1 oom_kill event\n")
        return "lost"
    status, why, _ = run_to_end(config, cluster, Model(offset=converging), kind=lost)
    assert status == "failed" and "no output (see 1_ecut/slurm-" in why
    assert why.endswith("; slurm: slurmstepd: error: Detected 1 oom_kill event")


@pytest.mark.parametrize("kind, reason", [("error", "pw.x error"), ("lost", "no output")])
def test_failed_calculation_stops_the_run_and_restart_resubmits(make_config, cluster, kind,
                                                                reason):
    config = make_config()
    bad = lambda folder: kind if folder.name.startswith("Au_ecut_60") else "ok"  # noqa: E731
    status, why, _ = run_to_end(config, cluster, Model(offset=converging), kind=bad)
    assert status == "failed" and reason in why and "Au_ecut_60" in why
    failed = [e for e in Log().entries if e[3].startswith("FAILED")]
    assert len(failed) == 2                      # the calculation, then the run
    # "XBulk run" again (cli.cmd_run): RUN START, the failed one is submitted again
    Log().run_event(config, "RUN START Au.yaml")
    before = len(cluster.submitted)
    status, result, _ = run_to_end(config, cluster, Model(offset=converging))
    assert status == "done"
    assert any(n.startswith("Au_ecut_60") for n in cluster.submitted[before][1])


def test_log_lines(make_config, cluster):
    config = make_config()
    log = Log()
    log.run_event(config, "RUN START /x/Au.yaml")
    assert log.active_runs() == {"Au": "/x/Au.yaml"}
    advance(config, log, dict(cluster.queue), run=cluster)
    lines = log.path.read_text().splitlines()
    fields = lines[1].split(" | ")
    assert fields[1:5] == ["Au", "Au", "Au.upf", "1_ecut"]
    assert fields[5].startswith("Au_ecut_50_") and fields[6] == "SUBMIT 1000_0"
    assert Log().submitted_jobs("Au") == ["1000"]
    # RUNNING written once, when squeue says so
    cluster.queue = {k: "RUNNING" for k in cluster.queue}
    for _ in range(2):
        advance(config, Log(), dict(cluster.queue), run=cluster)
    assert sum(e[3] == "RUNNING" for e in Log().entries) == 4      # the 4 points
    Log().run_event(config, "STOP")
    assert Log().active_runs() == {}


def test_max_passes(make_config, cluster, monkeypatch):
    """The setting of test_lost_at_v0_redoes_the_eos needs two passes of the
    E(V): with one allowed, the run stops instead of going on."""
    monkeypatch.setattr(workflow, "MAX_PASSES", 1)
    config = make_config()
    status, why, _ = run_to_end(config, cluster, Model(v0=16.0, offset=converging))
    assert status == "failed" and "1 passes" in why


def test_resubmissions_stop_at_max_submissions(make_config, cluster):
    """A calculation that keeps failing is submitted again at every restart, but
    at most workflow.MAX_SUBMISSIONS (11) times in all: then the run fails even
    if restarted (max_extra counts the extensions of a sweep since 2026-12-18)."""
    from XBulk.workflow import MAX_SUBMISSIONS
    config = make_config()
    bad = lambda folder: "error" if folder.name.startswith("Au_ecut_60") else "ok"  # noqa: E731
    for attempt in range(MAX_SUBMISSIONS):       # the first run and 10 restarts
        status, why, _ = run_to_end(config, cluster, Model(), kind=bad)
        assert status == "failed" and "pw.x error" in why
        Log().run_event(config, "RUN START Au.yaml")
    status, why, _ = run_to_end(config, cluster, Model(), kind=bad)
    assert status == "failed" and f"submitted {MAX_SUBMISSIONS} times" in why


# ------------------------------------------------- restarts after max_seconds

def times_out(start, times, how="timeout"):
    """kind() for the fake cluster: the calculations whose name starts with
    `start` are stopped by max_seconds (`how`) the first `times` times (the
    parts kept in their folder count them)."""
    def kind(folder):
        stopped = sum(1 for _ in folder.glob(f"{folder.name}.part*.pwo"))
        return how if folder.name.startswith(start) and stopped < times else "ok"
    return kind


@pytest.mark.parametrize("mode, start, phase", [
    ("scf", "Au_ecut_60", "1_ecut"),                        # an scf of the cutoff sweep
    ("vc-relax", "Au_ecut_70_a_4.0800_k_8_8_8_vc-relax", "3_relax_p1"),   # the vc-relax 'all'
])
def test_restart_of_a_calculation_stopped_by_max_seconds(make_config, cluster, mode, start,
                                                         phase):
    """The user's true_restart.sh in the daemon (as XSurf): a calculation
    stopped twice by max_seconds is submitted again with restart_mode =
    'restart' (same name, same pw.x outdir), its stopped outputs are kept as
    parts, and the run ends with the same result as without the stops."""
    config = make_config(mode=mode)
    model = Model(offset=converging)
    status, result, _ = run_to_end(config, cluster, model, kind=times_out(start, 2))
    assert status == "done"
    folder = next((config.run_folder / phase).glob(f"{start}*"))
    name = folder.name
    assert sorted(f.name for f in folder.glob("*.pwo")) == [
        f"{name}.part1.pwo", f"{name}.part2.pwo", f"{name}.pwo"]
    assert "restart_mode     = 'restart'" in (folder / f"{name}.pwi").read_text()
    submits = [e.split()[2:] for _, ph, n, e in Log().entries
               if n == name and ph == phase and e.startswith("SUBMIT")]
    assert submits == [[], ["restart", "1"], ["restart", "2"]]
    assert Log().submissions("Au", phase, name) == 1            # restarts do not count
    assert Log().restarts("Au", phase, name) == 2
    # the same result as the same run without the stops (another prefix)
    status, plain, _ = run_to_end(make_config(mode=mode, prefix="Bu"), cluster, model)
    assert status == "done"
    assert (result.ecut, result.kpoints) == (plain.ecut, plain.kpoints)
    assert result.fit.v0 == pytest.approx(plain.fit.v0)


def test_too_many_restarts(make_config, cluster):
    config = make_config(max_restarts=2)
    status, why, _ = run_to_end(config, cluster, Model(offset=converging),
                                kind=times_out("Au_ecut_60", 10))
    assert status == "failed" and "stopped by max_seconds after 2 restarts (max_restarts)" in why


def test_new_start_goes_on_restarting(make_config, cluster):
    """After a FAILED for too many restarts, a new "XBulk run" (e.g. with more
    time in the job script) goes on restarting the same calculation from where
    it is: its parts are kept and the count starts again."""
    config = make_config(max_restarts=1)
    model = Model(offset=converging)
    status, _, _ = run_to_end(config, cluster, model, kind=times_out("Au_ecut_60", 2))
    assert status == "failed"
    Log().run_event(config, "RUN START again")
    status, _, _ = run_to_end(config, cluster, model, kind=times_out("Au_ecut_60", 2))
    assert status == "done"
    folder = next((config.run_folder / "1_ecut").glob("Au_ecut_60*"))
    assert len(list(folder.glob("*.part*.pwo"))) == 2


def test_stagnating_scf_is_not_restarted(make_config, cluster):
    """Stopped by max_seconds with "convergence NOT achieved" in the output:
    a restart would only go on with the same scf, so the run fails at once,
    without parts. (A stagnating scf cut by max_seconds in the middle, e.g. the
    isolated Au atom of prove_XBulk/Au_fcc_vdw_v2, prints no such line and is
    restarted: workflow.restartable cannot tell it from a slow one.)"""
    config = make_config()
    status, why, _ = run_to_end(config, cluster, Model(offset=converging),
                                kind=times_out("Au_ecut_60", 10, "stagnating"))
    assert status == "failed" and "an scf did not converge" in why
    folder = next((config.run_folder / "1_ecut").glob("Au_ecut_60*"))
    assert list(folder.glob("*.part*.pwo")) == []


def test_new_start_after_a_failure_is_from_scratch(make_config, cluster):
    """A calculation that FAILED for another reason (a pw.x error after a
    restart) starts again from scratch at the new "XBulk run":
    restart_mode from_scratch, old parts removed."""
    config = make_config()
    model = Model(offset=converging)
    calls = {"n": 0}

    def kind(folder):
        if not folder.name.startswith("Au_ecut_60"):
            return "ok"
        calls["n"] += 1
        return "timeout" if calls["n"] == 1 else "error"
    status, _, _ = run_to_end(config, cluster, model, kind=kind)
    assert status == "failed"
    folder = next((config.run_folder / "1_ecut").glob("Au_ecut_60*"))
    assert len(list(folder.glob("*.part*.pwo"))) == 1
    Log().run_event(config, "RUN START again")
    advance(config, Log(), dict(cluster.queue), run=cluster)
    assert list(folder.glob("*.part*.pwo")) == []
    assert "restart_mode     = 'from_scratch'" in (folder / f"{folder.name}.pwi").read_text()


# ------------------------------------------------------ cohesive energy (step 6)

def split_offset(ecut, kpoints, volume):
    """meV/atom: the crystal (small volume) is 0.2 meV too high per 10 Ry below
    100 Ry and 0.1 meV too high below k = 8; the atom (a box of thousands of
    Angstrom^3) is too LOW by the same cutoff error, and has no k error.
    All within the tolerances: the sweeps stop at once (50 Ry, max 80; k 4, max 10)."""
    error = 0.2 * (100 - ecut) / 10
    if volume > 100:
        return -error
    return error + (0.1 if kpoints[0] < 8 else 0.0)


def test_cohesive_energy(make_config, cluster):
    """E_coh = E_bulk/N - E_atom from the scf at V0 and the atoms, with known
    errors: cutoff (crystal and atom at 80 Ry) and k (crystal at k = 10)."""
    config = make_config()
    status, result, _ = run_to_end(config, cluster, Model(v0=17.0, e_atom=0.4,
                                                          offset=split_offset))
    assert status == "done"
    assert (result.ecut, result.ecut_max, result.kpoints[0], result.kpoints_max[0]) == \
        (50, 80, 4, 10)
    coh, ecut_error, k_error = result.cohesive
    # bulk at V0: -3.2 eV + 1.0 + 0.1 meV; atom: 0.4 eV - 1.0 meV
    assert coh == pytest.approx(-3.2 + 0.0011 - (0.4 - 0.001), abs=2e-5)
    # at 80 Ry: bulk + 0.4 + 0.1 meV, atom - 0.4 meV: E_coh lower by 1.2 meV
    assert ecut_error == pytest.approx(-0.0012, abs=2e-6)
    assert k_error == pytest.approx(-0.0001, abs=2e-6)
    assert result.composition == {"Au": 1}                   # fcc primitive cell
    assert result.atom_magnetizations == {"Au": 1.0}             # the fixed moment
    # the atoms of step 6: one array of two calculations
    assert ("XB_Au_6_atoms", 2) in [(job, len(names)) for job, names in cluster.submitted]


def test_closed_shell_atom_has_no_starting_magnetization(make_config, cluster):
    """A fixed moment 0 (a closed shell, e.g. Zn): tot_magnetization = 0 and no
    starting_magnetization (workflow.ATOM_START only for a moment that is not 0)."""
    config = make_config(isolated_atoms={"tot_magnetization": {"Au": 0}, "image_distance": 12})
    run_to_end(config, cluster, Model(v0=17.0))
    pwi = next((config.run_folder / "6_atoms").glob("*/*.pwi")).read_text()
    assert "tot_magnetization = 0" in pwi and "starting_magnetization" not in pwi


@pytest.mark.parametrize("spin, moment, present, absent", [
    ("none", 1, ["nspin            = 2", "tot_magnetization = 1"], ["noncolin"]),
    ("collinear", 2, ["nspin            = 2", "tot_magnetization = 2"], ["noncolin"]),
    # noncollinear: pw.x refuses tot_magnetization (prove_XBulk/spin_tests): free moment
    ("noncollinear", 1, ["noncolin         = .true.", "lspinorb         = .true."],
     ["tot_magnetization", "nspin"]),
])
def test_isolated_atom_input(make_config, cluster, spin, moment, present, absent):
    """The atom's input (workflow.Replay.calc_config): always polarized (nspin = 2,
    or noncollinear with spin-orbit as the crystal), the user's fixed moment
    (tot_magnetization) as it is in collinear, not written in noncollinear (free
    moment), starting_magnetization workflow.ATOM_START (0.5) written by XBulk,
    nosym; INTEGER occupations (occupations 'fixed': the crystal's smearing and
    degauss are not written, prove_XBulk/smearing_tests); the scf of the atoms:
    conv_thr 1e-6 (config.ATOM_ELECTRONS) instead of the crystal's 1e-8, and the
    user's isolated_atoms.electrons (here mixing_beta 0.1) over the crystal's
    qe.electrons (mixing_mode kept). The crystal's own starting_magnetization
    (0.1) is not used for the atom; the crystal keeps its smearing."""
    atoms = {"tot_magnetization": {"Au": moment}, "image_distance": 12,
             "electrons": {"mixing_beta": 0.1}}
    config = make_config(spin=spin, starting_magnetization={"Au": 0.1}, isolated_atoms=atoms,
                         qe={"system": {"degauss": 0.01}, "electrons": {"mixing_mode": "TF"}})
    run_to_end(config, cluster, Model(v0=17.0))
    folder = config.run_folder / "6_atoms"
    pwi = next(folder.glob("*/*.pwi")).read_text()
    assert pwi.count("starting_magnetization") == 1
    for text in present + ["starting_magnetization(1) = 0.5", "nosym            = .true.",
                           "occupations      = 'fixed'", "conv_thr         = 1e-06",
                           "mixing_beta      = 0.1", "mixing_mode      = 'TF'",
                           "electron_maxstep = 500", "K_POINTS automatic\n1 1 1  0 0 0",
                           "prefix           = 'Au_atom_Au_ecut_"]:
        assert text in pwi, text
    for text in absent + ["smearing", "degauss"]:
        assert text not in pwi, text
    # the crystal is untouched: smearing, its degauss, conv_thr 1e-8, beta 0.33
    crystal = next((config.run_folder / "1_ecut").glob("*/*.pwi")).read_text()
    for text in ["occupations      = 'smearing'", "degauss          = 0.01",
                 "conv_thr         = 1e-08", "mixing_beta      = 0.33"]:
        assert text in crystal, text


# ------------------------------------------- the pressure: only at V0, optional

def pressure_error(ecut, kpoints, volume):
    """meV/atom: 4 below 80 Ry (0.4 kbar in the fake pw.x), 0 above."""
    return 4.0 if ecut < 80 else 0.0


@pytest.mark.parametrize("b0, volume_percent, ecut, passes", [
    (20.0, None, 50, 1),      # no volume_percent: the energy alone, 50 Ry
    (20.0, 0.1, 80, 2),       # soft: 0.2 kbar < 0.4 at V0 -> lost, 80 Ry, E(V) again
    (400.0, 0.1, 50, 1),      # hard: 4 kbar > 0.4 -> 50 Ry is enough
])
def test_pressure_counts_only_at_v0_and_with_volume_percent(make_config, cluster, b0,
                                                            volume_percent, ecut, passes):
    """The sweeps before the fit use the energy alone (energy_meV_atom 10: the
    4 meV/atom below 80 Ry do not count): 50 Ry. At V0, with volume_percent,
    the pressure counts with B0 of the fit (Replay.pressure_tol): the recheck
    50 vs 80 Ry differs by 0.4 kbar; for B0 = 20 GPa the tolerance is
    0.2 kbar, the convergence is lost, the cutoff is swept again there (80 Ry)
    and the E(V) done again. Without volume_percent never."""
    convergence = {"ecutwfc": {"start": 50, "step": 10, "nstep": 3},
                   "kpoints": {"start": [4, 4, 4], "step": 2, "nstep": 3},
                   "energy_meV_atom": 10.0}
    if volume_percent is not None:
        convergence["volume_percent"] = volume_percent
    config = make_config(convergence=convergence)
    status, result, _ = run_to_end(config, cluster, Model(v0=17.0, b0=b0, offset=pressure_error))
    assert status == "done"
    assert (result.ecut, result.eos_passes) == (ecut, passes)
    # the first cutoff sweep is always the energy's: 50 Ry, 4 points
    assert len(phases(config)["1_ecut"]) == 4


# ------------------------------------------------------- tags (user, 2026-12-18)

def test_antiferromagnet_with_tags(make_config, cluster, tmp_path):
    """bcc Cr antiferromagnetic as sc with Cr1 / Cr2, mode vc-relax+relax: every
    input has two species and the tags in the positions; the relaxes give the tags
    back (the fake pw.x echoes them, as pw.x does) and the run reaches DONE; the
    isolated atom is the ELEMENT (one Cr atom), and the cohesive energy counts
    both tags as Cr."""
    (tmp_path / "Cr.upf").write_text("fake")
    config = make_config(
        structure={"bravais": "sc", "a": 3.24,
                   "positions_crystal": [["Cr1", 0, 0, 0], ["Cr2", 0.5, 0.5, 0.5]]},
        pseudos={"Cr": "Cr.upf"}, spin="collinear", mode="vc-relax+relax",
        starting_magnetization={"Cr1": 0.5, "Cr2": -0.5},
        isolated_atoms={"tot_magnetization": {"Cr": 6}, "image_distance": 12})
    status, result, _ = run_to_end(config, cluster, Model(offset=converging))
    assert status == "done"
    assert [tag for tag, _ in result.structure.positions] == ["Cr1", "Cr2"]
    assert result.composition == {"Cr": 2}
    crystal = [p for p in config.run_folder.rglob("*.pwi") if "_atom_" not in p.name]
    for path in crystal:
        text = path.read_text()
        assert "Cr1 " in text and "Cr2 " in text and "starting_magnetization(2) = -0.5" in text
    atom = next(p for p in config.run_folder.rglob("*.pwi") if "_atom_Cr_" in p.name)
    text = atom.read_text()
    assert "Cr1" not in text and "ntyp             = 1" in text
    results = (config.run_folder / f"{config.prefix}_results.txt").read_text()
    assert "Cr1 (Cr, start 0.5), 2 Cr2 (Cr, start -0.5)" in results
    # the total magnetization of the crystal at V0 reaches the results file and its
    # NOTE (output.compensated_start; the fake pw.x never prints a total for a crystal)
    lost = output.text(config, replace(result, crystal_magnetization=2.1, crystal_total=2.0))
    assert "total 2.00" in lost and "order was LOST" in lost
