"""Tests of XBulk/workflow.py (and log.py) on the fake cluster of conftest.py:
whole runs of the four modes, the 3-points rule with added points, the
recheck after a relax and at V0, failures, restarts, and the replay (a run
that goes on beat after beat from the files and the log only)."""

from collections import Counter

import numpy as np
import pytest

from XBulk.lattice import parameters_from_vectors
from XBulk.log import Log
from XBulk.structure import build_atoms
from XBulk import workflow
from XBulk.workflow import advance

from conftest import Model, run_to_end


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
    """{phase folder: [calculation names]} of what is on disk."""
    return {p.name: sorted(c.name for c in p.iterdir() if c.is_dir())
            for p in sorted(config.run_folder.iterdir()) if p.is_dir()}


def test_scf_run(make_config, cluster):
    config = make_config()
    status, result, beats = run_to_end(config, cluster, Model(v0=17.0, offset=converging))
    assert status == "done"
    # 3 points after the chosen one: 50..80 is extended to 100 Ry, 4..10 to 14
    assert (result.ecut, result.ecut_max) == (70, 100)
    assert (result.kpoints, result.kpoints_max) == ((8, 8, 8), (14, 14, 14))
    # 70 Ry keeps a small error, 2 meV/Angstrom^3 below 17.2 (converging): it
    # tilts E(V) and moves V0 by ~0.03 Angstrom^3, within the 1 meV/atom tolerance
    assert result.fit.v0 / result.n_atoms == pytest.approx(17.0, abs=0.05)
    assert result.fit.b0 == pytest.approx(166.0, rel=2e-2)
    assert (result.relax_passes, result.eos_passes) == (0, 1)
    # that tilt is in the fit's pressure but not in pw.x's: 2 meV/Angstrom^3 =
    # 3.2 kbar, the signal the results file compares with pressure_kbar
    assert max(abs(d) for d in result.deviation) == pytest.approx(3.2, abs=0.1)
    assert list(phases(config)) == ["1_ecut", "2_kpoints", "4_eos_p1", "5_check_p1"]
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
    """All the points of a sweep go in one job array; an added point is alone."""
    config = make_config()
    run_to_end(config, cluster, Model(offset=converging))
    sizes = [(job, len(names)) for job, names in cluster.submitted]
    assert sizes[:3] == [("XB_Au_1_ecut", 4), ("XB_Au_1_ecut", 1), ("XB_Au_1_ecut", 1)]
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
                         convergence={"ecutwfc": {"start": 50, "step": 10, "nstep": 3},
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
    """No converged point after max_extra added points: the run fails."""
    config = make_config(convergence={"ecutwfc": {"start": 50, "step": 10, "nstep": 3},
                                      "kpoints": {"start": [4, 4, 4], "step": 2, "nstep": 3},
                                      "max_extra": 2})
    model = Model(offset=lambda ecut, k, v: 1000.0 / ecut)
    status, why, _ = run_to_end(config, cluster, model)
    assert status == "failed" and "1_ecut" in why and "max_extra = 2" in why
    assert Log().entries[-1][3].startswith("FAILED")
    assert len(phases(config)["1_ecut"]) == 6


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
    assert sum(e[3] == "RUNNING" for e in Log().entries) == 4
    Log().run_event(config, "STOP")
    assert Log().active_runs() == {}


def test_max_passes(make_config, cluster, monkeypatch):
    """The setting of test_lost_at_v0_redoes_the_eos needs two passes of the
    E(V): with one allowed, the run stops instead of going on."""
    monkeypatch.setattr(workflow, "MAX_PASSES", 1)
    config = make_config()
    status, why, _ = run_to_end(config, cluster, Model(v0=16.0, offset=converging))
    assert status == "failed" and "1 passes" in why


def test_resubmissions_stop_at_max_extra(make_config, cluster):
    """A calculation that keeps failing is submitted again at every restart, but
    at most 1 + max_extra times in all: then the run fails even if restarted."""
    config = make_config(convergence={"ecutwfc": {"start": 50, "step": 10, "nstep": 3},
                                      "kpoints": {"start": [4, 4, 4], "step": 2, "nstep": 3},
                                      "max_extra": 1})
    bad = lambda folder: "error" if folder.name.startswith("Au_ecut_60") else "ok"  # noqa: E731
    for attempt in range(2):                     # the first run and one restart
        status, why, _ = run_to_end(config, cluster, Model(), kind=bad)
        assert status == "failed" and "pw.x error" in why
        Log().run_event(config, "RUN START Au.yaml")
    status, why, _ = run_to_end(config, cluster, Model(), kind=bad)
    assert status == "failed" and "submitted 2 times" in why
