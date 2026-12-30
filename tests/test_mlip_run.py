"""Whole runs of the engine mlip (2026-12-22), with the fake cluster of conftest
running the real mlip.compute on each group (the model: ASE's EMT,
config.EMT_MODEL). What is tested is the walk of workflow.Replay with the engine
mlip: no sweeps and no rechecks, one task per group, the isolated atom alone
without a cell, the results file, the plots, the cost, a lost job.

EMT's fcc Au: a0 = 4.056 A, V0 = a0^3 / 4 = 16.68 A^3/atom, E(a0) ~ 0 eV and the
isolated atom at 3.80 eV, so E_coh ~ -3.80 eV/atom.
"""

import pytest
import yaml

from XBulk.config import load_config
from XBulk.log import Log
from XBulk.output import results_path
from XBulk.slurm import SlurmError, write_job_script
from XBulk.workflow import Replay, advance
from conftest import run_to_end

V0_EMT = 4.056 ** 3 / 4            # A^3/atom

MLIP_RUN = {
    "engine": "mlip", "prefix": "Au",
    "structure": {"bravais": "fcc", "a": 4.08, "positions_crystal": [["Au", 0, 0, 0]]},
    "mode": "vc-relax",
    "mlip": {"model": "emt", "cluster": "#!/bin/bash\n#SBATCH --time=00:30:00\n"},
    "eos": {"n_points": 7, "volume_range": 0.04},
    "thresholds": {"relax": {"etot_conv_thr": 1.0e-6, "forc_conv_thr": 1.0e-4},
                   "vc_relax": {"press_conv_thr": 0.1}},
    "run_dir": "runs",                     # no outdir: the engine mlip does not need it
}


@pytest.fixture
def make_mlip(tmp_path):
    """make_mlip(**changes) -> Config of MLIP_RUN changed, job.sh written as
    "XBulk run" would (conftest's no_real_daemon puts the global log in tmp_path)."""
    def make(**changes):
        path = tmp_path / "Au.yaml"
        path.write_text(yaml.safe_dump({**MLIP_RUN, **changes}))
        config = load_config(path)
        write_job_script(config)
        return config
    return make


def phases(config):
    """{phase folder: [calculation names]} on disk (not plots/)."""
    return {p.name: sorted(c.name for c in p.iterdir() if c.is_dir())
            for p in sorted(config.run_folder.iterdir()) if p.is_dir() and p.name != "plots"}


@pytest.mark.parametrize("mode, folders", [
    ("scf", ["4_eos_p1", "5_check_p1", "6_atoms"]),
    ("relax+scf", ["3_relax_p1", "4_eos_p1", "5_check_p1", "5_v0_p1", "6_atoms"]),
    ("vc-relax", ["3_relax_p1", "4_eos_p1", "5_check_p1", "5_v0_p1", "6_atoms"]),
    ("vc-relax+relax", ["3_relax_p1", "4_eos_p1", "5_check_p1", "5_v0_p1", "6_atoms"]),
])
def test_every_mode_reaches_done(make_mlip, cluster, mode, folders):
    """No sweeps (1_ecut, 2_kpoints) and no recheck after step 3 (3_check): the
    same E(V) and V0 as a pw.x run, at EMT's minimum."""
    config = make_mlip(mode=mode)
    status, result, beats = run_to_end(config, cluster, model=None)
    assert status == "done", result
    assert list(phases(config)) == folders
    assert result.fit.v0 / result.n_atoms == pytest.approx(V0_EMT, rel=2e-3)
    assert (result.ecut, result.kpoints, result.ecut_max, result.kpoints_max) == (None,) * 4
    assert (result.relax_passes, result.eos_passes) == (0 if mode == "scf" else 1, 1)
    assert len(phases(config)["4_eos_p1"]) == 7
    # the "recheck" at V0 is one scf: the energy of the cohesive energy
    assert len(phases(config)["5_check_p1"]) == 1 and len(result.bulk_energies) == 1
    assert phases(config)["6_atoms"] == ["Au"]
    coh, ecut_error, k_error = result.cohesive
    assert coh == pytest.approx(-3.80, abs=0.01) and (ecut_error, k_error) == (None, None)
    assert result.atom_energies == {"Au": (pytest.approx(3.80), None)}
    assert result.atom_magnetizations == {"Au": None}
    assert "DONE" in Log().entries[-1][3]


def test_one_task_per_group(make_mlip, cluster):
    """Every group is one job of ONE task with all its names; the log has
    SUBMIT <job>_0 for every calculation of the group; the job script ends with
    the command XBulk adds."""
    config = make_mlip()
    run_to_end(config, cluster, model=None)
    assert [len(names) for _, names in cluster.submitted] == [1, 7, 1, 1, 1]
    submits = [e for e in Log().entries if e[3].startswith("SUBMIT")]
    eos = [e[3] for e in submits if e[1] == "4_eos_p1"]
    assert len(eos) == 7 and len(set(eos)) == 1 and eos[0].endswith("_0")
    assert (config.run_folder / "job.sh").read_text().rstrip().endswith("-m XBulk.mlip")
    # inputs and outputs of the engine, no pw.x files
    calc = config.run_folder / "4_eos_p1" / phases(config)["4_eos_p1"][0]
    assert sorted(p.suffix for p in calc.iterdir()) == [".json", ".mlo"]


def test_results_file(make_mlip, cluster):
    """The results file of the engine mlip: the model and its use, the equilibrium,
    the cohesive energy with the model's E0, no pw.x sections; plots of E(V)."""
    config = make_mlip()
    run_to_end(config, cluster, model=None)
    text = results_path(config).read_text()
    for wanted in ("engine: mlip", "model: emt", "devices: cpu", "optimizer bfgs",
                   "== Equilibrium (Birch-Murnaghan fit) ==", "== Cohesive energy ==",
                   "reference energy E0 of the element", "== Quality of the fit ==",
                   "== E(V) points ==", "every force component <=",
                   "== Cost (time of the mlip runs, h:mm:ss) =="):
        assert wanted in text, wanted
    for unwanted in ("pseudopotentials", "ecutwfc", "k-points", "cutoff error",
                     "Bohr mag", "pw.x"):
        assert unwanted not in text, unwanted
    plots = sorted(p.name for p in (config.run_folder / "plots").iterdir())
    assert plots == ["Au_4_eos_p1_E_vs_V.pdf", "Au_4_eos_p1_P_vs_V.pdf"]


def test_dry_replay_reads_the_outputs(make_mlip, cluster):
    """XBulk plot (Replay dry): the same result from the .mlo files alone."""
    config = make_mlip()
    status, result, _ = run_to_end(config, cluster, model=None)
    again = Replay(config, None, {}, dry=True).walk()
    assert again.fit.v0 == pytest.approx(result.fit.v0)


def test_lost_job_fails_with_slurm_reason(make_mlip, cluster):
    """A job that wrote nothing (node died): the run stops at that group, every
    calculation of it with no output."""
    config = make_mlip(mode="scf")
    status, why, _ = run_to_end(config, cluster, model=None,
                                kind=lambda folder: "lost" if "4_eos" in str(folder) else "ok")
    assert status == "failed" and "4_eos_p1" in why and "no output" in why


def test_error_of_the_model_fails_the_run(make_mlip, cluster):
    """Fe has no EMT potential: the first calculation's output has the error and
    the run stops with it, in the terms of the engine (mlip error)."""
    config = make_mlip(structure={"bravais": "bcc", "a": 2.87,
                                  "positions_crystal": [["Fe", 0, 0, 0]]})
    status, why, _ = run_to_end(config, cluster, model=None)
    assert status == "failed" and "mlip error: NotImplementedError" in why


@pytest.mark.parametrize("ended", [False, True])
def test_job_taken_without_an_answer(make_mlip, cluster, ended):
    """sbatch too slow (tests/test_recover.py): the one task found is every name's."""
    config = make_mlip()
    cluster.sbatch = ["ok", "slow"]
    advance(config, Log(), {}, run=cluster)
    cluster.finish(None, None)
    with pytest.raises(SlurmError):
        advance(config, Log(), {}, run=cluster)
    if ended:
        cluster.finish(None, None)
    assert run_to_end(config, cluster, model=None)[0] == "done"
    submits = [e for _, ph, _, e in Log().entries if ph == "4_eos_p1" and e.startswith("SUBMIT")]
    assert submits == ["SUBMIT 1001_0"] * 7
    assert [job for job, _ in cluster.submitted].count("XB_Au_4_eos_p1") == 1
