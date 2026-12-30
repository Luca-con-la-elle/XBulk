"""Tests of <prefix>_failed.txt (output.failed_text), of the diagnosis of a failed
calculation (diagnosis.py) and of the note on spin and pseudopotentials."""

import numpy as np
import pytest

from XBulk import cli, diagnosis
from XBulk.log import Log
from XBulk.output import failed_path, relativity_lines, results_path, upf_relativity
from XBulk.parser import parse_text

from conftest import Model, run_to_end, unconverged


# ------------------------------------------------------------------ statistics

def test_tail_of_noise_and_of_a_trend():
    """Noise around a fixed value: drift << sigma. A straight line: drift > sigma,
    and its drift is half of what it covers in the window."""
    noise = diagnosis.tail([5.0 + (-1) ** i for i in range(400)])
    assert (noise.points, noise.total) == (100, 400)
    assert noise.mean == pytest.approx(5.0) and noise.sigma == pytest.approx(1.0)
    assert noise.drift == pytest.approx(0.0) and noise.step == pytest.approx(2.0)
    assert not noise.moving
    line = diagnosis.tail(np.arange(400.0))
    assert line.drift == pytest.approx(50.0) and line.moving


def test_tail_of_few_values():
    assert diagnosis.tail([1.0, 2.0, 3.0]) is None
    assert diagnosis.tail(range(8)).points == diagnosis.MIN_POINTS


def test_scf_lines():
    """40 iterations swinging by +-1 mRy on 2 atoms: sigma = 6.8 meV/atom on the last 10."""
    out = parse_text(unconverged(2), "scf")
    assert len(out.failed_scf_energies) == 40
    text = "\n".join(diagnosis.lines(out, 1.0, 0.5))
    assert "last 10 of 40 scf iterations" in text
    assert "sigma 6.8, drift" in text and "ABOVE" in text and "fixed value" in text


def test_pressure_lines_say_noise_or_basis():
    """The last bfgs step and the final scf of lim_Co (0.23 and 1.02 kbar): noise if the
    plane waves are as many, a change of the basis if not."""
    def output(waves):
        text = "".join(f"     Dense  grid:    {g} G-vectors\n" for g in waves)
        text += "".join(f"!    total energy = -1.0 Ry\n   P=  {p}\n" for p in (-0.55, 0.23, 1.02))
        return parse_text(text + "     unit-cell volume = 146.96 (a.u.)^3\n", "vc-relax")
    same = "\n".join(diagnosis.pressure_lines([("vc-relax-all_1", output((26093, 26093)))], 0.5))
    assert "0.79 kbar apart: press_conv_thr is BELOW this noise" in same
    other = "\n".join(diagnosis.pressure_lines([("vc-relax-all_1", output((26093, 27001)))], 0.5))
    assert "another number of plane waves" in other and "BELOW" not in other


# ------------------------------------------------------------------ whole runs

def atom_at(cutoff):
    return lambda folder: ("unconverged" if folder.parent.name == "6_atoms"
                           and folder.name.endswith(f"_{cutoff}") else "ok")


@pytest.mark.parametrize("cutoff, there, absent", [
    # the most converged cutoff only: E_coh is there, without its cutoff error
    (80, ["E_coh = ", "cutoff error not computed", "FAILED at 80 Ry"], ["NOTE: not computed"]),
    (50, ["NOTE: not computed: an isolated atom failed at the chosen cutoff"], ["E_coh = "]),
])
def test_failed_atom_keeps_the_results_of_the_crystal(make_config, cluster, cutoff, there, absent):
    config = make_config()
    status, why, _ = run_to_end(config, cluster, Model(v0=17.0), kind=atom_at(cutoff))
    assert status == "failed" and f"6_atoms/Au_ecut_{cutoff}: an scf did not converge" in why
    assert not results_path(config).exists()
    text = failed_path(config).read_text()
    for part in there + ["40 iterations", "sigma", "drift", "V0  = 17.0", "== E(V) points ==",
                         "4_eos_p1: V0 = ", "ecutwfc  = 50 Ry"]:
        assert part in text, part
    for part in absent:
        assert part not in text, part
    assert "see Au_failed.txt" in Log().entries[-1][3]


def test_failed_file_has_the_whole_group_and_goes_away(make_config, cluster, tmp_path):
    """Two of the four cutoffs fail: the file has both causes and the good ones; a new
    "XBulk run" removes it, and the run can reach DONE."""
    config = make_config()
    bad = lambda folder: "error" if folder.name[:7] in ("ecut_60", "ecut_80") else "ok"  # noqa: E731
    status, why, _ = run_to_end(config, cluster, Model(), kind=bad)
    assert status == "failed" and "(failed too: ecut_80_k_6_6_6)" in why
    text = failed_path(config).read_text()
    assert text.count("pw.x error: read_cards") == 2
    assert "  ecut_50_k_6_6_6 " in text and "  ecut_70_k_6_6_6 " in text
    assert "statistics on" not in text and "NOTE" not in text.split("== Completed")[1]
    cli.main(["run", str(tmp_path / "Au.yaml")], run=cluster)
    assert not failed_path(config).exists()
    status, _, _ = run_to_end(config, cluster, Model())
    assert status == "done" and results_path(config).exists()


def test_a_failure_waits_for_the_rest_of_its_group(make_config, cluster):
    """One point fails while the others are still in the queue: the run stops only when
    they have ended, and submits nothing else."""
    from XBulk.workflow import advance
    config = make_config()
    advance(config, Log(), {}, run=cluster)
    first = next(iter(cluster.queue))
    waiting = {k: "RUNNING" for k in cluster.queue if k != first}
    assert advance(config, Log(), waiting, run=cluster)[0] == "running"
    assert any(e[3].startswith("FAILED") for e in Log().entries)
    assert len(cluster.submitted) == 1
    assert advance(config, Log(), {}, run=cluster)[0] == "failed"
    assert len(cluster.submitted) == 1


def test_vc_relax_below_the_noise(make_config, cluster):
    config = make_config(mode="vc-relax")
    status, _, _ = run_to_end(config, cluster, Model(v0=17.0, pulay=lambda v_in, v_out: 2.0))
    assert status == "failed"
    text = failed_path(config).read_text()
    assert "vc-relax-all_1 " in text and "vc-relax-all_2 " in text and "P final scf" in text
    assert "2_kpoints: k-points 4 4 4" in text


# ------------------------------------------------------- spin and pseudopotentials

@pytest.mark.parametrize("header, kind", [
    ('<PP_HEADER relativistic="full" has_so="T"/>', "full"),
    ('<PP_HEADER relativistic="scalar" has_so="F"/>', "scalar"),
    ('<PP_HEADER relativistic="no" has_so=".false."/>', "no"),
    ("Generated with a Scalar-Relativistic Calculation", "scalar"),
    ("<PP_ADDINFO>", "full"), ("fake", None)])
def test_upf_relativity(tmp_path, header, kind):
    (tmp_path / "X.upf").write_text(header)
    assert upf_relativity(tmp_path / "X.upf") == kind


@pytest.mark.parametrize("spin, kind, compatible", [
    ("none", "scalar", True), ("collinear", "no", True), ("noncollinear", "full", True),
    ("none", "full", False), ("collinear", "full", False), ("noncollinear", "scalar", False)])
def test_relativity_lines(make_config, tmp_path, spin, kind, compatible):
    config = make_config(spin=spin, starting_magnetization={"Au": 0.1})
    (tmp_path / "Au.upf").write_text(f'relativistic="{kind}"')
    text = "\n".join(relativity_lines(config))
    assert text.endswith(": compatible") == compatible
    assert ("NOTE" in text and "NOT compatible" in text) != compatible


def test_nodes_where_mpi_does_not_start(make_config, cluster):
    """The cause names the node, the advice is given once; nothing is submitted again."""
    config = make_config()
    status, why, _ = run_to_end(config, cluster, Model(), kind=lambda folder: "node")
    assert status == "failed" and "never started: MPI failed to start on node lrdn2354" in why
    text = failed_path(config).read_text()
    assert text.count("(PMIX ERROR: OUT-OF-RESOURCE)") == 4
    assert text.count("#SBATCH --exclude=lrdn2354") == 1
    assert len(cluster.submitted) == 1
