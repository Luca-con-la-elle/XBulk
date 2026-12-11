"""Tests of XBulk/results.py, XBulk/plotting.py and "XBulk results", on runs
of the fake cluster (tests/conftest.py)."""

import csv
import json
import logging

import pytest
from conftest import Model, converging

from XBulk import plotting
from XBulk.cli import main
from XBulk.orchestrator import advance
from XBulk.state import load_state
from XBulk.results import results_folder, write_results

HEX = {"bravais": "hex", "a": 2.3, "c": 3.72, "positions_crystal": [["Au", 0, 0, 0]]}   # V = 17.04 A^3
PLOTS = ("cutoff", "kpoints", "eos", "pressure", "verification")


@pytest.fixture(autouse=True)
def no_leftover_handlers():
    yield
    logging.getLogger("XBulk").handlers.clear()


def finished_run(make_yaml, cluster, config_of, change=lambda d: None):
    config = config_of(make_yaml(change))
    advance(config, run=cluster)
    cluster.run_all(config, converging)
    return config


def test_written_when_the_run_ends(make_yaml, cluster, config_of):
    """hex with vc-relax and relax: the last advance writes everything."""
    cluster.model = Model(v0=17.0, gamma=0.5)
    config = finished_run(make_yaml, cluster, config_of, lambda d: d.update(
        structure=HEX, vc_relax=True, relax=True))
    folder = results_folder(config)
    names = {p.name for p in folder.iterdir()}
    for plot in PLOTS:
        assert {f"{plot}.png", f"{plot}.pdf"} <= names
    assert {"results.json", "cutoff.csv", "kpoints.csv", "eos_e70_k6x6x6.csv",
            "eos_e80_k6x6x6.csv", "eos_e70_k8x8x8.csv"} <= names

    data = json.loads((folder / "results.json").read_text())
    assert data["phase"] == "done" and data["atoms_per_cell"] == 1
    assert data["eos"]["per_atom"]["v0"] == pytest.approx(17.0, rel=1e-5)
    assert data["eos"]["b0_GPa"] == pytest.approx(166, rel=1e-3)
    assert data["eos"]["calculation"] == "vc-relax-shape"
    cell = data["cell_at_v0"]
    assert cell["source"] == "final calculation at V0"
    assert cell["parameters"]["c"] / cell["parameters"]["a"] == pytest.approx(3.72 / 2.3, rel=1e-6)
    assert cell["parameters"]["a_bohr"] == pytest.approx(cell["parameters"]["a"] / 0.529177, 1e-4)
    assert cell["interpolated"]["a"] == pytest.approx(cell["parameters"]["a"], rel=1e-6)
    assert data["convergence"]["cutoff"]["chosen"] == 70

    # the main E(V) table: 9 volumes, residuals (exact model: about zero)
    with (folder / "eos_e70_k6x6x6.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 9 and abs(float(rows[4]["residual_meV_atom"])) < 1e-3


def test_written_when_the_run_stops(make_yaml, cluster, config_of):
    """A run that stops (here: the verification gives up) writes what it has."""
    cluster.model = Model(v0_shift=lambda e, k: 2e-4 if e < 80 else 0.0)
    config = finished_run(make_yaml, cluster, config_of, lambda d: d.update(
        verification={"volume_tol": 0.01, "max_rounds": 1}))
    data = json.loads((results_folder(config) / "results.json").read_text())
    assert "verify: not converged" in data["stop_reason"]
    assert data["eos"] is not None and data["cell_at_v0"] is None


def test_results_command_rewrites(make_yaml, cluster, config_of, capsys, monkeypatch):
    """XBulk results: the files again (here only PNG, a layout change), and a summary."""
    path = make_yaml()
    config = finished_run(make_yaml, cluster, config_of)
    for old in results_folder(config).iterdir():
        old.unlink()
    monkeypatch.setitem(plotting.STYLE, "formats", ("png",))
    assert main(["results", str(path)], run=cluster) == 0
    out = capsys.readouterr().out
    assert "cutoff: 70 Ry" in out and "kpoints: 6x6x6" in out and "B0 = 166" in out
    names = {p.name for p in results_folder(config).iterdir()}
    assert "eos.png" in names and "eos.pdf" not in names


def test_results_before_any_run(make_yaml, capsys):
    assert main(["results", str(make_yaml())]) == 0
    assert "no run yet" in capsys.readouterr().out


def test_partial_results(make_yaml, cluster, config_of):
    """In the middle of a run: only what exists (here the cutoff sweep)."""
    config = config_of(make_yaml())
    advance(config, run=cluster)
    for job_task in cluster.active():
        cluster.finish(config, job_task, converging)
    paths = write_results(config, load_state(config.run_folder))
    names = {p.name for p in paths}
    assert "cutoff.png" in names and "eos.png" not in names


def test_a_failing_plot_does_not_stop_anything(make_yaml, cluster, config_of, monkeypatch,
                                               caplog):
    def broken(*args, **kwargs):
        raise RuntimeError("no fonts")
    monkeypatch.setattr(plotting, "eos_plot", broken)
    config = finished_run(make_yaml, cluster, config_of)
    assert load_state(config.run_folder)["phase"] == "done"
    assert (results_folder(config) / "results.json").exists()
    assert "plots not written: no fonts" in caplog.text
