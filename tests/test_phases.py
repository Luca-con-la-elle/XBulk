"""Tests of XBulk/phases.py: the phases after the k-points (vc-relax, relax,
E(V) with fit and extension, verification, final calculation at V0), on the
fake cluster of tests/conftest.py, whose pw.x follows a known Birch-Murnaghan
E(V) (conftest.Model)."""

from pathlib import Path

import numpy as np
import pytest
from conftest import Model, converging

from XBulk.lattice import parameters_from_vectors, primitive_vectors
from XBulk.orchestrator import advance, load_state, status_text
from XBulk.phases import (calculation_name, config_for, describe, geometry_change,
                          phase_calculations, phase_folder, phase_list, signature,
                          structure_from_dict, structure_to_dict, sweep_calculations)

HEX = {"bravais": "hex", "a": 2.3, "c": 3.72, "positions_crystal": [["Au", 0, 0, 0]]}   # V = 17.04 A^3


def run(make_yaml, cluster, config_of, change, physics=converging):
    """Write the YAML, start the run, let the fake cluster finish it.
    physics: the offsets of the cutoff and k-point sweeps (conftest.converging:
    70 Ry and 6x6x6 after some added points; None: converged at once)."""
    config = config_of(make_yaml(change))
    advance(config, run=cluster)
    cluster.run_all(config, physics)
    return config, load_state(config.run_folder)


# ------------------------------------------------------------- small pieces

@pytest.mark.parametrize("vc, relax, verify, expected", [
    (False, False, True, ["cutoff", "kpoints", "eos", "verify"]),
    (False, False, False, ["cutoff", "kpoints", "eos"]),
    (False, True, True, ["cutoff", "kpoints", "relax", "eos", "verify", "final"]),
    (True, True, True, ["cutoff", "kpoints", "vc-relax", "relax", "eos", "verify", "final"]),
])
def test_phase_list(make_yaml, config_of, vc, relax, verify, expected):
    def change(d):
        d.update(vc_relax=vc, relax=relax, verification={"enabled": verify})
    config = config_of(make_yaml(change))
    assert phase_list(config) == expected
    assert phase_folder(config, "eos") == f"{expected.index('eos') + 1}_eos"


def test_structure_round_trip(make_yaml, config_of):
    structure = config_of(make_yaml()).structure
    assert structure_from_dict(structure_to_dict(structure)) == structure


def test_describe():
    assert describe({"phase": "cutoff", "ecutwfc": 70.0}) == "70 Ry"
    assert describe({"phase": "kpoints", "kpoints": [6, 6, 6]}) == "6x6x6"
    assert describe({"phase": "eos", "sweep": "e70_k6x6x6", "volume_factor": 0.95,
                     "kind": "scf"}) == "V x 0.9500 (e70_k6x6x6)"
    assert describe({"phase": "final", "sweep": None, "kind": "relax"}) == "relax"


# --------------------------------------------------------- whole sequences

def test_vc_relax_sequence_hex(make_yaml, cluster, config_of):
    """hex, vc_relax and relax, c/a that follows the volume
    (gamma = 0.5): every phase runs; the E(V) points are vc-relax 'shape'; the
    fit finds the model's V0 and B0; the final vc-relax-shape starts at V0 from
    the interpolated shape, which is the model's shape at V0 (that of the YAML)."""
    cluster.model = Model(v0=17.0, gamma=0.5)
    config, state = run(make_yaml, cluster, config_of, lambda d: d.update(
        structure=HEX, vc_relax=True, relax=True))
    assert state["phase"] == "done" and state["stop_reason"] is None
    assert set(state["structures"]) == {"vc-relax", "relax", "final_start", "final"}
    # the vc-relax 'all' found the model's volume: V = (sqrt(3)/2) a^2 c
    vc = structure_from_dict(state["structures"]["vc-relax"]).parameters
    assert np.sqrt(3) / 2 * vc["a"] ** 2 * vc["c"] == pytest.approx(17.0, rel=1e-6)
    # E(V) points: vc-relax 'shape' (the fake pw.x saw the inputs)
    kinds = {(i["calculation"], i["dofree"]) for i in cluster.inputs}
    assert ("vc-relax", "shape") in kinds and ("vc-relax", "all") in kinds
    fit = state["eos"][state["main"]["sweep"]]["fit"]
    assert fit["v0"] == pytest.approx(17.0, rel=1e-5) and fit["b0"] == pytest.approx(166, rel=1e-3)
    # the final calculation starts exactly at V0, with the shape of the YAML (c/a = 3.72/2.3)
    final_input = cluster.inputs[-1]
    assert final_input["calculation"] == "vc-relax" and final_input["dofree"] == "shape"
    assert abs(np.linalg.det(final_input["cell"])) == pytest.approx(fit["v0"], rel=1e-8)
    start = parameters_from_vectors("hex", final_input["cell"])
    assert start["c"] / start["a"] == pytest.approx(3.72 / 2.3, rel=1e-6)
    final = structure_from_dict(state["structures"]["final"]).parameters
    assert final["c"] / final["a"] == pytest.approx(3.72 / 2.3, rel=1e-6)
    message = advance(config, run=cluster)
    assert message.startswith("done:") and "B0 = 166" in message and "c = " in message


def test_relax_only(make_yaml, cluster, config_of):
    """relax only: scf E(V), then a relax of the structure scaled to V0."""
    cluster.model = Model(v0=17.3)
    config, state = run(make_yaml, cluster, config_of, lambda d: d.update(relax=True))
    assert state["phase"] == "done"
    eos_points = sweep_calculations(state, state["main"]["sweep"])
    assert {c["kind"] for c in eos_points} == {"scf"}
    fit = state["eos"][state["main"]["sweep"]]["fit"]
    final_input = cluster.inputs[-1]
    assert final_input["calculation"] == "relax"
    assert abs(np.linalg.det(final_input["cell"])) == pytest.approx(fit["v0"], rel=1e-6)
    a = structure_from_dict(state["structures"]["final"]).parameters["a"]
    assert a == pytest.approx((4 * 17.3) ** (1 / 3), rel=1e-5)          # fcc: V = a^3 / 4


def test_no_final_calculation(make_yaml, cluster, config_of):
    """Neither relax: the parameters at V0 are the starting ones scaled to V0."""
    cluster.model = Model(v0=17.3)
    config, state = run(make_yaml, cluster, config_of, lambda d: None)
    assert "final" not in state["structures"]
    message = advance(config, run=cluster)
    assert f"a = {(4 * 17.3) ** (1 / 3):.4f} A" in message


def test_eos_extends_toward_v0(make_yaml, cluster, config_of):
    """V0 9 % above the starting volume, sweep +-5 %: volumes are added above,
    one at a time, until V0 is inside; then the fit is right. (The recheck on
    V0, which would start a second pass here, is tested below.)"""
    cluster.model = Model(v0=18.5)
    config, state = run(make_yaml, cluster, config_of, lambda d: d.update(
        verification={"enabled": False}, recheck={"enabled": False}))
    points = sweep_calculations(state, state["main"]["sweep"])
    factors = [c["volume_factor"] for c in points]
    assert len(points) > 9 and max(factors) > 1.05 and min(factors) == pytest.approx(0.95)
    fit = state["eos"][state["main"]["sweep"]]["fit"]
    assert fit["inside"] and fit["v0"] == pytest.approx(18.5, rel=1e-5)


def test_eos_extension_limit(make_yaml, cluster, config_of):
    """max_extra also limits the E(V) sweep (here the convergence sweeps need no
    added point: physics=None)."""
    cluster.model = Model(v0=18.5)
    config, state = run(make_yaml, cluster, config_of, lambda d: d.update(
        max_extra=1, verification={"enabled": False}), physics=None)
    assert "still outside the volumes after 1 added points" in state["stop_reason"]


# ------------------------------------------------------------ verification

def shifted(ecutwfc, kpoints):
    """V0 0.02 % larger below 80 Ry: small enough for the cutoff sweep (0.3 kbar),
    large enough for a verification with volume_tol = 0.01 %."""
    return 2e-4 if ecutwfc < 80 else 0.0


def test_verification_raises_the_cutoff(make_yaml, cluster, config_of):
    """Round 0: 80 Ry changes V0 by 0.02 % > 0.01 %: the cutoff is raised to
    80 Ry; that E(V) (already computed) becomes the main one, not computed
    again; round 1 passes."""
    cluster.model = Model(v0_shift=shifted)
    config, state = run(make_yaml, cluster, config_of, lambda d: d.update(
        verification={"volume_tol": 0.01}))
    assert state["phase"] == "done"
    assert state["chosen"]["ecutwfc"] == 70 and state["main"]["ecutwfc"] == 80
    rounds = state["verification"]
    assert len(rounds) == 2
    assert not rounds[0]["ecutwfc"]["passed"] and rounds[0]["kpoints"]["passed"]
    assert rounds[1]["ecutwfc"]["passed"] and rounds[1]["kpoints"]["passed"]
    assert len(sweep_calculations(state, "e80_k6x6x6")) == 9          # computed once
    assert "ecutwfc = 80 Ry" in advance(config, run=cluster)


def test_verification_redoes_the_vc_relax(make_yaml, cluster, config_of):
    """With vc_relax, a raise of the verification repeats the vc-relax with the
    raised cutoff (generation 2), then the E(V) and the check: the vc-relaxed
    volume is the model's V0 at 80 Ry, not at 70 Ry, and so is the fit."""
    cluster.model = Model(v0_shift=shifted)
    config, state = run(make_yaml, cluster, config_of, lambda d: d.update(
        vc_relax=True, verification={"volume_tol": 0.01}))
    assert state["phase"] == "done" and state["geometry"] == 2
    vc = sorted((c for c in state["calculations"].values() if c["phase"] == "vc-relax"),
                key=lambda c: c["generation"])
    assert [(c["ecutwfc"], c["generation"]) for c in vc] == [(70, 1), (80, 2)]
    assert vc[1]["volume"] == pytest.approx(17.0, rel=1e-8)          # no shift at 80 Ry
    assert state["main"]["sweep"] == "g2_e80_k6x6x6" and state["main"]["round"] == 1
    assert state["eos"]["g2_e80_k6x6x6"]["fit"]["v0"] == pytest.approx(17.0, rel=1e-6)
    assert [r["main"] for r in state["verification"]] == ["e70_k6x6x6", "g2_e80_k6x6x6"]
    # the phases after the k-points show the current generation only
    assert [c["ecutwfc"] for c in phase_calculations(state, "vc-relax")] == [80]
    assert phase_calculations(state, "final")[0]["ecutwfc"] == 80


def test_verification_gives_up(make_yaml, cluster, config_of):
    cluster.model = Model(v0_shift=shifted)
    config, state = run(make_yaml, cluster, config_of, lambda d: d.update(
        verification={"volume_tol": 0.01, "max_rounds": 1}))
    assert "verify: not converged after 1 round(s)" in state["stop_reason"]


# ------------------------------------------------------------------- status

def test_status_shows_the_fit(make_yaml, cluster, config_of):
    config, state = run(make_yaml, cluster, config_of, lambda d: None)
    text = status_text(config, run=cluster)
    assert "fit e70_k6x6x6: V0 = 17.0000" in text and "verify round 0 ecutwfc" in text
    assert "eos:" in text and "V x 0.9500 (e70_k6x6x6)" in text
    assert "done:" in text


# ------------------------------------------------------------------ recheck

def test_recheck_after_vc_relax(make_yaml, cluster, config_of):
    """The model's V0 is 9 % above the YAML's cell: the vc-relax moves the
    volume by 9 % > 5 %, so pass 2 repeats the cutoff and k-point sweeps at
    the vc-relaxed cell, then a new vc-relax (now within 5 %), and the rest."""
    cluster.model = Model(v0=18.5)
    config, state = run(make_yaml, cluster, config_of, lambda d: d.update(
        vc_relax=True, verification={"enabled": False}))
    assert state["phase"] == "done" and state["pass"] == 2
    [recheck] = state["rechecks"]
    assert recheck["where"] == "vc-relax" and recheck["volume_change_percent"] > 8
    assert state["start"] == "start.2"
    # pass 2: the cutoff sweep runs at the vc-relaxed cell (fcc, 1 atom: V = 18.5)
    pass2 = [c for c in state["calculations"].values()
             if c["pass"] == 2 and c["phase"] == "cutoff"]
    assert pass2 and {c["structure"] for c in pass2} == {"start.2"}
    cutoff_inputs = [i for i in cluster.inputs if i["calculation"] == "scf"]
    assert abs(np.linalg.det(cutoff_inputs[-1]["cell"])) == pytest.approx(18.5, rel=1e-6)
    # two vc-relax in all, one per pass; the E(V) of pass 2 is centred on V0
    assert sum(1 for i in cluster.inputs if i["dofree"] == "all") == 2
    fit = state["eos"][state["main"]["sweep"]]["fit"]
    assert state["main"]["sweep"].startswith("p2_") and fit["v0"] == pytest.approx(18.5, 1e-5)
    assert len(sweep_calculations(state, state["main"]["sweep"])) == 9      # no extension


def test_recheck_on_v0(make_yaml, cluster, config_of):
    """No vc-relax: the E(V) finds V0 9 % away (after added points); pass 2
    repeats the sweeps at the cell scaled to V0 and an E(V) centred there."""
    cluster.model = Model(v0=18.5)
    config, state = run(make_yaml, cluster, config_of,
                        lambda d: d.update(verification={"enabled": False}))
    assert state["phase"] == "done" and state["pass"] == 2
    assert state["rechecks"][0]["where"] == "V0"
    start = structure_from_dict(state["structures"]["start.2"])
    assert start.parameters["a"] == pytest.approx((4 * 18.5) ** (1 / 3), rel=1e-5)
    points = sweep_calculations(state, state["main"]["sweep"])
    assert len(points) == 9 and points[4]["volume"] == pytest.approx(18.5, rel=1e-5)
    # the convergence plots and tables of the results are those of pass 2
    text = status_text(config, run=cluster)
    assert "V0 = 18.5000" in text and "recheck V0 (pass 1)" in text and "-> pass 2" in text


def test_recheck_small_change_and_disabled(make_yaml, cluster, config_of):
    cluster.model = Model(v0=17.3)                      # 1.9 %: no new pass
    config, state = run(make_yaml, cluster, config_of, lambda d: d.update(vc_relax=True))
    assert state["pass"] == 1 and not state.get("rechecks")


def test_recheck_limit(make_yaml, cluster, config_of):
    cluster.model = Model(v0=18.5)
    config, state = run(make_yaml, cluster, config_of, lambda d: d.update(
        vc_relax=True, recheck={"max_passes": 1}))
    assert "recheck vc-relax: the geometry still moves" in state["stop_reason"]


def test_recheck_sees_a_change_of_shape(make_yaml, cluster, config_of):
    """Same volume, c/a 10 % larger: c grows by 1.1^(2/3) = 1.0656, so the
    k-spacing along c (proportional to 1/c) drops by 1 - 1/1.0656 = 6.16 %."""
    config = config_of(make_yaml(lambda d: d.update(structure=HEX)))
    state = {"start": None, "chosen": {"kpoints": [6, 6, 4]}, "structures": {}}
    stretched = config.structure.__class__(
        "hex", {"a": 2.3 / 1.1 ** (1 / 3), "c": 3.72 * 1.1 ** (2 / 3)}, None,
        config.structure.positions)
    dv, dk = geometry_change(config, state, stretched)
    assert dv == pytest.approx(0, abs=1e-9) and dk == pytest.approx(100 * (1 - 1.1 ** (-2 / 3)))


# ------------------------------------------------- identical calculations

def test_identical_calculations_are_reused(make_yaml, cluster, config_of):
    """The k-point sweep at the middle grid (8x8x8) and the cutoff sweep at the
    chosen cutoff are the same input; so are the E(V) point at V x 1 (scf) and
    the k-point sweep at the chosen grid, and the verification point at V x 1
    with k + step. Each is computed once: the fake pw.x never sees an input twice."""
    config, state = run(make_yaml, cluster, config_of, lambda d: None)
    assert state["phase"] == "done"
    reused = {c["phase"]: c["reused"] for c in state["calculations"].values() if c["reused"]}
    assert reused["kpoints"] == "cutoff/Au_ecut_70_a_4.0800_k_8_8_8"
    assert reused["eos"] == "kpoints/Au_ecut_70_a_4.0800_k_6_6_6"
    assert reused["verify"] == "cutoff/Au_ecut_70_a_4.0800_k_8_8_8"   # the one pw.x ran
    seen = [(i["calculation"], i["ecutwfc"], i["kpoints"], np.round(i["cell"], 6).tobytes())
            for i in cluster.inputs]
    assert len(seen) == len(set(seen))
    # a reused calculation has the results of its source, and no input file
    kp = state["calculations"]["kpoints/Au_ecut_70_a_4.0800_k_8_8_8"]
    source = state["calculations"][kp["reused"]]
    assert (kp["energy"], kp["pressure"], kp["status"]) == (source["energy"],
                                                            source["pressure"], "done")
    assert not (config.run_folder / "2_kpoints" / f"{kp['name']}.pwi").exists()
    assert "reused" in status_text(config, run=cluster)


def test_signature_sees_the_positions(make_yaml, config_of):
    """Same cell, other positions: same name, but not the same calculation."""
    config = config_of(make_yaml(lambda d: d["structure"].update(
        positions_crystal=[["Au", 0, 0, 0], ["Au", 0.5, 0.5, 0.5]])))
    moved = structure_to_dict(config.structure)
    moved["positions"][1][1] = [0.51, 0.5, 0.5]
    state = {"structures": {"moved": moved}}
    names = {calculation_name(config_for(config, state, key), "scf", 70, (6, 6, 6))
             for key in (None, "moved")}
    assert len(names) == 1
    assert (signature(config, state, "scf", 70, (6, 6, 6)) !=
            signature(config, state, "scf", 70, (6, 6, 6), structure="moved"))
    assert (signature(config, state, "scf", 70, (6, 6, 6)) ==
            signature(config, state, "scf", 70, [6, 6, 6]))


def test_signature_ignores_max_seconds(config_of, make_yaml):
    """A longer time limit (an operational change during a run) changes
    max_seconds in the inputs, but not the signature: done calculations are
    still reused."""
    from dataclasses import replace
    from XBulk.config import Cluster
    from XBulk.phases import signature
    config = config_of(make_yaml())
    longer = replace(config, cluster=Cluster(sbatch={"time": "10:00:00"},
                                             pw_command=config.cluster.pw_command))
    args = ({}, "scf", 50, (6, 6, 6))
    assert signature(config, *args) == signature(longer, *args)


def test_jobs_get_the_options_of_their_kind(make_yaml, cluster, config_of):
    """cluster.sbatch_by_kind reaches the job scripts: the vc-relax job has its
    own time limit (and pw.x its max_seconds), the other jobs the common one."""
    config, state = run(make_yaml, cluster, config_of, lambda d: (
        d.update(structure=HEX, vc_relax=True, verification={"enabled": False}),
        d["cluster"].update(sbatch_by_kind={"vc-relax": {"time": "06:00:00"}})))
    assert state["phase"] == "done"
    scripts = {job["phase"]: Path(job["script"]).read_text() for job in state["jobs"]}
    assert "#SBATCH --time=06:00:00" in scripts["vc-relax"]
    assert all("#SBATCH --time=02:00:00" in text
               for phase, text in scripts.items() if phase != "vc-relax")
    vc = next(c for c in state["calculations"].values() if c["kind"] == "vc-relax")
    pwi = (config.run_folder / phase_folder(config, "vc-relax") / f"{vc['name']}.pwi").read_text()
    assert "max_seconds      = 20700" in pwi           # 6 h - 900 s
