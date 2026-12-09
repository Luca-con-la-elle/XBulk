"""Tests of XBulk/phases.py: the phases after the k-points (vc-relax, relax,
E(V) with fit and extension, verification, final calculation at V0), on the
fake cluster of tests/conftest.py, whose pw.x follows a known Birch-Murnaghan
E(V) (conftest.Model)."""

import numpy as np
import pytest
from conftest import Model, converging

from XBulk.lattice import parameters_from_vectors, primitive_vectors
from XBulk.orchestrator import advance, load_state, status_text
from XBulk.phases import (describe, phase_folder, phase_list, structure_from_dict,
                          structure_to_dict, sweep_calculations)

HEX = {"bravais": "hex", "a": 2.9, "c": 4.7, "positions_crystal": [["Au", 0, 0, 0]]}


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
        d.update(initial_vc_relax=vc, initial_relax=relax, verification={"enabled": verify})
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
    """hex, initial_vc_relax and initial_relax, c/a that follows the volume
    (gamma = 0.5): every phase runs; the E(V) points are vc-relax 'shape'; the
    fit finds the model's V0 and B0; the final vc-relax-shape starts at V0 from
    the interpolated shape, which is the model's shape at V0 (that of the YAML)."""
    cluster.model = Model(v0=17.0, gamma=0.5)
    config, state = run(make_yaml, cluster, config_of, lambda d: d.update(
        structure=HEX, initial_vc_relax=True, initial_relax=True))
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
    # the final calculation starts exactly at V0, with the shape of the YAML (c/a = 4.7/2.9)
    final_input = cluster.inputs[-1]
    assert final_input["calculation"] == "vc-relax" and final_input["dofree"] == "shape"
    assert abs(np.linalg.det(final_input["cell"])) == pytest.approx(fit["v0"], rel=1e-8)
    start = parameters_from_vectors("hex", final_input["cell"])
    assert start["c"] / start["a"] == pytest.approx(4.7 / 2.9, rel=1e-6)
    final = structure_from_dict(state["structures"]["final"]).parameters
    assert final["c"] / final["a"] == pytest.approx(4.7 / 2.9, rel=1e-6)
    message = advance(config, run=cluster)
    assert message.startswith("done:") and "B0 = 166" in message and "c = " in message


def test_relax_only(make_yaml, cluster, config_of):
    """initial_relax only: scf E(V), then a relax of the structure scaled to V0."""
    cluster.model = Model(v0=17.3)
    config, state = run(make_yaml, cluster, config_of, lambda d: d.update(initial_relax=True))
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
    one at a time, until V0 is inside; then the fit is right."""
    cluster.model = Model(v0=18.5)
    config, state = run(make_yaml, cluster, config_of,
                        lambda d: d.update(verification={"enabled": False}))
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
