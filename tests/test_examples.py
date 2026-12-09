"""Tests of the scripts in examples/: the order of the sequence of calculations
written by write_test_input.py (PLAN.md, section 2)."""

from dataclasses import replace
from pathlib import Path

import pytest

from examples.write_test_input import sequence
from XBulk.config import load_config

EXAMPLES = Path(__file__).parents[1] / "examples"


def steps(config):
    """(folder, kind) of each calculation, without repetitions, in order."""
    result = []
    for step, kind, *_ in sequence(config, 100, (8, 8, 8)):
        if (step, kind) not in result:
            result.append((step, kind))
    return result


# The phases and folders of a real run (phases.phase_list); Au_fcc.yaml has the
# verification on, so "verify" is always there
@pytest.mark.parametrize("vc_relax, relax, expected", [
    (False, False, [("1_cutoff", "scf"), ("2_kpoints", "scf"), ("3_eos", "scf"),
                    ("4_verify", "scf")]),
    (False, True, [("1_cutoff", "scf"), ("2_kpoints", "scf"), ("3_relax", "relax"),
                   ("4_eos", "scf"), ("5_verify", "scf"), ("6_final", "relax")]),
    (True, False, [("1_cutoff", "scf"), ("2_kpoints", "scf"), ("3_vc-relax", "vc-relax"),
                   ("4_eos", "vc-relax-shape"), ("5_verify", "vc-relax-shape"),
                   ("6_final", "vc-relax-shape")]),
    (True, True, [("1_cutoff", "scf"), ("2_kpoints", "scf"), ("3_vc-relax", "vc-relax"),
                  ("4_relax", "relax"), ("5_eos", "vc-relax-shape"),
                  ("6_verify", "vc-relax-shape"), ("7_final", "vc-relax-shape")]),
])
def test_sequence_order(vc_relax, relax, expected):
    config = load_config(EXAMPLES / "Au_fcc.yaml")
    # Config is frozen: dataclasses.replace makes a copy with two fields changed
    config = replace(config, initial_vc_relax=vc_relax, initial_relax=relax)
    assert steps(config) == expected


def test_sequence_values():
    """Cutoff sweep at the middle grid; everything after at the given values;
    E(V) volumes from Config.volume_factors."""
    config = load_config(EXAMPLES / "Au_fcc.yaml")
    calcs = sequence(config, 90, (14, 14, 14))
    cutoff = [c for c in calcs if c[0] == "1_cutoff"]
    assert [c[2] for c in cutoff] == config.ecutwfc.values
    assert {c[3] for c in cutoff} == {config.kpoints.grids[len(config.kpoints.grids) // 2]}
    eos = [c for c in calcs if c[0].endswith("eos")]
    assert [c[4] for c in eos] == config.volume_factors
    assert {(c[2], c[3]) for c in eos} == {(90, (14, 14, 14))}
    # verification: the same volumes with cutoff + step, then with grid + step
    verify = [c for c in calcs if c[0].endswith("verify")]
    step, kstep = config.ecutwfc.step, config.kpoints.step
    assert {(c[2], c[3]) for c in verify} == {(90 + step, (14, 14, 14)),
                                             (90, (14 + kstep,) * 3)}
    assert [c[4] for c in verify] == config.volume_factors * 2
