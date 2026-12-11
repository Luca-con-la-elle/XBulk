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
    config = replace(config, vc_relax=vc_relax, relax=relax)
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


def test_job_scripts(tmp_path):
    """write_test_input.py writes one job script per step, as "XBulk run" would:
    one task per input of the step, the sbatch options of its kind
    (Au_hex.yaml: more time for the vc-relax kinds in sbatch_by_kind)."""
    from examples.write_test_input import parse_arguments, write_inputs
    written = write_inputs(parse_arguments([str(EXAMPLES / "Au_hex.yaml"),
                                            "--outdir", str(tmp_path)]))
    scripts = sorted(p.name for p in written if p.suffix == ".sh" and "watchdog" not in p.name)
    assert (tmp_path / "jobs" / "3_vc-relax_watchdog.sh").exists()
    assert scripts == ["1_cutoff.sh", "2_kpoints.sh", "3_vc-relax.sh", "4_eos.sh",
                       "5_verify.sh", "6_final.sh"]
    jobs = tmp_path / "jobs"
    assert "#SBATCH --time=02:00:00" in (jobs / "1_cutoff.sh").read_text()
    assert "#SBATCH --time=06:00:00" in (jobs / "3_vc-relax.sh").read_text()
    eos = (jobs / "4_eos.sh").read_text()
    assert "#SBATCH --time=04:00:00" in eos and f"cd {tmp_path / '4_eos'}" in eos
    # one task per input: the names array has as many entries as .pwi files
    names = next(line for line in eos.splitlines() if line.startswith("names=("))
    assert len(names[len("names=("):-1].split()) == len(list((tmp_path / "4_eos").glob("*.pwi")))
