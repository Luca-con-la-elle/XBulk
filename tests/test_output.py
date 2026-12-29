"""Tests of XBulk/output.py: the results file of a whole run on the fake
cluster (conftest.py), and the note on dual read from UPF files."""

from pathlib import Path

import pytest

from XBulk.output import results_path, upf_note

from conftest import Model, run_to_end

# The user's pseudopotentials: on leonardo all in one folder (XBulk is cloned in
# the home there, apart from TESI); on the PC next to the XBulk folder
# (TESI/pseudopots, PAW files in its subfolder paw/).
PSEUDOPOTS = (Path("/leonardo/home/userexternal/lpezone0/TESI/pseudopots"),
              Path(__file__).parents[2] / "pseudopots")
PAW_H = "H.pbe-kjpaw_psl.1.0.0.UPF"


def pseudo(name):
    """The first file `name` found in a folder of PSEUDOPOTS or in its paw/;
    None if there is none (test_upf_note_on_real_files is then skipped)."""
    return next((folder / sub / name for folder in PSEUDOPOTS for sub in ("", "paw")
                 if (folder / sub / name).is_file()), None)


def test_results_file(make_config, cluster):
    config = make_config(qe={"system": {"degauss": 0.01}})
    status, result, _ = run_to_end(config, cluster, Model(v0=17.0))
    assert status == "done"
    text = results_path(config).read_text()
    for expected in ("mode: scf", "Au Au.upf", f"V0  = {result.fit.v0:.4f}",
                     f"B0  = {result.fit.b0:.2f}", "bravais fcc: a = ",
                     "rms of E - E_fit:", "largest |P_pw - P_fit|:", "within",
                     f"ecutwfc  = {result.ecut:g} Ry", "ecutrho  = 200 Ry   (dual = 4",
                     "note: Au.upf: ?; no suggested cutoffs",       # the fake file says nothing
                     "k-points = 4 4 4, no shift", "spacings at V0:",
                     "scf: conv_thr = 1e-08", "vc_relax: press_conv_thr = 0.5",
                     "passes: relax 0, E(V) 1", "qe settings: system: degauss = 0.01",
                     "== Cohesive energy ==", f"= {result.cohesive[0]:.4f} eV/atom",
                     "orthorhombic box 12.00 x 12.60 x 13.20 A (1995.8 A^3), 12.00 A between images",
                         "Gamma only, nosym, nspin = 2", "written by: XBulk ",
                     "integer occupations (occupations = 'fixed', no smearing); scf of the atoms: conv_thr = 1e-06",
                     "magnetization 1.00 Bohr mag (fixed by your tot_magnetization 1)",
                     "tolerances: 1 meV/atom (every sweep and recheck)",
                     "pressure, at V0 only (recheck and sweeps there): 0.03 % of V0",
                     f"kbar with B0 of the fit", "recheck at V0, cutoff 50 vs 80 Ry:",
                     "recheck at V0, k 4 4 4 vs 10 10 10:", "tolerance 0.03 %   within"):
        assert expected in text, expected
    # the box of the atom: orthorhombic 12 x 12.6 x 13.2 A whatever the bulk
    # (structure.isolated_atom), volume 12^3 x 1.05 x 1.10
    volume = float(text.split(" A (")[1].split()[0])
    assert volume == pytest.approx(12 ** 3 * 1.05 * 1.10, abs=0.1)
    # one line per E(V) point
    assert sum(1 for line in text.splitlines()
               if line.strip() and line.split()[0].replace(".", "").isdigit()) >= 7
    # the a of the file is the one of V0: a^3 / 4 = V0 (fcc, one atom)
    a = float(text.split("bravais fcc: a = ")[1].split()[0])
    assert a ** 3 / 4 == pytest.approx(result.fit.v0, rel=1e-4)


def test_moment_not_applied_is_flagged(make_config, cluster):
    """A moment found by pw.x far from the fixed one (the constraint not
    applied, e.g. with noncolin) is flagged; the fixed one is not."""
    from dataclasses import replace
    from XBulk.output import text
    config = make_config()
    status, result, _ = run_to_end(config, cluster, Model(v0=17.0))
    assert status == "done"
    assert "NOT the fixed one" not in text(config, result)
    collapsed = replace(result, atom_magnetizations={"Au": 0.05})
    assert "NOT the fixed one: pw.x did not apply tot_magnetization" in text(config, collapsed)


def test_noncollinear_moment_is_the_expected_one(make_config, cluster):
    """Noncollinear: the moment is free and your value the expected one; Au at
    0.93 (smearing, spin tests) is within NONCOLLINEAR_TOLERANCE, a collapse to
    0.05 (Au v2) is flagged."""
    from dataclasses import replace
    from XBulk.output import text
    config = make_config(spin="noncollinear")
    status, result, _ = run_to_end(config, cluster, Model(v0=17.0))
    assert status == "done"
    good = text(config, replace(result, atom_magnetizations={"Au": 0.93}))
    assert "free, noncollinear; expected 1)" in good and "NOT the expected" not in good
    collapsed = text(config, replace(result, atom_magnetizations={"Au": 0.05}))
    assert "NOT the expected one: another magnetic state?" in collapsed


def test_pressure_only_reported_without_volume_percent(make_config, cluster):
    """No volume_percent: the pressure differences are given as volume errors,
    without a judgement, and the tolerances say that the pressure is no criterion."""
    from conftest import RUN_YAML
    convergence = {k: v for k, v in RUN_YAML["convergence"].items() if k != "volume_percent"}
    config = make_config(convergence=convergence)
    status, _, _ = run_to_end(config, cluster, Model(v0=17.0))
    assert status == "done"
    text = results_path(config).read_text()
    assert "only reported (no volume_percent in the input)" in text
    assert "pressure: not a criterion (no volume_percent)" in text
    assert "tolerance" not in text.split("recheck at V0, cutoff")[1].splitlines()[0]


def test_upf_note_from_text(tmp_path):
    paw = tmp_path / "H.UPF"
    paw.write_text("<PP_INFO>\n    Suggested minimum cutoff for wavefunctions:  46. Ry\n"
                   "    Suggested minimum cutoff for charge density: 221. Ry\n</PP_INFO>\n"
                   '<PP_HEADER pseudo_type="PAW" wfc_cutoff="4.5e1" rho_cutoff="2.2e2"/>\n')
    assert upf_note(paw) == ("H.UPF: PAW (usual dual 8-12); suggested ecutwfc 46 Ry, "
                             "ecutrho 221 Ry (dual 4.8)")
    nc = tmp_path / "Au.upf"
    nc.write_text('<PP_HEADER\npseudo_type="NC"\nrho_cutoff="   1.35500000000E+01"\n/>\n')
    # an ONCVPSP file: rho_cutoff without wfc_cutoff is not a suggestion
    assert upf_note(nc) == "Au.upf: NC (usual dual 4); no suggested cutoffs in the file"
    assert "not readable" in upf_note(tmp_path / "missing.upf")


@pytest.mark.skipif(pseudo("Au.upf") is None or pseudo(PAW_H) is None,
                    reason="the user's pseudopotentials")
def test_upf_note_on_real_files():
    assert upf_note(pseudo("Au.upf")).startswith("Au.upf: NC (usual dual 4)")
    note = upf_note(pseudo(PAW_H))
    assert "PAW" in note and "suggested ecutwfc 46 Ry, ecutrho 221 Ry" in note


def test_magnetization_note(make_config, cluster):
    """The rule of PLAN.md (user, 2026-12-15) in the results file: spin none
    says nothing; a magnetic start whose moment vanished gets the NOTE
    (Au: non-magnetic); a real moment does not; every starting_magnetization 0
    is non-magnetic by construction. Result.crystal_magnetization comes from
    the scf at V0 (the fake pw.x prints Model.crystal_moment)."""
    from dataclasses import replace
    from XBulk.output import magnetization_lines, text
    config = make_config()                                   # spin none
    status, result, _ = run_to_end(config, cluster, Model(v0=17.0))
    assert status == "done" and "magnetization of the crystal" not in text(config, result)

    # another prefix: the names do not contain the spin, so the same prefix
    # would reuse the outputs of the run above (computed once, PLAN.md)
    config = make_config(prefix="Au_mag", spin="collinear", starting_magnetization={"Au": 0.1})
    status, result, _ = run_to_end(config, cluster, Model(v0=17.0))
    assert status == "done" and result.crystal_magnetization == 0.0
    vanished = text(config, result)
    assert "magnetization of the crystal at V0: absolute 0.00 Bohr mag per cell" in vanished
    assert "NOTE: the magnetization vanished (absolute < 0.05)" in vanished
    assert "spin: none (about 2x faster)" in vanished
    magnetic = text(config, replace(result, crystal_magnetization=0.6))
    assert "absolute 0.60" in magnetic and "vanished" not in magnetic

    noncolin = magnetization_lines("noncollinear", {"Au": 0.1}, 0.0)
    assert "starting_magnetization 0 (no magnetization density" in noncolin[1]
    closed = magnetization_lines("noncollinear", {}, None)
    assert closed == ["magnetization of the crystal: not computed (every starting_magnetization 0: "
                      "non-magnetic by construction, a magnetic state cannot appear)"]
    assert magnetization_lines("collinear", {"Au": 0.0}, 0.0)[0].endswith("cannot appear)")


@pytest.mark.parametrize("spin, start, angles, expected", [
    ("collinear", {"Cr1": 0.5, "Cr2": -0.5}, {}, True),                          # antiferromagnet
    ("collinear", {"Cr": 0.5}, {}, False),                                       # ferromagnet
    ("collinear", {"Cr1": 0.5, "Cr2": -0.3}, {}, False),                         # ferrimagnet
    ("collinear", {}, {}, False),                                                # no moment
    ("noncollinear", {"Cr": 0.5}, {"Cr1": (90, 0), "Cr2": (90, 180)}, True),     # in the plane
    ("noncollinear", {"Cr": 0.5}, {"Cr1": (90, 0), "Cr2": (90, 90)}, False),     # canted
    ("collinear", {"Cr": 0.5}, {"Cr1": (90, 0), "Cr2": (90, 180)}, False),       # angles ignored
])
def test_compensated_start(make_config, spin, start, angles, expected):
    """output.compensated_start: only an antiferromagnetic start (user, 2026-12-21)."""
    from dataclasses import replace
    from XBulk.config import Structure
    from XBulk.output import compensated_start
    crystal = Structure("sc", {"a": 2.88}, None, (("Cr1", (0, 0, 0)), ("Cr2", (0.5, 0.5, 0.5))))
    config = replace(make_config(), structure=crystal, spin=spin,
                     starting_magnetization=start, magnetization_angles=angles)
    assert compensated_start(config) is expected


START = {"Cr1": 0.5, "Cr2": -0.5}


@pytest.mark.parametrize("sites, turned, vanished", [
    ((1.0, -1.0, 1.0, -1.0), [], []),                 # kept
    ((-1.0, 1.0, -1.0, 1.0), [], []),                 # every spin reversed: the same order
    ((1.0, -1.0, 1.0, 1.0), [4], []),                 # one atom turned
    ((1.0, -1.0, 0.01, -1.0), [], [3]),               # one without moment
    ((1.0, 1.0, 1.0, 1.0), [2, 4], []),               # ferromagnetic
])
def test_changed_order(sites, turned, vanished):
    from XBulk.output import changed_order
    assert changed_order(["Cr1", "Cr2", "Cr1", "Cr2"], sites, START) == (turned, vanished)


def cr_run(make_config, cluster, tmp_path, sites, **changes):
    """bcc Cr as sc with Cr1 / Cr2, mode scf, moments per atom sites(V per atom):
    (result, results file)."""
    (tmp_path / "Cr.upf").write_text("fake")
    config = make_config(**{**dict(
        structure={"bravais": "sc", "a": 3.24,
                   "positions_crystal": [["Cr1", 0, 0, 0], ["Cr2", 0.5, 0.5, 0.5]]},
        pseudos={"Cr": "Cr.upf"}, spin="collinear", starting_magnetization=START,
        isolated_atoms={"tot_magnetization": {"Cr": 6}, "image_distance": 12}), **changes})
    status, result, _ = run_to_end(config, cluster, Model(v0=17.0, sites=sites))
    assert status == "done", result
    return result, results_path(config).read_text()


def test_kept_order(make_config, cluster, tmp_path):
    """No NOTE; the moments of the two atoms at V0 and the magnetization of each E(V) point."""
    result, text = cr_run(make_config, cluster, tmp_path, lambda v: (1.1, -1.1))
    assert result.crystal_sites == (1.1, -1.1)
    assert "NOTE: the magnetic order" not in text and "moments vanished" not in text
    assert "  atom   1  Cr1   +1.1000\n  atom   2  Cr2   -1.1000\n" in text
    assert "absolute 2.20 Bohr mag per cell, total 0.00" in text
    rows = text.split("== E(V) points ==")[1].split("==")[0].strip().splitlines()
    assert rows[0].endswith("abs. mag.") and all(row.endswith(" 2.20") for row in rows[1:])


def test_order_lost_in_part_of_the_eos(make_config, cluster, tmp_path):
    """The large volumes of the E(V) end ferromagnetic, the smallest without moment:
    V0 itself is right, so only the check of every calculation sees it."""
    def sites(v):
        return (0.0, 0.0) if v < 16.3 else (1.1, -1.1) if v < 17.4 else (2.0, 2.0)
    result, text = cr_run(make_config, cluster, tmp_path, sites)
    assert result.crystal_sites == (1.1, -1.1)
    lost = text.split("was LOST in")[1].split("NOTE")[0]
    dead = text.split("NOTE: moments vanished")[1].split("\n== ")[0]
    assert "4_eos_p1/" in lost and "atoms 2 against the others" in lost
    assert "4_eos_p1/" in dead and "no moment at all" in dead
    assert "5_check" not in lost + dead and "6_atoms" not in lost + dead


def test_ferromagnet_that_loses_its_moment(make_config, cluster, tmp_path):
    """Without tags only a total loss is reported (the order has nothing to lose)."""
    _, text = cr_run(make_config, cluster, tmp_path,
                     lambda v: (0.0, 0.0) if v < 16.3 else (1.0, 1.0),
                     structure={"bravais": "sc", "a": 3.24,
                                "positions_crystal": [["Cr", 0, 0, 0], ["Cr", 0.5, 0.5, 0.5]]},
                     starting_magnetization={"Cr": 0.5})
    assert "was LOST" not in text and "no moment at all" in text


def test_order_from_the_total(make_config):
    """Without the moments per atom: total against absolute, for an antiferromagnet."""
    from dataclasses import replace
    from types import SimpleNamespace
    from XBulk.config import Structure
    from XBulk.output import order_lines
    from XBulk.workflow import MagneticState
    crystal = Structure("sc", {"a": 2.88}, None, (("Cr1", (0, 0, 0)), ("Cr2", (0.5, 0.5, 0.5))))
    config = replace(make_config(), structure=crystal, spin="collinear",
                     starting_magnetization=START)

    def lines(total):
        return order_lines(config, SimpleNamespace(magnetic_states=(
            MagneticState("4_eos_p1", "a", 2.1, total, None),)))
    assert lines(0.01) == [] and "a: total 2.00 of 2.10" in lines(2.0)[1]
