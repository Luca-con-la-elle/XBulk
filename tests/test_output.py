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
                     "scf: conv_thr = 1e-10", "vc_relax: press_conv_thr = 0.5",
                     "passes: relax 0, E(V) 1", "qe settings: system: degauss = 0.01",
                     "== Cohesive energy ==", f"= {result.cohesive[0]:.4f} eV/atom",
                     "box 15x15.45x15.9 A, Gamma only, nosym, nspin = 2",
                     "magnetization 0.40 Bohr mag (from your starting_magnetization 0.5)",
                     "tolerances: 1 meV/atom, 0.03 % of V0;",
                     f"kbar with B of the probe = {result.probe_modulus:.1f} GPa",
                     f"kbar with B0 of the fit = {result.fit.b0:.1f} GPa",
                     "as a volume error with B0 of the fit:"):
        assert expected in text, expected
    # one line per E(V) point
    assert sum(1 for line in text.splitlines()
               if line.strip() and line.split()[0].replace(".", "").isdigit()) >= 7
    # the a of the file is the one of V0: a^3 / 4 = V0 (fcc, one atom)
    a = float(text.split("bravais fcc: a = ")[1].split()[0])
    assert a ** 3 / 4 == pytest.approx(result.fit.v0, rel=1e-4)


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
