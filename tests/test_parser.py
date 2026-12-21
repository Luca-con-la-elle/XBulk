"""Tests of XBulk/parser.py, mostly on real pw.x outputs.

Files in tests/data (copied from the user's earlier calculations, see README.md there):
- Au_scf_ecut100.pwo        Au fcc scf, Au_Interface/step_1, ecut 100 Ry, alat 7.72696198 bohr
- Au_scf_k10.pwo            Au fcc scf, Au_Interface/step_2, k-grid 10 10 10
- H2O_relax.pwo             molecule relax that converged; positions in angstrom
- CH4_relax_scf_failed.pwo  relax whose 4th scf did not converge: JOB DONE is still printed
- input_error.pwo           first 24 lines of a run that stopped on an input error

There is no real vc-relax output yet: test_vc_relax_final_block uses a short
SYNTHETIC text. Replace it with a real output (PLAN.md, section 9, "To check with pw.x").
"""

from pathlib import Path

import numpy as np
import pytest
from ase.units import Bohr, Ry

from XBulk.parser import guess_calculation, parse_text, read_output

DATA = Path(__file__).parent / "data"
# The user's full old calculations, if present (not in the git repository):
# the tests that use them are skipped elsewhere, e.g. on the cluster.
OLD = Path(__file__).resolve().parents[2] / "Au_Interface"


# ------------------------------------------------------------------- real scf

def test_scf_values():
    """Every value against the numbers in the file (grep them to check)."""
    out = read_output(DATA / "Au_scf_ecut100.pwo")
    assert out.ok and out.problems == []
    assert out.energy == pytest.approx(-295.45056554 * Ry)            # Ry -> eV
    assert out.energy_per_atom == out.energy                          # 1 atom
    assert out.pressure == 19.49
    assert out.volume == pytest.approx(115.3364 * Bohr ** 3)          # bohr^3 -> Angstrom^3
    assert (out.n_atoms, out.n_kpoints, out.n_symmetries, out.ecutwfc) == (1, 349, 16, 100.0)
    assert out.relax_converged is None and out.positions is None


def test_scf_cell():
    """The cell from "crystal axes" x celldm(1): fcc vectors of pw.x (ibrav = 2),
    whose volume must agree with the printed one."""
    out = read_output(DATA / "Au_scf_ecut100.pwo")
    half = 7.726962 * Bohr / 2
    assert np.allclose(out.cell, [[-half, 0, half], [0, half, half], [-half, half, 0]])
    assert abs(np.linalg.det(out.cell)) == pytest.approx(out.volume, rel=1e-5)


def test_second_scf():
    out = read_output(DATA / "Au_scf_k10.pwo")
    assert out.ok
    assert out.energy == pytest.approx(-295.44951686 * Ry)
    assert (out.pressure, out.n_kpoints) == (1.67, 102)


# ------------------------------------------------------------------ real relax

def test_relax_converged():
    out = read_output(DATA / "H2O_relax.pwo", "relax")
    assert out.relax_converged and out.finished and out.scf_converged
    assert len(out.energies) == 5                                     # 5 scf cycles
    assert out.energy == pytest.approx(-35.46575718 * Ry)
    # The molecule had no stress (isolated system): the only problem left
    assert out.problems == ["no pressure (is tstress on?)"]


def test_relax_positions_to_crystal():
    """The final positions are in angstrom in the file: back to Cartesian they
    must give the same numbers (box of 15 Angstrom)."""
    out = read_output(DATA / "H2O_relax.pwo", "relax")
    assert [label for label, _ in out.positions] == ["O", "H", "H"]
    cartesian = np.array([x for _, x in out.positions]) @ out.cell
    assert np.allclose(cartesian, [[0, 0, 0], [0, 0.7630675420, -0.5923974679],
                                   [0, -0.7630675420, -0.5923974679]], atol=1e-8)


def test_scf_failure_with_job_done():
    """pw.x prints JOB DONE even after "convergence NOT achieved": not ok."""
    out = read_output(DATA / "CH4_relax_scf_failed.pwo", "relax")
    assert out.finished and not out.scf_converged and not out.relax_converged
    assert not out.ok
    # the diagnosis (2026-12-16): the 4th scf, stuck at a floor of 4e-11 while
    # the relax had lowered conv_thr from 1e-9 to 1e-11 (upscale)
    assert out.problems[0] == (
        "an scf did not converge (scf 4, 200 iterations; best accuracy 4.0e-11 Ry, "
        "last 2.6e-10 Ry; conv_thr 1.0e-11 Ry (lowered by the relax from 1.0e-09: upscale); "
        "stagnating: no gain in the last 100 iterations)")
    assert out.problems[1].startswith("the geometry optimization (bfgs) did not converge "
                                      "(stopped by the scf that did not converge; 2 bfgs steps")


@pytest.mark.parametrize("phrase, why", [
    ("The maximum number of steps has been reached.", "nstep reached"),
    ("history already reset at previous step: stopping",
     "pw.x gave up: bfgs history reset twice in a row (trust radius too small)"),
    ("Maximum CPU time exceeded", "stopped by max_seconds"),
    ("", "the run ended before")])
def test_relax_diagnosis(phrase, why):
    from XBulk.parser import relax_diagnosis
    text = ("number of bfgs steps    =   7\n     Energy error            =      3.8E-05 Ry\n"
            "     Gradient error          =      8.6E-04 Ry/Bohr\n" + phrase)
    assert relax_diagnosis(text) == why + \
        "; 7 bfgs steps; last energy error 3.8e-05 Ry, gradient error 8.6e-04 Ry/Bohr"


def test_scf_diagnosis_still_improving():
    from XBulk.parser import scf_diagnosis
    lines = ["     scf convergence threshold =      1.0E-08", "     Self-consistent Calculation"]
    lines += [f"     estimated scf accuracy    <      {10.0 ** -(i / 4):.1E} Ry" for i in range(20)]
    lines.append("     convergence NOT achieved after  20 iterations: stopping")
    assert scf_diagnosis("\n".join(lines)) == (
        "scf 1, 20 iterations; best accuracy 1.8e-05 Ry, last 1.8e-05 Ry; conv_thr 1.0e-08 Ry; "
        "still improving")


def test_input_error():
    out = read_output(DATA / "input_error.pwo")
    assert out.error == "read_cards: end of file reading atomic positions"
    assert not out.finished and out.energy is None and not out.ok


# ------------------------------------------------- real files, cut by the test

def test_time_limit():
    """An scf stopped by max_seconds: the real Au output, cut in the middle of
    the scf, plus the lines pw.x writes in that case (copied from a real file)."""
    text = (DATA / "Au_scf_ecut100.pwo").read_text().split("End of self-consistent")[0]
    text += "\n     Maximum CPU time exceeded\n\n     max_seconds     =    6300.00\n"
    out = parse_text(text)
    assert out.time_limit and not out.finished and not out.ok
    assert out.energy is None                     # no "!" line before the stop


def test_killed_job():
    """A job killed by SLURM stops writing anywhere: no JOB DONE."""
    text = (DATA / "Au_scf_ecut100.pwo").read_text().split("JOB DONE")[0]
    out = parse_text(text)
    assert out.energy is not None and not out.finished and not out.ok


def test_unknown_calculation():
    with pytest.raises(ValueError, match="calculation"):
        parse_text("", "md")


# ------------------------------------------------------- synthetic vc-relax

# SYNTHETIC, written by hand following the pw.x format: only the lines the
# parser reads. Two "!" energies: the last bfgs step and the final scf.
VC_RELAX = """
     number of atoms/cell      =            1
     celldm(1)=   7.726962  celldm(2)=   0.000000  celldm(3)=   0.000000
               a(1) = (  -0.500000   0.000000   0.500000 )
               a(2) = (   0.000000   0.500000   0.500000 )
               a(3) = (  -0.500000   0.500000   0.000000 )
     unit-cell volume          =     115.3364 (a.u.)^3
!    total energy              =    -295.45000000 Ry
     bfgs converged in   3 scf cycles and   2 bfgs steps
Begin final coordinates
     new unit-cell volume =    115.33640 a.u.^3 (    17.09107 Ang^3 )

CELL_PARAMETERS ({unit})
{cell}

ATOMIC_POSITIONS (crystal)
Au            0.0000000000        0.0000000000        0.0000000000    0   0   0
End final coordinates
     A final scf calculation at the relaxed structure.
!    total energy              =    -295.45056554 Ry
          total   stress  (Ry/bohr**3)                   (kbar)     P=       19.49
   JOB DONE.
"""


@pytest.mark.parametrize("unit, scale", [("alat=  2.00000000", 2 * Bohr),
                                         ("bohr", Bohr), ("angstrom", 1.0)])
def test_vc_relax_final_block(unit, scale):
    cell = np.array([[1.0, 0, 0], [0.1, 1.2, 0], [0, 0, 1.5]])
    rows = "\n".join(" ".join(f"{x:.9f}" for x in row) for row in cell)
    out = parse_text(VC_RELAX.format(unit=unit, cell=rows), "vc-relax")
    assert out.ok
    assert out.energy == pytest.approx(-295.45056554 * Ry)          # the final scf
    assert len(out.energies) == 2
    assert out.volume == pytest.approx(115.33640 * Bohr ** 3)       # "new unit-cell volume"
    assert np.allclose(out.cell, cell * scale)                      # final cell, not the initial one
    assert out.positions == (("Au", (0.0, 0.0, 0.0)),)


def test_vc_relax_not_converged():
    text = VC_RELAX.format(unit="angstrom", cell="1 0 0\n0 1 0\n0 0 1").replace(
        "bfgs converged", "The maximum number of steps has been reached.")
    out = parse_text(text, "vc-relax")
    assert not out.ok and "bfgs" in out.problems[0] and "(nstep reached" in out.problems[0]


# ------------------------------------------------- all the old Au calculations

@pytest.mark.skipif(not OLD.is_dir(), reason="old calculations not available")
def test_all_old_outputs_are_read():
    """Every scf of step_1 and step_2 must be read without problems."""
    files = sorted((OLD / "step_1").glob("*.pwo")) + sorted((OLD / "step_2").glob("*.pwo"))
    assert len(files) > 200
    for file in files:
        out = read_output(file)
        assert out.ok, (file.name, out.problems)
        assert np.linalg.det(out.cell) == pytest.approx(out.volume, rel=1e-4)


@pytest.mark.skipif(not OLD.is_dir(), reason="old calculations not available")
def test_numbers_quoted_in_the_plan():
    """The pressures used in PLAN.md, section 2, to choose the convergence rule."""
    def pressure(folder, name):
        return read_output(OLD / folder / f"{name}.pwo").pressure

    cutoff = {e: pressure("step_1", f"Au_bulk_fcc_ecut_{e}_alat_7.72696198")
              for e in (50, 60, 70, 80, 150)}
    assert cutoff == {50: -208.87, 60: -18.82, 70: 16.88, 80: 19.48, 150: 19.44}
    k = {n: pressure("step_2", f"Au_bulk_fcc_conv_ecut_alat_k_{n}") for n in (16, 18, 32)}
    assert k[18] - k[16] == pytest.approx(0.05)
    assert k[18] - k[32] == pytest.approx(0.59)


# ------------------------------------------------------------ guess_calculation

@pytest.mark.parametrize("input_text, kind", [
    ("&CONTROL\n   calculation      = 'scf'\n/", "scf"),
    ("calculation = 'relax'", "relax"),
    ("calculation='vc-relax'\n&CELL\n   cell_dofree = 'all'\n/", "vc-relax"),
    ("calculation = \"vc-relax\"\n&CELL\n   cell_dofree      = 'shape'\n/", "vc-relax-shape"),
    ("no calculation line: pw.x default", "scf"),
])
def test_guess_from_input(input_text, kind):
    assert guess_calculation("", input_text) == kind


def test_guess_from_output():
    assert guess_calculation((DATA / "Au_scf_ecut100.pwo").read_text()) == "scf"
    assert guess_calculation((DATA / "H2O_relax.pwo").read_text()) == "relax"
    # synthetic vc-relax: same volume at start and end -> shape only
    text = VC_RELAX.format(unit="angstrom", cell="1 0 0\n0 1 0\n0 0 1")
    assert guess_calculation(text) == "vc-relax-shape"
    assert guess_calculation(text.replace("115.33640 a.u.^3", "120.00000 a.u.^3")) == "vc-relax"


@pytest.mark.parametrize("lines, expected", [
    ([], None),                                                      # no spin
    (["     total magnetization       =     3.00 Bohr mag/cell",
      "     total magnetization       =     1.00 Bohr mag/cell"], 1.0),   # nspin = 2: the last
    (["     total magnetization       =     0.00    -0.60     0.80 Bohr mag/cell"], 1.0),  # |vector|
])
def test_magnetization(lines, expected):
    """PwOutput.magnetization: the last total magnetization (output.text, isolated atoms)."""
    text = "\n".join(lines + ["!    total energy              =     -10.0 Ry", "   JOB DONE."])
    assert parse_text(text).magnetization == expected


def test_absolute_magnetization():
    """PwOutput.abs_magnetization: the last "absolute magnetization" (the
    integral of |m|: 0 only without any moment, also for an antiferromagnet
    whose total is 0); None if pw.x computed no magnetization. Lines of the
    real noncollinear Au slab of prove_XSurf/debug_noncolin (A_reference)."""
    lines = ["     total magnetization       =     0.00     0.00     0.45 Bohr mag/cell",
             "     absolute magnetization    =     0.54 Bohr mag/cell",
             "     total magnetization       =    -0.00     0.00    -0.00 Bohr mag/cell",
             "     absolute magnetization    =     0.00 Bohr mag/cell"]
    end = ["!    total energy              =     -10.0 Ry", "   JOB DONE."]
    assert parse_text("\n".join(lines + end)).abs_magnetization == 0.0
    assert parse_text("\n".join(lines[:2] + end)).abs_magnetization == 0.54
    assert parse_text("\n".join(end)).abs_magnetization is None


# ----------------------------------------------------- moments per atom (2026-12-21)

# Excerpts of real pw.x 7.4.1 outputs: TESI/prove_XSurf Au_111_us_v2 (nspin = 2; the
# numbers changed, Au has no moment) and Ni_111_nc (noncollinear).
COLLINEAR = """
     number of atoms/cell      =            2
     Magnetic moment per site  (integrated on atomic sphere of radius R)
     atom   1 (R=0.412)  charge=  9.4064  magn=  0.1000
     atom   2 (R=0.412)  charge=  9.4613  magn=  0.2000

     Magnetic moment per site  (integrated on atomic sphere of radius R)
     atom   1 (R=0.412)  charge=  9.4064  magn=  0.7306
     atom   2 (R=0.412)  charge=  9.4613  magn= -0.7187
"""
NONCOLLINEAR = """
     number of atoms/cell      =            2
 ==============================================================================
     atom number    1 relative position :    0.0000  -0.0000   2.8203
     charge :    16.636574  (integrated on a sphere of radius 0.412)
     magnetization :          0.000000   -0.000000    0.729988
     magnetization/charge:    0.000000   -0.000000    0.043878
     polar coord.: r, theta, phi [deg] :     0.729988    0.000000  360.000000

 ==============================================================================

 ==============================================================================
     atom number    2 relative position :   -0.0000   0.5774   3.6249
     charge :    16.709835  (integrated on a sphere of radius 0.412)
     magnetization :          0.000000   -0.000000   -0.718104
     magnetization/charge:    0.000000   -0.000000    0.042975
     polar coord.: r, theta, phi [deg] :     0.718104    0.000000  360.000000
"""


def test_site_moments():
    """The last report counts; numbers with nspin = 2, vectors in noncollinear; None
    without spin or if some atom is missing."""
    assert parse_text(COLLINEAR).site_moments == (0.7306, -0.7187)
    assert parse_text(NONCOLLINEAR).site_moments == ((0.0, 0.0, 0.729988), (0.0, 0.0, -0.718104))
    assert parse_text(COLLINEAR.rsplit("     atom   2", 1)[0]).site_moments is None
    assert parse_text(NONCOLLINEAR.rsplit("     atom number", 1)[0]).site_moments is None
    assert read_output(DATA / "Au_scf_ecut100.pwo").site_moments is None or \
        len(read_output(DATA / "Au_scf_ecut100.pwo").site_moments) == 1
