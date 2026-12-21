"""Tests of XBulk/lattice.py and XBulk/qe_input.py."""

import re
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from XBulk.config import (THRESHOLDS, Config, ConfigError, CutoffSweep, KpointSweep,
                          LATTICE_PARAMETERS, Structure)
from XBulk.lattice import parameters_from_vectors, primitive_vectors, volume
from XBulk.qe_input import calculation_name, pw_input


# A Config made by hand, without reading any file. Keywords make clear which
# field is which; only the fields used by qe_input matter here.
def make_config(positions, magnetization, structure=None, spin="collinear", prefix="t",
                cluster="#!/bin/bash\n#SBATCH --time=02:00:00\npw.x\n", angles=None):
    structure = structure or Structure("hex", {"a": 3.0, "c": 5.0}, None, positions)
    return Config(
        structure=structure, prefix=prefix, spin=spin, pseudo_dir=Path("/pp"),
        pseudos={"Ni": "Ni.upf", "Au": "Au.upf", "Cr": "Cr.upf"}, dual=4.0,
        starting_magnetization=magnetization, mode="scf", ecutwfc=CutoffSweep(50, 10, 1),
        kpoints=KpointSweep((8, 8, 4), 1, 1), energy_tol=1.0, volume_tol=None, max_extra=10,
        max_restarts=20,
        eos_points=9, volume_range=0.05, thresholds=THRESHOLDS, qe={},
        cluster=cluster, run_dir=Path("/runs"), outdir=Path("/scratch"),
        atom_moment={"Ni": 2, "Au": 1, "Cr": 6}, atom_distance=12.0,
        magnetization_angles=angles or {})


# ------------------------------------------------------------------ lattice.py

# The volume of the vectors must match the analytic formula of each lattice
@pytest.mark.parametrize("name, p, expected", [
    ("sc", {"a": 2}, 8), ("bcc", {"a": 2}, 4), ("fcc", {"a": 2}, 2),
    ("tet", {"a": 2, "c": 3}, 12), ("bct", {"a": 2, "c": 3}, 6),
    ("ortho", {"a": 2, "b": 3, "c": 4}, 24), ("ortho_c", {"a": 2, "b": 3, "c": 4}, 12),
    ("ortho_bc", {"a": 2, "b": 3, "c": 4}, 12), ("ortho_fc", {"a": 2, "b": 3, "c": 4}, 6),
    ("hex", {"a": 2, "c": 3}, 12 * np.sqrt(3) / 2),
    ("rhombo", {"a": 2, "alpha": 60}, 8 * np.sqrt(0.5)),
    ("mono", {"a": 2, "b": 3, "c": 4, "beta": 110}, 24 * np.sin(np.radians(110))),
    ("mono_c", {"a": 2, "b": 3, "c": 4, "beta": 110}, 12 * np.sin(np.radians(110))),
    ("tric", {"a": 2, "b": 3, "c": 4, "alpha": 90, "beta": 90, "gamma": 60},
     24 * np.sin(np.radians(60))),
])
def test_volumes(name, p, expected):
    assert volume(primitive_vectors(name, p)) == pytest.approx(expected)


# parameters_from_vectors must undo primitive_vectors, for every lattice, even
# after a rotation (pw.x could print the cell in another orientation)
@pytest.mark.parametrize("name", LATTICE_PARAMETERS)
def test_parameters_from_vectors(name):
    values = {"a": 3.1, "b": 4.2, "c": 5.3, "alpha": 75.0, "beta": 100.0, "gamma": 82.0}
    p = {key: values[key] for key in LATTICE_PARAMETERS[name]}
    angle = np.radians(30)
    rotation = np.array([[np.cos(angle), -np.sin(angle), 0],
                         [np.sin(angle), np.cos(angle), 0], [0, 0, 1]])
    vectors = primitive_vectors(name, p) @ rotation
    assert parameters_from_vectors(name, vectors) == pytest.approx(p)


def test_parameters_from_wrong_vectors():
    """A cell that is not hexagonal (a != b) must be refused."""
    vectors = primitive_vectors("hex", {"a": 3, "c": 5}) * [[1.0], [1.01], [1.0]]
    with pytest.raises(ValueError, match="not a hex"):
        parameters_from_vectors("hex", vectors)


# ---------------------------------------------------------------- qe_input.py

# ASE would write 0.0: our values must be there, each on the right element
def test_magnetization_follows_species_order():
    positions = (("Ni", (0, 0, 0)), ("Au", (1 / 3, 2 / 3, 0.5)))
    text = pw_input(make_config(positions, {"Au": -0.2, "Ni": 0.6}), 50, (8, 8, 4))
    species = text.split("ATOMIC_SPECIES\n")[1].splitlines()[:2]
    for i, row in enumerate(species, 1):
        value = {"Ni": 0.6, "Au": -0.2}[row.split()[0]]
        assert f"starting_magnetization({i}) = {value}" in text
    assert text.count("starting_magnetization") == 2


# Tags (user, 2026-12-18): bcc Cr antiferromagnetic, written as sc with Cr1 / Cr2
AFM = Structure("sc", {"a": 2.88}, None, (("Cr1", (0, 0, 0)), ("Cr2", (0.5, 0.5, 0.5))))


def test_tags_are_species():
    """One pw.x species per tag (order of first appearance), with the mass and
    pseudopotential of its element; the positions carry the tags; the starting
    magnetization of each tag at its index."""
    text = pw_input(make_config(None, {"Cr1": 0.5, "Cr2": -0.5}, structure=AFM), 50, (8, 8, 8))
    assert re.search(r"ntyp\s*=\s*2", text)
    species = text.split("ATOMIC_SPECIES\n")[1].split("\n\n")[0].splitlines()
    assert [row.split()[0] for row in species] == ["Cr1", "Cr2"]
    assert all(row.split()[2] == "Cr.upf" and float(row.split()[1]) == pytest.approx(51.9961)
               for row in species)
    positions = text.split("ATOMIC_POSITIONS crystal\n")[1].splitlines()[:2]
    assert [row.split()[0] for row in positions] == ["Cr1", "Cr2"]
    assert [float(x) for x in positions[1].split()[1:]] == pytest.approx([0.5, 0.5, 0.5])
    assert "starting_magnetization(1) = 0.5" in text
    assert "starting_magnetization(2) = -0.5" in text


def test_element_value_applies_to_its_tags():
    """{Cr: 0.3} gives every Cr tag 0.3; a tag's own value wins."""
    text = pw_input(make_config(None, {"Cr": 0.3, "Cr2": -0.4}, structure=AFM), 50, (8, 8, 8))
    assert "starting_magnetization(1) = 0.3" in text
    assert "starting_magnetization(2) = -0.4" in text


def test_angles_only_noncollinear():
    """magnetization_angles -> angle1(i), angle2(i) of each tag, only with spin
    noncollinear (pw.x reads them only with noncolin)."""
    angles = {"Cr1": (90, 0), "Cr2": (90, 180)}
    text = pw_input(make_config(None, {"Cr": 0.5}, structure=AFM, spin="noncollinear",
                                angles=angles), 50, (8, 8, 8))
    for line in ("angle1(1) = 90", "angle2(1) = 0", "angle1(2) = 90", "angle2(2) = 180"):
        assert line in text
    collinear = pw_input(make_config(None, {"Cr": 0.5}, structure=AFM, angles=angles),
                         50, (8, 8, 8))
    assert "angle1" not in collinear


def test_without_tags_the_input_is_ase_s():
    """Elements only: the same species and positions as ASE writes them."""
    positions = (("Ni", (0, 0, 0)), ("Au", (1 / 3, 2 / 3, 0.5)))
    text = pw_input(make_config(positions, {}), 50, (8, 8, 4))
    species = text.split("ATOMIC_SPECIES\n")[1].split("\n\n")[0].splitlines()
    assert [row.split()[0] for row in species] == ["Ni", "Au"]
    rows = text.split("ATOMIC_POSITIONS crystal\n")[1].splitlines()[:2]
    assert [row.split()[0] for row in rows] == ["Ni", "Au"]


# Grid, units and ecutrho = dual * ecutwfc (4 * 50)
def test_cards():
    text = pw_input(make_config((("Ni", (0, 0, 0)),), {"Ni": 0.5}), 50, (8, 8, 4))
    assert "8 8 4  0 0 0" in text
    assert "ATOMIC_POSITIONS crystal" in text and "CELL_PARAMETERS angstrom" in text
    assert "ecutrho          = 200.0" in text
    # ASE's empty &FCP and &RISM are removed (qe_input._drop_unused_namelists:
    # unknown to pw.x before 7.1); the namelists XBulk uses stay
    assert "&FCP" not in text and "&RISM" not in text
    assert all(f"&{n}" in text for n in ("CONTROL", "SYSTEM", "ELECTRONS"))


def test_drop_unused_namelists():
    """Only the EMPTY &FCP / &RISM go; a namelist with content is kept."""
    from XBulk.qe_input import _drop_unused_namelists
    text = "&ELECTRONS\n/\n&FCP\n/\n&RISM\n   nsolv = 1\n/\nATOMIC_SPECIES\n"
    assert _drop_unused_namelists(text) == "&ELECTRONS\n/\n&RISM\n   nsolv = 1\n/\nATOMIC_SPECIES\n"


# pw_input must refuse a grid that breaks the symmetry (kpoints.check_grid)
def test_bad_grid_is_refused():
    with pytest.raises(ConfigError, match="linked by symmetry"):
        pw_input(make_config((("Ni", (0, 0, 0)),), {"Ni": 0.5}), 50, (8, 4, 8))


def namelist(text, name):
    """Return the lines of one namelist (&NAME ... /) of the input text."""
    return text.split(f"&{name}\n")[1].split("\n/")[0]


def positions(text):
    """Return the ATOMIC_POSITIONS lines."""
    return text.split("ATOMIC_POSITIONS crystal\n")[1].strip().splitlines()


HCP = (("Ni", (1 / 3, 2 / 3, 0.25)), ("Ni", (2 / 3, 1 / 3, 0.75)))


# The three spin choices of config.SPIN, in &SYSTEM
@pytest.mark.parametrize("spin, present, absent", [
    ("none", [], ["nspin", "noncolin", "lspinorb"]),
    ("collinear", ["nspin            = 2"], ["noncolin", "lspinorb"]),
    ("noncollinear", ["noncolin         = .true.", "lspinorb         = .true."], ["nspin"]),
])
def test_spin(spin, present, absent):
    magnetization = {} if spin == "none" else {"Ni": 0.5}
    system = namelist(pw_input(make_config(HCP, magnetization, spin=spin), 50, (8, 8, 4)),
                      "SYSTEM")
    assert all(line in system for line in present)
    assert not any(key in system for key in absent)


# XBulk's kinds -> pw.x calculation and cell_dofree. In every calculation the
# atoms are free: no "0 0 0" after the positions.
@pytest.mark.parametrize("kind, pw, dofree", [
    ("scf", "scf", None), ("relax", "relax", None),
    ("vc-relax", "vc-relax", "all"), ("vc-relax-shape", "vc-relax", "shape")])
def test_calculations(kind, pw, dofree):
    text = pw_input(make_config(HCP, {"Ni": 0.5}), 50, (8, 8, 4), kind)
    assert f"calculation      = '{pw}'" in text
    assert all(len(row.split()) == 4 for row in positions(text))
    cell = namelist(text, "CELL")
    assert (f"cell_dofree      = '{dofree}'" in cell) if dofree else ("cell_dofree" not in cell)


# qe_input.DEFAULTS and config.THRESHOLDS: written in every calculation, scf included
# (max_seconds = 90 % of 2 h, from the job script of make_config). No vdW.
EVERY = {
    "CONTROL": ["restart_mode     = 'from_scratch'", "disk_io          = 'low'",
                "max_seconds      = 6480", "tstress          = .true."],
    "SYSTEM": ["occupations      = 'smearing'", "smearing         = 'gauss'",
               "degauss          = 0.02"],
    "ELECTRONS": ["diagonalization  = 'david'", "electron_maxstep = 500",
                  "mixing_mode      = 'local-TF'", "mixing_beta      = 0.33",
                  "conv_thr         = 1e-08"],
}
# (namelist, line) and the kinds that must have it
ONLY = [
    ("CONTROL", "etot_conv_thr    = 0.0001", ("relax", "vc-relax", "vc-relax-shape")),
    ("CONTROL", "forc_conv_thr    = 0.001", ("relax", "vc-relax", "vc-relax-shape")),
    ("IONS", "ion_dynamics     = 'bfgs'", ("relax", "vc-relax", "vc-relax-shape")),
    ("IONS", "upscale          = 1", ("relax", "vc-relax", "vc-relax-shape")),
    ("CELL", "cell_dynamics    = 'bfgs'", ("vc-relax", "vc-relax-shape")),
    ("CELL", "press_conv_thr   = 0.5", ("vc-relax", "vc-relax-shape")),
]


@pytest.mark.parametrize("kind", ["scf", "relax", "vc-relax", "vc-relax-shape"])
def test_default_settings(kind):
    text = pw_input(make_config(HCP, {"Ni": 0.5}), 50, (8, 8, 4), kind)
    for name, lines in EVERY.items():
        assert all(line in namelist(text, name) for line in lines), name
    # present only in the kinds listed, absent (also the key) in the others
    for name, line, kinds in ONLY:
        key = line.split()[0]
        if kind in kinds:
            assert line in namelist(text, name)
        else:
            assert key not in text
    assert "vdw_corr" not in text and "tefield" not in text


# The "qe" section wins over the defaults, "thresholds" over both; values are
# not checked (an unknown key goes to pw.x as it is)
def test_qe_and_thresholds_win_over_defaults():
    config = replace(make_config(HCP, {"Ni": 0.5}), qe={
        "control": {"disk_io": "nowf", "forc_conv_thr": 1e-4},
        "system": {"smearing": "mv", "vdw_corr": "dft-d3", "not_a_key": 3},
        "cell": {"press_conv_thr": 0.1}},
        thresholds={**THRESHOLDS, "vc_relax": {"press_conv_thr": 0.2}})
    text = pw_input(config, 50, (8, 8, 4), "vc-relax")
    assert "disk_io          = 'nowf'" in text
    assert "forc_conv_thr    = 0.001" in text          # thresholds.relax wins over qe
    assert "smearing         = 'mv'" in text and "vdw_corr         = 'dft-d3'" in text
    assert "not_a_key        = 3" in text
    assert "press_conv_thr   = 0.2" in text
    assert "cell_dynamics    = 'bfgs'" in text          # not overridden: still there


# &IONS / &CELL values of the user are not written in an scf
def test_ions_and_cell_only_where_read():
    config = replace(make_config(HCP, {"Ni": 0.5}), qe={"ions": {"ion_dynamics": "damp"}})
    assert "ion_dynamics" not in pw_input(config, 50, (8, 8, 4), "scf")
    assert "ion_dynamics     = 'damp'" in pw_input(config, 50, (8, 8, 4), "relax")


def test_volume_factor_in_input():
    def cell_volume(text):
        rows = text.split("CELL_PARAMETERS angstrom\n")[1].splitlines()[:3]
        return abs(np.linalg.det([[float(x) for x in row.split()] for row in rows]))
    config = make_config(HCP, {"Ni": 0.5})
    ratio = (cell_volume(pw_input(config, 50, (8, 8, 4), volume_factor=0.95))
             / cell_volume(pw_input(config, 50, (8, 8, 4))))
    assert ratio == pytest.approx(0.95)


def test_unknown_calculation():
    with pytest.raises(ValueError, match="calculation"):
        pw_input(make_config(HCP, {"Ni": 0.5}), 50, (8, 8, 4), "md")


# ------------------------------------------------------------ calculation names

def test_names_with_lattice_parameters():
    fcc = Structure("fcc", {"a": 4.08}, None, (("Au", (0, 0, 0)),))
    config = make_config(None, {}, fcc, spin="none", prefix="Au")
    assert calculation_name(config, "scf", 100, (16, 16, 16)) == "Au_ecut_100_a_4.0800_k_16_16_16"
    assert calculation_name(config, "relax", 62.5, (8, 8, 8)) == "Au_ecut_62.5_a_4.0800_k_8_8_8_relax"
    # the two vc-relax kinds must have different names
    assert calculation_name(config, "vc-relax", 100, (8, 8, 8)).endswith("_vc-relax")
    assert calculation_name(config, "vc-relax-shape", 100, (8, 8, 8)).endswith("_vc-relax-shape")
    # 8 % more volume: a grows by 1.08^(1/3) = 1.02598...
    assert "_a_4.1860_" in calculation_name(config, "scf", 100, (16, 16, 16), 1.08)
    # angles are part of the name and do not scale
    tric = Structure("tric", {"a": 3, "b": 4, "c": 5, "alpha": 80, "beta": 85, "gamma": 95},
                     None, (("Au", (0, 0, 0)),))
    assert "a_3.0000_b_4.0000_c_5.0000_alpha_80.000_beta_85.000_gamma_95.000" in \
        calculation_name(make_config(None, {}, tric, spin="none"), "scf", 50, (4, 5, 6))


def test_names_with_cell_vectors():
    """Same volume, different shape: the names must differ (the hash part)."""
    def name(vectors):
        structure = Structure(None, {}, vectors, (("Au", (0, 0, 0)),))
        return calculation_name(make_config(None, {}, structure, spin="none"), "scf",
                                50, (4, 4, 4))
    first = name(((2, 0, 0), (0, 2, 0), (0, 0, 2)))
    second = name(((1, 0, 0), (0, 2, 0), (0, 0, 4)))
    assert first.startswith("t_ecut_50_V_8.0000_cell_") and second.startswith("t_ecut_50_V_8.0000_cell_")
    assert first != second


def test_prefix_in_input_is_the_name():
    config = make_config(HCP, {"Ni": 0.5})
    text = pw_input(config, 50, (8, 8, 4), "relax")
    assert f"prefix           = '{calculation_name(config, 'relax', 50, (8, 8, 4))}'" in text


# ---------------------------------------------------- max_seconds from the time

# max_seconds = 90 % of the time of the job script (config.walltime_seconds),
# also for jobs shorter than 15 min (the old "time - 900 s" was negative there)
@pytest.mark.parametrize("line, seconds", [
    ("#SBATCH --time=02:00:00", 6480), ("#SBATCH --time 1-00:00:00", 77760),
    ("#SBATCH -t 90", 4860), ('#SBATCH --time="06:00:00"', 19440),
    ("#SBATCH --time=00:10:00", 540), ("#SBATCH -t 1", 54)])
def test_max_seconds_from_time(line, seconds):
    config = make_config(HCP, {"Ni": 0.5}, cluster=f"#!/bin/bash\n{line}\npw.x\n")
    for kind in ("scf", "vc-relax"):
        assert f"max_seconds      = {seconds}\n" in pw_input(config, 50, (8, 8, 4), kind)


def test_max_seconds_of_the_user_wins():
    config = replace(make_config(HCP, {"Ni": 0.5}), qe={"control": {"max_seconds": 3000}})
    assert "max_seconds      = 3000\n" in pw_input(config, 50, (8, 8, 4))


def test_max_seconds_without_time():
    """No #SBATCH --time: pw.x's own default (no max_seconds in the input)."""
    text = pw_input(make_config(HCP, {"Ni": 0.5}, cluster="#!/bin/bash\npw.x\n"), 50, (8, 8, 4))
    assert "max_seconds" not in text
