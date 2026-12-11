"""Tests of XBulk/lattice.py and XBulk/qe_input.py."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from XBulk.config import (Cluster, Config, ConfigError, CutoffSweep, KpointSweep, LATTICE_PARAMETERS,
                          Structure)
from XBulk.lattice import parameters_from_vectors, primitive_vectors, volume
from XBulk.pw_keys import check_entry
from XBulk.qe_input import DEFAULTS, RELAX_DEFAULTS, calculation_name, pw_input


# A Config made by hand, without reading any file. Keywords make clear which
# field is which; only the fields used by qe_input matter here.
def make_config(positions, magnetization, structure=None, spin="collinear", prefix="t"):
    structure = structure or Structure("hex", {"a": 3.0, "c": 5.0}, None, positions)
    return Config(
        structure=structure, prefix=prefix, spin=spin, pseudo_dir=Path("/pp"),
        pseudos={"Ni": "Ni.upf", "Au": "Au.upf"}, ecutwfc=CutoffSweep(50, 10, 1),
        kpoints=KpointSweep((8, 8, 4), 1, 1), cluster=Cluster(), dual=4.0, energy_tol=1.0,
        pressure_tol=0.5, eos_points=9, volume_range=0.05, relax=False,
        vc_relax=False, max_extra=10, starting_magnetization=magnetization,
        qe_overrides={})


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


# Grid, units and ecutrho = dual * ecutwfc (4 * 50)
def test_cards():
    text = pw_input(make_config((("Ni", (0, 0, 0)),), {"Ni": 0.5}), 50, (8, 8, 4))
    assert "8 8 4  0 0 0" in text
    assert "ATOMIC_POSITIONS crystal" in text and "CELL_PARAMETERS angstrom" in text
    assert "ecutrho          = 200.0" in text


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


# qe_input.DEFAULTS: written in every calculation, scf included
EVERY = {
    "CONTROL": ["restart_mode     = 'from_scratch'", "disk_io          = 'low'",
                "max_seconds      = 6300"],
    "SYSTEM": ["occupations      = 'smearing'", "smearing         = 'gauss'",
               "vdw_corr         = 'dft-d3'", "dftd3_version    = 4",
               "dftd3_threebody  = .true."],
    "ELECTRONS": ["diagonalization  = 'david'", "electron_maxstep = 200",
                  "mixing_mode      = 'local-TF'", "mixing_beta      = 0.33"],
}
# qe_input.RELAX_DEFAULTS: (namelist, line) and the kinds that must have it
ONLY = [
    ("CONTROL", "nstep            = 200", ("relax", "vc-relax", "vc-relax-shape")),
    ("CONTROL", "etot_conv_thr    = 0.0001", ("relax", "vc-relax", "vc-relax-shape")),
    ("CONTROL", "forc_conv_thr    = 0.001", ("relax", "vc-relax", "vc-relax-shape")),
    ("IONS", "ion_dynamics     = 'bfgs'", ("relax", "vc-relax", "vc-relax-shape")),
    ("CELL", "cell_dynamics    = 'bfgs'", ("vc-relax", "vc-relax-shape")),
    ("CELL", "press_conv_thr   = 0.5", ("vc-relax", "vc-relax-shape")),
]


@pytest.mark.parametrize("kind", ["scf", "relax", "vc-relax", "vc-relax-shape"])
def test_default_settings(kind):
    text = pw_input(make_config(HCP, {"Ni": 0.5}), 50, (8, 8, 4), kind)
    for name, lines in EVERY.items():
        assert all(line in namelist(text, name) for line in lines)
    # present only in the kinds listed, absent (also the key) in the others
    for name, line, kinds in ONLY:
        key = line.split()[0]
        if kind in kinds:
            assert line in namelist(text, name)
        else:
            assert key not in text


# XBulk's own defaults must pass the same check as the user's overrides
def test_defaults_are_pw_keys():
    tables = [DEFAULTS] + list(RELAX_DEFAULTS.values())
    for table in tables:
        for name, values in table.items():
            assert all(check_entry(name, key, value) is None
                       for key, value in values.items()), (name, values)


# A Config made by hand skips load_config: pw_input itself must refuse settings
# that break a relation, and only in the calculations where they are broken
def test_relations_checked_when_writing():
    config = replace(make_config(HCP, {"Ni": 0.5}), qe_overrides={"ions": {"ion_dynamics": "damp"}})
    assert "ion_dynamics     = 'damp'" in pw_input(config, 50, (8, 8, 4), "relax")
    with pytest.raises(ConfigError, match="vc-relax inputs"):
        pw_input(config, 50, (8, 8, 4), "vc-relax")


# The user's qe_overrides win over both DEFAULTS and RELAX_DEFAULTS
def test_overrides_win_over_defaults():
    config = replace(make_config(HCP, {"Ni": 0.5}), qe_overrides={
        "control": {"disk_io": "nowf", "forc_conv_thr": 1e-4},
        "system": {"smearing": "mv", "vdw_corr": "none"},
        "cell": {"press_conv_thr": 0.1}})
    text = pw_input(config, 50, (8, 8, 4), "vc-relax")
    assert "disk_io          = 'nowf'" in text and "forc_conv_thr    = 0.0001" in text
    assert "smearing         = 'mv'" in text and "vdw_corr         = 'none'" in text
    assert "press_conv_thr   = 0.1" in text
    assert "cell_dynamics    = 'bfgs'" in text          # not overridden: still there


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

# Each kind gets time - 900 s (qe_input.MAX_SECONDS_MARGIN) of its own jobs:
# cluster.sbatch, or cluster.sbatch_by_kind for that kind
TIMES = Cluster(sbatch={"time": "02:00:00"},
                by_kind={"vc-relax": {"time": "06:00:00"}, "relax": {"time": "1-00:00:00"}})


@pytest.mark.parametrize("kind, seconds", [
    ("scf", 6300), ("vc-relax-shape", 6300), ("vc-relax", 20700), ("relax", 85500)])
def test_max_seconds_from_time(kind, seconds):
    config = replace(make_config(HCP, {"Ni": 0.5}), cluster=TIMES)
    assert f"max_seconds      = {seconds}\n" in pw_input(config, 50, (8, 8, 4), kind)


def test_max_seconds_of_the_user_wins():
    config = replace(make_config(HCP, {"Ni": 0.5}), cluster=TIMES,
                     qe_overrides={"control": {"max_seconds": 3000}})
    for kind in ("scf", "vc-relax"):
        assert "max_seconds      = 3000\n" in pw_input(config, 50, (8, 8, 4), kind)


def test_max_seconds_without_time():
    """No time limit (e.g. write_test_input.py on a YAML without cluster):
    the 6300 s of DEFAULTS."""
    assert DEFAULTS["control"]["max_seconds"] == 6300
    assert "max_seconds      = 6300\n" in pw_input(make_config(HCP, {"Ni": 0.5}), 50,
                                                     (8, 8, 4), "relax")
