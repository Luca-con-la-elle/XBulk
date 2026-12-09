"""Tests of XBulk/config.py: good inputs are read, bad ones are refused."""

import copy
from pathlib import Path

import pytest
import yaml

from XBulk.config import ConfigError, LATTICE_PARAMETERS, load_config

# A small valid input. Each test changes a copy of it.
BASE = {
    "structure": {"bravais": "fcc", "a": 4.08, "positions_crystal": [["Au", 0, 0, 0]]},
    "pseudo_dir": ".",
    "pseudos": {"Au": "Au.upf"},
    "convergence": {"ecutwfc": {"start": 50, "step": 10, "nstep": 5},
                    "kpoints": {"start": [12, 12, 6], "step": 1, "nstep": 15}},
    "cluster": {"ntasks": 4},
}


# A fixture prepares something for the tests that name it as an argument. This one
# gives a function that writes a YAML file and calls load_config on it.
# tmp_path is a temporary folder made by pytest.
@pytest.fixture
def load(tmp_path):
    # change: function that edits the input; kind: pseudopotential type in the
    # fake file; relativistic: "scalar" or "full" (spin-orbit) in the fake file.
    # "full" by default, because the default spin (noncollinear) needs it
    def run(change=lambda d: None, kind="NC", relativistic="full"):
        (tmp_path / "Au.upf").write_text(
            f'<PP_HEADER pseudo_type="{kind}" relativistic="{relativistic}"/>')
        data = copy.deepcopy(BASE)
        change(data)
        (tmp_path / "in.yaml").write_text(yaml.safe_dump(data))
        return load_config(tmp_path / "in.yaml")
    return run


# Sweeps contain nstep + 1 points, and missing options get their default
def test_sweeps_and_defaults(load):
    c = load()
    assert c.ecutwfc.values == [50, 60, 70, 80, 90, 100]
    assert len(c.kpoints.grids) == 16
    assert c.kpoints.grids[-1] == (27, 27, 21)
    assert c.dual == 4
    assert c.initial_relax is False and c.initial_vc_relax is False and c.max_extra == 10
    assert (c.energy_tol, c.pressure_tol) == (1.0, 0.5)
    assert c.prefix == "in"                       # the YAML file is in.yaml
    assert c.spin == "noncollinear" and c.starting_magnetization == {}
    assert c.structure.units == "crystal"


# Atoms in Angstrom: kept as written, converted later by structure.build_atoms
def test_positions_angstrom(load):
    def change(d):
        d["structure"]["positions_angstrom"] = d["structure"].pop("positions_crystal")
    c = load(change)
    assert c.structure.units == "angstrom"
    assert c.structure.positions == (("Au", (0.0, 0.0, 0.0)),)


# relax and vc-relax can both be asked
def test_both_relaxations(load):
    c = load(lambda d: d.update(initial_relax=True, initial_vc_relax=True))
    assert c.initial_relax and c.initial_vc_relax


def test_prefix(load):
    assert load(lambda d: d.update(prefix="Au_bulk-1.0")).prefix == "Au_bulk-1.0"


# The three spin choices; noncollinear (the default) needs a fully relativistic
# pseudopotential, so with a scalar one the user must choose none or collinear
def test_spin(load):
    assert load(lambda d: d.update(spin="collinear", starting_magnetization={"Au": 0.1})).spin \
        == "collinear"
    assert load(lambda d: d.update(spin="none"), relativistic="scalar").spin == "none"
    assert load(lambda d: d.update(spin="noncollinear")).spin == "noncollinear"
    with pytest.raises(ConfigError, match="fully relativistic"):
        load(lambda d: d.update(spin="noncollinear"), relativistic="scalar")
    with pytest.raises(ConfigError, match="the default"):
        load(relativistic="scalar")                 # spin not given


# The k-point step is added to all three numbers; grid(i) goes past nstep
def test_kpoint_step(load):
    c = load(lambda d: d["convergence"]["kpoints"].update(step=2))
    assert c.kpoints.grids[1] == (14, 14, 8)
    assert c.kpoints.grids[-1] == (42, 42, 36)
    assert c.kpoints.grid(16) == (44, 44, 38)


# dual is read from the pseudopotential, unless the user gives it
def test_dual(load):
    assert load(kind="PAW").dual == 8
    assert load(lambda d: d.update(dual=10)).dual == 10


# parametrize repeats the test once per lattice name
@pytest.mark.parametrize("name", LATTICE_PARAMETERS)
def test_all_lattices_accepted(load, name):
    params = {k: (80 if k in ("alpha", "beta", "gamma") else 3) for k in LATTICE_PARAMETERS[name]}
    c = load(lambda d: d.update(structure={
        "bravais": name, **params, "positions_crystal": [["Au", 0, 0, 0]]}))
    assert c.structure.parameters == params


# YAML reads "1e-10" as text: it must become a number
def test_numbers_written_as_1e10(load):
    c = load(lambda d: d.update(qe_overrides={"electrons": {"conv_thr": "1e-10"}}))
    assert c.qe_overrides["electrons"]["conv_thr"] == 1e-10


# Wrong inputs: (change to the valid input, piece of the expected message)
BAD = [
    (lambda d: d["structure"].pop("a"), "missing a"),
    (lambda d: d["structure"].update(c=5), "not allowed: c"),
    (lambda d: d["structure"].update(a=-1), "out of range"),
    (lambda d: d["structure"].update(a=float("nan")), "finite"),
    (lambda d: d["structure"].update(bravais="cF"), "unknown bravais"),
    (lambda d: d["structure"].update(cell_vectors=[[1, 0, 0]] * 3), "either"),
    (lambda d: d["structure"].update(positions_crystal=[["Zz", 0, 0, 0]]), "unknown element"),
    (lambda d: d["pseudos"].pop("Au"), "missing Au"),
    (lambda d: d["pseudos"].update(Au="no.upf"), "not found"),
    (lambda d: d["convergence"]["kpoints"].update(start=[12, 12]), "list of 3"),
    (lambda d: d["convergence"]["kpoints"].update(start=[12, 12, 0]), "at least 1"),
    (lambda d: d["convergence"]["kpoints"].update(start=[12, 12, 6.5]), "integer"),
    (lambda d: d["convergence"]["kpoints"].update(nstep=True), "integer"),
    (lambda d: d["convergence"]["kpoints"].update(step=0), "at least 1"),
    (lambda d: d["convergence"]["kpoints"].pop("step"), "missing step"),
    (lambda d: d.update(typo=1), "unknown"),
    (lambda d: d.update(initial_relax="yes"), "true or false"),
    (lambda d: d.update(cluster=None), "cluster"),
    (lambda d: d.update(starting_magnetization={"Au": 2}), "out of range"),
    (lambda d: d.update(starting_magnetization={"Fe": 0.1}), "Fe"),
    # magnetization with spin none, and collinear spin without magnetization
    (lambda d: d.update(spin="none", starting_magnetization={"Au": 0.1}), "needs spin"),
    (lambda d: d.update(spin="collinear"), "spin collinear"),
    (lambda d: d.update(spin="yes"), "choose one of"),
    # the spin keys belong to the "spin" option
    (lambda d: d.update(qe_overrides={"system": {"nspin": 2}}), "XBulk sets"),
    (lambda d: d.update(qe_overrides={"system": {"noncolin": True}}), "XBulk sets"),
    (lambda d: d.update(prefix="Au bulk"), "prefix"),
    (lambda d: d["structure"].update(positions_angstrom=[["Au", 0, 0, 0]]), "one of them"),
    (lambda d: d["structure"].pop("positions_crystal"), "one of them"),
    (lambda d: d.update(qe_overrides={"system": {"ecutwfc": 2}}), "XBulk sets"),
    (lambda d: d.update(qe_overrides={"cell": {"cell_dofree": "all"}}), "XBulk sets"),
    # entries pw.x does not accept (pw_keys.check_entry): typo, wrong namelist,
    # wrong type, value not in the list
    (lambda d: d.update(qe_overrides={"system": {"degaus": 0.01}}), "did you mean degauss"),
    (lambda d: d.update(qe_overrides={"system": {"nstep": 100}}), "belongs to the control"),
    (lambda d: d.update(qe_overrides={"control": {"tprnfor": "yes please"}}), "true or false"),
    (lambda d: d.update(qe_overrides={"system": {"smearing": "gaus"}}), "not allowed"),
    (lambda d: d.update(qe_overrides={"system": {"degauss": -0.01}}), "must be >= 0"),
    # relations (pw_keys.check_settings through qe_input.check_config): damp is
    # fine for relax, but in the vc-relax inputs XBulk's cell_dynamics is bfgs
    (lambda d: d.update(qe_overrides={"ions": {"ion_dynamics": "damp"}}),
     "vc-relax inputs: with cell_dynamics = 'bfgs'"),
    (lambda d: d.update(qe_overrides={"system": {"degauss": 0}}), "smearing needs"),
    (lambda d: d.update(qe_overrides={"control": {"tstress": False}}), "tstress must stay true"),
]


# pytest.raises: the test passes only if this error appears
@pytest.mark.parametrize("change, message", BAD)
def test_mistakes(load, change, message):
    with pytest.raises(ConfigError, match=message):
        load(change)


# Empty entries count as not given: optional ones get the default
def test_empty_entries_are_defaults(load):
    c = load(lambda d: d.update(spin=None, prefix=None, eos={"n_points": None},
                                qe_overrides={"system": None, "control": {"disk_io": None}}))
    assert c.spin == "noncollinear" and c.prefix == "in" and c.eos_points == 9
    assert c.qe_overrides == {"control": {}}


# The volumes of the E(V) sweep: equally spaced, 1 in the middle
def test_volume_factors(load):
    c = load(lambda d: d.update(eos={"n_points": 5, "volume_range": 0.04}))
    assert c.volume_factors == pytest.approx([0.96, 0.98, 1.0, 1.02, 1.04])


# The template, as it is, must give a clear error; filled in, it must work
TEMPLATE = Path(__file__).parents[1] / "examples" / "input_template.yaml"


def test_template(tmp_path):
    copy_ = tmp_path / "mine.yaml"
    copy_.write_text(TEMPLATE.read_text())
    with pytest.raises(ConfigError, match="missing pseudo_dir, pseudos"):
        load_config(copy_)

    (tmp_path / "Au.upf").write_text('<PP_HEADER pseudo_type="NC" relativistic="full"/>')
    data = yaml.safe_load(TEMPLATE.read_text())
    data["structure"].update(bravais="hex", a=2.9, c=4.7, positions_crystal=[["Au", 0, 0, 0]])
    data.update(pseudo_dir=".", pseudos={"Au": "Au.upf"})
    data["convergence"]["ecutwfc"].update(start=40, step=10, nstep=3)
    data["convergence"]["kpoints"].update(start=[8, 8, 6], step=1, nstep=3)
    copy_.write_text(yaml.safe_dump(data))
    c = load_config(copy_)
    assert c.prefix == "mine" and c.structure.parameters == {"a": 2.9, "c": 4.7}
    assert c.cluster == {} and c.qe_overrides == {} and c.max_extra == 10
