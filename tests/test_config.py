"""Tests of XBulk/config.py: what load_config reads, the few things it
checks (what is needed, the k-point grids), the defaults, and that
input_template.yaml and the examples are read as intended."""

from pathlib import Path

import pytest
import yaml

from XBulk.config import (ATOM_ELECTRONS, MAX_SECONDS_FRACTION, MODES, THRESHOLDS, ConfigError, load_config,
                          walltime_seconds)
from XBulk.qe_input import CALCULATIONS, DEFAULTS

ROOT = Path(__file__).parents[1]

# A complete, small input; each test changes what it needs
BASE = {
    "structure": {"bravais": "fcc", "a": 4.08, "positions_crystal": [["Au", 0, 0, 0]]},
    "pseudo_dir": ".", "pseudos": {"Au": "Au.upf"}, "dual": 4, "spin": "none", "mode": "scf",
    "convergence": {"ecutwfc": {"start": 50, "step": 10, "nstep": 3},
                    "kpoints": {"start": [4, 4, 4], "step": 2, "nstep": 3}},
    "isolated_atoms": {"tot_magnetization": {"Au": 1}, "image_distance": 12},
    "cluster": "#!/bin/bash\n#SBATCH --time=01:00:00\npw.x -in $XBULK_NAME.pwi > $XBULK_NAME.pwo\n",
    "outdir": "scratch",
}


@pytest.fixture
def write(tmp_path):
    """write(data, name) -> path of a YAML in tmp_path, next to a fake Au.upf
    (load_config only checks that the file exists)."""
    (tmp_path / "Au.upf").write_text("fake")

    def _write(data, name="Au.yaml"):
        path = tmp_path / name
        path.write_text(yaml.safe_dump(data))
        return path
    return _write


def test_base_input_and_defaults(write):
    config = load_config(write(BASE))
    assert config.prefix == "Au"                         # file name
    assert config.elements == ("Au",)
    assert config.ecutwfc.values == [50, 60, 70, 80]
    assert config.kpoints.grids[-1] == (10, 10, 10)
    assert (config.energy_tol, config.volume_tol, config.max_extra) == (1.0, None, 3)
    assert config.max_restarts == 10                     # user, 2026-12-17 (was 20)
    assert config.atom_moment == {"Au": 1} and config.atom_distance == 12
    assert config.atom_electrons == ATOM_ELECTRONS        # isolated_atoms.electrons not given
    assert (config.eos_points, config.volume_range) == (9, 0.05)
    assert config.thresholds == THRESHOLDS
    assert config.qe == {} and config.starting_magnetization == {}
    assert config.run_folder == write(BASE).parent / "Au"
    assert config.max_seconds == int(3600 * MAX_SECONDS_FRACTION)
    assert config.volume_factors[4] == pytest.approx(1.0)
    assert config.volume_factors[0] == pytest.approx(0.95)


@pytest.mark.parametrize("missing", ["structure", "pseudos", "dual", "spin", "mode",
                                     "convergence", "isolated_atoms", "outdir", "cluster"])
def test_required_entries(write, missing):
    data = {k: v for k, v in BASE.items() if k != missing}
    with pytest.raises(ConfigError, match=missing):
        load_config(write(data))


@pytest.mark.parametrize("section, entries, missing", [
    ("isolated_atoms", {"image_distance": 12}, "tot_magnetization"),
    ("isolated_atoms", {"tot_magnetization": {"Au": 1}}, "image_distance"),
    ("isolated_atoms", {"tot_magnetization": {"Ag": 1}, "image_distance": 12},
     "tot_magnetization: missing Au"),
])
def test_required_inside_sections(write, section, entries, missing):
    """A tot_magnetization (fixed moment) per element and the image_distance of
    the box (isolated atoms) are required: XBulk does not guess them."""
    with pytest.raises(ConfigError, match=missing):
        load_config(write({**BASE, section: entries}))


def test_empty_entry_counts_as_missing(write):
    with pytest.raises(ConfigError, match="mode"):
        load_config(write({**BASE, "mode": None}))


def test_pseudo_file_must_exist(write):
    with pytest.raises(ConfigError, match="file not found"):
        load_config(write({**BASE, "pseudos": {"Au": "missing.upf"}}))


def test_pseudo_for_every_element(write):
    structure = {**BASE["structure"], "positions_crystal": [["Au", 0, 0, 0], ["Ag", .5, .5, .5]]}
    with pytest.raises(ConfigError, match="Ag"):
        load_config(write({**BASE, "structure": structure}))


@pytest.mark.parametrize("key, value", [("mode", "md"), ("spin", "up")])
def test_mode_and_spin_must_be_known(write, key, value):
    with pytest.raises(ConfigError, match=key):
        load_config(write({**BASE, key: value}))


def test_bravais_needs_its_parameters(write):
    structure = {"bravais": "hex", "a": 3.0, "positions_crystal": [["Au", 0, 0, 0]]}
    with pytest.raises(ConfigError, match="c"):
        load_config(write({**BASE, "structure": structure}))


def test_grid_against_symmetry(write):
    """The only check of values: every grid of the sweep respects the symmetry."""
    convergence = {**BASE["convergence"],
                   "kpoints": {"start": [4, 4, 2], "step": 2, "nstep": 1}}
    with pytest.raises(ConfigError, match="linked by symmetry"):
        load_config(write({**BASE, "convergence": convergence}))


def test_values_are_not_checked(write):
    """A strange value is the user's business: read as it is."""
    config = load_config(write({**BASE, "dual": 0.5, "starting_magnetization": {"Au": 7},
                                "qe": {"system": {"smearing": "nonsense"}}}))
    assert config.dual == 0.5 and config.starting_magnetization == {"Au": 7}
    assert config.qe == {"system": {"smearing": "nonsense"}}


def test_numbers_written_as_text(write):
    """PyYAML reads 1e-9 as text: it must reach pw.x as a number."""
    config = load_config(write({**BASE, "thresholds": {"scf": {"conv_thr": "1e-9"}},
                                "qe": {"electrons": {"mixing_beta": "3d-1"}}}))
    assert config.thresholds["scf"]["conv_thr"] == 1e-9
    assert config.thresholds["relax"] == THRESHOLDS["relax"]       # the rest: defaults
    assert config.qe["electrons"]["mixing_beta"] == 0.3


def test_cell_vectors_and_angstrom(write):
    structure = {"cell_vectors": [[0, 2.04, 2.04], [2.04, 0, 2.04], [2.04, 2.04, 0]],
                 "positions_angstrom": [["Au", 0, 0, 0]]}
    config = load_config(write({**BASE, "structure": structure}))
    assert config.structure.bravais is None and config.structure.units == "angstrom"


@pytest.mark.parametrize("line, seconds", [
    ("#SBATCH --time=02:00:00", 7200), ("#SBATCH --time=30", 1800),
    ("#SBATCH --time=30:15", 1815), ("#SBATCH --time=1-12", 129600),
    ("#SBATCH --time=1-00:30", 88200), ("#SBATCH -t 2-00:00:10", 172810),
    ("#SBATCH --time \"01:00:00\"", 3600), ("# no time", None)])
def test_walltime_seconds(line, seconds):
    assert walltime_seconds(f"#!/bin/bash\n{line}\npw.x\n") == seconds


def test_modes_use_known_calculations():
    for after, point, at_v0 in MODES.values():
        assert set(after) | {point} | set(at_v0) <= set(CALCULATIONS)


# ----------------------------------------------------------- template, examples

def filled_template():
    """input_template.yaml with its empty physics entries filled."""
    data = yaml.safe_load((ROOT / "input_template.yaml").read_text())
    data["structure"].update(bravais="fcc", a=4.08, positions_crystal=[["Au", 0, 0, 0]])
    data.update(pseudo_dir=".", pseudos={"Au": "Au.upf"}, dual=4, spin="none", mode="scf",
                outdir="scratch")
    data["isolated_atoms"]["tot_magnetization"] = {"Au": 1}
    data["isolated_atoms"]["image_distance"] = 12
    return data


def test_template_as_written(write):
    """Empty, the template says what is missing; filled, it is a valid input."""
    empty = yaml.safe_load((ROOT / "input_template.yaml").read_text())
    with pytest.raises(ConfigError, match="pseudo_dir, pseudos, dual, spin, mode, outdir"):
        load_config(write(empty))
    config = load_config(write(filled_template()))
    assert config.max_seconds == int(7200 * MAX_SECONDS_FRACTION)
    assert "$XBULK_NAME.pwi" in config.cluster


def test_atom_electrons(write):
    """isolated_atoms.electrons: the user's keys over config.ATOM_ELECTRONS,
    key names in lower case (as qe), numbers written as text read as numbers."""
    atoms = {**BASE["isolated_atoms"], "electrons": {"Mixing_Beta": 0.1, "conv_thr": "1e-7"}}
    config = load_config(write({**BASE, "isolated_atoms": atoms}))
    assert config.atom_electrons == {"conv_thr": 1e-7, "mixing_beta": 0.1}


def test_short_input_is_the_template(write):
    """input_short.yaml has exactly the entries and values of input_template.yaml
    (only the comments differ): a change to one must be made in the other."""
    short = yaml.safe_load((ROOT / "input_short.yaml").read_text())
    assert short == yaml.safe_load((ROOT / "input_template.yaml").read_text())


def test_template_shows_the_defaults(write):
    """The template's qe and thresholds sections are the defaults of the code
    (qe_input.DEFAULTS, config.THRESHOLDS): an entry deleted by the user keeps
    the value the template showed."""
    config = load_config(write(filled_template()))
    assert config.thresholds == THRESHOLDS
    without_restart = {k: v for k, v in DEFAULTS["control"].items() if k != "restart_mode"}
    assert config.qe["control"] == without_restart
    for namelist in ("system", "electrons", "ions", "cell"):
        assert config.qe[namelist] == DEFAULTS[namelist], namelist
    assert config.atom_electrons == ATOM_ELECTRONS          # isolated_atoms.electrons


@pytest.mark.parametrize("name", ["Au_fcc.yaml", "Au_hex.yaml", "Au_fcc_mlip.yaml"])
def test_examples(write, name):
    data = yaml.safe_load((ROOT / "examples" / name).read_text())
    data["pseudo_dir"] = "."                  # the fake Au.upf of the fixture
    if data.get("engine") == "mlip":
        data["mlip"]["model"] = "emt"         # no model file here
    config = load_config(write(data, name))
    assert config.mode in MODES


def test_template_with_engine_mlip(write):
    """The template with engine mlip and a model: a valid input whose "mlip"
    section shows the defaults (config.MLIP_DEFAULTS), whose job script is
    mlip.cluster (no command: XBulk adds it), and where the entries of pw.x
    left empty do not matter."""
    from XBulk.config import MLIP_DEFAULTS, Mlip
    data = yaml.safe_load((ROOT / "input_template.yaml").read_text())
    data["structure"].update(bravais="fcc", a=4.08, positions_crystal=[["Au", 0, 0, 0]])
    data.update(engine="mlip", mode="vc-relax")
    data["mlip"]["model"] = "emt"
    config = load_config(write(data))
    assert config.mlip == Mlip("emt", **{k: d for k, (d, _) in MLIP_DEFAULTS.items()})
    assert config.launcher == "" and config.outdir is None
    assert config.cluster == data["mlip"]["cluster"] and "XBulk.mlip" not in config.cluster
    assert config.max_seconds == int(1800 * MAX_SECONDS_FRACTION)
    # empty, the mlip section says what is missing
    data["mlip"]["model"] = None
    with pytest.raises(ConfigError, match="mlip: missing model"):
        load_config(write(data))


# ------------------------------------------------------- tags (user, 2026-12-18)

@pytest.mark.parametrize("tag, element", [
    ("Fe", "Fe"), ("Fe1", "Fe"), ("Fe_", "Fe"), ("Cr-a", None),   # Cr-a: 4 characters
    ("C1", "C"), ("Co", "Co"), ("O12", "O"), ("Ni2", "Ni")])
def test_element_of(tag, element):
    from XBulk.config import element_of
    if element is None:
        with pytest.raises(ConfigError, match="at most 3"):
            element_of(tag)
    else:
        assert element_of(tag) == element


@pytest.mark.parametrize("tag", ["Fea", "Xx1", "fe1", "1Fe", "Fe12"])
def test_wrong_tags(tag):
    """A letter right after the symbol (Fea), not an element (Xx), lower case,
    a digit first, more than 3 characters: refused."""
    from XBulk.config import element_of
    with pytest.raises(ConfigError):
        element_of(tag)


def test_tags_in_the_input(write, tmp_path):
    """bcc Cr antiferromagnetic as sc with two tags: elements (keys of pseudos and
    isolated_atoms) vs species (one per tag, in order); per-tag values, angles."""
    (tmp_path / "Cr.upf").write_text("fake")
    data = {**BASE, "structure": {"bravais": "sc", "a": 2.88, "positions_crystal": [
                ["Cr1", 0, 0, 0], ["Cr2", 0.5, 0.5, 0.5]]},
            "pseudos": {"Cr": "Cr.upf"}, "spin": "noncollinear",
            "starting_magnetization": {"Cr1": 0.5, "Cr2": -0.5},
            "magnetization_angles": {"Cr": [90, 0]},
            "isolated_atoms": {"tot_magnetization": {"Cr": 6}, "image_distance": 12}}
    config = load_config(write(data, "Cr.yaml"))
    assert config.elements == ("Cr",) and config.species == ("Cr1", "Cr2")
    assert config.pseudos == {"Cr": "Cr.upf"} and config.atom_moment == {"Cr": 6}
    assert config.magnetization_angles == {"Cr": (90.0, 0.0)}
    from XBulk.config import by_tag
    assert [by_tag(config.starting_magnetization, t) for t in config.species] == [0.5, -0.5]
    assert by_tag(config.magnetization_angles, "Cr2") == (90.0, 0.0)
    # a tag that is not an element + suffix stops the input
    with pytest.raises(ConfigError, match="structure: 'Crx'"):
        load_config(write({**data, "structure": {**data["structure"], "positions_crystal": [
            ["Crx", 0, 0, 0]]}}, "Crx.yaml"))


# ------------------------------------------------------------------ engine mlip
# (user, 2026-12-22): the same run computed by a machine-learning potential.
# Only structure, mode, outdir and the "mlip" section are needed (the isolated
# atom has no box: one atom without a cell); what belongs to pw.x is not required and, if written,
# ignored; the magnetism is ignored.

MLIP_CLUSTER = "#!/bin/bash\n#SBATCH --time=00:30:00\n#SBATCH --gres=gpu:1\nmodule load cuda\n"
MLIP = {
    "engine": "mlip",
    "structure": BASE["structure"], "mode": "vc-relax",
    "mlip": {"model": "emt", "cluster": MLIP_CLUSTER},
    "outdir": "scratch",
}


def test_mlip_minimal_input_and_defaults(write):
    """Nothing of pw.x is needed; the defaults of MLIP_DEFAULTS; cluster = mlip.cluster
    (so max_seconds comes from its --time); no sweeps, no moments."""
    from XBulk.config import MLIP_DEFAULTS, Mlip
    config = load_config(write(MLIP))
    assert config.engine == "mlip"
    assert config.mlip == Mlip("emt", **{k: d for k, (d, _) in MLIP_DEFAULTS.items()})
    assert (config.mlip.dtype, config.mlip.backend, config.mlip.device) == ("float64", "ase", "auto")
    assert (config.mlip.dispersion, config.mlip.optimizer) == (False, "bfgs")
    assert config.cluster == MLIP_CLUSTER
    assert config.max_seconds == int(1800 * MAX_SECONDS_FRACTION)
    assert config.ecutwfc is None and config.kpoints is None
    assert (config.pseudo_dir, config.pseudos, config.dual) == (None, {}, None)
    assert config.spin == "none" and config.atom_moment == {}
    assert config.atom_distance is None and config.thresholds == THRESHOLDS
    assert config.launcher == ""                       # nothing in front of the command
    assert config.outdir == config.source.parent / "scratch"    # given: read
    without = load_config(write({k: v for k, v in MLIP.items() if k != "outdir"}))
    assert without.outdir is None                      # not needed: pw.x's files only


def test_qe_is_the_default_engine(write):
    config = load_config(write(BASE))
    assert config.engine == "qe" and config.mlip is None


def test_mlip_ignores_what_belongs_to_pw_x(write):
    """The same file for both engines: with engine mlip the QE entries stay
    there (even a pseudopotential that does not exist, a k-grid against the
    symmetry, a magnetic start) and are not used."""
    data = {**BASE, **MLIP, "pseudos": {"Au": "missing.upf"}, "spin": "collinear",
            "starting_magnetization": {"Au": 0.5},
            "convergence": {"ecutwfc": {"start": 50, "step": 10, "nstep": 3},
                            "kpoints": {"start": [4, 5, 6], "step": 2, "nstep": 3},
                            "energy_meV_atom": 0.5},
            "isolated_atoms": {"tot_magnetization": {"Au": 1}, "image_distance": 15}}
    config = load_config(write(data))
    assert config.spin == "none" and config.starting_magnetization == {}
    assert config.atom_moment == {} and config.kpoints is None
    assert config.atom_distance is None                # the box of BASE is not used
    assert config.energy_tol == 0.5                    # convergence: the tolerance is still read
    assert config.cluster == MLIP_CLUSTER              # not BASE's pw.x script
    # switching back to qe is one word
    assert load_config(write({**data, "engine": "qe", "pseudos": {"Au": "Au.upf"},
                              "convergence": BASE["convergence"]})).engine == "qe"


@pytest.mark.parametrize("missing", ["structure", "mode", "mlip"])
def test_mlip_required_entries(write, missing):
    data = {k: v for k, v in MLIP.items() if k != missing}
    with pytest.raises(ConfigError, match=missing):
        load_config(write(data))


@pytest.mark.parametrize("section, missing", [("mlip", "model"), ("mlip", "cluster")])
def test_mlip_required_inside_sections(write, section, missing):
    data = {**MLIP, section: {k: v for k, v in MLIP[section].items() if k != missing}}
    with pytest.raises(ConfigError, match=f"{section}: missing {missing}"):
        load_config(write(data))


@pytest.mark.parametrize("key, value", [("engine", "vasp"), ("mlip.backend", "jax"),
                                        ("mlip.dtype", "float16"), ("mlip.device", "gpu"),
                                        ("mlip.optimizer", "lbfgs"), ("mlip.dispersion", "d3")])
def test_mlip_choices_must_be_known(write, key, value):
    """The entries the code branches on (as mode and spin) must be known values."""
    data = {**MLIP, "mlip": dict(MLIP["mlip"])}
    if key == "engine":
        data["engine"] = value
    else:
        data["mlip"][key.split(".")[1]] = value
    with pytest.raises(ConfigError, match=key):
        load_config(write(data))


def test_mlip_given_values(write):
    data = {**MLIP, "mlip": {**MLIP["mlip"], "dtype": "float32", "backend": "torchsim",
                             "device": "cpu", "dispersion": True, "optimizer": "fire"}}
    m = load_config(write(data)).mlip
    assert (m.dtype, m.backend, m.device, m.dispersion, m.optimizer) == \
        ("float32", "torchsim", "cpu", True, "fire")


def test_mlip_model_file_or_name(write, tmp_path, monkeypatch):
    """A path (with "/" or ending in .model) becomes absolute, from the YAML's folder
    or $VARIABLES, and must exist unless check_pseudos=False (XBulk plot); any
    other text is a name for mace_mp, left as it is."""
    (tmp_path / "models").mkdir()
    (tmp_path / "models" / "mpa.model").write_text("fake")
    monkeypatch.setenv("MODELS", str(tmp_path / "models"))
    for given in ("models/mpa.model", "$MODELS/mpa.model"):
        data = {**MLIP, "mlip": {**MLIP["mlip"], "model": given}}
        assert load_config(write(data)).mlip.model == str(tmp_path / "models" / "mpa.model")
    missing = {**MLIP, "mlip": {**MLIP["mlip"], "model": "models/none.model"}}
    with pytest.raises(ConfigError, match="mlip.model: file not found"):
        load_config(write(missing))
    assert load_config(write(missing), check_pseudos=False).mlip.model.endswith("none.model")
    named = {**MLIP, "mlip": {**MLIP["mlip"], "model": "medium-mpa-0"}}
    assert load_config(write(named)).mlip.model == "medium-mpa-0"


def test_mlip_launcher(write):
    """mlip.launcher: free text in front of the command XBulk adds to the job."""
    data = {**MLIP, "mlip": {**MLIP["mlip"], "launcher": "srun --cpu-bind=cores"}}
    assert load_config(write(data)).launcher == "srun --cpu-bind=cores"
    assert load_config(write(BASE)).launcher == ""      # qe: the pw.x line is the user's
