"""Tests of XBulk/config.py: good inputs are read, bad ones are refused."""

import copy
import hashlib
import re
from pathlib import Path

import pytest
import yaml

from XBulk.config import (KINDS, ConfigError, LATTICE_PARAMETERS, Verification, load_config,
                          walltime_seconds)
from XBulk.qe_input import PW_CALCULATION

# A small valid input. Each test changes a copy of it.
BASE = {
    "structure": {"bravais": "fcc", "a": 4.08, "positions_crystal": [["Au", 0, 0, 0]]},
    "pseudo_dir": ".",
    "pseudos": {"Au": "Au.upf"},
    "dual": 4, "spin": "noncollinear",
    "convergence": {"ecutwfc": {"start": 50, "step": 10, "nstep": 5},
                    "kpoints": {"start": [12, 12, 6], "step": 1, "nstep": 15}},
    "cluster": {"sbatch": {"ntasks": 4}},
}


# A fixture prepares something for the tests that name it as an argument. This one
# gives a function that writes a YAML file and calls load_config on it.
# tmp_path is a temporary folder made by pytest.
@pytest.fixture
def load(tmp_path):
    # change: function that edits the input; kind: pseudopotential type in the
    # fake file; relativistic: "scalar" or "full" (spin-orbit) in the fake file.
    # "full" by default, because the spin of BASE (noncollinear) needs it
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
    assert c.relax is False and c.vc_relax is False and c.max_extra == 10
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
    c = load(lambda d: d.update(relax=True, vc_relax=True))
    assert c.relax and c.vc_relax


def test_prefix(load):
    assert load(lambda d: d.update(prefix="Au_bulk-1.0")).prefix == "Au_bulk-1.0"


# The three spin choices; noncollinear needs a fully relativistic
# pseudopotential, so with a scalar one the user must choose none or collinear
def test_spin(load):
    assert load(lambda d: d.update(spin="collinear", starting_magnetization={"Au": 0.1})).spin \
        == "collinear"
    assert load(lambda d: d.update(spin="none"), relativistic="scalar").spin == "none"
    assert load(lambda d: d.update(spin="noncollinear")).spin == "noncollinear"
    with pytest.raises(ConfigError, match="fully relativistic"):
        load(lambda d: d.update(spin="noncollinear"), relativistic="scalar")
    # spin is required (no default): the message says what the files allow
    with pytest.raises(ConfigError, match="spin: required.*none or collinear"):
        load(lambda d: d.pop("spin"), relativistic="scalar")
    with pytest.raises(ConfigError, match="spin: required.*noncollinear .with spin-orbit. is possible"):
        load(lambda d: d.pop("spin"))


# The k-point step is added to all three numbers; grid(i) goes past nstep
def test_kpoint_step(load):
    c = load(lambda d: d["convergence"]["kpoints"].update(step=2))
    assert c.kpoints.grids[1] == (14, 14, 8)
    assert c.kpoints.grids[-1] == (42, 42, 36)
    assert c.kpoints.grid(16) == (44, 44, 38)


# dual is required (no default); a missing one gets a suggestion from the files.
# pw.x stops with dual <= 1 and only warns below 4: the same limits here
def test_dual(load):
    assert load(lambda d: d.update(dual=10)).dual == 10
    assert load(lambda d: d.update(dual=3)).dual == 3
    with pytest.raises(ConfigError, match="dual: required.*all norm-conserving: usually 4"):
        load(lambda d: d.pop("dual"))
    with pytest.raises(ConfigError, match="dual: required.*ultrasoft or PAW: usually 8"):
        load(lambda d: d.pop("dual"), kind="PAW")
    with pytest.raises(ConfigError, match="dual"):
        load(lambda d: d.update(dual=1))


# The fingerprint (the "signature" of a run) contains the CONTENT of the
# pseudopotentials: editing a file changes it, moving or renaming it does not
def test_fingerprint_follows_the_pseudopotentials(tmp_path):
    def fingerprint(folder, name, text):
        (tmp_path / folder).mkdir(exist_ok=True)
        (tmp_path / folder / name).write_text(text)
        data = copy.deepcopy(BASE)
        data.update(pseudo_dir=folder, pseudos={"Au": name})
        (tmp_path / "in.yaml").write_text(yaml.safe_dump(data))
        return load_config(tmp_path / "in.yaml")
    header = '<PP_HEADER pseudo_type="NC" relativistic="full"/>'
    first = fingerprint("pp", "Au.upf", header)
    assert first.pseudo_hashes["Au"] == hashlib.sha256(header.encode()).hexdigest()
    assert fingerprint("other", "Au_renamed.upf", header).fingerprint == first.fingerprint
    assert fingerprint("pp", "Au.upf", header + "\n<!-- v2 -->").fingerprint != first.fingerprint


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
    (lambda d: d.update(relax="yes"), "true or false"),
    # the old names of relax and vc_relax (config.OLD_KEYS)
    (lambda d: d.update(initial_relax=True), "renamed: initial_relax -> relax"),
    (lambda d: d.update(initial_vc_relax=True), "renamed: initial_vc_relax -> vc_relax"),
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
    c = load(lambda d: d.update(prefix=None, eos={"n_points": None},
                                qe_overrides={"system": None, "control": {"disk_io": None}}))
    assert c.prefix == "in" and c.eos_points == 9
    assert c.qe_overrides == {"control": {}}


# The volumes of the E(V) sweep: equally spaced, 1 in the middle
def test_volume_factors(load):
    c = load(lambda d: d.update(eos={"n_points": 5, "volume_range": 0.04}))
    assert c.volume_factors == pytest.approx([0.96, 0.98, 1.0, 1.02, 1.04])


# The template, as it is, must give a clear error; filled in, it must work
TEMPLATE = Path(__file__).parents[1] / "input_template.yaml"


def test_template(tmp_path):
    copy_ = tmp_path / "mine.yaml"
    copy_.write_text(TEMPLATE.read_text())
    with pytest.raises(ConfigError, match="missing pseudo_dir, pseudos"):
        load_config(copy_)

    (tmp_path / "Au.upf").write_text('<PP_HEADER pseudo_type="NC" relativistic="full"/>')
    data = yaml.safe_load(TEMPLATE.read_text())
    data["structure"].update(bravais="hex", a=2.9, c=4.7, positions_crystal=[["Au", 0, 0, 0]])
    data.update(pseudo_dir=".", pseudos={"Au": "Au.upf"}, dual=4, spin="noncollinear")
    data["convergence"]["ecutwfc"].update(start=40, step=10, nstep=3)
    data["convergence"]["kpoints"].update(start=[8, 8, 6], step=1, nstep=3)
    copy_.write_text(yaml.safe_dump(data))
    c = load_config(copy_)
    assert c.prefix == "mine" and c.structure.parameters == {"a": 2.9, "c": 4.7}
    assert c.qe_overrides == {} and c.max_extra == 10
    # the cluster section of the template is already filled in (leonardo GPU)
    assert c.cluster.missing_for_submit() == [] and c.cluster.time_seconds() == 7200

    # the commented CPU example of PART 3, uncommented in place of the GPU
    # section, passes every check (options, relations, agreement with pw_command)
    block = TEMPLATE.read_text().split("#   cluster:\n")[1].split("# (end of the CPU example)")[0]
    cpu = yaml.safe_load("cluster:\n" + "\n".join(line[4:] for line in block.splitlines()))
    data["cluster"] = cpu["cluster"]
    copy_.write_text(yaml.safe_dump(data))
    c = load_config(copy_)
    assert c.cluster.sbatch["ntasks-per-node"] == 32 and "gres" not in c.cluster.sbatch
    assert c.cluster.missing_for_submit() == []


SHORT = Path(__file__).parents[1] / "input_template_short.yaml"


def key_paths(data, prefix=""):
    """Every key of a YAML mapping, nested, in order: ["prefix", "structure",
    "structure.bravais", ...]. Lists (setup) are values, not looked into."""
    paths = []
    for key, value in (data or {}).items():
        paths.append(prefix + key)
        if isinstance(value, dict):
            paths += key_paths(value, prefix + key + ".")
    return paths


def test_short_template_has_the_same_entries():
    """input_template_short.yaml has exactly the entries of input_template.yaml,
    in the same order: an entry added to the full template must be added to
    the short one too (this test says which)."""
    full, short = (key_paths(yaml.safe_load(path.read_text())) for path in (TEMPLATE, SHORT))
    assert short == full, (f"only in the full template: {sorted(set(full) - set(short))}; "
                           f"only in the short one: {sorted(set(short) - set(full))}")
    # the same filled-in cluster section (leonardo GPU)
    assert yaml.safe_load(SHORT.read_text())["cluster"] == \
        yaml.safe_load(TEMPLATE.read_text())["cluster"]


def test_short_template(tmp_path):
    """As it is, a clear error; filled in like the full one, it loads."""
    copy_ = tmp_path / "mine.yaml"
    copy_.write_text(SHORT.read_text())
    with pytest.raises(ConfigError, match="missing pseudo_dir, pseudos"):
        load_config(copy_)
    (tmp_path / "Au.upf").write_text('<PP_HEADER pseudo_type="NC" relativistic="full"/>')
    data = yaml.safe_load(SHORT.read_text())
    data["structure"].update(bravais="fcc", a=4.08, positions_crystal=[["Au", 0, 0, 0]])
    data.update(pseudo_dir=".", pseudos={"Au": "Au.upf"}, dual=4, spin="noncollinear")
    data["convergence"]["ecutwfc"].update(start=40, step=10, nstep=3)
    data["convergence"]["kpoints"].update(start=[8, 8, 8], step=1, nstep=3)
    copy_.write_text(yaml.safe_dump(data))
    c = load_config(copy_)
    assert c.prefix == "mine" and c.eos_points == 9 and c.verification.volume_tol == 0.1
    assert c.cluster.missing_for_submit() == [] and c.cluster.mail == {}


# ---------------------------------------------------------------- cluster section

GPU = {"sbatch": {"account": "ABC", "partition": "boost_usr_prod", "time": "02:00:00",
                  "ntasks-per-node": 1, "gres": "gpu:1"},
       "setup": ["module purge", "module load qe"],
       "pw_command": "mpirun -np $SLURM_NTASKS pw.x -nk 1"}


def test_cluster_read(load):
    c = load(lambda d: d.update(cluster=GPU)).cluster
    assert c.sbatch["gres"] == "gpu:1" and c.setup == ("module purge", "module load qe")
    assert c.time_seconds() == 7200 and c.missing_for_submit() == []
    assert c.by_kind == {} and c.options("vc-relax") == c.sbatch


def test_kinds_are_those_of_qe_input():
    """config.KINDS (keys of sbatch_by_kind) = the kinds qe_input can write."""
    assert KINDS == tuple(PW_CALCULATION)


def test_cluster_by_kind(load):
    """sbatch_by_kind replaces single options for one kind; the other kinds
    keep cluster.sbatch. Flags (exclusive) are written as true."""
    def change(d):
        cluster_with(sbatch_exclusive=True)(d)
        d["cluster"]["sbatch_by_kind"] = {"vc-relax": {"time": "06:00:00", "nodes": 2},
                                          "scf": None}          # empty: not given
    c = load(change).cluster
    assert c.by_kind == {"vc-relax": {"time": "06:00:00", "nodes": 2}}
    assert c.options("vc-relax") == {**c.sbatch, "time": "06:00:00", "nodes": 2}
    assert c.options("scf") == c.sbatch and c.sbatch["exclusive"] is True
    assert (c.time_seconds("vc-relax"), c.time_seconds("relax")) == (21600, 7200)


def test_cluster_may_be_incomplete(load):
    """Enough to write inputs; missing_for_submit says what submitting needs."""
    c = load(lambda d: d.update(cluster={"sbatch": {"account": "ABC"}})).cluster
    assert c.time_seconds() is None
    assert c.missing_for_submit() == ["cluster.sbatch.time", "cluster.pw_command"]


def test_time_for_every_kind(load):
    """Without sbatch.time, every kind needs its own."""
    def change(d):
        d["cluster"] = {"sbatch": {"ntasks": 1}, "pw_command": "pw.x",
                        "sbatch_by_kind": {"scf": {"time": "02:00:00"}}}
    missing = load(change).cluster.missing_for_submit()
    assert missing == ["cluster.sbatch.time (or a time in sbatch_by_kind for relax, "
                       "vc-relax, vc-relax-shape)"]


@pytest.mark.parametrize("text, seconds", [
    ("02:00:00", 7200), ("30", 1800), ("30:15", 1815), ("1-12", 129600),
    ("1-12:30", 131400), ("1-00:00:10", 86410)])
def test_walltime_formats(text, seconds):
    assert walltime_seconds(text) == seconds


def cluster_with(**changes):
    """A copy of GPU with some entries changed (sbatch entries: key sbatch_<name>)."""
    data = copy.deepcopy(GPU)
    for key, value in changes.items():
        if key.startswith("sbatch_") and key != "sbatch_by_kind":
            data["sbatch"][key[len("sbatch_"):].replace("_", "-")] = value
        else:
            data[key] = value
    return lambda d: d.update(cluster=data)


def with_max_seconds(seconds, **changes):
    """cluster_with(**changes), plus max_seconds in qe_overrides.control."""
    def change(d):
        cluster_with(**changes)(d)
        d["qe_overrides"] = {"control": {"max_seconds": seconds}}
    return change


@pytest.mark.parametrize("change, message", [
    (cluster_with(sbatch_time=7200), "between quotes"),           # 02:00:00 without quotes
    (cluster_with(sbatch_time="2 hours"), "not a SLURM time"),
    (cluster_with(sbatch_A="ABC"), "cluster.sbatch.A: write the long name account"),
    (cluster_with(sbatch_partiton="x"), "did you mean partition"),
    (cluster_with(sbatch_job_name="x"), "job-name: not allowed: XBulk names each job"),
    (cluster_with(sbatch_exclusive="everyone"), "sbatch accepts 'user', 'mcs', 'topo'"),
    (cluster_with(sbatch_mem="16GB"), "cluster.sbatch.mem: expected <number>"),
    # relations between options, and with pw_command / setup
    (cluster_with(sbatch_mem="100G", sbatch_mem_per_cpu="4G"), "cluster.sbatch: mem,"),
    (cluster_with(sbatch_gres="gpu:4"), "setup and pw_command: 4 GPUs per node"),
    (cluster_with(sbatch_cpus_per_task=8, setup=["export OMP_NUM_THREADS=4"]),
     "OMP_NUM_THREADS=4"),
    (cluster_with(pw_command="mpirun -np 4 pw.x"), "starts 4 MPI processes, but the job has 1"),
    # sbatch_by_kind
    (cluster_with(sbatch_by_kind={"vcrelax": {"time": "06:00:00"}}),
     "cluster.sbatch_by_kind: unknown or not allowed: vcrelax"),
    (cluster_with(sbatch_by_kind={"relax": {"time": 3600}}),
     "cluster.sbatch_by_kind.relax.time: write it between quotes"),
    (cluster_with(sbatch_by_kind={"relax": {"ntasks-per-node": 4}}, pw_command="srun -n 1 pw.x"),
     "cluster.sbatch \\+ sbatch_by_kind.relax, setup and pw_command: pw_command starts 1"),
    (cluster_with(sbatch_by_kind={"relax": {"time-min": "03:00:00"}}),
     "sbatch_by_kind.relax: time-min must not be longer than time"),
    (cluster_with(setup="module load qe"), "list of shell lines"),
    (cluster_with(pw_command="mpirun -np 4 pw.x -input x.pwi"), "leave out -input"),
    (cluster_with(pw_command="pw.x < x.pwi"), "leave out -input"),
    (cluster_with(pw_command="mpirun -np 4"), "runs pw.x"),
    (cluster_with(modules=["qe"]), "format has changed"),          # old flat key
    (cluster_with(python_setup=["source x"]), "unknown or not allowed"),   # python is implicit
    (lambda d: d.update(cluster={"walltime": "01:00:00"}), "walltime -> sbatch.time"),
    # the user's max_seconds must leave 300 s before the time limit of every kind
    (with_max_seconds(6300, sbatch_time="01:49:00"), "max_seconds = 6300 s must be at most"),
    (with_max_seconds(6300, sbatch_by_kind={"vc-relax": {"time": "01:00:00"}}),
     "max_seconds = 6300 s must be at most the time of the vc-relax jobs"),
    # without it, XBulk needs 900 + 60 s to derive one
    (cluster_with(sbatch_by_kind={"relax": {"time": "15"}}),
     "the time of the relax jobs \\(900 s\\) is too short"),
])
def test_cluster_mistakes(load, change, message):
    with pytest.raises(ConfigError, match=message):
        load(change)


def test_max_seconds_fits_time(load):
    # the user's max_seconds: 1:49:00 = 6540 s leaves 6240 s, enough for 6000 s;
    # 1:50:00 = 6600 s is exactly enough for 6300 s
    assert load(with_max_seconds(6000, sbatch_time="01:49:00")).cluster.time_seconds() == 6540
    assert load(with_max_seconds(6300, sbatch_time="01:50:00")).cluster.time_seconds() == 6600
    # without it, XBulk derives time - 900 s, which always fits (16 min: 60 s)
    assert load(cluster_with(sbatch_time="16")).cluster.time_seconds() == 960


# ------------------------------------------------------------ verification

def test_verification_defaults_and_values(load):
    assert load().verification == Verification()
    v = load(lambda d: d.update(verification={"enabled": False, "volume_tol": 0.05})).verification
    assert (v.enabled, v.volume_tol, v.bulk_tol, v.max_rounds) == (False, 0.05, 1.0, 3)


@pytest.mark.parametrize("section, message", [
    ({"volume_tol": -1}, "out of range"), ({"max_rounds": 0}, "at least 1"),
    ({"enabled": "yes"}, "true or false"), ({"tol": 1}, "unknown")])
def test_verification_mistakes(load, section, message):
    with pytest.raises(ConfigError, match=message):
        load(lambda d: d.update(verification=section))


# ------------------------------------------------------------------ watchdog

def test_watchdog_options(load):
    """The watchdog inherits where to run (queue options of cluster.sbatch),
    not the resources of pw.x; then 10 minutes, 1 task, 1 CPU; then
    cluster.watchdog; then the e-mail of notify. false switches it off."""
    def change(d):
        cluster_with(sbatch_mem="100G")(d)
        d["notify"] = {"email": "me@uni.it"}
    c = load(change).cluster
    assert c.watchdog_options() == {"account": "ABC", "partition": "boost_usr_prod",
                                    "time": "00:10:00", "ntasks": 1, "cpus-per-task": 1,
                                    "mail-type": "FAIL", "mail-user": "me@uni.it"}
    c = load(cluster_with(watchdog={"partition": "serial", "time": "00:05:00"})).cluster
    assert c.watchdog_options()["partition"] == "serial"
    assert c.watchdog_options()["time"] == "00:05:00"
    assert load(cluster_with(watchdog=False)).cluster.watchdog_options() is None


@pytest.mark.parametrize("watchdog, message", [
    ({"partiton": "serial"}, "cluster.watchdog.partiton: unknown sbatch option"),
    ({"time-min": "00:20:00"}, "cluster.watchdog .*time-min must not be longer than time"),
    ("yes", "cluster.watchdog: expected"),
])
def test_watchdog_mistakes(load, watchdog, message):
    with pytest.raises(ConfigError, match=message):
        load(cluster_with(watchdog=watchdog))


# ------------------------------------------------------------------ notify

@pytest.mark.parametrize("notify", [None, {}, {"email": None}])
def test_no_notify_no_mail(load, notify):
    """Empty or missing notify (or an empty email): the user wants no e-mails."""
    def change(d):
        cluster_with()(d)
        if notify is not None:
            d["notify"] = notify
    c = load(change).cluster
    assert c.mail == {} and "mail-type" not in c.options("scf")


@pytest.mark.parametrize("email", ["me@uni.it", "lpezone"])
def test_notify_mail_in_every_job(load, email):
    """An address (or a user name of the cluster): mail-type FAIL and mail-user
    in the jobs of every kind and in the watchdog."""
    def change(d):
        cluster_with(sbatch_by_kind={"vc-relax": {"time": "06:00:00"}})(d)
        d["notify"] = {"email": email}
    c = load(change).cluster
    for kind in (None, "scf", "vc-relax"):
        assert c.options(kind)["mail-type"] == "FAIL" and c.options(kind)["mail-user"] == email
    assert c.watchdog_options()["mail-user"] == email


@pytest.mark.parametrize("change, message", [
    (lambda d: d.update(notify={"email": "me at uni"}), "notify.email: expected an e-mail"),
    (lambda d: d.update(notify={"email": "me@uni"}), "notify.email: expected an e-mail"),
    (lambda d: d.update(notify={"mail": "me@uni.it"}), "notify: unknown or not allowed: mail"),
    (cluster_with(sbatch_mail_type="FAIL"), "cluster.sbatch.mail-type: e-mails are set in the notify"),
    (cluster_with(watchdog={"mail-user": "x@y.it"}), "cluster.watchdog.mail-user: e-mails"),
])
def test_notify_mistakes(load, change, message):
    with pytest.raises(ConfigError, match=message):
        load(change)


def test_notify_may_change_during_a_run(load):
    """notify is operational: it does not change the fingerprint."""
    assert load(lambda d: d.update(notify={"email": "me@uni.it"})).fingerprint == load().fingerprint


# ------------------------------------------------------------ folders of the jobs

@pytest.mark.parametrize("run_dir, what", [
    ("my runs", "a space"), ("runs%1", "'%'"), ("it's", '"\'"'), ("a\\b", "'\\\\'")])
def test_run_folder_unsafe_for_slurm(load, run_dir, what):
    """The run folder goes into "#SBATCH --output=..." lines (not quoted, % is
    a placeholder): a folder SLURM would misread is refused when the YAML is
    read, naming the character."""
    with pytest.raises(ConfigError, match=f"run_dir: .* contains {re.escape(what)}"):
        load(lambda d: d.update(run_dir=run_dir))


def test_scratch_folder_unsafe_and_safe(load):
    with pytest.raises(ConfigError, match="scratch_dir: .* contains a space"):
        load(lambda d: d.update(scratch_dir="scratch dir"))
    config = load(lambda d: d.update(run_dir="runs-1.2_x", scratch_dir="$HOME/scratch_ok"))
    assert config.run_folder.parent.name == "runs-1.2_x"
