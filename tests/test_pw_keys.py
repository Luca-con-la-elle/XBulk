"""Tests of XBulk/pw_keys.py and of its database XBulk/data/pw_input.yaml.
The same checks seen from the YAML side are in tests/test_config.py (BAD) and
on the inputs written by qe_input in tests/test_input.py."""

import pytest

from XBulk.config import NAMELISTS
from XBulk.pw_keys import KEYS, NAMELIST_OF, RELATIONS, _holds, check_entry, check_settings


# ------------------------------------------------------------------ database

def test_database_covers_the_namelists():
    """The five namelists of qe_overrides, 205 keys of QE 7.5, all lowercase.
    (_load has already checked types, defaults, values and relation keys at import.)"""
    assert set(KEYS) == set(NAMELISTS)
    assert len(NAMELIST_OF) == 205
    assert all(key == key.lower() for key in NAMELIST_OF)
    assert len(RELATIONS) >= 30 and all(r["why"] and r.get("source") for r in RELATIONS)


# Values that the code of pw.x 7.5 treats differently from INPUT_PW
def test_database_follows_the_code():
    assert "ppcg" not in KEYS["electrons"]["diagonalization"]["values"]       # removed in 2024
    assert {"davidson", "rmm-diis"} <= set(KEYS["electrons"]["diagonalization"]["values"])
    assert "none" in KEYS["system"]["vdw_corr"]["values"]                     # the default
    assert KEYS["system"]["nspin"]["values"] == [1, 2, 4]


# ---------------------------------------------------------------- check_entry

@pytest.mark.parametrize("namelist, key, value", [
    ("control", "max_seconds", 6300),              # real given as an integer: fine
    ("control", "disk_io", "nowf"),
    ("control", "verbosity", "debug"),             # only in the prose of INPUT_PW
    ("system", "degauss", 0.01),
    ("system", "dftd3_threebody", True),
    ("system", "dftd3_version", 3),
    ("system", "vdw_corr", "none"),
    ("system", "vdw_corr", "Grimme-D3"),
    ("system", "constrained_magnetization", "total direction"),   # value with a space
    ("system", "hubbard_occ(1,2)", 0.5),
    ("system", "starting_ns_eigenvalue(1, 2, 1)", 0.0),
    ("system", "input_dft", "pbesol"),             # free text: any value
    ("electrons", "mixing_mode", "local-TF"),
    ("electrons", "diagonalization", "rmm-diis"),  # accepted by the code, not in INPUT_PW
    ("electrons", "efield_cart(3)", 0.001),
    ("ions", "ion_dynamics", "bfgs"),
    ("ions", "tgdiis_step", False),
    ("cell", "press_conv_thr", 0.1),
    ("cell", "press_conv_thr", 0),                 # range limit itself: ge 0
])
def test_good_entries(namelist, key, value):
    assert check_entry(namelist, key, value) is None


@pytest.mark.parametrize("namelist, key, value, message", [
    # name
    ("system", "degaus", 0.01, "did you mean degauss"),             # typo, with a hint
    ("system", "nstep", 100, "belongs to the control namelist"),    # wrong namelist
    ("system", "degauss(1)", 0.01, "takes no index"),               # not an array
    ("ions", "fnosep(1)", 1.0, "takes no index"),
    ("system", "hubbard_occ(a)", 0.5, "not a valid pw.x name"),     # index not integer
    ("system", "hubbard_alpha", 0.1, "unknown pw.x key"),           # removed from pw.x
    # type
    ("control", "tstress", 1, "expected true or false"),
    ("control", "nstep", 2.5, "expected an integer"),
    ("control", "nstep", True, "expected an integer"),              # bool is not 1
    ("system", "degauss", "small", "expected a number"),
    ("system", "degauss", float("nan"), "finite"),
    ("system", "smearing", 3, "expected a text"),
    # allowed values
    ("system", "smearing", "gaus", "pw.x accepts 'gaussian'"),
    ("electrons", "mixing_mode", "Local-tf", "is written 'local-TF'"),
    ("electrons", "diagonalization", "ppcg", "not allowed"),
    ("system", "dftd3_version", 7, "not allowed"),
    ("control", "disk_io", "nowfc", "not allowed"),
    # ranges
    ("system", "degauss", -0.01, "must be >= 0"),
    ("electrons", "conv_thr", 0.0, "must be > 0"),
    ("electrons", "mixing_beta", -0.3, "must be > 0"),
    ("control", "nstep", -1, "must be >= 0"),
    ("ions", "w_1", 1.5, "must be < 1"),
    ("system", "zgate", 1.2, "must be <= 1"),
])
def test_bad_entries(namelist, key, value, message):
    assert message in check_entry(namelist, key, value)


# ------------------------------------------------------------------ relations

def settings(**namelists):
    """Complete settings like those of qe_input._settings, with the given changes."""
    base = {"control": {"calculation": "scf", "tstress": True},
            "system": {"ecutwfc": 50.0, "ecutrho": 400.0, "occupations": "smearing",
                       "degauss": 0.02},
            "electrons": {}, "ions": {}, "cell": {}}
    for name, values in namelists.items():
        base[name].update(values)
    return base


def test_good_settings():
    assert check_settings(settings()) is None
    assert check_settings(settings(control={"calculation": "vc-relax"},
                                   ions={"ion_dynamics": "bfgs"},
                                   cell={"cell_dynamics": "bfgs"})) is None
    # tot_magnetization with nspin = 2 is fine
    assert check_settings(settings(system={"nspin": 2, "tot_magnetization": 1.0})) is None


@pytest.mark.parametrize("changes, message", [
    # one relation per family; the message names the keys and their values
    ({"system": {"degauss": 0.0}}, "smearing needs a broadening width"),
    ({"control": {"calculation": "relax"}, "ions": {"ion_dynamics": "verlet"}},
     "'relax' supports only"),
    ({"control": {"calculation": "vc-relax"}, "cell": {"cell_dynamics": "pr"}},
     "'vc-relax' supports only"),
    ({"control": {"calculation": "vc-relax"}, "ions": {"ion_dynamics": "damp"},
      "cell": {"cell_dynamics": "bfgs"}}, "ignores ion_dynamics"),
    ({"system": {"tot_magnetization": 1.0}}, "requires nspin = 2"),          # nspin default 1
    ({"system": {"tot_magnetization": 1.0, "noncolin": True}}, "requires nspin = 2"),
    ({"system": {"nspin": 2, "noncolin": True}}, "conflicting"),
    ({"system": {"ecutrho": 40.0}}, "ecutrho must be larger"),
    ({"system": {"ecutfock": 500.0}}, "between ecutwfc and ecutrho"),         # compared with keys
    ({"system": {"exxdiv_treatment": "vcut_ws", "ecutvcut": 1.0}}, "x_gamma_extrapolation"),
    ({"system": {"vdw_corr": "xdm", "noncolin": True}}, "XDM"),             # forbidden combination
    ({"system": {"occupations": "fixed", "nspin": 2, "tot_magnetization": 1.5}}, "integer"),
    ({"system": {"occupations": "fixed", "nspin": 2}}, "integer tot_magnetization"),  # set: true
    ({"ions": {"w_1": 0.6}}, "w_1 < w_2"),                                   # w_2 from the default
    ({"control": {"tstress": False}}, "tstress must stay true"),
])
def test_bad_settings(changes, message):
    problem = check_settings(settings(**changes))
    assert problem is not None and message in problem


def test_message_shows_the_values():
    problem = check_settings(settings(system={"degauss": 0.0}))
    assert "occupations = 'smearing', degauss = 0.0" in problem and "set_occupations" in problem


# The single tests of a relation condition
@pytest.mark.parametrize("key, test, values, expected", [
    ("nspin", 2, {"nspin": 2}, True),
    ("nspin", 2, {}, False),                                  # default 1
    ("noncolin", False, {}, True),                            # default false
    ("noncolin", 0, {"noncolin": False}, False),              # false is not 0
    ("ion_dynamics", ["bfgs", "damp"], {"ion_dynamics": "fire"}, False),
    ("ion_dynamics", ["bfgs"], {}, None),                     # no default: cannot decide
    ("exxdiv_treatment", {"not_in": ["vcut_ws"]}, {}, True),  # default gygi-baldereschi
    ("tot_magnetization", {"set": True}, {}, False),
    ("tot_magnetization", {"set": True, "integer": True}, {"tot_magnetization": 2.0}, True),
    ("ecutfock", {"le": "ecutrho"}, {"ecutfock": 100.0, "ecutrho": 400.0}, True),
    ("ecutfock", {"le": "ecutrho"}, {"ecutfock": 100.0}, None),   # ecutrho has no value
    ("sci_vb", {"ne": 0}, {}, False),                         # default 0
])
def test_conditions(key, test, values, expected):
    assert _holds(key, test, values) is expected
