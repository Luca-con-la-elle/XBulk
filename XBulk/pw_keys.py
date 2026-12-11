"""Check pw.x settings against the database XBulk/data/pw_input.yaml.

Without these checks a mistake in qe_overrides would reach the .pwi file
(ASE writes whatever it is given) and pw.x would stop only once the job has
started on the cluster, or, worse, silently use something else (e.g. an
unknown disk_io). The database holds, for every key of the five namelists of
config.NAMELISTS, its type, default, allowed values and range, plus the
relations between keys; its header explains the format and the sources
(INPUT_PW and the source code of pw.x 7.5).

Two checks:
- check_entry(namelist, key, value): one entry alone (name, type, allowed
  values, range). Used by config._overrides on every qe_overrides entry, when
  the YAML is read, and by check_settings.
- check_settings(settings): every entry plus the relations, on the complete
  settings of one calculation (XBulk defaults + qe_overrides + XBulk's own
  keys), because a relation can involve a key the user did not write (e.g.
  ion_dynamics given by the user, cell_dynamics by XBulk). Used by
  qe_input._settings, hence by load_config (through qe_input.check_config) and
  every time an input is written.

Both return a message (str) describing the first problem, or None.
The relations are evaluated by rules.py, the engine shared with the sbatch
options (sbatch_keys.py, planned); this module only says what value a key has
(_value_of: the one written, else the default of the database).
"""

import difflib
import math
import re
from pathlib import Path

import yaml

from . import rules

DATABASE = Path(__file__).parent / "data" / "pw_input.yaml"

# "name" or "name(i)" or "name(i,j,k)": group 1 = name, group 2 = index (or None)
_KEY = re.compile(r"([a-z_][a-z0-9_]*)(?:\((\s*\d+\s*(?:,\s*\d+\s*)*)\))?")

# Fields an entry of the database may have; the range operators (ge, gt, le,
# lt) are those of rules.RANGE, shared with the relations
_FIELDS = {"type", "indexed", "default", "values", "ge", "gt", "le", "lt"}
_RANGE = rules.RANGE

# pw.x type -> (Python types YAML gives for it, words for the message)
_PYTHON_TYPES = {
    "logical": (bool, "true or false"),
    "integer": (int, "an integer"),
    "real": ((int, float), "a number"),
    "character": (str, "a text"),
}


# ---------------------------------------------------------------- the database

def _load(path):
    """Read the database and check that it is well formed. Returns
    (KEYS, NAMELIST_OF, RELATIONS). A mistake in the file is a bug of XBulk,
    not of the user's input, so it raises RuntimeError, at import time."""
    data = yaml.safe_load(path.read_text())
    keys, namelist_of = data["keys"], {}
    for namelist, entries in keys.items():
        for name, entry in entries.items():
            where = f"{path.name}: {namelist}.{name}"
            if name in namelist_of:
                raise RuntimeError(f"{where}: also in {namelist_of[name]}")
            namelist_of[name] = namelist
            if set(entry) - _FIELDS or entry.get("type") not in _PYTHON_TYPES:
                raise RuntimeError(f"{where}: unknown field or type")
            # the default and every allowed value must pass the entry's own checks
            for value in ([entry["default"]] if "default" in entry else []) + entry.get("values", []):
                problem = _type_problem(entry["type"], value) or _range_problem(entry, value)
                if problem:
                    raise RuntimeError(f"{where}: {value!r}: {problem}")
    relations = data["relations"]

    # a key of a relation may carry an index ("hubbard_u(1)"): its name must exist
    def is_known(key):
        match = _KEY.fullmatch(key)
        return match is not None and match[1] in namelist_of

    rules.check_format(relations, is_known, path.name)
    return keys, namelist_of, relations


def _type_problem(kind, value):
    """Message if `value` (as read from YAML) is not of the pw.x type `kind`.
    bool is a subclass of int in Python, so it is refused separately for
    integer and real keys: "nstep: true" is a mistake, not 1."""
    python_type, words = _PYTHON_TYPES[kind]
    if not isinstance(value, python_type) or (kind in ("integer", "real")
                                              and isinstance(value, bool)):
        return f"expected {words} (pw.x type {kind.upper()}), got {value!r}"
    if kind == "real" and not math.isfinite(value):
        return f"must be finite, got {value!r}"
    return None


def _range_problem(entry, value):
    """Message if a number is outside the range (ge/gt/le/lt) of its entry."""
    for op, (symbol, holds) in _RANGE.items():
        if op in entry and not holds(value, entry[op]):
            return f"{value!r} is out of range: it must be {symbol} {entry[op]}"
    return None


# KEYS: namelist -> {key: entry}; NAMELIST_OF: key -> its namelist;
# RELATIONS: list of {when, then, why, source}. Read once, when XBulk is imported.
KEYS, NAMELIST_OF, RELATIONS = _load(DATABASE)


# ------------------------------------------------------------ one single entry

def _name_problem(namelist, key):
    """(message or None, name without index). Used by check_entry."""
    match = _KEY.fullmatch(key)
    if match is None:
        return "not a valid pw.x name", None
    name, index = match.groups()
    if name in KEYS[namelist]:
        if index is not None and not KEYS[namelist][name].get("indexed"):
            return f"{name} takes no index", name
        return None, name
    if name in NAMELIST_OF:                  # a real key, but of another namelist
        return f"{name} belongs to the {NAMELIST_OF[name]} namelist, not to {namelist}", name
    # A typo: get_close_matches gives the most similar names (ratio of the
    # common characters >= cutoff), best first
    close = difflib.get_close_matches(name, KEYS[namelist], n=3, cutoff=0.6)
    hint = f"; did you mean {' or '.join(close)}?" if close else ""
    return f"unknown pw.x key in &{namelist.upper()}{hint}", name


def _value_problem(entry, value):
    """Message if the entry has a list of values and `value` is not in it.
    pw.x compares texts exactly, so 'Local-TF' is refused, with a hint."""
    allowed = entry.get("values")
    if allowed is None or value in allowed:
        return None
    if isinstance(value, str):
        same = [v for v in allowed if str(v).lower() == value.lower()]
        if same:
            return f"{value!r} is written {same[0]!r} (pw.x distinguishes upper/lower case)"
    return f"{value!r} is not allowed; pw.x accepts {', '.join(repr(v) for v in allowed)}"


def check_entry(namelist, key, value):
    """Return None if pw.x accepts `key = value` in `namelist`, else a short
    message that says what is wrong and, when possible, what was meant.

    namelist: one of KEYS (config._mapping has already checked it).
    key:      lowercase, as written by the user, e.g. "degauss", "hubbard_occ(1,1)".
    value:    as read from YAML (numbers written as 1e-9 already converted).
    Checks in order, first problem returned: name (namelist, index), type,
    allowed values, range. Used by config._overrides and check_settings.
    """
    problem, name = _name_problem(namelist, key)
    if problem:
        return problem
    entry = KEYS[namelist][name]
    return (_type_problem(entry["type"], value) or _value_problem(entry, value)
            or _range_problem(entry, value))


# ------------------------------------------------------------------ relations

def _value_of(key, settings):
    """Value of a key in the relations: the one in settings, else the default
    of the database, else None (no value at all)."""
    if key in settings:
        return settings[key]
    entry = KEYS[NAMELIST_OF[_KEY.fullmatch(key)[1]]][_KEY.fullmatch(key)[1]]
    return entry.get("default")


def _holds(key, test, settings):
    """Does the condition `key: test` hold? None if it cannot be decided.
    settings is flat ({key: value}). rules.holds with this database's
    _value_of; kept here for tests/test_pw_keys.py."""
    return rules.holds(key, test, settings, _value_of)


def check_settings(settings):
    """Return None if pw.x accepts these settings, else a message about the
    first problem.

    settings: {namelist: {key: value}}, complete (as built by qe_input._settings).
    First every entry alone (check_entry), then every relation of the
    database (rules.check_relations): it applies when all its "when"
    conditions hold; then all its "then" conditions must hold (a condition
    that cannot be decided is skipped), and a relation without "then" forbids
    the combination.
    """
    for namelist, entries in settings.items():
        for key, value in entries.items():
            problem = check_entry(namelist, key, value)
            if problem:
                return f"{namelist}.{key}: {problem}"
    # relations ignore the namelists: every key name is unique in the database
    flat = {key: value for entries in settings.values() for key, value in entries.items()}
    return rules.check_relations(RELATIONS, flat, _value_of)
