"""Tests of XBulk/rules.py, the relation engine shared by the databases of
pw.x (pw_keys.py) and sbatch (sbatch_keys.py, planned). A small made-up
database is used here, so these tests do not depend on either: the relations
of pw.x itself are tested in tests/test_pw_keys.py."""

import pytest

from XBulk.rules import check_format, check_relations, holds

# A made-up database: two keys with a default, the others without
DEFAULTS = {"mode": "a", "size": 1}
KNOWN = {"mode", "size", "limit", "flag", "other"}


def value_of(key, values):
    """As pw_keys._value_of: the written value, else the default, else None."""
    return values.get(key, DEFAULTS.get(key))


# ------------------------------------------------------------------- holds

@pytest.mark.parametrize("key, test, values, expected", [
    ("mode", "a", {}, True),                        # default used
    ("mode", "a", {"mode": "b"}, False),
    ("mode", ["b", "c"], {"mode": "c"}, True),      # list: one of
    ("size", {"set": True}, {}, False),             # "set" ignores the default
    ("size", {"set": False}, {}, True),
    ("limit", {"set": False}, {}, True),            # no value at all: still decided
    ("limit", {"set": True}, {}, False),
    ("mode", {"match": "^b"}, {"mode": "bc"}, True),   # regex (re.search)
    ("mode", {"match": "^b"}, {"mode": "cb"}, False),
    ("size", {"match": "1"}, {}, False),            # not a text
    ("size", {"ge": 1, "lt": 3}, {"size": 2}, True),  # all tests in {} must hold
    ("size", {"ge": 1, "lt": 3}, {"size": 3}, False),
    ("size", {"le": "limit"}, {"size": 5, "limit": 4}, False),   # compared with another key
    ("size", {"le": "limit"}, {"size": 5}, None),   # the other key has no value
    ("limit", 4, {}, None),                         # no value, no default: undecided
    ("size", {"ne": 1}, {}, False),
    ("size", {"not_in": [2, 3]}, {"size": 4}, True),
    ("size", {"integer": True}, {"size": 2.0}, True),
    ("size", {"integer": True}, {"size": 2.5}, False),
    ("flag", 1, {"flag": True}, False),             # true is not 1
])
def test_holds(key, test, values, expected):
    assert holds(key, test, values, value_of) is expected


# ------------------------------------------------------------ check_relations

RELATIONS = [
    {"when": {"mode": "b"}, "then": {"size": {"ge": 2}}, "why": "mode b needs size >= 2",
     "source": "made up"},
    {"when": {"flag": True, "other": {"set": True}}, "why": "flag and other together",
     "source": "made up"},                          # no "then": forbidden combination
    {"when": {"mode": "c"}, "then": {"limit": 1}, "why": "mode c needs limit 1"},
]


@pytest.mark.parametrize("values, message", [
    ({}, None),                                      # mode a: no relation applies
    ({"mode": "b", "size": 2}, None),
    ({"mode": "b"}, "mode b needs size >= 2 (now: mode = 'b', size = 1; source: made up)"),
    ({"flag": True, "other": 0}, "flag and other together (now: flag = True, other = 0"),
    ({"flag": True}, None),                          # other not set: allowed
    ({"mode": "c"}, None),                           # limit undecided: skipped
    ({"mode": "c", "limit": 2}, "source: ?"),        # no source in the relation
])
def test_check_relations(values, message):
    result = check_relations(RELATIONS, values, value_of)
    if message is None:
        assert result is None
    else:
        assert message in result


# --------------------------------------------------------------- check_format

def test_format_good():
    check_format(RELATIONS, KNOWN.__contains__, "test.yaml")


@pytest.mark.parametrize("relation, message", [
    ({"when": {"mode": "a"}}, "missing 'why'"),
    ({"when": {"mode": "a"}, "why": "x", "because": "y"}, "unknown field"),
    ({"when": {"colour": "red"}, "why": "x"}, "unknown key colour"),
    ({"when": {"mode": "a"}, "then": {"size": {"about": 3}}, "why": "x"}, "unknown test"),
])
def test_format_bad(relation, message):
    with pytest.raises(RuntimeError, match=message):
        check_format([relation], KNOWN.__contains__, "test.yaml")
