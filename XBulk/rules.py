"""Relations between the entries of a hand-written database: the shared engine.

Two databases describe what an external program accepts, and both say which
combinations of entries are allowed:
- XBulk/data/pw_input.yaml   the pw.x keys        (checked by pw_keys.py)
- XBulk/data/sbatch_options.yaml  the sbatch options (checked by sbatch_keys.py)
A relation is written in YAML as

    - when: {calculation: vc-relax, cell_dynamics: bfgs}   # all must hold
      then: {ion_dynamics: bfgs}                           # then all must hold
      why:  "message shown to the user"
      source: "where the rule comes from"

A relation without "then" forbids the combination of its "when" conditions.

A condition "key: test" is one of:
    value              the key has this value               (e.g. nspin: 2)
    [v1, v2, ...]      the key has one of these values
    {set: true/false}  the key is (not) written by the user / by XBulk
    {ne: v}, {not_in: [...]}               value is not v / not in the list
    {ge|gt|le|lt: number or other key}     range; a text is the name of another
                                           key, whose value is compared
    {integer: true}    the value is a whole number
    {match: "regex"}   the value (a text) contains the regular expression
                       (re.search), e.g. gres: {match: "(^|,)gpu"}
Several tests in one {} must all hold.

This module knows nothing about pw.x or SLURM: each database gives a function
value_of(key, values) that says what value a key has (e.g. pw_keys: the one
written, else the default of the database; None if it has none). A condition
on a key without a value cannot be decided: in "when" it makes the relation not
apply, in "then" it is skipped. A condition that is only {set: ...} is always
decided (it looks at what is written, not at values).

Used by pw_keys.py (check_format when the database is loaded, holds and
check_relations in check_settings) and by sbatch_keys.py (the same three,
in _load and check_options).
"""

import re

# Range tests: name -> (symbol for the messages, comparison). Also used by
# pw_keys._range_problem for the ranges of single entries.
RANGE = {"ge": (">=", lambda a, b: a >= b), "gt": (">", lambda a, b: a > b),
         "le": ("<=", lambda a, b: a <= b), "lt": ("<", lambda a, b: a < b)}

# Tests allowed inside {} in a condition, besides the ranges
TESTS = set(RANGE) | {"ne", "not_in", "set", "integer", "match"}

# Fields of one relation; "why" is required
FIELDS = {"when", "then", "why", "source"}


def check_format(relations, is_known, where):
    """Check that the relations of a database are well formed: known fields,
    a "why", known keys, known tests. A mistake is a bug of XBulk's database,
    not of the user's input, so it raises RuntimeError (at import time).

    relations: the list read from the database
    is_known:  function key -> True if the database has that key (pw_keys:
               also accepts an index, e.g. "hubbard_u(1)")
    where:     file name, for the message
    Used by pw_keys._load and sbatch_keys._load.
    """
    for number, relation in enumerate(relations, start=1):
        place = f"{where}: relation {number}"
        if set(relation) - FIELDS or "why" not in relation:
            raise RuntimeError(f"{place}: unknown field or missing 'why'")
        for key, test in {**relation["when"], **relation.get("then", {})}.items():
            if not is_known(key):
                raise RuntimeError(f"{place}: unknown key {key}")
            if isinstance(test, dict) and set(test) - TESTS:
                raise RuntimeError(f"{place}: unknown test in {test}")


def same(a, b):
    """Equality that keeps true/false apart from 1/0 (in Python True == 1)."""
    return isinstance(a, bool) == isinstance(b, bool) and a == b


def holds(key, test, values, value_of):
    """Does the condition `key: test` hold for these values?

    values:   {key: value} of what is written (flat: no namelists)
    value_of: function (key, values) -> the value the key has, or None
    Returns True or False, or None if it cannot be decided because the key (or
    a key it is compared with) has no value. Used by check_relations and
    pw_keys._holds.
    """
    # "set" looks at what is written, not at defaults: checked first. A
    # condition that is only {set: ...} is decided here, also when the key has
    # no value at all ({set: false} on a missing key holds)
    if isinstance(test, dict) and "set" in test:
        if test["set"] != (key in values):
            return False
        if set(test) == {"set"}:
            return True
    value = value_of(key, values)
    if value is None:
        return None
    if isinstance(test, list):
        return any(same(value, v) for v in test)
    if not isinstance(test, dict):
        return same(value, test)
    for op, x in test.items():
        if op == "not_in" and any(same(value, v) for v in x):
            return False
        if op == "ne" and same(value, x):
            return False
        if op == "integer" and x and not (isinstance(value, (int, float))
                                         and float(value).is_integer()):
            return False
        if op == "match" and not (isinstance(value, str) and re.search(x, value)):
            return False
        if op in RANGE:
            if isinstance(x, str):           # the name of another key
                x = value_of(x, values)
                if x is None:
                    return None
            if not RANGE[op][1](value, x):
                return False
    return True


def describe(keys, values, value_of):
    """"occupations = 'smearing', degauss = 0.0": the keys of a relation with
    their values, for the message of check_relations."""
    return ", ".join(f"{k} = {value_of(k, values)!r}" for k in keys)


def check_relations(relations, values, value_of, shown=None):
    """Return None if every relation holds, else a message about the first one
    that does not.

    A relation applies when all its "when" conditions hold (True: an undecided
    one makes it not apply); then every "then" condition must hold (an
    undecided one is skipped). Without "then", the combination is forbidden.
    The message: the "why" of the relation, the keys involved with their
    values, the source. shown: dict of the values to show in the message
    (sbatch_keys: as the user wrote them, "02:00:00", not the seconds
    compared); default: those of value_of. Used by pw_keys.check_settings and
    sbatch_keys.check_options.
    """
    for relation in relations:
        if not all(holds(k, t, values, value_of) for k, t in relation["when"].items()):
            continue
        then = relation.get("then")
        failed = ([k for k, t in then.items() if holds(k, t, values, value_of) is False]
                  if then is not None else list(relation["when"]))
        if failed:
            # the keys a failed condition is compared with ({le: time} -> time)
            compared = [x for k in failed if isinstance(then and then.get(k), dict)
                        for op, x in then[k].items() if op in RANGE and isinstance(x, str)]
            # dict.fromkeys: the "when" keys first, then the failed ones, no repeats
            keys = list(dict.fromkeys(list(relation["when"]) + failed + compared))
            show = value_of if shown is None else (lambda k, _: shown.get(k))
            return (f"{relation['why']} (now: {describe(keys, values, show)}; "
                    f"source: {relation.get('source', '?')})")
    return None
