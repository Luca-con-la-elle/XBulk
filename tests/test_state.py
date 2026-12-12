"""Tests of XBulk/state.py: the schema of state.json and its versions.

The TypedDicts of state.py only describe the state; these tests keep the
description true: every key written by new_state / new_calculation is in the
schema and the other way round, so a key added in one place and forgotten in
the other fails here.
"""

import json

import pytest

from XBulk.config import ConfigError
from XBulk.orchestrator import advance
from XBulk.state import (STATE_FILE, STATE_VERSION, Calculation, RunState, _CalculationMoment,
                         load_state, new_calculation, new_state, save_state)


def test_new_state_has_exactly_the_keys_of_the_schema(make_yaml, config_of):
    state = new_state(config_of(make_yaml()))
    assert set(state) == set(RunState.__annotations__)
    assert state["version"] == STATE_VERSION


def test_new_calculation_has_exactly_the_keys_of_the_schema():
    calc = new_calculation(phase="cutoff", index=0, name="x", kind="scf", ecutwfc=50,
                           kpoints=(4, 4, 4), volume_factor=1.0, structure=None, sweep=None,
                           run_pass=1, generation=1, signature="abc")
    assert set(calc) == set(Calculation.__annotations__)
    assert calc["kpoints"] == [4, 4, 4] and calc["status"] == "pending"


def test_calculations_of_a_real_run_follow_the_schema(make_yaml, cluster, config_of):
    """After a whole run on the fake cluster, every calculation still has the
    keys of the schema (plus, at most, those of a moment)."""
    config = config_of(make_yaml())
    advance(config, run=cluster)
    cluster.run_all(config)
    state = load_state(config.run_folder)
    assert state["phase"] == "done"
    moment = set(_CalculationMoment.__annotations__)        # keys of a moment
    for calc in state["calculations"].values():
        assert set(Calculation.__annotations__) <= set(calc) <= \
            set(Calculation.__annotations__) | moment


def test_a_state_of_another_version_is_refused(tmp_path):
    save_state(tmp_path, {"version": STATE_VERSION - 1})
    with pytest.raises(ConfigError, match="another version of XBulk"):
        load_state(tmp_path)
    (tmp_path / STATE_FILE).write_text(json.dumps({"prefix": "Au"}))     # no version at all
    with pytest.raises(ConfigError, match="new prefix"):
        load_state(tmp_path)


def test_no_state_yet(tmp_path):
    assert load_state(tmp_path) is None
