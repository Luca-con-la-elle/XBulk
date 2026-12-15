"""Tests of XBulk/log.py: the run's own log (<run folder>/<prefix>.log, user
2026-12-15, as XSurf), next to the global one; a whole run on the fake cluster
(conftest.py) writes the same lines in both."""

from types import SimpleNamespace

from XBulk.log import Log, run_log_path

from conftest import Model, run_to_end


def test_run_log_and_global_log(tmp_path):
    log = Log(tmp_path / "xbulk.log")
    au = SimpleNamespace(prefix="Au", elements=("Au",), pseudos={"Au": "Au.upf"},
                         run_folder=tmp_path / "runs" / "Au")
    bare = SimpleNamespace(prefix="Au", elements=("Au",), pseudos={"Au": "Au.upf"})
    log.run_event(au, "RUN START /x/Au.yaml")
    log.write(au, "1_ecut", "Au_ecut_50", "SUBMIT 1000_0")
    log.write(bare, "-", "-", "ERROR the YAML cannot be read")   # no run folder: global only
    log.note("squeue failed")                                    # the daemon: global only
    run_log = tmp_path / "runs" / "Au" / "Au.log"
    assert run_log_path(au) == run_log and run_log_path(bare) is None
    lines = run_log.read_text().splitlines()
    assert len(lines) == 2 and lines == log.path.read_text().splitlines()[:2]
    assert lines[1].endswith("SUBMIT 1000_0")


def test_whole_run_has_its_log(make_config, cluster):
    config = make_config()
    status, _, _ = run_to_end(config, cluster, Model(v0=17.0))
    assert status == "done"
    run_log = (config.run_folder / f"{config.prefix}.log").read_text().splitlines()
    assert run_log[-1].split(" | ")[-1].startswith("DONE ")
    assert len(run_log) == len([e for e in Log().entries if e[0] == config.prefix])
