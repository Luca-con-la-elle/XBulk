"""Tests of the plots (plots.py), of the read-only replay behind "XBulk plot"
(workflow.Replay with dry=True, cli.cmd_plot), of pw.x's time stamps
(parser.run_interval, PwOutput.started / ended) and of the cost
block of the results file (output.cost_lines).

The runs are made by the fake cluster of conftest.py (run_to_end): its outputs
have no time stamps, so the cost is tested on small outputs written here.
"""

from datetime import datetime

import pytest

from conftest import Model, run_to_end

from XBulk import cli, plots
from XBulk.log import Log
from XBulk.output import cost_lines, results_path
from XBulk.parser import parse_text, run_interval
from XBulk.structure import build_atoms
from XBulk.workflow import advance


def converging(ecut, kpoints, volume):
    """The offset of the fake pw.x (meV/atom): converges in cutoff and k."""
    return 40.0 * 0.85 ** (ecut - 40) + 30.0 * 0.6 ** (kpoints[0] - 4)


def names(config):
    """The plot files of a run, by name."""
    return sorted(p.name for p in plots.folder(config).glob("*.pdf"))


def test_plots_of_a_run(make_config, cluster):
    """A run that ends writes one plot per sweep and per E(V) fit, named
    <prefix>_<phase>_<kind>.pdf, and the results file says where."""
    config = make_config()
    status, _, _ = run_to_end(config, cluster, Model(offset=converging))
    assert status == "done"
    assert names(config) == [
        "Au_1_ecut_dE_vs_ecut.pdf", "Au_1_ecut_dP_vs_ecut.pdf",
        "Au_2_kpoints_dE_vs_k.pdf", "Au_2_kpoints_dP_vs_k.pdf",
        "Au_4_eos_p1_E_vs_V.pdf", "Au_4_eos_p1_P_vs_V.pdf"]
    text = results_path(config).read_text()
    assert f"plots: {plots.folder(config)}  (6 files)" in text


def test_plot_command_draws_only_complete_groups(make_config, cluster, capsys):
    """XBulk plot after a run where one E(V) point is missing: the sweeps are
    drawn, the E(V) is not (the user's safeguard: never a plot with pending
    points), and the command says where the replay stopped. The replay is
    read only: no line in the log, nothing submitted."""
    config = make_config()
    status, _, _ = run_to_end(config, cluster, Model(offset=converging))
    assert status == "done"
    eos = config.run_folder / "4_eos_p1"
    point = sorted(eos.glob("*/*.pwo"))[2]
    point.unlink()
    for old in plots.folder(config).glob("*.pdf"):
        old.unlink()
    lines, calls = len(Log().entries), len(cluster.submitted)
    assert cli.main(["plot", str(config.source)], run=cluster) == 0
    assert names(config) == [
        "Au_1_ecut_dE_vs_ecut.pdf", "Au_1_ecut_dP_vs_ecut.pdf",
        "Au_2_kpoints_dE_vs_k.pdf", "Au_2_kpoints_dP_vs_k.pdf"]
    out = capsys.readouterr().out
    assert "stopped at 4_eos_p1: 6 of 7 calculations done" in out
    assert len(Log().entries) == lines and len(cluster.submitted) == calls


def test_plot_of_a_sweep_in_progress(make_config, cluster, capsys):
    """A sweep that has not converged yet (its first points done, one more
    being added) is drawn with what is complete, without a chosen point."""
    config = make_config()
    # one beat: the first cutoff sweep is submitted and computed, not more
    reference = build_atoms(config.structure).cell.array
    advance(config, Log(), dict(cluster.queue), run=cluster)
    cluster.finish(Model(offset=converging), reference, lambda folder: "ok")
    assert cli.main(["plot", str(config.source)], run=cluster) == 0
    assert names(config) == ["Au_1_ecut_dE_vs_ecut.pdf",
                             "Au_1_ecut_dP_vs_ecut.pdf"]


# ---------------------------------------------------------------- time stamps

HEAD = "     Program PWSCF v.7.4.1 starts on 16Dec2026 at  3:19:53 \n"
TAIL = "   This run was terminated on:   5: 8: 0  16Dec2026            \n\n   JOB DONE.\n"


def test_stamps():
    """pw.x's start and end stamps (blank-padded clock)."""
    text = HEAD + ("     Maximum CPU time exceeded\n"
                   "     Calculation stopped in scf loop at iteration #   979\n") + TAIL
    out = parse_text(text, "scf")
    assert out.started == datetime(2026, 12, 16, 3, 19, 53)
    assert out.ended == datetime(2026, 12, 16, 5, 8, 0)


def test_run_interval(tmp_path):
    """The interval of one run from the head and the tail of its file; without
    the end stamp (killed) it ends at the file's modification time."""
    done = tmp_path / "a.pwo"
    done.write_text(HEAD + "x\n" * 5000 + TAIL)
    assert run_interval(done) == (datetime(2026, 12, 16, 3, 19, 53),
                                  datetime(2026, 12, 16, 5, 8, 0), False)
    killed = tmp_path / "b.pwo"
    killed.write_text(HEAD + "x\n")
    start, end, approximate = run_interval(killed)
    assert approximate and end == datetime.fromtimestamp(killed.stat().st_mtime)


# ------------------------------------------------------------------------ cost

def stamped(path, start, end):
    """A minimal pw.x output that ran from start to end ("H:M" on 16Dec2026)."""
    h0, m0 = start.split(":")
    h1, m1 = end.split(":")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"     Program PWSCF v.7.4.1 starts on 16Dec2026 at {int(h0):2d}:{int(m0):2d}: 0\n"
                    f"   This run was terminated on:  {int(h1):2d}:{int(m1):2d}: 0  16Dec2026\n")


def test_cost_counts_parallel_runs_once(make_config):
    """Two runs of a phase in parallel, 10:00-11:00 and 10:30-12:00, one of
    them restarted (a part 9:00-10:00): running = the union 9-12 = 3 h,
    compute = the sum 1 + 1.5 + 1 = 3.5 h; elapsed from the first SUBMIT in
    the log (8:00 below) to the last end = 4 h."""
    config = make_config()
    phase = config.run_folder / "1_ecut"
    stamped(phase / "a" / "a.pwo", "10:00", "11:00")
    stamped(phase / "b" / "b.pwo", "10:30", "12:00")
    stamped(phase / "b" / "b.part1.pwo", "9:00", "10:00")
    log = Log().path
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a") as file:
        file.write("2026-12-16 07:00:00 | Au | Au | Au.upf | - | - | RUN START x\n")
        file.write("2026-12-16 08:00:00 | Au | Au | Au.upf | 1_ecut | a | SUBMIT 1_0\n")
    lines = cost_lines(config)
    row = next(line for line in lines if line.startswith("1_ecut"))
    assert row.split()[1:] == ["2", "1", "4:00:00", "3:00:00", "3:30:00"]
    run = next(line for line in lines if line.startswith("run"))
    assert run.split()[1:] == ["2", "1", "5:00:00", "3:00:00", "3:30:00"]   # from RUN START 7:00
    assert "h:mm:ss" in lines[1]


@pytest.mark.parametrize("seconds, text", [(0, "0:00:00"), (4.6, "0:00:05"), (59.5, "0:01:00"),
                                           (3725.4, "1:02:05"), (93600, "26:00:00")])
def test_duration(seconds, text):
    from XBulk.output import duration
    assert duration(seconds) == text


# ------------------------------------------------- plot from the run folder alone

def test_run_keeps_a_copy_of_the_input(make_config, cluster):
    """'XBulk run' writes <run folder>/<prefix>.yaml, the input as used."""
    config = make_config()
    assert cli.main(["run", str(config.source)], run=cluster) == 0
    assert cli.input_copy(config).read_text() == config.source.read_text()


def test_plot_from_the_run_folder_on_another_machine(make_config, cluster, tmp_path, capsys):
    """The run folder copied elsewhere, without the UPF files and without the
    log: 'XBulk plot <folder>' reads the copy of the input in it and draws the
    same plots (cli.plot_config: check_pseudos=False, run_dir = the folder's)."""
    import shutil
    config = make_config()
    status, _, _ = run_to_end(config, cluster, Model(offset=converging))
    assert status == "done"
    cli.input_copy(config).write_text(config.source.read_text())
    elsewhere = tmp_path / "other_machine" / config.prefix
    shutil.copytree(config.run_folder, elsewhere)
    shutil.rmtree(elsewhere / "plots")
    for upf in config.source.parent.glob("*.upf"):
        upf.unlink()                                 # no pseudopotential anywhere
    Log().path.unlink()                              # no log either
    assert cli.main(["plot", str(elsewhere)], run=cluster) == 0
    made = sorted(p.name for p in (elsewhere / "plots").glob("*.pdf"))
    assert made == names(config)                     # the same set as the run's own
    assert "the run is complete" in capsys.readouterr().out


def test_figure_title(make_config):
    """The title of the figures: the material and its lattice, from the input."""
    assert plots.figure_title(make_config()) == "Au fcc"


def test_min_span():
    """A flat quantity gets at least the fixed y range; a wide one keeps its own."""
    import matplotlib.pyplot as plt
    plt.figure()
    plt.plot([1, 2], [3.39571, 3.39573])
    plots._min_span(0.1)
    low, high = plt.ylim()
    assert high - low == pytest.approx(0.1) and low < 3.39571 < 3.39573 < high
    plt.figure()
    plt.plot([1, 2], [0.0, 5.0])
    before = plt.ylim()
    plots._min_span(0.1)
    assert plt.ylim() == before
    plt.close("all")


def test_pressure_tolerance_only_where_the_pressure_counts(make_config, cluster):
    """The sweep records carry the pressure tolerance only when it is finite
    (Replay.pressure_tol: after the fit, with volume_percent), so the band of
    the pressure plots appears only in the sweeps done again at V0."""
    from XBulk.workflow import Replay
    config = make_config(convergence={"ecutwfc": {"start": 50, "step": 10, "nstep": 3},
                                      "kpoints": {"start": [4, 4, 4], "step": 2, "nstep": 3},
                                      "energy_meV_atom": 1.0, "volume_percent": 0.1})
    status, _, _ = run_to_end(config, cluster, Model(offset=converging))
    assert status == "done"
    replay = Replay(config, None, {}, dry=True)
    replay.walk()
    sweeps = [r for r in replay.records if r.kind.endswith("sweep")]
    assert all(r.pressure_tolerance is None for r in sweeps if r.phase in ("1_ecut", "2_kpoints"))


def test_pressure_band_is_drawn(make_config):
    """A sweep record with a pressure tolerance (a sweep done again at V0 with
    volume_percent) gives its pressure plot, band included, without error."""
    from XBulk.workflow import Record
    config = make_config()
    record = Record("5_check_p1", "ecut_sweep", (50, 60, 70, 80, 90), (5.0, 1.0, 0.4, 0.2, 0.0),
                    (3.0, 1.0, 0.5, 0.2, 0.1), chosen=1, tolerance=1.0, pressure_tolerance=1.65)
    files = plots.write(config, [record])
    assert [f.name for f in files] == ["Au_5_check_p1_dE_vs_ecut.pdf", "Au_5_check_p1_dP_vs_ecut.pdf"]


def test_grid_form():
    """The k-point grids of a sweep as one form in N for the axis label."""
    assert plots.grid_form([(8, 8, 8), (10, 10, 10)]) == "N×N×N"
    assert plots.grid_form([(12, 12, 4), (14, 14, 6)]) == "N×N×(N−8)"
    assert plots.grid_form([(4, 4, 6), (6, 6, 8)]) == "N×N×(N+2)"
    assert plots.grid_form([(4, 4, 2), (6, 6, 6)]) is None       # no common form
