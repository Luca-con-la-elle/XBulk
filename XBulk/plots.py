"""The plots of a run: one PDF per quantity of each sweep and fit, in <run folder>/plots/.

Made from the records of a replay (workflow.Record): one per group of
calculations that is COMPLETE (the user's safeguard, 2026-12-17: a plot never
mixes done and pending points). Written at the end of a run (workflow.advance,
before the results file) and at any time by "XBulk plot" (cli.cmd_plot, a
read-only replay: what is complete so far).

Files: <prefix>_<phase>_<what>.pdf, the name says what is plotted (user,
2026-12-17), what =
  dE_vs_ecut   |E - E(last)| per atom (eV) against the cutoff, the chosen cutoff
  dP_vs_ecut   |P - P(last)| (kbar) against the cutoff (as the notebooks: the
               differences from the most converged point)
  dE_vs_k      the same against the k-point grid
  dP_vs_k
  E_vs_V       E(V) per atom: the computed points and the Birch-Murnaghan fit;
               E0, V0, B0, B0' and the lattice parameters at V0 in the legend
  P_vs_V       P(V): pw.x's pressures and the P(V) of the same fit
Every sweep, also those done again after a lost recheck (3_check_pN,
5_check_pN); one E(V) per 4_eos_pN.

Style: the user's notebooks (Au_Interface/Au_111.ipynb, SLAB_Au_111.ipynb;
user, 2026-12-17: "i grafici li voglio così"): matplotlib.pyplot with its
default look, plt.figure(figsize=(8, 6)), plt.plot + plt.scatter of the same
data in one colour, plt.grid(True), axis labels in words with the units, a
reference as a horizontal or vertical line in gold, a legend only for what is
not the curve itself (several series, a reference line, the parameters of a
fit); no titles, no insets; energy and pressure in separate files; absolute
quantities (never against the minimum: E0 in the legend).

Title of every figure (user, 2026-12-17): the material and its lattice, e.g. "Au fcc" (figure_title),
from the input, not from the prefix (which may say anything).

matplotlib with the Agg backend (files only, no display): it runs on a login
node and in the daemon's child process. The old <prefix>_*.pdf of the folder
are removed first: a new plot replaces the whole set.
Used by workflow.advance and cli.cmd_plot. Tests: tests/test_plots.py.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")                    # before pyplot: no display needed
import matplotlib.pyplot as plt          # noqa: E402
import numpy as np                       # noqa: E402

from .structure import build_atoms       # noqa: E402

COLOR = "C0"                             # the default first colour (the notebooks' blue)
REFERENCE = "gold"                       # reference lines, as in the notebooks
CHOSEN = "C3"                            # the chosen point: larger, in red (user, 2026-12-17)
BAND_ALPHA = 0.25                        # the tolerance band: semi-transparent, in the background
FIGSIZE = (8, 6)
MIN_ENERGY_SPAN = 0.01                   # eV/atom: the least y range of E_vs_V (_min_span)
# TrueType fonts in the PDF; the numbers on the axes are matplotlib's own
# (it may use an offset: the user, 2026-12-17, prefers it to many decimals)
STYLE = {"pdf.fonttype": 42}
# the name of each plot: what it shows (workflow.Record.kind -> file suffixes)
NAMES = {"ecut_sweep": ("dE_vs_ecut", "dP_vs_ecut"), "kpoints_sweep": ("dE_vs_k", "dP_vs_k"),
         "eos_fit": ("E_vs_V", "P_vs_V")}


# the title of the figures of the run being drawn (write sets it, _save uses it)
_title = ""


def figure_title(config):
    """The title of every figure of a run: the empirical formula of the crystal
    and the name of its lattice ("Au fcc", "C hex", "Si fcc"), or "cell" for
    explicit cell vectors. Used by write (through _save)."""
    formula = build_atoms(config.structure).get_chemical_formula(empirical=True)
    return f"{formula} {config.structure.bravais or 'cell'}"


def folder(config):
    """<run folder>/plots: where the plots of a run go."""
    return Path(config.run_folder) / "plots"


def write(config, records):
    """Draw every record; return the list of files written (Path).
    The old <prefix>_*.pdf of the folder are removed first."""
    out = folder(config)
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob(f"{config.prefix}_*.pdf"):
        old.unlink()
    files = []
    global _title
    _title = figure_title(config)
    with plt.rc_context(STYLE):
        for record in records:
            energy, pressure = (out / f"{config.prefix}_{record.phase}_{name}.pdf"
                                for name in NAMES[record.kind])
            if record.kind == "eos_fit":
                files += _eos(record, energy, pressure)
            else:
                files += _sweep(record, energy, pressure)
    return files


def _save(path, legend=True):
    """Grid, title (figure_title), legend (if anything is labelled), write the current
    figure, close it."""
    plt.grid(True)
    plt.title(_title)
    if legend:
        plt.legend()
    plt.savefig(path, bbox_inches="tight")
    plt.close()
    return Path(path)


def _min_span(span):
    """At least `span` on the y axis of the current figure, centred on what is
    drawn (references included): a quantity that hardly changes (the spacings
    of graphite, ~1e-5 A; a flat E(V)) is not blown up to fill the plot (user,
    2026-12-17). A larger range is left to matplotlib."""
    low, high = plt.ylim()
    if high - low < span:
        centre = (low + high) / 2
        plt.ylim(centre - span / 2, centre + span / 2)


def _label(value):
    """A sweep value as text: a cutoff (Ry) or a grid "n1×n2×n3"."""
    if isinstance(value, (tuple, list)):
        return "×".join(str(int(v)) for v in value)
    return f"{value:g} Ry"


def grid_form(grids):
    """The k-point grids of a sweep as one form in N, the first component:
    "N×N×N", "N×N×(N-8)" (graphite from 12×12×4). A sweep adds its step to
    all three components (config.KpointSweep), so each component differs from
    the first by a constant. None if it does not (the ticks then name every
    grid). Used by _sweep_x (user, 2026-12-17: N on the axis, the form in its
    label)."""
    offsets = {tuple(int(c) - int(g[0]) for c in g) for g in grids}
    if len(offsets) != 1:
        return None
    parts = [("N" if d == 0 else f"(N{d:+d})".replace("-", "−")) for d in offsets.pop()]
    return "×".join(parts)


def _sweep_x(record):
    """The x of a sweep: the cutoff (Ry), or N, the first component of the
    k-point grids, with their form in the axis label (grid_form); grids
    without one common form get their own names as tick labels."""
    if isinstance(record.values[0], (tuple, list)):
        form = grid_form(record.values)
        if form is not None:
            x = np.array([int(g[0]) for g in record.values])
            plt.xticks(x)
            plt.xlabel(f"k-point grid {form}")
        else:
            x = np.arange(len(record.values))
            plt.xticks(x, [_label(v) for v in record.values], rotation=45, ha="right")
            plt.xlabel("k-point grid")
    else:
        x = np.array(record.values, float)
        plt.xlabel("Energy cutoff (Ry)")
    return x


def _chosen(record, x, y, tolerance=None, unit=""):
    """The chosen point, larger and in red, and (tolerance given) the band of
    the convergence rule behind the chosen point and the later ones (user,
    2026-12-17: a point and a strip rather than a vertical line). y are the
    differences from the last point, and the rule (convergence.converged_index)
    asks each of them below the tolerance: the band is centred on the last
    point (0 here), from -tolerance to +tolerance (the user's choice).
    While the sweep is still extending: a note in the legend."""
    i = record.chosen
    if i is None:
        plt.plot([], [], " ", label="in progress: no point converged yet")
        return
    if tolerance is not None:
        pad = (x[-1] - x[0]) * 0.02 if len(x) > 1 else 0.5
        plt.fill_between([x[i] - pad, x[-1] + pad], -tolerance, tolerance,
                         color=REFERENCE, alpha=BAND_ALPHA, zorder=0, linewidth=0,
                         label=f"tolerance: {unit}")
    plt.scatter(x[i], y[i], s=130, color=CHOSEN, zorder=5,
                label=f"chosen: {_label(record.values[i])}")


def _sweep(record, energy_path, pressure_path):
    """dE_vs_* and dP_vs_* of a sweep (ecut or k-points): the differences from
    the last, most converged point, in absolute value (as the notebooks)."""
    files = []
    # energy per atom, eV (the record keeps meV/atom)
    plt.figure(figsize=FIGSIZE)
    x = _sweep_x(record)
    e = np.abs(np.array(record.energies) - record.energies[-1]) / 1000
    plt.plot(x, e, color=COLOR)
    plt.scatter(x, e, color=COLOR)
    _chosen(record, x, e, record.tolerance / 1000, f"{record.tolerance:g} meV/atom")
    plt.ylabel("Energy diff. (eV/atom)")
    files.append(_save(energy_path))
    # pressure, kbar
    if None not in record.pressures:
        plt.figure(figsize=FIGSIZE)
        x = _sweep_x(record)
        p = np.abs(np.array(record.pressures, float) - record.pressures[-1])
        plt.plot(x, p, color=COLOR)
        plt.scatter(x, p, color=COLOR)
        # the band only where the pressure counts (at V0, with volume_percent)
        ptol = record.pressure_tolerance
        _chosen(record, x, p, ptol, f"{ptol:.3g} kbar (B0 x volume_percent)" if ptol else "")
        plt.ylabel("Pressure diff. (kbar)")
        files.append(_save(pressure_path))
    return files


def _lattice(structure):
    """The lattice parameters of a structure as text: those of its lattice name
    (config.Structure.parameters: a; a and c; ...) or the lengths of its cell
    vectors. Used by _eos (the legend)."""
    if structure is None:
        return ""
    if structure.bravais is not None:
        lengths = {k: v for k, v in structure.parameters.items() if k in ("a", "b", "c")}
        return ", ".join(f"{k} = {v:.4f} Å" for k, v in lengths.items())
    a, b, c = build_atoms(structure).cell.lengths()
    return f"|a1| = {a:.4f}, |a2| = {b:.4f}, |a3| = {c:.4f} Å"


def _eos(record, energy_path, pressure_path):
    """E_vs_V and P_vs_V of one E(V)."""
    n = record.n_atoms
    v = np.array(record.values) / n
    fit = record.fit
    vv = np.linspace(v.min(), v.max(), 300)
    lattice = _lattice(record.structure)
    params = "" if fit is None else (
        f"Birch–Murnaghan fit\nE0 = {fit.e0 / n:.6f} eV/atom\nV0 = {fit.v0 / n:.4f} Å³/atom\n"
        f"B0 = {fit.b0:.2f} GPa, B0' = {fit.b0_prime:.3f}" + (f"\n{lattice} at V0" if lattice else ""))

    plt.figure(figsize=FIGSIZE)
    plt.scatter(v, np.array(record.energies) / n, color=COLOR)
    if fit is not None:
        plt.plot(vv, fit.energy(vv * n) / n, color=COLOR, label=params)
    else:
        plt.plot([], [], " ", label="the fit FAILED (see the log)")
    plt.xlabel("Volume (Å³/atom)")
    plt.ylabel("Energy (eV/atom)")
    _min_span(MIN_ENERGY_SPAN)
    files = [_save(energy_path)]

    plt.figure(figsize=FIGSIZE)
    plt.scatter(v, record.pressures, color=COLOR)
    if fit is not None:
        plt.plot(vv, fit.pressure(vv * n), color=COLOR, label=params)
    plt.xlabel("Volume (Å³/atom)")
    plt.ylabel("Pressure (kbar)")
    files.append(_save(pressure_path, legend=fit is not None))
    return files
