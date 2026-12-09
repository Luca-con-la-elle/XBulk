"""The plots of a run, as PNG and PDF (PDF for the thesis, PNG to look at quickly).

Every plot takes plain numbers, prepared by results.py from state.json, so
the plots can be redrawn at any time without the calculations:
"XBulk results file.yaml" after changing STYLE below.

    convergence_plot   cutoff or k-point sweep: dE (meV/atom) and P (kbar),
                       two panels, tolerance band, chosen point marked
    eos_plot           E(V) points, Birch-Murnaghan fit, V0; residuals below
    pressure_plot      P of pw.x and P = -dE/dV of the fit; their difference below
    verification_plot  the E(V) curves of the last verification round, overlaid

Design choices (from the data-visualization method used for this project):
one y scale per panel (energy and pressure are never on two axes of the same
panel: two panels instead); thin lines and markers; light, solid grid; text
always in the text colours, never in the series colours; a legend whenever
there are two or more series, with different marker shapes as a second cue
(the orange and aqua series have low contrast on white); categorical colours
in a fixed order, validated for colour-blind readers.

matplotlib.use("Agg") draws without a screen (the compute nodes have none).
Used by results.write_results.
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402  (after matplotlib.use)
import numpy as np  # noqa: E402

# ------------------------------------------------------------------- layout
# Change these values, then run "XBulk results file.yaml": every plot is redrawn.
STYLE = {
    # series colours, in this fixed order (validated: the first three pass
    # every colour-blindness check even when all series cross each other)
    "series": ("#257de0", "#f47230", "#00b894"),     # blue, orange, aqua
    "markers": ("o", "s", "^"),                       # second cue, same order
    "text": "#191919",                                # titles, labels, values
    "text_secondary": "#666666",                      # axes, ticks, notes
    "grid": "#e3e3e3",                                # hairline, solid
    "band": "#ececec",                                # tolerance band
    "surface": "#ffffff",
    "width": 6.0,                                     # inches (a thesis page ~ 6.3)
    "height": 4.0,                                    # one-panel figure
    "panel_height": 2.3,                              # each panel of a two-panel figure
    "font_size": 10,
    "line_width": 1.5,                                # points
    "marker_size": 5.5,                               # points
    "dpi": 200,                                       # PNG resolution
    "formats": ("png", "pdf"),
}


def _setup():
    """matplotlib defaults for every plot (rcParams: the global settings)."""
    s = STYLE
    plt.rcParams.update({
        "font.size": s["font_size"], "axes.titlesize": s["font_size"] + 1,
        "axes.labelsize": s["font_size"], "legend.fontsize": s["font_size"] - 1,
        "axes.edgecolor": s["text_secondary"], "axes.labelcolor": s["text"],
        "axes.titlecolor": s["text"], "text.color": s["text"],
        "xtick.color": s["text_secondary"], "ytick.color": s["text_secondary"],
        "axes.grid": True, "grid.color": s["grid"], "grid.linewidth": 0.6,
        "grid.linestyle": "-", "axes.axisbelow": True,
        "axes.spines.top": False, "axes.spines.right": False,
        "lines.linewidth": s["line_width"], "lines.markersize": s["marker_size"],
        "figure.facecolor": s["surface"], "axes.facecolor": s["surface"],
        "legend.frameon": False, "savefig.bbox": "tight",
    })


def _figure(panels):
    """A figure with one panel, or two stacked panels sharing the x axis."""
    _setup()
    if panels == 1:
        fig, ax = plt.subplots(figsize=(STYLE["width"], STYLE["height"]))
        return fig, [ax]
    fig, axes = plt.subplots(panels, 1, sharex=True,
                             figsize=(STYLE["width"], STYLE["panel_height"] * panels))
    return fig, list(axes)


def _save(fig, folder, name):
    """Write <folder>/<name>.png and .pdf; return the paths."""
    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    for fmt in STYLE["formats"]:
        path = folder / f"{name}.{fmt}"
        fig.savefig(path, dpi=STYLE["dpi"])
        paths.append(path)
    plt.close(fig)
    return paths


def _points(ax, x, y, slot=0, label=None, line=True):
    """A series: markers (with a ring of the surface colour, so they stay
    readable where they cross a line) joined by a thin line."""
    ax.plot(x, y, linestyle="-" if line else "none", color=STYLE["series"][slot],
            marker=STYLE["markers"][slot], markeredgecolor=STYLE["surface"],
            markeredgewidth=1.2, label=label, zorder=3)


# --------------------------------------------------------------- the plots

def convergence_plot(folder, name, title, x, ticks, energies, pressures, chosen,
                     energy_tol, pressure_tol, xlabel):
    """A convergence sweep: dE (meV/atom, relative to the last point) and P (kbar)
    against the parameter, in two panels. The band shows the tolerance around
    the points from the chosen one on (their spread must fit inside it).

    x: positions (cutoff in Ry, or the first number of the grid); ticks: the
    labels at those positions (None: the numbers themselves); chosen: index of
    the chosen point. Returns the written paths."""
    fig, (top, bottom) = _figure(2)
    for ax, values, tol, unit in ((top, energies, energy_tol, "meV/atom"),
                                  (bottom, pressures, pressure_tol, "kbar")):
        _points(ax, x, values)
        if chosen is not None:
            tail = values[chosen:]
            middle = (max(tail) + min(tail)) / 2
            ax.axhspan(middle - tol / 2, middle + tol / 2, color=STYLE["band"], zorder=1)
            ax.plot(x[chosen], values[chosen], "o", markersize=STYLE["marker_size"] * 2.2,
                    markerfacecolor="none", markeredgecolor=STYLE["text"], zorder=4)
        ax.set_ylabel(("ΔE" if ax is top else "P") + f" ({unit})")
    if chosen is not None:
        top.annotate(f"chosen: {ticks[chosen] if ticks else f'{x[chosen]:g} Ry'}",
                     (x[chosen], energies[chosen]), xytext=(8, 10),
                     textcoords="offset points", color=STYLE["text"])
        bottom.text(1.0, 1.02, f"band: ±{pressure_tol / 2:g} kbar, ±{energy_tol / 2:g} "
                    "meV/atom (tolerances)", transform=bottom.transAxes, ha="right",
                    va="bottom", color=STYLE["text_secondary"], fontsize=STYLE["font_size"] - 2)
    if ticks:
        bottom.set_xticks(x)
        bottom.set_xticklabels(ticks, rotation=45 if len(x) > 8 else 0)
    bottom.set_xlabel(xlabel)
    top.set_title(title)
    return _save(fig, folder, name)


def eos_plot(folder, volumes, energies, fit_volumes, fit_energies, v0, residuals, title):
    """E(V) per atom: the points, the fit and V0; residuals (meV/atom) below.
    volumes in Angstrom^3/atom; energies in eV/atom relative to E0."""
    fig, (top, bottom) = _figure(2)
    top.plot(fit_volumes, fit_energies, color=STYLE["text_secondary"], linewidth=1.0,
             label="Birch–Murnaghan fit", zorder=2)
    _points(top, volumes, energies, label="pw.x", line=False)
    top.axvline(v0, color=STYLE["text_secondary"], linewidth=0.8, linestyle="-", zorder=1)
    # label at mid height, right of the line: away from the minimum (bottom)
    # and from the legend (top right, where the curve is lower than on the left)
    top.annotate(f"V₀ = {v0:.3f} Å³", (v0, 0.55 * max(energies)), xytext=(6, 0),
                 textcoords="offset points", va="center", color=STYLE["text"])
    top.set_ylabel("E − E₀ (eV/atom)")
    top.legend(loc="upper right")
    top.set_title(title)
    bottom.axhline(0, color=STYLE["text_secondary"], linewidth=0.8)
    _points(bottom, volumes, residuals, line=False)
    bottom.set_ylabel("residual (meV/atom)")
    bottom.set_xlabel("V (Å³/atom)")
    return _save(fig, folder, "eos")


def pressure_plot(folder, volumes, pressures, fit_volumes, fit_pressures, deviation, title):
    """P(V): pw.x's pressure and P = -dE/dV of the fit; their difference below.
    The cross-check of PLAN.md, phase B."""
    fig, (top, bottom) = _figure(2)
    top.plot(fit_volumes, fit_pressures, color=STYLE["text_secondary"], linewidth=1.0,
             label="−dE/dV of the fit", zorder=2)
    _points(top, volumes, pressures, label="pw.x (stress)", line=False)
    top.axhline(0, color=STYLE["grid"], linewidth=0.8)
    top.set_ylabel("P (kbar)")
    top.legend(loc="upper right")
    top.set_title(title)
    bottom.axhline(0, color=STYLE["text_secondary"], linewidth=0.8)
    _points(bottom, volumes, deviation, line=False)
    bottom.set_ylabel("P(pw.x) − P(fit) (kbar)")
    bottom.set_xlabel("V (Å³/atom)")
    return _save(fig, folder, "pressure")


def verification_plot(folder, curves, title):
    """The E(V) curves of the last verification round, each relative to its
    own E0, so that shifts of V0 and of the curvature (B0) show. When the check
    passes the curves lie on top of each other by definition: the labels carry
    the changes of V0 and B0 (results.py puts them there).
    curves: [(label, volumes, energies, fit_volumes, fit_energies), ...], at most 3."""
    fig, (ax,) = _figure(1)
    for slot, (label, volumes, energies, fit_v, fit_e) in enumerate(curves[:3]):
        ax.plot(fit_v, fit_e, color=STYLE["series"][slot], linewidth=1.0, zorder=2)
        _points(ax, volumes, energies, slot=slot, label=label, line=False)
    ax.set_xlabel("V (Å³/atom)")
    ax.set_ylabel("E − E₀ (meV/atom)")
    ax.legend(loc="upper center")
    ax.set_title(title)
    return _save(fig, folder, "verification")


def fit_curve(fit, volumes, n=200):
    """Volumes from the smallest to the largest point, and the fit there:
    (volumes, energies eV, pressures kbar). fit is an eos.EosFit."""
    grid = np.linspace(min(volumes), max(volumes), n)
    return grid, fit.energy(grid), fit.pressure(grid)
