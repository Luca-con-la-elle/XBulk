"""The results file of a run: <run folder>/<prefix>_results.txt.

Written once, when the walk of workflow.py reaches its end (workflow.advance,
before "DONE" in the log). Plain text, for a person to read:
  1. the run: mode, crystal, pseudopotentials;
  2. the equilibrium at V0, from the Birch-Murnaghan fit: V0, E0, B0, B0' with
     their errors, and the lattice parameters and atoms of the structure at V0
     (the result of the calculations at V0; for mode scf the input cell scaled);
  3. the errors of the fit compared with the convergence tolerances: rms of
     the energies (meV/atom) with energy_meV_atom, largest difference between
     pw.x's pressure and the fit's with pressure_kbar. Only reported: what to
     do with it is the user's choice;
  4. the E(V) points;
  5. every convergence parameter: cutoff, ecutrho and dual (with what the
     pseudopotential files suggest: upf_note), grid and its spacings, the most
     converged values computed, tolerances, max_extra, pw.x thresholds, passes.

The UPF files are read here and only here, and only for the note on dual
(decision of 2026-12-12): nothing of the calculation depends on them.
"""

import re
import time

from .config import ANGLES
from .kpoints import spacings
from .structure import build_atoms

# Usual ecutrho / ecutwfc per kind of pseudopotential (UPF pseudo_type).
USUAL_DUAL = {"NC": "4", "SL": "4", "US": "8-12", "PAW": "8-12"}


def upf_note(path):
    """What a UPF file says about its cutoffs, in one line: its kind
    (pseudo_type, or the old UPF v1 header) with the usual dual, and the
    suggested cutoffs if the file gives them ("Suggested minimum cutoff for
    wavefunctions / charge density" of PP_INFO, else wfc_cutoff / rho_cutoff
    of PP_HEADER when wfc_cutoff is there and > 0). Used by write."""
    try:
        text = path.read_text(errors="replace")
    except OSError as error:
        return f"{path.name}: not readable ({error.strerror})"
    kind = re.search(r'pseudo_type\s*=\s*"\s*(\w+)', text)
    if kind is None:                                   # UPF v1: "  US  ..." in PP_HEADER
        kind = re.search(r"<PP_HEADER>\s*\n.*\n\s*(NC|US|PAW|SL)\b", text)
    kind = kind[1].upper() if kind else "?"
    note = f"{path.name}: {kind}"
    if kind in USUAL_DUAL:
        note += f" (usual dual {USUAL_DUAL[kind]})"
    wfc = re.search(r"Suggested minimum cutoff for wavefunctions:\s*([\d.]+)", text)
    rho = re.search(r"Suggested minimum cutoff for charge density:\s*([\d.]+)", text)
    if wfc is None:
        header_wfc = re.search(r'wfc_cutoff\s*=\s*"\s*([-+\d.eEdD]+)', text)
        header_rho = re.search(r'rho_cutoff\s*=\s*"\s*([-+\d.eEdD]+)', text)
        if header_wfc and float(header_wfc[1].replace("D", "e")) > 0:
            wfc, rho = header_wfc, header_rho
    if wfc is None:
        return note + "; no suggested cutoffs in the file"
    ecut = float(wfc[1].replace("D", "e"))
    note += f"; suggested ecutwfc {ecut:g} Ry"
    if rho is not None:
        ecutrho = float(rho[1].replace("D", "e"))
        note += f", ecutrho {ecutrho:g} Ry (dual {ecutrho / ecut:.1f})"
    return note


def _check(value, tolerance):
    """"within" or "ABOVE" a tolerance."""
    return "within" if abs(value) <= tolerance else "ABOVE"


def text(config, result):
    """The text of the results file (see the module docstring). Used by write."""
    fit, n = result.fit, result.n_atoms
    structure = result.structure
    atoms = build_atoms(structure)
    out = []
    add = out.append
    add(f"XBulk results: {config.prefix}    ({time.strftime('%Y-%m-%d %H:%M')})")
    add(f"input: {config.source}")
    add(f"mode: {config.mode}    spin: {config.spin}    atoms per cell: {n}")
    add("pseudopotentials: " + ", ".join(f"{e} {config.pseudos[e]}" for e in config.elements)
        + f"  (folder {config.pseudo_dir})")

    add("\n== Equilibrium (Birch-Murnaghan fit) ==")
    add(f"V0  = {fit.v0:.4f} +- {fit.v0_error:.4f} A^3 per cell"
        f"   ({fit.v0 / n:.4f} A^3/atom)")
    add(f"E0  = {fit.e0:.6f} +- {fit.e0_error:.6f} eV per cell   ({fit.e0 / n:.6f} eV/atom)")
    add(f"B0  = {fit.b0:.2f} +- {fit.b0_error:.2f} GPa")
    add(f"B0' = {fit.b0_prime:.3f} +- {fit.b0_prime_error:.3f}")
    if not fit.inside:
        add("NOTE: V0 is outside the computed volumes (an extrapolation): choose a centre "
            "closer to it")
    add("structure at V0:")
    if structure.bravais is not None:
        add(f"  bravais {structure.bravais}: " + ", ".join(
            f"{k} = {v:.3f} deg" if k in ANGLES else f"{k} = {v:.5f} A"
            for k, v in structure.parameters.items()))
    add("  primitive vectors (A):")
    for row in atoms.cell.array:
        add("    " + "  ".join(f"{x:12.6f}" for x in row))
    add("  atoms (crystal coordinates):")
    for symbol, x in zip(atoms.get_chemical_symbols(), atoms.get_scaled_positions()):
        add(f"    {symbol:3s}" + "".join(f"{c:12.6f}" for c in x))

    rms = fit.rms / n
    deviation = max(abs(d) for d in result.deviation)
    add("\n== Errors of the fit vs the convergence tolerances ==")
    add(f"rms of E - E_fit:        {rms:8.4f} meV/atom   tolerance {config.energy_tol:g}"
        f"   {_check(rms, config.energy_tol)}")
    add(f"largest |P_pw - P_fit|:  {deviation:8.4f} kbar       tolerance {config.pressure_tol:g}"
        f"   {_check(deviation, config.pressure_tol)}")

    add("\n== E(V) points ==")
    add(f"{'V (A^3/cell)':>14s} {'E (eV/cell)':>16s} {'P (kbar)':>10s} {'P - P_fit':>10s}")
    for v, e, p, d in sorted(zip(result.volumes, result.energies, result.pressures,
                                 result.deviation)):
        add(f"{v:14.4f} {e:16.6f} {p:10.3f} {d:10.3f}")

    add("\n== Convergence parameters ==")
    add(f"ecutwfc  = {result.ecut:g} Ry   (most converged computed: {result.ecut_max:g} Ry)")
    add(f"ecutrho  = {config.dual * result.ecut:g} Ry   (dual = {config.dual:g}, your choice)")
    for element in config.elements:
        add(f"  note: {upf_note(config.pseudo_dir / config.pseudos[element])}")
    grid = " ".join(str(k) for k in result.kpoints)
    best = " ".join(str(k) for k in result.kpoints_max)
    add(f"k-points = {grid}, no shift   (most converged computed: {best})")
    add("  spacings at V0: " + ", ".join(f"{s:.4f}" for s in
                                         spacings(atoms.cell.array, result.kpoints))
        + " 1/A")
    add(f"tolerances: {config.energy_tol:g} meV/atom, {config.pressure_tol:g} kbar;"
        f"  max_extra = {config.max_extra}")
    add("pw.x thresholds: " + "; ".join(
        f"{group}: " + ", ".join(f"{k} = {v:g}" for k, v in values.items())
        for group, values in config.thresholds.items()))
    add(f"E(V): {config.eos_points} points, volume_range {config.volume_range:g}")
    add(f"passes: relax {result.relax_passes}, E(V) {result.eos_passes}"
        "   (more than 1: the convergence was lost and found again)")
    if config.qe:
        add("qe settings: " + "; ".join(
            f"{namelist}: " + ", ".join(f"{k} = {v}" for k, v in values.items())
            for namelist, values in config.qe.items()))
    return "\n".join(out) + "\n"


def results_path(config):
    """<run folder>/<prefix>_results.txt."""
    return config.run_folder / f"{config.prefix}_results.txt"


def write(config, result):
    """Write the results file and return its path. Used by workflow.advance."""
    path = results_path(config)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text(config, result))
    return path

