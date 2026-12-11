"""The results of a run, from state.json: results.json, CSV tables, plots.

Everything is read from the state (energies, pressures, volumes, cells and
fits are stored there when the outputs are collected): nothing is computed
again and no output is read again, so the results can be rewritten at any
time. Written to <run folder>/results/:

    results.json            the summary: choices, E(V) fit, verification, cell at V0
    cutoff.csv, kpoints.csv one row per calculation of the convergence sweeps
    eos_<sweep>.csv         one row per volume of every E(V) sweep
    cutoff, kpoints, eos, pressure, verification (.png and .pdf)   plotting.py

When: orchestrator.advance writes them when the run ends ("done") or stops,
and "XBulk results file.yaml" (cli.py) writes them again, e.g. after a change
of plotting.STYLE.
"""

import csv
import json
import logging
from datetime import datetime

import numpy as np
from ase.units import Bohr

from . import plotting
from .config import ANGLES
from .phases import (current_parameters, describe, eos_kind, final_parameters, fit_sweep,
                     phase_calculations, sweep_calculations)

log = logging.getLogger("XBulk")

FOLDER = "results"


def results_folder(config):
    return config.run_folder / FOLDER


def _atoms(config):
    return len(config.structure.positions)


def _with_bohr(parameters):
    """{"a": 4.08} -> {"a": 4.08, "a_bohr": 7.71}: lengths also in bohr."""
    if not isinstance(parameters, dict):
        return {"cell_vectors": [list(v) for v in parameters]}
    result = dict(parameters)
    for key, value in parameters.items():
        if key not in ANGLES:
            result[f"{key}_bohr"] = value / Bohr
    return result


def build(config, state):
    """The content of results.json (plain data). Parts that do not exist yet
    (e.g. no E(V) fit while the run is still in the k-point sweep) are None."""
    n = _atoms(config)
    data = {"prefix": state["prefix"], "phase": state["phase"],
            "stop_reason": state["stop_reason"], "yaml": state["yaml"],
            "written": datetime.now().isoformat(timespec="seconds"),
            "atoms_per_cell": n, "convergence": {}, "eos": None, "sweeps": {},
            "verification": state["verification"], "cell_at_v0": None,
            "pass": state.get("pass", 1), "rechecks": state.get("rechecks", []),
            # file and sha256 of each pseudopotential used (orchestrator._new_state)
            "pseudos": state.get("pseudos", {})}
    for phase in ("cutoff", "kpoints"):
        done = [c for c in phase_calculations(state, phase) if c["status"] == "done"]
        if done:
            key = "ecutwfc" if phase == "cutoff" else "kpoints"
            data["convergence"][phase] = {
                "chosen": state["chosen"][key], "computed": [describe(c) for c in done],
                "energy_tol_meV_atom": config.energy_tol, "pressure_tol_kbar": config.pressure_tol}
    for key, sweep in state["eos"].items():
        if sweep["fit"]:
            data["sweeps"][key] = sweep["fit"]
    main = state.get("main")
    if main and state["eos"].get(main["sweep"], {}).get("fit"):
        fit = state["eos"][main["sweep"]]["fit"]
        ecutwfc, kpoints = current_parameters(state)
        deviation = state["eos"][main["sweep"]]["deviation"] or [0.0]
        data["eos"] = {
            "sweep": main["sweep"], "ecutwfc": ecutwfc, "kpoints": list(kpoints),
            "calculation": eos_kind(config), "fit_per_cell": fit,
            "per_atom": {"v0": fit["v0"] / n, "v0_error": fit["v0_error"] / n,
                         "e0": fit["e0"] / n, "e0_error": fit["e0_error"] / n},
            "b0_GPa": fit["b0"], "b0_error_GPa": fit["b0_error"],
            "b0_prime": fit["b0_prime"], "b0_prime_error": fit["b0_prime_error"],
            "max_pressure_deviation_kbar": float(np.abs(deviation).max())}
        if state["phase"] in ("final", "done") or "final" in state["structures"]:
            cell = final_parameters(config, state)
            data["cell_at_v0"] = {"source": cell["source"],
                                  "parameters": _with_bohr(cell["parameters"]),
                                  "interpolated": _with_bohr(cell["interpolated"])
                                  if cell["interpolated"] else None}
    return data


# ---------------------------------------------------------------- tables

def _write_csv(path, header, rows):
    """A CSV table (comma separated, one header line). csv.writer quotes texts
    that contain commas; newline="" is what the csv module wants."""
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)
    return path


def _convergence_table(state, phase, folder):
    calcs = [c for c in phase_calculations(state, phase) if c["status"] == "done"]
    if not calcs:
        return []
    last = calcs[-1]["energy"]
    rows = [[c["index"], describe(c), c["ecutwfc"], "x".join(str(k) for k in c["kpoints"]),
             f"{c['energy']:.8f}", f"{(c['energy'] - last) * 1000:.4f}", f"{c['pressure']:.2f}",
             c["restarts"], c.get("reused") or ""] for c in calcs]
    # reused_from: the calculation whose result was copied (phases.add_calculation)
    return [_write_csv(folder / f"{phase}.csv",
                       ["index", "value", "ecutwfc_Ry", "kpoints", "energy_eV_atom",
                        "dE_meV_atom_vs_last", "pressure_kbar", "restarts", "reused_from"], rows)]


def _eos_table(config, state, key, folder):
    calcs = [c for c in sweep_calculations(state, key) if c["status"] == "done"]
    if not calcs:
        return []
    n = _atoms(config)
    fit_data = state["eos"][key]["fit"]
    fit = fit_sweep(state, key)[0] if fit_data else None
    rows = []
    for c in calcs:
        row = [f"{c['volume_factor']:.6f}", f"{c['volume']:.6f}", f"{c['volume'] / n:.6f}",
               f"{c['energy_total']:.8f}", f"{c['energy_total'] / n:.8f}", f"{c['pressure']:.2f}",
               c.get("reused") or ""]
        if fit:
            p_fit = float(fit.pressure(c["volume"]))
            row += [f"{p_fit:.2f}", f"{c['pressure'] - p_fit:.2f}",
                    f"{(c['energy_total'] - float(fit.energy(c['volume']))) / n * 1000:.4f}"]
        rows.append(row)
    header = ["volume_factor", "volume_A3", "volume_A3_atom", "energy_eV", "energy_eV_atom",
              "pressure_kbar", "reused_from"]
    if fit:
        header += ["pressure_fit_kbar", "pressure_minus_fit_kbar", "residual_meV_atom"]
    return [_write_csv(folder / f"eos_{key}.csv", header, rows)]


# ----------------------------------------------------------------- plots

def _plots(config, state, folder):
    paths = []
    for phase, xlabel in (("cutoff", "ecutwfc (Ry)"), ("kpoints", "k-point grid")):
        calcs = [c for c in phase_calculations(state, phase) if c["status"] == "done"]
        if len(calcs) < 2:
            continue
        key = "ecutwfc" if phase == "cutoff" else "kpoints"
        chosen_value = state["chosen"][key]
        chosen = next((i for i, c in enumerate(calcs) if c[key] == chosen_value), None)
        x = [c["ecutwfc"] if phase == "cutoff" else c["kpoints"][0] for c in calcs]
        ticks = None if phase == "cutoff" else [describe(c) for c in calcs]
        last = calcs[-1]["energy"]
        paths += plotting.convergence_plot(
            folder, phase, f"{state['prefix']}: {phase} convergence", x, ticks,
            [(c["energy"] - last) * 1000 for c in calcs], [c["pressure"] for c in calcs],
            chosen, config.energy_tol, config.pressure_tol, xlabel)

    main = state.get("main")
    if not (main and state["eos"].get(main["sweep"], {}).get("fit")):
        return paths
    n = _atoms(config)
    fit, calcs = fit_sweep(state, main["sweep"])
    volumes = np.array([c["volume"] for c in calcs])
    grid, energy, pressure = plotting.fit_curve(fit, volumes)
    title = (f"{state['prefix']}: E(V) at {main['ecutwfc']:g} Ry, "
             f"{'x'.join(str(k) for k in main['kpoints'])}")
    energies = np.array([c["energy_total"] for c in calcs])
    paths += plotting.eos_plot(folder, volumes / n, (energies - fit.e0) / n, grid / n,
                               (energy - fit.e0) / n, fit.v0 / n,
                               (energies - fit.energy(volumes)) / n * 1000, title)
    pressures = np.array([c["pressure"] for c in calcs])
    paths += plotting.pressure_plot(folder, volumes / n, pressures, grid / n, pressure,
                                    pressures - fit.pressure(volumes), title)

    if main.get("targets") and all(state["eos"][k]["fit"] for k in main["targets"].values()):
        labels = {"main": "main", "ecutwfc": f"cutoff + {config.ecutwfc.step:g} Ry",
                  "kpoints": f"k-points + {config.kpoints.step}"}
        # the changes of V0 and B0 found in this round (phases._decide_round)
        last = state["verification"][-1] if state["verification"] else {}
        for role in ("ecutwfc", "kpoints"):
            if role in last and last["main"] == main["targets"]["main"]:
                r = last[role]
                # ± the noise of the difference (phases.compare_fits), if known
                sv = f" ± {r['sigma_V0_percent']:.3f}" if "sigma_V0_percent" in r else ""
                sb = f" ± {r['sigma_B0_percent']:.2f}" if "sigma_B0_percent" in r else ""
                labels[role] += (f": ΔV₀ {r['dV0_percent']:.3f}{sv} %, "
                                 f"ΔB₀ {r['dB0_percent']:.2f}{sb} %")
        curves = []
        for role, key in main["targets"].items():
            f, cs = fit_sweep(state, key)
            v = np.array([c["volume"] for c in cs])
            e = np.array([c["energy_total"] for c in cs])
            g, ge, _ = plotting.fit_curve(f, v)
            curves.append((f"{labels[role]} ({key})", v / n, (e - f.e0) / n * 1000, g / n,
                           (ge - f.e0) / n * 1000))
        paths += plotting.verification_plot(
            folder, curves, f"{state['prefix']}: verification, round {main['round']}")
    return paths


# ------------------------------------------------------------------ entry

def write_results(config, state):
    """Write results.json, the CSV tables and the plots; return the paths.
    A plot that fails does not stop anything: it is reported in the log.
    Used by orchestrator.advance (end or stop of a run) and cli.py ("XBulk results")."""
    folder = results_folder(config)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "results.json"
    path.write_text(json.dumps(build(config, state), indent=1))
    paths = [path]
    for phase in ("cutoff", "kpoints"):
        paths += _convergence_table(state, phase, folder)
    for key in state["eos"]:
        paths += _eos_table(config, state, key, folder)
    try:
        paths += _plots(config, state, folder)
    except Exception as error:                  # a plot must never stop a run
        log.warning("plots not written: %s", error)
    log.info("results written in %s (%d files)", folder, len(paths))
    return paths


def summary_text(config, state):
    """A short summary for the screen ("XBulk results")."""
    data = build(config, state)
    lines = [f"run {data['prefix']}: phase {data['phase']}"
             + (f" (STOPPED: {data['stop_reason']})" if data["stop_reason"] else "")]
    for r in data["rechecks"]:
        lines.append(f"recheck {r['where']}: volume {r['volume_change_percent']:.2f} %, k-spacing "
                     f"{r['spacing_change_percent']:.2f} % -> convergence repeated (pass {r['new_pass']})")
    for phase, c in data["convergence"].items():
        chosen = c["chosen"]
        if isinstance(chosen, list):
            chosen = "x".join(str(k) for k in chosen)
        elif chosen is not None:
            chosen = f"{chosen:g} Ry"
        lines.append(f"{phase}: {chosen or 'not converged yet'} "
                     f"(computed {c['computed'][0]} ... {c['computed'][-1]})")
    eos = data["eos"]
    if eos:
        p = eos["per_atom"]
        lines.append(f"E(V) at {eos['ecutwfc']:g} Ry, {'x'.join(str(k) for k in eos['kpoints'])} "
                     f"({eos['calculation']}): V0 = {p['v0']:.4f} +- {p['v0_error']:.4f} A^3/atom, "
                     f"B0 = {eos['b0_GPa']:.1f} +- {eos['b0_error_GPa']:.1f} GPa, "
                     f"B0' = {eos['b0_prime']:.2f} +- {eos['b0_prime_error']:.2f}, "
                     f"|P_pw.x - P_fit| <= {eos['max_pressure_deviation_kbar']:.2f} kbar")
    cell = data["cell_at_v0"]
    if cell and "cell_vectors" not in cell["parameters"]:
        values = ", ".join(f"{k} = {v:.4f}" for k, v in cell["parameters"].items())
        lines.append(f"cell at V0 ({cell['source']}): {values}")
    return "\n".join(lines)
