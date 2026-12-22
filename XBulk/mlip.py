"""The engine mlip (user, 2026-12-22): the calculations of a run computed by a
machine-learning interatomic potential (a MACE foundation model) through ASE,
instead of pw.x.

The rest of XBulk does not change: the workflow writes an input per calculation,
submits the group, and reads an output that becomes the same parser.PwOutput as
a pw.x output. Only who computes energy, forces and stress changes:

    <run>/<phase>/<name>/<name>.json   the input  (write_input, by the workflow)
    <run>/<phase>/<name>/<name>.mlo    the output (compute, in the job; JSON)

The job runs "<python of XBulk's venv> -m XBulk.mlip" (main, the main of this
module; the line is written by XBulk in job.sh, never by the user, and it is no
command of the CLI: the user only ever types "XBulk run"), which runs compute
for ALL the calculations
of a group in one process: the model is loaded once (seconds) and each
calculation takes seconds. Never on the login node.

The physics (the user's rules of 2026-12-22):
- what the model gives is used as it is: its limits (training, softening of the
  potential energy surface) are not corrected;
- the magnetism is ignored (config.load_config sets spin "none"); tags are
  kept in the names of the atoms, but the model sees only the element;
- the same convergence criteria as pw.x (converged): every force component below
  forc_conv_thr, the change of energy of the last step below etot_conv_thr, and
  for a vc-relax every component of the stress below press_conv_thr (vc-relax
  'shape': its deviatoric part, the volume is fixed). ASE's optimizers know only
  a force threshold (fmax), so the loop is written here, step by step;
- the symmetry is kept during relax and vc-relax, as pw.x does: ASE's FixSymmetry
  symmetrizes forces and stress with the space group found by spglib at the start;
- the isolated atom of the cohesive energy is ONE atom without a cell (pbc
  False): no neighbour within the cutoff of the model, so its energy is the
  model's reference E0 of the element; no box (config.REQUIRED_MLIP).

The kinds of calculation are pw.x's (qe_input.CALCULATIONS):
  scf             one evaluation of energy, forces, stress at the given geometry
  relax           the atoms move, the cell is fixed
  vc-relax        atoms and cell move (FrechetCellFilter, target pressure 0)
  vc-relax-shape  atoms and the shape of the cell move, the volume is fixed
                  (FrechetCellFilter with constant_volume)

Units: ASE's, eV and Angstrom; the pressure in kbar with pw.x's sign (positive =
compressed: the crystal wants to expand), P = -tr(stress_ASE) / 3, because ASE's
stress is (1/V) dE/d(strain) and pw.x prints minus that.

Backends (config.MLIP_DEFAULTS): "ase", here; "torchsim" (the group in one batch
on the GPU) is planned: until then its calculations end with an error.

Who uses this module: workflow.Replay (calculation_name, write_input, read_output,
OUTPUT), the job through "python -m XBulk.mlip" (main), output.cost_lines
(run_interval), output.model_record (OUTPUT) and output.mlip_text (criteria).
Tests: tests/test_mlip.py (with ASE's EMT instead of a MACE model).
"""

import hashlib
import json
import os
import time
from dataclasses import asdict
from datetime import datetime
from importlib import metadata
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.units import GPa, Bohr, Ry

from .config import EMT_MODEL
from .parser import PwOutput
from .qe_input import CALCULATIONS, DEFAULTS, cell_label

INPUT = ".json"                 # suffix of the input of a calculation
OUTPUT = ".mlo"                 # suffix of its output ("ML output", JSON)

# ase.units.GPa is 1 GPa in eV/A^3, so stress / GPa is in GPa and x 10 in kbar
KBAR = 10 / GPa                 # eV/A^3 -> kbar (1 eV/A^3 = 1602.18 kbar)
FORCE = Ry / Bohr               # Ry/bohr -> eV/A (25.711)

# The optimizers of the backend "ase" (config.MLIP_DEFAULTS, optimizer)
OPTIMIZERS = ("bfgs", "fire")


# ------------------------------------------------------------------ names, inputs

def calculation_name(config, calculation, volume_factor=1.0, atom=None):
    """Name of one calculation of the engine mlip: folder and file names, as
    qe_input.calculation_name for pw.x, without cutoff and k-points (there are
    none):
      crystal:  <prefix>_mlip_<cell>[_relax|_vc-relax|_vc-relax-shape]
                (qe_input.cell_label: the cell at this volume)
      atom:     <prefix>_atom_<element>_mlip   (one atom, no cell)
    The model and its settings are not in the name: they are the same for the
    whole run (a new model needs a new prefix, as any change of qe with pw.x).
    Used by workflow.Replay.name."""
    if calculation not in CALCULATIONS:
        raise ValueError(f"calculation must be one of {CALCULATIONS}, got {calculation!r}")
    if atom is not None:
        return f"{config.prefix}_atom_{atom}_mlip"
    suffix = "" if calculation == "scf" else f"_{calculation}"
    return f"{config.prefix}_mlip_{cell_label(config.structure, volume_factor)}{suffix}"


def criteria(config):
    """The convergence criteria of a relax, from the user's thresholds (the same
    numbers as for pw.x, converted to eV and Angstrom) and qe.control.nstep (the
    most steps, default qe_input.DEFAULTS). Used by write_input and
    output.mlip_text."""
    relax = config.thresholds["relax"]
    nstep = config.qe.get("control", {}).get("nstep", DEFAULTS["control"]["nstep"])
    return {
        "fmax": relax["forc_conv_thr"] * FORCE,           # eV/A, every force component
        "etot": relax["etot_conv_thr"] * Ry,              # eV, energy change of the last step
        "press": config.thresholds["vc_relax"]["press_conv_thr"],   # kbar, stress components
        "max_steps": int(nstep),
    }


def write_input(path, config, kind, atoms, labels):
    """Write the input of one calculation (<name>.json) and return its path.

    atoms:  ASE Atoms, the starting geometry (structure.build_atoms for the
            crystal; Atoms(element) without a cell for an isolated atom)
    labels: the name of each atom as in the input, tags included ("Fe1"):
            written back in the output, so that the workflow can check them
    The file has everything compute needs (it does not read the YAML): the
    geometry, the kind, the criteria (criteria) and the model (config.Mlip).
    Used by workflow.Replay._submit."""
    if kind not in CALCULATIONS:
        raise ValueError(f"kind must be one of {CALCULATIONS}, got {kind!r}")
    periodic = bool(atoms.pbc.any())
    data = {
        "kind": kind,
        "labels": list(labels),
        "symbols": atoms.get_chemical_symbols(),
        "positions": atoms.positions.tolist(),           # Cartesian, Angstrom
        "cell": atoms.cell.array.tolist() if periodic else None,
        "pbc": periodic,
        **criteria(config),
        "model": asdict(config.mlip),                     # dataclass -> dict
    }
    path = Path(path)
    path.write_text(json.dumps(data, indent=1))
    return path


# ------------------------------------------------------------------ the model

def resolve_device(choice):
    """"auto" -> "cuda" if torch sees a GPU (the job asked for one: the gres of
    mlip.cluster), else "cpu"; "cuda" and "cpu" as they are. Used by
    make_calculator."""
    if choice != "auto":
        return choice
    try:
        import torch
    except ImportError:                    # no torch: EMT only, the CPU anyway
        return "cpu"
    return "cuda" if torch.cuda.is_available() else "cpu"


def make_calculator(model):
    """The ASE calculator of a model (the "model" entry of an input: config.Mlip
    as a dict) and the device it runs on. EMT_MODEL: ASE's EMT (tests). Otherwise
    mace_mp, which takes a model file or the name of a foundation model, with the
    precision, the device and the D3 correction of the input. Imported here:
    mace and torch are installed only where the calculations run (pyproject,
    extra mlip). Used by compute."""
    if model["backend"] != "ase":
        raise ValueError(f"backend {model['backend']}: not written yet (planned)")
    if model["model"] == EMT_MODEL:
        from ase.calculators.emt import EMT
        return EMT(), "cpu"
    from mace.calculators import mace_mp
    device = resolve_device(model["device"])
    return mace_mp(model=model["model"], device=device, default_dtype=model["dtype"],
                   dispersion=model["dispersion"]), device


def model_info(model, device):
    """What identifies the model in every output: its settings, the device, the
    sha256 of the model file (a name of mace_mp has none: None), the versions of
    the libraries. Used by compute."""
    path = Path(model["model"])
    digest = None
    if path.is_file():
        sha = hashlib.sha256()
        with path.open("rb") as file:
            # iter(callable, sentinel): read 1 MB at a time until b"" (end of file)
            for block in iter(lambda: file.read(1 << 20), b""):
                sha.update(block)
        digest = sha.hexdigest()
    versions = {}
    for package in ("ase", "mace-torch", "torch", "spglib"):
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = None
    return {**model, "device": device, "sha256": digest, "versions": versions}


# ------------------------------------------------------------------ one calculation

def qe_stress(atoms, kind):
    """The stress of atoms in kbar with pw.x's sign (minus ASE's), 3x3, and the
    part of it that a relax of this kind must bring below press_conv_thr: all of
    it for vc-relax, the deviatoric part (trace removed) for vc-relax-shape
    (the volume is fixed: the pressure stays). Used by converged and run."""
    stress = -atoms.get_stress(voigt=False) * KBAR
    if kind == "vc-relax-shape":
        return stress, stress - np.trace(stress) / 3 * np.eye(3)
    return stress, stress


def converged(atoms, kind, energies, data):
    """(converged?, why not) of a relax after len(energies) - 1 steps, with
    pw.x's criteria (module docstring): every force component <= fmax; after
    at least one step the last energy change <= etot (pw.x compares two ionic
    steps too); for a vc-relax every component of the stress (or of its
    deviatoric part, qe_stress) <= press. The forces are the ones the
    optimizer sees (FixSymmetry applied). Used by run."""
    force = float(np.abs(atoms.get_forces()).max()) if len(atoms) else 0.0
    why = [f"max force {force:.2e} eV/A (fmax {data['fmax']:.2e})"]
    ok = force <= data["fmax"]
    if len(energies) > 1:
        change = abs(energies[-1] - energies[-2])
        ok = ok and change <= data["etot"]
        why.append(f"last energy change {change:.2e} eV (etot {data['etot']:.2e})")
    if kind.startswith("vc-relax"):
        cell = float(np.abs(qe_stress(atoms, kind)[1]).max())
        ok = ok and cell <= data["press"]
        why.append(f"max stress {cell:.2f} kbar (press_conv_thr {data['press']})")
    return ok, ", ".join(why)


def run(data, calculator):
    """One calculation (an input of write_input as a dict) with an ASE calculator;
    returns the dict of results written in the output (compute).

    scf: one evaluation. relax / vc-relax / vc-relax-shape: FixSymmetry on the
    atoms (pw.x keeps the symmetry too), the cell through FrechetCellFilter for
    the vc-relax (constant_volume for 'shape'), and the optimizer of the input
    (BFGS or FIRE) one step at a time until converged, at most max_steps steps
    (pw.x's nstep). The energy of every step is kept: the first is the
    starting geometry (XSurf's relaxation energy needs it), the last the result.
    An isolated atom (no cell) has no stress: pressure 0 (nothing to compress)."""
    from ase.constraints import FixSymmetry
    from ase.filters import FrechetCellFilter
    from ase.optimize import BFGS, FIRE

    kind = data["kind"]
    atoms = Atoms(data["symbols"], positions=data["positions"], cell=data["cell"],
                  pbc=data["pbc"])
    atoms.calc = calculator
    energies = [float(atoms.get_potential_energy())]
    steps, done, detail = 0, None, None
    if kind != "scf":
        atoms.set_constraint(FixSymmetry(atoms))
        # what the optimizer moves: the atoms, or atoms + cell (the filter)
        target = atoms if kind == "relax" else FrechetCellFilter(
            atoms, constant_volume=kind == "vc-relax-shape")
        optimizer = {"bfgs": BFGS, "fire": FIRE}[data["model"]["optimizer"]]
        opt = optimizer(target, logfile=None)
        for steps in range(data["max_steps"] + 1):
            done, detail = converged(atoms, kind, energies, data)
            if done or steps == data["max_steps"]:
                break
            opt.step()
            energies.append(float(atoms.get_potential_energy()))
        detail = None if done else f"not converged in {steps} steps: {detail}"
    periodic = data["pbc"]
    if periodic:
        stress, _ = qe_stress(atoms, kind)
        pressure = float(np.trace(stress) / 3)
    else:
        stress, pressure = None, 0.0
    return {
        "kind": kind,
        "finished": True,
        "error": None,
        "converged": done,                   # None for an scf
        "detail": detail,                    # why the relax did not converge, or None
        "steps": steps,
        "energies": energies,                # eV, one per geometry
        "pressure": pressure,                # kbar, pw.x's sign
        "stress": None if stress is None else stress.tolist(),    # kbar, pw.x's sign
        "volume": float(atoms.get_volume()) if periodic else None,
        "n_atoms": len(atoms),
        "cell": atoms.cell.array.tolist() if periodic else None,
        # final positions in crystal coordinates (not wrapped into the cell, as
        # pw.x), with the labels of the input (tags)
        "positions": ([[label, list(map(float, x))] for label, x in
                       zip(data["labels"], atoms.get_scaled_positions(wrap=False))]
                      if periodic else None),
    }


def _write(path, data):
    """Write a JSON file in one go: first a temporary file, then a rename (atomic
    on one filesystem), so that a reader never sees half an output."""
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(data, indent=1))
    os.replace(temporary, path)


def compute(folder, names, calculator=None, out=print):
    """Compute the calculations `names` of one group, in the phase folder `folder`
    (each one in <folder>/<name>/<name>.json, written by write_input), and write
    <name>.mlo next to each input, as soon as it is done (a job killed later
    keeps the ones already done).

    The model is the one of the first input (the same for the whole run) and is
    loaded once (make_calculator); calculator: an ASE calculator to use instead
    (the tests). Every calculation in its own try: an error (an element unknown
    to the model, a crash of the optimizer) becomes the "error" of its output and
    the others go on; the workflow reports it as FAILED. If the model cannot be
    loaded every output gets that error. out: where the one-line report of each
    calculation goes (the job's output, slurm-<job>_0.out).
    Used by main, the job ("python -m XBulk.mlip")."""
    folder = Path(folder)
    inputs = {name: json.loads((folder / name / f"{name}{INPUT}").read_text())
              for name in names}
    model = inputs[names[0]]["model"]
    started = datetime.now()
    try:
        if calculator is None:
            calculator, device = make_calculator(model)
        else:
            device = "given"
        info, failure = model_info(model, device), None
    except Exception as error:              # every output says why
        info, failure = {**model, "device": None}, f"{type(error).__name__}: {error}"
    out(f"model {model['model']} on {info['device']} ({datetime.now() - started} to load)")
    for name in names:
        data = inputs[name]
        begin, clock = datetime.now(), time.perf_counter()
        if failure is None:
            try:
                result = run(data, calculator)
            except Exception as error:
                result = {"kind": data["kind"], "finished": True,
                          "error": f"{type(error).__name__}: {error}"}
        else:
            result = {"kind": data["kind"], "finished": True, "error": failure}
        result.update(started=begin.isoformat(), ended=datetime.now().isoformat(), model=info)
        _write(folder / name / f"{name}{OUTPUT}", result)
        what = result["error"] or (f"E = {result['energies'][-1]:.6f} eV, "
                                   f"{result['steps']} steps"
                                   + ("" if result["converged"] is not False else ", NOT converged"))
        out(f"{name}: {data['kind']}, {what} ({time.perf_counter() - clock:.1f} s)")


# ------------------------------------------------------------------ reading

def read_output(path, calculation="scf"):
    """Read a .mlo file into a parser.PwOutput, so that the workflow handles it as
    a pw.x output: finished and scf_converged True (no scf), relax_converged from
    the optimizer, never stopped by max_seconds (time_limit False: no restarts),
    no k-points, symmetries or cutoff (None), no magnetization (None), engine
    "mlip" (so that PwOutput.problems reports what this calculation can lack:
    PwOutput.mlip_problems). An output that cannot be read
    (it should not happen: _write is atomic) is a run that did not finish.
    Used by workflow.Replay.read (group, _read_only)."""
    try:
        data = json.loads(Path(path).read_text())
    except (OSError, ValueError) as error:
        return PwOutput(calculation, False, True, None, False, f"unreadable output: {error}",
                        (), None, None, None, None, None, None, None, None, engine="mlip")
    positions = data.get("positions")
    cell = data.get("cell")
    return PwOutput(
        calculation=calculation,
        finished=bool(data.get("finished")),
        scf_converged=True,
        relax_converged=None if calculation == "scf" else bool(data.get("converged")),
        time_limit=False,
        error=data.get("error"),
        energies=tuple(data.get("energies", ())),
        pressure=data.get("pressure"),
        volume=data.get("volume"),
        n_atoms=data.get("n_atoms"),
        n_kpoints=None,
        n_symmetries=None,
        ecutwfc=None,
        cell=None if cell is None else np.array(cell),
        positions=(None if positions is None or calculation == "scf"
                   else tuple((label, tuple(x)) for label, x in positions)),
        relax_detail=data.get("detail"),
        started=_time(data.get("started")),
        ended=_time(data.get("ended")),
        engine="mlip",
    )


def _time(text):
    """An ISO time of an output -> datetime, or None."""
    return None if text is None else datetime.fromisoformat(text)


def run_interval(path):
    """(start, end, approximate) of one calculation, as parser.run_interval for
    a pw.x output: from the times compute wrote; (None, None, True) if they are
    not there. Used by output.cost_lines."""
    output = read_output(path)
    if output.started is None or output.ended is None:
        return None, None, True
    return output.started, output.ended, False


# ------------------------------------------------------------------ the job

def main(environ=os.environ):
    """What the job of a group runs, through the line that XBulk adds to job.sh
    ("<launcher> <python> -m XBulk.mlip", slurm.mlip_command): compute every
    calculation of XBULK_NAMES (the names of the group, "a:b:c", from sbatch's
    --export, slurm.submit) in the working folder, which is the phase folder
    (sbatch --chdir).

    Before anything is computed, the thread variables that XBulk/__init__.py set
    for the package itself are removed (only those: a value of the user, e.g. an
    "export OMP_NUM_THREADS=8" in mlip.cluster, stays): importing the package
    sets them to 1 against OpenBLAS on login nodes, but torch reads them when it
    is imported (make_calculator, after this) and would compute with one thread
    on a CPU. Each line of report is flushed at once, so that the job's output
    (slurm-<job>_0.out) shows the progress while the job runs.
    environ: os.environ (the tests give a dict)."""
    from . import THREAD_MARK, THREAD_VARIABLES_SET
    for name in (*THREAD_VARIABLES_SET, THREAD_MARK):
        environ.pop(name, None)
    names = environ["XBULK_NAMES"].split(":")
    compute(Path.cwd(), names, out=lambda line: print(line, flush=True))


# "python -m XBulk.mlip" runs this file as the module __main__
if __name__ == "__main__":
    main()
