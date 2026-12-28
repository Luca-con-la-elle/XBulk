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

Backends (config.MLIP_DEFAULTS; what a backend is: the code that drives the
model, the same model and the same physics either way):
  ase       one structure at a time: an ASE calculator (mace_mp) and ASE's
            optimizers (run), the reference;
  torchsim  every structure of a kind in ONE batch on the GPU (compute_torchsim,
            torch-sim, 2026-12-27): the model evaluated on all of them at once,
            the same criteria (_judge), the same symmetry constraint (torch-sim's
            FixSymmetry), BFGS or FIRE, the same outputs (_result). On a GPU a batch
            costs about what one structure costs, so a group of 9 E(V) points or
            of 7 slabs takes the time of one. Dispersion: torch-sim's D3(BJ)
            added to the model (SumModel), with the tables and the damping
            parameters of torch-dftd, the D3 of the backend ase, and its
            cutoff (d3_torchsim): the same energies (to 1e-6 meV/atom). Not
            with the model emt (an ASE calculator): an error.

Who uses this module: workflow.Replay (calculation_name, write_input, read_output,
OUTPUT), the job through "python -m XBulk.mlip" (main), output.cost_lines
(run_interval), output.model_record (OUTPUT) and output.mlip_text (criteria).
Tests: tests/test_mlip.py (with ASE's EMT instead of a MACE model).
"""

import hashlib
import json
import os
import time
import warnings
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
    for package in ("ase", "mace-torch", "torch", "spglib", "torch-sim-atomistic", "moyopy"):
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
    """(converged?, why not) of a relax after len(energies) - 1 steps (_judge),
    from the ASE atoms: the forces the optimizer sees (FixSymmetry applied) and
    the stress (qe_stress). Used by run."""
    force = float(np.abs(atoms.get_forces()).max()) if len(atoms) else 0.0
    cell = float(np.abs(qe_stress(atoms, kind)[1]).max()) if kind.startswith("vc-relax") else None
    return _judge(force, energies, cell, kind, data)


def _judge(force, energies, cell, kind, data):
    """(converged?, why not) with pw.x's criteria (module docstring): every force
    component (force: the largest, eV/A) <= fmax; after at least one step the
    last energy change <= etot (pw.x compares two ionic steps too); for a
    vc-relax every component of the stress, or of its deviatoric part for
    'shape' (cell: the largest, kbar) <= press. The same for both backends.
    Used by converged (ase) and _torchsim_relax (torchsim)."""
    why = [f"max force {force:.2e} eV/A (fmax {data['fmax']:.2e})"]
    ok = force <= data["fmax"]
    if len(energies) > 1:
        change = abs(energies[-1] - energies[-2])
        ok = ok and change <= data["etot"]
        why.append(f"last energy change {change:.2e} eV (etot {data['etot']:.2e})")
    if kind.startswith("vc-relax"):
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
    stress = qe_stress(atoms, kind)[0] if data["pbc"] else None
    return _result(kind, atoms, data["labels"], energies, stress, done, detail, steps)


def _result(kind, atoms, labels, energies, stress, done, detail, steps):
    """The dict of results of one calculation, written in its output (compute):
    atoms the final geometry (ASE Atoms), stress 3x3 in kbar with pw.x's sign or
    None without periodicity (an isolated atom: pressure 0), energies one per
    geometry (eV), done / detail / steps from the optimizer (None for an scf).
    The same for both backends. Used by run and _torchsim_scf, _torchsim_relax."""
    periodic = bool(atoms.pbc.any())
    pressure = float(np.trace(stress) / 3) if periodic else 0.0
    return {
        "kind": kind,
        "finished": True,
        "error": None,
        "converged": done,                   # None for an scf
        "detail": detail,                    # why the relax did not converge, or None
        "steps": steps,
        "energies": energies,                # eV, one per geometry
        "pressure": pressure,                # kbar, pw.x's sign
        "stress": None if not periodic else np.asarray(stress).tolist(),   # kbar, pw.x's sign
        "volume": float(atoms.get_volume()) if periodic else None,
        "n_atoms": len(atoms),
        "cell": atoms.cell.array.tolist() if periodic else None,
        # final positions in crystal coordinates (not wrapped into the cell, as
        # pw.x), with the labels of the input (tags)
        "positions": ([[label, list(map(float, x))] for label, x in
                       zip(labels, atoms.get_scaled_positions(wrap=False))]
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
    (the tests; with the backend torchsim a torch-sim model: compute_torchsim). Every calculation in its own try: an error (an element unknown
    to the model, a crash of the optimizer) becomes the "error" of its output and
    the others go on; the workflow reports it as FAILED. If the model cannot be
    loaded every output gets that error. out: where the one-line report of each
    calculation goes (the job's output, slurm-<job>_0.out).
    Used by main, the job ("python -m XBulk.mlip")."""
    folder = Path(folder)
    inputs = {name: json.loads((folder / name / f"{name}{INPUT}").read_text())
              for name in names}
    model = inputs[names[0]]["model"]
    if model["backend"] == "torchsim":
        return compute_torchsim(folder, names, inputs, out, network=calculator)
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


# ------------------------------------------------------------------ backend torchsim

# torch-sim's FixSymmetry finds the space group with moyopy at this precision
# (Angstrom), the default of ASE's FixSymmetry used by the backend ase
SYMPREC = 0.01

# The D3 of the backend ase is mace_mp's: torch-dftd, damping "bj", functional
# "pbe" (the training of MACE-MPA-0), no three-body term, cutoff of the energy and
# of the coordination numbers 40 bohr (mace_mp's dispersion_cutoff and
# dispersion_coord_cutoff). The backend torchsim uses the same (d3_torchsim).
D3_DAMPING, D3_XC, D3_CUTOFF_BOHR = "bj", "pbe", 40.0


def d3_torchsim(device, dtype):
    """torch-sim's D3(BJ) model with the D3 of the backend ase (mace_mp's
    torch-dftd): the reference tables of torch-dftd (dftd3_params.npz, Grimme's
    C6 on the grid of coordination numbers, covalent radii, <r4>/<r2>, atomic
    units), its damping parameters for PBE (a1 = rs6, a2 = rs18, s8 = s18, s6) and
    the cutoff 40 bohr for both the pairs and the coordination numbers (torch-sim
    has one cutoff). Checked against torch-dftd (MoS2, a rattled Au supercell): the
    same energy to 0.3 micro-eV/atom (torch-sim sums in single precision), forces
    to 4e-7 eV/A, the same stress. Used by load_torchsim."""
    import torch
    import torch_dftd
    from ase.units import Bohr
    from torch_dftd.dftd3_xc_params import get_dftd3_default_params
    from torch_sim.models.dispersion import D3DispersionModel, D3Parameters
    table = np.load(Path(torch_dftd.__file__).parent / "nn" / "params" / "dftd3_params.npz")

    def tensor(values):
        return torch.tensor(values, dtype=dtype, device=device)
    # c6ab[..., 0]: C6 of the pair of references (p, q); c6ab[..., 1]: the
    # coordination number of the reference p of the first atom (torch-sim's cn_ref)
    params = D3Parameters(rcov=tensor(table["rcov"]), r4r2=tensor(table["r2r4"]),
                          c6ab=tensor(table["c6ab"][..., 0]), cn_ref=tensor(table["c6ab"][..., 1]))
    damping = get_dftd3_default_params(D3_DAMPING, D3_XC)
    return D3DispersionModel(a1=damping["rs6"], a2=damping["rs18"], s8=damping["s18"],
                             s6=damping["s6"], d3_params=params, cutoff=D3_CUTOFF_BOHR * Bohr,
                             device=torch.device(device), dtype=dtype)


def load_torchsim(model, device):
    """The model of the backend torchsim: torch-sim's MaceModel around the MACE
    model of the input (a file, or a name that mace downloads:
    download_mace_mp_checkpoint), in the dtype of the input, on `device`; with
    dispersion, MACE + D3 (torch-sim's SumModel, d3_torchsim: the D3 of the
    backend ase). Refused (ValueError, before anything is imported): the model
    emt (an ASE calculator, backend ase only).
    Imported here: torch and torch-sim are installed only where the
    calculations run. Used by compute_torchsim."""
    if model["model"] == EMT_MODEL:
        raise ValueError("model emt: backend ase only (EMT is an ASE calculator)")
    import torch
    from torch_sim.models.mace import MaceModel
    path = model["model"]
    if not Path(path).is_file():
        from mace.calculators.foundations_models import download_mace_mp_checkpoint
        path = download_mace_mp_checkpoint(path)
    dtype = {"float64": torch.float64, "float32": torch.float32}[model["dtype"]]
    network = torch.load(path, map_location=device, weights_only=False)
    mace = MaceModel(model=network, device=torch.device(device), dtype=dtype)
    if not model["dispersion"]:
        return mace
    from torch_sim.models.interface import SumModel
    return SumModel(mace, d3_torchsim(device, dtype))


def compute_torchsim(folder, names, inputs, out=print, network=None):
    """compute with the backend torchsim (module docstring): the model loaded
    once; the calculations grouped by kind and periodicity (an isolated atom has
    no cell), each group computed in ONE batch (_torchsim_scf, _torchsim_relax);
    an error of a group becomes the error of each of its outputs, the other
    groups go on. The outputs are those of the backend ase (_result), each
    written when its group ends; "started" is the start of its group, "ended" the
    end of the group (the calculations of a batch run together: in the cost of
    the results file, "running" counts them once, "compute" once each).
    network: a torch-sim model to use instead of loading one (the tests: a
    Lennard-Jones model, to compare with the backend ase on the same potential).
    Used by compute."""
    model = inputs[names[0]]["model"]
    started = datetime.now()
    device = None
    try:
        if network is None:
            device = resolve_device(model["device"])
            network = load_torchsim(model, device)
        else:
            device = str(network.device)
        info, failure = model_info(model, device), None
    except Exception as error:              # every output says why
        info, failure = {**model, "device": None}, f"{type(error).__name__}: {error}"
    out(f"model {model['model']} on {info['device']} ({datetime.now() - started} to load), "
        "backend torchsim")
    groups = {}                             # (kind, periodic) -> names, in order
    for name in names:
        groups.setdefault((inputs[name]["kind"], inputs[name]["pbc"]), []).append(name)
    for (kind, _), group in groups.items():
        begin, clock = datetime.now(), time.perf_counter()
        datas = [inputs[name] for name in group]
        if failure is None:
            try:
                compute = _torchsim_scf if kind == "scf" else _torchsim_relax
                results = compute(datas, network, model["dtype"])
            except Exception as error:
                results = [{"kind": kind, "finished": True,
                            "error": f"{type(error).__name__}: {error}"} for _ in group]
        else:
            results = [{"kind": kind, "finished": True, "error": failure} for _ in group]
        ended = datetime.now().isoformat()
        for name, result in zip(group, results):
            result.update(started=begin.isoformat(), ended=ended, model=info)
            _write(folder / name / f"{name}{OUTPUT}", result)
            what = result["error"] or (f"E = {result['energies'][-1]:.6f} eV, "
                                       f"{result['steps']} steps"
                                       + ("" if result["converged"] is not False
                                          else ", NOT converged"))
            out(f"{name}: {kind}, {what}")
        out(f"  batch of {len(group)} {kind}: {time.perf_counter() - clock:.1f} s")


def _batch(datas, network, dtype):
    """(ASE Atoms of each input, torch-sim's SimState of all of them) on the
    device and in the dtype of the model. Used by _torchsim_scf, _torchsim_relax."""
    import torch
    import torch_sim as ts
    atoms = [Atoms(d["symbols"], positions=d["positions"], cell=d["cell"], pbc=d["pbc"])
             for d in datas]
    dtype = {"float64": torch.float64, "float32": torch.float32}[dtype]
    return atoms, ts.initialize_state(atoms, device=network.device, dtype=dtype)


def _torchsim_scf(datas, network, dtype):
    """One evaluation of every structure of datas in one batch (ts.static): energy
    and stress (kbar, pw.x's sign: minus torch-sim's, which is ASE's). Used by
    compute_torchsim."""
    import torch_sim as ts
    atoms, state = _batch(datas, network, dtype)
    results = []
    for data, structure, answer in zip(datas, atoms, ts.static(state, network)):
        stress = (-answer["stress"].reshape(3, 3).detach().cpu().numpy() * KBAR
                  if data["pbc"] else None)
        results.append(_result("scf", structure, data["labels"],
                               [float(answer["potential_energy"])], stress, None, None, 0))
    return results


def _torchsim_relax(datas, network, dtype):
    """Relax every structure of datas (one kind: relax, vc-relax or
    vc-relax-shape) in one batch: torch-sim's FixSymmetry (space group of each
    start, positions not refined, as ASE's), the cell through the Frechet filter
    (vc-relax: any strain; 'shape': constant volume), BFGS or FIRE (the input's
    optimizer), one step at a time for the whole batch. After each step each
    structure is judged with pw.x's criteria (_judge, as the backend ase); one
    that has converged (or reached max_steps) is taken as it is at that step
    (its geometry, energies and stress), while the batch goes on for the others.
    Used by compute_torchsim."""
    import torch
    import torch_sim as ts
    from torch_sim.constraints import FixSymmetry
    kind = datas[0]["kind"]
    atoms, state = _batch(datas, network, dtype)
    state.constraints = [FixSymmetry.from_state(state, symprec=SYMPREC,
                                                refine_symmetry_state=False)]
    init, step = {"bfgs": (ts.bfgs_init, ts.bfgs_step),
                  "fire": (ts.fire_init, ts.fire_step)}[datas[0]["model"]["optimizer"]]
    cell = {} if kind == "relax" else {
        "cell_filter": "frechet",
        "cell_strain": "constant_volume" if kind == "vc-relax-shape" else "full"}
    opt = init(state, network, **cell)
    n, max_steps = len(datas), datas[0]["max_steps"]
    energies = [[float(e)] for e in opt.energy.detach()]
    final = [None] * n
    for steps in range(max_steps + 1):
        # the largest force component of each system: the largest over its atoms
        # (scatter_reduce: element i of the result collects the atoms of system i)
        force = torch.zeros(n, dtype=opt.forces.dtype, device=opt.forces.device).scatter_reduce(
            0, opt.system_idx, opt.forces.detach().abs().amax(dim=1), "amax",
            include_self=False)
        stresses = -opt.stress.detach().cpu().numpy() * KBAR
        snapshot = None
        for i in range(n):
            if final[i] is not None:
                continue
            stress = stresses[i]
            part = stress - np.trace(stress) / 3 * np.eye(3) if kind == "vc-relax-shape" else stress
            limit = float(np.abs(part).max()) if kind != "relax" else None
            done, why = _judge(float(force[i]), energies[i], limit, kind, datas[i])
            if done or steps == max_steps:
                if snapshot is None:
                    with warnings.catch_warnings():    # "FixSymmetry left out": ASE copies
                        warnings.simplefilter("ignore")    # need no constraint
                        snapshot = opt.to_atoms()
                final[i] = _result(kind, snapshot[i], datas[i]["labels"], list(energies[i]),
                                   stress, done,
                                   None if done else f"not converged in {steps} steps: {why}",
                                   steps)
        if all(f is not None for f in final):
            break
        opt = step(opt, network)
        for i, e in enumerate(opt.energy.detach()):
            if final[i] is None:
                energies[i].append(float(e))
    return final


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
