"""Tests of XBulk/mlip.py (engine mlip, 2026-12-22): names, inputs, the
calculations of compute and the reading of their outputs into parser.PwOutput.

The model is ASE's EMT (config.EMT_MODEL: Au, Cu, ... in milliseconds, no torch):
what is tested is the chain and the criteria, not the physics of a model. EMT's
Au has its minimum at a0 = 4.056 A (fcc) and its isolated atom at 3.80 eV.
"""

import json
from datetime import datetime

import numpy as np
import pytest
import spglib
import yaml
from ase import Atoms
from ase.build import bulk
from ase.calculators.emt import EMT
from ase.units import Bohr, GPa, Ry

from XBulk import mlip
from XBulk.config import load_config
from XBulk.parser import PwOutput
from XBulk.structure import build_atoms

A0_EMT = 4.056                     # Angstrom, fcc Au of EMT (to 1e-3)

MLIP_YAML = {
    "engine": "mlip", "prefix": "Au",
    "structure": {"bravais": "fcc", "a": 4.2, "positions_crystal": [["Au", 0, 0, 0]]},
    "mode": "vc-relax",
    "mlip": {"model": "emt", "cluster": "#!/bin/bash\n#SBATCH --time=00:30:00\n"},
    "outdir": "scratch",
    # tighter than the defaults, so that the tests see the minimum to 1e-3 A
    "thresholds": {"relax": {"etot_conv_thr": 1.0e-6, "forc_conv_thr": 1.0e-4},
                   "vc_relax": {"press_conv_thr": 0.1}},
}


@pytest.fixture
def config(tmp_path):
    """config(**changes) -> a Config of engine mlip, from MLIP_YAML with changes."""
    def _config(**changes):
        path = tmp_path / "Au.yaml"
        path.write_text(yaml.safe_dump({**MLIP_YAML, **changes}))
        return load_config(path)
    return _config


@pytest.fixture
def calc(tmp_path):
    """calc(config, kind, atoms, labels=None, name=...) -> write the input of one
    calculation in tmp_path/phase/<name>/, as the workflow will; returns name."""
    def _calc(config, kind, atoms, labels=None, name="c"):
        folder = tmp_path / "phase" / name
        folder.mkdir(parents=True, exist_ok=True)
        mlip.write_input(folder / f"{name}.json", config, kind, atoms,
                         labels or atoms.get_chemical_symbols())
        return name
    return _calc


def results(tmp_path, names, kinds, **kwargs):
    """compute the group, then read every output; [PwOutput], in order."""
    lines = []
    mlip.compute(tmp_path / "phase", names, out=lines.append, **kwargs)
    # the model, then one line each (backend torchsim: also one line per batch)
    assert len(lines) >= len(names) + 1
    return [mlip.read_output(tmp_path / "phase" / n / f"{n}.mlo", k) for n, k in zip(names, kinds)]


# ------------------------------------------------------------------ names, inputs

def test_calculation_names(config):
    c = config()
    assert mlip.calculation_name(c, "scf") == "Au_mlip_a_4.2000"
    assert mlip.calculation_name(c, "vc-relax-shape", volume_factor=1.1) == \
        f"Au_mlip_a_{4.2 * 1.1 ** (1 / 3):.4f}_vc-relax-shape"
    assert mlip.calculation_name(c, "scf", atom="Au") == "Au_atom_Au_mlip"
    with pytest.raises(ValueError):
        mlip.calculation_name(c, "md")


def test_criteria_are_pw_x_thresholds_in_ase_units(config):
    """forc_conv_thr (Ry/bohr) -> eV/A, etot_conv_thr (Ry) -> eV, press_conv_thr
    stays in kbar; nstep from qe.control (default 200)."""
    c = config(thresholds={})                          # the defaults (config.THRESHOLDS)
    got = mlip.criteria(c)
    assert got["fmax"] == pytest.approx(1.0e-3 * Ry / Bohr)
    assert got["fmax"] == pytest.approx(0.025711, rel=1e-4)
    assert got["etot"] == pytest.approx(1.0e-4 * Ry)
    assert (got["press"], got["max_steps"]) == (0.5, 200)
    assert mlip.criteria(config(qe={"control": {"nstep": 50}}))["max_steps"] == 50


def test_input_has_everything_compute_needs(config, calc, tmp_path):
    c = config(mlip={**MLIP_YAML["mlip"], "optimizer": "fire"})
    name = calc(c, "relax", build_atoms(c.structure), ["Au1"])
    data = json.loads((tmp_path / "phase" / name / f"{name}.json").read_text())
    assert data["kind"] == "relax" and data["labels"] == ["Au1"] and data["symbols"] == ["Au"]
    assert data["pbc"] is True and np.allclose(data["cell"], build_atoms(c.structure).cell.array)
    assert data["model"]["model"] == "emt" and data["model"]["optimizer"] == "fire"
    assert data["max_steps"] == 200
    # an isolated atom: no cell
    atom = calc(c, "scf", Atoms("Au", pbc=False), name="atom")
    data = json.loads((tmp_path / "phase" / atom / f"{atom}.json").read_text())
    assert data["pbc"] is False and data["cell"] is None


# ------------------------------------------------------------------ the calculations

def test_scf_energy_and_pressure_sign(config, calc, tmp_path):
    """An scf is one evaluation: the energy is EMT's; the pressure has pw.x's sign,
    positive when compressed (a < a0: the crystal wants to expand)."""
    c = config()
    small = calc(c, "scf", bulk("Au", "fcc", a=3.9), name="small")
    large = calc(c, "scf", bulk("Au", "fcc", a=4.3), name="large")
    out_small, out_large = results(tmp_path, [small, large], ["scf", "scf"])
    reference = bulk("Au", "fcc", a=3.9)
    reference.calc = EMT()
    assert out_small.energy == pytest.approx(reference.get_potential_energy())
    assert out_small.pressure == pytest.approx(
        -np.trace(reference.get_stress(voigt=False)) / 3 * 10 / GPa)
    assert out_small.pressure > 0 > out_large.pressure
    assert out_small.ok and out_small.relax_converged is None and out_small.positions is None
    assert out_small.volume == pytest.approx(reference.get_volume())
    assert out_small.engine == "mlip" and out_small.n_kpoints is None


def test_vc_relax_finds_the_minimum_and_keeps_the_symmetry(config, calc, tmp_path):
    """From a = 4.2 the vc-relax ends at EMT's a0, below press_conv_thr, still fcc
    (FixSymmetry: space group 225), with the first energy the starting one."""
    c = config()
    start = build_atoms(c.structure)
    name = calc(c, "vc-relax", start)
    out, = results(tmp_path, [name], ["vc-relax"])
    assert out.ok and out.relax_converged
    a = np.linalg.norm(out.cell[0]) * np.sqrt(2)       # fcc primitive vector = a / sqrt(2)
    assert a == pytest.approx(A0_EMT, abs=1e-3)
    assert abs(out.pressure) <= 0.1
    start.calc = EMT()
    assert out.energies[0] == pytest.approx(start.get_potential_energy())
    assert out.energies[-1] < out.energies[0]
    cell = (out.cell, [x for _, x in out.positions], [79])
    assert spglib.get_symmetry_dataset(cell).number == 225


def test_vc_relax_shape_keeps_the_volume(config, calc, tmp_path):
    """A stretched fcc cell at fixed volume relaxes its shape back to cubic; the
    pressure stays (only the deviatoric stress is brought to zero)."""
    c = config()
    stretched = Atoms("Au", cell=[[0, 2.0, 2.2], [2.0, 0, 2.2], [2.0, 2.0, 0]], pbc=True)
    name = calc(c, "vc-relax-shape", stretched)
    out, = results(tmp_path, [name], ["vc-relax-shape"])
    assert out.ok and out.volume == pytest.approx(stretched.get_volume(), rel=1e-9)
    lengths = np.linalg.norm(out.cell, axis=1)
    assert np.ptp(lengths) < 1e-3                      # the three vectors equal again: fcc
    assert out.pressure < -1                           # expanded: it wants to contract


def test_relax_moves_the_atoms_and_keeps_the_labels(config, calc, tmp_path):
    """Two Au atoms in a simple tetragonal cell, the second off its symmetric site
    along z (a direction the symmetry leaves free): the relax moves it, the cell
    stays, the labels (tags) come back as given."""
    c = config()
    atoms = Atoms("Au2", scaled_positions=[[0, 0, 0], [0.5, 0.5, 0.4]],
                  cell=[2.9, 2.9, 4.1], pbc=True)
    name = calc(c, "relax", atoms, ["Au1", "Au2"])
    out, = results(tmp_path, [name], ["relax"])
    assert out.ok and [label for label, _ in out.positions] == ["Au1", "Au2"]
    assert np.allclose(out.cell, atoms.cell.array)
    assert out.positions[1][1][2] != pytest.approx(0.4, abs=1e-3)
    assert out.energies[-1] < out.energies[0]


def test_isolated_atom_is_the_model_reference(config, calc, tmp_path):
    """One atom without a cell: its energy is the model's E0 (EMT: 3.80 eV for
    Au), pressure 0, no volume, no cell; usable by the workflow."""
    name = calc(config(), "scf", Atoms("Au", pbc=False))
    out, = results(tmp_path, [name], ["scf"])
    assert out.ok and out.energy == pytest.approx(3.80, abs=1e-6)
    assert (out.pressure, out.volume, out.cell) == (0.0, None, None)


def test_not_converged_relax(config, calc, tmp_path):
    """max_steps 1 (qe.control.nstep) from far away: the output says why, and
    PwOutput.problems reports it as for a bfgs of pw.x that did not converge."""
    c = config(qe={"control": {"nstep": 1}})
    name = calc(c, "vc-relax", build_atoms(c.structure))
    out, = results(tmp_path, [name], ["vc-relax"])
    assert out.relax_converged is False and not out.ok
    assert "not converged in 1 steps" in out.relax_detail and "max stress" in out.relax_detail
    assert out.problems == [f"the geometry optimization did not converge ({out.relax_detail})"]


def test_one_error_does_not_stop_the_others(config, calc, tmp_path):
    """Fe has no EMT potential: that calculation ends with an error (read as
    "mlip error: ..."), the next one is computed."""
    c = config()
    bad = calc(c, "scf", bulk("Fe", "bcc", a=2.87), name="bad")
    good = calc(c, "scf", bulk("Au", "fcc", a=4.1), name="good")
    out_bad, out_good = results(tmp_path, [bad, good], ["scf", "scf"])
    # only the error: no JOB DONE, tstress or energy messages that belong to pw.x
    assert out_bad.problems == ["mlip error: NotImplementedError: No EMT-potential for Fe"]
    assert out_good.ok


def test_torchsim_refuses_emt(config, calc, tmp_path):
    """The backend torchsim refuses the model emt (an ASE calculator), before
    importing torch: every output of the group has the error."""
    c = config(mlip={**MLIP_YAML["mlip"], "backend": "torchsim"})
    names = [calc(c, "scf", bulk("Au", "fcc", a=4.1), name=n) for n in ("x", "y")]
    for out in results(tmp_path, names, ["scf", "scf"]):
        assert not out.ok and "backend ase only" in out.error


def test_torchsim_d3_is_the_d3_of_the_backend_ase():
    """mlip.d3_torchsim (2026-12-27) against torch-dftd as mace_mp sets it (the D3
    of the backend ase): 2H-MoS2 and a rattled Au supercell, energy to 1e-6
    eV/atom, forces to 1e-5 eV/A, stress to 1e-3 kbar. Where torch-sim and
    torch-dftd are installed (skipped elsewhere)."""
    torch = pytest.importorskip("torch")
    ts = pytest.importorskip("torch_sim")
    pytest.importorskip("torch_dftd")
    from torch_dftd.torch_dftd3_calculator import TorchDFTD3Calculator
    a, c, z = 3.16, 12.294, 0.621
    mos2 = Atoms("Mo2S4", cell=[[a, 0, 0], [-a / 2, a * np.sqrt(3) / 2, 0], [0, 0, c]], pbc=True,
                 scaled_positions=[[1 / 3, 2 / 3, .25], [2 / 3, 1 / 3, .75], [1 / 3, 2 / 3, z],
                                   [2 / 3, 1 / 3, z - .5], [2 / 3, 1 / 3, 1 - z],
                                   [1 / 3, 2 / 3, 1.5 - z]])
    gold = bulk("Au", "fcc", a=4.1) * (2, 2, 2)
    gold.rattle(0.05, seed=3)
    model = mlip.d3_torchsim("cpu", torch.float64)
    for atoms in (mos2, gold):
        reference = atoms.copy()
        reference.calc = TorchDFTD3Calculator(damping=mlip.D3_DAMPING, xc=mlip.D3_XC,
                                              cutoff=mlip.D3_CUTOFF_BOHR * Bohr,
                                              cnthr=mlip.D3_CUTOFF_BOHR * Bohr,
                                              dtype=torch.float64)
        state = ts.initialize_state([atoms], device=torch.device("cpu"), dtype=torch.float64)
        got = ts.static(state, model)[0]
        n = len(atoms)
        assert float(got["potential_energy"]) / n == pytest.approx(
            reference.get_potential_energy() / n, abs=1e-6)
        assert np.abs(got["forces"].numpy() - reference.get_forces()).max() < 1e-5
        stress = got["stress"].reshape(3, 3).numpy() - reference.get_stress(voigt=False)
        assert np.abs(stress).max() * 10 / GPa < 1e-3


def test_given_calculator(config, calc, tmp_path):
    """compute(calculator=...) uses it instead of loading the model."""
    name = calc(config(), "scf", bulk("Au", "fcc", a=4.1))
    out, = results(tmp_path, [name], ["scf"], calculator=EMT())
    assert out.ok


# ------------------------------------------------------------------ outputs

def test_output_records_the_model_and_the_times(config, calc, tmp_path):
    name = calc(config(), "scf", bulk("Au", "fcc", a=4.1))
    results(tmp_path, [name], ["scf"])
    path = tmp_path / "phase" / name / f"{name}.mlo"
    data = json.loads(path.read_text())
    assert data["model"]["model"] == "emt" and data["model"]["device"] == "cpu"
    assert data["model"]["sha256"] is None             # not a file
    assert data["model"]["versions"]["ase"] is not None
    begin, end, approximate = mlip.run_interval(path)
    assert isinstance(begin, datetime) and end >= begin and not approximate
    assert not list(path.parent.glob("*.tmp"))         # written in one go


def test_model_file_digest(tmp_path):
    model = tmp_path / "m.model"
    model.write_bytes(b"weights")
    info = mlip.model_info({"model": str(model)}, "cpu")
    import hashlib
    assert info["sha256"] == hashlib.sha256(b"weights").hexdigest()


def test_unreadable_output(tmp_path):
    path = tmp_path / "x.mlo"
    path.write_text('{"kind": "scf", "fini')             # half a file
    out = mlip.read_output(path)
    assert isinstance(out, PwOutput) and not out.finished and not out.ok
    assert out.error.startswith("unreadable output")
    assert out.problems == [f"mlip error: {out.error}"]
    assert mlip.run_interval(path) == (None, None, True)


def test_resolve_device(monkeypatch):
    assert mlip.resolve_device("cpu") == "cpu" and mlip.resolve_device("cuda") == "cuda"
    assert mlip.resolve_device("auto") in ("cpu", "cuda")


def test_problems_of_a_broken_output(tmp_path):
    """Without an error: a run that did not finish, or an output without energy or
    pressure, is reported in the terms of the engine mlip (never tstress, JOB DONE)."""
    path = tmp_path / "x.mlo"
    path.write_text(json.dumps({"kind": "scf", "finished": False, "error": None}))
    assert mlip.read_output(path).problems == [
        "the calculation did not finish (the job crashed or was killed)"]
    path.write_text(json.dumps({"kind": "scf", "finished": True, "error": None,
                                "energies": [-1.0], "pressure": None, "n_atoms": 1}))
    assert mlip.read_output(path).problems == ["no final energy or pressure in the output"]


# ------------------------------------------------------------------ the job

def test_main_computes_the_group_and_frees_the_threads(config, calc, tmp_path, monkeypatch):
    """main: the names from XBULK_NAMES, the phase folder = the working folder; the
    thread variables that XBulk/__init__.py set for itself are removed (torch must
    not inherit OMP_NUM_THREADS=1), a variable of the user stays."""
    from XBulk import THREAD_MARK
    c = config()
    names = [calc(c, "scf", bulk("Au", "fcc", a=a), name=f"p{i}") for i, a in enumerate((4.0, 4.1))]
    monkeypatch.chdir(tmp_path / "phase")
    monkeypatch.setattr(mlip, "compute", lambda folder, n, out: computed.append((folder, n)))
    computed = []
    import XBulk
    monkeypatch.setattr(XBulk, "THREAD_VARIABLES_SET", ("OMP_NUM_THREADS",))
    environ = {"XBULK_NAMES": ":".join(names), "OMP_NUM_THREADS": "1",
               THREAD_MARK: "OMP_NUM_THREADS", "MKL_NUM_THREADS": "4"}
    mlip.main(environ)
    assert computed == [(tmp_path / "phase", names)]
    assert environ == {"XBULK_NAMES": "p0:p1", "MKL_NUM_THREADS": "4"}


def test_job_script_runs_the_group(config, calc, tmp_path):
    """job.sh as XBulk writes it for the engine mlip, run by bash as SLURM would
    (working folder = phase folder, XBULK_NAMES set): every .mlo is written by the
    real "python -m XBulk.mlip", and its report goes to the job's output."""
    import os
    import subprocess
    from pathlib import Path
    from XBulk.slurm import write_job_script
    c = config()
    names = [calc(c, "scf", bulk("Au", "fcc", a=a), name=f"p{i}") for i, a in enumerate((4.0, 4.1))]
    script = write_job_script(c)
    environment = {**os.environ, "XBULK_NAMES": ":".join(names),
                   # the job imports XBulk from this folder, as the installed package would
                   "PYTHONPATH": str(Path(__file__).parents[1])}
    done = subprocess.run(["bash", str(script)], cwd=tmp_path / "phase", env=environment,
                          capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr
    assert done.stdout.startswith("model emt on cpu") and "p1: scf, E = " in done.stdout
    for name in names:
        assert mlip.read_output(tmp_path / "phase" / name / f"{name}.mlo").ok


# ------------------------------------------------------------------ backend torchsim
# (2026-12-27) The same calculations in one batch with torch-sim. Run only where
# torch-sim is installed (the cluster; pytest.importorskip skips them elsewhere).
# No MACE model needed: torch-sim's Lennard-Jones model against ASE's LennardJones
# (smooth=False: the same forces and stress; ASE shifts the pair energy to 0 at rc,
# so the energies differ by a constant per pair and are not compared), argon fcc.

LJ = {"sigma": 3.4, "epsilon": 0.0104}
RC = 8.5


@pytest.fixture
def both(config, calc, tmp_path):
    """both(kind, atoms list) -> (outputs of the backend ase, of the backend torchsim)
    for the same inputs, the same potential (Lennard-Jones argon)."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("torch_sim")
    pytest.importorskip("moyopy")
    from ase.calculators.lj import LennardJones
    from torch_sim.models.lennard_jones import LennardJonesModel

    def run(kind, structures, **changes):
        out = []
        for backend in ("ase", "torchsim"):
            c = config(mlip={**MLIP_YAML["mlip"], "backend": backend}, **changes)
            names = [calc(c, kind, a, name=f"{backend}{i}") for i, a in enumerate(structures)]
            given = (LennardJones(**LJ, rc=RC, smooth=False) if backend == "ase" else
                     LennardJonesModel(**LJ, cutoff=RC, device=torch.device("cpu"),
                                       dtype=torch.float64, compute_stress=True))
            out.append(results(tmp_path, names, [kind] * len(names), calculator=given))
        return out
    return run


def argon(a, repeat=(1, 1, 1)):
    return bulk("Ar", "fcc", a=a) * repeat


def test_torchsim_scf_batch(both):
    """A batch of scf: the pressure of each structure (pw.x's sign) as the backend ase."""
    ase_out, ts_out = both("scf", [argon(5.0), argon(5.6), argon(5.3, (2, 1, 1))])
    for a, t in zip(ase_out, ts_out):
        assert t.ok and t.relax_converged is None and t.engine == "mlip"
        assert t.pressure == pytest.approx(a.pressure, abs=1e-6)
        assert t.volume == pytest.approx(a.volume)
    assert ts_out[0].pressure > 0 > ts_out[1].pressure


def test_torchsim_vc_relax_batch_finds_the_minimum(both):
    """Two different starts relaxed together: both end at the minimum of the backend
    ase (to 1e-3 A), below press_conv_thr, still fcc (FixSymmetry: 225)."""
    ase_out, ts_out = both("vc-relax", [argon(5.0), argon(5.7)])
    for a, t in zip(ase_out, ts_out):
        assert t.ok and t.relax_converged and abs(t.pressure) <= 0.1
        length = lambda out: np.linalg.norm(out.cell[0])          # noqa: E731
        assert length(t) == pytest.approx(length(a), abs=1e-3)
        assert spglib.get_symmetry_dataset((t.cell, [x for _, x in t.positions], [18])).number == 225
        assert t.energies[-1] < t.energies[0]


def test_torchsim_vc_relax_shape_keeps_the_volume(both):
    """A stretched fcc cell at fixed volume (lengths 0.22 A apart): back towards
    cubic, the volume unchanged, as the backend ase. Argon is soft: a deviatoric
    stress below press_conv_thr (0.1 kbar) still leaves ~0.02 A between the lengths."""
    stretched = Atoms("Ar", cell=[[0, 2.6, 2.9], [2.6, 0, 2.9], [2.6, 2.6, 0]], pbc=True)
    ase_out, ts_out = both("vc-relax-shape", [stretched])
    for out in (*ase_out, *ts_out):
        assert out.ok and out.volume == pytest.approx(stretched.get_volume(), rel=1e-9)
        assert np.ptp(np.linalg.norm(out.cell, axis=1)) < 0.03


def test_torchsim_relax_keeps_the_cell_and_the_labels(both, config, calc, tmp_path):
    """Atoms off their sites along a free direction: the same relaxed positions as
    the backend ase (to 1e-3 of the cell), the cell fixed, the labels (tags) back."""
    atoms = Atoms("Ar2", scaled_positions=[[0, 0, 0], [0.5, 0.5, 0.42]],
                  cell=[3.8, 3.8, 5.4], pbc=True)
    ase_out, ts_out = both("relax", [atoms])
    a, t = ase_out[0], ts_out[0]
    assert t.ok and np.allclose(t.cell, atoms.cell.array)
    assert [label for label, _ in t.positions] == ["Ar", "Ar"]
    assert t.positions[1][1][2] == pytest.approx(a.positions[1][1][2], abs=1e-3)


def test_torchsim_not_converged(both):
    """max_steps 1 (qe.control.nstep): the same report as the backend ase."""
    _, ts_out = both("vc-relax", [argon(5.8)], qe={"control": {"nstep": 1}})
    t, = ts_out
    assert t.relax_converged is False and "not converged in 1 steps" in t.relax_detail
