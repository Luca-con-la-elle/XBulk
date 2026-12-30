"""Shared pieces of the tests of workflow.py, daemon.py and cli.py: an input
for a small run, a fake cluster that plays SLURM and pw.x, and a fake Popen
so that no test ever starts a real daemon.

pytest reads conftest.py by itself; its fixtures (functions marked with
@pytest.fixture) are given to every test that names them as arguments.

The fake pw.x reads the .pwi file the workflow wrote (kind of calculation,
cutoff, grid, cell, atoms) and answers with a short output that the real
parser reads, following a known physics (Model): a Birch-Murnaghan E(V) per
atom, plus an offset of the energy (meV/atom) given by a function of the
cutoff, the grid and the volume: it decides where the sweeps converge.
An isolated atom of step 6 (its phase folder is 6_atoms) gets the energy
Model.e_atom plus the same offset, zero pressure, and the magnetization of
its input (tot_magnetization, or 0.4 if only starting_magnetization is set).
A crystal whose input has a starting_magnetization prints an absolute
magnetization: Model.crystal_moment (0: a non-magnetic crystal, as Au).
A calculation stopped by max_seconds (kind "timeout", any kind of calculation):
only "Maximum CPU time exceeded" and "JOB DONE.", as pw.x at max_seconds before
the end of its first scf; kind "stagnating": the same, plus "convergence NOT
achieved" (an scf that did not converge before the time ran out);
kind "unconverged": an scf that swings for 40 iterations and stops (unconverged).
"""

import re
import subprocess
from pathlib import Path

import numpy as np
import pytest
import yaml
from ase.units import GPa, Bohr, Ry

from XBulk import mlip
from XBulk.config import load_config
from XBulk.eos import birch_murnaghan, birch_murnaghan_pressure
from XBulk.log import Log
from XBulk.slurm import write_job_script
from XBulk.structure import build_atoms
from XBulk.workflow import advance

DATA = Path(__file__).parent / "data"

# A small Au run: cutoffs 50, 60, 70, 80 Ry; grids 4, 6, 8, 10 (n n n for fcc)
RUN_YAML = {
    "prefix": "Au",
    "structure": {"bravais": "fcc", "a": 4.08, "positions_crystal": [["Au", 0, 0, 0]]},
    "pseudo_dir": ".", "pseudos": {"Au": "Au.upf"}, "dual": 4, "spin": "none", "mode": "scf",
    "convergence": {"ecutwfc": {"start": 50, "step": 10, "nstep": 3},
                    "kpoints": {"start": [4, 4, 4], "step": 2, "nstep": 3},
                    "volume_percent": 0.03},    # x B0 of the fit (~166 GPa): ~0.5 kbar, at V0
    # moment fixed at 1 (6s1); box = the fcc cell at V0 scaled to 12 A between the images
    # (~1220 A^3: > 100 A^3, split_offset)
    "isolated_atoms": {"tot_magnetization": {"Au": 1}, "image_distance": 12},
    "eos": {"n_points": 7, "volume_range": 0.06},
    "cluster": "#!/bin/bash\n#SBATCH --time=02:00:00\npw.x -in $XBULK_NAME.pwi > $XBULK_NAME.pwo\n",
    "run_dir": "runs",
    "outdir": "scratch",                   # pw.x's outdirs: tmp_path/scratch/Au/<phase>/<name>
}


@pytest.fixture
def make_config(tmp_path, monkeypatch):
    """make_config(**changes) -> Config of RUN_YAML with the top-level entries
    changed, in tmp_path (fake Au.upf); the global log goes to tmp_path too
    (XBULK_HOME), and job.sh is written as "XBulk run" would."""
    monkeypatch.setenv("XBULK_HOME", str(tmp_path / "home"))
    (tmp_path / "Au.upf").write_text("fake")

    def make(**changes):
        path = tmp_path / "Au.yaml"
        path.write_text(yaml.safe_dump({**RUN_YAML, **changes}))
        config = load_config(path)
        write_job_script(config)
        return config
    return make


# ------------------------------------------------------------------ fake pw.x

class Model:
    """The physics of the fake pw.x, per atom.
    offset(ecutwfc, kpoints, volume_per_atom): meV/atom added to the energy
    (0: converged); the pressure gets offset / 10 kbar.
    gamma: how the shape follows the volume in a vc-relax: the cell is stretched
    along z by f = 1 + gamma (V/V0 - 1) and squeezed in x, y by 1/sqrt(f).
    e_atom: eV of an isolated atom (step 6): E_coh = e0 - e_atom at V0.
    pulay(v_in, v_out): kbar added to the final pressure of a vc-relax 'all'
    that went from volume v_in to v_out (Angstrom^3 per cell): the residual
    stress of the final scf of a real pw.x when the cell changed a lot
    (workflow.Replay.repeat_vc_relax); 0 by default.
    crystal_moment: absolute magnetization of the crystal (Bohr mag. per cell),
    printed when its input has a starting_magnetization (output.magnetization_lines)."""

    def __init__(self, e0=-3.2, v0=17.0, b0=166.0, b0_prime=5.8, offset=None, gamma=0.0,
                 e_atom=0.4, pulay=None, crystal_moment=0.0, sites=None):
        # moments per atom: sites(volume per atom) -> one per atom; then the absolute
        # magnetization is the sum of their sizes
        self.sites = sites
        self.e0, self.v0, self.b0, self.b0_prime, self.gamma = e0, v0, b0, b0_prime, gamma
        self.e_atom = e_atom
        self.offset = offset or (lambda ecutwfc, kpoints, volume: 0.0)
        self.pulay = pulay or (lambda v_in, v_out: 0.0)
        self.crystal_moment = crystal_moment


def read_input(path):
    """What the fake pw.x needs from a .pwi written by ASE."""
    text = path.read_text()
    cell = text.split("CELL_PARAMETERS angstrom\n")[1].splitlines()[:3]
    atoms = []
    for line in text.split("ATOMIC_POSITIONS crystal\n")[1].splitlines():
        if not line.strip():
            break
        label, *xyz = line.split()[:4]
        atoms.append((label, [float(x) for x in xyz]))
    kpoints = text.split("K_POINTS automatic\n")[1].split()[:3]
    dofree = re.search(r"cell_dofree\s*=\s*'(\w+)'", text)
    moment = re.search(r"tot_magnetization\s*=\s*([\d.]+)", text)
    return {"calculation": re.search(r"calculation\s*=\s*'([\w-]+)'", text)[1],
            "prefix": re.search(r"prefix\s*=\s*'([^']+)'", text)[1],
            "atom": "/6_atoms/" in text,
            "moment": float(moment[1]) if moment else
            (0.4 if "starting_magnetization" in text else None),
            "magnetic": "starting_magnetization" in text,
            "dofree": dofree[1] if dofree else None,
            "ecutwfc": float(re.search(r"ecutwfc\s*=\s*([\d.]+)", text)[1]),
            "kpoints": tuple(int(n) for n in kpoints),
            "cell": np.array([[float(x) for x in row.split()] for row in cell]),
            "atoms": atoms}


def site_report(sites):
    """pw.x's report of the moments per atom with nspin = 2."""
    return ["     Magnetic moment per site  (integrated on atomic sphere of radius R)",
            *(f"     atom {i:3d} (R=0.412)  charge=  9.4064  magn= {m:7.4f}"
              for i, m in enumerate(sites, start=1))]


def unconverged(n_atoms, iterations=40, energy=-100.0, swing=1e-3):
    """An scf that never converges: the energy (Ry) swings by +-swing around a fixed
    value, the accuracy stagnates."""
    lines = [f"     number of atoms/cell      =            {n_atoms}",
             "     scf convergence threshold =      1.0E-06", "     Self-consistent Calculation"]
    for i in range(iterations):
        lines += [f"     total energy              = {energy + (-1) ** i * swing:16.8f} Ry",
                  "     estimated scf accuracy    <       0.00000600 Ry"]
    return "\n".join(lines + [f"     convergence NOT achieved after {iterations} iterations: "
                              "stopping", "   JOB DONE."]) + "\n"


def fake_output(model, inp, reference, kind="ok"):
    """Text of a pw.x output for the input inp, following model.
    reference: the starting cell (its orientation and shape, for a vc-relax).
    kind: "ok", "error" (a pw.x error, tests/data/input_error.pwo), "timeout"
    or "stagnating" (stopped by max_seconds, module docstring), or "stuck" (stopped by
    max_seconds in the middle of an scf that does not improve: 300 iterations)."""
    if kind == "error":
        return (DATA / "input_error.pwo").read_text()
    if kind in ("timeout", "stagnating"):
        lines = [f"     number of atoms/cell      =            {len(inp['atoms'])}",
                 "     Maximum CPU time exceeded", "   JOB DONE."]
        if kind == "stagnating":
            lines.insert(1, "     convergence NOT achieved after 150 iterations: stopping")
        return "\n".join(lines) + "\n"
    if kind == "unconverged":
        return unconverged(len(inp["atoms"]))
    if kind == "stuck":
        return "\n".join(unconverged(len(inp["atoms"]), 300).splitlines()[:-2]
                         + ["     Maximum CPU time exceeded", "   JOB DONE."]) + "\n"
    if inp["atom"]:                       # an isolated atom (step 6)
        offset = model.offset(inp["ecutwfc"], inp["kpoints"], abs(np.linalg.det(inp["cell"])))
        lines = ["     number of atoms/cell      =            1",
                 f"     total magnetization       =     {inp['moment']:.2f} Bohr mag/cell",
                 f"!    total energy              = {(model.e_atom + offset / 1000) / Ry:20.10f} Ry",
                 f"          total   stress  (Ry/bohr**3)    (kbar)     P= {offset / 10:12.4f}",
                 "   JOB DONE."]
        return "\n".join(lines) + "\n"
    n = len(inp["atoms"])
    cell_in = inp["cell"]
    v_in = abs(np.linalg.det(cell_in))
    if inp["calculation"] == "vc-relax":
        volume = n * model.v0 if inp["dofree"] == "all" else v_in
        unit = reference / abs(np.linalg.det(reference)) ** (1 / 3)
        f = 1 + model.gamma * (volume / n / model.v0 - 1)
        cell_out = unit * volume ** (1 / 3) @ np.diag([f ** -0.5, f ** -0.5, f])
    else:
        volume, cell_out = v_in, cell_in
    offset = model.offset(inp["ecutwfc"], inp["kpoints"], volume / n)
    energy = n * (birch_murnaghan(volume / n, model.e0, model.v0, model.b0 * GPa, model.b0_prime)
                  + offset / 1000)                                            # eV
    pressure = birch_murnaghan_pressure(volume / n, model.v0, model.b0 * GPa,
                                        model.b0_prime) / (GPa / 10) + offset / 10   # kbar
    if inp["calculation"] == "vc-relax" and inp["dofree"] == "all":
        pressure += model.pulay(v_in, volume)            # the final scf's residual stress
    alat = 1 / Bohr                                    # 1 Angstrom in bohr: axes in Angstrom
    lines = [f"     number of atoms/cell      =            {n}",
             f"     celldm(1)=  {alat:.10f}  celldm(2)=   0.000000  celldm(3)=   0.000000",
             *(f"               a({i}) = ( {r[0]:.10f} {r[1]:.10f} {r[2]:.10f} )"
               for i, r in enumerate(cell_in, start=1)),
             f"     unit-cell volume          =     {v_in / Bohr ** 3:.8f} (a.u.)^3",
             f"     kinetic-energy cutoff     =     {inp['ecutwfc']:.4f}  Ry",
             f"!    total energy              = {energy / Ry:20.10f} Ry"]
    if inp["magnetic"] and model.sites is not None:
        sites = model.sites(volume / n)
        lines[-1:-1] = site_report(sites) + [
            f"     total magnetization       =     {abs(sum(sites)):.2f} Bohr mag/cell",
            f"     absolute magnetization    =     {sum(map(abs, sites)):.2f} Bohr mag/cell"]
    elif inp["magnetic"]:
        lines.insert(-1, f"     absolute magnetization    =     {model.crystal_moment:.2f} Bohr mag/cell")
    if inp["calculation"] in ("relax", "vc-relax"):
        lines += ["     bfgs converged in   3 scf cycles and   2 bfgs steps",
                  "Begin final coordinates"]
        if inp["calculation"] == "vc-relax":
            lines += [f"     new unit-cell volume = {volume / Bohr ** 3:.8f} a.u.^3 "
                      f"( {volume:.8f} Ang^3 )", "", "CELL_PARAMETERS (angstrom)",
                      *(f"   {r[0]:.10f} {r[1]:.10f} {r[2]:.10f}" for r in cell_out), ""]
        lines += ["ATOMIC_POSITIONS (crystal)",
                  *(f"{label} {x[0]:.10f} {x[1]:.10f} {x[2]:.10f}" for label, x in inp["atoms"]),
                  "End final coordinates",
                  f"!    total energy              = {energy / Ry:20.10f} Ry"]
    lines += [f"          total   stress  (Ry/bohr**3)    (kbar)     P= {pressure:12.4f}",
              "   JOB DONE."]
    return "\n".join(lines) + "\n"


def _answer(stdout="", code=0, stderr=""):
    """What subprocess.run returns, for the fakes."""
    return type("Done", (), {"returncode": code, "stdout": stdout, "stderr": stderr})()


class FakeCluster:
    """Stands in for subprocess.run (sbatch, squeue, scancel) and for the
    compute nodes.

    sbatch:  a new job id (1000, 1001, ...), every task PENDING in `queue`;
    squeue:  the lines of `queue` ("<job>_<task>|<state>"); fails if squeue_fails;
    scancel: removes the tasks of the jobs from the queue (cancelled: no output).
    finish(...) runs the pending tasks: writes their .pwo with fake_output and
    removes them from the queue.
    Engine mlip (the group's inputs are <name>.json, 2026-12-22): ONE task
    "<job>_0" for the whole group, as slurm.submit(one_task=True); finish runs
    the real mlip.compute on it (the model of the inputs: EMT in the tests)."""

    def __init__(self):
        self.next_id = 1000
        self.queue = {}                    # "<job>_<task>" -> state
        self.tasks = {}                    # "<job>_<task>" -> folder of the calculation
        self.submitted = []                # (job name, [names])
        self.cancelled = []                # job ids given to scancel
        self.squeue_fails = False
        self.sbatch = []                   # what the next sbatch do, one each: "ok", "slow" (the job
                                           # is taken but sbatch does not answer in time), "lost"
                                           # (no answer and no job), "killed" (taken, then the
                                           # daemon is killed); empty: "ok"
        self.names = {}                    # job -> its name, for squeue --name
        self.groups = {}                   # "<job>_0" -> (phase folder, names): engine mlip

    def __call__(self, command, **kwargs):
        if command[0] == "squeue":
            if self.squeue_fails:
                return _answer(code=1, stderr="slurm_load_jobs error: Socket timed out")
            name = next((a[len("--name="):] for a in command if a.startswith("--name=")), None)
            if name is not None:                                      # slurm.find
                return _answer("".join(f"{k}\n" for k in self.queue
                                       if self.names[k.split("_")[0]] == name))
            return _answer("".join(f"{k}|{v}\n" for k, v in self.queue.items()))
        if command[0] == "scancel":
            self.cancelled += command[1:]
            self.queue = {k: v for k, v in self.queue.items()
                          if k.split("_")[0] not in command[1:]}
            return _answer()
        assert command[0] == "sbatch", command
        how = self.sbatch.pop(0) if self.sbatch else "ok"
        if how == "lost":
            raise subprocess.TimeoutExpired(command, kwargs["timeout"])
        answer = self.take(command)
        if how == "slow":
            raise subprocess.TimeoutExpired(command, kwargs["timeout"])
        if how == "killed":
            raise KeyboardInterrupt
        return answer

    def take(self, command):
        """An sbatch that SLURM accepts: the job in the queue, its id as answer."""
        options = dict(a[2:].split("=", 1) for a in command[1:-1] if "=" in a)
        names = options["export"].split("XBULK_NAMES=")[1].split(":")
        job = str(self.next_id)
        self.next_id += 1
        self.names[job] = options["job-name"]
        folder = Path(options["chdir"])
        if (folder / names[0] / f"{names[0]}.json").exists():     # engine mlip
            assert options["array"] == "0-0"
            self.queue[f"{job}_0"] = "PENDING"
            self.groups[f"{job}_0"] = (folder, names)
            self.submitted.append((options["job-name"], names))
            return _answer(f"{job}\n")
        for task, name in enumerate(names):
            self.queue[f"{job}_{task}"] = "PENDING"
            self.tasks[f"{job}_{task}"] = Path(options["chdir"]) / name
        self.submitted.append((options["job-name"], names))
        return _answer(f"{job}\n")

    def finish(self, model, reference, kind=lambda folder: "ok"):
        """Run every task in the queue: kind(folder) -> "ok" | "error" |
        "timeout" | "stagnating" (fake_output) | "lost" (no output at all, as a
        node that died) | "node" (MPI did not start: an empty output)."""
        for key in list(self.queue):
            job, task = key.split("_")
            place = self.groups[key][0] if key in self.groups else self.tasks[key].parent
            said = place / f"slurm-{job}_{task}.out"               # SLURM's own output
            said.write_text("")
            if key in self.groups:                 # engine mlip: the whole group
                phase, names = self.groups[key]
                if kind(phase / names[0]) != "lost":
                    mlip.compute(phase, names, out=lambda line: None)
                del self.queue[key]
                continue
            folder = self.tasks[key]
            what = kind(folder)
            if what == "node":
                said.write_text((DATA / "mpi_not_started.txt").read_text())
                (folder / f"{folder.name}.pwo").write_text("")
            elif what != "lost":
                inp = read_input(folder / f"{folder.name}.pwi")
                (folder / f"{folder.name}.pwo").write_text(fake_output(model, inp, reference, what))
            del self.queue[key]


@pytest.fixture
def cluster():
    return FakeCluster()


class FakePopen:
    """Stands in for subprocess.Popen in daemon.start (daemon.spawn): no real
    daemon is ever started by the tests. FakePopen.calls: the commands."""
    calls = []

    def __init__(self, command, **kwargs):
        FakePopen.calls.append(command)


class FakeChild:
    """Stands in for subprocess.run in daemon.child_beat: records the commands
    (calls) and answers with `code` (negative: killed by that signal), `stderr`,
    `stdout` (e.g. daemon.MLIP_MARK: an mlip run is active), or raises
    subprocess.TimeoutExpired if timeout is True."""

    def __init__(self, code=0, stderr="", timeout=False, stdout=""):
        self.calls, self.code, self.stderr, self.timeout = [], code, stderr, timeout
        self.stdout = stdout

    def __call__(self, command, **kwargs):
        import subprocess
        self.calls.append(command)
        if self.timeout:
            raise subprocess.TimeoutExpired(command, kwargs.get("timeout"))
        return _answer(stdout=self.stdout, code=self.code, stderr=self.stderr)


@pytest.fixture(autouse=True)
def no_real_daemon(tmp_path, monkeypatch):
    """Every test: daemon.spawn is FakePopen, daemon.run_child FakeChild, and ~/.xbulk is tmp_path/home."""
    from XBulk import daemon
    FakePopen.calls = []
    monkeypatch.setattr(daemon, "spawn", FakePopen)
    # the child of a beat (daemon.child_beat): never a real process in the tests
    monkeypatch.setattr(daemon, "run_child", FakeChild())
    monkeypatch.setenv("XBULK_HOME", str(tmp_path / "home"))


def run_to_end(config, cluster, model, beats=100, kind=lambda folder: "ok"):
    """Beats of the daemon until the run is done or failed: advance, then the
    fake nodes compute what was submitted. Returns (status, result or why, beats)."""
    reference = build_atoms(config.structure).cell.array
    for beat in range(1, beats + 1):
        status, detail = advance(config, Log(), dict(cluster.queue), run=cluster)
        if status != "running":
            return status, detail, beat
        cluster.finish(model, reference, kind)
    raise AssertionError("the run did not end")
