"""Shared pieces of the tests of orchestrator.py, phases.py and cli.py: a YAML
for a small run, and a fake cluster that plays SLURM and pw.x.

pytest reads conftest.py by itself; its fixtures (functions marked with
@pytest.fixture) are given to every test that names them as arguments.

The fake pw.x reads the .pwi file the orchestrator wrote (kind of
calculation, cutoff, grid, cell, atoms) and answers with a short output that
the real parser reads, following a known physics (Model): a Birch-Murnaghan
E(V) per atom, plus an offset that depends on the calculation (used to make
the cutoff and k-point sweeps converge at chosen values).
"""

import os
import re
import socket
import subprocess
import time
from pathlib import Path

import numpy as np
import pytest
import yaml
from ase.units import GPa, Bohr, Ry

from XBulk import daemon, orchestrator
from XBulk.config import load_config
from XBulk.eos import birch_murnaghan, birch_murnaghan_pressure
from XBulk.orchestrator import advance
from XBulk.state import load_state
from XBulk.phases import phase_folder
from XBulk.structure import build_atoms

DATA = Path(__file__).parent / "data"

# A small Au run: cutoffs 50, 60, 70, 80 Ry; grids 4, 6, 8, 10 (n n n for fcc)
RUN_YAML = {
    "prefix": "Au",
    "structure": {"bravais": "fcc", "a": 4.08, "positions_crystal": [["Au", 0, 0, 0]]},
    "pseudo_dir": ".", "pseudos": {"Au": "Au.upf"}, "dual": 4, "spin": "noncollinear",
    "convergence": {"ecutwfc": {"start": 50, "step": 10, "nstep": 3},
                    "kpoints": {"start": [4, 4, 4], "step": 2, "nstep": 3}},
    "cluster": {"sbatch": {"account": "ABC", "time": "02:00:00"},
                "setup": ["module load qe"], "pw_command": "mpirun pw.x -nk 1"},
    "run_dir": "runs", "scratch_dir": "scratch",
}


class FakePopen:
    """Stands in for subprocess.Popen in daemon.start: no real daemon is ever
    started by the tests. It writes daemon.json as a daemon that has just
    started would (with the pid of this test process, which exists), so that
    daemon.start sees it at once. FakePopen.calls: the commands "started";
    FakePopen.envs: the environment each was given."""
    calls = []
    envs = []

    def __init__(self, command, **kwargs):
        FakePopen.calls.append(command)
        FakePopen.envs.append(kwargs.get("env"))
        self.pid = os.getpid()
        daemon._write_info({"pid": self.pid, "host": socket.gethostname(), "interval": 120,
                            "started": "test", "beat": time.time(), "beat_text": "test"})

    def poll(self):
        """Still running (subprocess.Popen.poll: None)."""
        return None


@pytest.fixture(autouse=True)
def no_real_daemon(tmp_path, monkeypatch):
    """For EVERY test: the registry and the daemon's files in a temporary
    XBULK_HOME (never ~/.xbulk), daemon.spawn replaced by FakePopen, and
    daemon.missing_commands told that sbatch / squeue / scancel exist."""
    monkeypatch.setenv("XBULK_HOME", str(tmp_path / "xbulk_home"))
    monkeypatch.setattr(daemon, "spawn", FakePopen)
    # this machine has no SLURM: the daemon must not refuse to start for that
    # (tests/test_daemon.py tests the refusal itself)
    monkeypatch.setattr(daemon, "missing_commands", lambda env: [])
    FakePopen.calls, FakePopen.envs = [], []
    # a task that left the queue without its marker is collected at once
    # (tests/test_orchestrator.py tests orchestrator.MARKER_GRACE itself)
    monkeypatch.setattr(orchestrator, "MARKER_GRACE", 0)
    return FakePopen


# the real daemon.missing_commands, before no_real_daemon replaces it
REAL_MISSING_COMMANDS = daemon.missing_commands


@pytest.fixture
def make_yaml(tmp_path, monkeypatch):
    """A function that writes the run YAML (with changes) and returns its path.
    The registry of runs goes to a temporary XBULK_HOME, never to ~/.xbulk."""
    monkeypatch.setenv("XBULK_HOME", str(tmp_path / "xbulk_home"))
    (tmp_path / "Au.upf").write_text('<PP_HEADER pseudo_type="NC" relativistic="full"/>')

    def write(change=lambda d: None, name="Au.yaml"):
        data = yaml.safe_load(yaml.safe_dump(RUN_YAML))      # a deep copy
        change(data)
        path = tmp_path / name
        path.write_text(yaml.safe_dump(data))
        return path
    return write


# ------------------------------------------------------------------ fake pw.x

class Model:
    """The physics of the fake pw.x, per atom.
    v0_shift(ecutwfc, kpoints): relative change of V0 with the parameters (0: none).
    gamma: how the shape follows the volume in a vc-relax: the cell is stretched
           along z by f = 1 + gamma (V/V0 - 1) and squeezed in x, y by 1/sqrt(f)
           (same volume). 0: the shape never changes."""

    def __init__(self, e0=-3.2, v0=17.0, b0=166.0, b0_prime=5.8, v0_shift=None, gamma=0.0):
        self.e0, self.v0, self.b0, self.b0_prime, self.gamma = e0, v0, b0, b0_prime, gamma
        self.v0_shift = v0_shift or (lambda ecutwfc, kpoints: 0.0)

    def v0_at(self, ecutwfc, kpoints):
        return self.v0 * (1 + self.v0_shift(ecutwfc, kpoints))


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
    return {"calculation": re.search(r"calculation\s*=\s*'([\w-]+)'", text)[1],
            "dofree": dofree[1] if dofree else None,
            "ecutwfc": float(re.search(r"ecutwfc\s*=\s*([\d.]+)", text)[1]),
            "kpoints": tuple(int(n) for n in kpoints),
            "restart": "restart_mode     = 'restart'" in text,
            "cell": np.array([[float(x) for x in row.split()] for row in cell]),
            "atoms": atoms}


def fake_output(model, inp, reference, offset=(0.0, 0.0), kind="ok"):
    """Text of a pw.x output for the input inp, following model.
    reference: the starting cell of the YAML (its orientation and shape).
    offset: (meV/atom, kbar) added to energy and pressure.
    kind: "ok", "time" (stopped by max_seconds), "error" (a pw.x error)."""
    if kind == "error":
        return (DATA / "input_error.pwo").read_text()
    n = len(inp["atoms"])
    cell_in = inp["cell"]
    v_in = abs(np.linalg.det(cell_in))
    v0 = model.v0_at(inp["ecutwfc"], inp["kpoints"])
    relaxing = inp["calculation"] in ("relax", "vc-relax")
    if inp["calculation"] == "vc-relax":
        volume = n * v0 if inp["dofree"] == "all" else v_in
        unit = reference / abs(np.linalg.det(reference)) ** (1 / 3)
        f = 1 + model.gamma * (volume / n / v0 - 1)
        cell_out = unit * volume ** (1 / 3) @ np.diag([f ** -0.5, f ** -0.5, f])
    else:
        volume, cell_out = v_in, cell_in
    energy = n * (birch_murnaghan(volume / n, model.e0, v0, model.b0 * GPa, model.b0_prime)
                  + offset[0] / 1000)                                          # eV
    pressure = birch_murnaghan_pressure(volume / n, v0, model.b0 * GPa,
                                        model.b0_prime) / (GPa / 10) + offset[1]   # kbar
    alat = 1 / Bohr                                    # 1 Angstrom in bohr: axes in Angstrom
    lines = [f"     number of atoms/cell      =            {n}",
             f"     celldm(1)=  {alat:.10f}  celldm(2)=   0.000000  celldm(3)=   0.000000",
             *(f"               a({i}) = ( {r[0]:.10f} {r[1]:.10f} {r[2]:.10f} )"
               for i, r in enumerate(cell_in, start=1)),
             f"     unit-cell volume          =     {v_in / Bohr ** 3:.8f} (a.u.)^3",
             f"     kinetic-energy cutoff     =     {inp['ecutwfc']:.4f}  Ry",
             f"!    total energy              = {energy / Ry:20.10f} Ry"]
    if kind == "time":
        lines += ["     Maximum CPU time exceeded", "   JOB DONE."]
        return "\n".join(lines) + "\n"
    if relaxing:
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


class FakeCluster:
    """Stands in for subprocess.run (SLURM) and for the compute nodes.

    sbatch: a new job id (1000, 1001, ...), all tasks PENDING (a job without
            --array is one task, listed by squeue as "<id>").
    sbatch --test-only: no job; the answer on stderr, as SLURM writes it
            ("sbatch: Job ... to start at ..."), or a refusal with
            refuse_test (orchestrator._test_options, check.start).
    squeue: the tasks still PENDING (in the queue); ended ones are not listed,
            unless linger is True: then they are listed with their final state,
            as SLURM does for a few minutes (MinJobAge).
    scancel: tasks CANCELLED.
    finish(): what one task does on a node: write the output (fake pw.x on the
    task's input) and the marker; then, unless told not to, one look of the
    daemon (orchestrator.advance with resume=False, as daemon.cycle calls it),
    as if a cycle came right after.
    model: the physics of the fake pw.x (Model).
    """

    def __init__(self):
        self.jobs = {}                 # id -> list of task states
        self.commands = []
        self.next_id = 1000
        self.model = Model()
        self.inputs = []               # every input "run", as read by read_input
        self.refuse_sbatch = 0         # the next N sbatch fail (e.g. the controller busy)
        self.singles = set()           # jobs submitted without --array
        self.names = {}                # job id -> job name (#SBATCH --job-name of its script)
        self.arrays = 0                # job arrays accepted by sbatch
        self.linger = False            # squeue also lists ended tasks, with their state
        self.refuse_test = None        # an error text: sbatch --test-only refuses with it
        self.tests = []                # the scripts given to sbatch --test-only

    def __call__(self, command, **kwargs):
        self.commands.append(command)
        out = ""
        if command[:2] == ["sbatch", "--test-only"]:
            # checked before refuse_sbatch, which counts real submissions only
            self.tests.append(command[-1])
            if self.refuse_test:
                return subprocess.CompletedProcess(command, 1, "", self.refuse_test)
            return subprocess.CompletedProcess(
                command, 0, "", "sbatch: Job 4242 to start at 2026-12-12T10:00:00 using 8 "
                                "processors on nodes lrdn0001 in partition boost_usr_prod")
        if command[0] == "sbatch" and self.refuse_sbatch:
            self.refuse_sbatch -= 1
            return subprocess.CompletedProcess(command, 1, "", "sbatch: error: Batch job "
                                               "submission failed: Access denied")
        if command[0] == "sbatch":
            array = re.search(r"--array=0-(\d+)", " ".join(command))
            job = str(self.next_id)
            self.next_id += 1
            name = re.search(r"#SBATCH --job-name=(\S+)", Path(command[-1]).read_text())
            self.names[job] = name[1] if name else "job"
            if array:
                self.jobs[job] = ["PENDING"] * (int(array[1]) + 1)
                self.arrays += 1
            else:                                    # a single job: one task
                self.jobs[job] = ["PENDING"]
                self.singles.add(job)
            out = f"{job}\n"
        elif command[0] == "squeue":
            # like the real squeue -h -r -u <user> -o "%i|%j|%T": every job of
            # the user STILL IN THE QUEUE, one line per array task, with its
            # name; ended ones are gone (slurm.job_states: missing = ended)
            assert "-r" in command and "-u" in command and command[-1] == "%i|%j|%T", command
            for job, states in self.jobs.items():
                name = self.names.get(job, "job")
                if job in self.singles:              # a single job: "<id>|name|STATE"
                    out += f"{job}|{name}|{states[0]}\n" \
                        if states[0] == "PENDING" or self.linger else ""
                    continue
                out += "".join(f"{job}_{i}|{name}|{s}\n" for i, s in enumerate(states)
                               if s == "PENDING" or self.linger)
        elif command[0] == "sacct":
            raise AssertionError("XBulk asks squeue, never sacct")
        elif command[0] == "scancel":
            for job in command[1:]:
                self.jobs[job] = ["CANCELLED"] * len(self.jobs[job])
        return subprocess.CompletedProcess(command, 0, out, "")

    @property
    def submissions(self):
        """Job arrays accepted by sbatch (refused ones not counted)."""
        return self.arrays

    def task(self, config, job_task):
        """The calculation (state entry) run by task "<job>_<i>"."""
        state = load_state(config.run_folder)
        return next(c for c in state["calculations"].values() if c["job"] == job_task)

    def finish(self, config, job_task, physics=None, kind="ok", marker=True, advance_now=True,
               exit_code=0, slurm_state=None):
        """Task job_task ends. physics(calc) -> (meV/atom, kbar) offsets on top
        of the model; kind as in fake_output, or "nothing" (no output at all).
        Then the marker <name>.end with pw.x's exit_code, and one look of the
        daemon (unless told not to): its message is returned. slurm_state: the
        state SLURM gives the task (default COMPLETED, FAILED for "nothing"),
        seen by squeue only with linger."""
        calc = self.task(config, job_task)
        folder = config.run_folder / phase_folder(config, calc["phase"])
        if kind != "nothing":
            inp = read_input(folder / f"{calc['name']}.pwi")
            self.inputs.append(inp)
            offset = physics(calc) if physics else (0.0, 0.0)
            reference = build_atoms(config.structure).cell.array
            (folder / f"{calc['name']}.pwo").write_text(
                fake_output(self.model, inp, reference, offset, kind))
        if marker:
            (folder / f"{calc['name']}.end").write_text(f"{exit_code}\n")
        job, i = job_task.split("_")
        self.jobs[job][int(i)] = slurm_state or ("COMPLETED" if kind != "nothing" else "FAILED")
        if advance_now:
            return advance(config, run=self, lock_wait=0, resume=False)

    def active(self):
        """Every task of a job array still PENDING, as "<job>_<i>"."""
        return [f"{job}_{i}" for job, states in self.jobs.items() if job not in self.singles
                for i, s in enumerate(states) if s == "PENDING"]

    def run_all(self, config, physics=None):
        """Let the cluster and the daemon work until nothing is left: every task
        ends (each followed by a look of the daemon, finish); when the queue is
        empty, one more cycle (the daemon tries again a failed sbatch there)."""
        while True:
            for job_task in self.active():
                self.finish(config, job_task, physics)
            if not self.active():
                advance(config, run=self, lock_wait=0, resume=False)
                if not self.active():
                    return


@pytest.fixture
def cluster():
    return FakeCluster()


def converging(calc):
    """Offsets of the fake run: results settle from 70 Ry and from grid 6 on
    (below: 50 meV/atom and 5 kbar away); a small scatter (< 0.3 meV) on the
    settled values. The offsets depend only on the input (cutoff, grid), as
    the results of pw.x do: two identical inputs give the same result, so a
    calculation reused by phases.add_calculation gets the same numbers it
    would have got from the fake pw.x. In one E(V) sweep (one cutoff, one
    grid) the offset is the same at every volume: V0 and B0 do not change."""
    if calc["ecutwfc"] < 70 or calc["kpoints"][0] < 6:
        return (50.0, 5.0)
    return ((calc["ecutwfc"] / 10 + calc["kpoints"][0]) % 3 * 0.1, 0.0)


@pytest.fixture
def config_of():
    """load_config, as a fixture (for readability of the tests)."""
    return load_config
