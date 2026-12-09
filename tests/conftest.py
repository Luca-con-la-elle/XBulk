"""Shared pieces of tests/test_orchestrator.py and tests/test_cli.py: a YAML
for a small run, and a fake cluster that plays SLURM and pw.x.

pytest reads conftest.py by itself; its fixtures (functions marked with
@pytest.fixture) are given to every test that names them as arguments.
"""

import re
import subprocess
from pathlib import Path

import pytest
import yaml

from XBulk.config import load_config
from XBulk.orchestrator import FOLDERS, advance, load_state

DATA = Path(__file__).parent / "data"
RY = 13.605693122994          # eV (the parser converts Ry -> eV with ASE's value)

# A small Au run: cutoffs 50, 60, 70, 80 Ry; grids 4, 6, 8, 10 (n n n for fcc)
RUN_YAML = {
    "prefix": "Au",
    "structure": {"bravais": "fcc", "a": 4.08, "positions_crystal": [["Au", 0, 0, 0]]},
    "pseudo_dir": ".", "pseudos": {"Au": "Au.upf"},
    "convergence": {"ecutwfc": {"start": 50, "step": 10, "nstep": 3},
                    "kpoints": {"start": [4, 4, 4], "step": 2, "nstep": 3}},
    "cluster": {"sbatch": {"account": "ABC", "time": "02:00:00"},
                "setup": ["module load qe"], "pw_command": "mpirun pw.x -nk 1"},
    "run_dir": "runs", "scratch_dir": "scratch",
}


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


def pw_output(energy_mev=0.0, pressure=0.0, kind="ok"):
    """Text of a pw.x output that the parser reads as a good scf (kind "ok"),
    a run stopped by max_seconds ("time") or a pw.x error ("error").
    energy_mev: meV/atom added to the energy of the real output used as model."""
    if kind == "error":
        return (DATA / "input_error.pwo").read_text()
    text = (DATA / "Au_scf_ecut100.pwo").read_text()
    energy = -295.45056554 + energy_mev / 1000 / RY             # Ry; 1 atom
    text = re.sub(r"^!\s*total energy\s*=\s*\S+ Ry",
                  f"!    total energy              = {energy:16.8f} Ry", text, flags=re.M)
    text = re.sub(r"P=\s*\S+", f"P= {pressure:12.2f}", text)
    if kind == "time":
        text = text.replace("   JOB DONE.", "     Maximum CPU time exceeded\n\n   JOB DONE.")
    return text


class FakeCluster:
    """Stands in for subprocess.run (SLURM) and for the compute nodes.

    sbatch: a new job id (1000, 1001, ...), all tasks PENDING.
    sacct:  the state of every task of the asked jobs.
    scancel: tasks CANCELLED.
    finish(): what one task does on a node: write the output and the marker,
    then run "XBulk advance" (orchestrator.advance with from_job=True).
    """

    def __init__(self):
        self.jobs = {}                 # id -> list of task states
        self.commands = []
        self.next_id = 1000

    def __call__(self, command, **kwargs):
        self.commands.append(command)
        out = ""
        if command[0] == "sbatch":
            n = int(re.search(r"--array=0-(\d+)", " ".join(command))[1]) + 1
            job = str(self.next_id)
            self.next_id += 1
            self.jobs[job] = ["PENDING"] * n
            out = f"{job}\n"
        elif command[0] == "sacct":
            for job in command[command.index("-j") + 1].split(","):
                out += "".join(f"{job}_{i}|{s}\n" for i, s in enumerate(self.jobs.get(job, [])))
        elif command[0] == "scancel":
            for job in command[1:]:
                self.jobs[job] = ["CANCELLED"] * len(self.jobs[job])
        return subprocess.CompletedProcess(command, 0, out, "")

    @property
    def submissions(self):
        return sum(1 for c in self.commands if c[0] == "sbatch")

    def task(self, config, job_task):
        """The calculation (state entry) run by task "<job>_<i>"."""
        state = load_state(config.run_folder)
        return next(c for c in state["calculations"].values() if c["job"] == job_task)

    def finish(self, config, job_task, physics=None, kind="ok", marker=True, advance_now=True):
        """Task job_task ends: output from physics(calc) -> (meV/atom, kbar),
        marker <name>.end, then advance from the job (unless told not to)."""
        calc = self.task(config, job_task)
        energy, pressure = physics(calc) if physics else (0.0, 0.0)
        folder = config.run_folder / FOLDERS[calc["phase"]]
        if kind != "nothing":
            (folder / f"{calc['name']}.pwo").write_text(pw_output(energy, pressure, kind))
        if marker:
            (folder / f"{calc['name']}.end").write_text("0\n")
        job, i = job_task.split("_")
        self.jobs[job][int(i)] = "COMPLETED" if kind != "nothing" else "FAILED"
        if advance_now:
            return advance(config, from_job=True, run=self, lock_wait=0)

    def active(self):
        """Every task still PENDING, as "<job>_<i>"."""
        return [f"{job}_{i}" for job, states in self.jobs.items()
                for i, s in enumerate(states) if s == "PENDING"]

    def run_all(self, config, physics):
        """Let the cluster work until no task is left: the whole run."""
        while self.active():
            for job_task in self.active():
                self.finish(config, job_task, physics)


@pytest.fixture
def cluster():
    return FakeCluster()


def converging(calc):
    """Physics of the fake run: energy and pressure settle from 70 Ry and from
    grid 6 on. Below, 50 meV/atom and 5 kbar away."""
    if calc["phase"] == "cutoff":
        far = calc["ecutwfc"] < 70
    else:
        far = calc["kpoints"][0] < 6
    return (50.0, 5.0) if far else (0.1 * calc["index"] % 0.3, 0.0)


@pytest.fixture
def config_of():
    """load_config, as a fixture (for readability of the tests)."""
    return load_config
