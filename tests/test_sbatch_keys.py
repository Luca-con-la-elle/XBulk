"""Tests of XBulk/sbatch_keys.py and of its database XBulk/data/sbatch_options.yaml
(the sbatch man page of Slurm 26.11). The relation engine itself is tested in
tests/test_rules.py; the cluster section of the YAML in tests/test_config.py."""

import pytest

from XBulk.sbatch_keys import (GROUPS, OPTIONS, RELATIONS, RESERVED, SHORT, check_launch,
                               check_option, check_options, format_option, normalize,
                               parse_time)

# The cluster section of input_template.yaml (leonardo, GPU partition)
LEONARDO = {"account": "AIFAC_S07_172", "partition": "boost_usr_prod", "time": "02:00:00",
            "nodes": 1, "ntasks-per-node": 1, "cpus-per-task": 8, "gres": "gpu:1"}
SETUP = ["export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK", "module purge"]
PW = "mpirun -np $SLURM_NTASKS --map-by socket:PE=$SLURM_CPUS_PER_TASK --rank-by core pw.x -nk 1"


# ------------------------------------------------------------------ database

def test_database_covers_sbatch():
    """Every option of the man page is either allowed or reserved (with a
    reason); _load has already checked fields, types, groups, short letters."""
    assert len(OPTIONS) + len(RESERVED) == 119
    assert all(entry["why"] for entry in RESERVED.values())
    assert {entry["group"] for entry in OPTIONS.values()} == set(GROUPS)
    assert SHORT["A"] == "account" and SHORT["J"] == "job-name"
    assert len(RELATIONS) >= 25 and all(r["why"] and r["source"] for r in RELATIONS)


def test_reserved_are_those_xbulk_needs():
    """The options XBulk writes or that would break the run."""
    assert {"job-name", "output", "error", "array", "parsable", "dependency", "hold",
            "wait", "clusters", "quiet"} <= set(RESERVED)


# ---------------------------------------------------------------- parse_time

@pytest.mark.parametrize("text, seconds", [
    ("02:00:00", 7200), ("90", 5400), ("90:30", 5430), ("1-12", 129600),
    ("1-12:30", 131400), ("1-00:00:01", 86401),
])
def test_parse_time(text, seconds):
    assert parse_time(text) == seconds


@pytest.mark.parametrize("value, message", [
    (7200, "between quotes"), ("2 hours", "not a SLURM time"), ("0", "is zero"),
])
def test_parse_time_bad(value, message):
    with pytest.raises(ValueError, match=message):
        parse_time(value)


# -------------------------------------------------------------- check_option

@pytest.mark.parametrize("name, value", [
    ("account", "AIFAC_S07_172"), ("account", 1234),          # integer read as text
    ("time", "1-00:00:00"), ("nodes", 2), ("nodes", "2-4"),
    ("exclusive", True), ("exclusive", "user"), ("exclusive", False),
    ("contiguous", True), ("nice", True), ("nice", 10),
    ("mem", "16G"), ("mem", 0), ("mem-per-cpu", 2000),
    ("gres", "gpu:1"), ("gres", "gpu:a100:2,shard:1"), ("gres", "gpu"),
    ("gpus", 4), ("gpus-per-task", "a100:1"),
    ("hint", "nomultithread"), ("mail-type", "END,FAIL"), ("mail-type", "ALL"),
    ("profile", "Energy,Task"), ("propagate", True), ("propagate", "STACK,CORE"),
    ("signal", "B:USR1@300"), ("signal", "10"), ("distribution", "block:cyclic"),
    ("export", "ALL,OMP_PLACES=cores"), ("export", "NONE"), ("priority", "TOP"),
    ("licenses", "a,b"), ("licenses", "a|b"), ("max-pids", "max"),
    ("wait-all-nodes", 1), ("oom-kill-step", 0), ("no-kill", "off"),
    ("kv", '{"run": "Au"}'), ("extra-node-info", "2:*:1"),
])
def test_good_options(name, value):
    assert check_option(name, value) is None


@pytest.mark.parametrize("name, value, message", [
    # names
    ("A", "x", "long name account"),
    ("partiton", "x", "did you mean partition"),
    ("ntasks_per_node", 1, "'-' between words: ntasks-per-node"),
    ("job-name", "x", "not allowed: XBulk names each job"),
    ("dependency", "afterok:1", "not allowed"),
    ("teleport", 1, "unknown sbatch option"),
    # types and values
    ("time", 7200, "between quotes"),
    ("ntasks", "4", "expected an integer"),
    ("ntasks", True, "expected an integer"),
    ("ntasks", 0, "must be >= 1"),
    ("contiguous", "yes", "expected true or false"),
    ("exclusive", "everyone", "not allowed; sbatch accepts"),
    ("hint", "NoMultithread", "is written 'nomultithread'"),
    ("mail-type", "end", "is written 'END'"),
    ("mail-type", "NONE,END", "NONE cannot be combined"),
    ("mail-type", ["END"], "separated by commas"),
    ("mem", "16GB", "<number>[K|M|G|T]"),
    ("mem", -1, "<number>[K|M|G|T]"),
    ("nodes", "4-2", "positive integer"),
    ("nodes", "1-15:4", "positive integer"),           # sbatch form not accepted
    ("gres", "gpu=1", "name[:type][:count]"),
    ("gpus", "four", "[type:]count"),
    ("signal", "B USR1", "syntax"),
    ("licenses", "a,b|c", "not both"),
    ("export", "NONE,PATH", "syntax"),
    ("nice", 3e9, "expected an integer"),
])
def test_bad_options(name, value, message):
    assert message in check_option(name, value)


def test_normalize():
    """Values compared in the relations; flags given false are left out."""
    assert normalize({"mem": "2G", "tmp": "512K", "time": "01:00:00", "nodes": "2-4",
                      "gpus": "a100:4,v100:2", "exclusive": True, "contiguous": False}) == {
        "mem": 2048, "tmp": 0.5, "time": 3600, "nodes": 2, "gpus": 6, "exclusive": True}


# --------------------------------------------------------------- relations

def test_leonardo_is_fine():
    assert check_options(LEONARDO) is None


@pytest.mark.parametrize("changes, message", [
    ({"mem": "100G", "mem-per-cpu": "4G"}, "mutually exclusive"),
    ({"mem-per-cpu": "4G", "mem-per-gpu": "4G"}, "mutually exclusive"),
    ({"exclusive": True, "oversubscribe": True}, "exclusive and oversubscribe"),
    ({"core-spec": 1, "thread-spec": 1}, "core-spec cannot be used with thread-spec"),
    ({"requeue": True, "no-requeue": True}, "contradict"),
    ({"cpus-per-gpu": 8}, "cpus-per-gpu is not compatible with cpus-per-task"),
    ({"hint": "nomultithread", "threads-per-core": 1}, "silently drop the hint"),
    ({"extra-node-info": "2:16", "hint": "compute_bound"}, "extra-node-info is mutually"),
    ({"ntasks-per-core": 2, "threads-per-core": 1}, "cannot be greater than threads-per-core"),
    ({"gpus-per-node": 1}, "gpus-per-node is mutually exclusive with gres=gpu"),
    ({"gpus-per-socket": 1}, "needs sockets-per-node"),
    ({"ntasks-per-gpu": 1}, "ntasks-per-gpu is not compatible with ntasks-per-node"),
    ({"gpus": 1, "nodes": 2}, "at least one GPU per node"),
    ({"time-min": "03:00:00"}, "time-min = '03:00:00', time = '02:00:00'"),   # shown as written
    ({"distribution": "arbitrary"}, "arbitrary distribution"),
    ({"batch": "a100"}, "subset of constraint"),
    ({"resv-ports": 2}, "needs stepmgr"),
    ({"ntasks": 0}, "ntasks: 0 is out of range"),      # single option first
])
def test_relations(changes, message):
    assert message in check_options({**LEONARDO, **changes})


def test_relations_that_hold():
    """Combinations that look close to the ones above but are fine."""
    base = {"time": "02:00:00"}
    assert check_options({**base, "gpus-per-node": 4, "gres": "shard:1"}) is None
    assert check_options({**base, "gpus-per-task": 1, "ntasks": 4}) is None
    assert check_options({**base, "gpus-per-task": 1, "ntasks-per-node": 4}) is None
    assert check_options({**base, "time-min": "01:00:00"}) is None
    assert check_options({**base, "exclusive": True, "oversubscribe": False}) is None
    assert check_options({**base, "ntasks-per-core": 1, "threads-per-core": 2}) is None


def test_gpus_per_task_needs_tasks():
    """The relation with {set: false} in "when" (rules.py decides it)."""
    assert "explicit number of tasks" in check_options({"time": "01:00:00", "gpus-per-task": 1})


# ------------------------------------------------------------- check_launch

def test_launch_leonardo():
    assert check_launch(LEONARDO, SETUP, PW) is None
    assert check_launch(LEONARDO, [], None) is None             # no pw_command yet


@pytest.mark.parametrize("options, setup, command, message", [
    # 1. processes of the command = tasks of the job
    ({"ntasks": 4}, [], "mpirun -np 8 pw.x", "starts 8 MPI processes, but the job has 4"),
    ({"nodes": 2, "ntasks-per-node": 4}, [], "srun -n 4 pw.x", "job has 8 task(s)"),
    ({"ntasks": 4}, [], "srun --ntasks=2 pw.x", "starts 2 MPI processes"),
    # 2. pw.x levels
    ({"ntasks": 8}, [], "mpirun -np 8 pw.x -nk 3", "pw.x -nk 3: the pools must divide"),
    ({"ntasks": 8}, [], "mpirun -np $SLURM_NTASKS pw.x -ni 2 -npool 3", "-nk 3"),
    ({"ntasks": 8}, [], "srun pw.x -ni 3", "pw.x -ni 3: the images"),
    ({"ntasks": 8}, [], "srun pw.x -nk 4 -nb 3", "pw.x -nb 3"),
    ({"ntasks": 8}, [], "srun pw.x -npot 3", "pw.x -ni 3"),          # alias of -ni (QE 7.4.1)
    # 3. task groups (-nt = -ntg = -nyfft): divide a band group; none with GPUs
    ({"ntasks": 8}, [], "srun pw.x -nk 2 -nt 3", "the task groups must divide the processes "
                                                 "of a band group (4)"),
    ({"ntasks": 8}, [], "srun pw.x -nyfft 3", "pw.x -nt 3"),
    ({"ntasks-per-node": 4, "gres": "gpu:4"}, [], "srun pw.x -ntg 2", "No task groups for GPUs"),
    # 4. diagonalization grid: square, not above the processes
    ({"ntasks": 8}, [], "srun pw.x -nd 2", "pw.x would silently use 1"),
    ({"ntasks": 8}, [], "srun pw.x -ndiag 6", "pw.x would silently use 4"),
    ({"ntasks": 8}, [], "srun pw.x -nd 16", "more than the 8 MPI processes"),
    # 4. threads
    ({"cpus-per-task": 8}, ["export OMP_NUM_THREADS=4"], "pw.x", "OMP_NUM_THREADS=4"),
    ({"cpus-per-task": 8}, [], "mpirun --map-by socket:PE=4 pw.x", "PE=4"),
    # 5. GPUs
    ({"ntasks-per-node": 2, "gres": "gpu:4"}, [], "pw.x", "4 GPUs per node but 2 task"),
    ({"ntasks": 1, "gres": "gpu:a100:2"}, [], "pw.x", "2 GPUs per node but 1 task"),
    ({"ntasks-per-node": 1, "gpus-per-node": 2}, [], "pw.x", "2 GPUs per node"),
])
def test_launch_problems(options, setup, command, message):
    assert message in check_launch(options, setup, command)


@pytest.mark.parametrize("options, setup, command", [
    ({"ntasks": 8}, [], "mpirun -np 8 pw.x -nk 2 -nd 4"),
    ({"nodes": 2, "ntasks-per-node": 4}, [], "mpirun -np 8 pw.x -ni 2 -nk 2 -nb 2"),
    ({"nodes": "1-2", "ntasks-per-node": 4}, [], "mpirun -np 6 pw.x"),   # range: unknown
    ({"cpus-per-task": 8}, ["export OMP_NUM_THREADS=8"], "mpirun --map-by socket:PE=8 pw.x"),
    ({"ntasks-per-node": 4, "gres": "gpu:4"}, [], "pw.x"),
    ({"ntasks-per-node": 8, "gres": "gpu:4"}, [], "pw.x"),     # GPUs shared: allowed
    ({"ntasks": 4}, [], "mpirun -np 4 'pw.x"),                 # cannot be split: skipped
    ({"ntasks": 8}, [], "mpirun -np 8 pw.x -nk 2 -nt 2"),      # task groups divide 4
    ({"ntasks": 8}, [], "mpirun -np 8 pw.x -pools 3"),         # not a pw.x option: ignored
    ({"ntasks": 8}, [], "mpirun -np 8 pw.x -images 3"),        # (pw.x: "unexpected argument")
])
def test_launch_fine(options, setup, command):
    assert check_launch(options, setup, command) is None


# ------------------------------------------------------------ format_option

@pytest.mark.parametrize("name, value, line", [
    ("account", "ABC", "#SBATCH --account=ABC"),
    ("nodes", 2, "#SBATCH --nodes=2"),
    ("exclusive", True, "#SBATCH --exclusive"),
    ("exclusive", "user", "#SBATCH --exclusive=user"),
    ("comment", "Au run", '#SBATCH --comment="Au run"'),
    ("comment", 'say "hi"', '#SBATCH --comment="say \\"hi\\""'),
    ("contiguous", False, None),
])
def test_format_option(name, value, line):
    assert format_option(name, value) == line


# ------------------------------------------------------------------ template

def test_template_lists_every_option():
    """input_template.yaml (PART 3) explains every option of the database, and
    names the reserved ones: a new option in the database needs its line there."""
    from pathlib import Path
    import re
    text = (Path(__file__).parents[1] / "input_template.yaml").read_text()
    missing = [name for name in OPTIONS if not re.search(rf"^#     {re.escape(name)}: ", text, re.M)]
    assert missing == []
    reserved = text.split("# NOT ALLOWED")[1].split("cluster:")[0]
    assert all(name in reserved for name in RESERVED)
