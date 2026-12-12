"""Check the sbatch options of the YAML against XBulk/data/sbatch_options.yaml.

Without these checks a typo in the cluster section ("partiton") would reach
the job script, and sbatch would refuse it, or silently do something else.
From the second phase on sbatch is called by the daemon, in the background,
where nobody reads the error at once. So the YAML is checked when it is read
(cluster.read_cluster), and the job scripts are given to "sbatch --test-only"
at every "XBulk run" (orchestrator._test_options), before anything is
submitted.

What is checked here, and what is left to SLURM (decision of 2026-12-11):
- here: the NAME of every option (known, long form, not reserved, with a hint
  for typos), true/false for flags, and the few values XBulk reads itself:
  time (pw.x's max_seconds is set from it) and the counts that check_launch
  compares with pw_command (nodes, ntasks, ntasks-per-node, cpus-per-task,
  gpus-per-node, gres). The database lists every option of sbatch (Slurm 26.11
  man page) with its meaning, and the options XBulk does not allow (reserved,
  each with the reason); its header explains the format;
- by SLURM (sbatch --test-only): every other value, and the combinations of
  options. The cluster knows what it accepts (its Slurm version, plugins,
  partitions); a copy of the man page here was large, could still be wrong,
  and had to be kept up to date. Its types, values and relations were removed.

Checks (each returns a message describing the first problem, or None):
- check_option(name, value): one option alone (name, flag, value of the
  options above).
- check_launch(options, setup, pw_command): the options against the command
  that starts pw.x and the setup lines (number of MPI processes, pools,
  threads, GPUs). It needs arithmetic, so it is code, not database.
Plus format_option(name, value): the "#SBATCH ..." line of an option.

Used by cluster.read_cluster (check_option on each option of cluster.sbatch and
cluster.sbatch_by_kind; check_launch on the options of each kind) and
slurm.job_script (format_option); parse_time also by cluster.walltime_seconds.
"""

import difflib
import re
import shlex
from pathlib import Path

import yaml

DATABASE = Path(__file__).parent / "data" / "sbatch_options.yaml"

# Fields an option of the database may have (meaning in the header of the file)
_FIELDS = {"short", "group", "meaning", "flag", "bare"}

# Groups of options, in the order of input_template.yaml (PART 3)
GROUPS = ("queue", "time", "tasks", "nodes", "cpus", "memory", "gpus", "placement",
          "failures", "notify", "environment")


# ------------------------------------------------------------------ time

def parse_time(text):
    """Seconds of a SLURM time limit, written in one of the SLURM formats:
    "minutes", "minutes:seconds", "hours:minutes:seconds", "days-hours",
    "days-hours:minutes", "days-hours:minutes:seconds".

    Only text is accepted: YAML reads 02:00:00 WITHOUT quotes as the number 7200
    (base-60 notation of YAML 1.1), and SLURM would read 7200 as minutes.
    Zero (for SLURM: no limit) is refused: XBulk needs a limit, from which
    pw.x's max_seconds is set. Raises ValueError with the reason.
    Used by VALUES ("time") and cluster.walltime_seconds.
    """
    if not isinstance(text, str):
        raise ValueError(f"write it between quotes, e.g. \"02:00:00\" (got {text!r})")
    # (?:(\d+)-)? : optional "days-"; then 1 to 3 numbers separated by ":"
    match = re.fullmatch(r"(?:(\d+)-)?(\d+)(?::(\d+))?(?::(\d+))?", text.strip())
    if match is None:
        raise ValueError(f"{text!r} is not a SLURM time (e.g. \"02:00:00\" or \"1-12:00:00\")")
    days, *parts = match.groups()
    numbers = [int(x) for x in parts if x is not None]
    if days is not None:
        # days-hours[:minutes[:seconds]]
        numbers += [0] * (3 - len(numbers))
        hours, minutes, seconds = numbers
        hours += 24 * int(days)
    elif len(numbers) == 3:
        hours, minutes, seconds = numbers
    else:
        # minutes or minutes:seconds
        hours, (minutes, seconds) = 0, (numbers + [0])[:2]
    total = 3600 * hours + 60 * minutes + seconds
    if total <= 0:
        raise ValueError(f"{text!r} is zero (for SLURM: no limit); XBulk needs a time limit")
    return total


# ------------------------------------------- values that XBulk reads itself
# Each converter takes the value as read from YAML and returns the number
# XBulk uses (seconds, a count), or raises ValueError with the reason.

def _positive(value):
    """A whole number >= 1 (ntasks, ntasks-per-node, cpus-per-task)."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"expected a whole number >= 1, got {value!r}")
    return value


def _count_range(value):
    """<n> or "<min>-<max>" (nodes) -> the minimum."""
    if isinstance(value, int) and not isinstance(value, bool) and value >= 1:
        return value
    match = re.fullmatch(r"(\d+)(?:-(\d+))?", value) if isinstance(value, str) else None
    if match is None or int(match[1]) < 1 or (match[2] and int(match[2]) < int(match[1])):
        raise ValueError(f"expected a positive integer or \"<min>-<max>\", got {value!r} "
                         "(the other forms of sbatch are not accepted by XBulk)")
    return int(match[1])


# name[:type][:count], count possibly with a suffix k, m, g, t, p (x 1024^n)
_GRES_ITEM = r"[A-Za-z][\w./-]*(:[A-Za-z][\w.-]*)?(:\d+[kKmMgGtTpP]?)?"


def _gres(value):
    """name[:type][:count][,...]: its syntax only (the GPUs in it are counted
    by _gpus_per_node)."""
    if not isinstance(value, str) or not re.fullmatch(f"{_GRES_ITEM}(,{_GRES_ITEM})*", value):
        raise ValueError(f"expected name[:type][:count][,...], e.g. \"gpu:1\" or "
                         f"\"gpu:a100:2\", got {value!r}")
    return value


def _gpu_count(value):
    """[type:]count[,...] (gpus-per-node) -> the total count."""
    if isinstance(value, int) and not isinstance(value, bool) and value >= 1:
        return value
    item = r"(?:[A-Za-z][\w.-]*:)?(\d+)"
    if not isinstance(value, str) or not re.fullmatch(f"{item}(,{item})*", value):
        raise ValueError(f"expected [type:]count, e.g. 4 or \"a100:4\", got {value!r}")
    return sum(int(n) for n in re.findall(r"(?:^|[:,])(\d+)(?=,|$)", value))


def _time(value):
    return parse_time(value)


# The options whose value XBulk reads (time: max_seconds; the others:
# check_launch). Every other value goes to sbatch as written.
VALUES = {"time": _time, "nodes": _count_range, "ntasks": _positive,
          "ntasks-per-node": _positive, "cpus-per-task": _positive,
          "gpus-per-node": _gpu_count, "gres": _gres}


def _convert(name, value):
    """(value XBulk uses, None) or (None, message), for one option:
    - a flag, or a "bare" option given true/false: True, or (None, None) for
      false (the option is not written: format_option);
    - an option of VALUES: its converter;
    - any other: a text or a number, as written (SLURM checks it).
    Used by check_option and counts."""
    entry = OPTIONS[name]
    if entry.get("flag") or (entry.get("bare") and isinstance(value, bool)):
        if not isinstance(value, bool):
            return None, f"expected true or false, got {value!r}"
        return (True, None) if value else (None, None)
    if name in VALUES:
        try:
            return VALUES[name](value), None
        except ValueError as error:
            return None, str(error)
    # bool is refused: "true" for an option with a value is a mistake, and
    # YAML reads yes/no/on/off as booleans too
    if isinstance(value, bool) or not isinstance(value, (str, int, float)):
        return None, f"expected a value (text or number), got {value!r}"
    return value, None


# ---------------------------------------------------------------- the database

def _load(path):
    """Read the database and check that it is well formed. Returns
    (OPTIONS, RESERVED, SHORT). A mistake in the file is a bug of XBulk, not
    of the user's input, so it raises RuntimeError, at import time."""
    data = yaml.safe_load(path.read_text())
    if set(data) != {"options", "reserved"}:
        raise RuntimeError(f"{path.name}: expected the sections options and reserved")
    options, reserved, short = data["options"], data["reserved"], {}
    for name, entry in options.items():
        where = f"{path.name}: {name}"
        if set(entry) - _FIELDS:
            raise RuntimeError(f"{where}: unknown field {sorted(set(entry) - _FIELDS)}")
        if entry.get("group") not in GROUPS or not entry.get("meaning"):
            raise RuntimeError(f"{where}: missing or unknown group, or no meaning")
        if name in reserved:
            raise RuntimeError(f"{where}: also in reserved")
        if entry.get("flag") and entry.get("bare"):
            raise RuntimeError(f"{where}: flag (no value) and bare (optional value)")
        if name in VALUES and (entry.get("flag") or entry.get("bare")):
            raise RuntimeError(f"{where}: XBulk reads its value, it cannot be a flag")
    for name, entry in {**options, **reserved}.items():
        if "short" in entry:
            if entry["short"] in short:
                raise RuntimeError(f"{path.name}: -{entry['short']} used twice")
            short[entry["short"]] = name
        if name in reserved and not entry.get("why"):
            raise RuntimeError(f"{path.name}: reserved {name} without why")
    if set(VALUES) - set(options):
        raise RuntimeError(f"{path.name}: VALUES names an option it does not have")
    return options, reserved, short


# OPTIONS: name -> entry; RESERVED: name -> {short, why}; SHORT: letter ->
# long name. Read once, when XBulk is imported.
OPTIONS, RESERVED, SHORT = _load(DATABASE)


# ------------------------------------------------------------- single option

def _name_problem(name):
    """Message if `name` is not an option the YAML may contain, else None."""
    if not isinstance(name, str):
        return f"{name!r} is not an option name"
    if name in SHORT:
        return f"write the long name {SHORT[name]} (not -{name})"
    if name in RESERVED:
        return f"not allowed: {RESERVED[name]['why']}"
    if name in OPTIONS:
        return None
    if name.replace("_", "-") in OPTIONS:
        return f"sbatch options use '-' between words: {name.replace('_', '-')}"
    close = difflib.get_close_matches(name, OPTIONS, n=3, cutoff=0.6)
    hint = f"; did you mean {' or '.join(close)}?" if close else ""
    return f"unknown sbatch option{hint}"


def check_option(name, value):
    """Return None if XBulk accepts "--name=value", else a short message.
    name: the long name without "--", as written in the YAML; value: as read
    from YAML. Only the name, flags and the values of VALUES are checked:
    the rest is sbatch's job (sbatch --test-only). Used by
    cluster._sbatch_options."""
    problem = _name_problem(name)
    if problem:
        return problem
    return _convert(name, value)[1]


def counts(options):
    """{name: value} of options already checked, with the values of VALUES
    as XBulk uses them (time in seconds, nodes as its minimum, gpus-per-node
    as its total), flags True, the rest as written; flags given false are left
    out (not written). Used by check_launch."""
    result = {}
    for name, value in options.items():
        converted, _ = _convert(name, value)
        if converted is not None:
            result[name] = converted
    return result


# --------------------------------------------------------------- job script

def format_option(name, value):
    """The "#SBATCH" line of one checked option, or None if it is not written
    (a flag given false). true -> "--name"; a text with spaces or quotes is
    written between double quotes, which sbatch removes when it reads the line.
    Used by slurm.job_script."""
    if value is False or value is None:
        return None
    if value is True:
        return f"#SBATCH --{name}"
    text = str(value)
    if re.search(r"[\s\"'#]", text):
        text = '"' + text.replace('"', '\\"') + '"'
    return f"#SBATCH --{name}={text}"


# ---------------------------------------------------- agreement with pw.x

# pw.x command line options of the parallelization levels, every alias -> one
# name, exactly as the CASE lines of QE 7.4.1 Modules/command_line_options.f90
# (read 2026-12-11). An option not listed there (e.g. "-pools") is only
# reported by pw.x as an "unexpected argument" and ignored: it is not read here.
# "-nt" and its aliases set both the task groups and nyfft (nyfft_ = ntg_).
_PW_FLAGS = {
    "-ni": "images", "-nimage": "images", "-nimages": "images", "-npot": "images",
    "-nk": "pools", "-npool": "pools", "-npools": "pools",
    "-nb": "bands", "-nband": "bands", "-nbgrp": "bands", "-nband_group": "bands",
    "-nt": "taskgroups", "-ntg": "taskgroups", "-ntask_groups": "taskgroups",
    "-nyfft": "taskgroups",
    "-nd": "diag", "-ndiag": "diag", "-northo": "diag", "-nproc_diag": "diag",
    "-nproc_ortho": "diag",
}
# Options of mpirun / mpiexec / srun that give the number of processes
_NP_FLAGS = {"-np", "-n", "--np", "--n", "--ntasks"}


def _literal(text):
    """An integer written as such ("4"), or None ("$SLURM_NTASKS", ...)."""
    return int(text) if text is not None and re.fullmatch(r"\d+", text) else None


def _exact(raw, name):
    """The value of a count option if it is one number (not a range), else None."""
    value = raw.get(name)
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    return _literal(value) if isinstance(value, str) else None


def _launch_numbers(pw_command):
    """From the pw.x command: (MPI processes or None, PE=<n> of --map-by or
    None, {"images": n, "pools": n, ...} of pw.x). Only literal numbers are
    read; shell variables ($SLURM_NTASKS) are left out. None if the command
    cannot be split like a shell line or has no pw.x."""
    try:
        words = shlex.split(pw_command)
    except ValueError:
        return None
    where = next((i for i, w in enumerate(words) if w.endswith("pw.x")), None)
    if where is None:
        return None
    launcher, arguments = words[:where], words[where + 1:]
    processes = None
    for i, word in enumerate(launcher):
        if word in _NP_FLAGS and i + 1 < len(launcher):
            processes = _literal(launcher[i + 1])
        elif re.fullmatch(r"--(np|ntasks)=\d+", word):
            processes = int(word.split("=")[1])
    pe = re.search(r"PE=(\d+)", " ".join(launcher))
    levels = {}
    for i, word in enumerate(arguments[:-1]):
        if word in _PW_FLAGS and _literal(arguments[i + 1]) is not None:
            levels[_PW_FLAGS[word]] = int(arguments[i + 1])
    return processes, (int(pe[1]) if pe else None), levels


def _gpus_per_node(raw, normalized):
    """GPUs per node from gres (gpu[:type][:count], count 1 if missing) or
    gpus-per-node, else None."""
    if "gpus-per-node" in normalized:
        return normalized["gpus-per-node"]
    gres = raw.get("gres")
    if not isinstance(gres, str):
        return None
    # each "gpu", "gpu:2", "gpu:a100:2" item of the comma list; (?=,|$): the
    # item ends there (so "gpus:2" or "gpu:2k" are not read as GPUs)
    items = re.finditer(r"(?:^|,)gpu(?::[A-Za-z][\w.-]*)?(?::(\d+))?(?=,|$)", gres)
    found = [int(m[1] or 1) for m in items]
    return sum(found) if found else None


def check_launch(options, setup, pw_command):
    """Return None if the sbatch options agree with the command that starts
    pw.x and with the setup lines, else a message. Only numbers written as
    such are compared: "$SLURM_NTASKS" always agrees.

    options:    {name: value} already checked (check_option), one kind
    setup:      the shell lines before pw.x (cluster.setup)
    pw_command: the command without -input (cluster.pw_command), or None

    Checks, in order (sources: QE 7.4.1, read on GitLab on 2026-12-11):
    1. MPI processes of the command (-np, -n, --ntasks) = tasks of the job
       (ntasks, or nodes x ntasks-per-node);
    2. pw.x levels, each 1 <= n <= the processes of the level above and a
       divisor of them, or pw.x stops (errore): images of all processes
       (Modules/mp_images.f90: "n. of images must be divisor of nproc"),
       pools of an image (mp_pools.f90: "invalid number of pools,
       parent_nproc /= nproc_pool * npool"), band groups of a pool
       (mp_bands.f90: "n. of band groups must be divisor of parent_nproc");
    3. task groups (-nt, = nyfft): they divide the processes of a band group
       (mp_bands.f90: "nyfft value incompatible with nproc_bgrp"); with GPUs
       (a GPU build) more than 1 stops pw.x (Modules/mp_global.f90, under
       __CUDA: "No task groups for GPUs");
    4. -nd: pw.x takes min(-nd, processes of its group), then the largest
       square not above it (LAXlib/la_helper.f90 init_ortho_group,
       distools.f90 grid2d_dims: INT(SQRT(n))**2), SILENTLY: a non-square
       value, or one above the processes, would not be what is used;
    5. OMP_NUM_THREADS=<n> in setup and PE=<n> of mpirun --map-by equal
       cpus-per-task (each MPI process has cpus-per-task CPUs);
    6. tasks per node >= GPUs per node. NOT a rule of pw.x (QE 7.4.1 only
       warns, Modules/environment.f90, when the processes exceed twice the
       GPUs: "High GPU oversubscription"): a rule of good use, since QE's GPU
       version runs one MPI process per GPU and the GPUs beyond the
       processes would be paid for and stay idle.
    Used by cluster.read_cluster.
    """
    normalized = counts(options)
    numbers = _launch_numbers(pw_command) if pw_command else None
    nodes = _exact(options, "nodes") if "nodes" in options else 1      # sbatch: 1 node
    tasks = normalized.get("ntasks")
    if tasks is None and "ntasks-per-node" in normalized and nodes is not None:
        tasks = nodes * normalized["ntasks-per-node"]
    per_node = normalized.get("ntasks-per-node")
    if per_node is None and nodes == 1:
        per_node = tasks
    cpus = normalized.get("cpus-per-task")

    if numbers is not None:
        processes, pe, levels = numbers
        # 1. processes of the command = tasks of the job
        if processes is not None and tasks is not None and processes != tasks:
            return (f"pw_command starts {processes} MPI processes, but the job has {tasks} "
                    "task(s) (ntasks, or nodes x ntasks-per-node): make them equal, or use "
                    "$SLURM_NTASKS in pw_command")
        # 2. parallelization levels of pw.x; left: processes of one group of
        #    the level (n > left also fails: left % n = left)
        total = processes if processes is not None else tasks
        if total is not None:
            left = total
            for level, flag in (("images", "-ni"), ("pools", "-nk"), ("bands", "-nb")):
                n = levels.get(level, 1)
                if n < 1 or left % n:
                    return (f"pw.x {flag} {n}: the {level} must divide the MPI processes "
                            f"({left} at this level, {total} in total); pw.x stops otherwise")
                left //= n
            # 3. task groups: a divisor of the processes of a band group
            groups = levels.get("taskgroups", 1)
            if groups < 1 or left % groups:
                return (f"pw.x -nt {groups}: the task groups must divide the processes of "
                        f"a band group ({left}); pw.x stops otherwise")
        if levels.get("taskgroups", 1) > 1 and _gpus_per_node(options, normalized):
            return (f"pw.x -nt {levels['taskgroups']}: pw.x built for GPUs stops with "
                    "\"No task groups for GPUs\": leave out -nt")
        # 4. diagonalization grid: a square, not above the processes
        diag = levels.get("diag")
        if diag is not None and round(diag ** 0.5) ** 2 != diag:
            return (f"pw.x -nd {diag}: the diagonalization uses a square number of "
                    f"processes (1, 4, 9, ...); pw.x would silently use "
                    f"{int(diag ** 0.5) ** 2}")
        if diag is not None and total is not None and diag > total:
            return (f"pw.x -nd {diag}: more than the {total} MPI processes; pw.x would "
                    "silently use fewer")
        # 5b. PE=<n> of --map-by
        if pe is not None and cpus is not None and pe != cpus:
            return (f"pw_command binds {pe} cores per process (PE={pe}), but cpus-per-task "
                    f"is {cpus}: make them equal, or use PE=$SLURM_CPUS_PER_TASK")

    # 5a. OpenMP threads
    threads = [int(m[1]) for line in setup
               for m in re.finditer(r"\bOMP_NUM_THREADS=(\d+)\b", line)]
    if threads and cpus is not None and threads[-1] != cpus:
        return (f"setup sets OMP_NUM_THREADS={threads[-1]}, but cpus-per-task is {cpus}: "
                "make them equal, or use OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK")

    # 6. one GPU per MPI process (a rule of good use, see above)
    gpus = _gpus_per_node(options, normalized)
    if gpus is not None and per_node is not None and per_node < gpus:
        return (f"{gpus} GPUs per node but {per_node} task(s) per node: pw.x uses one GPU "
                "per MPI process, the other GPUs would stay idle (raise ntasks-per-node)")
    return None
