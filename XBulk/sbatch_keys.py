"""Check the sbatch options of the YAML against XBulk/data/sbatch_options.yaml.

The twin of pw_keys.py, for SLURM. Without these checks a mistake in the
cluster section (a typo, a wrong memory unit, two options that exclude each
other) would reach the job script, and sbatch would refuse it, or silently
do something else (e.g. a --hint dropped because of --ntasks-per-core).
Worse, from the second phase on sbatch is called by a job (the last task of
a phase), where nobody reads the error at once: the run would stop until
the user looks at it. So every problem is reported when the YAML is read.

The database lists every option of sbatch (Slurm 26.11 man page) with its
type, allowed values or syntax, the options XBulk does not allow (reserved,
each with the reason), and the relations between options (evaluated by
rules.py, as for pw.x). Its header explains the format.

Checks (each returns a message describing the first problem, or None):
- check_option(name, value): one option alone (name, type, value).
- check_options(options): every option, then the relations.
- check_launch(options, setup, pw_command): the options against the command
  that starts pw.x and the setup lines (number of MPI processes, pools,
  threads, GPUs). It needs arithmetic, so it is code, not database.
Plus format_option(name, value): the "#SBATCH ..." line of an option.

Used by cluster.read_cluster (check_option on each option of cluster.sbatch and
cluster.sbatch_by_kind; check_options and check_launch on the options of each
kind) and slurm.job_script (format_option); parse_time also by
cluster.walltime_seconds.
"""

import difflib
import re
import shlex
from pathlib import Path

import yaml

from . import rules

DATABASE = Path(__file__).parent / "data" / "sbatch_options.yaml"

# Fields an option of the database may have (meaning in the header of the file)
_FIELDS = {"type", "short", "group", "meaning", "comment", "values", "alone", "bare",
           "pattern", "syntax", "ge", "gt", "le", "lt"}

# Groups of options, in the order of input_template.yaml (PART 3)
GROUPS = ("queue", "time", "tasks", "nodes", "cpus", "memory", "gpus", "placement",
          "failures", "notify", "environment")

# Memory units of SLURM -> MiB (no unit: MiB)
_MIB = {"K": 1 / 1024, "M": 1, "G": 1024, "T": 1024 ** 2}


# ------------------------------------------------------------------ time

def parse_time(text):
    """Seconds of a SLURM time limit, written in one of the SLURM formats:
    "minutes", "minutes:seconds", "hours:minutes:seconds", "days-hours",
    "days-hours:minutes", "days-hours:minutes:seconds".

    Only text is accepted: YAML reads 02:00:00 WITHOUT quotes as the number 7200
    (base-60 notation of YAML 1.1), and SLURM would read 7200 as minutes.
    Zero (for SLURM: no limit) is refused: XBulk needs a limit, from which
    pw.x's max_seconds is set. Raises ValueError with the reason.
    Used by _convert (type "time") and cluster.walltime_seconds.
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


# --------------------------------------------------------- types of values
# Each converter takes (entry, value) and returns the value used in the
# relations (seconds, MiB, a count, ...), or raises ValueError with the reason.

def _integer(entry, value):
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"expected an integer, got {value!r}")
    return value


def _text(entry, value):
    # an integer is accepted as text (e.g. account: 1234)
    if isinstance(value, bool) or not isinstance(value, (str, int)):
        raise ValueError(f"expected a text, got {value!r}")
    value = str(value)
    # (?:...) groups the whole pattern, so that an "a|b" pattern must match
    # the whole value with either alternative
    if "pattern" in entry and not re.fullmatch(f"(?:{entry['pattern']})", value):
        raise ValueError(f"{value!r} does not follow the syntax {entry['syntax']}")
    return value


def _one_of(entry, value):
    """Message (or None) if value is not one of entry["values"]. Used by
    _choice and _choice_list. Texts are compared exactly; a value that differs
    only in upper/lower case gets a hint."""
    allowed = entry["values"]
    if any(rules.same(value, v) for v in allowed):
        return None
    if isinstance(value, str):
        same = [v for v in allowed if str(v).lower() == value.lower()]
        if same:
            return f"{value!r} is written {same[0]!r}"
    return f"{value!r} is not allowed; sbatch accepts {', '.join(repr(v) for v in allowed)}"


def _choice(entry, value):
    problem = _one_of(entry, value)
    if problem:
        raise ValueError(problem)
    return value


def _choice_list(entry, value):
    if not isinstance(value, str):
        raise ValueError(f"expected values separated by commas, e.g. "
                         f"{','.join(entry['values'][:2])!r}, got {value!r}")
    items = [item.strip() for item in value.split(",")]
    for item in items:
        problem = _one_of(entry, item)
        if problem:
            raise ValueError(problem)
    alone = [item for item in items if item in entry.get("alone", ())]
    if alone and len(items) > 1:
        raise ValueError(f"{alone[0]} cannot be combined with other values")
    return value


def _time(entry, value):
    return parse_time(value)


def _memory(entry, value):
    """<n>[K|M|G|T] or an integer (MiB) -> MiB."""
    if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
        return value
    match = re.fullmatch(r"(\d+)([KMGT])?", str(value)) if isinstance(value, str) else None
    if match is None:
        raise ValueError(f"expected <number>[K|M|G|T], e.g. \"16G\", got {value!r}")
    return int(match[1]) * _MIB[match[2] or "M"]


def _count_range(entry, value):
    """<n> or "<min>-<max>" -> the minimum."""
    if isinstance(value, int) and not isinstance(value, bool) and value >= 1:
        return value
    match = re.fullmatch(r"(\d+)(?:-(\d+))?", value) if isinstance(value, str) else None
    if match is None or int(match[1]) < 1 or (match[2] and int(match[2]) < int(match[1])):
        raise ValueError(f"expected a positive integer or \"<min>-<max>\", got {value!r} "
                         "(the other forms of sbatch are not accepted by XBulk)")
    return int(match[1])


# name[:type][:count], count possibly with a suffix k, m, g, t, p (x 1024^n)
_GRES_ITEM = r"[A-Za-z][\w./-]*(:[A-Za-z][\w.-]*)?(:\d+[kKmMgGtTpP]?)?"


def _gres(entry, value):
    if not isinstance(value, str) or not re.fullmatch(f"{_GRES_ITEM}(,{_GRES_ITEM})*", value):
        raise ValueError(f"expected name[:type][:count][,...], e.g. \"gpu:1\" or "
                         f"\"gpu:a100:2\", got {value!r}")
    return value


def _gpu_count(entry, value):
    """[type:]count[,...] -> the total count."""
    if isinstance(value, int) and not isinstance(value, bool) and value >= 1:
        return value
    item = r"(?:[A-Za-z][\w.-]*:)?(\d+)"
    if not isinstance(value, str) or not re.fullmatch(f"{item}(,{item})*", value):
        raise ValueError(f"expected [type:]count, e.g. 4 or \"a100:4\", got {value!r}")
    return sum(int(n) for n in re.findall(r"(?:^|[:,])(\d+)(?=,|$)", value))


TYPES = {"flag": None, "integer": _integer, "text": _text, "choice": _choice,
         "choice_list": _choice_list, "time": _time, "memory": _memory,
         "count_range": _count_range, "gres": _gres, "gpu_count": _gpu_count}


def _convert(entry, value):
    """(value for the relations, None) or (None, message). A flag, or a "bare"
    option given true, is True; a flag given false gives (None, None): the
    option is not written at all (see normalize)."""
    if entry["type"] == "flag" or (entry.get("bare") and isinstance(value, bool)):
        if not isinstance(value, bool):
            return None, f"expected true or false, got {value!r}"
        if not value:
            return None, None
        return True, None
    try:
        converted = TYPES[entry["type"]](entry, value)
    except ValueError as error:
        return None, str(error)
    for op, (symbol, holds) in rules.RANGE.items():
        if op in entry and not holds(converted, entry[op]):
            return None, f"{value!r} is out of range: it must be {symbol} {entry[op]}"
    return converted, None


# ---------------------------------------------------------------- the database

def _load(path):
    """Read the database and check that it is well formed. Returns
    (OPTIONS, RESERVED, RELATIONS, SHORT). A mistake in the file is a bug of
    XBulk, not of the user's input, so it raises RuntimeError, at import time."""
    data = yaml.safe_load(path.read_text())
    options, reserved, short = data["options"], data["reserved"], {}
    for name, entry in options.items():
        where = f"{path.name}: {name}"
        if set(entry) - _FIELDS or entry.get("type") not in TYPES:
            raise RuntimeError(f"{where}: unknown field or type")
        if entry.get("group") not in GROUPS or not entry.get("meaning"):
            raise RuntimeError(f"{where}: missing or unknown group, or no meaning")
        if name in reserved:
            raise RuntimeError(f"{where}: also in reserved")
        if ("values" in entry) != (entry["type"] in ("choice", "choice_list")):
            raise RuntimeError(f"{where}: values only (and always) for choice types")
        if "pattern" in entry and "syntax" not in entry:
            raise RuntimeError(f"{where}: a pattern needs a syntax for the message")
    for name, entry in {**options, **reserved}.items():
        if "short" in entry:
            if entry["short"] in short:
                raise RuntimeError(f"{path.name}: -{entry['short']} used twice")
            short[entry["short"]] = name
        if name in reserved and not entry.get("why"):
            raise RuntimeError(f"{path.name}: reserved {name} without why")
    relations = data["relations"]
    rules.check_format(relations, options.__contains__, path.name)
    return options, reserved, relations, short


# OPTIONS: name -> entry; RESERVED: name -> {short, why}; RELATIONS: list;
# SHORT: letter -> long name. Read once, when XBulk is imported.
OPTIONS, RESERVED, RELATIONS, SHORT = _load(DATABASE)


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
    """Return None if sbatch accepts "--name=value" (as far as the man page
    says), else a short message. name: the long name without "--", as written
    in the YAML; value: as read from YAML. Used by check_options and
    cluster._sbatch_options."""
    problem = _name_problem(name)
    if problem:
        return problem
    return _convert(OPTIONS[name], value)[1]


def normalize(options):
    """{name: value for the relations} of options already checked: time in
    seconds, memory in MiB, ...; flags given false are left out (not written).
    Used by check_options and check_launch."""
    result = {}
    for name, value in options.items():
        converted, _ = _convert(OPTIONS[name], value)
        if converted is not None:
            result[name] = converted
    return result


def check_options(options):
    """Return None if sbatch accepts all these options together, else a message
    about the first problem. options: {name: value}, e.g. cluster.sbatch merged
    with the override of one kind of calculation. First every option alone,
    then the relations of the database (rules.check_relations), compared on the
    normalized values and shown as written. Used by cluster.read_cluster."""
    for name, value in options.items():
        problem = check_option(name, value)
        if problem:
            return f"{name}: {problem}"
    return rules.check_relations(RELATIONS, normalize(options),
                                 lambda key, values: values.get(key), shown=options)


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
    counts = [int(m[1] or 1) for m in items]
    return sum(counts) if counts else None


def check_launch(options, setup, pw_command):
    """Return None if the sbatch options agree with the command that starts
    pw.x and with the setup lines, else a message. Only numbers written as
    such are compared: "$SLURM_NTASKS" always agrees.

    options:    {name: value} already checked (check_options), one kind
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
    normalized = normalize(options)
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
