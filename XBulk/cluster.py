"""The "cluster" and "notify" sections of the YAML: how pw.x runs with SLURM.

read_cluster checks the cluster section and returns a Cluster: every sbatch
option against data/sbatch_options.yaml (sbatch_keys.py), per kind of
calculation (sbatch_by_kind), the watchdog's options, and their agreement
with pw_command and setup (sbatch_keys.check_launch). read_notify turns the
notify section into the mail options of every job.

Moved here from config.py (2026-12-11) to keep that file readable;
config.py imports everything back, so "from XBulk.config import Cluster"
still works. Used by config.load_config (read_cluster, read_notify, KINDS);
Cluster is used by slurm.py, orchestrator.py, check.py, qe_input.py.
"""

import re
from dataclasses import dataclass

from .sbatch_keys import OPTIONS as SBATCH_OPTIONS
from .sbatch_keys import check_launch, check_option, check_options, parse_time
from .validate import ConfigError, mapping

# XBulk's kinds of calculation (the keys of qe_input.PW_CALCULATION; a test
# checks that the two agree). Defined here, not imported from qe_input, which
# imports config.py, which imports this module: cluster.sbatch_by_kind is keyed
# by them (read_cluster).
# The sbatch options XBulk writes itself, or does not allow, are the
# "reserved" ones of data/sbatch_options.yaml (sbatch_keys.RESERVED).
KINDS = ("scf", "relax", "vc-relax", "vc-relax-shape")

# The watchdog job (orchestrator._submit_watchdog): a tiny job submitted after
# each job array, which runs when the array has ended and moves the run on if
# no task did (PLAN.md, section 1). It inherits these groups of options of
# cluster.sbatch (data/sbatch_options.yaml, "group"): where to run and whom to
# mail, not the resources of pw.x. Then WATCHDOG_DEFAULTS, then cluster.watchdog.
WATCHDOG_GROUPS = ("queue",)
WATCHDOG_DEFAULTS = {"time": "00:10:00", "ntasks": 1, "cpus-per-task": 1}

# E-mails come only from the "notify" section (read_notify): with an address, every
# job and watchdog gets these options, and SLURM's controller sends a mail when
# a task FAILS, i.e. when XBulk needs the user (its advance failed: exit code 1,
# or it stopped the run: exit code 3; cli.py). Written by hand in the cluster
# section they are refused, so that notifications have one place only.
NOTIFY_OPTIONS = ("mail-type", "mail-user")

# The old, flat keys of the cluster section (before slurm.py), with where they go now
OLD_CLUSTER_KEYS = {"partition": "sbatch.partition", "nodes": "sbatch.nodes",
                    "ntasks": "sbatch.ntasks", "walltime": "sbatch.time",
                    "modules": "setup (as 'module load ...' lines)"}


@dataclass(frozen=True)
class Cluster:
    """How to run pw.x with SLURM. Made by read_cluster, used by slurm.job_script.

    Every field may be empty: the YAML can be loaded on a machine without
    SLURM (e.g. by examples/write_test_input.py); missing_for_submit says what
    is still needed before a job can be submitted (orchestrator._submit).
    """
    sbatch: dict = None            # option (long name, no "--") -> value, e.g. {"time": "02:00:00"}
    setup: tuple = ()              # shell lines run before pw.x (modules, exports)
    pw_command: str | None = None  # e.g. "mpirun -np $SLURM_NTASKS pw.x -nk 1" (no -input, no >)
    by_kind: dict = None           # kind (KINDS) -> options that replace those of sbatch
    watchdog: dict | None = None   # options of the watchdog job on top of the inherited
                                   # ones (watchdog_options); None: no watchdog job
    mail: dict = None              # {"mail-type": "FAIL", "mail-user": address} from the
                                   # notify section (load_config), or {}: no e-mails
                                   # for that kind, e.g. {"vc-relax": {"time": "06:00:00"}}

    def __post_init__(self):
        # a dict cannot be a default value of a dataclass field (it would be
        # shared by every Cluster): None becomes a new empty dict here.
        # object.__setattr__ is needed because the dataclass is frozen.
        for name in ("sbatch", "by_kind", "mail"):
            if getattr(self, name) is None:
                object.__setattr__(self, name, {})

    def options(self, kind=None):
        """The sbatch options of a job of this kind: sbatch, with the entries
        of by_kind[kind] in place of the same ones (kind None: sbatch alone).
        {**a, **b} is a new dict with a's entries, then b's (b wins).
        The mail options of the notify section come last (mail).
        Used by read_cluster (checks), time_seconds, slurm.job_script."""
        return {**self.sbatch, **self.by_kind.get(kind, {}), **self.mail}

    def watchdog_options(self):
        """The sbatch options of the watchdog job: the WATCHDOG_GROUPS options of
        sbatch (account, partition, qos, mail-type, ...), then
        WATCHDOG_DEFAULTS (10 minutes, one task, one CPU: the watchdog only runs
        "XBulk advance"), then cluster.watchdog, then the mail options of
        notify (a failed watchdog needs the user too). None if disabled
        (watchdog: false). Used by read_cluster (checks), slurm.watchdog_script, check.start."""
        if self.watchdog is None:
            return None
        inherited = {key: value for key, value in self.sbatch.items()
                     if SBATCH_OPTIONS[key]["group"] in WATCHDOG_GROUPS}
        return {**inherited, **WATCHDOG_DEFAULTS, **self.watchdog, **self.mail}

    def time_seconds(self, kind=None):
        """The time limit (sbatch "time") of a job of this kind, in seconds, or
        None if not given. Used by qe_input.check_config (max_seconds must be
        shorter)."""
        options = self.options(kind)
        if "time" not in options:
            return None
        return walltime_seconds(options["time"])

    def missing_for_submit(self):
        """What must still be given before submitting a job: [] if nothing.
        Every kind needs a time limit (in sbatch, or in its sbatch_by_kind).
        Used by orchestrator._submit before calling slurm.submit_job."""
        missing = []
        without = [kind for kind in KINDS if "time" not in self.options(kind)]
        if len(without) == len(KINDS):
            missing.append("cluster.sbatch.time")
        elif without:
            missing.append(f"cluster.sbatch.time (or a time in sbatch_by_kind for "
                           f"{', '.join(without)})")
        if not self.pw_command:
            missing.append("cluster.pw_command")
        return missing


def walltime_seconds(text):
    """Seconds of a SLURM time limit ("02:00:00", "1-12:00:00", "90" minutes, ...),
    or ConfigError. The formats and their checks are in sbatch_keys.parse_time
    (text only: YAML reads 02:00:00 without quotes as the number 7200; zero is
    refused). Used by read_cluster (check) and Cluster.time_seconds."""
    try:
        return parse_time(text)
    except ValueError as error:
        raise ConfigError(f"cluster.sbatch.time: {error}") from None


def _lines(value, name):
    """A list of shell lines (cluster.setup) -> tuple."""
    if value is None:
        return ()
    if not isinstance(value, list) or not all(isinstance(x, str) for x in value):
        raise ConfigError(f"{name}: expected a list of shell lines, e.g. [\"module load ...\"]")
    return tuple(value)


def _sbatch_options(value, name):
    """One set of sbatch options (cluster.sbatch, or one kind of
    cluster.sbatch_by_kind) -> dict, each option checked alone against
    data/sbatch_options.yaml (sbatch_keys.check_option: name, type, value).
    Empty entries count as not given. Used by read_cluster."""
    options = mapping(value if value is not None else {}, name,
                       optional=tuple(value or ()))
    for key, entry in options.items():
        if key in NOTIFY_OPTIONS:
            raise ConfigError(f"{name}.{key}: e-mails are set in the notify section "
                              "(notify: {email: <address>}), not here")
        problem = check_option(key, entry)
        if problem:
            raise ConfigError(f"{name}.{key}: {problem}")
    return dict(options)


def read_notify(data):
    """Check the "notify" section and return the mail options for every job, or
    {}. Empty or missing (also an empty email): no notifications, the user's
    choice. With an address: mail-type FAIL and mail-user, sent by SLURM.
    The address may also be a user name of the cluster (SLURM adds its mail
    domain). Used by config.load_config; the result goes to Cluster.mail."""
    data = mapping(data if data is not None else {}, "notify", optional=("email",))
    if "email" not in data:
        return {}
    email = data["email"]
    if (not isinstance(email, str) or re.search(r"\s", email)
            or ("@" in email and not re.fullmatch(r"[^@]+@[^@]+\.[^@]+", email))):
        raise ConfigError(f"notify.email: expected an e-mail address (or a user name of "
                          f"the cluster), got {email!r}")
    return {"mail-type": "FAIL", "mail-user": email}


def read_cluster(data):
    """Check the "cluster" section and return a Cluster.

    1. each option alone (_sbatch_options), in sbatch, sbatch_by_kind and
       watchdog;
    2. for every kind of calculation, the options of its jobs together
       (Cluster.options): the relations of the database
       (sbatch_keys.check_options), then the agreement with pw_command and
       setup (sbatch_keys.check_launch: MPI processes, pools, threads, GPUs);
    3. the options of the watchdog job together (Cluster.watchdog_options).
    Whether everything needed to submit is there is Cluster.missing_for_submit,
    so that a YAML without cluster details can still be used to write inputs.
    The result goes to slurm.job_script, called by orchestrator._submit.
    """
    if not isinstance(data, dict):
        raise ConfigError("cluster: expected a set of 'key: value' lines")
    data = {k: v for k, v in data.items() if v is not None}
    old = [k for k in data if k in OLD_CLUSTER_KEYS]
    if old:
        moves = "; ".join(f"{k} -> {OLD_CLUSTER_KEYS[k]}" for k in old)
        raise ConfigError(f"cluster: the format has changed ({moves}); "
                          "see input_template.yaml")
    # No python settings: the job scripts call the same python that runs XBulk
    # (slurm.job_script), so the virtual environment is never activated by hand
    data = mapping(data, "cluster",
                    optional=("sbatch", "sbatch_by_kind", "setup", "pw_command", "watchdog"))

    # 1. Each option alone
    sbatch = _sbatch_options(data.get("sbatch"), "cluster.sbatch")
    kinds = mapping(data.get("sbatch_by_kind", {}), "cluster.sbatch_by_kind",
                     optional=KINDS)
    by_kind = {kind: _sbatch_options(options, f"cluster.sbatch_by_kind.{kind}")
               for kind, options in kinds.items()}

    command = data.get("pw_command")
    if command is not None:
        if not isinstance(command, str) or "pw.x" not in command:
            raise ConfigError("cluster.pw_command: expected the command that runs pw.x, "
                              "e.g. \"mpirun -np $SLURM_NTASKS pw.x -nk 1\"")
        # XBulk adds "-input <name>.pwi > <name>.pwo" itself (slurm.job_script)
        if re.search(r"(^|\s)-(i|in|inp|input)(\s|$)|[<>]", command):
            raise ConfigError("cluster.pw_command: leave out -input and the redirections "
                              "(< >): XBulk adds them for each calculation")
    # watchdog: not given -> on, with the inherited options; false -> off;
    # a set of options -> on, with these on top
    watchdog = data.get("watchdog", {})
    if watchdog is False:
        watchdog = None
    elif watchdog is True:
        watchdog = {}
    else:
        watchdog = _sbatch_options(watchdog, "cluster.watchdog")
    cluster = Cluster(sbatch=sbatch, setup=_lines(data.get("setup"), "cluster.setup"),
                      pw_command=command, by_kind=by_kind, watchdog=watchdog)
    if cluster.watchdog is not None:
        problem = check_options(cluster.watchdog_options())
        if problem:
            raise ConfigError(f"cluster.watchdog (with the options it inherits from "
                              f"cluster.sbatch): {problem}")

    # 2. The options of each kind together. Kinds without an override have the
    #    same options as sbatch alone: checked once, as "cluster.sbatch".
    for kind in [None] + [k for k in KINDS if k in by_kind]:
        where = "cluster.sbatch" if kind is None else \
            f"cluster.sbatch + sbatch_by_kind.{kind}"
        options = cluster.options(kind)
        problem = check_options(options)
        if problem:
            raise ConfigError(f"{where}: {problem}")
        problem = check_launch(options, cluster.setup, command)
        if problem:
            raise ConfigError(f"{where}, setup and pw_command: {problem}")
    return cluster
