"""Run folders and the registry of runs: how a command or the daemon finds a run.

- resolve: a command line argument (the user's YAML, a run folder, or its copy
  input.yaml) -> the checked Config of the run;
- setup_logging: the logger "XBulk" -> <run folder>/xbulk.log;
- copy_input / is_copy: the copy of the user's YAML kept in the run folder;
- the registry ~/.xbulk/runs.json (registry_path, registered_runs, register):
  every run started with "XBulk run", which "XBulk status" lists and the daemon
  moves on.

Here, not in cli.py, because the daemon needs them too (daemon.cycle), and
cli.py imports daemon.py: so no module imports the command line.

Used by cli.py, daemon.py (cycle, home), orchestrator.py (advance: copy_input)
and status.py.
"""

import json
import logging
import os
import shutil
import sys
from pathlib import Path

from .config import ConfigError, load_config
from .lock import Lock, who
from .state import STATE_FILE, load_state

log = logging.getLogger("XBulk")

LOG_FILE = "xbulk.log"
INPUT_FILE = "input.yaml"     # copy of the user's YAML in the run folder


# --------------------------------------------------------------- run folder

def resolve(target):
    """The Config of a command line argument, which may be:
    - the user's YAML: read as it is;
    - a run folder, or <run folder>/input.yaml: the copy kept by the run
      (copy_input), read with the folder of the user's YAML as the start of
      relative paths and with the prefix of the run, both from state.json. So
      "XBulk status Au/" works, and the daemon (daemon.cycle, which reads every
      run from its folder) does not depend on the user's YAML staying where it was.
    Raises FileNotFoundError for a folder that is not a run folder, and
    ConfigError if the folder was moved (its YAML would put the run elsewhere).
    Used by cli.main and daemon.cycle."""
    path = Path(target).expanduser().resolve()
    if path.is_dir():
        folder = path
    elif path.name == INPUT_FILE and (path.parent / STATE_FILE).exists():
        folder = path.parent
    else:
        return load_config(path)
    state = load_state(folder)
    copy = folder / INPUT_FILE
    if state is None or not copy.exists():
        raise FileNotFoundError(f"{folder} is not a run folder (no {STATE_FILE} and "
                                f"{INPUT_FILE}): give the YAML file")
    config = load_config(copy, base=state["source_dir"], default_prefix=state["prefix"])
    if config.run_folder != folder:
        raise ConfigError(f"{folder} was moved: its input puts the run in {config.run_folder}. "
                          "Move it back, or set run_dir in the YAML")
    return config


def is_copy(config):
    """True if this Config was read from the copy <run folder>/input.yaml."""
    return Path(config.source) == config.run_folder / INPUT_FILE


def copy_input(config):
    """Copy the user's YAML to <run folder>/input.yaml, as it is (comments
    included, so the fingerprint is the same). Done by orchestrator.advance on
    a new run and on every "XBulk run" of the user's YAML: changes of the
    operational entries (cluster, max_restarts, ...) reach the daemon, which
    reads the copy. Nothing to do when the Config was read from the copy itself."""
    if not is_copy(config):
        shutil.copyfile(config.source, config.run_folder / INPUT_FILE)


def setup_logging(folder, echo):
    """Send the messages of the logger "XBulk" to <folder>/xbulk.log (always)
    and, with echo, to the screen. Each line: date, who (user@host or the
    daemon), level, message. Called once per command, after the YAML is read,
    and by daemon.cycle before each run: the old handlers are CLOSED, not only
    removed, or a daemon that goes from run to run for days would keep every
    log file open. Used by cli.main and daemon.cycle."""
    for handler in list(log.handlers):
        log.removeHandler(handler)
        handler.close()
    log.setLevel(logging.INFO)
    log.propagate = False                 # do not print twice through the root logger
    folder.mkdir(parents=True, exist_ok=True)
    to_file = logging.FileHandler(folder / LOG_FILE)
    to_file.setFormatter(logging.Formatter(f"%(asctime)s  {who()}  %(levelname)-7s %(message)s",
                                           "%Y-%m-%d %H:%M:%S"))
    log.addHandler(to_file)
    if echo:
        to_screen = logging.StreamHandler(sys.stdout)
        to_screen.setFormatter(logging.Formatter("%(message)s"))
        log.addHandler(to_screen)


# ----------------------------------------------------------------- registry

def registry_path():
    """~/.xbulk/runs.json (or $XBULK_HOME/runs.json): the runs started here.
    Its folder also holds the daemon's files (daemon.home)."""
    return Path(os.environ.get("XBULK_HOME", "~/.xbulk")).expanduser() / "runs.json"


def registered_runs():
    """{run folder: YAML file} of every run started with "XBulk run".
    Raises ValueError, naming the file, if it is not valid JSON (it is
    written under a lock, so this means a hand edit or a full disk).
    Used by cli.py ("XBulk status"), daemon.cycle and register."""
    path = registry_path()
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text())
    except ValueError as error:
        raise ValueError(f"{path} is not valid JSON ({error}): fix or remove it, then "
                         "XBulk run each run again") from None


def register(config):
    """Add this run to the registry, so that "XBulk status" lists it and the
    daemon moves it on, with the user's YAML (state.json's "yaml" when the
    Config was read from the copy). Read, change and write under the lock of
    the registry's folder, with a temporary file of this process only: two
    "XBulk run" at the same time must not lose a run (the daemon would never
    see it) or mix their writes. Used by cli.py ("XBulk run")."""
    source = str(config.source)
    if is_copy(config):
        state = load_state(config.run_folder)
        source = state["yaml"] if state else source
    path = registry_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    with Lock(path.parent):
        runs = registered_runs()
        if runs.get(str(config.run_folder)) == source:
            return
        runs[str(config.run_folder)] = source
        temporary = path.with_name(f"{path.name}.{os.getpid()}.tmp")
        temporary.write_text(json.dumps(runs, indent=1))
        os.replace(temporary, path)
