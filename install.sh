#!/bin/bash
# Install XBulk as the command "XBulk", once per machine (e.g. on leonardo).
#
#   ./install.sh [python]
#
# python: the interpreter for the virtual environment, version >= 3.10
#         (default: python3). On leonardo, first "module load python/<version>"
#         ("module avail python" lists them), or give its full path.
# What it does:
#   1. creates .venv in this folder (if missing) and installs XBulk in it
#      (pip install -e: later changes to the code, e.g. git pull, need no reinstall);
#   2. links .venv/bin/XBulk into ~/.local/bin, so "XBulk ..." works from any
#      folder without activating anything;
#   3. checks that the command also works in a new shell, without the module.
set -e
cd "$(dirname "$0")"
PYTHON=${1:-python3}

if ! "$PYTHON" -c 'import sys; sys.exit(sys.version_info < (3, 10))' 2>/dev/null; then
    echo "XBulk needs python >= 3.10; '$PYTHON' is not. Load a python module first" >&2
    echo "(module avail python) or give the interpreter: ./install.sh /path/to/python3.11" >&2
    exit 1
fi
[ -d .venv ] || "$PYTHON" -m venv .venv
.venv/bin/pip install --quiet -e ".[dev]"

mkdir -p "$HOME/.local/bin"
ln -sf "$PWD/.venv/bin/XBulk" "$HOME/.local/bin/XBulk"

# A python from a module may need the module's libraries (LD_LIBRARY_PATH):
# try the command in a clean environment, as a new login shell would see it.
if ! env -u LD_LIBRARY_PATH "$PWD/.venv/bin/python" -c 'import XBulk' 2>/dev/null; then
    echo "WARNING: this python needs its module loaded. Add to ~/.bashrc the same"
    echo "         'module load ...' you used before running install.sh."
fi
case ":$PATH:" in
    *":$HOME/.local/bin:"*) ;;
    *) echo "Add to ~/.bashrc:  export PATH=\"\$HOME/.local/bin:\$PATH\"  (then open a new shell)";;
esac
echo "XBulk installed. Try:  XBulk --help   and   XBulk status"
