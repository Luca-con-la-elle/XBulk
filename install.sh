#!/bin/bash
# Install XBulk as the command "XBulk", once per machine (e.g. on leonardo).
#
#   ./install.sh [--mlip] [python]
#
# --mlip: also install what the engine mlip needs (pyproject.toml, extra mlip:
#         mace-torch, which brings torch with CUDA, several GB; torch-dftd for
#         the D3 of mlip.dispersion; spglib). Only on
#         the machine where the calculations run (the cluster); again with
#         --mlip on an existing installation adds them.
# TORCH_INDEX (environment variable, optional, with --mlip): the pip index of a torch
#         built for the CUDA of the cluster's GPU driver. The torch of PyPI is built for
#         the newest CUDA and does not see the GPU with an older driver ("The NVIDIA
#         driver on your system is too old"). leonardo (driver CUDA 12.2, 2026-12-28):
#             TORCH_INDEX=https://download.pytorch.org/whl/cu126 ./install.sh --mlip python3.11
#         torch is then installed first from there (the newest < 2.16 it has: 2.14.1),
#         and the rest from PyPI keeps it. Again on an existing installation: replaces torch.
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
EXTRAS="dev"
if [ "$1" = "--mlip" ]; then
    EXTRAS="dev,mlip"
    shift
fi
PYTHON=${1:-python3}

if ! "$PYTHON" -c 'import sys; sys.exit(sys.version_info < (3, 10))' 2>/dev/null; then
    echo "XBulk needs python >= 3.10; '$PYTHON' is not. Load a python module first" >&2
    echo "(module avail python) or give the interpreter: ./install.sh /path/to/python3.11" >&2
    exit 1
fi
[ -d .venv ] || "$PYTHON" -m venv .venv
CONSTRAINT=()
if [ "$EXTRAS" = "dev,mlip" ] && [ -n "$TORCH_INDEX" ]; then
    .venv/bin/pip install --quiet "torch<2.16" --index-url "$TORCH_INDEX"
    # keep exactly that torch in the step below: without the constraint pip may replace it
    # with the torch of PyPI (built for the newest CUDA), as happened on leonardo (2026-12-28)
    TORCH_VERSION=$(.venv/bin/python -c 'import torch; print(torch.__version__)')
    echo "torch==$TORCH_VERSION" > .venv/torch-constraint.txt
    CONSTRAINT=(--constraint .venv/torch-constraint.txt)
fi
.venv/bin/pip install --quiet -e ".[$EXTRAS]" "${CONSTRAINT[@]}"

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
if [ "$EXTRAS" = "dev,mlip" ]; then
    .venv/bin/python -c 'import mace, torch; print("engine mlip: mace", mace.__version__ if hasattr(mace, "__version__") else "", "torch", torch.__version__, "for CUDA", torch.version.cuda)' \
        || echo "WARNING: mace or torch cannot be imported: the engine mlip will not work"
fi
echo "XBulk installed. Try:  XBulk --help   and   XBulk status"
