"""The references in the comments and docstrings of XBulk/*.py must exist.

CLAUDE.md asks every function to say who uses it ("Used by qe_input.pw_input,
config.Config.volume_factors"). Such lines go stale when code is renamed or moved,
and nothing would notice: this test does. It reads every comment (tokenize:
the same tokens Python reads, so code is never mistaken for a comment) and
every docstring (ast: of the module, classes and functions; other strings,
e.g. the YAML keys in error messages, "kpoints.start", are not references)
of every module, finds the references

    <module>.<name>             e.g. eos.fit_eos, qe_input.pw_input
    <module>.<Class>.<name>     e.g. config.Config.max_seconds

where <module> is a module of the package, and checks that <name> exists in
that module (and <name> in that class).

Not references, and skipped:
- file names: "results.json", "config.py" (EXTENSIONS);
- the middle of a longer chain: in "config.kpoints.step" only
  "config.kpoints" is checked (the regex wants no "." or letter before the
  module name);
- places in the YAML (YAML_KEYS: mlip.cluster, mlip.model, mlip.launcher);
- variables named like a module: "config.run_folder" is the Config object.
  For the modules of OBJECTS a name
  is also accepted if it is an attribute or a field of that class.
"""

import ast
import dataclasses
import importlib
import io
import keyword
import re
import tokenize
from pathlib import Path

import pytest

PACKAGE = Path(__file__).parents[1] / "XBulk"
MODULES = sorted(p.stem for p in PACKAGE.glob("*.py") if not p.stem.startswith("__"))

# a module name used, in the text, for the object of its main class
OBJECTS = {"config": ("Config",)}

# "<module>.<key>" that is a place in the YAML, not a name of the module
# (engine mlip, 2026-12-22: the YAML section "mlip" has the name of the module mlip)
YAML_KEYS = {"mlip": ("cluster", "model", "launcher")}

# words after a "." that make a file name, not a reference
EXTENSIONS = {"py", "json", "yaml", "yml", "log", "txt", "csv", "png", "pdf", "sh", "end",
              "pwi", "pwo", "upf", "UPF", "out", "err", "tmp", "save", "xml", "pid"}

REFERENCE = re.compile(rf"(?<![\w.$/])({'|'.join(MODULES)})\.([A-Za-z_]\w*)(?:\.([A-Za-z_]\w*))?")


def texts(path):
    """(line, text) of every comment and docstring of a Python file.
    ast.get_docstring gives the docstring of a module, class or function
    (None if it has none); its line is that of the first statement."""
    source = path.read_text()
    for token in tokenize.generate_tokens(io.StringIO(source).readline):
        if token.type == tokenize.COMMENT:
            yield token.start[0], token.string
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            docstring = ast.get_docstring(node, clean=False)
            if docstring:
                yield (node.body[0].lineno, docstring)


def has(owner, name):
    """name is an attribute of owner, or a field of the dataclass owner."""
    if hasattr(owner, name):
        return True
    return dataclasses.is_dataclass(owner) and any(f.name == name
                                                  for f in dataclasses.fields(owner))


def broken(module_name, name, inner):
    """Why the reference module_name.name[.inner] does not exist, or None."""
    module = importlib.import_module(f"XBulk.{module_name}")
    if name in EXTENSIONS or name in YAML_KEYS.get(module_name, ()):
        return None
    # a Python keyword is never an attribute: "lock.break" is the folder
    # <run>/lock.break (lock.Lock), not a name of the module lock
    if keyword.iskeyword(name):
        return None
    owners = [module] + [getattr(module, cls) for cls in OBJECTS.get(module_name, ())
                         if hasattr(module, cls)]
    owner = next((o for o in owners if has(o, name)), None)
    if owner is None:
        return f"{module_name}.{name} does not exist"
    target = getattr(owner, name, None)
    # <module>.<Class>.<name>: the name must be in the class
    if inner and isinstance(target, type) and not has(target, inner):
        return f"{module_name}.{name}.{inner} does not exist"
    return None


def all_references():
    for path in sorted(PACKAGE.glob("*.py")):
        for line, text in texts(path):
            for match in REFERENCE.finditer(text):
                yield path.name, line, match


def test_the_package_has_modules():
    assert {"config", "qe_input", "eos", "convergence"} <= set(MODULES)


def test_references_exist():
    problems = [f"{file}:{line}: {why}" for file, line, match in all_references()
                if (why := broken(*match.groups()))]
    assert problems == [], "\n".join(problems)


@pytest.mark.parametrize("text, found", [
    ("Used by qe_input.pw_input and config.load_config.", True),
    ("Used by qe_input.no_such_function.", False),
    ("see config.Config.no_such_method", False),
    ("written to results.json and config.py", None),
    ("config.kpoints.step", True),           # Config field, then a chain: fine
])
def test_the_checker_itself(text, found):
    """The checker finds a stale reference and accepts the good ones and the
    file names (None: no reference at all after the skips)."""
    results = [broken(*m.groups()) for m in REFERENCE.finditer(text)]
    results = [r for r in results if r is not None or found is not None]
    if found is None:
        assert all(r is None for r in results)
    elif found:
        assert results and all(r is None for r in results)
    else:
        assert any(r is not None for r in results)
