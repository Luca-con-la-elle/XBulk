"""ConfigError and the checks of single YAML values, shared by config.py and
cluster.py (one module below both, so that neither has to import the other's
internals: config.py imports cluster.py).

Each check takes the value and `name` (the place in the YAML, for the error
message), and returns the value (mapping: without its empty entries) or raises
ConfigError. Used by config.py (as _mapping, _number, _integer, _boolean,
_list) and cluster.py.
"""


class ConfigError(ValueError):
    """The input contains a mistake.

    Raised here, in structure.build_atoms and in kpoints.check_grid. Having our
    own error class lets cli.py show a short message for user mistakes
    and keep the full error report for real bugs.
    """


def mapping(value, name, required=(), optional=()):
    """Check that value is a dict with all required keys and no unknown ones,
    and return it WITHOUT the empty entries (callers use the returned dict).

    Refusing unknown keys catches typos: "nstpe" would otherwise be ignored.
    Empty entries (YAML reads them as None) are removed first, so they count as
    not given (e.g. the blank fields of input_template.yaml).
    """
    if not isinstance(value, dict):
        raise ConfigError(f"{name}: expected a set of 'key: value' lines")
    value = {k: v for k, v in value.items() if v is not None}
    missing = [k for k in required if k not in value]
    if missing:
        raise ConfigError(f"{name}: missing {', '.join(missing)}")
    unknown = [str(k) for k in value if k not in required and k not in optional]
    if unknown:
        raise ConfigError(f"{name}: unknown or not allowed: {', '.join(unknown)}")
    return value


def number(value, name, low=None, high=None, strict=True):
    """Check a number and return it as float.

    The value must lie between low and high. With strict=True the limits
    themselves are refused; config._magnetization uses strict=False to allow -1 and 1.
    """
    # PyYAML reads 1e-10 as text (it wants 1.0e-10), so numeric text is accepted.
    # bool is excluded because in Python True counts as the number 1.
    try:
        if isinstance(value, bool):
            raise ValueError
        number = float(value)
    except (TypeError, ValueError):
        # "from None" hides the original Python error: ours is easier to read
        raise ConfigError(f"{name}: expected a number, got {value!r}") from None
    # Comparisons with nan are always False, so "not <" refuses both inf and nan
    if not abs(number) < float("inf"):
        raise ConfigError(f"{name}: must be finite, got {value!r}")
    too_low = low is not None and (number <= low if strict else number < low)
    too_high = high is not None and (number >= high if strict else number > high)
    if too_low or too_high:
        raise ConfigError(f"{name}: {number} is out of range")
    return number


def integer(value, name, low):
    """Check an integer not smaller than low."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigError(f"{name}: expected an integer, got {value!r}")
    if value < low:
        raise ConfigError(f"{name}: must be at least {low}, got {value}")
    return value


def boolean(value, name):
    """Check true/false. Used by config.py for relax, vc_relax, keep_tmp, verification.enabled
    and recheck.enabled."""
    if not isinstance(value, bool):
        raise ConfigError(f"{name}: expected true or false, got {value!r}")
    return value


def items(value, name, length):
    """Check a list with a given number of elements."""
    if not isinstance(value, list) or len(value) != length:
        raise ConfigError(f"{name}: expected a list of {length} values")
    return value
