"""Third-order Birch-Murnaghan equation of state: fit of E(V) (PLAN.md, section 2, phase B).

With x = (V0 / V)^(2/3):

    E(V) = E0 + (9 V0 B0 / 16) * { (x - 1)^3 B0' + (x - 1)^2 (6 - 4 x) }

and its derivative, the pressure P = -dE/dV:

    P(V) = (3 B0 / 2) * [ (V0/V)^(7/3) - (V0/V)^(5/3) ] * { 1 + (3/4)(B0' - 4) [ (V0/V)^(2/3) - 1 ] }

Derivation of P, step by step (u = V0/V, so x = u^(2/3) and dx/dV = -(2/3) x / V):
  1. write E = E0 + (9 V0 B0 / 16) f(x) with f = (x-1)^3 B0' + (x-1)^2 (6 - 4x);
  2. df/dx = 3 (x-1)^2 B0' + 2 (x-1)(6 - 4x) - 4 (x-1)^2
           = (x-1) [ 3 (x-1) B0' + 12 - 8x - 4x + 4 ] = (x-1) [ 3 (x-1) B0' - 12 (x-1) + 4 ]
           = (x-1) [ 3 (x-1)(B0' - 4) + 4 ];
  3. P = -dE/dV = -(9 V0 B0 / 16) (df/dx)(dx/dV) = (9 V0 B0 / 16)(2/3)(x / V)(x-1)[3 (x-1)(B0'-4) + 4]
       = (3 B0 / 2) (V0/V) x (x-1) [1 + (3/4)(B0'-4)(x-1)];
  4. (V0/V) x (x-1) = u (u^(2/3) - 1) u^(2/3) = u^(7/3) - u^(5/3): the formula above.
At V = V0: P = 0 (minimum of E) and B = -V dP/dV = B0, B' = dB/dP = B0'.

Units: E in eV and V in Angstrom^3, for the same amount of matter (per cell or
per atom); B0 is computed in eV/Angstrom^3 and given in GPa; pressures in kbar
(as pw.x prints them). 1 GPa = 10 kbar.

Used by phases.py (E(V) fit, verification, final calculation) and results.py
(tables and plots; plotting.py draws what results.py computes).
Tests: tests/test_eos.py (synthetic data with noise, ASE's own fit, the real
Au data of Au_Interface/step_1).
"""

from dataclasses import dataclass

import numpy as np
from ase.units import GPa                  # 1 GPa in eV/Angstrom^3
from scipy.optimize import curve_fit

from .config import ANGLES
from .lattice import parameters_from_vectors, primitive_vectors
from .lattice import volume as lattice_volume

KBAR = GPa / 10                            # 1 kbar in eV/Angstrom^3
MIN_POINTS = 5                             # 4 parameters: at least one point more


class EosError(ValueError):
    """The E(V) points cannot be fitted (too few, no minimum, fit failed)."""


def birch_murnaghan(volume, e0, v0, b0, b0_prime):
    """E(V) in eV. volume, v0: Angstrom^3; e0: eV; b0: eV/Angstrom^3 (not GPa:
    curve_fit works in these units). Accepts a number or a numpy array."""
    x = (v0 / volume) ** (2 / 3)
    return e0 + 9 * v0 * b0 / 16 * ((x - 1) ** 3 * b0_prime + (x - 1) ** 2 * (6 - 4 * x))


def birch_murnaghan_pressure(volume, v0, b0, b0_prime):
    """P(V) = -dE/dV in eV/Angstrom^3 (derivation in the module docstring)."""
    u = v0 / volume
    return 1.5 * b0 * (u ** (7 / 3) - u ** (5 / 3)) * (1 + 0.75 * (b0_prime - 4) * (u ** (2 / 3) - 1))


@dataclass(frozen=True)
class EosFit:
    """The result of fit_eos. Values with their standard errors (sigma, from the
    covariance matrix of the fit). Made by fit_eos; used by phases.py and by
    results.py (energy and pressure of the fit in tables and plots)."""
    e0: float               # eV
    v0: float               # Angstrom^3
    b0: float               # GPa
    b0_prime: float         # dimensionless
    e0_error: float
    v0_error: float
    b0_error: float         # GPa
    b0_prime_error: float
    volumes: tuple          # the fitted points (Angstrom^3), sorted
    energies: tuple         # eV, same order
    rms: float              # root mean square of E_points - E_fit (meV)

    @property
    def inside(self):
        """True if V0 lies inside the sampled volumes. If not, the minimum is an
        extrapolation: shift the sweep (PLAN.md, phase B)."""
        return self.volumes[0] <= self.v0 <= self.volumes[-1]

    def energy(self, volume):
        """E(V) of the fit, eV (number or array)."""
        return birch_murnaghan(np.asarray(volume, dtype=float), self.e0, self.v0,
                               self.b0 * GPa, self.b0_prime)

    def pressure(self, volume):
        """P(V) = -dE/dV of the fit, kbar (number or array)."""
        return birch_murnaghan_pressure(np.asarray(volume, dtype=float), self.v0,
                                        self.b0 * GPa, self.b0_prime) / KBAR


def fit_eos(volumes, energies):
    """Fit the Birch-Murnaghan E(V) to the points and return an EosFit.

    volumes:  Angstrom^3; energies: eV; same amount of matter for both (e.g.
              both per cell, as pw.x prints them). At least MIN_POINTS points.
    Steps:
      1. initial guess from a parabola E = a V^2 + b V + c (numpy.polyfit):
         its minimum V0 = -b / (2a), E0 = E(V0), B0 = V d2E/dV2 = 2 a V0, B0' = 4
         (a typical value). a <= 0 means the points have no minimum: error;
      2. scipy.optimize.curve_fit (least squares) from that guess;
      3. errors: square roots of the diagonal of the covariance matrix.
    Raises EosError. Used by phases.fit_sweep.
    """
    volumes = np.asarray(volumes, dtype=float)
    energies = np.asarray(energies, dtype=float)
    if volumes.shape != energies.shape or volumes.ndim != 1:
        raise EosError("volumes and energies must be two lists of the same length")
    if len(volumes) < MIN_POINTS:
        raise EosError(f"at least {MIN_POINTS} points are needed, got {len(volumes)}")
    order = np.argsort(volumes)
    volumes, energies = volumes[order], energies[order]

    # 1. Parabola: polyfit gives the coefficients from the highest power down
    a, b, c = np.polyfit(volumes, energies, 2)
    if a <= 0:
        raise EosError("the points have no minimum (E(V) curves downwards): check the "
                       "calculations or move the volume range")
    v0 = -b / (2 * a)
    guess = (a * v0 ** 2 + b * v0 + c, v0, 2 * a * v0, 4.0)

    # 2. Least squares. maxfev: most evaluations of the function before giving up
    try:
        params, covariance = curve_fit(birch_murnaghan, volumes, energies, p0=guess,
                                       maxfev=10000)
    except (RuntimeError, ValueError) as error:
        raise EosError(f"the Birch-Murnaghan fit did not converge: {error}") from None
    e0, v0, b0, b0_prime = params
    if not (v0 > 0 and b0 > 0):
        raise EosError(f"the fit gave V0 = {v0:g}, B0 = {b0:g}: not physical")

    # 3. Standard errors. With exactly as many points as parameters the
    #    covariance is undefined (inf); MIN_POINTS prevents it.
    errors = np.sqrt(np.diag(covariance))
    residuals = energies - birch_murnaghan(volumes, *params)
    return EosFit(e0=float(e0), v0=float(v0), b0=float(b0 / GPa), b0_prime=float(b0_prime),
                  e0_error=float(errors[0]), v0_error=float(errors[1]),
                  b0_error=float(errors[2] / GPa), b0_prime_error=float(errors[3]),
                  volumes=tuple(volumes), energies=tuple(energies),
                  rms=float(np.sqrt(np.mean(residuals ** 2)) * 1000))


def pressure_deviation(fit, volumes, pressures):
    """pw.x's pressure minus the pressure of the fit, at each point (kbar).

    The cross-check of PLAN.md, phase B: if the fit describes the points well,
    P_fit = -dE/dV must agree with the pressure pw.x computes from the stress
    tensor. A large, systematic deviation points to an unconverged cutoff
    (Pulay stress) or to a bad fit. Used by phases._fit_or_extend (stored in
    state.json, then in the tables and plots of results.py).
    """
    volumes = np.asarray(volumes, dtype=float)
    return np.asarray(pressures, dtype=float) - fit.pressure(volumes)


# ------------------------------------------------- lattice parameters at V0

def scaled_parameters(parameters, volume_start, volume):
    """Lattice parameters at another volume, same shape: lengths times
    (V / V_start)^(1/3), angles unchanged. For an scf E(V) sweep, whose points
    are made exactly like this (Config.volume_factors); for a vc-relax-shape
    sweep see shape_at_volume.
    parameters: e.g. {"a": 4.08} or {"a": 2.9, "c": 4.7}; lengths Angstrom, angles degrees.
    Used by phases.final_parameters."""
    s = (volume / volume_start) ** (1 / 3)
    return {k: (v if k in ANGLES else v * s) for k, v in parameters.items()}


def _polynomial_at(xs, ys, x, order):
    """Least-squares polynomial of degree `order` through the points (xs, ys),
    evaluated at x. numpy.polyfit gives the coefficients, numpy.polyval
    evaluates them. Works on arrays of ys too (one fit per column)."""
    return np.polyval(np.polyfit(xs, ys, order), x) if np.ndim(ys) == 1 else \
        np.array([np.polyval(c, x) for c in np.polyfit(xs, ys, order).T])


def shape_at_volume(bravais, cells, volume, order=2):
    """Cell at `volume` from the relaxed cells of a vc-relax-shape E(V) sweep:
    interpolated SHAPE, exact volume (interpolation "A", PLAN.md, phase B).

    bravais: the lattice name (config.Structure.bravais), or None for cell_vectors
    cells:   the relaxed cell of each E(V) point (rows, Angstrom), e.g. PwOutput.cell
    volume:  where the cell is wanted (Angstrom^3), e.g. EosFit.v0
    order:   degree of the polynomial in V (default 2: follows the curvature,
             smooths the small scatter of the vc-relax results, which stop at
             press_conv_thr; lowered automatically with few points)

    Interpolating each length on its own would give a cell whose volume is
    not exactly `volume` (two small independent errors on a and c). So:
      1. the shape of each cell, without its size:
         - lattice name: the parameters divided by a (b/a, c/a; a/a = 1) and
           the angles, from lattice.parameters_from_vectors;
         - cell_vectors: the vectors divided by V^(1/3);
      2. each number of the shape is interpolated as a polynomial in V and taken
         at `volume`;
      3. the cell of that shape (with a = 1, lattice.primitive_vectors) is
         scaled by (volume / its volume)^(1/3): its volume is exactly `volume`.
    Returns the primitive vectors (rows, Angstrom); lattice.parameters_from_vectors
    gives the parameters. Used by the final calculation at V0 (phases._start_final)
    as its starting cell, and as a cross-check of its result.
    """
    cells = [np.asarray(c, dtype=float) for c in cells]
    if not cells:
        raise EosError("at least one cell is needed")
    volumes = [lattice_volume(c) for c in cells]
    order = min(order, len(cells) - 1)
    if bravais is not None:
        shapes = []
        for cell in cells:
            p = parameters_from_vectors(bravais, cell)
            shapes.append({k: (v if k in ANGLES else v / p["a"]) for k, v in p.items()})
        shape = {k: float(_polynomial_at(volumes, [s[k] for s in shapes], volume, order))
                 for k in shapes[0]}
        unit = primitive_vectors(bravais, shape)
    else:
        normalized = np.array([c.reshape(9) / v ** (1 / 3) for c, v in zip(cells, volumes)])
        unit = _polynomial_at(volumes, normalized, volume, order).reshape(3, 3)
    return unit * (volume / lattice_volume(unit)) ** (1 / 3)
