"""Read one or more pw.x outputs with XBulk's parser and print what it found.

The twin of write_test_input.py: there a YAML goes in and .pwi files come out,
here .pwo files go in and their results are printed. Useful to check the parser
on real outputs, and to look at a run without opening the whole file.

Usage (from any folder, with the venv active):

    python examples/read_test_output.py path/to/run.pwo [more.pwo ...] [options]

Options:
    --calculation KIND   scf, relax, vc-relax or vc-relax-shape (XBulk's kinds,
                         qe_input.CALCULATIONS). Default: guessed for each file,
                         from the .pwi with the same name if it exists, otherwise
                         from the output (parser.guess_calculation).
    --short              one line per file instead of the full report

With several files a summary table is printed at the end (e.g. a whole sweep:
python examples/read_test_output.py ../Au_Interface/step_2/*.pwo --short).
The exit code is 1 if at least one run has problems, so shell scripts can test it.

Uses: parser.read_output, parser.guess_calculation, qe_input.CALCULATIONS.
Nothing else uses this script.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
from ase.cell import Cell
from ase.units import Ry

from XBulk.parser import guess_calculation, read_output
from XBulk.qe_input import CALCULATIONS


def parse_arguments(argv=None):
    """Read the command line (argv=None: the real one). nargs="+" means one or
    more file names, collected in a list."""
    parser = argparse.ArgumentParser(description="Read pw.x outputs with the XBulk parser.")
    parser.add_argument("outputs", type=Path, nargs="+", help="pw.x output files")
    parser.add_argument("--calculation", choices=CALCULATIONS,
                        help="kind of calculation (default: guessed)")
    parser.add_argument("--short", action="store_true", help="one line per file")
    return parser.parse_args(argv)


def kind_of(path, given):
    """The kind of calculation: the one given on the command line, or the guess.
    The input is looked for next to the output: run.pwo -> run.pwi or run.in."""
    if given:
        return given, "given"
    for suffix in (".pwi", ".in"):
        candidate = path.with_suffix(suffix)
        if candidate.is_file():
            return guess_calculation("", candidate.read_text(errors="replace")), candidate.name
    return guess_calculation(path.read_text(errors="replace")), "guessed from the output"


def report(path, out, kind, source):
    """Full report of one output. Values that are not in the file show as None."""
    print(f"=== {path}")
    print(f"calculation     {kind} ({source})")
    print(f"status          {'OK' if out.ok else 'PROBLEMS'}")
    for problem in out.problems:
        print(f"                - {problem}")
    if out.energy is not None:
        print(f"energy          {out.energy:.6f} eV  = {out.energy / Ry:.8f} Ry"
              f"   ({len(out.energies)} scf)")
        print(f"energy/atom     {out.energy_per_atom:.6f} eV")
    print(f"pressure        {out.pressure} kbar")
    if out.volume is not None:
        print(f"volume          {out.volume:.4f} Angstrom^3"
              + (f"  ({out.volume / out.n_atoms:.4f} per atom)" if out.n_atoms else ""))
    print(f"atoms {out.n_atoms}, k-points {out.n_kpoints}, symmetries {out.n_symmetries}, "
          f"ecutwfc {out.ecutwfc} Ry")
    if out.relax_converged is not None:
        print(f"bfgs converged  {out.relax_converged}")
    if out.cell is not None:
        # cellpar: lengths of the three vectors and the angles between them
        lengths_angles = Cell(out.cell).cellpar()
        print("cell (Angstrom, final for relax/vc-relax):")
        for row in out.cell:
            print("   " + "  ".join(f"{x:12.6f}" for x in row))
        print("   |a1| |a2| |a3| = " + "  ".join(f"{x:.5f}" for x in lengths_angles[:3])
              + "   angles = " + "  ".join(f"{x:.3f}" for x in lengths_angles[3:]))
    if out.positions is not None:
        print("final positions (crystal):")
        for label, x in out.positions:
            print(f"   {label:<4}" + "  ".join(f"{v:12.8f}" for v in x))
    print()


def main(argv=None):
    args = parse_arguments(argv)
    rows, all_ok = [], True
    for path in args.outputs:
        if not path.is_file():
            print(f"=== {path}: file not found\n")
            all_ok = False
            continue
        kind, source = kind_of(path, args.calculation)
        out = read_output(path, kind)
        all_ok = all_ok and out.ok
        rows.append((path.name, kind, out))
        if not args.short:
            report(path, out, kind, source)

    if args.short or len(rows) > 1:
        # format(x, "16.6f"): 16 characters, 6 decimals; "-" (same width) when missing
        def cell(value, fmt):
            width = int(fmt.split(".")[0])
            return format(value, fmt) if value is not None else "-".rjust(width)
        width = max(len(name) for name, _, _ in rows)
        print(f"{'file':<{width}}  {'kind':<14} {'ok':<3} {'E/atom (eV)':>16} "
              f"{'P (kbar)':>10} {'V/atom (A^3)':>13}")
        for name, kind, out in rows:
            per_atom = out.volume / out.n_atoms if out.volume and out.n_atoms else None
            print(f"{name:<{width}}  {kind:<14} {'yes' if out.ok else 'NO':<3} "
                  f"{cell(out.energy_per_atom, '16.6f')} {cell(out.pressure, '10.2f')} "
                  f"{cell(per_atom, '13.4f')}")
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
