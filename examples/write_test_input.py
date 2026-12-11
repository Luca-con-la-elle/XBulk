"""Write the whole sequence of pw.x inputs for any XBulk YAML file.

It shows every input a run would need, without SLURM ("XBulk run" does the
real thing, phase by phase), e.g. to check the inputs or run some by hand.
The phases and folders are those of the orchestrator (phases.phase_list,
PLAN.md, section 2):

    cutoff     scf, one per cutoff, at the starting cell, middle k-grid
    kpoints    scf, one per grid, at the "converged" cutoff
    vc-relax   only if vc_relax: cell_dofree = 'all' (shape, volume, atoms)
    relax      only if relax: atoms only
    eos        one per volume, primitive vectors scaled isotropically:
               vc-relax-shape (cell_dofree = 'shape') if vc_relax, else scf
               (then the Birch-Murnaghan fit: no pw.x input)
    verify     if verification is enabled: the same E(V) with cutoff + step and
               with k-grid + step
    final      if vc_relax: vc-relax-shape at V0; else if relax:
               relax at V0

The numbers of the folders follow the phases that are present (e.g. 3_relax if
there is no vc-relax).

What this script CANNOT know, because the calculations have not been run:
- the converged cutoff and grid: it uses the LAST cutoff and the LAST grid of
  the sweeps, or the values given with --ecutwfc / --kpoints;
- the result of the vc-relax and of the relax: the later phases use the
  starting structure of the YAML, so the E(V) sweep is centred on the initial
  lattice parameters;
- the minimum of the fit: the final calculation is written at the starting
  structure, as a placeholder that shows what the input looks like;
- whether the verification raises cutoff or grid: only its first round is written
  (a real run then repeats vc-relax / relax, E(V) and verification with the
  raised values).
The orchestrator takes each of these from the previous results.

Every input of the sequence is written, also those that a real run does not
compute because an identical one has already run (phases.add_calculation),
e.g. the k-point sweep at the middle grid: here they show what each step is.

Usage (from any folder, once XBulk is installed in the venv; see pyproject.toml):

    python examples/write_test_input.py path/to/system.yaml [options]

Options (all optional):
    --ecutwfc 100        "converged" cutoff (Ry) after the cutoff sweep (default: last of it)
    --kpoints 16 16 16   "converged" grid after the k-point sweep (default: last of it)
    --outdir DIR         where to write (default: <prefix>_inputs next to the YAML)

Files: DIR/<step>/<calculation name>.pwi, where the name is made by
qe_input.calculation_name, e.g. 1_cutoff/Au_ecut_50_a_4.0800_k_16_16_16.pwi,
and DIR/jobs/<step>.sh: the job-array script of each step (with its watchdog,
<step>_watchdog.sh, unless cluster.watchdog is false), as "XBulk run" would
submit it (slurm.job_script, with the sbatch options of the kind of that step,
cluster.sbatch_by_kind). Differences from a real run: each script works in
DIR/<step> instead of the run folder, and lists every input of the step (a
real job only those still to compute). Its last line, "XBulk advance <run
folder>", does nothing without a run (no state.json there). The scripts are
written only if the cluster section has what submitting needs (time, pw_command).

Uses: config.load_config (and Config.volume_factors, Cluster.missing_for_submit),
phases.phase_list and eos_kind, structure.build_atoms and shape_is_fixed,
kpoints.check_sweep and spacings, qe_input.pw_input and calculation_name,
slurm.job_script and watchdog_script. Used by tests/test_examples.py.
"""

import argparse
import sys
from pathlib import Path

from XBulk.config import ConfigError, load_config
from XBulk.kpoints import check_sweep, spacings
from XBulk.phases import eos_kind, phase_list
from XBulk.qe_input import calculation_name, pw_input
from XBulk.slurm import job_script, watchdog_script
from XBulk.structure import build_atoms, shape_is_fixed


def parse_arguments(argv=None):
    """Read the command line. argv=None means sys.argv (the real command line).

    argparse builds the --help text from the descriptions below and stops with
    a clear message if an option is wrong (e.g. --kpoints with two numbers).
    """
    parser = argparse.ArgumentParser(description="Write the whole sequence of pw.x inputs "
                                                 "for an XBulk YAML file.")
    parser.add_argument("yaml", type=Path, help="XBulk input file")
    parser.add_argument("--ecutwfc", type=float,
                        help="converged cutoff in Ry (default: last of the sweep)")
    # nargs=3: exactly three values, returned as a list
    parser.add_argument("--kpoints", type=int, nargs=3, metavar="N",
                        help="converged k-point grid (default: last of the sweep)")
    parser.add_argument("--outdir", type=Path,
                        help="output folder (default: <prefix>_inputs next to the YAML)")
    return parser.parse_args(argv)


def sequence(config, ecutwfc, kpoints):
    """The list of calculations, in order: (folder, kind, ecutwfc, kpoints, volume_factor).

    folder is the phase folder, e.g. "2_kpoints", numbered as in a real run
    (phases.phase_folder). ecutwfc and kpoints are the "converged" values used
    after the sweeps.
    """
    grids = config.kpoints.grids
    middle = grids[len(grids) // 2]            # // : division without decimals
    eos = eos_kind(config)
    factors = config.volume_factors
    higher_k = tuple(n + config.kpoints.step for n in kpoints)
    final = "vc-relax-shape" if config.vc_relax else "relax"
    calculations = {
        "cutoff": [("scf", e, middle, 1.0) for e in config.ecutwfc.values],
        "kpoints": [("scf", ecutwfc, g, 1.0) for g in grids],
        "vc-relax": [("vc-relax", ecutwfc, kpoints, 1.0)],
        "relax": [("relax", ecutwfc, kpoints, 1.0)],
        "eos": [(eos, ecutwfc, kpoints, f) for f in factors],
        "verify": [(eos, ecutwfc + config.ecutwfc.step, kpoints, f) for f in factors]
                  + [(eos, ecutwfc, higher_k, f) for f in factors],
        "final": [(final, ecutwfc, kpoints, 1.0)],
    }
    # enumerate(..., start=1) numbers the phases that are present: 1, 2, 3, ...
    return [(f"{n}_{phase}", *calc) for n, phase in enumerate(phase_list(config), start=1)
            for calc in calculations[phase]]


def write_inputs(args):
    """Check the YAML, print a short summary and write every input of the sequence.

    Returns the list of written files (for tests, if any are added).
    """
    # 1. Read and check the input (config.py). The path can be anything.
    config = load_config(args.yaml)
    outdir = args.outdir or args.yaml.parent / f"{config.prefix}_inputs"

    # 2. Check all the grids (kpoints.py) on the cell built by structure.py
    atoms = build_atoms(config.structure)
    check_sweep(atoms.cell.array, config.kpoints)
    cutoffs, grids = config.ecutwfc.values, config.kpoints.grids
    ecutwfc = args.ecutwfc or cutoffs[-1]
    kpoints = tuple(args.kpoints) if args.kpoints else grids[-1]
    print(f"{config.prefix}: {len(atoms)} atoms, volume {atoms.get_volume():.4f} Angstrom^3, "
          f"spin {config.spin}")
    print(f"{config.prefix}: 'converged' values used after the sweeps: ecutwfc {ecutwfc} Ry, "
          f"k {kpoints}, k-spacing "
          + "  ".join(f"{d:.4f}" for d in spacings(atoms.cell.array, kpoints)) + " 1/Angstrom")
    # 3. Without vc-relax the E(V) points keep the starting shape
    if not shape_is_fixed(atoms) and not config.vc_relax:
        print(f"{config.prefix}: WARNING the shape of this cell is not fixed by symmetry and "
              "vc_relax is false: the E(V) points keep your starting shape")

    # 4. Write every input; pw_input checks each grid again (qe_input.py)
    written, counts, names = [], {}, {}
    for step, kind, ecut, grid, factor in sequence(config, ecutwfc, kpoints):
        folder = outdir / step
        folder.mkdir(parents=True, exist_ok=True)
        name = calculation_name(config, kind, ecut, grid, factor)
        path = folder / f"{name}.pwi"
        path.write_text(pw_input(config, ecut, grid, kind, volume_factor=factor))
        written.append(path)
        counts.setdefault(step, []).append(kind)
        names.setdefault(step, []).append(name)

    # 5. One job script per step, as the orchestrator writes it
    #    (orchestrator._submit): one task per input, sbatch options of its kind
    missing = config.cluster.missing_for_submit()
    if not missing:
        jobs = outdir / "jobs"
        jobs.mkdir(parents=True, exist_ok=True)
        for step, kinds in counts.items():
            phase = step.split("_", 1)[1]               # "3_vc-relax" -> "vc-relax"
            path = jobs / f"{step}.sh"
            path.write_text(job_script(
                config.cluster, job_name=f"{config.prefix}_{phase}", workdir=outdir / step,
                names=names[step], config_path=config.run_folder, log_dir=jobs,
                kind=kinds[0]))
            written.append(path)
            # its watchdog (orchestrator._submit_watchdog); ARRAY_ID stands for the
            # id that sbatch gives the array in a real run
            if config.cluster.watchdog is not None:
                path = jobs / f"{step}_watchdog.sh"
                path.write_text(watchdog_script(
                    config.cluster, job_name=f"{config.prefix}_watchdog", array_id="ARRAY_ID",
                    config_path=config.run_folder, log_dir=jobs))
                written.append(path)

    # 6. Summary, one line per step
    print(f"Written in {outdir}:")
    for step, kinds in counts.items():
        print(f"  {step:<16} {len(kinds):>3} x {kinds[0]}")
    if missing:
        print(f"  (no job scripts: the cluster section needs {', '.join(missing)})")
    else:
        print(f"  jobs/            {len(counts):>3} job scripts, one per step "
              "(sbatch options of its kind)")
    print("  (the Birch-Murnaghan fit follows eos; the phases after the k-points use the "
          "starting structure as a placeholder, and verify only its first round)")
    return written


def main(argv=None):
    """Entry point. User mistakes (ConfigError) are shown as one line, not as a
    Python traceback; the exit code 1 tells the shell that something failed."""
    args = parse_arguments(argv)
    try:
        write_inputs(args)
    except ConfigError as error:
        sys.exit(f"Error in {args.yaml}: {error}")


# True when the file is run as a script or with python -m, False when imported
if __name__ == "__main__":
    main()
