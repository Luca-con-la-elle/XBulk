"""XBulk: bulk structure optimization with Quantum ESPRESSO on SLURM.

How the modules work together (PLAN.md; README.md for the user). The
modules marked "planned" do not exist yet (slim rewrite of 2026-12-12).

    config.py       load_config: reads the YAML -> Config (only checks that what
                    is needed is there, and the k-point grids: kpoints.check_sweep)
    qe_input.py     pw_input: the pw.x input text (ASE), calculation_name
      -> structure.py   build_atoms: cell (lattice.py) + atoms, scaled to a volume;
                        relaxed_structure: a relax / vc-relax result as new structure
      -> kpoints.py     check_grid: the grid respects the lattice symmetry
    parser.py       read_output: energy (eV), pressure (kbar), final geometry,
                    and whether pw.x went well
    convergence.py  the convergence rule of the sweeps
    eos.py          Birch-Murnaghan fit
    slurm.py        (planned) job.sh, sbatch of job arrays, squeue, scancel
    workflow.py     (planned) the sequence of the calculations, replayed from the
                    files at every beat of the daemon
    daemon.py       (planned) the background process; the global log
    output.py       (planned) the results file
    cli.py          (planned) the XBulk command
"""
