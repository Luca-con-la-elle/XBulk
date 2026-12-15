"""XBulk: bulk structure optimization with Quantum ESPRESSO on SLURM.

How the modules work together (PLAN.md; README.md for the user).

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
    slurm.py        job.sh, sbatch of job arrays, squeue, scancel
    log.py          the global log ~/.xbulk/xbulk.log (also the list of runs),
                    and each run's own <run folder>/<prefix>.log
    workflow.py     the sequence of the calculations, replayed from the
                    files and the log at every beat of the daemon
    daemon.py       the background process: a beat every 120 s on every active run
    output.py       the results file <run folder>/<prefix>_results.txt
    cli.py          the XBulk command (run, stop, status, daemon)
"""
