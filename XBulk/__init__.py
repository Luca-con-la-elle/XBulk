"""XBulk: bulk structure optimization with Quantum ESPRESSO on SLURM.

How the modules work together (PLAN.md, section 6; README.md for the user):

    XBulk run file.yaml                     (the command: cli.py, __main__.py)
      -> cli.py         resolve: the user's YAML, or a run folder (its copy input.yaml)
      -> config.py      load_config: reads and checks the YAML -> Config
                        (pw.x settings checked by pw_keys.py against data/pw_input.yaml,
                        through qe_input.check_config; relations between keys
                        evaluated by rules.py; names of the sbatch options of the
                        cluster section checked by sbatch_keys.py against
                        data/sbatch_options.yaml, their counts against pw_command)
      -> orchestrator   advance: lock, state.json, copy of the input, sbatch
                        --test-only of the job scripts (XBulk run only), then one
                        step: collect the ended calculations, decide, submit
           -> parser.py      read_output: energy (eV), pressure (kbar), volume,
                             final geometry, and whether pw.x went well (problems)
           -> phases.py      start / decide of each phase:
                             cutoff -> kpoints -> [vc-relax] -> [relax] -> eos
                             -> [verify] -> [final] -> done
                -> convergence.py  the convergence rule of the sweeps
                -> eos.py          Birch-Murnaghan fit, shape at V0
                -> structure.py    relaxed_structure: a relax / vc-relax result
                                   becomes the structure of the later calculations
           -> qe_input.py    pw_input: the pw.x input (ASE), calculation_name
                -> structure.py    build_atoms: cell (lattice.py) + atoms, scaled to a volume
                -> kpoints.py      check_grid: the grid respects the lattice symmetry
           -> slurm.py       job_script, sbatch (job array), squeue, scancel
           -> results.py     results.json, CSV tables; plots by plotting.py
    daemon.py     the background process: every cycle, advance on every run
    check.py      "XBulk check": test a new cluster (login node + a small job)
    each task of a job: pw.x and the marker <name>.end, nothing else

examples/write_test_input.py writes the whole sequence of inputs without SLURM;
examples/read_test_output.py shows what the parser reads from any output.
"""
