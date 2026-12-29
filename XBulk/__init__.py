"""XBulk: bulk structure optimization with Quantum ESPRESSO on SLURM.

How the modules work together (PLAN.md; README.md for the user).

    config.py       load_config: reads the YAML -> Config (only checks that what
                    is needed is there, and the k-point grids: kpoints.check_sweep)
    qe_input.py     pw_input: the pw.x input text (ASE)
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
    output.py       the results file <run folder>/<prefix>_results.txt, or <prefix>_failed.txt
    diagnosis.py    why a calculation failed: statistics of its last iterations
    cli.py          the XBulk command (run, stop, status, daemon)
"""

# One thread for the BLAS libraries (OpenBLAS, MKL, OpenMP), set before numpy
# is imported by any module of the package. Why (2026-12-16, a CPU cluster with
# a memory limit on its login nodes): at the first import of numpy, OpenBLAS
# reserves a buffer per thread, one thread per core; there the reservation
# failed and every command stopped at once ("OpenBLAS error: Memory allocation
# still failed after 10 retries"). The package only does tiny linear algebra
# (fits, cells), where threads gain nothing; pw.x runs in jobs, with its own
# environment. setdefault: a value already set by the user is kept.
# The variables set here, and only those, are removed again from the environment
# of sbatch (slurm.job_environment): with --export=ALL they would reach the jobs
# and change pw.x's threads silently. Which ones were set is written in
# XBULK_SET_THREADS, because the processes started by this one (the daemon's beats,
# daemon.child_beat; the daemon after os.execv) inherit the variables and would
# otherwise take them for the user's.
import os as _os

THREAD_MARK = "XBULK_SET_THREADS"
if THREAD_MARK in _os.environ:
    THREAD_VARIABLES_SET = tuple(n for n in _os.environ[THREAD_MARK].split(",") if n)
else:
    THREAD_VARIABLES_SET = tuple(_name for _name in
                                 ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS")
                                 if _name not in _os.environ)
    _os.environ[THREAD_MARK] = ",".join(THREAD_VARIABLES_SET)
for _name in THREAD_VARIABLES_SET:
    _os.environ[_name] = "1"
