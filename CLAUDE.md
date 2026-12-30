# XBulk

Bulk structure optimization with Quantum ESPRESSO: convergence of the computational
parameters, E(V) sweep, Birch–Murnaghan fit, jobs on a SLURM cluster.
Design and decisions in @PLAN.md (read it before proposing anything and keep consistent with it);
user guide in README.md.

## How we work
- Claude writes the code, one module (or one function) at a time, as proposed in PLAN.md.
- For each piece of code, briefly explain the non-obvious syntax and library functions used,
  and the design choices (with alternatives when relevant).
- I review the diffs and may modify the code myself: before editing a file, re-read it
  and keep my changes.
- When I select code and ask for feedback: check correctness, physics/units, edge cases,
  and how the piece fits into the overall plan; suggest the next step.
- Physics derivations: step by step, never skip passages.
- Explanations in Italian; code, comments and docstrings in English.
- Every file (code, tests, example YAML) must have detailed comments: what each part does, how it works
  and why. For each function, also say which other functions or modules use its result
  (write "planned" if that code does not exist yet). Keep these references up to date.
  When a module, file or behaviour changes, update README.md (user guide), PLAN.md and the template.
  `tests/test_references.py` fails on a `module.name` in a comment or docstring that does not exist.
  In YAML files, explain every option: meaning, units, allowed values, default.
- Every new module comes with pytest tests. Tell me when a stage is complete so I can commit.

## Where we are
- 2026-12-12: SLIM REWRITE (5 steps, all written; the user commits each one), developed on branch
  `slim`. Read PLAN.md section 6 for the status and the next steps.
- 2026-12-17: `slim` became `master` (merge -s ours + fast-forward, no force push): work on
  `master`. The old, big version stays in the history (f8b4aad; tag `old-master`). The clusters'
  clones move with `git checkout master && git pull`; the remote `slim` can be deleted afterwards.
- 2026-12-15: cohesive energy (step 6 `6_atoms`, `isolated_atoms` required; the atom in the bulk
  cell at V₀ scaled to `image_distance` Å (since 2026-12-16: orthorhombic box d × 1.05d × 1.10d, `structure.isolated_atom`), Γ, nosym, `tot_magnetization` fixed with nspin = 2,
  expected with noncolin, where pw.x refuses it: prove_XBulk/spin_tests) and pressure as an optional criterion at V₀ only
  (`volume_percent`, B₀ of the fit; sweeps on the energy alone, no probe): PLAN.md section 2.
  conv_thr default 1e-8.
- 2026-12-15: repeated vc-relax 'all' when its final scf is above press_conv_thr (PLAN.md section 2).
- 2026-12-15: automatic restarts of calculations stopped by max_seconds (`max_restarts`, as
  XSurf; PLAN.md section 1).
- 2026-12-15 (later): `isolated_atoms.tot_magnetization` required (fixed moment); the daemon
  restarts itself when the package's files change (`daemon.code_mtime`, os.execv).
- 2026-12-15 (later): magnetization rule "in doubt, start magnetic" (PLAN.md section 2, end);
  absolute magnetization of the crystal at V0 and a NOTE in the results file when it vanished
  (`output.magnetization_lines`, as in XSurf).
- 2026-12-16: each beat of the daemon in a child process (`daemon.child_beat`, `XBulk daemon
  beat`: leonardo's 600 s CPU limit per process killed the XSurf daemon); DEAD daemon in
  `status_line` and noted by the next one; `XBulk status` warns NOT advancing and lists the
  calculations ended but not read yet; FAILED lines say why (`parser.scf_diagnosis`,
  `parser.relax_diagnosis`, `slurm.task_report`). Same change in XBulk and XSurf.
- 2026-12-16 (late): `qe.ions.upscale: 1` by default (`qe_input.DEFAULTS`, template, short): the user's conv_thr is kept for the whole relax (pw.x's 100 lowered it to conv_thr/100, below the noise floor of Au_111_smoke_v2).
- 2026-12-16: isolated atoms with integer occupations (occupations 'fixed'), optional
  `isolated_atoms.electrons` (default conv_thr 1e-6, config.ATOM_ELECTRONS), electron_maxstep
  500 for every calculation (PLAN.md section 2, cohesive energy; prove_XBulk/smearing_tests,
  mixing_tests_Ni). Principle: physics the same for every element, non-convergence fixed only
  by the scf algorithm.
- 2026-12-16 (night): isolated atoms in an orthorhombic box d x 1.05d x 1.10d (`structure.isolated_atom`,
  `ATOM_BOX_RATIOS`; vdw_prove: Ni atom with vdW-DF never converged in the fcc box) and the version of
  XBulk in the results file (`output.code_version`).
- 2026-12-16 (night): the empty `&FCP` and `&RISM` that ASE writes are removed from every pw.x input (`qe_input._drop_unused_namelists`; unknown to pw.x before 7.1, never used; the same in XBulk and XSurf).
- 2026-12-16 (night): `XBulk/__init__.py` sets OPENBLAS/MKL/OMP_NUM_THREADS = 1 for the package itself (OpenBLAS could not allocate its per-core buffers on the login node of a CPU cluster: every command stopped); `slurm.job_environment` removes them (and the mark XBULK_SET_THREADS) from sbatch's environment, so the jobs never see them.
- 2026-12-17: convergence rule = every point from N on within tol of the LAST point (`convergence.converged_index`; was the spread max − min), XBulk and XSurf; pressure band in the plots where the pressure counts (`workflow.Record.pressure_tolerance`).
- 2026-12-17: plots (`plots.py`, `<run>/plots/<prefix>_<phase>_<what>.pdf (e.g. E_vs_V, sigma_vs_N)`, from `workflow.Record`s of
  complete groups only; `XBulk plot <yaml | run folder>` (the run folder holds `<prefix>.yaml`, copied by `run`; no UPF check) = read-only replay, `Replay(dry=True)`), the cost in the results
  file (`output.cost_lines`: elapsed / running / compute per phase from pw.x's stamps), `max_restarts`
  default 10 (electron_maxstep / nstep keep pw.x's meaning, per job: user). Same in XSurf.

- 2026-12-18 (user): TAGS for antiferro/ferrimagnets (`config.TAG`, `element_of`, `by_tag`,
  `Config.species`, `qe_input._set_species`; `magnetization_angles` for noncollinear); sweeps
  extended by `config.EXTRA_POINTS` = 3 points in one job array, `max_extra` = extensions
  (default 3); resubmissions capped by `workflow.MAX_SUBMISSIONS` = 11. Later: Hubbard U.
- 2026-12-21 (user): moments per atom from pw.x (`parser._site_moments`), magnetic order of EVERY
  calculation of the crystal against the start (`workflow.Replay.keep`, `output.order_lines`,
  `output.changed_order`), as XSurf; Hubbard U on hold, open questions in PLAN.md section 6.
  All committed (d68e6b8). Handoff for the next session: TESI/prove_XSurf/NOTES_2026-12-21.md.
- 2026-12-22 (user): ENGINE MLIP (`engine: qe | mlip`, `mlip` section): the same sequence computed by a
  MACE foundation model through ASE (`mlip.py`; PLAN.md section 2, "Engine mlip"). Rules: same workflow and
  criteria, the model used as it is (never corrected), no magnetism, no new CLI command (the job line
  `<launcher> <python> -m XBulk.mlip` is added by XBulk, `slurm.mlip_command`), one task per group,
  the isolated atom = one atom without a cell. Cost in h:mm:ss (`output.duration`, also XSurf).
  Next: port to XSurf, a first run on leonardo (EMT, then MACE), backend torchsim.
- 2026-12-27: port to XSurf done (XSurf PLAN.md section 4b); extra `mlip` pins torch < 2.16 and adds
  torch-dftd (mlip.dispersion); limit tests extended in TESI/prove_XBulk/limits (README there).
  Backend torchsim written (`mlip.compute_torchsim`, PLAN.md additions of 2026-12-27; same results as ase).
  Handoff: TESI/prove_XSurf/NOTES_2026-12-27.md. Next: leonardo (mlip_Au_emt, then MACE, then torchsim).
- 2026-12-28 (user): leonardo has python 3.11.7 at most (no torchsim) and a GPU driver for CUDA 12.2
  (`install.sh` TORCH_INDEX cu126, torch kept by a pip constraint); mlip_Au_emt DONE there. Fast
  beats every 15 s while an mlip run is active (`daemon.FAST_INTERVAL`, `daemon.mlip_runs`, one daemon);
  `status` prints the log table of every active run. Same in XSurf. PLAN.md additions of 2026-12-28.
- 2026-12-28: all committed and pushed (bd1b47d). On leonardo: mlip_Au_emt / _minimal / _mace DONE (MACE on
  cuda); every input of TESI/prove_XBulk/limits launched (running). Status and open points: PLAN.md section 6
  and TESI/prove_XSurf/NOTES_2026-12-28.md (read it first next session).
- 2026-12-30 (user, as XSurf, from the analysis of the limits runs): no double submission (`SENDING`
  in the log, `Log.unconfirmed`, `slurm.find`, `Replay.recover`), a node where MPI does not start is
  reported (`slurm.start_failure`), restarts without progress stop (`diagnosis.no_progress`,
  `Replay.stalled`); tests/test_recover.py. Awaiting the user's commit.
- Run on leonardo since 2026-12-14 (TESI/prove_XBulk: Au, graphite, Si DONE). Not run with a real
  pw.x yet: tags (`prove_XBulk/limits/lim_Cr_afm.yaml`), extensions of 3 points.
- Then the error-handling phase: which errors pw.x / SLURM really give, a few automatic retries
  before stopping the run (today: a failure stops the run; `XBulk run` resubmits, at most
  `workflow.MAX_SUBMISSIONS` = 11 submissions per calculation).

## Principles (the user's, 2026-12-12: do not reintroduce what was removed)
- No checks of the input beyond "everything needed is there" and the k-grid symmetry. No pw.x or
  sbatch databases, no state file, no locks, no mails, no retries (until the error-handling phase;
  restarts after max_seconds are not retries: they go on from where pw.x stopped).
- `cluster:` is the whole job script; XBulk adds 2 lines ($XBULK_NAME) and sbatch options.
  Engine mlip: `mlip.cluster` without the command; XBulk adds `<launcher> <python> -m XBulk.mlip`.
- Only outputs: `<run>/<prefix>_results.txt` (or `<prefix>_failed.txt`, 2026-12-29), the global log `~/.xbulk/xbulk.log`, the run's
  own log `<run>/<prefix>.log` (the same lines of that run; only the global one is read back)
  and, since 2026-12-17 (user), the plots in `<run>/plots/`.
- SLURM states from `squeue` only (never sacct).
- UPF files read only for the notes on dual and on spin / relativity in the results file.

## Conventions
- Python >= 3.10; numpy, scipy, pyyaml, ase, matplotlib, pytest (pyproject.toml).
- Internal units: Angstrom and eV; ecutwfc, ecutrho, degauss in Ry; kbar; GPa.
- Cells: `ibrav = 0` + `CELL_PARAMETERS angstrom`; lattices by name or primitive vectors (PLAN.md 3).
- K-points `[n1, n2, n3]`, no shift; a sweep step adds to all three.
- Calculation names (`workflow.Calc`, 2026-12-29; also the pw.x prefix): `ecut_<e>_k_<grid>`,
  `vc-relax-all_<n>`, `relax`, `V_<volume>`, `vc-relax-shape`, `<El>_ecut_<e>`
  (engine mlip: `scf`, `<El>`; files `.json` / `.mlo`);
  files `<run>/<phase>/<name>/<name>.pwi|.pwo`; pw.x's outdir `<outdir>/<prefix>/<phase>/<name>/`
  (`outdir` required in the YAML, e.g. $SCRATCH; XBulk never removes anything there).
- The template's `qe` and `thresholds` sections = `qe_input.DEFAULTS`, `config.THRESHOLDS`
  (tests/test_config.py keeps them in step). `input_short.yaml` = the template with one-line
  comments: same entries and values (test_config.test_short_input_is_the_template).

## Cluster
- leonardo (CINECA), GPU partition `boost_usr_prod`, QE 7.4.1 (example job script in the template);
  a test cluster first.
- Never run pw.x or any heavy computation on the login node. Commands end at once; the only
  long-lived process is the daemon (one per user, login node, a beat every 120 s, `daemon.pid`).

## Commands
- Install: `./install.sh [--mlip] [python]` (venv, command `XBulk` in ~/.local/bin; `--mlip`: mace, torch). By hand:
  `python -m venv .venv && .venv/bin/pip install -e ".[dev]"`.
- Tests: `pytest` (from the XBulk folder). They never start a real daemon (`conftest.FakePopen`).
- Runs: `XBulk run file.yaml`, `XBulk status [file.yaml] [-n N]`, `XBulk stop file.yaml`,
  `XBulk plot file.yaml`,
  `XBulk daemon start|stop|status|beat` (also `python -m XBulk ...`).
