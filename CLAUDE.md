# XBulk

Bulk structure optimization with Quantum ESPRESSO: convergence of the computational
parameters, E(V) sweep, Birch–Murnaghan fit, jobs on a SLURM cluster.
The full plan is in @PLAN.md: read it before proposing anything and keep consistent with it.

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
  `tests/test_references.py` fails on a `module.name` in a comment or docstring that does not exist.
  In YAML files, explain every option: meaning, units, allowed values, default.
- Every new module comes with pytest tests. Tell me when a stage is complete so I can commit.

## Where we are
- **2026-12-12: SLIM REWRITE in progress on branch `slim`** (plan:
  ~/.claude/plans/smooth-puzzling-puzzle-of-2e8b5d59-ae62-48cc-a0f8-26e4df8b5644.md). It replaces most of
  what follows: no validation databases, no state.json, one global log, job script = `cluster:` block.
  Steps 1-2 (config.py, qe_input.py, template, examples, slurm.py) committed; step 3 (log.py,
  workflow.py, tests/conftest.py fake cluster) written; next: step 4, daemon.py + cli.py. PLAN.md, README.md
  and this file are rewritten in step 5: until then trust the plan file, not the text below.
- Read "9. Status" in PLAN.md first: what is done, what to check with pw.x, the next step, known limits.
- Update that section at the end of every session.
- Stages 1-5 and 6a are written and committed (49b4ab0, 2026-12-09). The user commits; Claude never does.
- Stages 7-8 for the cutoff and k-point phases are committed (3f0c5db) and pushed to GitHub
  (origin = git@github.com:Luca-con-la-elle/XBulk.git, private). Tested on a fake cluster only: the first run
  on leonardo is postponed (login nodes in maintenance, 2026-12-09).
- Stages 6b and 9 committed (cf29e63) and pushed (2026-12-09): `eos.py` (fit, `shape_at_volume` = interpolation "A"),
  `phases.py` (vc-relax, relax, E(V) + fit + extension, verification, final calculation at V0 = option "B";
  orchestrator.py keeps only state/files/jobs), `results.py` + `plotting.py` (results.json, CSV, plots PNG +
  PDF, written when the run ends or stops; `XBulk results` redraws them), `verification` section in config.
  The whole sequence is tested on the fake cluster (`tests/conftest.py`: a fake pw.x reads the .pwi and
  follows a Birch-Murnaghan model).
- Recheck committed (9f05df2) and pushed (2026-12-09): after the vc-relax and on V0, volume or k-spacing changed
  > 5 % -> a new pass from the cutoff sweep at the new cell (`phases._recheck`, `recheck` section).
  Next: the first run on leonardo, up to "done" (PLAN.md section 9).
- 2026-12-10, committed (c7a140f): identical inputs computed once (`phases.signature`); a raise of the verification
  repeats vc-relax / relax and E(V) (generations); `<run>/input.yaml` + `cli.resolve` (commands accept the run
  folder); keys `relax` / `vc_relax`; `input_template.yaml` moved to the root and rewritten in four parts;
  `README.md`; examples rewritten.
- 2026-12-11, SLURM options (committed, e83378d ... a47a40b): `rules.py` (relation
  engine shared by pw_keys and sbatch_keys), `sbatch_keys.py` + `data/sbatch_options.yaml` (every sbatch
  option of Slurm 26.11, reserved ones, relations, `check_launch` against pw_command), `cluster.sbatch_by_kind`,
  `max_seconds` = time of the kind - 900 s, job scripts in `write_test_input.py`.
- 2026-12-11, weak points (plan in 9 steps, PLAN.md section 9): steps 1-3 + `notify` committed (af8f35d,
  1e563f4, af8577e, 425d887): `dual` / `spin` required, UPF sha256 in the fingerprint, exit codes and
  `error.json`, STALLED, sbatch retry, watchdog job, mails via `notify`. Steps 4-8 committed (d26aa53):
  `squeue` instead of `sacct`, `XBulk check` (`check.py`), lock with `lock.break` + token, job folders without
  spaces / `%`, fit noise in the verification (`phases.compare_fits`), raised values kept across a recheck
  (`phases._with_floor`), `check_launch` from the QE 7.4.1 source, `tests/test_references.py`, `cluster.py` +
  `validate.py` out of `config.py`, `input_template_short.yaml`; step 9, docs (141c9a6).
- 2026-12-11, the daemon (plan in 7 steps, PLAN.md section 9): one background process per user on the
  login node moves every run (`daemon.py`); the jobs only run pw.x. Step 1 committed (141c9a6), steps 2-7
  committed (675e873): watchdog and `XBulk advance` removed, mails from the daemon, submission in two steps
  (`_recover`), clear stops / safe results / SLURM log in the problems / locks of dead processes freed,
  `XBulk check` for the daemon, docs; then a second review, to commit (environment of the jobs, crontab line,
  daemon that never dies / never two, transient SLURM errors, registry lock, scratch cleanup). 824 tests pass. Next: the test cluster (`XBulk check`, a small Au
  run, the daemon across a logout, a deliberate `scancel`), then leonardo.
- VSCode once undid PLAN.md to an old version (an "undo" on an open tab). If PLAN.md looks
  old (e.g. lattice names like cF or the package called qe_eos), stop and tell the user.

## Conventions
- Python ≥ 3.10; numpy, scipy, pyyaml, matplotlib, ase, pytest (declared in pyproject.toml).
- No external workflow tools and no pseudopotential library: the orchestrator is ours, cutoffs come from the user.
- ASE builds the cells (`Cell.fromcellpar` + centring matrix, not the `ase.lattice` classes)
  and writes the pw.x inputs.
- Internal units: Å and eV. QE parameters (`ecutwfc`, `ecutrho`, `degauss`) stay in Ry;
  pressures are in kbar. The parser converts energies from Ry to eV.
- Cells: always `ibrav = 0` + `CELL_PARAMETERS angstrom`.
- K-points: `[n1, n2, n3]` along the primitive reciprocal vectors, shift `0 0 0`.
  Input is a start grid, `step` and `nstep`; each step adds `step` to all three numbers.
- Lattice input: name (sc, bcc, fcc, tet, bct, ortho, ortho_c, ortho_bc, ortho_fc, hex, rhombo,
  mono, mono_c, tric) with only the required parameters, or explicit primitive vectors.
- Monoclinic: unique axis b (angle beta). Angles in degrees.
- Atomic positions: input in crystal coordinates of the primitive cell or in Å (converted to crystal once).
  Atoms are free in every relax / vc-relax; in an scf E(V) sweep they keep their crystal coordinates.
- pw.x settings are checked against `XBulk/data/pw_input.yaml` (`pw_keys.py`): name, type, values, ranges,
  relations between keys. The database is maintained by hand: each value/range/relation says its source.
- sbatch options are checked the same way against `XBulk/data/sbatch_options.yaml` (`sbatch_keys.py`, man page
  of Slurm 26.11), plus their agreement with `pw_command` (`check_launch`); relations of both databases are
  evaluated by `rules.py`. `cluster.sbatch_by_kind` changes options per kind (scf, relax, vc-relax,
  vc-relax-shape); pw.x's `max_seconds` = time of the kind - 900 s unless set in `qe_overrides`.
- `starting_magnetization` is always set by the user; `spin: none | collinear | noncollinear` (noncollinear = with spin-orbit) and `dual` are REQUIRED (no default,
  decision of 2026-12-11); the content of the UPF files (sha256) is part of the run fingerprint.
- pw.x defaults = the user's hand-written inputs (`qe_input.DEFAULTS`, `RELAX_DEFAULTS`; list in PLAN.md, section 7).
- Calculation names: `<prefix>_ecut_<ecut>_<cell>_k_<grid>[_relax|_vc-relax|_vc-relax-shape]` (`qe_input.calculation_name`).
- Sequence (`phases.phase_list`): cutoff → k-points → [vc-relax 'all'] → [relax] → E(V) → fit → [verification]
  → [final at V₀: vc-relax-shape if `vc_relax`, else relax if `relax`] (PLAN.md, section 2).
  E(V) points: `vc-relax-shape` if `vc_relax`, else `scf`; volumes by isotropic scaling of the primitive
  vectors; V₀ outside → points added on that side; geometry moved > 5 % after the vc-relax or at V₀ →
  new pass from the cutoff sweep; a raise of the verification repeats vc-relax / relax and E(V) (new
  generation). A calculation with the same pw.x input as one already done is not run again (signature).
  Results in `<run>/results/`.

## Cluster
- leonardo (CINECA), GPU partition `boost_usr_prod`, QE 7.4.1; values in `input_template.yaml`.
- SLURM. Never run pw.x or any heavy computation on the login node.
- The commands (`XBulk run / status / log / stop / check / daemon`) must finish quickly. The only
  long-lived process is the daemon (decision of 2026-12-11), which sleeps between short cycles; no other
  polling loop.
- Each phase is one job array; each task only runs pw.x and writes `<name>.end` (no python, no sbatch on
  the compute nodes). The daemon (`daemon.py`, one per user, on the login node, `~/.xbulk/daemon.json`)
  calls `orchestrator.advance(..., resume=False)` on every registered run each cycle (default 120 s); it
  sends the mails of `notify` (done, stopped, new error). `XBulk run` starts it; `XBulk daemon start` is
  idempotent (crontab, with `bash -lc "$HOME/.local/bin/XBulk daemon start --quiet"`, can restart it).
  The jobs get the environment of the last `XBulk run` (`~/.xbulk/environment.json`, passed to every
  SLURM command of the daemon); transient SLURM errors wait 15 min before an error; a daemon that finds
  another in `daemon.json` stops. State in `<run>/state.json`, log in `<run>/xbulk.log`, lock
  `<run>/lock` (+ `lock.break`; a lock of a dead process on this host is freed at once), failures of the
  daemon's advance in `<run>/error.json`, copy of the YAML in `<run>/input.yaml` (the daemon reads it).
  Each submission has its own job name and is saved in two steps (`orchestrator._submit`, `_recover`).
- New cluster: `XBulk check` first (login-node tests + one small job). SLURM states from `squeue` only.

## Commands
- Install (once per machine): `./install.sh [python]`: venv, `pip install -e ".[dev]"`, command `XBulk` in
  `~/.local/bin` (no activation needed). By hand: `python -m venv .venv`, `.venv/bin/pip install -e ".[dev]"`.
- Tests: `pytest` (from the XBulk folder)
- Example inputs: `python examples/write_test_input.py file.yaml` (whole sequence in `<prefix>_inputs/`, job
  scripts in `<prefix>_inputs/jobs/`; `--help`)
- Read outputs: `python examples/read_test_output.py run.pwo [...]` (`--short`, `--calculation`)
- New input: copy `input_template.yaml` (root; filled examples in `examples/`), or its one-line-per-entry
  copy `input_template_short.yaml`: a new entry goes in both (a test compares their keys). User docs: `README.md`
- pw.x / sbatch databases: edit `XBulk/data/pw_input.yaml` or `sbatch_options.yaml` (format in their headers),
  then run `pytest` (a new sbatch option also needs its line in `input_template.yaml`, PART 3)
- Plot layout: `STYLE` in `XBulk/plotting.py`, then `XBulk results file.yaml`
- Runs: `XBulk run file.yaml [--dry-run]`, `XBulk status [file.yaml]`, `XBulk log file.yaml [-n N]`,
  `XBulk stop file.yaml` (also `python -m XBulk ...`; every command also takes the run folder).
  --dry-run is an optional check (new run only).
- Daemon: `XBulk daemon start [--interval S] [--foreground] [--quiet]`, `XBulk daemon stop`,
  `XBulk daemon status`; its log `~/.xbulk/daemon.log`. Tests never start a real one (`conftest.FakePopen`).
- New cluster: `XBulk check file.yaml` (then again to read the reports; `--new` to redo it).
