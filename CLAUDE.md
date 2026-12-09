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
  In YAML files, explain every option: meaning, units, allowed values, default.
- Every new module comes with pytest tests. Tell me when a stage is complete so I can commit.

## Where we are
- Read "9. Status" in PLAN.md first: what is done, what to check with pw.x, the next step, known limits.
- Update that section at the end of every session.
- Stages 1-5 and 6a are written and committed (49b4ab0, 2026-12-09). The user commits; Claude never does.
- Stages 7-8 for the cutoff and k-point phases are written, not committed (2026-12-09): `convergence.py`,
  `slurm.py`, `orchestrator.py`, `cli.py`, `install.sh`. Tested on a fake cluster only.
- Next: first test run on leonardo (PLAN.md section 9), then stage 6b `eos.py` and the next phases.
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
- `starting_magnetization` is always set by the user; `spin: none | collinear | noncollinear` (noncollinear = with spin-orbit; the default).
- pw.x defaults = the user's hand-written inputs (`qe_input.DEFAULTS`, `RELAX_DEFAULTS`; list in PLAN.md, section 7).
- Calculation names: `<prefix>_ecut_<ecut>_<cell>_k_<grid>[_relax|_vc-relax|_vc-relax-shape]` (`qe_input.calculation_name`).
- Sequence: cutoff → k-points → [vc-relax 'all'] → [relax] → E(V) → fit → [final relax at V₀] (PLAN.md, section 2).
  E(V) points: `vc-relax-shape` if `initial_vc_relax`, else `scf`; volumes by isotropic scaling of the primitive vectors.

## Cluster
- leonardo (CINECA), GPU partition `boost_usr_prod`, QE 7.4.1; values in `examples/input_template.yaml`.
- SLURM. Never run pw.x or any heavy computation on the login node.
- The commands (`XBulk run / status / log / stop`) must finish quickly; no long polling loops.
- Each phase is one job array; each task runs `XBulk advance` after pw.x, and the last one moves the run
  forward (no extra job). State in `<run>/state.json`, log in `<run>/xbulk.log`, lock `<run>/lock`.

## Commands
- Install (once per machine): `./install.sh [python]`: venv, `pip install -e ".[dev]"`, command `XBulk` in
  `~/.local/bin` (no activation needed). By hand: `python -m venv .venv`, `.venv/bin/pip install -e ".[dev]"`.
- Tests: `pytest` (from the XBulk folder)
- Example inputs: `python examples/write_test_input.py file.yaml` (whole sequence in `<prefix>_inputs/`; `--help`)
- Read outputs: `python examples/read_test_output.py run.pwo [...]` (`--short`, `--calculation`)
- New input: copy `examples/input_template.yaml`
- pw.x database: edit `XBulk/data/pw_input.yaml` (format in its header), then run `pytest`
- Runs: `XBulk run file.yaml [--dry-run]`, `XBulk status [file.yaml]`, `XBulk log file.yaml [-n N]`,
  `XBulk stop file.yaml` (also `python -m XBulk ...`). --dry-run is an optional check (new run only).
