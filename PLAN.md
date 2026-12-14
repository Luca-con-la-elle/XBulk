# XBulk — design and decisions

XBulk finds the equilibrium structure of a bulk crystal with Quantum ESPRESSO (`pw.x`) on a
SLURM cluster: convergence of cutoff and k-points, optional relaxations, E(V) and
Birch–Murnaghan fit, recheck of the convergence at the final geometry. User guide: README.md.

This is the **slim** version (rewrite of 2026-12-12, branch `slim`). The previous version
(master, f8b4aad) had validation databases for pw.x and sbatch, a state file per run,
locks, retries, mails, a verification at cutoff + step and k + step, an extension of the
E(V) towards V₀: all removed, by the user's choice, to keep the tool small and leave the
responsibility of the input to the user.

---

## 1. Principles (decisions of 2026-12-12)

- **No checks of the input** beyond "everything needed is there": the required entries, one
  existing pseudopotential file per element, a known `mode` and `spin`, and the symmetry of the
  k-point grids (kept on purpose: a grid that breaks the symmetry gives wrong results silently).
  Values are passed to pw.x and SLURM as written.
- **The job script is the user's** (`cluster:`): all its lines and only those, the same for the
  whole run. XBulk adds two lines (which calculation, `cd` into its folder) and passes
  `--job-name`, `--chdir`, `--array`, `--export` to sbatch. `max_seconds` = 90 % of `--time`.
- **Job arrays**: every group of calculations (points of a sweep, E(V), recheck, a relax) is one
  array; the points of a sweep run in parallel.
- **No state file**: the daemon REPLAYS the whole sequence at every beat from the files of the
  calculations, the global log and one squeue. Same files → same walk: a daemon that restarts
  goes on by itself.
- **pw.x's files in the user's `outdir`** (decision of 2026-12-14; required entry, e.g. `$SCRATCH`):
  `<outdir>/<prefix>/<phase>/<name>/` per calculation (`config.Config.scratch_folder`,
  `workflow.Replay.outdir`), created at submission, never removed by XBulk (the scratch cleans
  itself); the run folder keeps only `.pwi`, `.pwo` and SLURM's output.
- **Only two outputs** besides the calculations: `<prefix>_results.txt` and the global log
  `~/.xbulk/xbulk.log` (one line per event, runs identified by prefix, elements,
  pseudopotentials, phase and calculation; it is also the list of active runs).
- **SLURM states from squeue only** (never sacct, the user's choice of 2026-12-11): a task not
  listed has ended; a failing squeue is an error, never an empty queue.
- **pw.x defaults** are written in the template (`qe`, `thresholds`) and are the same as
  `qe_input.DEFAULTS` / `config.THRESHOLDS` (a test keeps them in step). No van der Waals by
  default (a choice of the functional, not needed by a bulk calculation as such). No dipole
  correction: a bulk cell is periodic in 3D and has no vacuum.
- **dual is the user's choice**: the UPF files are read only by `output.upf_note`, for a note
  in the results file (kind of pseudopotential, suggested cutoffs if the file has them).
- **Failures** stop the run (`FAILED` in the log). `XBulk run` restarts it: good calculations
  kept, failed ones submitted again, each calculation at most 1 + `max_extra` times in all.
  The handling of errors (automatic retries, a few, then stop) is a later phase.

## 2. The sequence (`workflow.py`)

| step | folder | calculations |
|---|---|---|
| 1 | `1_ecut` | cutoff sweep, scf at the input cell, middle grid of the k-point sweep |
| 2 | `2_kpoints` | k-point sweep, scf at the chosen cutoff |
| 3 | `3_relax_pN`, `3_check_pN` | the mode's calculations after the sweeps, one after the other; recheck |
| 4 | `4_eos_pN` | E(V): the centre cell scaled isotropically, `n_points` volumes in ±`volume_range` |
| – | | Birch–Murnaghan fit → V₀ |
| 5 | `5_v0_pN`, `5_check_pN` | the mode's calculations at V₀; recheck |

| mode | step 3 | E(V) points | step 5 |
|---|---|---|---|
| `scf` | – | scf | – (recheck only) |
| `relax+scf` | relax | scf | relax |
| `vc-relax` | vc-relax `all` | vc-relax `shape` | vc-relax `shape` |
| `vc-relax+relax` | vc-relax `all`, relax | vc-relax `shape` | vc-relax `shape`, relax |

- The centre of the E(V) is the input cell, or the result of step 3. XBulk does not move or
  extend the interval: the user chooses the centre (results file: a note if V₀ is outside).
- Start of step 5: with vc-relax `shape` points, the shape interpolated from their relaxed
  cells at V₀ (`eos.shape_at_volume`: shape as a polynomial of order 2 in V, then scaled to
  exactly V₀); otherwise the centre scaled to V₀.
- Each result of a relax / vc-relax becomes the structure of what follows
  (`structure.relaxed_structure`).

### Convergence rule (`convergence.py`)
A point is converged if at least **3 later points** have been computed and the point and *all*
later ones agree: spread of the energy per atom < `energy_meV_atom`, spread of the pressure <
`pressure_kbar`. The first converged point is chosen. Otherwise one point is added with the same
step, at most `max_extra`. Why not neighbours: in the Au data (`Au_Interface/step_2`) the pressure
changes by 0.05 kbar from k = 16 to 18 but is still 0.59 kbar away from k = 32 (tests/test_convergence.py).

### Recheck (`workflow.Replay.recheck`, `reconverge`)
After step 3 and at V₀: scf at (E*, K*), (Emax, K*), (E*, Kmax) at the new geometry, with E*, K*
the chosen values and Emax, Kmax the most converged ones computed. A difference above the
tolerances = convergence lost for that parameter: its sweep is done again there, from the chosen
value, in the recheck's folder (its points are reused). Then step 3 is repeated (from the relaxed
structure), or steps 4-5 (same volumes, new values). At most `workflow.MAX_PASSES` = 3 passes each.

Why the convergence can be done before the geometry is right, and checked again after: what is
converged is the *error* of a parameter (E(ecut) − E(∞), the same for P and for k); it depends on
the pseudopotentials and changes little with a small change of the cell; a large change (a
vc-relax far from the input cell) is exactly what the recheck catches.

### Fit (`eos.py`)
Third-order Birch–Murnaghan, E(V) = E₀ + (9 V₀ B₀/16){[(V₀/V)^⅔ − 1]³ B₀′ + [(V₀/V)^⅔ − 1]²[6 − 4(V₀/V)^⅔]},
initial guess from a parabola, `scipy.optimize.curve_fit`, errors from the covariance. No judgement
of the fit: the results file compares its rms (meV/atom) with `energy_meV_atom` and the largest
|P_pw − P_fit| (`eos.pressure_deviation`) with `pressure_kbar`.

Why the shape must relax at each volume for non-cubic crystals: with η the shape and η*(V) the best
one, B_relaxed = V d²E(V, η*(V))/dV² = B_fixed − V (∂²E/∂V∂η)²/(∂²E/∂η²) ≤ B_fixed
(1. dE_min/dV = ∂E/∂V since ∂E/∂η = 0; 2. differentiate again; 3. dη*/dV from ∂E/∂η = 0 at every V).
An scf E(V) gives B_fixed, too large when c/a (or free atomic positions) follow the volume; for
cubic crystals with atoms fixed by symmetry the two are equal.

## 3. Conventions

- Internal units Å and eV; ecutwfc, ecutrho, degauss in Ry; pressure kbar; B₀ GPa.
- Cells: `ibrav = 0` + `CELL_PARAMETERS angstrom`; lattices by name (sc, bcc, fcc, tet, bct, ortho,
  ortho_c, ortho_bc, ortho_fc, hex, rhombo, mono, mono_c, tric; ASE `Cell.fromcellpar` + centring
  matrix, `lattice.py`) or explicit primitive vectors. Monoclinic: unique axis b.
- Atoms in crystal coordinates of the primitive cell (or Å, converted once); free in every relax /
  vc-relax; in an scf E(V) they keep their crystal coordinates.
- K-points: `[n1, n2, n3]` along the primitive reciprocal vectors, no shift; step added to all three.
  Symmetry check (`kpoints.py`): lattice symmetries R from the metric of the reduced reciprocal
  vectors; every N_j R_ij / N_i must be an integer; a valid grid is suggested.
- Calculation names: `<prefix>_ecut_<ecut>_<cell>_k_<grid>[_relax|_vc-relax|_vc-relax-shape]`
  (`qe_input.calculation_name`): pw.x prefix, folder, file names. Positions, spin and `qe` are not in
  the name: a new input needs a new prefix.

## 4. Modules

| module | does |
|---|---|
| `config.py` | YAML → `Config` (only what is needed is checked); `MODES`, `THRESHOLDS`, `walltime_seconds` |
| `lattice.py`, `structure.py`, `kpoints.py` | cell from the lattice name, atoms (ASE), relaxed structures, k-grid symmetry |
| `qe_input.py` | the pw.x input (ASE `write_espresso_in`), `calculation_name` |
| `parser.py` | pw.x output → energy, pressure, cell, positions, problems |
| `convergence.py`, `eos.py` | the convergence rule; Birch–Murnaghan fit, shape at V₀ |
| `slurm.py` | job.sh, sbatch of arrays, squeue, scancel |
| `log.py` | the global log, also the list of active runs |
| `workflow.py` | the replay: `Replay.group / sweep / recheck / walk`, `advance` |
| `output.py` | the results file, the note on the UPF files |
| `daemon.py` | the background process: a beat every 120 s on every active run |
| `cli.py` | `XBulk run / stop / status / daemon` |

Tests: `pytest` (a fake cluster and a fake pw.x following a Birch–Murnaghan model, `tests/conftest.py`).

## 5. Known limits

- The daemon killed between `sbatch` and the `SUBMIT` line of the log: that group is submitted
  again at the next beat (for the error-handling phase).
- `relax+scf`: the E(V) points keep the relaxed crystal coordinates; if symmetry does not fix them,
  B₀ is too large (use a vc-relax mode).
- `pseudo_dir` is written in the inputs as an absolute path of the machine that writes them: run
  XBulk on the cluster.
- ASE 3.29 writes empty `&FCP` and `&RISM` namelists: check that the QE version accepts them.
- Between two beats (2 min) nothing moves; the daemon lives on the login node (crontab to restart it).
- The k-grid symmetry check is stricter than needed when the atoms break the lattice symmetry (safe).

## 6. Status (2026-12-12)

- Slim rewrite, five steps, each committed by the user: 1 input (config, qe_input, template,
  examples), 2 slurm, 3 log + workflow + fake cluster, 4 daemon + cli, 5 output + docs.
- Never run on a real cluster yet. Next, on the test cluster: `./install.sh`, a small Au fcc run
  (`examples/Au_fcc.yaml` with a short sweep) up to `DONE`; the daemon across a logout; a deliberate
  `scancel` (the run stops, `XBulk run` restarts it); `examples/Au_hex.yaml` (c/a must stay √6).
  Then: the error-handling phase (which errors pw.x and SLURM really give, a few automatic retries).
- To check with a real pw.x: reproduce `step_1` (a = 4.0889322 Å, ecut 100, k 16:
  E = −295.45056554 Ry, P = 19.49 kbar), "Noncollinear calculation with spin-orbit" in the output
  with `spin: noncollinear`, the cost of a vc-relax `shape` at a volume that is already relaxed.
