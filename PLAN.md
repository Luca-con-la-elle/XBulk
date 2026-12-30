# XBulk — design and decisions

XBulk finds the equilibrium structure of a bulk crystal with Quantum ESPRESSO (`pw.x`) on a
SLURM cluster: convergence of cutoff and k-points, optional relaxations, E(V) and
Birch–Murnaghan fit, recheck of the convergence at the final geometry. User guide: README.md.

This is the **slim** version (rewrite of 2026-12-12, on branch `slim`; since 2026-12-17 it is
`master`). The previous version (f8b4aad, tag `old-master`, in the history of master) had validation databases for pw.x and sbatch, a state file per run,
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
- **Plots** (user, 2026-12-17; it changes the rule below): `plots.py`, one PDF per sweep and
  per fit in `<run folder>/plots/` (`<prefix>_<phase>_<what>.pdf`: `dE_vs_ecut`, `dP_vs_ecut`, `dE_vs_k`,
  `dP_vs_k` (differences from the last point, as the notebooks), `E_vs_V`, `P_vs_V`; style, user 2026-12-17: as the notebooks
  `Au_Interface/Au_111.ipynb`, `SLAB_Au_111.ipynb`: default matplotlib, plot + scatter in one
  colour, grid, gold references, legend only for several series / references / fit parameters,
  absolute quantities, energy and pressure apart, no insets; title = material and lattice,
  `plots.figure_title`), from `workflow.Record`s: each group of calculations that is
  complete adds one, a group with anything missing none (the user's safeguard: never a plot
  with pending points). Made by `workflow.advance` before the results file (a plot error never
  blocks DONE) and by `XBulk plot` (`cli.cmd_plot`) with a read-only replay, from the YAML or the run folder alone (`cli.plot_config`: the copy
  `<prefix>.yaml` that `XBulk run` keeps there, `cli.input_copy`; no UPF check,
  `config.load_config(check_pseudos=False)`; user 2026-12-17: any machine)
  (`workflow.Replay(dry=True)`: no squeue, log or submission).
- **Cost** (user, 2026-12-17) in the results file (`output.cost_lines`): per phase elapsed
  (first SUBMIT, `log.times` → last end), running (union of the pw.x runs: parallel runs once)
  and compute (sum), from pw.x's stamps (`parser.run_interval`).
- **Only these outputs** besides the calculations (and the plots, above): `<prefix>_results.txt`, the global log
  `~/.xbulk/xbulk.log` (one line per event, runs identified by prefix, elements,
  pseudopotentials, phase and calculation; it is also the list of active runs) and the run's own
  log `<run folder>/<prefix>.log` (`log.run_log_path`, user, 2026-12-15, as in XSurf): the same
  lines of that run, next to its calculations, only for the user. XBulk reads back only the
  global log; the daemon's messages and the `ERROR` of an unreadable YAML go only there.
- **The daemon follows the code** (2026-12-15, `daemon.serve`, `daemon.code_mtime`): a Python
  process keeps the code it imported, so a daemon alive since before a `git pull` computed the
  `prove_XBulk/*_v3` runs with the old code (probe, old atom box) while `XBulk run` used the new.
  Between two beats, if a `.py` of the package is newer than at its start, it writes a note and
  replaces itself with `os.execv` (same pid, `daemon.pid` kept; `daemon.is_self` lets the new
  process start in the foreground).
- **Each beat in a child process** (2026-12-16, `daemon.child_beat`, `XBulk daemon beat`): the
  login nodes of leonardo have `ulimit -t 600` (soft = hard, SIGKILL, CPU time survives
  `os.execv`); XSurf's daemon, beating itself at ~3 s of CPU, was killed after ~7 h and its Si_001
  looked RUNNING for hours. The child starts from 0 CPU; the daemon only sleeps. A failed or
  killed child, or one longer than `BEAT_TIMEOUT`, is a note in the log. A daemon that dies
  leaves `daemon.pid`: `status_line` says DEAD, the next daemon notes it (`previous_death`);
  `XBulk status` warns NOT advancing and lists calculations ended but not read yet (squeue).
- **FAILED says why** (2026-12-16, user: for every failure): `parser.scf_diagnosis` (which scf,
  best / last accuracy, conv_thr in force and whether the relax lowered it, stagnating or
  improving), `parser.relax_diagnosis` (nstep, pw.x gave up, the scf, max_seconds; last energy
  and gradient errors), `slurm.task_report` (the reason in slurm-<job>_<task>.out when there is
  no JOB DONE or no output).
- **One BLAS thread for XBulk itself** (2026-12-16, `XBulk/__init__.py`): OpenBLAS reserves a
  buffer per core at the import of numpy, which failed on the login node of a CPU cluster with a
  memory limit; the variables set by XBulk are removed from sbatch's environment
  (`slurm.job_environment`): the threads of pw.x are the job script's.
- **SLURM states from squeue only** (never sacct, the user's choice of 2026-12-11): a task not
  listed has ended; a failing squeue is an error, never an empty queue.
- **pw.x defaults** are written in the template (`qe`, `thresholds`) and are the same as
  `qe_input.DEFAULTS` / `config.THRESHOLDS` (a test keeps them in step). No van der Waals by
  default (a choice of the functional, not needed by a bulk calculation as such). No dipole
  correction: a bulk cell is periodic in 3D and has no vacuum.
- **dual is the user's choice**: the UPF files are read only by `output.upf_note`, for a note
  in the results file (kind of pseudopotential, suggested cutoffs if the file has them).
- **Failures** stop the run (`FAILED` in the log). `XBulk run` restarts it: good calculations
  kept, failed ones submitted again, each calculation at most `workflow.MAX_SUBMISSIONS` = 11
  times in all (was 1 + max_extra until 2026-12-18).
  The handling of errors (automatic retries, a few, then stop) is a later phase.
- **Restarts after max_seconds** (2026-12-15, as XSurf and the user's `scripts/true_restart.sh`):
  a calculation stopped by pw.x at `max_seconds` (`workflow.restartable`: "Maximum CPU time
  exceeded", no pw.x error, every scf converged so far, no "bfgs converged") is submitted
  again with the same input and `restart_mode = 'restart'`, same name and outdir; its stopped
  output kept as `<name>.part<k>.pwo`; log `SUBMIT <job>_<task> restart <k>`; at most
  `max_restarts` (default 10, user 2026-12-17; was 20) per `XBulk run` (`log.Log.restarts`),
  not counted in those submissions; after a FAILED for too many restarts, `XBulk run` goes on
  restarting. Every kind (scf too). A stop with "convergence NOT achieved" in the output is
  not restarted. Checked on the cluster (vdw_prove, 2026-12-16): pw.x numbers the scf iterations
  on across a restart (#489 → #979) but counts electron_maxstep and nstep per job; the user's
  decision (2026-12-17): they keep pw.x's meaning, only `max_restarts` caps a calculation.
  Restarts without progress stop the run (user, 2026-12-30; `diagnosis.no_progress`,
  `Replay.stalled`): no scf finished in the jobs since the last RUN START, ≥ `electron_maxstep`
  iterations in all, stagnating (`parser.stagnating`). Not a cap on the iterations: one that
  improves goes on. On XSurf's surf_Fe_110_soc: 2 jobs instead of 11.
- **A node where MPI does not start** (user, 2026-12-30): only reported, with the node and
  `--exclude` as advice (`slurm.start_failure`, `Failure.advice`); no automatic retry.
- **No double submission** (user, 2026-12-30; XSurf's surf_Fe_001 was submitted twice when sbatch
  took more than the 60 s timeout): `SENDING <names>` in the log before sbatch, `SUBMIT` after. A
  SENDING without its SUBMIT (`log.Log.unconfirmed`) is resolved before anything else
  (`Replay.recover`, `workflow.confirm`, `slurm.find`): job found by name in squeue or by its
  slurm-*.out, with an id higher than the last one logged; else Wait, and after
  `workflow.LOST_AFTER` = 300 s the same group again. Still no state file and no sacct.

## 2. The sequence (`workflow.py`)

| step | folder | calculations |
|---|---|---|
| 1 | `1_ecut` | cutoff sweep, scf at the input cell, middle grid of the k-point sweep |
| 2 | `2_kpoints` | k-point sweep, scf at the chosen cutoff |
| 3 | `3_relax_pN`, `3_check_pN` | the mode's calculations after the sweeps, one after the other; recheck |
| 4 | `4_eos_pN` | E(V): the centre cell scaled isotropically, `n_points` volumes in ±`volume_range` |
| – | | Birch–Murnaghan fit → V₀ |
| 5 | `5_v0_pN`, `5_check_pN` | the mode's calculations at V₀; recheck |
| 6 | `6_atoms` | each element alone in a box, at E* and Emax → cohesive energy |

| mode | step 3 | E(V) points | step 5 |
|---|---|---|---|
| `scf` | – | scf | – (recheck only) |
| `relax+scf` | relax | scf | relax |
| `vc-relax` | vc-relax `all` | vc-relax `shape` | vc-relax `shape` |
| `vc-relax+relax` | vc-relax `all`, relax | vc-relax `shape` | vc-relax `shape`, relax |

- The centre of the E(V) is the input cell, or the result of step 3. XBulk does not move or
  extend the interval: the user chooses the centre (results file: a note if V₀ is outside).
- Repeated vc-relax `all` (`workflow.Replay.repeat_vc_relax`, decision of 2026-12-15): pw.x keeps
  the plane waves of the starting cell during a vc-relax, the final scf rebuilds them, so a large
  cell change leaves a residual (Pulay) stress after "bfgs converged". If the final scf has
  |P| > `press_conv_thr`, the vc-relax starts again from its result (same folder, new name), at
  most `workflow.MAX_VC_REPEATS` = 3 times; the run fails after that, or at once if a repetition
  would not move the cell (same name: the residual is not from the basis). Not for vc-relax
  `shape`: its energy comes from the final scf, a deviatoric residual changes it at 2nd order.
- Start of step 5: with vc-relax `shape` points, the shape interpolated from their relaxed
  cells at V₀ (`eos.shape_at_volume`: shape as a polynomial of order 2 in V, then scaled to
  exactly V₀); otherwise the centre scaled to V₀.
- Each result of a relax / vc-relax becomes the structure of what follows
  (`structure.relaxed_structure`).

### Convergence rule (`convergence.py`)
A point is converged if at least **3 later points** have been computed and the point and *all*
later ones are within the tolerance of the LAST, most converged one (user, 2026-12-17; until
then the spread max − min, stricter by up to 2×): |E_j − E_last| < `energy_meV_atom` and, only at
V₀ and only with `volume_percent`, |P_j − P_last| < the pressure tolerance
(`workflow.Replay.pressure_tol`, below; otherwise it is infinite). On the Au k-points of
`Au_Interface/step_2`: k = 19 stopping at 22 with 3 points per extension (one point at a time:
16, stopping at 20; the spread rule: 19, stopping at 22). The plots
show the tolerance as a band centred on the last point (± tol on the differences from it), the pressure
band only where the pressure counts. The first converged point is chosen. Otherwise the sweep is extended by
`config.EXTRA_POINTS` = 3 points with the same step, in ONE job array (user, 2026-12-18, as
XSurf: one wait in the queue instead of three), at most `max_extra` extensions (default 3). Why not neighbours: in the Au data (`Au_Interface/step_2`) the pressure
changes by 0.05 kbar from k = 16 to 18 but is still 0.59 kbar away from k = 32 (tests/test_convergence.py).

### Pressure: energy-only sweeps, optional criterion at V₀ (decisions of 2026-12-15)
An absolute tolerance on P means different things for different materials. From B = −V dP/dV,
a pressure error moves the volume by ΔV/V = −ΔP/B, so |ΔV/V| < τ ⇔ |ΔP| < B τ
(`convergence.pressure_tolerance`): ΔP_tol [kbar] = 10 · B [GPa] · τ = B · `volume_percent` / 10.
Au: 165 GPa, 0.1 % → 1.65 kbar. `pressure_kbar` was removed. B is never asked to the user.

First version (same day): B measured by a "probe" (2 scf at V(1 ∓ 1 %) in the cutoff array),
then B₀ of the fit; the pressure was part of every sweep. **Revised** (user's decision, after the
v2 runs): `prove_XBulk/graphite_novdw_v2` failed in `5_check_p1` because B₀ = 1.97 GPa (graphite
without vdW) gives 0.02 kbar, the size of the numerical noise of P (pw.x's 2 decimals; 0.01-0.08
kbar between neighbouring cutoffs): no point could converge (tests/test_convergence.py). Now:
- the sweeps before the fit (steps 1-2, the recheck after step 3 and its sweeps) use the
  **energy alone** (`Replay.pressure_tol` = ∞ while `Replay.bulk_modulus` is None); the probe
  is gone. On the real runs the energy alone already brings P within ~0.1 kbar (Au fcc 100 Ry,
  graphite 90 Ry, Au hex 80 Ry; k: Au 16, 0.74 kbar = 0.045 % of V);
- after each fit B₀ is known; the pressure counts at V₀ (recheck, sweeps redone there) **only if
  the user gives `volume_percent`** (optional, default none);
- the results file always gives the pressure differences of the recheck at V₀ (cutoff, k) and
  the largest |P_pw − P_fit| as volume errors ΔP/B₀ (`output.text`), judged only with
  `volume_percent`. Literature: SSSP (Prandini et al. 2018) converts the residual pressure into a
  volume error in the same way.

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

### Cohesive energy (`workflow.Replay.isolated_atoms`, `workflow.Result.cohesive`; decision of 2026-12-15)
E_coh = (E_bulk − Σᵢ nᵢ E_atom,i)/N, eV/atom, negative for a bound crystal (the user's sign).
- E_bulk: the scf (E*, K*) of the last recheck at V₀ (the user's choice, not E₀ of the fit: the
  same kind of calculation and the same basis as the atoms; E₀ of the fit is shown next to it).
- Atoms: step 6, after the walk, folder `6_atoms`, one array; each element alone in an
  ORTHORHOMBIC box d × 1.05 d × 1.10 d, d = `isolated_atoms.image_distance` Å, the distance to
  the images (`structure.isolated_atom`, `structure.ATOM_BOX_RATIOS`; user's decision of
  2026-12-16, after `vdw_prove`: the Ni atom with rev-vdW-DF2 / vdW-DF-cx did not converge in
  the fcc box, ~3400 iterations at an accuracy of 0.01-0.2 Ry with a flat energy: the d orbitals
  of the open shell, degenerate in a cubic box (t2g / eg), can be filled in many equivalent ways
  and the scf wanders among them; in D2h each d orbital is in a different one-dimensional
  representation, so the images lift every degeneracy; the usual atom box of plane-wave codes,
  VASP's guide; test in `vdw_prove/box_tests`). It no longer depends on the bulk cell. History
  (REQUIRED; user's decisions of 2026-12-15: first an orthorhombic box `box_angstrom`,
  then a `volume_factor` on the PRIMITIVE cell, replaced because it is easy to read on the
  conventional one: Au fcc ×27 gives 8.7 Å, not 12; `structure.isolated_atom`, the scale is
  distance / the shortest lattice vector of the bulk, `structure.image_distance`). Same cutoffs as
  the crystal; until 2026-12-16 the images formed the bulk lattice (fcc: 12 Å in 1220 Å³;
  graphite: c ≈ 33 Å, 4100 Å³; now 1996 Å³ for every crystal at 12 Å). `nosym = .true.`: an open shell (C ³P) is lower in energy with a
  non-spherical density and integer occupations (approximate functionals), the usual reference
  of cohesive energies; Au 6s¹ is spherical anyway. Γ only (user's decision, 2026-12-15, instead
  of the bulk grid): no dispersion in a large box, every grid gives the energy of Γ; the bulk
  grid without symmetry would be 2744 k-points for 14×14×14; Γ is also the bulk's k density
  n/s in a box s times larger. Same pseudopotential, dual, `qe`, thresholds (conv_thr 1e-8),
  mixing (local-TF kept, user's decision: it is meant for inhomogeneous systems).
  Names `<El>_ecut_<e>`.
- Spin (`workflow.Replay.calc_config`): always polarized, nspin = 2 (spin none / collinear) or
  noncollinear + spin-orbit as the crystal. `isolated_atoms.tot_magnetization` REQUIRED per
  element (user's decision, 2026-12-15, after `prove_XBulk/Au_fcc_vdw_v2/v3`): the moment of the
  free atom (Hund's rule, known a priori: Au ²S₁/₂ → 1 µB), read by the spin (user, after
  `prove_XBulk/spin_tests`): FIXED with nspin = 2, EXPECTED with noncolin (below). Left free, at 160 Ry in
  noncollinear it collapsed 1.00 → 0.05 µB with the scf stagnating at ~5e-7 Ry (direction and
  amplitude of an s moment cost almost no energy: no spin-orbit anisotropy for L = 0, smearing),
  while at 100 Ry it was 0.92: the cutoff error of E_coh would compare two states. Fixed, the
  state is the same at every cutoff (two Fermi energies, integer occupations of 6s↑ / 6s↓).
  **Spin tests** (`prove_XBulk/spin_tests`, 2026-12-15, 20 atoms written by XBulk's code):
  pw.x 7.4.1 refuses `tot_magnetization` with noncolin ("requires nspin=2"); in the 12 Å box the
  FREE noncollinear moment stays in Hund's state at both cutoffs (Au 0.93 / 0.92 µB at 100 /
  160 Ry, ΔE −0.44 meV; C 2.00, −0.12 meV) — the v2 collapse was in the old 15 Å box; C free =
  C fixed in energy (0.00 meV); Au with nspin = 2 and its fully relativistic pseudopotential
  stops at the first diagonalization ("c_bands: too many bands are not converged"; C works):
  the averaging of the spin-orbit part, the user's responsibility (use noncollinear; template
  note). So: nspin = 2 → `tot_magnetization` written, moment fixed; noncolin → not written, free
  from `workflow.ATOM_START`, the value is the expected moment, flagged in the results file
  beyond `output.NONCOLLINEAR_TOLERANCE` = 0.25 µB (with the old smearing Au was 0.93; with integer occupations, 2026-12-16, the moment is exact). Not used:
  `constrained_magnetization = 'total'` (a penalty λ in the energy; only if the free moment fails).
  `starting_magnetization` is NOT asked (user, 2026-12-15: redundant with the fixed moment):
  XBulk writes `workflow.ATOM_START` = 0.5 for a moment ≠ 0 (with noncolin pw.x computes the
  magnetization only if one is not zero), nothing for a closed shell. The crystal's
  starting_magnetization is not used for the atoms. The results file shows the moment pw.x found (`parser.PwOutput.magnetization`).
- **Integer occupations and the atoms' scf** (user's decisions of 2026-12-15, after
  `prove_XBulk/smearing_tests` and `prove_XBulk/mixing_tests_Ni`): the atoms have
  `occupations = 'fixed'` for every element and spin (the crystal keeps its smearing; "one
  smearing throughout" is about systems with a Brillouin zone). With gauss 0.02 Ry the C and Si
  atoms stayed spherical (2p 2/3 x 3; E is the same at degauss 0.02 / 0.005 / 0.001: the level is
  pinned at E_F) and pw.x's F = E − TS was off by −63 / −149 meV from the integer, non-spherical
  state (which is lower than the spherical one by 147 / 61 meV); Au (6s¹, a gap) equal to
  'fixed' at degauss ≤ 0.005, −7.6 meV at 0.02. E = F + TS is NOT a correction (Au +41 meV).
  pw.x 7.4.1 accepts 'fixed' with noncolin (Au 1.000, C 2.000 µB). The Ni atom stagnates at
  ~1e-7 Ry with integer occupations (66 meV between the last occupied and the first empty level:
  the order flips during the scf); no mixing setting fixed it (lower beta, plain, TF, ndim 16,
  cg: worse or equal; the crystal's local-TF 0.33 is the best), but the energy is already
  converged: stopping at 1e-6 changes it by ≤ 80 µeV. Hence `config.ATOM_ELECTRONS` =
  {conv_thr: 1e-6}, the default of the optional `isolated_atoms.electrons`
  (`config.Config.atom_electrons`; conv_thr goes into thresholds.scf, the other keys into
  qe.electrons, `workflow.Replay.calc_config`), and `electron_maxstep` = 500 for every
  calculation (`qe_input.DEFAULTS`; Ni noncollinear crosses 1e-6 at iteration 205-266; a cap,
  not a cost). `upscale` = 1 for every relax and vc-relax (user, 2026-12-16, as XSurf): pw.x keeps
  the user's conv_thr all along instead of lowering it near the minimum to conv_thr / 100 (only
  conv_thr changes; etot_conv_thr and forc_conv_thr never do), which put XSurf's noncollinear
  slabs below their scf noise floor. **The user's principle**: the physics is the same for every element; a missing
  convergence is fixed only by the algorithm (mixing, diagonalization) in that section.
  Ni noncollinear: different algorithms end in distinct integer solutions up to 0.87 meV
  apart (near-degenerate d spinors with spin-orbit), below the tolerance of 1 meV/atom.
  E_coh of the v3 runs with the atoms from 'fixed': Au −3.766 → −3.773, graphite D3 −7.834 →
  −7.898, graphite no vdW ≈ −7.702 → −7.765 eV/atom.
- Errors, free from the recheck: cutoff = E_coh with crystal and atoms at Emax − E_coh; k = (E_bulk(E*, Kmax)
  − E_bulk(E*, K*))/N (the atom has no k error).
- Not converged: the box (the user changes `image_distance` and removes `6_atoms`; same prefix → only the atoms run again).
  No smearing for the atoms (integer occupations, above); the crystal's smearing is its own.

### Fit (`eos.py`)
Third-order Birch–Murnaghan, E(V) = E₀ + (9 V₀ B₀/16){[(V₀/V)^⅔ − 1]³ B₀′ + [(V₀/V)^⅔ − 1]²[6 − 4(V₀/V)^⅔]},
initial guess from a parabola, `scipy.optimize.curve_fit`, errors from the covariance. No judgement
of the fit: the results file compares its rms (meV/atom) with `energy_meV_atom` and the largest
|P_pw − P_fit| (`eos.pressure_deviation`) with the pressure tolerance.

Why the shape must relax at each volume for non-cubic crystals: with η the shape and η*(V) the best
one, B_relaxed = V d²E(V, η*(V))/dV² = B_fixed − V (∂²E/∂V∂η)²/(∂²E/∂η²) ≤ B_fixed
(1. dE_min/dV = ∂E/∂V since ∂E/∂η = 0; 2. differentiate again; 3. dη*/dV from ∂E/∂η = 0 at every V).
An scf E(V) gives B_fixed, too large when c/a (or free atomic positions) follow the volume; for
cubic crystals with atoms fixed by symmetry the two are equal.

### Magnetization: the rule (decision of 2026-12-15, the same in XSurf)

- **In doubt, start magnetic.** A start with every `starting_magnetization` 0 is not a starting
  point but a constraint: in noncollinear pw.x has no magnetization density m(r) at all
  (domag = false), in collinear the two spins stay equal; a magnetic state can never appear. A
  magnetic start can lose its moment (prove_XSurf/debug_noncolin: Au slab, 0.1 → 0, the same
  energy as the non-magnetic one within 0.03 meV/atom). Non-magnetic starts only for systems
  known to be non-magnetic (Au, closed-shell molecules); always magnetic where bonds may break
  or open-shell species may form (dissociations, radicals, interfaces).
- **The cost of a magnetic start** when the moment vanishes: ~10x in noncollinear (m(r) and no
  time reversal: 4m20s vs 27s on the Au slab), ~2x in collinear; and with a vacuum, GGA and a
  vanished m(r) an scf noise floor of ~2e-9 Ry (debug_noncolin: it needs all three), below
  conv_thr 1e-8.
- **The software does not decide**: no automatic switch (a surface or an interface may be
  magnetic where the bulk is not: a hidden switch would give silently wrong energies). The
  results file gives the absolute magnetization of the crystal at V0 (`parser.PwOutput.abs_magnetization`,
  `workflow.Result.crystal_magnetization`) and `output.magnetization_lines`: a NOTE when a
  magnetic start ended below `output.VANISHED_MOMENT` (0.05 Bohr mag per cell: the system is
  non-magnetic with these settings, next time a non-magnetic start gives the same result,
  faster), and "non-magnetic by construction" when every starting_magnetization is 0.

### Tags: antiferromagnets and ferrimagnets (user, 2026-12-18)

- An atom may be written with a **tag** as pw.x allows (element + suffix starting with a digit,
  `_` or `-`, ≤ 3 characters: `Fe1`, `Ni_`; `config.TAG`, `config.element_of`). Each tag is one
  pw.x species: ASE knows only elements (`structure.build_atoms` gives it the element), and
  `qe_input._set_species` rewrites ATOMIC_SPECIES (tag, mass and pseudo of its element), ntyp
  and the labels of ATOMIC_POSITIONS. Species order = first appearance (`Config.species`).
- `pseudos`, `isolated_atoms.tot_magnetization`: per element. `starting_magnetization` and
  `magnetization_angles` (new, noncollinear only: pw.x's angle1(i), angle2(i) in degrees): per
  tag, an element key for all its tags (`config.by_tag`). The isolated atoms get no angles.
- pw.x prints the tags back: relaxes keep them (`structure.relaxed_structure` compares tags);
  `Result.composition` counts by element (cohesive energy).
- The moments per atom are read and compared with the start (2026-12-21, section 6). LATER: Hubbard U
  (section 6, on hold).

### Engine mlip: a machine-learning potential (user, 2026-12-22)

`engine: qe | mlip` (`config.ENGINES`, default qe). With mlip the same sequence is computed
by a machine-learning interatomic potential (a MACE foundation model through ASE): only who
computes energy, forces and stress changes. The user's rules:
- **the same workflow and physics**: the steps, the fit, the criteria of the relaxes, the
  results file; the engine is the only switch, one word in the same input file;
- **the model is used as it is**: its training limits (softening of the PES, holes, a wrong
  minimum) are not corrected, they are the result;
- **no magnetism** (`config.load_config`: spin "none", no starting magnetization, angles or
  atom moments, whatever the YAML says; tags stay in the labels);
- **no new command**: the user always types `XBulk run`.

How (`mlip.py`):
- the single point of contact is `workflow.Replay.group`: `_submit` writes `<name>.json`
  (`mlip.write_input`: geometry, labels, kind, criteria, model; self-contained, as a .pwi) and
  the output `<name>.mlo` (JSON) is read by `mlip.read_output` into the same
  `parser.PwOutput` as a pw.x output (`engine` "mlip"; `PwOutput.problems` reports only what
  an mlip calculation can lack, `PwOutput.mlip_problems`: no tstress, JOB DONE, scf). Above
  that point nothing knows the engine;
- names as with pw.x, `scf` at V0 and `<El>` for the atoms (`workflow.Calc`); a new model needs a
  new prefix;
- **one job of one task per group** (`slurm.submit(one_task=True)`, `--array=0-0`): the model
  is loaded once and computes the whole group (`mlip.compute`, each calculation in its own try,
  each .mlo written at once and atomically); squeue, `task_state`, `task_report` and the log
  (`SUBMIT <job>_0` for every name) work as for pw.x;
- **the job script** `mlip.cluster` has only the header and the setup; XBulk adds the last
  line, `<mlip.launcher> <sys.executable> -m XBulk.mlip` (`slurm.mlip_command`): the python of
  the installation, where mace is; `launcher` (optional, free text, e.g. `srun`, `time srun`)
  goes in front of it. `mlip.main` reads XBULK_NAMES in the phase folder and removes the
  thread variables XBulk set for itself (`XBulk/__init__.py`), so that torch is not limited to
  one thread on a CPU;
- **steps**: 1-2 and the rechecks after step 3 skipped (nothing to converge: the values are
  None); at V₀ one scf (`5_check_p<n>`, `Replay.reconverge`): E_bulk; the passes end after one;
- **criteria of the relaxes = pw.x's** (`mlip.criteria`, `mlip.converged`; ASE's fmax alone
  would leave ~2 kbar with the default thresholds and `repeat_vc_relax` would fail): every
  force component ≤ forc_conv_thr (× 25.711 eV/Å per Ry/bohr), energy change of the last step
  ≤ etot_conv_thr, every stress component ≤ press_conv_thr (vc-relax `shape`: the deviatoric
  part); at most `qe.control.nstep` steps; BFGS (as pw.x) or FIRE. The loop is written step by
  step (`opt.step()`). FixSymmetry keeps the space group (spglib), as pw.x; FrechetCellFilter for
  the cell (`constant_volume` for `shape`). Pressure with pw.x's sign: P = −tr(σ_ASE)/3;
- **isolated atom** (user): ONE atom without a cell (pbc False, `Replay.mlip_atoms`): with no
  neighbour within the cutoff of the model (MACE: 6 Å, no edges in the graph) its energy is
  exactly the model's reference E0(Z), with no box to converge; a periodic box would add
  nothing for MACE and be wrong with D3 (cutoff ~50 Å). E_coh is computed with it, as the
  model gives it (a note in the results file); `isolated_atoms` not required;
- **not required**: everything of pw.x, `outdir` included (pw.x's temporary files); the
  `thresholds` and `qe.control.nstep` are read (the optimizer);
- the results file `output.mlip_text` (model, sha256 of the file, devices and versions from
  the outputs, `output.model_record`; no pseudopotentials, cutoff, k-points, magnetization);
  the log writes `mlip:<model file>` in the field of the pseudopotentials (`log.potentials`);
- `mlip.device` auto (GPU if the job has one) is separate from `mlip.backend` (ase now;
  torchsim, written 2026-12-27: below).
- The model "emt" (ASE's EMT) exists only to test the chain (the tests, a first try on a
  cluster): `tests/test_mlip.py`, `tests/test_mlip_run.py` (whole runs with the fake cluster
  running the real `mlip.compute`).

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
- Calculation names (`workflow.Calc.name`; user, 2026-12-29): pw.x prefix, folder, file names. Only
  what tells a calculation from the others of its phase folder: `ecut_<e>_k_<grid>` (sweeps,
  rechecks), `vc-relax-all_<n>`, `relax`, `V_<volume>` (E(V)), `vc-relax-shape`, `<El>_ecut_<e>`. Why:
  pw.x cuts its paths at 256 characters (lim_P2I4: 276, crash). A changed input needs a new
  prefix: the user's care, nothing is checked (user's decision).
- **Failures** (user, 2026-12-29): XBulk never changes a parameter by itself; it writes
  `<prefix>_failed.txt` (`output.failed_text`): cause, diagnosis (`diagnosis.py`: mean, sigma and drift
  of the last quarter of the scf iterations or bfgs steps; the noise of the pressure between the last
  bfgs step and the final scf), everything completed, the crystal's results if only an isolated atom
  failed. `Replay.group` waits for the rest of the group before stopping. A vc-relax that cannot go
  below `press_conv_thr` stops the run. Spin / relativity of the UPF: always noted
  (`output.relativity_lines`), never enforced.

## 4. Modules

| module | does |
|---|---|
| `config.py` | YAML → `Config` (only what is needed is checked); `MODES`, `THRESHOLDS`, `walltime_seconds` |
| `lattice.py`, `structure.py`, `kpoints.py` | cell from the lattice name, atoms (ASE), relaxed structures, k-grid symmetry |
| `qe_input.py` | the pw.x input (ASE `write_espresso_in`), `point_name` |
| `parser.py` | pw.x output → energy, pressure, cell, positions, problems |
| `mlip.py` | engine mlip: inputs (.json), the calculations with ASE (`compute`, the job's `main`), outputs (.mlo) → `PwOutput` |
| `convergence.py`, `eos.py` | the convergence rule; Birch–Murnaghan fit, shape at V₀ |
| `slurm.py` | job.sh, sbatch of arrays, squeue, scancel |
| `log.py` | the global log, also the list of active runs |
| `workflow.py` | the replay: `Replay.group / sweep / recheck / walk`, `advance` |
| `diagnosis.py` | why a calculation failed: statistics of its last iterations |
| `output.py` | the results file, `<prefix>_failed.txt` (with the cohesive energy and the cost), the note on the UPF files |
| `plots.py` | the plots of every complete sweep and fit (`<run folder>/plots/`) |
| `daemon.py` | the background process: a beat every 120 s on every active run |
| `cli.py` | `XBulk run / stop / status / plot / daemon` |

Tests: `pytest` (a fake cluster and a fake pw.x following a Birch–Murnaghan model, `tests/conftest.py`).

## 5. Known limits

- A refusal of sbatch looks like a sbatch without an answer (its error does not prove that the job
  was not taken): it is tried again every 5 minutes, not at every beat.
- `relax+scf`: the E(V) points keep the relaxed crystal coordinates; if symmetry does not fix them,
  B₀ is too large (use a vc-relax mode).
- `pseudo_dir` is written in the inputs as an absolute path of the machine that writes them: run
  XBulk on the cluster.
- ASE 3.29 writes empty `&FCP` and `&RISM` namelists (known only since QE 7.1): removed by
  `qe_input._drop_unused_namelists` (2026-12-16, user; the same in XSurf).
- Between two beats (2 min) nothing moves; the daemon lives on the login node (crontab to restart it).
- The k-grid symmetry check is stricter than needed when the atoms break the lattice symmetry (safe).

## 6. Status (2026-12-28)

- Slim rewrite of 2026-12-12 (five steps) and everything after it committed and pushed (last
  commit bd1b47d, 2026-12-28): tags and moments per atom, extensions of 3 points, cohesive energy,
  plots and cost, engine mlip (backends ase and torchsim, D3), fast daemon beats for mlip runs,
  `status` with the table of every run, `install.sh --mlip` with TORCH_INDEX.
- Run on leonardo: since 2026-12-14 Au fcc, graphite, Si (pw.x, DONE); 2026-12-28 the engine mlip:
  `limits/mlip_Au_emt`, `mlip_Au_minimal` (EMT) and `mlip_Au_mace` (MACE-MPA-0 on an A100: a 4.1665 Å,
  B0 134.7 GPa, E_coh −2.99 eV/atom with the model's E0) DONE. Launched 2026-12-28 (running):
  every input of `TESI/prove_XBulk/limits` (29 `lim_*` pw.x, the other `mlip_*`).
- leonardo for the engine mlip: python 3.11.7 at most (the backend torchsim needs 3.12: not usable
  there), GPU driver CUDA 12.2 (torch 2.14.1+cu126 through `TORCH_INDEX`), MLIP test jobs on the
  debug QOS `boost_qos_dbg` (10 min).
- Never run with a real pw.x yet (the limits will tell): tags and AFM order, extensions of 3 points,
  moments per atom; the fast beats of the daemon (code of 2026-12-28).
- To check with a real pw.x: reproduce `step_1` (a = 4.0889322 Å, ecut 100, k 16:
  E = −295.45056554 Ry, P = 19.49 kbar), "Noncollinear calculation with spin-orbit" in the output
  with `spin: noncollinear`, the cost of a vc-relax `shape` at a volume that is already relaxed.
- Next: read the limits (pw.x and mlip, each with its twin); MoS2 2H / 3R for XSurf; then the
  error-handling phase (which errors pw.x and SLURM really give, a few automatic retries).

### Open: the dependencies of the engine mlip, machine by machine (user, 2026-12-28)

What happened on leonardo (2026-12-28): python 3.11.7 at most (no torch-sim >= 0.4, which needs
3.12: backend torchsim unavailable); the GPU driver is for CUDA 12.2 ("found version 12020"), so
the torch of PyPI (2.15, CUDA 13) gave `cuda False` in a job. Fixed by hand: `install.sh` reads
`TORCH_INDEX` (torch from the index of an older CUDA, cu126 -> 2.14.1); a quick GPU job checks it.
To design later (the user's idea): install.sh (or `<X> doctor`?) finds and checks the right
dependencies by itself, or asks the user a few questions about the machine:
- python version (-> torchsim or not), GPU or not, the CUDA version of the driver. The login node
  usually has no GPU: `nvidia-smi` there says nothing; a probe job on the GPU partition does
  (`nvidia-smi --query-gpu=driver_version` and the "CUDA Version" of its header), or the user
  answers; then TORCH_INDEX is chosen from a table (driver CUDA -> the newest torch index it
  supports, with torch < 2.16 and >= 2.5 for mace);
- after the install: import mace / torch / torch_dftd (/ torch_sim), torch.version.cuda, and a
  probe job that runs `torch.cuda.is_available()` on a GPU node with the job script of the input;
- what is written down: the answers in a small file next to the venv, so that a reinstall gives
  the same choice.
Open: a probe job needs the account and partition (they are in the user's job scripts, not in
install.sh); interactive questions vs. flags; how much of this belongs in the tool (lean
principle, 2026-12-12) rather than in the README.

### Open: Hubbard U (user, 2026-12-21: on hold, to be studied first)

- Why it would help: PBE delocalizes localized d / f electrons too much (self-interaction):
  gaps and moments of NiO, MnO, FeO are wrong. Why not now: the thesis has metals (Au, Ni, Rh)
  and CH4, NH3, H2O, no localized d / f shell; the tags already give a chosen magnetic order.
- How pw.x takes it (since 7.1): the card `HUBBARD {ortho-atomic}` with lines `U Fe1-3d 4.6` (eV),
  keyed by species label, so by tag. A possible input: `hubbard: {projectors: ortho-atomic,
  U: {Fe-3d: 4.6}}`, an element valid for all its tags (`config.by_tag`).
- To decide after studying it: where U comes from (the user, literature, or linear response with
  hp.x); the same U in bulk and slab (XSurf); U or not in the isolated atom of the cohesive
  energy; metastable occupations (different states along the E(V)); noncollinear on 7.4.1 (to test).

### Additions of 2026-12-22

- **Engine mlip** (user; section 2, "Engine mlip"): `config` (engine, `mlip` section,
  `launcher`, requirements per engine), `mlip.py`, `slurm` (one task, the job line),
  `workflow`, `output.mlip_text`, `log.potentials`, template, short, example
  `examples/Au_fcc_mlip.yaml`, README section 6, `install.sh --mlip` (extra `mlip` of
  pyproject.toml). Next: the same in XSurf; a first run on leonardo (EMT, then MACE-MPA-0);
  the backend torchsim.
- **Cost in h:mm:ss** (user; `output.duration`, XBulk and XSurf): hours with 2 decimals showed
  0.00 for short calculations.

### Additions of 2026-12-28

- **Fast beats for the engine mlip and the tables of `status`** (user, 2026-12-28; XBulk and XSurf):
  `mlip_Au_emt` on leonardo took 10 minutes for 1 s of computing (5 phases x one beat of 120 s).
  ONE daemon with two rhythms (`daemon.FAST_INTERVAL` = 15 s): the child of a beat prints
  `daemon.MLIP_MARK` when some active run has engine mlip (`daemon.mlip_runs`, only the "engine"
  of each YAML), then `daemon.serve` beats again after 15 s with `daemon beat --mlip-only`, a full
  beat still every `interval`. A second daemon (the user's first idea) was not used: two
  processes could advance the same run at once and submit a group twice (the log is the only
  lock). `status` without a file prints, for every active run, the last `-n` (20) lines of its
  log, the table that `status <file>` gave for one run (`cli.run_lines`), then the warnings.

### Additions of 2026-12-27

- **Engine mlip ported to XSurf** (its PLAN.md, section 4b): the same `mlip` section, so the
  bulk of a surface computed with a model is this run with the same model.
- **Backend torchsim** (user; stage 7 of the plan of 2026-12-22): `mlip.compute_torchsim`, the
  same code in XBulk and XSurf. A backend is the code that drives the model (who loads it, how the
  structures are passed, which optimizer moves them), not the model nor the physics. torchsim
  (torch-sim 0.8): the calculations of a group grouped by kind and periodicity, each kind in ONE
  batch (`ts.static`; relaxes with torch-sim's BFGS / FIRE, `FixSymmetry` (moyopy, symprec 0.01,
  positions not refined, as ASE's), the Frechet cell filter, `cell_strain` full or
  `constant_volume` for 'shape'); after every step each structure is judged with pw.x's criteria
  (`mlip._judge`, shared with the backend ase) and taken at the step where it converges, while
  the batch goes on for the others; outputs by `mlip._result` (shared). Refused, with an error in
  the outputs: the model emt (an ASE calculator). Dispersion (user, 2026-12-27): torch-sim's
  D3(BJ) (`SumModel` of MACE and D3) fed with the tables and PBE damping parameters of torch-dftd
  and mace_mp's cutoff 40 bohr (`mlip.d3_torchsim`): the same D3 as the backend ase (0.3 μeV/atom,
  forces 4e-7 eV/Å, same stress; mlip_MoS2_2H: identical a, c, B0, E_coh with both backends). Checked on the PC
  (CPU, MACE-MPA-0, the real model): Au hcp `vc-relax+relax` gives the same a, c, V0, B0, E_coh as
  ase to 1e-9; Au(111) in XSurf the same sigma(N), N*, V*; Lennard-Jones tests of both backends in
  tests/test_mlip.py (skipped without torch-sim). Cost: "started" / "ended" of a calculation are
  those of its batch. Needs python >= 3.12 (torch-sim >= 0.4; leonardo, 2026-12-28: pip found no 0.8 for 3.11).
- **Extra `mlip`** of pyproject.toml: `torch<2.16` (mace-torch 0.3.17 pins e3nn 0.4.4, which fails
  at import with torch 2.16; tested 2026-12-22) and `torch-dftd` (the D3 of `mlip.dispersion`:
  mace_mp imports it only then; it brings pymatgen, which XBulk never uses).
- Limit tests extended: `TESI/prove_XBulk/limits` (MoS2 2H / 3R, Rh, W, Ru, MgO, NiO AFM-II by
  vectors, a lost AFM order, AFM with angles, extensions, and `mlip_*` twins of the engine mlip),
  `make_new_inputs.py`, `check_inputs.py` (every input to DONE on the fake cluster).

### Additions of 2026-12-21

- **Moments per atom and magnetic order** (user; as XSurf): `parser._site_moments` reads pw.x's report
  at the end of each scf (nspin = 2 and noncollinear); `workflow.Replay.keep` notes the state of every
  calculation of the crystal (`workflow.MagneticState`, `Result.magnetic_states`);
  `output.order_lines` lists those whose order is not the start's (`output.changed_order`: the sign of
  m_i·m_j against the start's, so a global reversal or rotation is the same order) or whose moment
  vanished while others have one (`output.VANISHED_MOMENT`). All of them, not only V0: a sweep or an
  E(V) that mixes two states is not one curve. Without the report: |total| > `output.LOST_ORDER` =
  0.5 x absolute for an antiferromagnetic start (`output.compensated_start`). In the results also
  the moments at V0 (`output.site_lines`) and the absolute magnetization of the E(V) points. A NOTE,
  never a stop: the user judges.

### Additions of 2026-12-17 (committed)

- **Plots** and **cost** (section 1), `XBulk plot`; `max_restarts` default 10 (section 1,
  Restarts; a cap of electron_maxstep / nstep across restarts was written and removed: user). Later (the user's list): the
  results of XBulk passed to XSurf directly, a comparison of runs, the error handling.

### Additions of 2026-12-16 (committed)

- **Orthorhombic box of the isolated atoms**, d × 1.05 d × 1.10 d (section 2, cohesive energy):
  calculation names `<prefix>_atom_<El>_ecut_<e>_a_12.0000_b_12.6000_c_13.2000_k_1_1_1`, so the
  atoms of older runs are computed again in the new box at the next `XBulk run`.
- **Version in the results file** (`output.code_version`, user's request): "written by: XBulk
  0.1.0, git <branch> <commit> (<date>)[, uncommitted changes]", the version that WROTE the
  file (the calculations of a long run may come from an earlier one).

- **Isolated atoms with integer occupations**, `isolated_atoms.electrons` (default conv_thr
  1e-6), `electron_maxstep` 500 for every calculation (section 2, cohesive energy).

### Additions of 2026-12-15

- **Magnetization rule and note** (section 2, end): in doubt magnetic; absolute magnetization
  of the crystal at V0 and a NOTE in the results file when it vanished.

- **Pressure tolerance relative to the volume** (section 2): `volume_percent`, B₀ of the fit;
  revised the same day: sweeps on the energy alone, probe removed, `volume_percent` optional
  (pressure criterion only at V₀).
- **conv_thr default 1e-8** (was 1e-10, user's decision, 2026-12-15): the energy error is
  quadratic in the density error, ~4 orders below 1 meV/atom; the same everywhere.
- **Isolated atom in the bulk cell at V₀ scaled to `image_distance`**, Γ, nosym, fixed moment
  (`tot_magnetization` only; section 2).
- **Restarts after max_seconds** (section 1).
- Failures of the v2 runs (2026-12-15): Au atom at 160 Ry (noncollinear, SCF stagnating at
  ~5e-7 Ry, moment 1.00 → 0.05, cut by max_seconds), C atom at 120 Ry (stagnating at ~1e-9
  against conv_thr 1e-10, 200 iterations), graphite_novdw_v2 (pressure tolerance, above).
  To check with a real pw.x: the atoms with conv_thr 1e-8 in the new box; whether
  electron_maxstep counts the iterations across an scf restart.
- **Fixed moment of the isolated atoms** (`isolated_atoms.tot_magnetization` required) and the
  **daemon that restarts itself on new code** (2026-12-15, after the v3 runs; sections 1, 2).
- **Cohesive energy** (section 2): step 6 `6_atoms`, section `isolated_atoms` required.
- **Repeated vc-relax `all`** (section 2): real case `prove_XBulk/graphite_novdw`, the vc-relax
  ended at P = 0.15 kbar in the BFGS and 2.54 kbar in the final scf (σ_zz = 5.6 kbar, c +14 %);
  that volume (40.3 Å³) became the E(V) centre, the minimum (≈ 46 Å³) fell outside, B₀ = 0.28 ±
  1.84 GPa. 1-2 repetitions are normally enough (each starts closer to the minimum). Fake pw.x:
  `Model.pulay`; tests in tests/test_workflow.py. To check with a real pw.x: graphite_novdw again.
- To check with a real pw.x: the isolated Au atom (nspin = 2 and noncollinear with spin-orbit,
  does the free moment reach ~1 from starting_magnetization 0.5? tot_magnetization with noncolin?), its cost in a 15 Å box at Γ, E_coh against experiment (3.81 eV/atom).

### Decisions

- Smearing default stays `gauss` (user's decision, 2026-12-15): the target is adsorbed systems,
  where the electronic analyses (DOS, PDOS, charges) and the energy differences bulk → slab →
  adsorbate want one smearing throughout; `mv` gains little in k-points. No change to the template.

### Not added

- Moving the E(V) centre when V₀ is outside (section 2: the user chooses the centre; the
  note in the results file stays). With the repeated vc-relax, the vc-relax modes centre on V₀ by
  construction; in `scf` / `relax+scf` the centre is the user's cell.
