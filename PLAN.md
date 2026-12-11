# XBulk — Project plan

XBulk is a Python tool that finds the equilibrium structure of a bulk crystal with
Quantum ESPRESSO (`pw.x`). It works in four steps:

1. find a good plane-wave cutoff;
2. find a good k-point grid;
3. compute the energy at several volumes and fit the Birch–Murnaghan equation of state (EOS);
4. repeat the EOS with stricter parameters, to check the result.

All DFT calculations run on a SLURM cluster.

---

## 1. Constraints (cluster)

- Scheduler: **SLURM**. No calculation may run on the login node: every `pw.x` run goes through `sbatch`.
- The Python driver runs on the login node: the commands only for short operations (writing inputs,
  calling `sbatch`/`squeue`, parsing), and one background process per user, the **daemon**, which sleeps
  between short cycles (below). No other long-lived process.
- XBulk is a command (`XBulk`, installed by `install.sh` in `~/.local/bin`; no venv to activate). Commands
  finish immediately (`cli.py`):
  - `XBulk run file.yaml [--dry-run]`: starts a run (its first phase is submitted at once), or resumes a
    stopped one (failed calculations run again, the rule is applied again); registers it and starts the
    daemon if it is not alive. `--dry-run` is an optional check (new run only: inputs and job script, no
    sbatch);
  - `XBulk status [file.yaml]`: the daemon's line, then all runs (registry `~/.xbulk/runs.json`), or one
    run in detail (table, SLURM state, last log lines);
  - `XBulk log file.yaml [-n N]`, `XBulk stop file.yaml` (cancels the jobs; `XBulk run` resumes);
  - `XBulk daemon start [--interval S] [--foreground] [--quiet] | stop | status` (`daemon.py`);
  - `XBulk check file.yaml [--new]` (`check.py`): test of a new cluster before the first run. On the login
    node: `squeue`; `sbatch --test-only` of the job script of every kind used; python starts XBulk in a
    detached process (as the daemon); a mail command (with `notify`); crontab (a NOTE). Then one small job
    (options of the scf tasks, 10 min) that tests on the node: pw.x after `setup`, run folder and scratch
    writable (report in bash, `<run>/check/report_task.txt`). Called again it shows the report; it never
    waits and never touches the run.
- **The daemon moves every run forward** (decision of 2026-12-11, replacing "the jobs move the run forward"
  of 2026-12-09 and the watchdog jobs; `daemon.py`). Each phase is one **job array** (`sbatch --array=0-N`;
  task i runs calculation i); each task only runs pw.x and writes `<name>.end` with pw.x's exit code
  (`slurm.job_script`): no python, no sbatch on the compute nodes. The daemon, one process per user on the
  login node, every `interval` s (default 120, at least 30) does one **cycle** (`daemon.cycle`): for every
  registered run not done and not stopped, `cli.resolve(<run folder>)` (the copy `input.yaml`, so
  operational changes arrive by themselves) and `orchestrator.advance(..., resume=False)`: when every task
  of the phase has ended (its marker, or squeue no longer lists it) it reads the outputs, restarts the runs
  stopped by `max_seconds` (`restart_mode='restart'`, at most `max_restarts`), applies the rule and
  submits. One squeue per cycle for all runs (`daemon.CachedRun`). A run whose lock is held is skipped
  until the next cycle; an error of one run goes to its `error.json` and does not stop the others; the
  daemon never resumes a stopped run (only `XBulk run` does).
  - **One daemon**, also with several login nodes (the home is shared): `~/.xbulk/daemon.json` (pid, host,
    beat, interval); alive = beat younger than 3 intervals + 60 s and, on this host, its process exists;
    starting is protected by a mkdir lock. SIGTERM or `~/.xbulk/daemon.stop`: it stops between two cycles,
    never in the middle of an advance. Log `~/.xbulk/daemon.log` (rotated), output `daemon.out`.
  - **Restarts**: `XBulk daemon start` is idempotent (a live daemon: exit code 0), so after a logout or a
    reboot of the login node it is restarted by `XBulk run`, by hand, or by crontab
    (`*/10 * * * * bash -lc "$HOME/.local/bin/XBulk daemon start --quiet"`: a login shell and the full
    path, cron knows neither `~/.local/bin` nor the modules). Everything is on disk, so a restarted
    daemon goes on where the old one was (below: submissions and locks left in the middle).
  - **Environment** (review of 2026-12-11): sbatch passes the environment of whoever submits to the job
    (`--export=ALL`), and the daemon may have been started by crontab, with an almost empty one (no
    `module` command, no SLURM in `PATH`). So `XBulk run` (and `XBulk daemon start` without `--quiet`)
    keeps its environment in `~/.xbulk/environment.json` (0600; without `SLURM_*` and shell variables,
    `daemon.save_environment`); the daemon is started with it and gives it to sbatch / squeue / scancel at
    every cycle (`daemon.CachedRun`): the jobs get the environment of the user's last `XBulk run`. A
    daemon without sbatch / squeue / scancel in `PATH` refuses to start, with the reason.
  - **Never dies, never two** (review of 2026-12-11): an error outside the runs (runs.json unreadable,
    the home full) is logged and the next cycle tries again; the beat is written after every run, and a
    daemon that finds another live one named in `daemon.json` stops (`daemon.TakenOver`). A transient
    SLURM error (controller unreachable) is only "try again" for 15 min (`TRANSIENT_GRACE`), then an
    error with its mail: a restart of the controller does not send one mail per run.
  - Why one daemon and on the login node (discussion of 2026-12-11): one process and one squeue per cycle
    for every run, runs picked up without starting anything; on the login node sbatch/squeue are always
    there, no time limit, no queue, no cost, and no requirement on the compute nodes. A daemon as a job on
    a serial partition would survive logouts, but needs sbatch from the compute nodes and a chain of
    resubmissions that can break silently. Ask the admins whether a light persistent process on the login
    node is allowed.
- **Failures and alerts** (2026-12-11): nobody watches the daemon, so
  - the marker holds pw.x's exit code, explained among the problems of a failed calculation
    (`orchestrator.exit_meaning`: 137 = SIGKILL, out of memory?, ...), with the SLURM state of a task that
    ended without its marker (TIMEOUT, OUT_OF_MEMORY, ...) and the last 5 lines of its SLURM log
    (`orchestrator._slurm_problems`: a module that does not load, an MPI error);
  - sbatch is tried again after 10 and 30 s on transient errors (controller busy, timeout); a refused
    option fails at once (`slurm._sbatch`);
  - a decision that cannot be made (`ValueError` / `LinAlgError` in `phases.decide`, e.g. a relaxed cell
    that left its lattice) stops the run with the reason; other exceptions are bugs;
  - results that cannot be written (matplotlib, disk) never fail the run: `state["results_error"]`, shown
    by status; `XBulk results` writes them again;
  - an advance of the daemon that fails writes `<run>/error.json` (`record_error`), shown by status as
    `PROBLEM`; the next advance that succeeds removes it;
  - **e-mails** (`notify: {email: ...}`, `Config.notify_email`): the daemon writes with the mail command of
    the login node (`mail`/`mailx`, else `sendmail`; `daemon.notify`) when a run ends ("done", with the
    result), stops (the reason), or meets an error different from the last one (one mail, not one per
    cycle). `mail-type` / `mail-user` in `cluster.sbatch` are plain sbatch options (SLURM's own mails).
- **Submission without doubles** (2026-12-11, `orchestrator._submit`, `_recover`): every submission has
  its own job name, `<prefix>_<nnn>_<phase>`. Before sbatch, `state["submitting"]` (name, calculations) is
  saved; right after it, the id. If the daemon dies in between, the next advance (or `XBulk stop`) asks
  squeue for that name (`slurm.find_job`): found → adopted; not in the queue but markers present → adopted
  as `lost<n>` and collected; neither → submitted again, once. A failed sbatch also leaves `submitting`: a
  timeout may hide a job the controller accepted.
- **SLURM states from `squeue` only** (decision of 2026-12-11, `slurm.job_states`; `sacct` needs the
  accounting database, not configured everywhere): `squeue -h -r -u <user> -o "%i|%j|%T"` (`slurm._queue`,
  shared with `find_job`), filtered by job id (not `-j`: squeue fails with "Invalid job id" for a job that
  has left the queue). A task **not listed has ended** (`is_finished(None)`): safe because sbatch returns
  only after the controller has stored the job, and a failing squeue raises `SlurmError` (never an empty
  answer), so a live task is never taken for dead.
- **Lock**: a folder `<run>/lock` made with `os.mkdir` (atomic also on GPFS/Lustre); whoever finds it waits
  (a user command up to 5 min, the daemon 10 s, then the next cycle). Abandoned (`Lock._abandoned`), and
  removed: older than 15 min, or at once if its owner ran on this host and its process is gone (the daemon
  killed in an advance, a reboot): `lock/owner` holds token, host, pid, who, when. Never two holders: an
  abandoned lock is removed under a second lock, `<run>/lock.break` (mkdir; left by a dead process after
  60 s), and only if it is still abandoned once that is held; the holder removes the lock only if its
  token is still the one in `lock/owner`.
- **Folders of the jobs** (2026-12-11, `config._job_folder`): run folder and scratch folder without spaces,
  `%`, quotes or `\`, refused when the YAML is read: `#SBATCH --output=<run folder>/jobs/...` is not quoted
  and `%` is a SLURM placeholder.
- **Registry** `~/.xbulk/runs.json`: written under a lock with a temporary file of the process
  (`orchestrator.register`): two `XBulk run` at once never lose a run.
- **Scratch**: pw.x's files of a good calculation are removed at once, those of a failed one when it runs
  again from scratch (`orchestrator._resume`), and the whole `<scratch_dir>/<prefix>` when the run is done
  (all unless `keep_tmp`).
- The state lives in `<run>/state.json` (JSON, written atomically), never only in memory, with a hash of the
  YAML: if the physics of the YAML changes, XBulk stops (new prefix needed); `cluster`, `run_dir`,
  `scratch_dir`, `max_restarts`, `keep_tmp`, `max_extra`, `verification`, `recheck`, `notify` may change
  (`config.OPERATIONAL`). Every action goes to `<run>/xbulk.log`.
- **Run folder** (decision of 2026-12-10): each run is `<run_dir>/<prefix>/` and keeps a copy of the YAML,
  `input.yaml` (`orchestrator.copy_input`: on a new run and on every `XBulk run` of the user's YAML, after
  the fingerprint check, so operational changes reach the daemon, which reads the copy); every command
  accepts the YAML, the run folder or its `input.yaml` (`cli.resolve`: relative paths of the copy start
  from the user's folder, `state.json` → `source_dir`; a moved folder is refused).
- **SLURM options** (decision of 2026-12-11; `sbatch_keys.py`, `data/sbatch_options.yaml`): every option of
  `sbatch` (man page of Slurm 26.11) can be given in `cluster.sbatch`, and is checked when the YAML is read,
  like the pw.x keys (section 5): name (typos with a hint, short forms refused), type and value (time,
  memory, node ranges, gres, lists of values, flags: `exclusive: true` → `#SBATCH --exclusive`), and 27
  relations from the man page (e.g. `mem` / `mem-per-cpu` / `mem-per-gpu` exclusive; `hint` refused with
  the options that would silently override it; `time-min ≤ time`). 22 options are reserved, each with the
  reason: those XBulk writes (`job-name`, `output`, `error`, `array`, `parsable`) and those that would break
  the jobs (`dependency`, `hold`, `wait`, `quiet`, `clusters`, ...). The relation engine (`rules.py`) is
  shared with `pw_keys.py`.
  - **Per kind of calculation**: `cluster.sbatch_by_kind` (`scf`, `relax`, `vc-relax`, `vc-relax-shape`)
    replaces single options for the jobs of one kind (e.g. more time for a vc-relax); each job array has
    one kind (`orchestrator._submit` checks it) and gets `Cluster.options(kind)`.
  - **Agreement with pw.x** (`sbatch_keys.check_launch`, per kind, only numbers written as such; rules
    read in the QE 7.4.1 source on 2026-12-11, file and message in the docstring): `-np` / `-n` = tasks of
    the job; `-ni`, `-nk`, `-nb` each between 1 and the processes of the level above and a divisor of them
    (`mp_images.f90`, `mp_pools.f90`, `mp_bands.f90`: pw.x stops); `-nt` (= `-ntg` = `-nyfft`) divides the
    processes of a band group, and with GPUs is refused (`mp_global.f90`, `__CUDA`: "No task groups for
    GPUs"); `-nd` a square and not above the processes (`la_helper.f90`, `distools.f90`: pw.x silently takes
    min(-nd, processes) rounded down to a square); `OMP_NUM_THREADS` and `PE=` = `cpus-per-task`; tasks per
    node ≥ GPUs per node (not a pw.x rule: QE only warns above 2 processes per GPU; GPUs beyond the
    processes would stay idle). Aliases exactly those of `command_line_options.f90` (`-npot` = `-ni`;
    `-pools`, `-images` are not pw.x options and are not read).
- Code is developed locally, pushed to a private git remote, and pulled on the cluster (`git pull`).

---

## 2. Physics workflow

### Sequence of calculations (decisions of 2026-12-05 and 2026-12-09; `phases.py`)

| Step | Calculation | When | Values |
|---|---|---|---|
| 1 | cutoff sweep: `scf` | always | starting structure, middle k-grid of the sweep |
| 2 | k-point sweep: `scf` | always | starting structure, converged cutoff |
| 3 | `vc-relax`, `cell_dofree = 'all'` (kind `vc-relax`) | `vc_relax` | converged cutoff and grid |
| 4 | `relax` | `relax` | in the cell of step 3 if present, else the user's |
| 5 | E(V) sweep: `vc-relax`, `cell_dofree = 'shape'` (kind `vc-relax-shape`) | `vc_relax` | one per volume |
| 5 | E(V) sweep: `scf` | otherwise | one per volume |
| – | Birch–Murnaghan fit (`eos.py`); V₀ outside the volumes → one more volume on that side | always | no pw.x run |
| 6 | verification (phase C): E(V) at cutoff + step and at k + step | `verification.enabled` (default) | same volumes |
| 7 | final `vc-relax`, `cell_dofree = 'shape'`, **at V₀** (option B) | `vc_relax` | accepted cutoff and grid |
| 7 | final `relax` at V₀ (starting structure scaled to V₀) | `relax` without `vc_relax` | accepted cutoff and grid |
| – | results: `results.json`, CSV tables, plots (PNG + PDF) | when the run ends or stops | `results.py`, `plotting.py` |

- Steps 3, 4 and 7 come **after** the k-point sweep, so they use converged parameters (a vc-relax with an
  unconverged cutoff suffers from Pulay stress, see the explanation of vc-relax).
- The result of steps 3 and 4 replaces the structure for all later steps (`structure.relaxed_structure`;
  for step 3 the cell is written again as lattice parameters by `lattice.parameters_from_vectors`).
  pw.x keeps the symmetry in a vc-relax, so the lattice type does not change.
- In every relax / vc-relax the atoms are free.
- `examples/write_test_input.py` writes the whole sequence for a YAML (the folders of a real run), using
  the starting structure where the real run would use a previous result.
- Folders are numbered among the phases present (`phases.phase_folder`), e.g. `3_eos`, `4_verify`.
- **Why the convergence can be done before the geometry is right.** What is converged is the *error* of a
  parameter, not the energy itself: E(ecut) − E(∞) and P(ecut) − P(∞), and the same for k.
  - Cutoff: the error comes from the short-wavelength part of the wavefunctions near the cores, a property
    of the pseudopotentials, which barely changes when the cell changes by a few %. The Au data of
    `step_1` show it: the pressure at one volume and a₀ from the full E(V) converge at the same cutoff
    (80 and 70 Ry, table below).
  - k-points: at fixed grid the k-spacing scales as V^(−1/3), so a 5 % volume change moves it by ~1.7 %;
    the sampling error changes little. A change of shape (c/a) changes the spacing along each axis
    differently: XBulk prints the spacings, and phase C checks the final result.
  - This holds while the geometry stays close to the starting one. Hence the safety check ("recheck",
    `phases._recheck`, section `recheck` of the YAML): right after the vc-relax of step 3, and on V₀ after
    the E(V) fit, the new geometry is compared with the cell where the sweeps were done (the "start cell");
    if the volume, or the k-spacing along some axis with the chosen grid, changes by more than 5 %, the new
    geometry becomes the start cell and everything is repeated from the cutoff sweep, as in the YAML: a new
    **pass** (the E(V) of the new pass is centred on V₀). At most `recheck.max_passes` passes (default 3),
    then the run stops. Calculations and E(V) sweeps belong to one pass (`p2_...` keys from the second);
    decisions, tables and plots use the current one.

### Phase A: computational parameters
Done at one fixed lattice: the user's initial guess (e.g. experimental).

1. **Cutoff.** Sweep `ecutwfc`, with `ecutrho = dual * ecutwfc`. Use the middle grid of the initial k-point sweep:
   the cutoff error depends little on the k-grid.
2. **K-points.** Sweep the k-grid at the chosen cutoff. `degauss` is fixed by the user.
   If the user changes it, the k-point sweep must be repeated.

Each sweep is given as a start, a step size and a number of steps (section 4). `nstep` steps give `nstep + 1` calculations.

**Convergence rule** (the same for cutoff and k-points). A point is converged if:
- at least **3 later points** have been computed, and
- that point and *all* later ones agree: (largest − smallest) energy < `energy_meV_atom` (default 1 meV/atom),
  and (largest − smallest) pressure < `pressure_kbar` (default 0.5 kbar).

Take the first point that satisfies this.

**If no point is converged:** **one** point is added to the sweep and submitted (`phases._decide_convergence`).
Repeat until the rule is satisfied. `max_extra` (default 10) stops a sweep that never converges.

Pressure is the more useful test, because the EOS minimum depends on dE/dV.

Why not compare neighbours? In the Au data (`Au_Interface/step_2`) the pressure changes by only 0.05 kbar
from k = 16 to k = 18, but at k = 18 it is still 0.59 kbar away from k = 32.
On the same data, the rule above (step +1) chooses k = 19 and stops at k = 22.
On the cutoff data it chooses 80 Ry and stops at 110 Ry.

### Phase B: equation of state
- `n_points` volumes (default 9), equally spaced from (1 − `volume_range`) to (1 + `volume_range`) times
  the starting volume V_s: the one of the vc-relax (step 3) if present, else the user's
  (`Config.volume_factors`). Parameters and k-grid fixed.
- **How each volume is made**: the three primitive vectors of the starting cell are all multiplied by
  s = (V / V_s)^(1/3). Then V scales by s³ (V = |a₁ · (a₂ × a₃)|), all lengths by s, the angles and the
  crystal coordinates do not change: the starting shape at a new volume. This is the same for every
  lattice, whatever its number of degrees of freedom; what happens to the other degrees of freedom
  depends on the calculation at each point:
  - `vc_relax: true` → `vc-relax` with `cell_dofree = 'shape'`: pw.x starts from the scaled cell
    and relaxes shape (c/a, b/a, angles) and atoms at that fixed volume. The energy is the minimum over
    all other degrees of freedom: E_min(V). Use the energy of pw.x's final scf.
  - `vc_relax: false` → `scf`: shape and atoms stay as scaled. Exact for cubic crystals
    with atoms fixed by symmetry; for the others see the limit below.
- Fit the third-order Birch–Murnaghan:

  E(V) = E₀ + (9 V₀ B₀ / 16) · { [(V₀/V)^(2/3) − 1]³ B₀′ + [(V₀/V)^(2/3) − 1]² [6 − 4 (V₀/V)^(2/3)] }

  - initial guess from a parabolic fit (`numpy.polyfit`) of E vs V
  - fit with `scipy.optimize.curve_fit`, errors from the covariance matrix
  - output: V₀, E₀, B₀ (GPa), B₀′, the lattice parameters at V₀
  - cross-check: QE's `ev.x`; and P(V) = −dE/dV of the fit against the pressure printed by pw.x at
    each point (for a shape vc-relax this holds by step 1 of the derivation below)
- Lattice parameters at V₀ (decision of 2026-12-09, "option B"):
  - scf sweep: the starting ones times (V₀ / V_s)^(1/3) (`eos.scaled_parameters`); with `relax`
    a final relax at V₀ relaxes the atoms;
  - vc-relax-shape sweep: a **final vc-relax 'shape' at V₀** gives them directly. It starts from the cell
    interpolated from the E(V) points ("A", `eos.shape_at_volume`): the shape (b/a, c/a, angles, or the
    vectors divided by V^(1/3)) is fitted with a polynomial of order 2 in V and taken at V₀, then the cell
    is scaled to exactly V₀ (interpolating a and c separately would not give exactly V₀). The interpolated
    parameters stay in `results.json` as a cross-check of the computed ones.
- If V₀ falls outside the sampled range, one more volume is added on that side (same step) and the fit
  repeated, at most `max_extra` times.
- **Why the shape must relax at each volume (non-cubic).** Write the energy as E(V, η), with η the shape
  (e.g. c/a), and η*(V) the best shape at each volume. The true bulk modulus uses E_min(V) = E(V, η*(V)):
  1. dE_min/dV = ∂E/∂V + (∂E/∂η)(dη*/dV) = ∂E/∂V, because ∂E/∂η = 0 at η*;
  2. differentiate again: d²E_min/dV² = ∂²E/∂V² + (∂²E/∂V∂η)(dη*/dV);
  3. from ∂E/∂η = 0 at every V: ∂²E/∂η∂V + (∂²E/∂η²)(dη*/dV) = 0, so dη*/dV = −(∂²E/∂V∂η)/(∂²E/∂η²);
  4. so B_relaxed = V d²E_min/dV² = B_fixed − V (∂²E/∂V∂η)² / (∂²E/∂η²) ≤ B_fixed.
  The vc-relax-shape sweep gives E_min(V), hence B_relaxed. The scf sweep gives E(V, η fixed), hence
  B_fixed, **too large** when c/a changes with pressure (e.g. Zn, Cd). For cubic crystals
  ∂²E/∂V∂η = 0 and the two are equal. The same argument holds for free atomic positions.

### Atomic positions
- Input in crystal coordinates of the primitive cell (`positions_crystal`) or Cartesian Angstrom in the axes of
  the cell (`positions_angstrom`); Angstrom are converted to crystal coordinates with the starting cell.
- `relax: true`: one `relax` (cell fixed, atoms free) after the k-points (and after the vc-relax, in its
  cell, if present; again after a raise of the verification), and one more at the structure of the minimum
  after the fit (if `vc_relax` is false).
- With `vc_relax: true` the atoms also relax in the first vc-relax and at every E(V) point.
- Otherwise the positions are the user's responsibility and keep their crystal coordinates along E(V).
- Limit (scf sweep only): if symmetry does not fix the positions (e.g. wurtzite), keeping them fixed at every
  volume makes the energies away from the relaxed geometry too high: B₀ too large, V₀ slightly shifted.
  If symmetry fixes them (fcc, bcc, hcp, diamond), there is no error.

### Phase C: verification
Phase A tests one geometry only, so the final result is tested directly:
- repeat the EOS once with the next cutoff of the sweep, and once with the next k-grid, at the same volumes;
- accept if V₀ changes by less than 0.1 % and B₀ by less than 1 % (`verification.volume_tol`, `bulk_tol`);
- **noise of the fits** (decision of 2026-12-11, `phases.compare_fits`): for V₀ and B₀, d = 100 |q₂ − q₁| / q₁
  and its standard error s = 100 √(σ₁² + σ₂²) / q₁ (σ from the covariance of `curve_fit`; the squares add
  because the two sweeps have independent noise). d < tol → ok; d ≥ tol and d > 2s → a real change, raise;
  d ≥ tol and d ≤ 2s → the change may be only noise: **stop** with a message (reduce the noise or widen the
  tolerances), instead of raising up to `max_rounds` times for nothing. The plan said "stop if 2s ≥ tol";
  restricted to d ≤ 2s, because a change well above the noise (e.g. 5 % with s = 0.2 %) is real and must be
  raised. An ok with 2s ≥ tol is accepted with a warning (`resolved: false`). Monte Carlo check of the
  errors (BM data, Gaussian noise, 9 and 15 points, 2000 pairs): |d| ≤ 2s in 93-96 % of the cases, as
  expected for a t distribution with 5 degrees of freedom, so s is a calibrated error;
- otherwise raise the parameter that failed: the E(V) at the new values becomes the main one (reused if
  already computed), and repeat, at most `verification.max_rounds` times (`phases._decide_round`);
- with `vc_relax` or `relax` (decision of 2026-12-10), a raise first repeats the vc-relax / relax with the
  raised values (from the start cell of the pass), then the E(V) and the check: a new **generation** of the
  geometry (`state["geometry"]`; calculations of the phases after the k-points and E(V) sweeps `g2_...`
  belong to one generation; the round count goes on). The relaxed structure is then always the one of the
  values in use;
- if V₀ is more than 5 % away from the volume where phase A was done, phase A is repeated at V₀ (the
  recheck above, done right after the fit, before the verification).
- **raised values are kept across passes** (decision of 2026-12-11, `phases._with_floor`): a raise stores
  `state["floor"]` (cutoff and grid); in a later pass (a recheck repeats the sweeps at the new cell) the
  convergence sweeps choose the higher of their value and the floor. Grids are compared by their place in
  the sweep `start + i·step` (a raise adds `step` to every number, so both are on it and the later one is a
  grid of the sweep, symmetry checked), not number by number: for cells given by vectors the symmetry
  condition is `N_j R_ij / N_i` integer, and a number-by-number maximum of two valid grids may not be valid.

### Why this order
A full E(V) curve for every cutoff is **not** needed. Existing Au data (`Au_Interface/step_1`):

| ecutwfc (Ry) | a₀ (bohr) | P at alat = 7.727 bohr (kbar) |
|---|---|---|
| 50 | 7.75892 | −208.87 |
| 60 | 7.75722 | −18.82 |
| 70 | 7.75666 | 16.88 |
| 80 | 7.75668 | 19.48 |
| 150 | 7.75665 | 19.44 |

a₀ stops changing at 70 Ry. The pressure at one fixed volume stops changing at 80 Ry: it is the safer test,
and it needs only one `scf` per cutoff. With 11 cutoffs, 12 k-grids and 9 volumes:
- this plan: 11 + 12 + 9 + 18 (verification) = 50 calculations
- E(V) for every cutoff: 11 × 9 + 12 + 9 = 120 calculations

Optimizing the structure first would not work either: it already needs reliable parameters.

---

## 3. Lattice input (generic structure)

The user gives **one** of two options:

**(a) Bravais lattice + only the required parameters**

| Crystal system | Lattices (name) | Required parameters |
|---|---|---|
| Cubic | `sc`, `bcc`, `fcc` | a |
| Tetragonal | `tet`, `bct` | a, c |
| Orthorhombic | `ortho`, `ortho_c` (C-centred), `ortho_bc`, `ortho_fc` | a, b, c |
| Hexagonal | `hex` | a, c |
| Rhombohedral | `rhombo` | a, alpha |
| Monoclinic | `mono`, `mono_c` (C-centred) | a, b, c, beta (unique axis b) |
| Triclinic | `tric` | a, b, c, alpha, beta, gamma |

These names are lattices, not full structures: hcp is `hex` with 2 atoms, diamond is `fcc` with 2 atoms.

Validation: exactly the required parameters, no missing ones and no extra ones; angles in degrees, lengths in Å.

**(b) Explicit primitive vectors** (`cell_vectors`, 3×3, Å).

**From parameters to vectors.** The user writes only the essential parameters; XBulk builds the vectors:
1. `ase.cell.Cell.fromcellpar` gives the conventional cell.
2. A centring matrix gives the primitive cell: `primitive = matrix @ conventional`.

| Centring | Matrix (rows are primitive vectors) |
|---|---|
| primitive (`sc`, `tet`, `ortho`, `hex`, `rhombo`, `mono`, `tric`) | identity |
| body-centred (`bcc`, `bct`, `ortho_bc`) | (−½, ½, ½), (½, −½, ½), (½, ½, −½) |
| face-centred (`fcc`, `ortho_fc`) | (0, ½, ½), (½, 0, ½), (½, ½, 0) |
| C-centred (`ortho_c`, `mono_c`) | (½, −½, 0), (½, ½, 0), (0, 0, 1) |

The `ase.lattice` classes are not used: they reject valid inputs. For example `MCL` wants alpha and b ≤ c,
`ORCF` wants a < b < c, and `TRI` restricts the angles.

**QE input.** Always `ibrav = 0` + `CELL_PARAMETERS angstrom`. There is one code path for all lattices.

**Volume.** V = |a₁ · (a₂ × a₃)|. Scaling all vectors by s scales V by s³, so s = (V_target / V_ref)^(1/3).

**Atomic positions.** Crystal coordinates of the **primitive** cell (`positions_crystal`), or Cartesian
coordinates in Å (`positions_angstrom`) in the axes of the cell: ASE puts a along x and b in the xy plane of
the conventional cell. They are converted to crystal coordinates once, with the starting cell.

**Tests:**
- volume from the vectors vs the analytic formula, for each lattice
- comparison with `ase.lattice` where its restrictions allow it
- comparison with the `crystal axes` printed by `pw.x` for the matching `ibrav` (up to orientation)

---

## 4. K-points

The user gives the first grid `[n1, n2, n3]` (one integer per reciprocal vector of the **primitive** cell), `step` and `nstep`.
Each step adds `step` to all three numbers: `start: [12, 12, 6]`, `step: 1`, `nstep: 15` gives 16 grids,
from 12 12 6 to 27 27 21. With `step: 2` the last grid is 42 42 36.

Any three integers are commensurate with the lattice. What can go wrong is **symmetry**:
equivalent axes need compatible numbers.

| Lattice | Grid |
|---|---|
| `sc`, `bcc`, `fcc`, `rhombo` | n n n |
| `tet`, `hex`, `ortho_c`, `mono_c` | n n m |
| `bct`, `ortho_bc`, `ortho_fc` | n n n (primitive axes are not the conventional ones) |
| `ortho`, `mono`, `tric` | any three numbers |

- Shift is always `0 0 0`: the grid contains Γ, which `hex` needs.
- The same grid is used for all volumes of one EOS.
- **Type check:** three positive integers; `step` is an integer ≥ 1; `nstep` is an integer ≥ 0.
- **Symmetry check**, done on the cell built by XBulk:
  1. choose the shortest possible reciprocal vectors (ASE `minkowski_reduce`) and build their metric G = B Bᵀ
     (B has the vectors as rows; G holds all lengths and angles);
  2. find all integer matrices R (elements −1, 0, 1) with R G Rᵀ = G: these are the lattice symmetries.
     Then rewrite them for the user's vectors, so skewed cells work too;
  3. for every R, all `N_j R_ij / N_i` must be integers (row i of R says where b_i goes). This means that the symmetry sends the grid to itself.
- The check runs on **every** grid: on the whole sweep at the start, and again in `qe_input.py` each time an input is written. With user-given vectors, the first grid may pass
  and a later one fail: for the C-centred vectors (3,0,0), (1.5,2,0), (0,0,5), grid 4 8 8 passes and 5 9 9 does not.
- If it fails, XBulk stops before submitting and prints the grid, the axes in conflict and a valid grid.
- It is stricter than needed when the atoms break the lattice symmetry. That is safe.
- The check cannot see a bad but symmetric choice, e.g. too few points along one axis.
  XBulk therefore prints the k-spacing along each axis (Å⁻¹).

---

## 5. Writing the QE input with ASE

essential parameters → cell → `Atoms` → `ase.io.espresso.write_espresso_in`

- ASE writes cell, species, masses, positions and k-points. `qe_input.py` is a thin layer on top.
- Settings go in an `input_data` dictionary, as in `Bulk_Code/tools/io.py`.
- **Check of the pw.x settings** against the database `XBulk/data/pw_input.yaml` (hand-maintained, part
  of the package; format and sources in its header):
  - *keys*: the 205 keys of the five namelists (QE 7.5) with type, default (when it is one fixed value),
    allowed values and range (`ge/gt/le/lt`). Each list/range says where it comes from: pw.x stops,
    INPUT_PW, or physical meaning. Where pw.x's code and INPUT_PW differ the code wins (`ppcg` refused,
    `davidson` / `rmm-diis` accepted); `disk_io` and `verbosity`, which pw.x silently replaces when unknown,
    are refused when unknown.
  - *relations* (38): `when` conditions → `then` conditions (or a forbidden combination), each with a
    message and the place in the pw.x source (`input.f90`, `read_namelists.f90`, `set_occupations.f90`, ...):
    calculation ↔ ion/cell dynamics, smearing ↔ degauss, spin ↔ magnetization keys, cutoffs, exact
    exchange, vdW, fields/gates/Berry phase, BFGS line search, and XBulk's own rule `tstress = true`.
  - `pw_keys.check_entry` (one entry: name, namelist, index, type, values, range) runs on every
    `qe_overrides` entry in `config._overrides`; `pw_keys.check_settings` (every entry + relations) runs
    in `qe_input._settings` on the complete settings of each calculation (defaults + overrides + XBulk's
    keys), so a relation broken only in, e.g., the vc-relax inputs is caught; `load_config` calls it for
    every kind through `qe_input.check_config`, so the error comes when the YAML is read.
  - Not checked: keys of the cards (ATOMIC_SPECIES, ...), written by ASE, and rules that need the atoms
    or the pseudopotentials (number of electrons, `nbnd`, ...).
- Lengths are written in Å. `ecutwfc`, `ecutrho` and `degauss` stay in Ry, as QE wants them.
- **Spin** (`spin` option, required): `none` → nothing (nspin = 1); `collinear` → `nspin = 2`;
  `noncollinear` → `noncolin = .true.` + `lspinorb = .true.`, and XBulk stops if no pseudopotential is fully
  relativistic (`relativistic="full"` / `has_so` in the UPF header). These keys cannot be set in `qe_overrides`.
- **`starting_magnetization` is always the user's choice**, one value per species, from −1 to 1. XBulk never invents one.
  Not allowed with `spin: none`; with `spin: collinear` XBulk stops if both it and `tot_magnetization` are missing;
  optional with `noncollinear`.
- **Calculation names** (`qe_input.calculation_name`): `<prefix>_ecut_<ecutwfc>_<cell>_k_<n1>_<n2>_<n3>`, plus
  `_relax` / `_vc-relax` / `_vc-relax-shape`. `<cell>` = lattice parameters at that volume (lengths 4 decimals, angles 3), or
  `V_<volume>_cell_<hash>` for `cell_vectors`. `prefix` is set in the YAML (default: the YAML file name).
  The name is the pw.x prefix and the file name. Positions, spin, pseudopotentials and `qe_overrides` are not
  in the name: changing them needs a new prefix (the YAML fingerprint checks it).
- **Pseudopotentials in the fingerprint** (decision of 2026-12-11, `config._fingerprint`,
  `config.pseudo_hashes`): the sha256 of the CONTENT of each UPF file replaces `pseudo_dir` in the
  fingerprint: moving the folder changes nothing, changing a file is refused with a message naming it
  (`orchestrator._changed_pseudos`); `state.json` and `results.json` keep file and sha256 of each.
  `dual` and `spin` are required (no default read from the UPF headers, as for the structure); the message
  of a missing one suggests the usual value (`config.default_dual`, `config.fully_relativistic`).
- **No calculation is computed twice** (decision of 2026-12-10, `phases.add_calculation`): each calculation
  has a signature, the sha1 of its pw.x input (`phases.signature`: `pw_input` with a fixed outdir, no
  restart). If one with the same signature has already ended well, its results are copied (`"reused"` = its
  key) and nothing is submitted. The name alone is not enough: a relax changes the positions, not the name.
  Cases: the k-point sweep at the middle grid (= the cutoff sweep at the chosen cutoff), the scf E(V) point
  at V × 1 (= the k-point sweep at the chosen grid), the verification points at V × 1.
- **`max_seconds` follows the time limit** (decision of 2026-12-11, `qe_input._settings`): without a
  `max_seconds` in `qe_overrides`, each kind gets `time(kind) − 900 s` (`MAX_SECONDS_MARGIN`; 2 h → 6300 s, the
  value of the user's inputs); without a time, 6300 s. A user's value is used for every kind and must be
  ≤ `time(kind) − 300 s` (`TIME_MARGIN`, `check_config`). `max_seconds` is left out of the signature: a longer
  time during a run does not prevent reuse.
- **ASE problem (checked with 3.29):** ASE silently replaces `starting_magnetization` with 0.0.
  `qe_input.py` must write the user's value into the generated text, and a test must check it.

---

## 6. Architecture

```
XBulk/
├── XBulk/
│   ├── __init__.py
│   ├── __main__.py      # python -m XBulk ... = the command XBulk
│   ├── cli.py           # the command XBulk: run, status, log, stop, advance; logging
│   ├── config.py        # load and validate the YAML input, defaults (imports cluster.py, validate.py)
│   ├── cluster.py       # the cluster and notify sections: Cluster, read_cluster, read_notify, KINDS
│   ├── validate.py      # ConfigError and the checks of single YAML values (shared by config, cluster)
│   ├── lattice.py       # parameters → primitive vectors; volume; scaling
│   ├── structure.py     # cell + species + positions → ASE Atoms; volume scaling; crystal symmetry
│   ├── kpoints.py       # symmetry check of the grids, k-spacing
│   ├── qe_input.py      # thin layer over ASE that writes the pw.x input (scf, relax, vc-relax, vc-relax-shape)
│   ├── pw_keys.py       # checks pw.x settings against data/pw_input.yaml (entries and relations)
│   ├── sbatch_keys.py   # checks sbatch options against data/sbatch_options.yaml, and against pw_command
│   ├── rules.py         # relation engine (when/then) shared by pw_keys.py and sbatch_keys.py
│   ├── data/
│   │   ├── pw_input.yaml       # pw.x database: keys, types, defaults, values, ranges, relations (QE 7.5)
│   │   └── sbatch_options.yaml # sbatch database: options, types, syntax, reserved, relations (Slurm 26.11)
│   ├── slurm.py         # job-array and check scripts; sbatch, squeue (job_states, find_job), scancel
│   ├── daemon.py        # the background process: a cycle (advance on every run) every interval; mails
│   ├── check.py         # XBulk check: test a new cluster (login node + one small job)
│   ├── orchestrator.py  # state.json, lock, inputs, submission, outputs, restarts, status, registry
│   ├── phases.py        # the phases: which calculations, what to decide (convergence, fit, verify, final)
│   ├── parser.py        # parse pw.x outputs (energy, pressure, volume, convergence, JOB DONE)
│   ├── convergence.py   # convergence rule of the sweeps (pure functions)
│   ├── eos.py           # Birch–Murnaghan fit, errors, pressure check, shape at V₀
│   ├── results.py       # results.json, CSV tables (from state.json)
│   └── plotting.py      # plots (PNG + PDF): sweeps, E(V) + fit, P check, verification; STYLE
├── tests/
│   ├── conftest.py          # fake cluster (SLURM + a fake pw.x following a Birch–Murnaghan model)
│   ├── test_references.py   # every "module.name" in comments and docstrings must exist
│   ├── test_daemon.py       # the daemon: cycles, one daemon only, start / stop, mails
│   └── data/                # real pw.x outputs used by test_parser.py (origin in its README.md)
├── examples/
│   ├── Au_fcc.yaml          # filled example: fcc gold, scf E(V)
│   ├── Au_hex.yaml          # filled example: fcc gold as a hex cell with 3 atoms, vc_relax
│   ├── write_test_input.py  # any YAML → the whole sequence of .pwi files, one folder per step,
│   │                        #   and the job script of each step (jobs/)
│   └── read_test_output.py  # any .pwo → what the parser reads (options: --help)
├── input_template.yaml  # every option explained, in four parts (physics, computation, cluster,
│                        #   qe_overrides with all defaults), empty: copy and fill in
├── input_template_short.yaml  # the same entries, one line each (a test compares the keys)
├── README.md            # for the user: install, quick start, commands, run folder
├── install.sh           # venv + "XBulk" command in ~/.local/bin (once per machine)
├── CLAUDE.md
├── PLAN.md
├── .gitignore
├── .venv/               # virtual environment (git-ignored)
└── pyproject.toml       # package description, dependencies, pytest settings
```

Libraries: numpy, scipy, pyyaml, matplotlib, ase, pytest.

Parser: regex on the text output (no ASE reader: we choose each line, and ASE does not report the
failure flags). `JOB DONE` alone is not success: pw.x prints it also after `convergence NOT achieved`.
A run is accepted only if `PwOutput.problems` is empty (JOB DONE, every scf converged, bfgs converged
for relax/vc-relax, no time limit, no pw.x error, energy and pressure present).
The XML output (`data-file-schema.xml`) is a more robust alternative to adopt later.

---

## 7. Example input

Only the uncommented part is required.

```yaml
structure:
  bravais: fcc                 # or give cell_vectors instead of bravais and a
  a: 4.08                      # Å
  positions_crystal:           # or positions_angstrom (Cartesian, Å)
    - [Au, 0.0, 0.0, 0.0]
pseudo_dir: ./pseudo
pseudos: {Au: Au.upf}
dual: 4                        # required: 4 for NC, 8 for US/PAW (suggested in the message if missing)
spin: noncollinear             # required: none | collinear | noncollinear (with spin-orbit)

convergence:
  ecutwfc: {start: 50, step: 10, nstep: 5}         # Ry: 50, 60, ..., 100
  kpoints: {start: [12, 12, 12], step: 1, nstep: 8}   # 12 12 12, 13 13 13, ..., 20 20 20

cluster:                       # leonardo GPU (values of input_template.yaml)
  sbatch: {account: AIFAC_S07_172, partition: boost_usr_prod, time: "02:00:00", nodes: 1,
           ntasks-per-node: 1, cpus-per-task: 8, gres: "gpu:1"}
  setup: [module purge, module load profile/chem-phys,
          module load quantum-espresso/7.4.1--hpcx-mpi--2.19--nvhpc--24.5-openblas]
  pw_command: "mpirun -np $SLURM_NTASKS --map-by socket:PE=$SLURM_CPUS_PER_TASK --rank-by core pw.x -nk 1"
  # sbatch_by_kind: {vc-relax: {time: "06:00:00"}}   # optional, per kind of calculation

# Optional, with defaults:
# prefix: Au                   # default: the YAML file name
# tolerances: {energy_meV_atom: 1.0, pressure_kbar: 0.5}
# relax: false                 # true: relax the atoms after the k-points (and at V0)
# vc_relax: false              # true: vc-relax 'all' after the k-points, vc-relax 'shape' at each volume
# max_extra: 10                # most points that can be added to one sweep
# run_dir: .                   # the run goes to <run_dir>/<prefix>/ (default: the YAML's folder)
# scratch_dir: $SCRATCH/XBulk  # pw.x's outdir: <scratch_dir>/<prefix>/<phase> (default if $SCRATCH exists)
# max_restarts: 5              # restarts of a run stopped by max_seconds
# keep_tmp: false              # keep pw.x's files in the scratch after a good run
# eos: {n_points: 9, volume_range: 0.05}   # ±5 %

# Optional, no default: needed if spin = collinear
# starting_magnetization: {Au: 0.1}

# Optional, passed to pw.x as they are:
# qe_overrides:
#   system: {smearing: mv, degauss: 0.02, vdw_corr: dft-d3}
```

Every option, with syntax, allowed values and what XBulk does with it: `input_template.yaml`
(filled examples: `examples/Au_fcc.yaml`, `examples/Au_hex.yaml`).

Defaults (`qe_input.DEFAULTS`, every calculation):
- `&CONTROL`: `restart_mode = 'from_scratch'`, `disk_io = 'low'`, `max_seconds` = time of the kind − 900 s (6300 s
  with 2 h, or without a time; section 5),
  `tstress` and `tprnfor` on;
- `&SYSTEM`: `occupations = 'smearing'`, `smearing = 'gauss'`, `degauss = 0.02` Ry, `vdw_corr = 'dft-d3'`,
  `dftd3_version = 4`, `dftd3_threebody = .true.`; `noncolin` + `lspinorb` with `spin: noncollinear`;
- `&ELECTRONS`: `diagonalization = 'david'`, `electron_maxstep = 200`, `mixing_mode = 'local-TF'`,
  `mixing_beta = 0.33`, `conv_thr = 1e-10`.

Added only where they are used (`qe_input.RELAX_DEFAULTS`, keyed by the pw.x calculation):
- relax and both vc-relax kinds: `nstep = 200`, `etot_conv_thr = 1e-4` Ry, `forc_conv_thr = 1e-3` Ry/bohr,
  `ion_dynamics = 'bfgs'`;
- both vc-relax kinds: `cell_dynamics = 'bfgs'`, `press_conv_thr = 0.5` kbar.

`qe_overrides` replaces any of them. Values taken from the user's hand-written inputs. Masses come from ASE.

---

## 8. Development stages

Each stage is tested before moving on. Section 9 says which stages are done. Stages 1–6 need no cluster, except the optional `pw.x` comparison in stage 3.

1. Repository, virtual environment, git, `.gitignore`, CLAUDE.md, PLAN.md
2. `config.py`: load the YAML, check required fields and lattice parameters
3. `lattice.py` + `structure.py`
4. `kpoints.py`: symmetry check on all grids, k-spacing
5. `qe_input.py`: scf, relax and vc-relax; compare with a hand-written input known to work; `starting_magnetization` test
6. `parser.py`: tested on `Au_Interface/step_1` and `step_2`; `eos.py`: tested on synthetic E(V) data with
   known parameters plus noise (the fit must recover them)
7. `slurm.py` + `orchestrator.py`: first with tiny calculations (Si or Au, low cutoff)
8. `convergence.py`: cutoff and k-point phases, one-point extension
9. Optional vc-relax / relax, E(V) sweep (scf or vc-relax-shape), fit, final relax, verification:
   cubic first, then non-cubic
10. End-to-end validation: a₀ and B₀ for Au (`fcc`) and Si (`fcc`, 2 atoms), plus a hexagonal case (e.g. Mg or Zn),
    compared with PBE literature values

---

## 9. Status (last update: 2026-12-11)

### Done (committed: 49b4ab0, 2026-12-09)
| Stage | Files | Notes |
|---|---|---|
| 1 | CLAUDE.md, PLAN.md, `.gitignore`, `pyproject.toml`, `.venv` | `pip install -e ".[dev]"` in `.venv` (ASE 3.30 installed there: tests pass) |
| 2 | `config.py` | all sections, defaults, clear error messages; `prefix`, `spin`, `vc_relax`, positions in crystal or Å; empty entries = not given; `Config.volume_factors` |
| 3 | `lattice.py`, `structure.py` | 14 lattices; volume scaling; symmetry of cell + atoms; Å → crystal; `parameters_from_vectors` and `relaxed_structure` (cell of a vc-relax → new parameters). Not compared with `pw.x` yet |
| 4 | `kpoints.py` | symmetry check, suggested grid, k-spacing |
| 5 | `qe_input.py`, `pw_keys.py`, `data/pw_input.yaml` | kinds scf, relax, vc-relax (`'all'`), vc-relax-shape (`'shape'`), atoms always free; spin settings; magnetization fix; `calculation_name`; defaults of the user's inputs (`DEFAULTS`, `RELAX_DEFAULTS`); every setting checked against the pw.x 7.5 database (name, type, values, range, relations between keys) |
| 6a | `parser.py` | energy, pressure, volume, cell, final positions (→ crystal), run health, `guess_calculation`; tested on real outputs |

### Done after the first commit (2026-12-09)
| Stage | Files | Notes |
|---|---|---|
| 7–8 | `convergence.py`, `slurm.py`, `orchestrator.py`, `cli.py`, `__main__.py`, `install.sh`; `cluster` section in `config.py` | committed (3f0c5db), on GitHub. Cutoff and k-point phases only; command `XBulk` (`run`, `status`, `log`, `stop`); jobs advance the run; restarts; log; registry. Tested on a fake cluster (`tests/conftest.py`), not yet on leonardo (postponed: login nodes in maintenance) |
| 6b | `eos.py` | committed (cf29e63). Birch–Murnaghan E(V) and P(V), fit (parabola guess + `curve_fit`, errors from the covariance), `inside`, pressure deviation from pw.x, `scaled_parameters`, `shape_at_volume` (interpolation "A"). Same result as `ase.eos`; on `Au_Interface/step_1` (100 Ry): a₀ = 7.7567 bohr, B₀ ≈ 166 GPa, B₀′ ≈ 5.8, P_fit − P_pw.x < 0.3 kbar near V₀ |
| 9 | `phases.py`, `results.py`, `plotting.py`; `verification` section in `config.py`; `XBulk results` | committed (cf29e63). vc-relax, relax, E(V) + fit + extension, verification (phase C), final vc-relax-shape / relax at V₀ (option B); results.json, CSV, plots written when the run ends or stops; `XBulk results` rewrites them (after a change of `plotting.STYLE`). Tested on the fake cluster (`tests/test_phases.py`, `test_results.py`); plots checked by eye, also on the real Au data |
| 9 (recheck) | `phases.py` (`geometry_change`, `_recheck`, passes), `recheck` section in `config.py` | committed (9f05df2). After the vc-relax and on V₀: volume or k-spacing changed > 5 % → new pass from the cutoff sweep at the new cell; status and results.json list the rechecks. Tested on the fake cluster (`tests/test_phases.py`) |

| 9 (reuse, generations, run folder) | `phases.py` (`signature`, generations), `orchestrator.py` (`input.yaml`, state v3), `cli.py` (`resolve`), `config.py` (`relax`, `vc_relax`, `OLD_KEYS`, `load_config(base, default_prefix)`); `input_template.yaml` (root, four parts), `README.md`, examples rewritten | committed (c7a140f, 2026-12-10). Identical inputs computed once; verification raise repeats vc-relax / relax; copy of the YAML in the run folder, commands accept the folder; keys renamed. Tested on the fake cluster (`test_phases.py`, `test_cli.py`) |

| SLURM options | `rules.py`, `sbatch_keys.py`, `data/sbatch_options.yaml`; `config.py` (now `cluster.py`: `read_cluster`, `Cluster.options`, `time_seconds(kind)`, `KINDS`), `qe_input.py` (`max_seconds` per kind), `slurm.py`, `orchestrator.py`; template PART 3, `Au_hex.yaml`, `write_test_input.py` (job scripts) | 2026-12-11, committed (e83378d ... a47a40b). Every sbatch option checked against the man page (Slurm 26.11), relations, agreement with pw_command; `sbatch_by_kind`; `max_seconds` from the time of each kind. Tested on the fake cluster (`test_sbatch_keys.py`, `test_rules.py`, `test_phases.py`) |

| Weak points (plan of 2026-12-11, second part) | `config.py`, new `cluster.py` + `validate.py`, `slurm.py`, `orchestrator.py`, `cli.py`, new `check.py`, `phases.py`, `sbatch_keys.py`, `results.py`; `input_template.yaml`, new `input_template_short.yaml`; tests: `conftest.py`, new `test_check.py`, new `test_references.py` | Steps 1-3 committed (af8f35d pseudopotentials: `dual` / `spin` required, UPF sha256 in the fingerprint; 1e563f4 alerts: exit codes, `error.json`, STALLED, sbatch retry; af8577e watchdog job; 425d887 `notify` section). Steps 4-8 committed (d26aa53, 2026-12-11): step 4, SLURM states from `squeue` only, `XBulk check`, CPU example in the template, lock without two holders, job folders without spaces / `%`; step 5, noise of the fits in the verification (`phases.compare_fits`); step 6, raised values kept across a recheck (`phases._with_floor`); step 7, `check_launch` from the QE 7.4.1 source, `test_references.py`, `cluster.py` + `validate.py` split from `config.py` (971 -> 698 lines); step 8, `input_template_short.yaml`. Step 9, documentation (141c9a6). Tested on the fake cluster only |

| Daemon (plan of 2026-12-11, third part) | new `daemon.py`, `orchestrator.py` (`advance(resume)`, `_submit` in two steps, `_recover`, `_results`, `_slurm_problems`, `Lock._abandoned`), `slurm.py` (job script without python, `_queue`, `find_job`, new check script), `cluster.py` (watchdog and SLURM mail removed), `config.py` (`notify_email`), `cli.py` (`XBulk daemon`), `check.py`, `phases.py`; templates; tests: new `test_daemon.py`, `conftest.py` (FakePopen, no advance in the tasks) | Step 1, the daemon (141c9a6); steps 2-7 (675e873): step 2, the distributed mechanism removed (watchdog, `XBulk advance`, python in the jobs); step 3, mails from the daemon; step 4, submission without doubles; step 5, clear stops, results that never fail the run, SLURM log among the problems, locks of dead processes freed at once; step 6, `XBulk check` for the daemon; step 7, this documentation. Then a second review (seven points,
to commit): the jobs get the environment of the last `XBulk run` (`environment.json`), the crontab line
fixed (`bash -lc` and the full path), a daemon without SLURM in `PATH` refuses to start, errors outside the
runs never kill the daemon, transient SLURM errors wait 15 min before an error mail, beat after each run
and a daemon that finds another stops, the registry under a lock, the scratch of failed calculations and
of finished runs removed. Tested on the fake cluster only, and the real detached daemon started / stopped
locally (no runs) |

- Tests: 824, all passing (`pytest`). Two parser tests read all of `Au_Interface/step_1` and `step_2`
  (skipped where that folder does not exist) and check the pressures quoted in section 2.
- Example inputs: `python examples/write_test_input.py <file.yaml>` writes the whole sequence in
  `<prefix>_inputs/<n>_<step>/<calculation name>.pwi` and the job script of each step in
  `<prefix>_inputs/jobs/<n>_<step>.sh` (git-ignored); `--ecutwfc`, `--kpoints` set the
  "converged" values, `--outdir` the folder. Results of earlier steps are replaced by the starting structure.
- Outputs: `python examples/read_test_output.py run.pwo [...] [--short] [--calculation KIND]`.
- Template: `input_template.yaml` in the root (four parts: physics, computation, cluster, qe_overrides
  with every default; empty entries, cluster section filled for leonardo; a test fills it in and loads it).
  `examples/Au_fcc.yaml`, `Au_hex.yaml` follow the same order, with short comments.
  `input_template_short.yaml`: the same entries, one line each (a test compares the keys of the two).
- The `scf` input matches the hand-written one in `Au_Interface/step_1`, apart from cell format
  (`ibrav = 0`), `prefix`, `outdir`, `pseudo_dir` and `verbosity` (QE default). Since 2026-12-09 the
  defaults are those of the user's inputs (section 7): gauss smearing, D3, local-TF mixing, spin noncollinear.

### To check with pw.x (on the cluster)
- On every new cluster: `sbatch --version` (the database is for Slurm 26.11), then `XBulk check run.yaml`
  until every line is OK (login node: squeue, `sbatch --test-only` of the job scripts, python in a
  detached process, mail command, crontab; node: pw.x, folders). Ask the admins whether a light
  persistent process (the daemon) is allowed on the login node.
- The daemon, for real: it survives the logout (log out, log in, `XBulk status`: "running", last cycle
  recent)? If not: tmux/screen, or the crontab line. Killed with `kill -9` in the middle of a run: after
  `XBulk daemon start` the run goes on (no double submission, no 15-minute wait for the lock).
- The alerts, for real: a deliberate `scancel` of a task in the middle (the daemon collects it, its
  SLURM state and log among the problems, the run stops; `XBulk run` resumes it); with `notify.email`, a
  run stopped on purpose (e.g. `max_extra: 0` and a sweep that cannot converge) must send one mail (does
  `mail` work on the login node?).
- `check_launch`, not found in the QE source (2026-12-11): which communicator limits `-nd` (pool or band
  group: the caller of `laxlib_start_drv` was not found; XBulk compares `-nd` with all the processes only),
  and how GPUs are given to the MPI processes (no device selection in `UtilXlib/mp.f90`, `mp_global.f90`,
  `environment.f90`). On a GPU node, pw.x's output says "GPU acceleration is ACTIVE" and the visible GPUs
  per rank: check it in the first run.
- **First run of XBulk on a cluster** (stages 7–8; the test cluster first, then leonardo): `./install.sh`
  with a python module (>= 3.10) and `XBulk --help` in a new shell, `XBulk check`; a tiny Au run (cutoff 30–60 Ry, k 6–12, short time): `XBulk run --dry-run`,
  then `XBulk run`, `XBulk status` until "done". Check: the daemon submits the k-point phase after the
  cutoff; a run with `max_seconds: 60` restarts from pw.x's files (`disk_io = 'low'`); the scratch is
  cleaned after good runs.
- `Au_hex_inputs/3_vc-relax`: c/a must stay √6 (it is fcc gold). Stronger: start from a wrong c/a
  (e.g. `c: 7.0`): it must go back to √6, and V/atom to the fcc value. Then check that
  `structure.relaxed_structure` on the parsed output gives a, c with c/a = √6.
- `Au_hex_inputs/4_eos` (vc-relax-shape): the volume must not change, c/a must stay √6, and E/atom
  must match the fcc scf at the same V/atom. If a point converges at once, check whether pw.x still runs
  the final scf (cost of vc-relax-shape vs scf for cubic crystals).
- With `spin: noncollinear` and a fully relativistic pseudopotential, the output must say
  "Noncollinear calculation with spin-orbit".
- Reproduce `step_1` (a = 4.0889322 Å, ecut 100, k 16): E = −295.45056554 Ry, P = 19.49 kbar,
  349 k-points, 16 Sym. Ops. This checks that `ibrav = 0` equals the old `ibrav = 2`.
- The example inputs run without errors.
- Keep one real `vc-relax` output in `tests/data`: it replaces the synthetic text in `test_parser.py`.

### Next step
On the test cluster (not leonardo, 2026-12-11): `./install.sh`, then `XBulk check run.yaml` until
every line is OK, then `XBulk run --dry-run` and a small Au run up to "done" (the daemon starts with
`XBulk run`; watch it with `XBulk status` and `~/.xbulk/daemon.log`); then the checks of the daemon and of
the alerts above.
Then, as before: the first run on leonardo, as soon as the login nodes are back (above), now up to "done": a small Au fcc
run, then `Au_hex.yaml` with `vc_relax` (c/a must stay √6). Then stage 10 (end-to-end validation
against PBE literature values).

### Known limits (to fix later)
- The pw.x database is for QE 7.5; the clusters run 7.1 or 7.4.1. Decision of 2026-12-11 (user): no
  per-version database; a key or value new in 7.5 would pass the check and be refused by pw.x (not
  verified key by key). Fix if it happens: edit `XBulk/data/pw_input.yaml`. Rules that need the atoms or the
  pseudopotentials (e.g. `nbnd`, number of electrons) are left to pw.x.
- The ranges marked "physical meaning" in the database are stricter than pw.x (e.g. `mixing_beta > 0`):
  change the database if a legitimate value is refused.
- The sbatch database is for Slurm 26.11 (man page read on 2026-12-11); leonardo may run an older one: an
  option new in 26.11 passes the check and sbatch refuses it. Fix if it happens: edit
  `XBulk/data/sbatch_options.yaml`. Options that depend on the configuration of the cluster (plugins,
  partitions, limits) are checked only in their syntax.
- `check_launch` compares only numbers written as such (`$SLURM_NTASKS` always agrees), and reads only
  mpirun / mpiexec / srun; a node range (`nodes: "1-2"`) makes the number of tasks unknown (not compared).
- `sbatch_by_kind` cannot remove an option of `cluster.sbatch` for one kind, only change its value (or
  switch a flag off).
- The daemon lives on the login node: a site that kills user processes at logout or reboots the login
  nodes stops it; nothing is lost (everything is on disk), but runs wait until it is started again
  (`XBulk run`, `XBulk daemon start`, crontab). Between two cycles (default 2 min) nothing moves.
- The jobs get the environment of the LAST `XBulk run` (environment.json): modules changed later reach
  them only with another `XBulk run` (or `XBulk daemon start` typed in a shell).
- A lock left by a process of ANOTHER login node is freed only after 15 min (its pid cannot be checked
  from here); on the same host after a reboot, too, if the pid was given to another process.
- If the daemon restarts and its first cycle cannot read a run's `input.yaml`, the address of `notify` is
  not known yet: that error mail is not sent (the error is in error.json and status).
- `pseudo_dir` is written as an absolute path of the machine that writes the input:
  inputs for the cluster must be written on the cluster.
- `shape_is_fixed` ignores the magnetization. With `noncolin` and a magnetization, pw.x uses fewer
  symmetries (16 instead of 48 for fcc Au): a magnetic cubic crystal could distort, but XBulk would use `scf`.
- ASE 3.29 writes empty `&FCP` and `&RISM` namelists: check that the QE version on the cluster accepts them.
- `parser.py` reads positions in `alat` units with the starting alat (XBulk always writes crystal).
- Without `vc_relax`, non-cubic lattices: B₀ from the fixed-shape E(V) is an upper bound of the true
  (shape-relaxed) bulk modulus (derivation in section 2, Phase B).
- `write_test_input.py` writes the final calculation at the starting structure (placeholder: the real one
  is at V₀) and only the first round of the verification.
- The fit uses the E(V) points of one sweep; the scatter of vc-relax-shape energies (stopped at
  `press_conv_thr`) shows in the residuals plot.
- Calculation names do not contain positions, spin or overrides: a new input needs a new prefix.
- Lock: a process ALIVE but stuck for more than 15 min while holding the lock is taken for dead; the next
  one takes the lock, and the stuck one, when it goes on, may write state.json at the same time (on release
  it no longer removes the other's lock).
- Verification noise (`compare_fits`): the noise of the two sweeps is taken as independent. If it is
  correlated (same volumes, the same error of the Birch–Murnaghan form) s is overestimated and the stop
  "within the noise" comes too early: then widen the tolerances.
- `squeue` only: "a task not listed has ended" assumes one SLURM cluster (no federation; `clusters` is a
  reserved option) and that sbatch returns after the controller has stored the job.
- `XBulk check` runs the node test with the options of the scf jobs only; the other kinds
  (`sbatch_by_kind`) are checked by `sbatch --test-only` on the login node, not on their nodes.
- `tests/test_references.py` checks `module.name` only: a reference without the module ("Used by _submit")
  is not checked.
- A YAML in a folder with spaces needs `run_dir` (the run folder is refused).

### Decisions taken in the discussion (also written in the sections above)
- 2026-12-11, daemon (third part, after a critical review): one background process per user on the login
  node moves every run (as the colleagues' orchestrators); the jobs only run pw.x and write their marker;
  watchdog jobs and `XBulk advance` in the jobs removed; mails sent by the daemon (done, stopped, new
  error); submission in two steps with a job name per submission; clear stops for decisions that fail,
  results that never fail a run, the SLURM log among the problems, locks of dead processes freed at once;
  `XBulk check` adapted. Not done, the user's choice: checks of the structure (distances, equilibrium:
  the user's responsibility), a change of the fit, local tests with a real pw.x.
- 2026-12-11, weak points (second part): `dual` and `spin` required, the content of the UPF files in the
  fingerprint; a watchdog job per job array (revises "no extra job" of 2026-12-09; replaced by the daemon
  the same day), exit codes of the jobs,
  mails only through `notify`, `error.json`, STALLED in status; a test cluster other than leonardo first, so
  `XBulk check`; SLURM states from `squeue`, never `sacct` (the user: squeue works better); a lock with
  `lock.break` and a token; job folders without spaces / `%` / quotes / `\`; the verification stops when a
  difference is within 2 s of the fit noise (restricted from "2 s ≥ tol": a difference well above the
  noise is raised); raised values kept across a recheck, grids compared by their place in the sweep (not
  number by number); `check_launch` from the QE 7.4.1 source; no per-version pw.x database;
  `cluster.py` + `validate.py` out of `config.py`; `test_references.py`; a short template.
- 2026-12-11, SLURM options: a database of every sbatch option (Slurm 26.11, all of them, reserved ones
  with their reason) on the model of `pw_input.yaml`, with a shared relation engine (`rules.py`); options per
  kind of calculation (`sbatch_by_kind`); checks of sbatch against pw_command (processes, pools, threads,
  GPUs), not against the limits of leonardo; no limit of tasks running together; template with every
  option, by groups; `max_seconds` = time of the kind − 900 s unless the user sets it.
- 2026-12-10: no calculation computed twice (signature = hash of the pw.x input); a raise of the verification
  repeats vc-relax / relax and E(V) (generations); each run folder keeps `input.yaml`, commands accept the
  folder; `initial_relax` / `initial_vc_relax` renamed `relax` / `vc_relax` (old names refused with a
  message); template in the root, in four parts, with a guide to relax / vc_relax and all pw.x defaults;
  dipole correction only as a note (no vacuum in a bulk crystal); README.md added.
- 2026-12-09, recheck: done after the vc-relax AND on V₀; the convergence sweeps are repeated from the
  start, as in the YAML (not from the chosen values); thresholds and pass limit in a `recheck` section.
- 2026-12-09, E(V) and results: lattice parameters at V₀ from a final vc-relax 'shape' at V₀ (option B),
  starting from the interpolated shape (A, order 2, exact volume); V₀ outside the sweep → points added on that
  side; verification (phase C) included, with tolerances in a `verification` section; plots PNG + PDF,
  written by the run when it ends or stops; `XBulk results` only to redraw them.
- 2026-12-09, running on SLURM: leonardo GPU first; the jobs advance the run (no job on the serial
  partition; revised on 2026-12-11: a watchdog job per job array, then the daemon); state in JSON; restart of pw.x after max_seconds; command `XBulk` (no venv activation),
  `XBulk status` lists every run, every action logged in `<run>/xbulk.log`.
- Order: cutoff → k-points → E(V) → verification. A full E(V) for every cutoff is not needed
  (Au data in section 2).
- Convergence: a point is converged when it and all later points agree within the tolerances, with
  at least 3 later points. If none is, one point at a time is added, at most `max_extra`.
- K-points: start grid + `step` + `nstep`. The correct test is `N_j R_ij / N_i` integer.
  An earlier version said `N_i R_ij / N_j`: that was wrong.
- Lattice names: sc, bcc, fcc, tet, bct, ortho, ortho_c, ortho_bc, ortho_fc, hex, rhombo, mono, mono_c, tric.
- Atoms move in every relax and vc-relax; in the scf sweep they keep their crystal coordinates.
- `starting_magnetization` is always set by the user; `spin` (none / collinear / noncollinear with
  spin-orbit) is an input option.
- Sequence (2026-12-05, final): cutoff → k-points → [vc-relax 'all'] → [relax] → E(V) sweep → fit →
  [final relax at V₀]. E(V) points: `vc-relax` 'shape' if `vc_relax`, else `scf`. Volumes by
  isotropic scaling of the primitive vectors. Table in section 2.
- Each calculation is named `<prefix>_ecut_..._<cell>_k_...`; identical inputs are found by their signature
  (2026-12-10), not by the name. Lengths with 4 decimals (10⁻⁴ Å): two volumes of one E(V) curve differ by far more, so names never clash.
- An empty YAML entry counts as not given (template `input_template.yaml`).
- Atoms can be given in crystal coordinates or in Å.
- Pseudopotentials and their cutoffs are the user's choice: no library (e.g. SSSP) is read.
  The user gives the cutoff sweep; `dual` is required too (2026-12-11; until then it was read from the
  UPF header when not given).
- The orchestrator is our own (`orchestrator.py` + `slurm.py`), with no external workflow tool.
- Parser: regex only; the caller says which calculation it asked for (`read_output(path, calculation)`).
- 2026-12-09: pw.x defaults taken from the user's inputs (gauss, D3 v4 + three-body, local-TF, david,
  disk_io low, max_seconds 6300; bfgs and thresholds only in relax / vc-relax); `spin` defaulted to
  noncollinear (required since 2026-12-11). pw.x settings checked against a hand-maintained database in XBulk
  (`XBulk/data/pw_input.yaml`): name, type, values, ranges, relations between keys, with the sources
  (INPUT_PW and the pw.x 7.5 code). Not generated at run time.

---

## 10. Open decisions

- Cubic crystals with `vc_relax`: the shape vc-relax at each volume is useless (symmetry fixes the
  shape); use scf there to save time?
