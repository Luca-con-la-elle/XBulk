# XBulk — user guide

XBulk finds the equilibrium structure of a bulk crystal with Quantum ESPRESSO (`pw.x`)
on a SLURM cluster. From your guess of the cell it

1. converges the plane-wave cutoff and the k-point grid,
2. relaxes atoms and/or cell if you ask for it (the **mode**),
3. computes E(V) at several volumes and fits the Birch–Murnaghan equation of state
   (V₀, E₀, B₀, B₀′),
4. computes at V₀ what the mode asks (relax / vc-relax) and checks that the convergence
   still holds there,
5. writes the lattice parameters at V₀, the fit and every convergence parameter in one file.

**What XBulk does not do**: it does not check your input. It only checks that everything
it needs is there (and that the k-point grids respect the symmetry of the lattice). A wrong
value — a dual too small for your pseudopotentials, a broken job script, a smearing pw.x
does not know — is yours to fix: pw.x or SLURM will tell you, and the log will show it.

With **`engine: mlip`** the same sequence is computed by a machine-learning interatomic
potential (a MACE foundation model) instead of pw.x: seconds per calculation, no cutoff or
k-points to converge, the model used as it is. See [section 6](#6-engine-mlip-a-machine-learning-potential).

The design and the physics behind each choice are in [PLAN.md](PLAN.md).

---

## 1. Install (once per cluster)

```bash
git clone <the XBulk repository> && cd XBulk
module load python/3.11          # any python >= 3.10 ("module avail python")
./install.sh                     # or ./install.sh /path/to/python3.11
XBulk --help                     # in a new shell, without loading anything
```

`install.sh` creates a virtual environment in `XBulk/.venv`, installs XBulk in it and links
the command `XBulk` into `~/.local/bin` (add that folder to `PATH` if the script asks).
For the engine mlip, `./install.sh --mlip` also installs mace and torch (section 6).
After a `git pull` nothing needs to be reinstalled, and the daemon restarts by itself with
the new code (section 4). Only a daemon started before this feature (2026-12-15) must be
stopped and started by hand once (`XBulk daemon stop`, `XBulk daemon start`).

## 2. Write the input

```bash
cp input_template.yaml Si.yaml     # every entry explained in full
cp input_short.yaml Si.yaml        # the same entries, one-line comments: quicker to fill
```

Every entry of [input_template.yaml](input_template.yaml) is explained in the file;
[input_short.yaml](input_short.yaml) has the same entries and defaults. Fill in:

| entry | what |
|---|---|
| `engine` | `qe` (default: pw.x, everything below) or `mlip` (section 6) |
| `structure` | `bravais` + its parameters, or `cell_vectors`; atoms in crystal or Cartesian coordinates. It is also the **centre of the E(V)** (unless a vc-relax comes first): choose it close to the equilibrium |
| `pseudo_dir`, `pseudos` | folder and one UPF file per element |
| `outdir` | where pw.x writes its big temporary files, e.g. `$SCRATCH/xbulk`: one folder per calculation, never removed by XBulk |
| `dual` | ecutrho / ecutwfc: usually 4 (norm-conserving), 8–12 (ultrasoft, PAW). The results file reminds you what the UPF files suggest |
| `spin` | `none`, `collinear`, `noncollinear` (with spin-orbit); `starting_magnetization` if needed (by element or by tag); `magnetization_angles` (noncollinear only) |
| `mode` | what is computed, see below |
| `convergence` | the two sweeps (start, step, nstep), tolerances (`energy_meV_atom`; optional `volume_percent`), `max_extra` (extensions of 3 points, default 3) |
| `eos` | number of volumes and their range around the centre |
| `isolated_atoms` | for the cohesive energy: `tot_magnetization`, the moment of each free atom (Hund's rule: Au 1, C 2), fixed in collinear, expected in noncollinear; `image_distance` (Å): the box is orthorhombic, d × 1.05 d × 1.10 d, with d this distance to the images |
| `thresholds`, `qe` | pw.x settings: already written at XBulk's defaults; change what you need |
| `max_restarts` | restarts of a calculation stopped by `max_seconds` (default 10), see section 3 |
| `cluster` | your job script, see section 3 |

Filled examples: [examples/Au_fcc.yaml](examples/Au_fcc.yaml) (mode scf),
[examples/Au_hex.yaml](examples/Au_hex.yaml) (mode vc-relax) and
[examples/Au_fcc_mlip.yaml](examples/Au_fcc_mlip.yaml) (engine mlip).

### The modes

| mode | after the sweeps | each E(V) point | at V₀ |
|---|---|---|---|
| `scf` | – | scf | only the recheck of the convergence |
| `relax+scf` | relax | scf (atoms at their relaxed crystal coordinates) | relax |
| `vc-relax` | vc-relax (cell and atoms free) | vc-relax at fixed volume (shape and atoms) | vc-relax at fixed volume |
| `vc-relax+relax` | vc-relax, then relax | vc-relax at fixed volume | vc-relax at fixed volume, then relax |

- `scf` is right when symmetry fixes shape and atoms (fcc, bcc, diamond, ...). For other
  crystals it gives a B₀ that is too large (the shape cannot follow the volume): use a vc-relax mode.
- In the vc-relax modes the cell of the first vc-relax is the centre of the E(V).
- If the final scf of that vc-relax still has |P| > `press_conv_thr` (with a large change of the
  cell, pw.x's plane waves of the starting cell leave a residual stress), XBulk runs the vc-relax
  again from its result, at most 3 times, in the same folder; then the run stops.

### The convergence, in short

- A point of a sweep is converged when at least 3 later points have been computed and the
  point and all later ones are within `energy_meV_atom` of the last, most converged point
  (|E − E_last|; the pressure, when it counts, the same way). The first converged point is
  chosen. Until there is one, the sweep is extended by 3 points with the same step, computed
  together (one job array: one wait in the queue), at most `max_extra` times (default 3).
- The pressure: a pressure error dP moves V₀ by dV/V = dP / B₀, so a tolerance on the volume
  is a tolerance on the pressure, B₀ × `volume_percent`: 1.65 kbar for Au (165 GPa) with
  0.1 %, 0.02 kbar for graphite without van der Waals (B₀ ≈ 2 GPa), below the numerical
  noise of the pressure. So the pressure is **optional**: B₀ is known only after the fit of
  the E(V), and only if you give `volume_percent` it becomes a criterion, at V₀ (the recheck
  there and the sweeps done again there). Without it, the results file still gives the
  pressure differences of the recheck at V₀ as volume errors. The sweeps before the fit use
  the energy alone, which on the real runs already brings the pressure within ~0.1 kbar.
- After every relax / vc-relax and at V₀, the chosen cutoff and grid are compared again,
  at the new geometry, with the most converged ones computed. If they no longer agree, the
  sweep is done again there, and the relax (or the E(V)) is repeated with the new value.

### The cohesive energy

At the end, every element is computed alone in a box: orthorhombic, with three different
sides d × 1.05 d × 1.10 d, d = `isolated_atoms.image_distance` Å, the distance between the atom
and its periodic images (12 Å: 12 × 12.6 × 13.2 Å, 1996 Å³, whatever the crystal). Three
different sides leave no degenerate orbitals: an open shell (the 3d of Ni) has one way to fill
its orbitals, not many equivalent ones among which the scf can wander for ever (in the fcc
cell used until 2026-12-16 the Ni atom did not converge with two vdW-DF functionals; the same
box as VASP's guide recommends for atoms). `nosym` (no symmetry imposed: an open shell such as C 2p² takes a non-spherical shape,
lower in energy, the usual reference), Γ only (an atom in a large box has no dispersion),
**integer occupations** (`occupations = 'fixed'`, no smearing: see below), same
pseudopotential, dual and `qe` settings as the crystal, at the chosen cutoff and at the most
converged one:

E_coh = (E_bulk − Σᵢ nᵢ E_atom,i) / N   (eV/atom, negative for a bound crystal)

with E_bulk the scf of the crystal at V₀. The atom is always spin-polarized (nspin = 2, or
noncollinear with spin-orbit like the crystal). You give its moment in
`isolated_atoms.tot_magnetization` (the free atom's unpaired electrons: Au 1, C 2):
- spin none / collinear: the moment is FIXED (`tot_magnetization`), the same state at every
  cutoff;
- spin noncollinear: pw.x accepts `tot_magnetization` only with nspin = 2, so the moment is
  free and your value is the expected one; the results file flags a moment more than 0.25
  Bohr magnetons away (with integer occupations it is exact: Au 1.000, C 2.000; a collapse
  to another state, as Au 1.00 → 0.05 in an old test, is flagged).

XBulk writes `starting_magnetization` = 0.5 by itself (nothing for a closed shell, moment 0).

**Why integer occupations, and the atoms' scf.** In an atom there is no Brillouin zone to
integrate, so a smearing has no physical role, and it changes the result: with the crystal's
gauss 0.02 Ry an open shell such as C 2p² stays spherical with fractional occupations (2/3 in
each 2p level), 0.15 eV above the integer, non-spherical state (Si 0.06 eV), and pw.x's
energy is E − TS instead of E (`prove_XBulk/smearing_tests`). With integer occupations a d shell
with close levels (Ni) converges more slowly and stops improving at ~1e-7 Ry, so the atoms
have their own `conv_thr` = 1e-6 Ry (an energy error below 0.1 meV,
`prove_XBulk/mixing_tests_Ni`), written in the optional section `isolated_atoms.electrons`
of the template. If an atom does not converge, add there the scf **algorithm** only
(`mixing_beta`, `mixing_mode`, `mixing_ndim`, `diagonalization`): the physics stays the same
for every element. These settings are not in the names of the atoms: to recompute them,
delete the run's `6_atoms` folder and `XBulk run` again with the same prefix.

**Antiferromagnets and ferrimagnets: tags.** In the positions an atom may be written with a
**tag** instead of its element, exactly as pw.x wants a species label: the element plus a
suffix starting with a digit, `_` or `-`, at most 3 characters (`Fe1`, `Fe2`, `Ni_`; `Co`
stays cobalt). Every tag is one pw.x species with its own `starting_magnetization` (and
`magnetization_angles` in noncollinear). Pseudopotentials and isolated atoms stay per element.
You build the magnetic cell; e.g. bcc Cr antiferromagnetic:

```yaml
structure:
  bravais: sc
  a: 2.88
  positions_crystal: [[Cr1, 0, 0, 0], [Cr2, 0.5, 0.5, 0.5]]
pseudos: {Cr: Cr.upf}
starting_magnetization: {Cr1: 0.5, Cr2: -0.5}     # {Cr: 0.5} would give both 0.5
```

The species order (index i of `starting_magnetization(i)`, `angle1(i)`) is the order in which the
tags first appear; the results file lists the species with their start. XBulk reads the **moment of every atom** from pw.x's output. The results file gives those of the crystal
at V₀, the absolute magnetization of each E(V) point, and compares EVERY calculation of the crystal
(sweeps, relaxes, E(V), rechecks) with the order of the start: a NOTE lists those where some atom
is turned against the others (every spin reversed is the same order) or lost its moment, and
which atoms. If E(V) points are in the list, the fit mixes two magnetic states: do not trust V₀ and B₀;
narrow `eos.volume_range` or change the start. Without tags (a ferromagnet) only the calculations
that lost the whole moment while others have one are listed.

**Hubbard U (DFT+U) is not supported yet**: oxides with localized d or f electrons (NiO, MnO)
come out as plain PBE gives them (PLAN.md, section 6, "Open: Hubbard U").

**The crystal's `starting_magnetization`: in doubt, start magnetic.** With every value 0 a
magnetic state can never appear (it is a constraint, not a guess); a magnetic start can lose its
moment. The results file gives the absolute magnetization of the crystal at V₀, with a NOTE
when it vanished: the system is non-magnetic with these settings, and next time a start with 0
gives the same result faster (~10× in noncollinear). Non-magnetic starts only for systems you
know are non-magnetic; always magnetic where bonds may break or radicals may form.
With a fully relativistic pseudopotential and spin none / collinear, pw.x averages away the
spin-orbit part: for heavy elements this can fail (the Au atom with nspin = 2 stopped at the
first diagonalization): use spin noncollinear with such pseudopotentials.
The results file gives the errors from the cutoff and
from the k-points, the moment pw.x found and the shortest distance to an image. The box is
not converged: change `image_distance`, delete the `6_atoms` folder of the run and run again with the same
prefix (only the atoms are recomputed).

## 3. The job script (`cluster`)

Write the whole job script, as you would for one pw.x run, after `cluster: |`:

```yaml
cluster: |
  #!/bin/bash
  #SBATCH --account=MY_ACCOUNT
  #SBATCH --partition=my_partition
  #SBATCH --time=02:00:00
  #SBATCH --nodes=1
  #SBATCH --ntasks-per-node=4
  module load quantum-espresso
  mpirun -np $SLURM_NTASKS pw.x -nk 1 -in $XBULK_NAME.pwi > $XBULK_NAME.pwo
```

- The pw.x line must read `$XBULK_NAME.pwi` and write `$XBULK_NAME.pwo`.
- Do not write `--job-name`, `--chdir` or `--array`: XBulk gives them to sbatch. Nor
  `--output` / `--error`: the log points to SLURM's default `slurm-<job>_<task>.out`.
- The same script runs every calculation of the run. XBulk submits each group of
  calculations (the points of a sweep, the E(V), a relax) as one **job array**, so the
  points of a sweep run in parallel. Before your first command it adds two lines that
  choose the calculation of the task and enter its folder.
- `#SBATCH --time` also sets pw.x's `max_seconds` (90 % of the time), so that pw.x stops
  cleanly before SLURM kills it.
- **Restarts**: a calculation that pw.x stops at `max_seconds` is submitted again by XBulk
  with the same input and `restart_mode = 'restart'` (pw.x goes on from the files in its
  outdir), up to `max_restarts` times (default 10: ~20 hours of one calculation with 2-hour
  jobs) per `XBulk run`; the log says `SUBMIT <job>_<task> restart <k>`, and each stopped
  output is kept as `<name>.part<k>.pwo`. So keep jobs short (they wait less in the queue): a
  long vc-relax is simply done in pieces. An output with "convergence NOT achieved" is NOT
  restarted (it would stagnate again): the run stops and you change mixing or `conv_thr`.
  Restarts that lead nowhere stop earlier than `max_restarts` (2026-12-30): if no job since the
  last `XBulk run` finished an scf, that scf has had at least `electron_maxstep` iterations in
  all, and the second half of them is no 10 times better than the first, the run ends as
  `FAILED no progress: ...`. An scf that improves always goes on.
- The script is written to `<run folder>/job.sh`: look at it if a job does not start.

## 4. Run

```bash
XBulk run Si.yaml                # start the run (and the daemon, if not running)
XBulk status                     # the daemon and, for every active run, the last 20 lines of its log
XBulk status -n 5                # ... the last 5 lines of each
XBulk status Si.yaml -n 40       # the last 40 lines of the log of this run only
XBulk stop Si.yaml               # scancel its jobs; XBulk run restarts it
XBulk plot Si.yaml               # the plots of what is complete so far (see section 5)
XBulk plot Si_diamond/          # the same from the run folder alone (any machine)
```

Every command ends at once. The work is done by the **daemon**, a small background
process of yours on the login node: every 2 minutes it looks at every active run, checks
the calculations of the current step (still in the queue? finished well?), and submits
the next ones. It never runs pw.x itself. While a run of the engine mlip is active
(section 6), it also looks at those runs every 15 seconds: their calculations take seconds,
so a whole run takes minutes instead of 2 minutes per step.

Each beat runs in a **child process** (`XBulk daemon beat`): the login nodes of leonardo kill
any process after 600 s of CPU time (`ulimit -t`), and a daemon that did the beats itself
(~3 s each) was killed after ~7 hours without a word (2026-12-16). The daemon now only sleeps;
a beat that fails or is killed is a note in the log (`beat failed (killed by SIGKILL)`, ...).
A daemon that dies anyway (reboot) shows as `daemon: DEAD (..., last beat ...)` in
`XBulk status`, and the next one writes in the log that the previous one ended without
stopping. `XBulk status` also warns `NOT advancing` for every run when the daemon is not
running, and lists the calculations that ended but the daemon has not read yet (the last
event of the log, `RUNNING`, is only what the daemon has seen).

After an update of XBulk (`git pull`) you do not need to restart the daemon: between two
beats it sees that its files are newer than when it started, writes `code changed: daemon
restarting` in the log and starts again with the new code (same pid).

```bash
XBulk daemon status              # running? when was its last beat?
XBulk daemon start               # does nothing if it is already running
XBulk daemon stop
```

The daemon keeps no memory of its own: everything is in the files of the calculations and
in the log. If it stops (logout, reboot of the login node), start it again and it goes on
where it was. On leonardo `crontab` and `scrontab` are disabled (2026-12-16): after a reboot of
the login node `XBulk status` says DEAD, start it again by hand. On a cluster that allows cron,
to restart it automatically, add to `crontab -e`:

```
*/10 * * * * bash -lc "$HOME/.local/bin/XBulk daemon start"
```

Ask the administrators whether a light persistent process on the login node is allowed.

**Jobs sent twice, never** (2026-12-30): before `sbatch` the log gets a line `SENDING <names>`, and
the `SUBMIT` lines when `sbatch` has answered. If it does not answer within 120 s, or the daemon is
killed in between, SLURM may have taken the job anyway: the next beats look for it (in `squeue` by
name, or in the new `slurm-<job>_<task>.out`) and write its `SUBMIT` lines. Only a job that nobody
has seen for 5 minutes is sent again. `XBulk stop` cancels such a job too, or says that it could not
find it.

### When something fails

A calculation that ends without a good output (pw.x error, not converged, killed, no
output) stops the run: the log says which one and why (`FAILED ...`). Look at its `.pwo`
and at `slurm-<job>_<task>.out` in its phase folder, fix what is needed (input, job script),
then `XBulk run Si.yaml` again: the good calculations are kept, the failed ones are
submitted again. A calculation is submitted at most 11 times in all (the
restarts after `max_seconds` do not count). A calculation that FAILED after `max_restarts`
restarts goes on from where it is at the next `XBulk run` (give more `--time` or a larger
`max_restarts`).

The run stops when the calculations of the same group still in the queue have ended, and
writes **`<prefix>_failed.txt`** (section 5). XBulk changes nothing by itself: read it, change
the input, `XBulk run` again. The FAILED line says why (2026-12-16): for an scf, which one, its best and last
accuracy against the `conv_thr` in force (and whether the relax had lowered it: `upscale`),
stagnating or still improving; for a relax, what stopped the bfgs (nstep, pw.x gave up, the
scf, max_seconds) and its last energy and gradient errors; without JOB DONE or without
output, the line of `slurm-<job>_<task>.out` that says why (time limit, memory, crash).
When pw.x never started because MPI could not start on its node (2026-12-30: an empty `.pwo`),
it says so and names the node, and `<prefix>_failed.txt` adds what you can do
(`#SBATCH --exclude=<node>`): it is not a result of the calculation. Nothing is tried again by itself.

## 5. What you get

These things besides the folders of the calculations:

- **the results**: `<run_dir>/<prefix>/<prefix>_results.txt` — the version of XBulk that wrote it
  ("written by: XBulk 0.1.0, git master <commit> (<date>)"); V₀, E₀, B₀, B₀′ with their
  errors; the magnetization of the crystal (a NOTE if it vanished); lattice parameters, primitive vectors and atoms at V₀; the cohesive energy with its
  cutoff and k-point errors, the isolated atoms and their box; the errors compared with your
  tolerances (rms of the energies of the fit; as volume errors dV/V = dP/B₀, the largest
  difference between the pressure of pw.x and the one of the fit and the pressure
  differences of the recheck at V₀, judged only if you give `volume_percent`: "ABOVE"
  means the E(V) points or the centre deserve a look); the E(V) points; cutoff, ecutrho, dual with what the UPF files suggest,
  grid and its spacings, tolerances, pw.x thresholds, passes; where the plots are; the
  **cost**: per phase and for the run, *elapsed* (first submission → last end, queue
  included), *running* (time with at least one pw.x run active: parallel runs counted once)
  and *compute* (the sum of the pw.x runs: what your allocation pays, × the GPUs or cores of
  your job script), from pw.x's own start / end stamps.
- **the failure**, if the run stops: `<run_dir>/<prefix>/<prefix>_failed.txt` instead of the results
  (removed by the next `XBulk run`): the cause; the diagnosis of each calculation that failed;
  everything completed. If only an isolated atom failed, all the results of the crystal are there
  (and E_coh, if the atoms at the chosen cutoff are good). The diagnosis takes the **last quarter**
  of the iterations of the scf (or of the bfgs steps of a relax), for the energy and for the pressure
  of a vc-relax: the *mean*; *sigma*, the standard deviation; the *drift*, mean of the second half
  of that window minus mean of the first half. A drift smaller than sigma: the value swings around
  a fixed mean (a noise floor, more iterations do not help); larger: the mean itself is still
  moving. For a vc-relax whose final scf stays above `press_conv_thr` it compares the last bfgs step
  with the final scf (the same cell computed twice): the noise of the pressure.
- **spin and pseudopotentials**, always, in both files: nr or sr go with spin `none` / `collinear`,
  fr with `noncollinear`; a NOTE if yours do not (XBulk only says it).
- **the plots**: `<run_dir>/<prefix>/plots/<prefix>_<phase>_<what>.pdf`, one per sweep and
  per quantity, named after what it shows: `dE_vs_ecut`, `dP_vs_ecut`, `dE_vs_k`, `dP_vs_k`
  (|E − E(last)| and |P − P(last)| against the parameter, as the notebooks; for the k-points N on
  the axis and the form of the grids in its label, e.g. N×N×N or N×N×(N−8); the chosen point larger, in
  red, and the band of `energy_meV_atom` behind it; also the sweeps done again after a
  lost recheck, e.g. `5_check_p1`) and `E_vs_V`, `P_vs_V` (the computed points and
  the Birch–Murnaghan fit; E₀, V₀, B₀, B₀′ and the lattice parameters at V₀ in the legend). The
  style of the notebooks `Au_Interface/Au_111.ipynb` and `SLAB_Au_111.ipynb`: matplotlib's
  default look, points and curve in one colour, a grid, references in gold, a legend only for
  what is not the curve itself, absolute quantities, energy and pressure in separate files; the title says the material and
  its lattice ("Au fcc"), from the input. Made at the end of the run, and at any time by `XBulk plot
  file.yaml`, which reads only the files (nothing submitted or logged) and draws only the
  sweeps and fits whose calculations are ALL done: never a plot with points missing. `plot` works on any machine: it rebuilds the state of the run from its files alone, as the
  daemon does but without squeue, the log or the UPF files, and it takes the YAML **or the run
  folder**: `XBulk run` keeps a copy of the input in it (`<prefix>.yaml`), so a run folder copied
  to your PC is enough (`XBulk plot Si_diamond/`).
- **the log**: `~/.xbulk/xbulk.log`, one file for all runs, one line per event:

  ```
  2026-12-12 10:00:00 | Au | Au | Au.upf | 1_ecut | ecut_50_k_6_6_6 | SUBMIT 1000_0
  time                | run| elements | pseudopotentials | phase | calculation | event
  ```

  Events: `RUN START`, `SUBMIT <job>_<task>`, `RUNNING`, `OK`, `FAILED <why>`, `DONE`,
  `STOP`, `ERROR <why>` (a run the daemon cannot read), and the daemon's own messages.
- **the log of the run**: `<run_dir>/<prefix>/<prefix>.log`, the same lines as the global log
  but only those of this run, next to its calculations (the daemon's messages and the `ERROR`
  of a YAML that cannot be read are only in the global log). It is there for you: XBulk reads
  only the global one, so deleting it changes nothing.

The run folder `<run_dir>/<prefix>/`:

```
job.sh                      the job script
<prefix>.yaml               the input as used (copied by XBulk run; read by XBulk plot)
plots/                      the plots
1_ecut/  2_kpoints/         the convergence sweeps
3_relax_p1/  3_check_p1/    relax / vc-relax and the recheck after it (p2, ...: again)
4_eos_p1/                   the E(V) points
5_v0_p1/  5_check_p1/       the calculations at V0 and the recheck there
6_atoms/                    the isolated atoms (cohesive energy)
<phase>/<name>/<name>.pwi, <name>.pwo     one folder per calculation
<phase>/slurm-<job>_<task>.out            SLURM's output of each task
<prefix>_results.txt        or <prefix>_failed.txt
<prefix>.log                the log of this run
```

pw.x's own files (its `outdir`) are not in the run folder but in
`<outdir>/<prefix>/<phase>/<name>/`, one folder per calculation. XBulk never removes them:
put `outdir` on a filesystem that cleans itself (`$SCRATCH`), or remove them yourself.

The name of a calculation (its folder, its files, pw.x's `prefix`) says only what tells it from the
others of its phase: `ecut_70_k_8_8_8` (sweeps, rechecks), `vc-relax-all_1` (`_2`: repeated),
`relax`, `V_16.9793` (E(V) point, Å³ per cell), `vc-relax-shape`, `Au_ecut_70` (isolated atom). Short
because pw.x cuts its paths at 256 characters: keep `outdir` and `prefix` short too.
**Use a new `prefix` for a new or changed input**: a good calculation with the same name is kept
as it is, and XBulk does not check that its input was the same.

## 6. Engine mlip: a machine-learning potential

With `engine: mlip` XBulk runs the same sequence, but every energy, force and stress comes
from a **machine-learning interatomic potential** (a MACE foundation model, through ASE)
instead of pw.x. A calculation takes seconds instead of hours. You still type only
`XBulk run file.yaml`; the daemon, the log, `status`, `plot` and the results file work as
with pw.x.

**The physics is the model's.** A foundation model is trained on DFT data (MACE-MPA-0: PBE /
PBE+U of VASP, from the Materials Project and Alexandria): its lattice parameters, B₀ and
energies are those of its training, not of your pseudopotentials. XBulk uses the model **as it
is**: it does not correct it (a B₀ too soft, a wrong minimum: that is the result). Compare
with a pw.x run before trusting it for a material.

### Install and model

```bash
./install.sh --mlip              # also mace-torch (with torch and CUDA: several GB; torch < 2.16,
                                 # mace-torch 0.3.17 fails with 2.16), torch-dftd (the D3 of
                                 # mlip.dispersion) and spglib
# a GPU driver older than the CUDA of PyPI's torch ("driver ... too old", cuda False):
# take torch from the index of its CUDA, e.g. leonardo (driver CUDA 12.2):
TORCH_INDEX=https://download.pytorch.org/whl/cu126 ./install.sh --mlip python3.11
mkdir -p ~/models && cd ~/models # then download the model file ON A LOGIN NODE:
                                 # the compute nodes have no internet
wget https://github.com/ACEsuit/mace-foundations/releases/download/mace_mpa_0/mace-mpa-0-medium.model
```

The model files are in the releases of
[github.com/ACEsuit/mace-foundations](https://github.com/ACEsuit/mace-foundations), e.g.
`mace-mpa-0-medium.model`: download it into `~/models` and give its path in `mlip.model`.
XSurf has the same engine (its README, section 6): the bulk of a surface computed with a
model must be the XBulk run of the same model.

### The input

```yaml
engine: mlip
prefix: Au_mlip                  # a new prefix (a new engine or model: new names)
structure: {...}                 # as for pw.x
mode: vc-relax                   # any of the four modes
mlip:
  model: $HOME/models/mace-mpa-0-medium.model
  cluster: |                     # the job script WITHOUT the command (below)
    #!/bin/bash
    #SBATCH --account=MY_ACCOUNT
    #SBATCH --partition=boost_usr_prod
    #SBATCH --time=00:30:00
    #SBATCH --nodes=1
    #SBATCH --ntasks-per-node=1
    #SBATCH --cpus-per-task=8
    #SBATCH --gres=gpu:1
    export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
```

- **Needed**: `structure`, `mode`, `mlip` (with `model` and `cluster`). Also read: `prefix`,
  `eos`, `run_dir`, `thresholds.relax` and `vc_relax` (the criteria of the relaxes, below),
  `qe.control.nstep` (their most steps), `convergence.energy_meV_atom` and `volume_percent`
  (only to judge the fit).
- **Ignored**: the entries of pw.x (`pseudo_dir`, `pseudos`, `dual`, `spin`, magnetization,
  the sweeps, `isolated_atoms`, `outdir`, `max_restarts`, `cluster`, the rest of `qe`). They may
  stay in the file: the same input works with both engines, changing `engine`.
- The other entries of `mlip` (template): `dtype` (`float64`, default), `backend` (`ase`,
  default; `torchsim`: every calculation of a group in one batch on the GPU, the same results,
  `dispersion` included, not with `emt`, python >= 3.12), `device` (`auto`: the GPU if the job has one),
  `dispersion` (`false`; `true` adds D3(BJ): a choice of the physics, as vdW with pw.x),
  `optimizer` (`bfgs`, as pw.x, or `fire`), `launcher` (text in front of the command, e.g.
  `srun` or `time srun`).

### The job script (`mlip.cluster`)

Only the `#SBATCH` lines and what must be set before (`module load`, `export`): **XBulk adds
the command** as the last line, `<launcher> <python of XBulk> -m XBulk.mlip` (the python of
the installation, where mace is). Every group of calculations (the E(V) points, a relax) is
**one job of one task**: the model is loaded once and computes all of them one after the
other; its output (one line per calculation) is `<phase>/slurm-<job>_0.out`. Short jobs
(30 min) are plenty. As for pw.x: no `--job-name`, `--chdir`, `--array`, `--output`, `--error`.

### What changes in the run

| | pw.x | engine mlip |
|---|---|---|
| 1-2 sweeps of cutoff and k-points | yes | none: nothing to converge |
| 3 relax / vc-relax, recheck | yes | the relaxes; no recheck |
| 4 E(V), Birch–Murnaghan fit | yes | the same |
| 5 at V₀, recheck | the mode's calculations, 3 scf | the mode's calculations, 1 scf (E_bulk) |
| 6 isolated atoms | a box, the free atom by pw.x | ONE atom without a cell |
| files of a calculation | `<name>.pwi`, `<name>.pwo` | `<name>.json`, `<name>.mlo` |
| names | `ecut_70_k_8_8_8`, `Au_ecut_70` | `scf`, `Au` (the others are the same) |

- **Relaxes**: the same criteria as pw.x, from your `thresholds`: every force component
  below `forc_conv_thr`, the energy change of the last step below `etot_conv_thr`, and for a
  vc-relax every stress component below `press_conv_thr` (vc-relax `shape`: the part without
  the pressure). The symmetry is kept during the relax, as pw.x does.
- **Isolated atom**: one atom with no neighbour within the cutoff of the model has exactly the
  model's reference energy E0 of its element (no box to converge). E_coh is computed with
  it, as the model gives it: the results file says so.
- **No magnetism**: the models do not know the spin; `spin`, starting magnetization and the
  moments are not used (tags stay in the names of the atoms).
- **Results file**: the model (path, sha256 of the file, devices, versions) and its settings,
  the equilibrium, E_coh, the quality of the fit, the E(V) points, the criteria and the cost.
  No pseudopotentials, cutoff, k-points or magnetization. The log shows `mlip:<model file>`
  where pw.x runs show the pseudopotentials.
- **Failures**: an element the model does not know, a relax that does not converge in
  `qe.control.nstep` steps: FAILED with the reason, as for pw.x. No restarts (no calculation
  is long).
