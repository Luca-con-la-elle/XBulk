# XBulk

Equilibrium structure of a bulk crystal with Quantum ESPRESSO (`pw.x`) on a SLURM
cluster. Starting from a guess of the cell, XBulk

1. converges the plane-wave cutoff and the k-point grid,
2. optionally relaxes the cell (`vc_relax`) and the atoms (`relax`),
3. computes E(V) at several volumes and fits the Birch–Murnaghan equation of state
   (V₀, E₀, B₀, B₀′),
4. checks the result with a stricter cutoff and grid,
5. gives the lattice parameters at V₀ (with a last relaxation at V₀ if requested).

Every calculation runs in SLURM jobs, which only run pw.x. A small background
process of yours on the login node, the XBulk **daemon**, looks at every run every
2 minutes and moves it forward (collects the results, decides, submits the next
calculations). Nothing heavy runs on the login node and no command waits.
The design and the physics behind each choice are in [PLAN.md](PLAN.md).

## Install (once per machine)

```bash
./install.sh [python]        # venv in .venv, then the command XBulk in ~/.local/bin
XBulk --help
```

## Quick start

```bash
cp input_template.yaml Si.yaml      # fill in PART 1 (physics) and PART 2 (computation)
                                    # (or input_template_short.yaml: one line per entry)
python examples/write_test_input.py Si.yaml   # optional: every pw.x input and job script, no SLURM
XBulk check Si.yaml                 # on a new cluster: tests on the login node + a small job;
XBulk check Si.yaml                 #   again, later: its report (every line must be OK)
XBulk run Si.yaml --dry-run         # optional: inputs and job script of the first phase
XBulk run Si.yaml                   # start (or resume) the run; starts the daemon if needed
XBulk status                        # all runs, one line each
XBulk status Si.yaml                # this run in detail
```

[input_template_short.yaml](input_template_short.yaml) has every entry with one line
(units, allowed values, default); [input_template.yaml](input_template.yaml) explains every option: meaning, units,
allowed values, default, and what XBulk does with it. Every `sbatch` option can be
given in the `cluster` section, also per kind of calculation (`sbatch_by_kind`, e.g.
more time for a vc-relax); XBulk checks them, and their agreement with
`pw_command`, when it reads the YAML. Filled examples:
[examples/Au_fcc.yaml](examples/Au_fcc.yaml) (cubic, scf E(V)) and
[examples/Au_hex.yaml](examples/Au_hex.yaml) (fcc gold in a hex cell, `vc_relax`).

## Commands

| Command | What it does |
|---|---|
| `XBulk run file.yaml [--dry-run]` | start a run, or resume a stopped one (failed calculations run again) |
| `XBulk status [file.yaml]` | all registered runs, or one run in detail (table, SLURM state, last log lines) |
| `XBulk log file.yaml [-n N]` | the log of the run |
| `XBulk stop file.yaml` | cancel the jobs of the run (`XBulk run` resumes) |
| `XBulk check file.yaml [--new]` | on a new cluster, before the first run: tests sbatch, squeue, python, mail on the login node, and pw.x and the folders in a small job; again: shows its report |
| `XBulk daemon start \| stop \| status` | the background process that moves every run (`--interval S`, `--foreground`, `--quiet`); `XBulk run` starts it |
| `XBulk results file.yaml` | write results.json, tables and plots again (e.g. after changing `plotting.STYLE`) |

Every command also accepts the run folder instead of the YAML.
`python -m XBulk ...` is the same command.

## The run folder

Each run has its own folder, `<run_dir>/<prefix>/` (by default next to the YAML,
named after it):

```
<prefix>/
├── input.yaml      copy of your YAML (refreshed by every "XBulk run file.yaml"); the jobs read it
├── state.json      what has been computed and decided: the memory of the run
├── xbulk.log       what every command and job did
├── 1_cutoff/       <name>.pwi, <name>.pwo of each calculation, one folder per phase
├── 2_kpoints/ ...
├── jobs/           job scripts and SLURM logs
├── results/        results.json, CSV tables, plots (PNG and PDF)
├── error.json      only while the daemon cannot move the run on (shown by status)
├── check/          scripts and reports of "XBulk check"
└── lock/           only while an XBulk command or job works on the run
```

The run folder and the scratch folder must not contain spaces, `%`, quotes or `\`
(SLURM reads them in the `#SBATCH` lines without quoting): XBulk refuses them when it
reads the YAML. If your YAML is in such a folder, set `run_dir`.

pw.x's own files go to `$SCRATCH/XBulk/<prefix>/` on the cluster and are deleted
after each good run (`keep_tmp`). Changing the physics of the YAML of a started run
is refused: use a new `prefix`. The cluster settings may change.

## The sequence

```
cutoff -> k-points -> [vc-relax] -> [relax] -> E(V) + fit -> [verification] -> [final at V0] -> done
```

- A calculation whose pw.x input is identical to one already done is not run again.
- If V₀ falls outside the sampled volumes, volumes are added on that side.
- If the verification raises the cutoff or the grid, the relaxations and the E(V)
  are repeated with the raised values.
- The verification compares V₀ and B₀ with their fit errors: a difference within twice
  the noise of the fits stops the run with a message (reduce the noise or widen the
  tolerances) instead of raising the cutoff for nothing.
- If the cell moves by more than 5 % from the one where the cutoff and k-points were
  converged, everything is repeated at the new cell (`recheck`); a cutoff or grid
  raised by the verification before is kept as the least value.

## The daemon

One process per user, on the login node: `~/.xbulk/daemon.json` says where it runs,
`~/.xbulk/daemon.log` what it did. `XBulk status` shows it on its first line.
`XBulk run` starts it; if the login node kills it (logout, reboot), start it again
with `XBulk daemon start` (nothing is lost: everything is on disk), or let crontab
do it:

```
*/10 * * * * bash -lc "$HOME/.local/bin/XBulk daemon start --quiet"
```

(a login shell and the full path: cron knows neither `~/.local/bin` nor your
modules; ask the admins of the cluster whether a light background process is
allowed on the login node).

The jobs the daemon submits get the environment of your last `XBulk run` (kept in
`~/.xbulk/environment.json`, readable by you only): load your modules before
`XBulk run`, as you would before `sbatch`. A daemon whose `PATH` has no `sbatch`
refuses to start and says why. When the scheduler cannot be reached for a moment,
the daemon only tries again; it reports an error after 15 minutes.

## When something goes wrong

- With your address in the `notify` section the daemon writes to you (with the
  `mail` command of the login node) when a run ends, stops, or meets an error.
- `XBulk status file.yaml` says why: `STOPPED` (the reason; for a failed
  calculation also its SLURM state and the last lines of its SLURM log), `PROBLEM`
  (the daemon cannot move the run on: the error, retried at every cycle).
- `XBulk run file.yaml` fixes the cause where it can and moves the run forward
  again (failed calculations run again).
- If the daemon is killed in the middle of its work, nothing is submitted twice:
  every submission has its own job name, and the next cycle finds it in the queue.

XBulk asks SLURM about its jobs with `squeue` only (`sacct` is not needed).

## Development

```bash
pytest                                          # from this folder (also checks that every
                                                #   "module.name" in comments and docstrings exists)
python examples/read_test_output.py run.pwo     # what the parser reads from an output
```

The pw.x settings and the sbatch options are checked against hand-maintained
databases, [XBulk/data/pw_input.yaml](XBulk/data/pw_input.yaml) and
[XBulk/data/sbatch_options.yaml](XBulk/data/sbatch_options.yaml) (format in their headers).
Working notes for development with Claude Code: [CLAUDE.md](CLAUDE.md).
