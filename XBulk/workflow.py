"""The sequence of the calculations of a run, REPLAYED from the files at every
beat of the daemon (decision of 2026-12-12: no state file).

advance(config, log, states) starts from the beginning every time and walks
the sequence: each step asks for a group of calculations (Replay.group); a
group whose outputs are all there and good gives its results, and the walk
goes on, computing the next group from them; a group with calculations still
missing submits them (one job array, slurm.submit) and the walk stops there
until the next beat. The same files always give the same walk, so a daemon
that restarts goes on by itself.

The sequence (PLAN.md; config.MODES says which calculations each mode uses):
  1. cutoff sweep, scf at the input cell, middle grid of the k-point sweep   1_ecut
     + the probe of B: two scf at V (1 -+ 1 %), largest initial cutoff
  2. k-point sweep, scf at the chosen cutoff                                2_kpoints
     (each sweep: convergence.converged_index; a point added with the same
     step while no point has 3 converged ones after it, at most max_extra)
  3. after the sweeps (mode): vc-relax 'all' and/or relax, in order       3_relax_p<n>
     (the vc-relax 'all' repeated from its result while its final scf has
     |P| > press_conv_thr, at most MAX_VC_REPEATS times: Replay.repeat_vc_relax)
     then the recheck at the new geometry                                   3_check_p<n>
     (lost -> new sweeps from the chosen values there, then 3 again)
  4. E(V): one calculation per volume, the centre cell scaled isotropically 4_eos_p<n>
     Birch-Murnaghan fit (eos.fit_eos) -> V0
  5. at V0 (mode): vc-relax 'shape' and/or relax                            5_v0_p<n>
     then the recheck at V0                                                 5_check_p<n>
     (lost -> new sweeps from the chosen values, then 4 again, same volumes)
  6. isolated atoms: one scf per element, alone in a box, at the chosen     6_atoms
     cutoff and at the most converged one -> cohesive energy (Result.cohesive)
  -> Result, written by output.write in <run folder>/<prefix>_results.txt

The recheck (Replay.recheck): at the new geometry, scf at (E*, K*) compared
with (Emax, K*) and with (E*, Kmax), where E*, K* are the chosen values and
Emax, Kmax the most converged points computed (the last of each sweep). A
difference above energy_meV_atom or the pressure tolerance (Replay.pressure_tol,
from volume_percent and the measured B) = convergence lost; the
sweep(s) of the lost parameter are done again at that geometry, in the same
folder, starting from the chosen value. At most MAX_PASSES passes of 3 and of
4-5, so that a run never submits jobs for ever.

Each calculation lives in <run folder>/<phase>/<name>/ (<name>.pwi, <name>.pwo);
its pw.x outdir is <outdir>/<prefix>/<phase>/<name>/ (Replay.outdir: the user's
outdir, e.g. on $SCRATCH), created at submission and NEVER removed by XBulk
(decision of 2026-12-14: the scratch filesystem cleans itself, and the files
stay there for the user, e.g. for a later calculation from a .save folder);
<name> is qe_input.calculation_name. Every event goes to the global log (log.Log)
and to the run's own <run folder>/<prefix>.log (log.run_log_path).
Used by daemon.beat.
"""

import subprocess
from collections import Counter
from dataclasses import dataclass, replace

import numpy as np

from . import output, slurm
from .config import MODES
from .convergence import PROBE, converged_index, next_step, pressure_tolerance, probe_modulus
from .eos import EosError, fit_eos, pressure_deviation, shape_at_volume
from .lattice import volume as cell_volume
from .parser import read_output
from .qe_input import calculation_name, pw_input
from .structure import build_atoms, isolated_atom, relaxed_structure

# Most passes of the relax (3) and of the E(V) + V0 (4-5) before the run stops.
MAX_PASSES = 3

# Most repetitions of a vc-relax 'all' whose final scf is above press_conv_thr
# (Replay.repeat_vc_relax). 1-2 are normally enough: each starts closer to the
# minimum; still above after 3 = the cause is another one, the run stops.
MAX_VC_REPEATS = 3


class Wait(Exception):
    """Some calculation of the current group is not done: stop the walk here."""


class Failed(Exception):
    """The run cannot go on: a calculation failed, a sweep did not converge,
    the fit failed. The message goes to the log ("FAILED <why>")."""


@dataclass(frozen=True)
class Calc:
    """One calculation: kind (qe_input.CALCULATIONS), cutoff (Ry), grid, structure;
    atom = the element of an isolated atom (step 6), None for the crystal."""
    kind: str
    ecut: float
    kpoints: tuple
    structure: object              # config.Structure
    atom: str | None = None


@dataclass(frozen=True)
class Result:
    """What the run found. Made by Replay.walk; written by output.write."""
    ecut: float                    # chosen cutoff, Ry
    kpoints: tuple                 # chosen grid
    ecut_max: float                # most converged cutoff computed
    kpoints_max: tuple             # most converged grid computed
    fit: object                    # eos.EosFit, per cell
    n_atoms: int
    volumes: tuple                 # E(V) points, Angstrom^3 per cell
    energies: tuple                # eV per cell
    pressures: tuple               # kbar
    deviation: tuple               # pw.x pressure - fit pressure, kbar (eos.pressure_deviation)
    structure: object              # config.Structure at V0 (after the calculations at V0)
    relax_passes: int              # passes of step 3 (0: the mode has no relax)
    eos_passes: int                # passes of steps 4-5
    probe_modulus: float           # GPa, B of the probe (Replay.sweep), before the fit
    bulk_energies: tuple           # eV per cell, scf at `structure` (the last recheck):
                                   # (ecut, kpoints), (ecut_max, kpoints), (ecut, kpoints_max)
    atom_energies: dict            # element -> (eV at ecut, eV at ecut_max), isolated atom
    atom_magnetizations: dict      # element -> total magnetization found by pw.x (Bohr mag.)

    @property
    def composition(self):
        """element -> number of atoms in the cell (of `structure`)."""
        return dict(Counter(symbol for symbol, _ in self.structure.positions))

    def cohesive_energy(self, bulk, column=0):
        """(E_bulk - sum_i n_i E_atom,i) / N in eV/atom, N = atoms in the cell,
        n_i = atoms of element i. bulk: eV per cell; column: 0 = the atoms at
        the chosen cutoff, 1 = at the most converged one (atom_energies).
        Negative for a bound crystal (the user's definition, 2026-12-15)."""
        atoms = sum(n * self.atom_energies[e][column] for e, n in self.composition.items())
        return (bulk - atoms) / sum(self.composition.values())

    @property
    def cohesive(self):
        """The cohesive energy and its convergence errors, eV/atom:
        (E_coh, cutoff error, k-point error).
          E_coh:  scf of the crystal at V0 (bulk_energies[0]) and the atoms,
                  all at the chosen cutoff: the same basis on both sides;
          cutoff: E_coh with crystal AND atoms at ecut_max, minus E_coh;
          k:      the crystal at kpoints_max minus at kpoints, per atom
                  (the atoms are computed at Gamma only: no k error there).
        Used by output.text."""
        coh = self.cohesive_energy(self.bulk_energies[0])
        return (coh, self.cohesive_energy(self.bulk_energies[1], 1) - coh,
                (self.bulk_energies[2] - self.bulk_energies[0]) / sum(self.composition.values()))


def scaled(structure, factor):
    """The structure with its volume times factor (same shape, same crystal
    coordinates), as a new config.Structure (positions in crystal coordinates)."""
    atoms = build_atoms(structure, factor)
    positions = tuple(zip(atoms.get_chemical_symbols(),
                          map(tuple, atoms.get_scaled_positions().tolist())))
    return relaxed_structure(structure, atoms.cell.array, positions)


def volume_of(structure):
    """Volume of the cell of a structure, Angstrom^3."""
    return cell_volume(build_atoms(structure).cell.array)


class Replay:
    """One walk of the sequence of a run (see the module docstring).

    config: config.Config; log: log.Log; states: slurm.queue() of this beat;
    run: subprocess.run (the tests give a fake cluster).
    bulk_modulus: GPa, the B of the pressure tolerance (pressure_tol): None at
    the start, the probe's after the cutoff sweep (sweep), B0 of the fit after
    each E(V) (walk). Rebuilt at every replay from the same files: no state."""

    def __init__(self, config, log, states, run=subprocess.run):
        self.config, self.log, self.states, self.run = config, log, states, run
        self.folder = config.run_folder
        self.bulk_modulus = None
        self.probe = None                  # GPa, B of the probe (Result.probe_modulus)

    @property
    def pressure_tol(self):
        """kbar: the pressure tolerance equivalent to volume_percent with the
        current bulk_modulus (convergence.pressure_tolerance). Used by sweep and recheck."""
        return pressure_tolerance(self.bulk_modulus, self.config.volume_tol)

    # ----------------------------------------------------- one group of calculations

    def outdir(self, phase, name):
        """pw.x's outdir of a calculation: <outdir>/<prefix>/<phase>/<name>
        (config.Config.scratch_folder). One folder per calculation, as in the
        run folder: two calculations never share pw.x's files. XBulk creates it
        and never removes anything in it. Used by _submit."""
        return self.config.scratch_folder / phase / name

    def calc_config(self, calc):
        """The config.Config that writes and names this calculation: the run's one
        with the calculation's structure; for an isolated atom also its own
        prefix (<prefix>_atom_<element>), only its pseudopotential, and:
          spin: always spin-polarized (a free atom usually is, even when the
              crystal is not, e.g. Au 6s1): nspin = 2 if the crystal has spin
              none / collinear, noncollinear with spin-orbit as the crystal if
              noncollinear (the same physics on both sides of E_coh);
          starting_magnetization: the user's guess (isolated_atoms, config.Config.atom_start),
              as it is: pw.x finds the moment, as for the crystal;
          tot_magnetization: only if the user gives it for this element
              (config.Config.atom_moment): the moment is then FIXED. Written as
              it is, whatever the spin (pw.x says if it does not accept it);
          nosym = .true.: pw.x uses no symmetry at all, the density of the atom
              is free to take any shape (the box, structure.isolated_atom, has
              already fewer symmetries than a cube, but still 8; with nosym none).
        Every other setting (qe, smearing, vdW, thresholds) is the crystal's.
        Used by name and _submit."""
        config = replace(self.config, structure=calc.structure)
        if calc.atom is None:
            return config
        element = calc.atom
        system = {**config.qe.get("system", {}), "nosym": True}
        if element in config.atom_moment:
            system["tot_magnetization"] = config.atom_moment[element]
        spin = "noncollinear" if config.spin == "noncollinear" else "collinear"
        return replace(config, prefix=f"{config.prefix}_atom_{element}",
                       pseudos={element: config.pseudos[element]}, spin=spin,
                       starting_magnetization={element: config.atom_start[element]},
                       qe={**config.qe, "system": system})

    def name(self, calc):
        """The calculation's name (qe_input.calculation_name), at its structure."""
        return calculation_name(self.calc_config(calc), calc.kind, calc.ecut, calc.kpoints)

    def group(self, phase, calcs):
        """The outputs (parser.PwOutput) of calcs, in order, once all are good.

        For each calculation, from its files, the log and the queue:
          in the queue                 -> wait (RUNNING written once);
          good .pwo                    -> its output (OK written once);
          never submitted, or submitted
          before the last RUN START    -> (re)submitted with the others missing,
                                          at most 1 + max_extra times in all;
          else (ended without a good output) -> FAILED, the run stops.
        Missing calculations are written (<name>.pwi) and submitted as one
        job array; then Wait."""
        prefix = self.config.prefix
        outputs, missing, waiting = {}, [], False
        for calc in calcs:
            name = self.name(calc)
            folder = self.folder / phase / name
            pwo = folder / f"{name}.pwo"
            submit = self.log.last_submit(prefix, phase, name)
            state = None if submit is None else slurm.task_state(self.states, submit[1], submit[2])
            last = self.log.last_event(prefix, phase, name)
            if state is not None:
                if state == "RUNNING" and last.startswith("SUBMIT"):
                    self.log.write(self.config, phase, name, "RUNNING")
                waiting = True
                continue
            output = read_output(pwo, calc.kind) if pwo.exists() else None
            if output is not None and output.ok:
                if last != "OK":
                    self.log.write(self.config, phase, name, "OK")
                outputs[name] = output
            elif submit is None or submit[0] < self.log.last_start(prefix):
                # submitted again only up to max_extra times (decision of
                # 2026-12-12; the error handling, later, will retry a few
                # times by itself before stopping the run)
                times = self.log.submissions(prefix, phase, name)
                if times > self.config.max_extra:
                    raise Failed(f"{phase}/{name}: submitted {times} times "
                                 f"(at most 1 + max_extra = {1 + self.config.max_extra})")
                missing.append((calc, name))
            else:
                why = "; ".join(output.problems) if output else \
                    f"no output (see {phase}/slurm-{submit[1]}_{submit[2]}.out)"
                if not (last or "").startswith("FAILED"):
                    self.log.write(self.config, phase, name, f"FAILED {why}")
                raise Failed(f"{phase}/{name}: {why}")
        if missing:
            self._submit(phase, missing)
            waiting = True
        if waiting:
            raise Wait
        return [outputs[self.name(calc)] for calc in calcs]

    def _submit(self, phase, missing):
        """Write the inputs of the missing calculations and submit them as one
        job array; SUBMIT <job>_<task> in the log for each. Used by group."""
        names = []
        for calc, name in missing:
            folder = self.folder / phase / name
            folder.mkdir(parents=True, exist_ok=True)
            (folder / f"{name}.pwo").unlink(missing_ok=True)     # an old, failed output
            # pw.x's outdir: created here (pw.x may not create missing parents).
            # Nothing in it is removed: a resubmission starts from scratch anyway
            # (restart_mode = 'from_scratch') and overwrites pw.x's files.
            outdir = self.outdir(phase, name)
            outdir.mkdir(parents=True, exist_ok=True)
            text = pw_input(self.calc_config(calc), calc.ecut, calc.kpoints, calc.kind,
                            outdir=outdir)
            (folder / f"{name}.pwi").write_text(text)
            names.append(name)
        job = slurm.submit(self.folder / slurm.JOB_SCRIPT, self.folder / phase,
                           f"XB_{self.config.prefix}_{phase}", names, run=self.run)
        for task, name in enumerate(names):
            self.log.write(self.config, phase, name, f"SUBMIT {job}_{task}")

    # ----------------------------------------------------------------- the sweeps

    def sweep(self, phase, parameter, structure, start, fixed, probe=False):
        """A convergence sweep of `parameter` ("ecut" or "kpoints") from `start`,
        with the other parameter `fixed`. Returns (chosen value, most converged
        value computed). Points: start + i * step (same step as the input,
        config.CutoffSweep / KpointSweep), first nstep + 1 of them, then one
        more at a time (convergence.next_step) while none is converged.

        probe (only the first cutoff sweep, walk): two more scf in the same job
        array, at the structure scaled to V (1 - PROBE) and V (1 + PROBE), at
        the largest cutoff of the initial sweep (the best one known before any
        result) and the same grid; convergence.probe_modulus gives B from their
        pressures, and B sets the pressure tolerance (pressure_tol) of this
        sweep and of the following ones until the first fit. Decision of
        2026-12-15: B is measured, not asked to the user."""
        config = self.config
        if parameter == "ecut":
            sweep = replace(config.ecutwfc, start=start)
            calc = lambda i: Calc("scf", sweep.value(i), fixed, structure)   # noqa: E731
            value = sweep.value
        else:
            sweep = replace(config.kpoints, start=tuple(start))
            calc = lambda i: Calc("scf", fixed, sweep.grid(i), structure)    # noqa: E731
            value = sweep.grid
        n_initial = n = sweep.nstep + 1
        probes = [Calc("scf", value(sweep.nstep), fixed, scaled(structure, 1 + s * PROBE))
                  for s in (-1, 1)] if probe else []
        while True:
            # the probes go after the points: the array's first tasks are the sweep
            outputs = self.group(phase, [calc(i) for i in range(n)] + probes)
            if probes:
                minus, plus = outputs[n:]
                outputs = outputs[:n]
                self.probe = self.bulk_modulus = probe_modulus(
                    minus.volume, minus.pressure, plus.volume, plus.pressure)
                if not self.bulk_modulus > 0:
                    raise Failed(f"{phase}: the probe gave B = {self.bulk_modulus:.3g} GPa "
                                 "(P does not decrease with V): check the probe calculations")
            energies = [o.energy_per_atom * 1000 for o in outputs]           # meV/atom
            pressures = [o.pressure for o in outputs]
            index = converged_index(energies, pressures, config.energy_tol, self.pressure_tol)
            action, detail = next_step(index, n, n_initial, config.max_extra)
            if action == "done":
                return value(detail), value(n - 1)
            if action == "failed":
                raise Failed(f"{phase}: {parameter} {detail}")
            n += 1

    def recheck(self, phase, structure, ecut, kpoints, ecut_max, kpoints_max):
        """Is the convergence kept at this structure? Computes (E*, K*), (Emax, K*)
        and (E*, Kmax); returns (cutoff lost, grid lost, their three energies in
        eV per cell, in that order: the last recheck's are Result.bulk_energies)."""
        calcs = [Calc("scf", ecut, kpoints, structure),
                 Calc("scf", ecut_max, kpoints, structure),
                 Calc("scf", ecut, kpoints_max, structure)]
        chosen, best_ecut, best_k = self.group(phase, calcs)

        def lost(a, b):
            return (abs(a.energy_per_atom - b.energy_per_atom) * 1000 > self.config.energy_tol
                    or abs(a.pressure - b.pressure) > self.pressure_tol)
        energies = (chosen.energy, best_ecut.energy, best_k.energy)
        return lost(chosen, best_ecut), lost(chosen, best_k), energies

    def reconverge(self, phase, structure, values):
        """After a recheck: (cutoff lost, grid lost) -> new values, swept again at
        this structure from the chosen ones, in the recheck's folder (its points
        are reused). Returns (values, changed?, the recheck's energies)."""
        ecut, kpoints, ecut_max, kpoints_max = values
        ecut_lost, k_lost, energies = self.recheck(phase, structure, *values)
        if ecut_lost:
            ecut, ecut_max = self.sweep(phase, "ecut", structure, ecut, kpoints)
        if k_lost:
            kpoints, kpoints_max = self.sweep(phase, "kpoints", structure, kpoints, ecut)
        return (ecut, kpoints, ecut_max, kpoints_max), ecut_lost or k_lost, energies

    def isolated_atoms(self, ecut, ecut_max):
        """Step 6: every element alone in a box (structure.isolated_atom, edge
        config.Config.atom_box), scf at Gamma only (a molecule-like system has no
        dispersion: one k-point is exact), at the chosen cutoff and at the most
        converged one; spin as in calc_config. One job array, folder 6_atoms.
        Returns ({element: (eV at ecut, eV at ecut_max)}, {element: magnetization})."""
        config = self.config
        calcs = [Calc("scf", e, (1, 1, 1), isolated_atom(element, config.atom_box), atom=element)
                 for element in config.elements for e in (ecut, ecut_max)]
        outputs = self.group("6_atoms", calcs)
        # outputs come in the order of calcs: two per element
        pairs = dict(zip(config.elements, zip(outputs[::2], outputs[1::2])))
        return ({e: (a.energy, b.energy) for e, (a, b) in pairs.items()},
                {e: a.magnetization for e, (a, b) in pairs.items()})

    # ------------------------------------------------------------------- the walk

    def relaxations(self, phase, kinds, structure, ecut, kpoints):
        """The calculations `kinds`, one after the other, each from the result
        of the previous one; returns the final structure. A vc-relax 'all' is
        repeated from its own result while the final scf is above press_conv_thr
        (repeat_vc_relax). Used by walk (steps 3 and 5)."""
        for kind in kinds:
            calc = Calc(kind, ecut, kpoints, structure)
            output, = self.group(phase, [calc])
            structure = relaxed_structure(structure, output.cell, output.positions)
            if kind == "vc-relax":
                structure = self.repeat_vc_relax(phase, calc, output, structure)
        return structure

    def repeat_vc_relax(self, phase, calc, output, structure):
        """The vc-relax 'all' again, from its final structure, while the
        pressure of its final scf (the last "P=" of the output) is above
        press_conv_thr; at most MAX_VC_REPEATS times. Returns the final structure.

        Why (decision of 2026-12-15): during a vc-relax pw.x keeps the plane
        waves of the STARTING cell; the final scf rebuilds them on the new cell,
        and if the cell changed a lot it finds a residual (Pulay) stress after
        "bfgs converged". prove_XBulk/graphite_novdw: P = 0.15 kbar at the end of
        the BFGS, 2.54 kbar in the final scf (c +14 %); that volume became the
        centre of the E(V) and V0 fell outside it. A new vc-relax from there
        starts with the right plane waves and moves the cell little: the
        residual stress shrinks fast (standard QE practice).
        Only the vc-relax 'all': at fixed volume (vc-relax 'shape') the energy
        comes from the final scf anyway and a residual deviatoric stress
        changes it only at second order (user's decision).

        calc, output: the vc-relax just done and its output; structure: its result.
        Each repetition is a new calculation in the same phase folder (its name
        has the new cell). Fails if a repetition would have the same name as
        the previous one (the cell did not move, to the 4 decimals of the name:
        the residual is not due to the basis, e.g. a cutoff too low for the
        stress) or if the pressure is still too high after MAX_VC_REPEATS."""
        limit = self.config.thresholds["vc_relax"]["press_conv_thr"]
        for repeat in range(MAX_VC_REPEATS + 1):
            if abs(output.pressure) <= limit:
                return structure
            why = (f"{phase}/{self.name(calc)}: P = {output.pressure:.2f} kbar in the final "
                   f"scf, above press_conv_thr = {limit} kbar")
            if repeat == MAX_VC_REPEATS:
                raise Failed(f"{why} after {MAX_VC_REPEATS} repetitions of the vc-relax")
            again = Calc("vc-relax", calc.ecut, calc.kpoints, structure)
            if self.name(again) == self.name(calc):
                raise Failed(f"{why}, and the vc-relax did not move the cell: the residual "
                             "stress is not due to the plane waves (is the cutoff enough "
                             "for the stress?)")
            calc = again
            output, = self.group(phase, [calc])
            structure = relaxed_structure(structure, output.cell, output.positions)

    def walk(self):
        """The whole sequence (module docstring); returns a Result."""
        config = self.config
        after, point_kind, at_v0 = MODES[config.mode]
        structure = config.structure

        # 1-2. convergence sweeps at the input cell
        middle = config.kpoints.grid(config.kpoints.nstep // 2)
        ecut, ecut_max = self.sweep("1_ecut", "ecut", structure, config.ecutwfc.start, middle,
                                    probe=True)
        kpoints, kpoints_max = self.sweep("2_kpoints", "kpoints", structure,
                                          config.kpoints.start, ecut)
        values = (ecut, kpoints, ecut_max, kpoints_max)

        # 3. relax / vc-relax after the convergence, until the convergence holds there
        relax_passes = 0
        if after:
            for relax_passes in range(1, MAX_PASSES + 1):
                structure = self.relaxations(f"3_relax_p{relax_passes}", after, structure,
                                             *values[:2])
                values, changed, _ = self.reconverge(f"3_check_p{relax_passes}", structure,
                                                     values)
                if not changed:
                    break
            else:
                raise Failed(f"convergence lost after every relax ({MAX_PASSES} passes)")

        # 4-5. E(V) around the centre, fit, calculations and recheck at V0
        centre = structure
        for eos_passes in range(1, MAX_PASSES + 1):
            points = [Calc(point_kind, values[0], values[1], scaled(centre, f))
                      for f in config.volume_factors]
            outputs = self.group(f"4_eos_p{eos_passes}", points)
            volumes = [o.volume for o in outputs]
            energies = [o.energy for o in outputs]
            pressures = [o.pressure for o in outputs]
            try:
                fit = fit_eos(volumes, energies)
            except EosError as error:
                raise Failed(f"4_eos_p{eos_passes}: {error}") from None
            # from here on the pressure tolerance uses B0 of the fit (at V0, and
            # for the shape relaxed in the vc-relax modes): better than the probe's
            self.bulk_modulus = fit.b0
            at = self.start_at_v0(centre, outputs, fit.v0, point_kind)
            at = self.relaxations(f"5_v0_p{eos_passes}", at_v0, at, *values[:2])
            values, changed, bulk = self.reconverge(f"5_check_p{eos_passes}", at, values)
            if not changed:
                break
        else:
            raise Failed(f"convergence lost at V0 every time ({MAX_PASSES} passes)")

        # 6. isolated atoms at the final values: the cohesive energy. `bulk` is
        #    the last recheck, which kept the convergence: its values are final
        atom_energies, moments = self.isolated_atoms(values[0], values[2])

        return Result(
            ecut=values[0], kpoints=tuple(values[1]), ecut_max=values[2],
            kpoints_max=tuple(values[3]), fit=fit, n_atoms=outputs[0].n_atoms,
            volumes=tuple(volumes), energies=tuple(energies), pressures=tuple(pressures),
            deviation=tuple(pressure_deviation(fit, volumes, pressures).tolist()),
            structure=at, relax_passes=relax_passes, eos_passes=eos_passes,
            probe_modulus=self.probe,
            bulk_energies=bulk, atom_energies=atom_energies, atom_magnetizations=moments)

    def start_at_v0(self, centre, outputs, v0, point_kind):
        """The structure at V0 where the calculations at V0 start: with vc-relax
        'shape' E(V) points, the shape interpolated from their relaxed cells
        (eos.shape_at_volume) with the centre's crystal coordinates; otherwise
        the centre scaled isotropically."""
        if point_kind != "vc-relax-shape":
            return scaled(centre, v0 / volume_of(centre))
        cell = shape_at_volume(centre.bravais, [o.cell for o in outputs], v0)
        start = scaled(centre, 1.0)                    # crystal coordinates
        return relaxed_structure(start, cell, start.positions)


def advance(config, log, states, run=subprocess.run):
    """One beat for one run: replay its sequence and act. Returns
    ("running", None), ("failed", why) or ("done", Result); on failed / done
    the run event (FAILED <why> / DONE <results file>) is written in the log,
    on done after the results file (output.write).
    states: slurm.queue() of this beat (one squeue for all runs).
    Used by daemon.beat."""
    replay = Replay(config, log, states, run)
    try:
        result = replay.walk()
    except Wait:
        return "running", None
    except Failed as failure:
        log.run_event(config, f"FAILED {failure}")
        return "failed", str(failure)
    path = output.write(config, result)              # before DONE: a failure here is retried
    log.run_event(config, f"DONE {path}")
    return "done", result
