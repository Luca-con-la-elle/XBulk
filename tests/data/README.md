# Test data

Real pw.x outputs (QE 7.4.1, except `input_error.pwo`: QE 7.1), copied from earlier calculations
so that `tests/test_parser.py` also runs on the cluster, where those folders do not exist.
Do not edit them: the tests compare with numbers read from these files.

| File | Origin | Why it is here |
|---|---|---|
| `Au_scf_ecut100.pwo` | `Au_Interface/step_1/Au_bulk_fcc_ecut_100_alat_7.72696198.pwo` | normal scf (energy, pressure, cell, symmetries) |
| `Au_scf_k10.pwo` | `Au_Interface/step_2/Au_bulk_fcc_conv_ecut_alat_k_10.pwo` | second scf, other volume and k-grid |
| `H2O_relax.pwo` | `molecules/H2O_ecut_80_relax.pwo` | converged relax; final positions in angstrom |
| `CH4_relax_scf_failed.pwo` | `molecules/CH4_ecut_50_relax.pwo` | "convergence NOT achieved", yet "JOB DONE" |
| `input_error.pwo` | first 24 lines of `Au_Interface/ads_prove/ads_H2O_planar_top_2x2_symm_slab_7_layers_restart.pwo` | pw.x error block |
| `mpi_not_started.txt` | `prove_XSurf/limits/surf_Ru_0001/1_layers_p2/slurm-621896_2.out` | SLURM's output when MPI cannot start on a node (`slurm.start_failure`) |
| `mpi_abort.txt` | `prove_XSurf/limits/surf_Fe_001/1_layers_p2/slurm-621267_7.out` | the same of a pw.x that stopped by itself |
| `Fe_110_soc_N_3_accuracies.txt` | the first two jobs of N = 3 of `prove_XSurf/limits/surf_Fe_110_soc` | an scf that restarts do not improve (`diagnosis.no_progress`) |

Missing: a real `vc-relax` output. Add one (e.g. from the Au_hex test of PLAN.md, section 9)
and use it in place of the synthetic text in `test_parser.py`.
