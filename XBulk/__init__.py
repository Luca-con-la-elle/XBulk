"""XBulk: bulk structure optimization with Quantum ESPRESSO.

How the modules written so far work together:

    YAML file
      -> config.py     load_config: reads and checks the file
      -> structure.py  build_atoms: builds cell and atoms (vectors from lattice.py,
                       positions in crystal coordinates or Angstrom)
                       shape_is_fixed: is the shape of the cell fixed by symmetry?
      -> kpoints.py    check_grid: is the k-point grid compatible with the cell?
      -> qe_input.py   pw_input: writes the pw.x input (scf, relax, vc-relax, vc-relax-shape)
                       calculation_name: <prefix>_ecut_..._k_... (pw.x prefix, file name)
    pw.x output (.pwo)
      -> parser.py     read_output: energy (eV), pressure (kbar), volume, geometry,
                       and whether the run went well (PwOutput.ok / problems)
      -> structure.py  relaxed_structure: after initial_relax / initial_vc_relax, the new
                       structure (and lattice parameters) for all later calculations

Planned modules are listed in PLAN.md, section 6.
"""
