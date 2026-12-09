# GROMACS, Amber and PLUMED inputs

PLUMM builds a system from the input files of GROMACS or Amber and its biases from a PLUMED input, without those
programs.

```python
import plumm

setup = plumm.from_gromacs("topol.top", "conf.gro", "run.mdp")                  # or
setup = plumm.from_amber("system.prmtop", "system.rst7", "md.in")
simulation = setup.simulation("CUDA", {"Precision": "mixed"}, seed=1)
result = plumm.read_plumed("plumed.dat", setup, "bias-output",
                           grids={"d1.z": (0.1, 3.0, 1451)}, wall_bounds={"d1.z": (-1.0, 5.0)})
stack = plumm.BiasStack(result.biases)
```

## `Setup`

`from_gromacs` and `from_amber` return a `Setup`: `topology`, `system`, `positions`, `box`, `velocities` (Amber
restarts), `temperature` (K), `timestep` (ps), `friction` (1/ps; 0 is a VerletIntegrator), `pressure` (bar), `steps`,
`seed` and `notes`, the settings that OpenMM or PLUMM treats differently from the program the files are for.
`setup.integrator()` and `setup.simulation(platform, properties, seed)` (positions, box, constraints applied, the
restart's or thermal velocities) run it. `setup.copy()` gives a Setup with its own System: a Force, a CV and a bias
belong to one System, so replicas need one each.

Each setting comes from the run-parameter file, and a keyword argument overrides it: `temperature`, `timestep`,
`friction`, `pressure`, `cutoff` (nm), `constraints` (`"none"`, `"h-bonds"`, `"all-bonds"`, `"h-angles"`),
`hydrogen_mass`, `ewald_tolerance` (5e-4: OpenMM's, not GROMACS's `ewald-rtol`), `barostat` (False leaves out
the MonteCarloBarostat), `barostat_interval` (25) and `seed`. Without a file: PME at 1 nm with a periodic box, no
cut-off without one, a dispersion correction, 300 K, 4 fs with 3 Da hydrogens, constraints on bonds to
hydrogen without a file (with a file: as given; a timestep of 4 fs or longer requires them), 1/ps friction.
A setting a file leaves out takes the program's default: for an `.mdp`, `dt` 1 fs, `coulombtype` Cut-off (OpenMM's
reaction field), no constraints and no dispersion correction; for an mdin, `dt` 1 fs, `cut` 8 Å, `ntc` 1, `ntt` 0
and, with `ntt = 3`, `gamma_ln` 0 (no friction: a VerletIntegrator, listed in `notes`).

## GROMACS

`from_gromacs(top, coordinates, mdp)`: the `.top` and its `#include`s (next to it, in `include_dir`, or in the
GROMACS installation OpenMM finds), coordinates from a `.gro` or `.pdb` (read by column: `PDBFile` drops some waters)
and the `.mdp`. A `.gro` is wrapped into the box, so molecules are made whole along their bonds (`make_whole`).
No `.tpr`: the inputs are what grompp reads.

| `.mdp` | in OpenMM |
|---|---|
| `integrator` md, md-vv, sd; `dt` | LangevinMiddle (sd: friction `1/tau-t`; md with `tcoupl`: `friction`, 1/ps) or Verlet (no thermostat) |
| `ref-t` (one temperature) | temperature, and the barostat's |
| `pcoupl`, `ref-p`, `pcoupltype` isotropic | MonteCarloBarostat; semi- and anisotropic raise |
| `constraints`, `define = -DFLEXIBLE` | constraints; rigid water unless FLEXIBLE |
| `coulombtype` PME, P3M-AD, Ewald; cut-off, reaction-field | PME; CutoffPeriodic |
| `rvdw`, `rcoulomb`, `vdw-modifier`, `rvdw-switch`, `DispCorr` | cut-off (rvdw), potential-shift is OpenMM's plain cut-off, switches are potential switches, dispersion correction |
| `define = -DPOSRES` | the topology's `[ position_restraints ]` where its `#ifdef POSRES` is on |
| `comm-mode`, `nsteps`, `gen-seed`, `pbc = no` | centre-of-mass removal, `Setup.steps`, seed, no cut-off |

Position restraints (function 1, with isotropic or per-axis constants) are a CustomExternalForce towards the
coordinates, or `reference`; `refcoord-scaling` is not applied. Anything else that would change the physics raises
`ValueError`: an unsupported `coulombtype`, `vdw-modifier` or `integrator`, several `ref-t`.

## Amber

`from_amber(prmtop, coordinates, mdin)`: the prmtop/parm7, the ASCII or NetCDF inpcrd/rst7 (positions, velocities
and box; OpenMM's reader) and the `&cntrl` of a sander/pmemd input. `dt`, `temp0`, `ntt` (3: Langevin with `gamma_ln`;
0: Verlet), `ntp` = 1 and `pres0` (MonteCarloBarostat), `ntc` (2: bonds to hydrogen, 3: all bonds), `cut`, `ntb` (0:
no cut-off; otherwise PME), `igb` (1, 2, 5, 7, 8) and `ig` and `nstlim`. Restraints (`ntr = 1`) and anisotropic
pressure scaling raise `ValueError`.

## PLUMED

`read_plumed(path, setup_or_system, directory, ...)` translates a plumed.dat to PLUMM objects and returns a
`PlumedInput`: `cvs` by label, `biases` in input order for a `BiasStack` (or a `ReplicaExchange` replica), `walls`
by label (already in the System) and `skipped`. The actions: GROUP, CENTER, FIT_TO_TEMPLATE (TYPE=OPTIMAL),
FIXEDATOM, DISTANCE COMPONENTS, MATHEVAL (of a DISTANCE's components), RMSD, GYRATION, CONTACTMAP with COMBINE,
COORDINATION, ENERGY, UPPER_WALLS, LOWER_WALLS, ECV_MULTITHERMAL, OPES_EXPANDED and OPES_METAD_EXPLORE; MOLINFO,
WHOLEMOLECULES and PRINT are ignored, and any other action, keyword or flag raises `ValueError`, so that a translated
input does not silently differ from PLUMED's.

PLUMED's OPES has no grid and PLUMM's has: `grids` is `{CV label: (min, max, points)}` for each CV an
OPES_METAD_EXPLORE biases, and `wall_bounds` `{label: (min, max)}` for each wall's CV. A CV that leaves its OPES
grid stops the run, and OPES pushes walkers into walls, so a grid must reach past each UPPER_WALLS or LOWER_WALLS on
its CV to where the wall's energy is `WALL_GRID_ENERGY` (200 kJ/mol); `plumm.plumed_input.wall_reach` gives that
bound, and a grid short of it raises `ValueError` naming it. A wall on a function of several CVs (a funnel on
`radius` and `d1.z`) is not checked: size those grids by hand. `report` sets the OPES
reporting stride by bias label (OPES_METAD_EXPLORE and OPES_EXPANDED). `RMSD` without `TYPE` is PLUMED's
`TYPE=SIMPLE`; `SIGMA=ADAPTIVE` (also PLUMED's default when `SIGMA` is left out) and walls of several `ARG`s raise
`ValueError`. Files an input names (`REFERENCE=`) are looked up next to it.

Translated with it, the CVs and walls of the authors' trypsin–benzamidine and chignolin OneOPES inputs agree with
PLUMED's driver to 1e-9 or better, and
`from_gromacs` builds the authors' trypsin system (47369 atoms) with the energy of the hand-written setup.

Imported `OPES_METAD_EXPLORE` accepts `ARG`, `SIGMA`, `PACE` and `BARRIER`, and `OPES_EXPANDED` accepts `ARG` and
`PACE`; any other option (`UPDATE_UNTIL`, `RESTART`, ...) raises `ValueError`. Both also accept the options that
only concern output files, as the authors' OneOPES inputs use them: `FILE` (PLUMM writes KERNELS or DELTAFS under
the bias's output directory instead), `STATE_RFILE` and `STATE_WFILE` (PLUMED reads a state file only with
`RESTART`, which is rejected; PLUMM restarts from sampler checkpoints) and the `CALC_WORK` flag (the work column is
not reported).
