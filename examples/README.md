# Examples

Each directory is a complete run: its input files and a `run.py`. Run it from any directory; outputs go to
`./output-<name>` (`--output` to change). Every script takes `--steps` for a shorter run and `--platform` (CUDA,
OpenCL, CPU or Reference; by default the fastest available). `tests/test_examples.py` runs each one briefly.

| Directory | Inputs | What it shows | Default length |
| --- | --- | --- | --- |
| [`opes_python`](opes_python) | the alanine dipeptide PDB bundled with PLUMM | OPES on two torsions from Python; reweighting for a free-energy difference | 10 ns, vacuum |
| [`gromacs_plumed`](gromacs_plumed) | `alanine.top`, `alanine.gro`, `md.mdp`, `plumed.dat` | GROMACS inputs and a PLUMED input (multithermal OPES, OPES Explore, a wall) translated and run in OpenMM | 0.5 ns, 1,636 atoms in water |
| [`amber_umbrella`](amber_umbrella) | `diala.prmtop`, `diala.inpcrd` | Amber inputs; 18 umbrella windows on a torsion; MBAR free-energy profile | 18 × 100 ps, vacuum |
| [`pdb_to_opes`](pdb_to_opes) | `chignolin.pdb` (PDB 1UAO) | A bare PDB capped, protonated, parameterized and solvated; OPES Explore on the Cα RMSD | 1 ns, 4,213 atoms in water |
| [`replica_exchange`](replica_exchange) | the bundled alanine dipeptide PDB | A 4-replica OneOPES ladder: OPES Explore on every replica, multithermal OPES on replicas 1-3 | 4 × 1 ns, vacuum |
| [`eabf`](eabf) | the bundled alanine dipeptide PDB | Extended-system ABF on two torsions; the CZAR free energy | 4 ns, vacuum |

```bash
python examples/gromacs_plumed/run.py --steps 5000     # a quick look
python examples/gromacs_plumed/run.py                  # the full run
```

The structure and topology files are stored with Git LFS: run `git lfs pull` after cloning. `pdb_to_opes` needs
the preparation packages (PDBFixer, openmmforcefields, OpenFF), which `environment.yml` installs.

For production-scale runs (8 replicas over MPI, with checkpoints and resubmission), see
[replica exchange](../docs/replica_exchange.md) and [checking a run](../docs/reliability.md).
