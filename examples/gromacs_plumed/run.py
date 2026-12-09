"""GROMACS files and a PLUMED input, run in OpenMM with PLUMM.

    python run.py                    # the mdp's 250,000 steps (0.5 ns)
    python run.py --steps 5000       # a quick check

from_gromacs reads the topology, coordinates and run parameters; read_plumed turns plumed.dat into OpenMM forces
and PLUMM biases; a BiasStack drives them together, as PLUMED drives the actions of one input.
"""
import argparse
from pathlib import Path

import openmm as mm
import plumm

here = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--steps", type=int, help="MD steps (default: the mdp's nsteps)")
parser.add_argument("--platform", help="OpenMM platform (default: the fastest available)")
parser.add_argument("--output", type=Path, default=Path("output-gromacs"))
args = parser.parse_args()

setup = plumm.from_gromacs(here/"alanine.top", here/"alanine.gro", here/"md.mdp")
for note in setup.notes:  # settings OpenMM treats differently from GROMACS
    print("note:", note)

# PLUMED's OPES needs no grid; PLUMM's does. Walls need a range that holds their CV's values.
plumed = plumm.read_plumed(here/"plumed.dat", setup, args.output, grids={"hb": (0.0, 1.0, 201)},
                           wall_bounds={"rg": (0.1, 1.0)})
print("biases:", [type(b).__name__ for b in plumed.biases], "| walls:", list(plumed.walls))

platform = args.platform or max((mm.Platform.getPlatform(i) for i in range(mm.Platform.getNumPlatforms())),
                                key=lambda p: p.getSpeed()).getName()
setup.minimize(platform)
simulation = setup.simulation(platform)
with plumm.BiasStack(plumed.biases) as stack:
    stack.step(simulation, args.steps or setup.steps)
    stack.save_checkpoint(simulation, args.output/"restart.zip")
print(f"done on {platform}: each bias's tables (COLVAR, KERNELS) are in {args.output}/<its label>")
