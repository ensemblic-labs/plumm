"""From a bare PDB to a biased simulation: chignolin (PDB 1UAO), solvated, with OPES Explore on its C-alpha RMSD.

    python run.py                    # 250,000 steps (1 ns at 4 fs)
    python run.py --steps 2000       # a quick check

from_pdb caps the termini, protonates for the pH, parameterizes (Amber ff14SB, TIP3P), solvates in a dodecahedron
with 0.15 M NaCl and returns a Setup with NPT dynamics. Ligands can be added as SDF files (ligands=[...]), with Open
Force Field parameters. Needs the optional preparation packages (environment.yml installs them).
"""
import argparse
from pathlib import Path

import openmm as mm
import plumm

here = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--steps", type=int, default=250_000)
parser.add_argument("--platform", help="OpenMM platform (default: the fastest available)")
parser.add_argument("--output", type=Path, default=Path("output-pdb"))
args = parser.parse_args()
platform = args.platform or max((mm.Platform.getPlatform(i) for i in range(mm.Platform.getNumPlatforms())),
                                key=lambda p: p.getSpeed()).getName()

setup = plumm.from_pdb(here/"chignolin.pdb", ph=7.0, padding=1.0)
setup.minimize(platform)  # from_pdb does not minimize
args.output.mkdir(parents=True, exist_ok=False)
setup.save_pdb(args.output/"system.pdb")
print(f"{setup.system.getNumParticles()} atoms after preparation")

# The C-alpha RMSD from the minimized structure (optimal alignment, as PLUMED's RMSD TYPE=OPTIMAL).
ca = [a.index for a in setup.topology.atoms() if a.name == "CA" and a.residue.name not in ("ACE", "NME")]
rmsd = plumm.RMSD(setup.positions, ca, type="optimal", name="rmsd_ca")
bias = plumm.OPESExplore(setup.system, [plumm.Variable(rmsd, 0.02, 0.0, 1.0, 501)], temperature=setup.temperature,
                         barrier=20, pace=500, report_interval=500, output_dir=args.output/"opes")
# A wall stops the unfolded chain from wandering off the grid.
plumm.UpperWall(setup.system, plumm.Variable(rmsd, None, 0.0, 1.0, 11), at=0.8, kappa=1000)

simulation = setup.simulation(platform, seed=1)  # after the biases: they are forces of the System
with bias:
    bias.step(simulation, args.steps)
print(f"done on {platform}: {args.output}/opes/COLVAR has the RMSD and bias, every {500*setup.timestep:g} ps")
