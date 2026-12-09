"""Extended-system ABF (PLUMED's DRR) on alanine dipeptide's phi and psi, with the CZAR free-energy estimator.

    python run.py                    # 1,000,000 steps (4 ns at 4 fs)
    python run.py --steps 20000      # a quick check

Each CV is coupled by a spring to an extended coordinate that ABF drives; CZAR gives the free-energy gradient,
which free_energy() integrates. With backend="device" all of it runs inside the OpenMM force, every step.
"""
import argparse
import math
from importlib.resources import files
from pathlib import Path

import cvpack
import numpy as np
import openmm as mm
from openmm import app, unit
import plumm

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--steps", type=int, default=1_000_000)
parser.add_argument("--platform", help="OpenMM platform (default: the fastest available)")
parser.add_argument("--output", type=Path, default=Path("output-eabf"))
args = parser.parse_args()
platform = args.platform or max((mm.Platform.getPlatform(i) for i in range(mm.Platform.getNumPlatforms())),
                                key=lambda p: p.getSpeed()).getName()

pdb = app.PDBFile(str(files("plumm").joinpath("data/alanine-dipeptide.pdb")))
system = app.ForceField("amber14-all.xml").createSystem(pdb.topology, nonbondedMethod=app.NoCutoff,
                                                        constraints=app.HBonds, hydrogenMass=3*unit.amu)

# No kernel width (sigma None) for ABF: 36 bins of 10 degrees on each CV.
phi = plumm.Variable(cvpack.Torsion(4, 6, 8, 14, name="phi"), None, -math.pi, math.pi, 37)
psi = plumm.Variable(cvpack.Torsion(6, 8, 14, 16, name="psi"), None, -math.pi, math.pi, 37)
abf = plumm.ExtendedABF(system, [phi, psi], temperature=300, kappa=500, tau=0.5, friction=8.0, full_samples=500,
                        output_interval=50_000, output_dir=args.output, backend="device")

integrator = mm.LangevinMiddleIntegrator(300*unit.kelvin, 1/unit.picosecond, 0.004*unit.picoseconds)
simulation = app.Simulation(pdb.topology, system, integrator, mm.Platform.getPlatformByName(platform))
simulation.context.setPositions(pdb.positions)
simulation.context.setVelocitiesToTemperature(300*unit.kelvin, 1234)
with abf:
    abf.step(simulation, args.steps)
    centers, free = abf.free_energy()  # integrated CZAR gradient, kJ/mol; NaN in bins never visited

sampled = np.isfinite(free)
print(f"on {platform}: {sampled.mean()*100:.0f}% of the (phi, psi) bins sampled, "
      f"free-energy range {np.nanmax(free)-np.nanmin(free):.1f} kJ/mol")
print(f"COLVAR, and every 50,000 steps PLUMED DRR's gradient and count tables, in {args.output}")
