"""OPES on the phi and psi torsions of alanine dipeptide in vacuum, from Python, then a reweighted free energy.

    python run.py                    # 2,500,000 steps (10 ns at 4 fs): F(phi > 0) - F(phi < 0) about 9 kJ/mol
    python run.py --steps 20000      # a quick check

The pattern of every PLUMM bias: build the System, wrap CVPack CVs in Variables, construct the bias on the System,
then create the Simulation and advance it with bias.step().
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
parser.add_argument("--steps", type=int, default=2_500_000)
parser.add_argument("--platform", help="OpenMM platform (default: the fastest available)")
parser.add_argument("--output", type=Path, default=Path("output-opes"))
args = parser.parse_args()
platform = args.platform or max((mm.Platform.getPlatform(i) for i in range(mm.Platform.getNumPlatforms())),
                                key=lambda p: p.getSpeed()).getName()

# 1. An ordinary OpenMM System: Amber14, no cut-off, bonds to hydrogen constrained, 3 Da hydrogens for 4 fs.
pdb = app.PDBFile(str(files("plumm").joinpath("data/alanine-dipeptide.pdb")))
system = app.ForceField("amber14-all.xml").createSystem(pdb.topology, nonbondedMethod=app.NoCutoff,
                                                        constraints=app.HBonds, hydrogenMass=3*unit.amu)

# 2. CVs: CVPack torsions with an initial kernel width (rad) and a grid over [-pi, pi].
phi = plumm.Variable(cvpack.Torsion(4, 6, 8, 14, name="phi"), 0.35, -math.pi, math.pi, 129)
psi = plumm.Variable(cvpack.Torsion(6, 8, 14, 16, name="psi"), 0.35, -math.pi, math.pi, 129)

# 3. The bias, before the Simulation: OPES_METAD with a 40 kJ/mol barrier, a kernel every 500 steps.
bias = plumm.OPES(system, [phi, psi], temperature=300, barrier=40, pace=500, report_interval=500,
                  output_dir=args.output)

# 4. The Simulation, advanced by the bias (it deposits and reports on its schedule).
integrator = mm.LangevinMiddleIntegrator(300*unit.kelvin, 1/unit.picosecond, 0.004*unit.picoseconds)
simulation = app.Simulation(pdb.topology, system, integrator, mm.Platform.getPlatformByName(platform))
simulation.context.setPositions(pdb.positions)
simulation.context.setVelocitiesToTemperature(300*unit.kelvin, 1234)
with bias:
    bias.step(simulation, args.steps)
    bias.save_checkpoint(simulation, args.output/"restart.zip")  # bias.load_checkpoint() continues it

# 5. Reweight the biased trajectory: the probability of phi > 0, and the free energy along phi and psi.
#    The first 10% is discarded; block errors need a frame count divisible by the number of blocks.
rows, blocks = len(np.loadtxt(args.output/"COLVAR")), 5
start = rows//10
if rows-start < 2*blocks:
    print(f"{rows} COLVAR rows: too short a run for a block-averaged estimate")
    raise SystemExit(0)
trajectory = plumm.TrajectoryReweighting.from_colvar(args.output/"COLVAR", ["phi", "psi"], temperature=300,
                                                     start=start, stop=start+(rows-start)//blocks*blocks)
p = trajectory.mean((trajectory.values[:, 0] > 0).astype(float), blocks=blocks)
kT = 0.0083144626*300
if 0 < p.value < 1:
    print(f"F(phi > 0) - F(phi < 0) = {-kT*math.log(p.value/(1-p.value)):.1f} kJ/mol "
          f"(P(phi > 0) = {p.value:.3f} +/- {p.standard_error:.3f}, on {platform})")
else:
    print("phi has not crossed zero yet: run longer for a free-energy difference")
trajectory.fes([np.linspace(-math.pi, math.pi, 37)]*2).write(args.output/"fes.dat")
