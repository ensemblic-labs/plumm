"""Umbrella sampling of alanine dipeptide's phi torsion from Amber files, analysed with MBAR.

    python run.py                    # 18 windows x 25,000 steps (100 ps each at 4 fs)
    python run.py --steps 1000       # a quick check

Each window is the prmtop's System with a HarmonicRestraint on phi; COLVARReporter logs it as PLUMED would.
UmbrellaAnalysis combines the windows (MBAR) into the free energy along phi.
"""
import argparse
import math
from pathlib import Path

import cvpack
import numpy as np
import openmm as mm
import plumm
from plumm.umbrella import UmbrellaAnalysis, UmbrellaWindow

here = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--steps", type=int, default=25_000, help="MD steps per window")
parser.add_argument("--windows", type=int, default=18)
parser.add_argument("--kappa", type=float, default=200.0, help="restraint force constant, kJ/mol/rad^2")
parser.add_argument("--platform", help="OpenMM platform (default: the fastest available)")
parser.add_argument("--output", type=Path, default=Path("output-umbrella"))
args = parser.parse_args()
args.output.mkdir(parents=True, exist_ok=False)
platform = args.platform or max((mm.Platform.getPlatform(i) for i in range(mm.Platform.getNumPlatforms())),
                                key=lambda p: p.getSpeed()).getName()

# No mdin: no cut-off in vacuum, bonds to hydrogen constrained, 4 fs with hydrogen mass repartitioning, 300 K.
setup = plumm.from_amber(here/"diala.prmtop", here/"diala.inpcrd")
phi = plumm.Variable(cvpack.Torsion(4, 6, 8, 14, name="phi"), None, -math.pi, math.pi, 37)
centers = np.linspace(-math.pi, math.pi, args.windows, endpoint=False)

windows, positions = [], setup.positions
for i, center in enumerate(centers):
    window = setup.copy()  # a restraint belongs to one System: one copy per window
    restraint = plumm.HarmonicRestraint(window.system, phi, center=center, k=args.kappa)
    window.positions = positions  # start from the previous window's end
    simulation = window.simulation(platform, seed=i+1)
    simulation.step(args.steps//10)  # equilibrate in the window, unlogged
    path = args.output/f"window{i:02d}.COLVAR"
    reporter = plumm.COLVARReporter(path, restraint, report_interval=50)
    reporter.initialize(simulation)
    simulation.reporters.append(reporter)
    simulation.step(args.steps)
    reporter.close()
    positions = simulation.context.getState(positions=True).getPositions()
    windows.append(UmbrellaWindow.from_colvar(path, "phi", center, args.kappa))
    print(f"window {i:2d}: phi0 {math.degrees(center):6.1f} deg, {len(windows[-1].values)} samples")

analysis = UmbrellaAnalysis(windows, [phi], temperature=setup.temperature)
fes = analysis.fes([np.linspace(-math.pi, math.pi, 37)])
fes.write(args.output/"fes.dat")
delta = analysis.delta_f([(-math.pi, 0.0)], [(0.0, math.pi)])
print(f"F(phi > 0) - F(phi < 0) = {delta:.1f} kJ/mol; FES in {args.output/'fes.dat'}")
