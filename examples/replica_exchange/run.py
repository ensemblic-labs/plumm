"""A small OneOPES ladder: Hamiltonian replica exchange between 4 replicas of alanine dipeptide in vacuum.

    python run.py                    # 250,000 steps per replica (1 ns at 4 fs)
    python run.py --steps 10000      # a quick check

Every replica has OPES Explore on phi; replicas 1-3 add a multithermal ensemble (OPES_EXPANDED, ECV_MULTITHERMAL)
reaching 350, 400 and 450 K. Neighbours try to exchange configurations every 1000 steps. Replica 0 holds the
unheated ensemble, and its COLVAR is reweighted for the free energy.

This runs every replica in one process, which suits a CPU or a small system. For large systems on GPUs, run one MPI
rank per replica (plumm.MPIReplicaExchange, under CUDA MPS): see docs/replica_exchange.md.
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
parser.add_argument("--steps", type=int, default=250_000, help="MD steps per replica")
parser.add_argument("--platform", help="OpenMM platform (default: the fastest available)")
parser.add_argument("--output", type=Path, default=Path("output-hrex"))
args = parser.parse_args()
platform = mm.Platform.getPlatformByName(args.platform) if args.platform else max(
    (mm.Platform.getPlatform(i) for i in range(mm.Platform.getNumPlatforms())), key=lambda p: p.getSpeed())

pdb = app.PDBFile(str(files("plumm").joinpath("data/alanine-dipeptide.pdb")))
forcefield = app.ForceField("amber14-all.xml")
simulations, stacks = [], []
for r, temp_max in enumerate([None, 350, 400, 450]):
    # One System per replica: a bias belongs to the System it was built on.
    system = forcefield.createSystem(pdb.topology, nonbondedMethod=app.NoCutoff, constraints=app.HBonds,
                                     hydrogenMass=3*unit.amu)
    phi = plumm.Variable(cvpack.Torsion(4, 6, 8, 14, name="phi"), 0.35, -math.pi, math.pi, 129)
    biases = [plumm.OPESExplore(system, [phi], temperature=300, barrier=30, pace=500, report_interval=500,
                                output_dir=args.output/f"replica{r}/opes")]
    if temp_max:
        biases.append(plumm.OPESExpanded(system, plumm.MultiThermal(temp_max=temp_max), temperature=300, pace=100,
                                         output_dir=args.output/f"replica{r}/opesX", backend="device"))
    integrator = mm.LangevinMiddleIntegrator(300*unit.kelvin, 1/unit.picosecond, 0.004*unit.picoseconds)
    integrator.setRandomNumberSeed(r+1)
    simulation = app.Simulation(pdb.topology, system, integrator, platform)
    simulation.context.setPositions(pdb.positions)
    simulation.context.setVelocitiesToTemperature(300*unit.kelvin, r+1)
    simulations.append(simulation)
    stacks.append(plumm.BiasStack(biases))  # several biases on one replica, as one plumed.dat

with plumm.ReplicaExchange(simulations, stacks, temperature=300, exchange_interval=1000, seed=1,
                           output_dir=args.output, bias_order="plumed") as hrex:
    hrex.step(args.steps)
    print("exchange acceptance per neighbour pair:", np.round(hrex.acceptance, 2))

colvar = args.output/"replica0/opes/COLVAR"
rows, blocks = len(np.loadtxt(colvar)), 5
start = rows//10
if rows-start < 2*blocks:
    print(f"{rows} COLVAR rows: too short a run for a block-averaged estimate")
    raise SystemExit(0)
trajectory = plumm.TrajectoryReweighting.from_colvar(colvar, ["phi"], temperature=300, start=start,
                                                     stop=start+(rows-start)//blocks*blocks)
p = trajectory.mean((trajectory.values[:, 0] > 0).astype(float), blocks=blocks)
if 0 < p.value < 1:
    print(f"replica 0: F(phi > 0) - F(phi < 0) = {-0.0083144626*300*math.log(p.value/(1-p.value)):.1f} kJ/mol "
          f"(P(phi > 0) = {p.value:.3f} +/- {p.standard_error:.3f})")
else:
    print("replica 0 has not crossed phi = 0 yet: run longer for a free-energy difference")
