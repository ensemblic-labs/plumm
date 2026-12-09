"""Reproducible tiny examples. CV definitions always come from CVPack."""

from importlib.resources import files
import math

import cvpack
import numpy as np
import openmm as mm
from openmm import app, unit

from .variables import Variable


def oscillator():
    """Two 12 Da particles joined by a 1000 kJ/mol/nm² bond at 0.3 nm.

    No constraint on the biased bond. This is a 3D radial oscillator: its
    distance PMF includes -2*kT*log(r), not just the harmonic bond energy.
    """
    system = mm.System()
    for _ in range(2):
        system.addParticle(12)
    bond = mm.HarmonicBondForce()
    bond.addBond(0, 1, 0.3, 1000)
    system.addForce(bond)
    topology = app.Topology()
    residue = topology.addResidue("OSC", topology.addChain())
    a = topology.addAtom("C1", app.element.carbon, residue)
    b = topology.addAtom("C2", app.element.carbon, residue)
    topology.addBond(a, b)
    variables = [Variable(cvpack.Distance(0, 1, name="r"), 0.025, 0.01, 1.5, 600)]
    positions = np.array([[0, 0, 0], [0.3, 0, 0]])*unit.nanometer
    return topology, system, positions, variables


def alanine(hydrogen_mass=3.0):
    """22-atom ACE–ALA–NME in vacuum; Amber14, HBonds, phi/psi CVPack torsions."""
    pdb = app.PDBFile(str(files("plumm").joinpath("data/alanine-dipeptide.pdb")))
    system = app.ForceField("amber14-all.xml").createSystem(
        pdb.topology, nonbondedMethod=app.NoCutoff, constraints=app.HBonds,
        hydrogenMass=None if hydrogen_mass is None else hydrogen_mass*unit.amu)
    variables = [
        Variable(cvpack.Torsion(4, 6, 8, 14, name="phi"), 0.35, -math.pi, math.pi, 129),
        Variable(cvpack.Torsion(6, 8, 14, 16, name="psi"), 0.35, -math.pi, math.pi, 129),
    ]
    return pdb.topology, system, pdb.positions, variables


def build(name):
    if name == "oscillator":
        return oscillator()
    if name == "alanine":
        return alanine()
    raise ValueError(f"Unknown example {name}")
