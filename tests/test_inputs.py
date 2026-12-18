"""GROMACS and Amber inputs (plumm.inputs) and PLUMED inputs (plumm.plumed_input)."""
from pathlib import Path
import re

import numpy as np
import openmm as mm
from openmm import app, unit
import pytest

import plumm
from plumm import BiasStack, OPESExplore, UpperWall
from plumm.inputs import from_amber, from_gromacs, read_mdin, read_mdp, whole_molecules
from plumm.plumed_input import PlumedInput, read_plumed

DATA = Path(__file__).parent/"data"

TOPOLOGY = """\
[ defaults ]
1 2 yes 0.5 0.8333

[ atomtypes ]
OW 8 15.9994 0.0 A 3.15061e-01 6.36386e-01
HW 1 1.008 0.0 A 0.0 0.0
CT 6 12.011 0.0 A 3.39967e-01 4.57730e-01

[ moleculetype ]
DIM 3

[ atoms ]
1 CT 1 DIM C1 1 0.0 12.011
2 CT 1 DIM C2 1 0.0 12.011

[ bonds ]
1 2 1 0.15 250000.0

#ifdef POSRES
[ position_restraints ]
1 1 1000 1000 1000
2 1 POSRES_FC POSRES_FC 0
#endif

[ moleculetype ]
SOL 2

[ atoms ]
1 OW 1 SOL OW 1 -0.834 15.9994
2 HW 1 SOL HW1 1 0.417 1.008
3 HW 1 SOL HW2 1 0.417 1.008

#ifndef FLEXIBLE
[ settles ]
1 1 0.09572 0.15139

[ exclusions ]
1 2 3
2 1 3
3 1 2
#else
[ bonds ]
1 2 1 0.09572 502416.0
1 3 1 0.09572 502416.0

[ angles ]
2 1 3 1 104.52 628.02
#endif

[ system ]
test

[ molecules ]
DIM 2
SOL 6
"""

def water(o):
    o = np.array(o)
    return [o, o+[0.09572, 0, 0], o+[-0.024, 0.0927, 0]]


def write_inputs(directory, wrapped=False):
    positions = [[0.5, 0.5, 0.5], [0.65, 0.5, 0.5], [1.5, 0.5, 0.5], [1.65, 0.5, 0.5]]
    for o in ([0.3, 1.2, 0.3], [0.9, 1.2, 0.3], [1.5, 1.2, 0.3], [0.3, 1.2, 0.9], [0.9, 1.2, 0.9], [1.5, 1.2, 0.9]):
        positions.extend(water(o))
    positions = np.array(positions)
    if wrapped:  # the first water's hydrogens across the periodic boundary
        positions[4] = [0.01, 1.2, 0.3]
        positions[5] = [0.01+0.09572, 1.2, 0.3]
        positions[6] = [0.01-0.024+2.0, 1.2+0.0927, 0.3]
    lines = ["test", f"{len(positions)}"]
    names = ["C1", "C2"]*2+["OW", "HW1", "HW2"]*6
    for i, (name, p) in enumerate(zip(names, positions)):
        residue = "DIM" if i < 4 else "SOL"
        lines.append(f"{i//2+1 if i < 4 else (i-4)//3+3:5d}{residue:<5}{name:>5}{i+1:5d}{p[0]:8.3f}{p[1]:8.3f}{p[2]:8.3f}")
    lines.append("   2.00000   2.00000   2.00000")
    (directory/"system.top").write_text(TOPOLOGY)
    (directory/"system.gro").write_text("\n".join(lines)+"\n")
    return positions


def energy(setup, groups=None, platform="Reference"):
    simulation = setup.simulation(platform, velocities=False)
    return simulation.context.getState(getEnergy=True, groups=groups or 0xFFFFFFFF).getPotentialEnergy().value_in_unit(
        unit.kilojoule_per_mole)


def test_read_mdp(tmp_path):
    (tmp_path/"a.mdp").write_text("integrator = md ; comment\nREF_T = 300 300\n; nothing\nref_t_x = 1\n"
                                  "tau_t=0.1\n")
    assert read_mdp(tmp_path/"a.mdp") == {"integrator": "md", "ref-t": "300 300", "ref-t-x": "1", "tau-t": "0.1"}


def test_gromacs_water_and_settings(tmp_path):
    write_inputs(tmp_path)
    (tmp_path/"run.mdp").write_text("""
integrator = md
dt = 0.002
tcoupl = v-rescale
tc-grps = System
tau_t = 0.1
ref_t = 310
pcoupl = Parrinello-Rahman
ref_p = 2.0
constraints = h-bonds
coulombtype = PME
rvdw = 0.8
rcoulomb = 0.8
vdw-modifier = potential-shift
DispCorr = EnerPres
nsteps = 1234
gen_seed = 42
""")
    setup = from_gromacs(tmp_path/"system.top", tmp_path/"system.gro", tmp_path/"run.mdp")
    assert setup.temperature == 310 and setup.timestep == 0.002 and setup.friction == 1.0
    assert setup.steps == 1234 and setup.seed == 42 and setup.pressure == 2.0
    assert setup.system.getNumParticles() == 22 and setup.topology.getNumAtoms() == 22
    assert setup.system.getNumConstraints() == 6*3 + 0  # rigid water; the DIM bond is not to hydrogen
    forces = {type(f).__name__: f for f in setup.system.getForces()}
    nonbonded = forces["NonbondedForce"]
    assert nonbonded.getNonbondedMethod() == mm.NonbondedForce.PME
    assert nonbonded.getCutoffDistance().value_in_unit(unit.nanometer) == pytest.approx(0.8)
    assert nonbonded.getUseDispersionCorrection()
    barostat = forces["MonteCarloBarostat"]
    assert barostat.getDefaultPressure().value_in_unit(unit.bar) == pytest.approx(2.0)
    assert barostat.getDefaultTemperature().value_in_unit(unit.kelvin) == pytest.approx(310)
    assert np.allclose(np.array(setup.box.value_in_unit(unit.nanometer)), np.diag([2.0]*3))
    integrator = setup.integrator()
    assert isinstance(integrator, mm.LangevinMiddleIntegrator) and integrator.getRandomNumberSeed() == 42
    assert not any(isinstance(f, mm.CustomExternalForce) for f in setup.system.getForces())  # no POSRES
    assert any("MonteCarloBarostat" in n for n in setup.notes)


def test_gromacs_options_override_and_nve(tmp_path):
    write_inputs(tmp_path)
    (tmp_path/"run.mdp").write_text("integrator = md\ntcoupl = no\nref_t = 300\ncoulombtype = cut-off\n")
    setup = from_gromacs(tmp_path/"system.top", tmp_path/"system.gro", tmp_path/"run.mdp")
    assert isinstance(setup.integrator(), mm.VerletIntegrator)
    assert setup.pressure is None
    nonbonded = next(f for f in setup.system.getForces() if isinstance(f, mm.NonbondedForce))
    assert nonbonded.getNonbondedMethod() == mm.NonbondedForce.CutoffPeriodic
    setup = from_gromacs(tmp_path/"system.top", tmp_path/"system.gro", tmp_path/"run.mdp", temperature=280,
                         friction=2.0, pressure=1.0, barostat=False, constraints="all-bonds")
    assert setup.temperature == 280 and setup.friction == 2.0 and setup.pressure is None
    assert not any(isinstance(f, mm.MonteCarloBarostat) for f in setup.system.getForces())
    with pytest.raises(ValueError, match="coulombtype"):
        (tmp_path/"bad.mdp").write_text("coulombtype = user\n")
        from_gromacs(tmp_path/"system.top", tmp_path/"system.gro", tmp_path/"bad.mdp")
    with pytest.raises(ValueError, match="pcoupltype"):
        (tmp_path/"bad.mdp").write_text("pcoupl = berendsen\npcoupltype = semiisotropic\n")
        from_gromacs(tmp_path/"system.top", tmp_path/"system.gro", tmp_path/"bad.mdp")


def test_gromacs_position_restraints_follow_define(tmp_path):
    x = write_inputs(tmp_path)
    (tmp_path/"run.mdp").write_text("define = -DPOSRES -DPOSRES_FC=500\n")
    setup = from_gromacs(tmp_path/"system.top", tmp_path/"system.gro", tmp_path/"run.mdp")
    restraint = next(f for f in setup.system.getForces() if isinstance(f, mm.CustomExternalForce))
    assert restraint.getNumParticles() == 4  # two DIM molecules of two atoms each
    atoms = [restraint.getParticleParameters(i) for i in range(4)]
    assert [a[0] for a in atoms] == [0, 1, 2, 3]
    assert [tuple(a[1][:3]) for a in atoms] == [(1000, 1000, 1000), (500, 500, 0)]*2
    np.testing.assert_allclose(atoms[2][1][3:], x[2])
    # The restraint energy: 0.5 k dx^2 with atom 1 moved by 0.1 nm along x and atom 2 along z (k_z = 0)
    restraint.setForceGroup(7)
    simulation = setup.simulation("Reference", velocities=False)
    base = simulation.context.getState(getEnergy=True, groups={7}).getPotentialEnergy()
    assert base.value_in_unit(unit.kilojoule_per_mole) == pytest.approx(0, abs=1e-9)
    moved = np.array(setup.positions.value_in_unit(unit.nanometer))
    moved[0, 0] += 0.1
    moved[1, 2] += 0.3
    simulation.context.setPositions(moved)
    e = simulation.context.getState(getEnergy=True, groups={7}).getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
    assert e == pytest.approx(0.5*1000*0.1**2)
    # Without the define there is no restraint
    plain = from_gromacs(tmp_path/"system.top", tmp_path/"system.gro")
    assert not any(isinstance(f, mm.CustomExternalForce) for f in plain.system.getForces())
    assert plain.temperature == 300 and plain.notes == []


def test_gromacs_makes_molecules_whole(tmp_path):
    write_inputs(tmp_path, wrapped=True)
    setup = from_gromacs(tmp_path/"system.top", tmp_path/"system.gro")
    x = np.array(setup.positions.value_in_unit(unit.nanometer))
    assert np.linalg.norm(x[5]-x[4]) == pytest.approx(0.09572, abs=1e-3)
    assert np.linalg.norm(x[6]-x[4]) < 0.2
    raw = from_gromacs(tmp_path/"system.top", tmp_path/"system.gro", make_whole=False)
    assert np.linalg.norm(np.array(raw.positions.value_in_unit(unit.nanometer))[6]-x[4]) > 1.0
    # Cartesian check of whole_molecules for a triclinic box
    box = np.array([[2.0, 0, 0], [0.5, 2.0, 0], [0.3, 0.2, 2.0]])
    topology = app.Topology()
    chain = topology.addChain()
    residue = topology.addResidue("X", chain)
    a = topology.addAtom("A", app.Element.getBySymbol("C"), residue)
    b = topology.addAtom("B", app.Element.getBySymbol("C"), residue)
    topology.addBond(a, b)
    p = np.array([[0.1, 0.1, 0.1], [0.1, 0.1, 0.1]+box[0]-[0.2, 0, 0]])
    q = whole_molecules(topology, p, box)
    assert np.linalg.norm(q[1]-q[0]) < 0.3


def test_gromacs_copy_gives_independent_systems(tmp_path):
    write_inputs(tmp_path)
    setup = from_gromacs(tmp_path/"system.top", tmp_path/"system.gro")
    copy = setup.copy()
    assert copy.system is not setup.system and copy.system.getNumParticles() == 22
    assert energy(copy) == pytest.approx(energy(setup))


def test_gromacs_pdb_coordinates(tmp_path):
    write_inputs(tmp_path)
    gro = app.GromacsGroFile(str(tmp_path/"system.gro"))
    lines = ["CRYST1   20.000   20.000   20.000  90.00  90.00  90.00 P 1           1"]
    for i, p in enumerate(gro.getPositions(asNumpy=True).value_in_unit(unit.nanometer)):
        lines.append(f"ATOM  {i+1:5d}  X   RES A   1    {p[0]*10:8.3f}{p[1]*10:8.3f}{p[2]*10:8.3f}  1.00  0.00")
    (tmp_path/"system.pdb").write_text("\n".join(lines)+"\n")
    a = from_gromacs(tmp_path/"system.top", tmp_path/"system.gro")
    b = from_gromacs(tmp_path/"system.top", tmp_path/"system.pdb")
    np.testing.assert_allclose(b.positions.value_in_unit(unit.nanometer), a.positions.value_in_unit(unit.nanometer),
                               atol=1e-6)
    np.testing.assert_allclose(b.box.value_in_unit(unit.nanometer), a.box.value_in_unit(unit.nanometer))
    with pytest.raises(ValueError, match="atoms"):
        (tmp_path/"short.pdb").write_text("\n".join(lines[:-2])+"\n")
        from_gromacs(tmp_path/"system.top", tmp_path/"short.pdb")


# ---------------------------------------------------------------------------------------------------------------
# Amber


MDIN = """test
 &cntrl
  imin=0, nstlim=1000, dt=0.002, ! comment
  ntc=2, ntf=2, ntt=3, gamma_ln=2.0, temp0=310.0,
  ntb=0, igb=0, ig=7,
 /
"""


def test_read_mdin(tmp_path):
    (tmp_path/"md.in").write_text(MDIN)
    cntrl = read_mdin(tmp_path/"md.in")
    assert cntrl["dt"] == 0.002 and cntrl["gamma_ln"] == 2.0 and cntrl["ntc"] == 2 and cntrl["ig"] == 7


def test_amber_vacuum_matches_openmm(tmp_path):
    (tmp_path/"md.in").write_text(MDIN)
    setup = from_amber(DATA/"diala.prmtop", DATA/"diala.inpcrd", tmp_path/"md.in")
    assert setup.topology.getNumAtoms() == 22 and setup.box is None
    assert (setup.temperature, setup.timestep, setup.friction, setup.seed, setup.steps) == (310, 0.002, 2.0, 7, 1000)
    parm = app.AmberPrmtopFile(str(DATA/"diala.prmtop"))
    reference = parm.createSystem(nonbondedMethod=app.NoCutoff, constraints=app.HBonds)
    assert setup.system.getNumConstraints() == reference.getNumConstraints() > 0
    x = app.AmberInpcrdFile(str(DATA/"diala.inpcrd")).getPositions(asNumpy=True)
    context = mm.Context(reference, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("Reference"))
    context.setPositions(x)
    expected = context.getState(getEnergy=True).getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
    assert energy(setup) == pytest.approx(expected)
    assert isinstance(setup.integrator(), mm.LangevinMiddleIntegrator)


def test_amber_without_mdin_and_overrides():
    setup = from_amber(DATA/"diala.prmtop", DATA/"diala.inpcrd")
    assert (setup.temperature, setup.timestep, setup.friction) == (300, 0.004, 1.0)
    setup = from_amber(DATA/"diala.prmtop", DATA/"diala.inpcrd", temperature=350, constraints="none", hydrogen_mass=3, timestep=0.002)
    assert setup.temperature == 350 and setup.system.getNumConstraints() == 0


def test_amber_implicit_solvent_and_errors(tmp_path):
    (tmp_path/"md.in").write_text("x\n &cntrl\n ntb=0, igb=5, ntt=0, dt=0.001,\n /\n")
    setup = from_amber(DATA/"diala.prmtop", DATA/"diala.inpcrd", tmp_path/"md.in")
    assert any("GBSAOBC" in type(f).__name__ or "GB" in type(f).__name__ or "CustomGB" in type(f).__name__
               for f in setup.system.getForces())
    assert isinstance(setup.integrator(), mm.VerletIntegrator)
    (tmp_path/"md.in").write_text("x\n &cntrl\n ntr=1, restraintmask=':1', restraint_wt=1.0,\n /\n")
    with pytest.raises(ValueError, match="ntr"):
        from_amber(DATA/"diala.prmtop", DATA/"diala.inpcrd", tmp_path/"md.in")
    (tmp_path/"md.in").write_text("x\n &cntrl\n ntb=0, ntp=1,\n /\n")
    with pytest.raises(ValueError, match="periodic"):
        from_amber(DATA/"diala.prmtop", DATA/"diala.inpcrd", tmp_path/"md.in")


def test_amber_periodic_box_and_barostat(tmp_path):
    text = (DATA/"diala.inpcrd").read_text().rstrip("\n")+"\n  30.0000000  30.0000000  30.0000000  90.0000000  90.0000000  90.0000000\n"
    (tmp_path/"box.inpcrd").write_text(text)
    (tmp_path/"md.in").write_text("x\n &cntrl\n ntb=2, ntp=1, pres0=1.5, cut=9.0, ntc=3, temp0=300, ntt=3, gamma_ln=5,\n /\n")
    setup = from_amber(DATA/"diala.prmtop", tmp_path/"box.inpcrd", tmp_path/"md.in")
    assert np.allclose(np.array(setup.box.value_in_unit(unit.nanometer)), np.diag([3.0]*3))
    forces = {type(f).__name__: f for f in setup.system.getForces()}
    assert forces["NonbondedForce"].getNonbondedMethod() == mm.NonbondedForce.PME
    assert forces["NonbondedForce"].getCutoffDistance().value_in_unit(unit.nanometer) == pytest.approx(0.9)
    assert forces["MonteCarloBarostat"].getDefaultPressure().value_in_unit(unit.bar) == pytest.approx(1.5)
    assert setup.friction == 5.0 and setup.pressure == 1.5
    assert np.isfinite(energy(setup))


def test_parameter_file_defaults_are_the_engines(tmp_path):
    """Settings a parameter file leaves out take grompp's and sander's defaults, not PLUMM's no-file ones."""
    write_inputs(tmp_path)
    (tmp_path/"run.mdp").write_text("integrator = md\ntcoupl = no\nref-t = 300\n")
    setup = from_gromacs(tmp_path/"system.top", tmp_path/"system.gro", tmp_path/"run.mdp")
    nonbonded = next(f for f in setup.system.getForces() if isinstance(f, mm.NonbondedForce))
    assert setup.timestep == 0.001  # dt
    assert nonbonded.getNonbondedMethod() == mm.NonbondedForce.CutoffPeriodic  # coulombtype = Cut-off
    assert any("coulombtype cut-off" in note for note in setup.notes)
    text = (DATA/"diala.inpcrd").read_text().rstrip("\n")+"\n  30.0000000  30.0000000  30.0000000  90.0000000  90.0000000  90.0000000\n"
    (tmp_path/"box.inpcrd").write_text(text)
    (tmp_path/"md.in").write_text("x\n &cntrl\n ntb=1, ntt=3, temp0=300,\n /\n")
    setup = from_amber(DATA/"diala.prmtop", tmp_path/"box.inpcrd", tmp_path/"md.in")
    nonbonded = next(f for f in setup.system.getForces() if isinstance(f, mm.NonbondedForce))
    assert nonbonded.getCutoffDistance().value_in_unit(unit.nanometer) == pytest.approx(0.8)  # cut = 8 Å
    assert setup.timestep == 0.001 and setup.friction == 0.0  # dt; gamma_ln = 0
    assert any("gamma_ln = 0" in note for note in setup.notes)
    assert isinstance(setup.integrator(), mm.VerletIntegrator)
    plain = from_amber(DATA/"diala.prmtop", tmp_path/"box.inpcrd")
    nonbonded = next(f for f in plain.system.getForces() if isinstance(f, mm.NonbondedForce))
    assert nonbonded.getCutoffDistance().value_in_unit(unit.nanometer) == pytest.approx(1.0) and plain.friction == 1.0


# ---------------------------------------------------------------------------------------------------------------
# PLUMED


PLUMED = """\
rg: GYRATION ATOMS=1-22 NOPBC
c: COORDINATION GROUPA=1-5 GROUPB=10-20 SWITCH={RATIONAL R_0=0.3 D_MAX=1.0} NOPBC
UPPER_WALLS ARG=rg AT=0.6 KAPPA=500.0 LABEL=uwall
opes: OPES_METAD_EXPLORE ARG=rg SIGMA=0.02 PACE=10 BARRIER=30
...
opes2: OPES_METAD_EXPLORE
  ARG=c
  SIGMA=0.1
  PACE=20
  BARRIER=3
...
PRINT ARG=rg,c STRIDE=10 FILE=COLVAR
"""


def test_read_plumed_builds_cvs_walls_and_biases(tmp_path):
    setup = from_amber(DATA/"diala.prmtop", DATA/"diala.inpcrd")
    (tmp_path/"plumed.dat").write_text(PLUMED)
    result = read_plumed(tmp_path/"plumed.dat", setup, tmp_path/"out", grids={"rg": (0.1, 1.3, 241), "c": (-0.5, 12, 126)},
                         wall_bounds={"rg": (0.0, 2.0)}, backend="host")
    assert isinstance(result, PlumedInput)
    cvs, biases, walls = result
    assert set(cvs) == {"rg", "c"} and set(walls) == {"uwall"}
    assert [type(b) for b in biases] == [OPESExplore, OPESExplore] and result.skipped == []
    assert isinstance(walls["uwall"], UpperWall)
    simulation = setup.simulation("Reference")
    stack = BiasStack(biases)
    simulation.step(1)  # the walls are in the System and the System runs
    stack.close()


def test_read_plumed_errors_and_cvs_only(tmp_path):
    setup = from_amber(DATA/"diala.prmtop", DATA/"diala.inpcrd")
    path = tmp_path/"plumed.dat"
    path.write_text(PLUMED)
    with pytest.raises(ValueError, match="grids"):
        read_plumed(path, setup.system, tmp_path/"out", temperature=300, wall_bounds={"rg": (0, 2)})
    with pytest.raises(ValueError, match="wall_bounds"):
        read_plumed(path, setup.system, tmp_path/"out", temperature=300)
    with pytest.raises(ValueError, match="directory"):
        read_plumed(path, setup.system, temperature=300)
    path.write_text("t: TORSION ATOMS=1,2,3,4\n")
    with pytest.raises(ValueError, match="unsupported PLUMED action TORSION"):
        read_plumed(path, setup, tmp_path/"out")
    path.write_text("rg: GYRATION ATOMS=1-22\nopes: OPES_METAD_EXPLORE ARG=rg SIGMA=0.02 PACE=10 BARRIER=30\n")
    cvs, biases, walls = read_plumed(path, setup.system, biases=False)
    assert list(cvs) == ["rg"] and biases == [] and walls == {}


def test_read_plumed_grid_must_reach_past_the_walls(tmp_path):
    from plumm.plumed_input import WALL_GRID_ENERGY, wall_reach
    setup = from_amber(DATA/"diala.prmtop", DATA/"diala.inpcrd")
    path = tmp_path/"plumed.dat"
    path.write_text(PLUMED)
    reach = 0.6+(WALL_GRID_ENERGY/500)**0.5  # uwall: AT=0.6 KAPPA=500
    assert wall_reach(0.6, 500, upper=True) == pytest.approx(reach)
    with pytest.raises(ValueError, match=rf"uwall: the OPES grid of rg \(0.1 to 1\) must reach {reach:.4g}.*max"):
        read_plumed(path, setup, tmp_path/"out", grids={"rg": (0.1, 1.0, 181), "c": (-0.5, 12, 126)},
                    wall_bounds={"rg": (0.0, 2.0)}, backend="host")
    lower = PLUMED.replace("UPPER_WALLS ARG=rg AT=0.6 KAPPA=500.0", "LOWER_WALLS ARG=rg AT=0.3 KAPPA=5000 EXP=2 OFFSET=0.05")
    path.write_text(lower)
    reach = 0.3+0.05-(WALL_GRID_ENERGY/5000)**0.5
    assert wall_reach(0.3, 5000, upper=False, offset=0.05) == pytest.approx(reach)
    with pytest.raises(ValueError, match=rf"uwall: the OPES grid of rg \(0.2 to 1\) must reach {reach:.4g}.*min"):
        read_plumed(path, setup, tmp_path/"out", grids={"rg": (0.2, 1.0, 161), "c": (-0.5, 12, 126)},
                    wall_bounds={"rg": (0.0, 2.0)}, backend="host")
    read_plumed(path, setup, tmp_path/"out2", grids={"rg": (0.1, 1.0, 181), "c": (-0.5, 12, 126)},
                wall_bounds={"rg": (0.0, 2.0)}, backend="host").biases[0].close()
    # a wall on a CV that no OPES grid covers is not checked
    path.write_text(PLUMED.replace("ARG=rg SIGMA=0.02", "ARG=c SIGMA=0.02"))
    read_plumed(path, setup, tmp_path/"out3", grids={"c": (-0.5, 12, 126)}, wall_bounds={"rg": (0.0, 2.0)},
                backend="host")


@pytest.mark.parametrize("text, message", [
    ("rg: GYRATION ATOMS=1-22\nopes: OPES_METAD_EXPLORE ARG=rg PACE=10 BARRIER=30\n", "SIGMA=ADAPTIVE"),
    ("rg: GYRATION ATOMS=1-22\nopes: OPES_METAD_EXPLORE ARG=rg SIGMA=ADAPTIVE PACE=10 BARRIER=30\n", "SIGMA=ADAPTIVE"),
    ("rg: GYRATION ATOMS=1-22\nopes: OPES_METAD_EXPLORE ARG=rg SIGMA=0.02 BARRIER=30\n",
     "opes: OPES_METAD_EXPLORE needs PACE="),
    ("rg: GYRATION ATOMS=1-22\nUPPER_WALLS ARG=rg AT=0.6 LABEL=uwall\n", "uwall: UPPER_WALLS needs KAPPA="),
    ("rg: GYRATION ATOMS=1-22\nrh: GYRATION ATOMS=1-10\nUPPER_WALLS ARG=rg,rh AT=0.6,0.6 KAPPA=5,5 LABEL=uwall\n",
     "one ARG per UPPER_WALLS"),
    ("rg: GYRATION NOPBC\n", "rg: GYRATION needs ATOMS="),
])
def test_read_plumed_names_what_an_action_lacks(tmp_path, text, message):
    setup = from_amber(DATA/"diala.prmtop", DATA/"diala.inpcrd")
    (tmp_path/"plumed.dat").write_text(text)
    with pytest.raises(ValueError, match=re.escape(message)):
        read_plumed(tmp_path/"plumed.dat", setup, tmp_path/"out", grids={"rg": (0.1, 1.0, 181)},
                    wall_bounds={"rg": (0, 2), "rh": (0, 2)}, backend="host")


def test_read_plumed_rmsd_type_and_expanded_report(tmp_path):
    """RMSD without TYPE is PLUMED's TYPE=SIMPLE; report sets an OPES_EXPANDED's stride too."""
    setup = from_amber(DATA/"diala.prmtop", DATA/"diala.inpcrd")
    atoms = list(setup.topology.atoms())[:4]
    positions = setup.positions.value_in_unit(unit.angstrom)
    (tmp_path/"ref.pdb").write_text("".join(
        f"ATOM  {a.index+1:5d} {a.name:<4s} {a.residue.name:3s} A{1:4d}    {positions[a.index][0]:8.3f}"
        f"{positions[a.index][1]:8.3f}{positions[a.index][2]:8.3f}  1.00  1.00\n" for a in atoms)+"END\n")
    (tmp_path/"plumed.dat").write_text("r: RMSD REFERENCE=ref.pdb\nene: ENERGY\n"
                                       "ecv: ECV_MULTITHERMAL ARG=ene TEMP_MAX=350\nopesX: OPES_EXPANDED ARG=ecv.* PACE=50\n")
    result = read_plumed(tmp_path/"plumed.dat", setup, tmp_path/"out", report={"opesX": 500}, backend="host")
    assert result.cvs["r"]._args["type"] == "simple"
    assert result.biases[0].report_interval == 500 and result.biases[0].pace == 50


def test_default_amber_4fs_has_repartitioned_hydrogens():
    setup = from_amber(DATA/"diala.prmtop", DATA/"diala.inpcrd")
    assert setup.timestep == 0.004
    hydrogens = [a.index for a in setup.topology.atoms() if a.element.symbol == 'H']
    assert hydrogens
    assert all(setup.system.getParticleMass(i).value_in_unit(unit.dalton) == pytest.approx(3.0)
               for i in hydrogens)
    with pytest.raises(ValueError, match='constraints'):
        from_amber(DATA/"diala.prmtop", DATA/"diala.inpcrd", constraints='none')


@pytest.mark.parametrize("option", ["UPDATE_UNTIL=10", "RESTART=YES", "NLIST"])
def test_reject_unimplemented_explore_options(tmp_path, option):
    path = tmp_path / "plumed.dat"
    path.write_text("rg: GYRATION ATOMS=1-22\nopes: OPES_METAD_EXPLORE ARG=rg SIGMA=.1 PACE=10 BARRIER=30 " + option + "\n")
    with pytest.raises(ValueError, match="unsupported OPES_METAD_EXPLORE"):
        read_plumed(path, None, biases=False)


@pytest.mark.parametrize("option", ["UPDATE_UNTIL=10", "RESTART=YES"])
def test_reject_unimplemented_expanded_options(tmp_path, option):
    path = tmp_path / "plumed.dat"
    path.write_text("ene: ENERGY\necv: ECV_MULTITHERMAL ARG=ene TEMP_MAX=600\nx: OPES_EXPANDED ARG=ecv.* PACE=10 " + option + "\n")
    with pytest.raises(ValueError, match="unsupported OPES_EXPANDED"):
        read_plumed(path, None, biases=False)


def test_accept_output_file_options_of_the_oneopes_inputs(tmp_path):
    """The authors' OneOPES inputs name kernel, state and DeltaFs files and ask for CALC_WORK: output only."""
    path = tmp_path / "plumed.dat"
    path.write_text("rg: GYRATION ATOMS=1-22\nene: ENERGY\n"
                    "opes: OPES_METAD_EXPLORE ARG=rg SIGMA=.1 FILE=Kernels.data STATE_RFILE=compressed.Kernels "
                    "STATE_WFILE=compressed.Kernels PACE=10 BARRIER=30\n"
                    "ecv: ECV_MULTITHERMAL ARG=ene TEMP_MAX=600\n"
                    "opesX: OPES_EXPANDED ARG=ecv.* FILE=DeltaFs.data PACE=10 CALC_WORK\n")
    setup = from_amber(DATA/"diala.prmtop", DATA/"diala.inpcrd")
    out = tmp_path / "out"
    result = read_plumed(path, setup.system, out, temperature=300, grids={"rg": (0.1, 1.0, 181)}, backend="host")
    assert [b.label for b in result.biases] == ["opes", "opesX"]
