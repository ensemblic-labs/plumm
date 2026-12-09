"""PLUMED's switching-function CVs (COORDINATION, CONTACTMAP) as OpenMM CVs."""

import os
import shutil
import subprocess

import cvpack
import numpy as np
import openmm as mm
from openmm import app, unit
import pytest

from plumm import Center, ContactMap, Coordination, Metadynamics, RationalSwitch, Variable
from plumm.io import read_table
from plumm.switching import _SwitchingCV, _SwitchingKernel
from conftest import require_native

N = 40
BOX = 2.0
TRICLINIC = np.array([[BOX, 0, 0], [0.6, BOX, 0], [-0.5, 0.8, BOX]])


def configuration(seed=1):
    """A chain (atoms 0-9, 0.38 nm steps) in a box of scattered atoms."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(0, BOX, (N, 3))
    steps = rng.normal(size=(9, 3))
    x[1:10] = x[0]+np.cumsum(0.38*steps/np.linalg.norm(steps, axis=1)[:, None], axis=0)
    return x


def chain_center():
    return Center(range(10))


# Each case: a CV factory and its PLUMED input (atoms from 1), defining the CV "cv".
CASES = {
    "coordination-ab": (lambda: Coordination(range(5), range(10, N), switch=RationalSwitch(0.4, nn=6, mm=8)),
                        "cv: COORDINATION GROUPA=1-5 GROUPB=11-40 SWITCH={RATIONAL R_0=0.4 NN=6 MM=8}"),
    "coordination-a-fixed": (lambda: Coordination(range(10, 30), switch=RationalSwitch(0.5)),
                             "cv: COORDINATION GROUPA=11-30 SWITCH={RATIONAL R_0=0.5}"),
    "coordination-pair-d0": (lambda: Coordination(range(10, 20), range(20, 30), pair=True,
                                                  switch=RationalSwitch(0.3, d_0=0.1, nn=6, mm=8)),
                             "cv: COORDINATION GROUPA=11-20 GROUPB=21-30 PAIR SWITCH={RATIONAL R_0=0.3 D_0=0.1 NN=6 MM=8}"),
    "bubble": (lambda: Coordination([chain_center()], range(10, N), switch=RationalSwitch(0.4, nn=2, mm=6)),
               "c: CENTER ATOMS=1-10\ncv: COORDINATION GROUPA=c GROUPB=11-40 SWITCH={RATIONAL D_0=0.0 R_0=0.4 NN=2 MM=6}"),
    "dmax": (lambda: Coordination([5], range(10, N), switch=RationalSwitch(0.35, nn=6, mm=10, d_max=0.8)),
             "cv: COORDINATION GROUPA=6 GROUPB=11-40 SWITCH={RATIONAL D_0=0.0 R_0=0.35 NN=6 MM=10 D_MAX=0.8}"),
    "hlda": (lambda: ContactMap([(2, 12), (13, 4), (5, 20), (5, 21), (8, 22), (7, 8)],
                                [RationalSwitch(0.3, nn=6, mm=8)]*4+[RationalSwitch(0.15, 0.08, 6, 8),
                                                                    RationalSwitch(0.12, 0.17, 6, 8)],
                                weights=[0.6188, 0.5975, 0.5045, -0.0708, 0.0217, 0.0140]),
             "\n".join(f"d{k+1}: CONTACTMAP ATOMS1={a},{b} SWITCH={{RATIONAL R_0={r} D_0={d} NN=6 MM=8}}"
                       for k, (a, b, r, d) in enumerate([(3, 13, 0.3, 0.0), (14, 5, 0.3, 0.0), (6, 21, 0.3, 0.0),
                                                         (6, 22, 0.3, 0.0), (9, 23, 0.15, 0.08), (8, 9, 0.12, 0.17)]))
             + "\ncv: COMBINE ARG=d1.contact-1,d2.contact-1,d3.contact-1,d4.contact-1,d5.contact-1,d6.contact-1 "
               "COEFFICIENTS=0.6188,0.5975,0.5045,-0.0708,0.0217,0.0140 PERIODIC=NO"),
    "contactmap-sum": (lambda: ContactMap([(0, 11), (chain_center(), 15), (3, 30)], RationalSwitch(0.5, nn=8, mm=12),
                                          weights=[0.5, 1.0, 2.0], references=[0.1, 0.2, 0.3]),
                       "c: CENTER ATOMS=1-10\ncv: CONTACTMAP ATOMS1=1,12 ATOMS2=c,16 ATOMS3=4,31 "
                       "SWITCH={RATIONAL R_0=0.5 NN=8 MM=12} WEIGHT1=0.5 WEIGHT2=1.0 WEIGHT3=2.0 "
                       "REFERENCE1=0.1 REFERENCE2=0.2 REFERENCE3=0.3 SUM"),
    "contactmap-cmdist": (lambda: ContactMap([(0, 11), (3, 30)], RationalSwitch(0.5, nn=6, mm=12),
                                             weights=[0.5, 2.0], references=[0.1, 0.3], cmdist=True),
                          "cv: CONTACTMAP ATOMS1=1,12 ATOMS2=4,31 SWITCH={RATIONAL R_0=0.5 NN=6 MM=12} "
                          "WEIGHT1=0.5 WEIGHT2=2.0 REFERENCE1=0.1 REFERENCE2=0.3 CMDIST"),
}


def periodic_system(box, mass=1.0):
    system = mm.System()
    nonbonded = mm.NonbondedForce()
    for _ in range(N):
        system.addParticle(mass)
        nonbonded.addParticle(0, 0.1, 0)
    nonbonded.setNonbondedMethod(mm.NonbondedForce.CutoffPeriodic)
    nonbonded.setCutoffDistance(0.9)
    system.addForce(nonbonded)
    system.setDefaultPeriodicBoxVectors(*(mm.Vec3(*row) for row in box))
    return system


@pytest.fixture(params=["python", "native"])
def implementation(request, monkeypatch):
    if request.param == "native":
        require_native()
    monkeypatch.setattr(_SwitchingCV, "_use_native", request.param == "native")
    return request.param


def value_and_forces(cv, x, box, platform="Reference"):
    system = periodic_system(box)
    cv.addToSystem(system)
    properties = {"Precision": "double"} if platform == "CUDA" else {}
    c = mm.Context(system, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName(platform), properties)
    c.setPositions(x)
    state = c.getState(getForces=True, groups={cv.getForceGroup()})
    return cv.getValue(c).value_in_unit(cv.getUnit()), state.getForces(asNumpy=True).value_in_unit(
        unit.kilojoule_per_mole/unit.nanometer)


def test_rational_switch_matches_its_definition():
    r = np.linspace(0.01, 2, 400)
    for switch, nn, mm_ in [(RationalSwitch(0.3, nn=6, mm=8), 6, 8), (RationalSwitch(0.5), 6, 12),
                            (RationalSwitch(0.2, 0.1, 4, 10), 4, 10)]:
        x = (r-switch.d_0)/switch.r_0
        expected = np.where(x <= 0, 1.0, (1-x**nn)/(1-x**mm_))
        s, dfunc = switch.calculate(r)
        np.testing.assert_allclose(s, expected, rtol=1e-6, atol=1e-12)
        s2, dfunc2 = switch.calculate_sqr(r*r)
        np.testing.assert_allclose(s2, s, rtol=1e-12, atol=1e-15)
        np.testing.assert_allclose(dfunc2, dfunc, rtol=1e-9, atol=1e-12)
        numeric = (switch.calculate(r+1e-7)[0]-switch.calculate(r-1e-7)[0])/2e-7
        np.testing.assert_allclose(dfunc*r, numeric, rtol=1e-5, atol=1e-7)
    stretched = RationalSwitch(0.25, nn=6, mm=10, d_max=0.6)
    assert stretched.calculate(0.0)[0] == pytest.approx(1.0)
    assert stretched.calculate(0.6)[0] == pytest.approx(0.0, abs=1e-15)
    assert stretched.calculate(0.61)[0] == 0.0
    with pytest.raises(ValueError, match="decay"):
        RationalSwitch(0.3, nn=8, mm=6)
    with pytest.raises(ValueError, match="d_max"):
        RationalSwitch(0.3, d_0=0.2, d_max=0.1)


@pytest.mark.parametrize("case", sorted(CASES))
@pytest.mark.parametrize("box", ["cubic", "triclinic"])
def test_native_matches_python(case, box, platform_name):
    require_native()
    vectors = np.eye(3)*BOX if box == "cubic" else TRICLINIC
    x = configuration()
    make = CASES[case][0]
    try:
        _SwitchingCV._use_native = False
        v1, f1 = value_and_forces(make(), x, vectors)
    finally:
        _SwitchingCV._use_native = True
    v2, f2 = value_and_forces(make(), x, vectors, platform_name)
    assert v2 == pytest.approx(v1, rel=1e-12, abs=1e-13)
    np.testing.assert_allclose(f2, f1, atol=1e-8 if platform_name == "CUDA" else 1e-12)


@pytest.mark.parametrize("case", sorted(CASES))
def test_forces_are_minus_the_gradient(case, implementation, platform_name):
    x = configuration(seed=3)
    cv = CASES[case][0]()
    value, forces = value_and_forces(cv, x, TRICLINIC, platform_name)
    kernel = _SwitchingKernel(cv._terms, True)
    particles = cv._particles
    assert value == pytest.approx(kernel.evaluate(x[particles], TRICLINIC)[0], rel=1e-12, abs=1e-14)
    numeric = np.zeros((N, 3))
    for i in particles:
        for k in range(3):
            step = np.zeros((N, 3))
            step[i, k] = 1e-6
            numeric[i, k] = (kernel.evaluate((x+step)[particles], TRICLINIC)[0] -
                             kernel.evaluate((x-step)[particles], TRICLINIC)[0])/2e-6
    np.testing.assert_allclose(-forces, numeric, atol=2e-7)


def test_points_pairs_and_validation():
    cv = Coordination(range(4), switch=RationalSwitch(0.3))
    assert len(cv._terms["pair_switches"]) == 6  # i < j only
    cv = Coordination([0, 1, chain_center()], [1, 2, chain_center()], switch=RationalSwitch(0.3))
    assert len(cv._terms["pair_switches"]) == 9-2  # the same point twice is skipped
    cv = ContactMap([(0, 1), (2, 3)], [RationalSwitch(0.3), RationalSwitch(0.3)])
    assert cv._terms["switches"] == [[0.3, 0.0, 6, 0, 0.0]]  # identical switching functions are shared
    with pytest.raises(ValueError, match="equal size"):
        Coordination([0, 1], [2], switch=RationalSwitch(0.3), pair=True)
    with pytest.raises(ValueError, match="one entry per contact"):
        ContactMap([(0, 1)], [RationalSwitch(0.3)]*2)
    with pytest.raises(ValueError, match="distinct"):
        Center([1, 1])


def test_minimum_image_and_whole_centres(implementation, platform_name):
    """Shifting atoms by lattice vectors changes nothing, including atoms of a centre split across the box."""
    x = configuration()
    rng = np.random.default_rng(5)
    shifted = x+rng.integers(-2, 3, (N, 3)) @ TRICLINIC
    for name in ("bubble", "contactmap-sum", "coordination-ab"):
        make = CASES[name][0]
        v1, f1 = value_and_forces(make(), x, TRICLINIC, platform_name)
        v2, f2 = value_and_forces(make(), shifted, TRICLINIC, platform_name)
        assert v2 == pytest.approx(v1, rel=1e-11)
        np.testing.assert_allclose(f2, f1, atol=1e-8)


@pytest.mark.parametrize("backend", ["host", "device"])
def test_serializes_and_drives_a_bias(tmp_path, implementation, platform_name, backend):
    if backend == "device":
        require_native()
    x = configuration()
    cv = CASES["bubble"][0]()
    clone = mm.XmlSerializer.deserialize(mm.XmlSerializer.serialize(cv))
    assert clone.usesPeriodicBoundaryConditions()
    expected = value_and_forces(CASES["bubble"][0](), x, TRICLINIC)[0]
    system = periodic_system(TRICLINIC, mass=0.0)  # Massless: the configuration stays put.
    with Metadynamics(system, [Variable(cv, 0.1, 0.0, 30.0)], height=1.0, pace=1, report_interval=1,
                      output_dir=tmp_path, backend=backend) as bias:
        sim = app.Simulation(app.Topology(), system, mm.VerletIntegrator(0.001),
                             mm.Platform.getPlatformByName(platform_name))
        sim.context.setPositions(x)
        bias.step(sim, 3)
    _, _, hills = read_table(tmp_path/"HILLS")
    np.testing.assert_allclose(hills[:, 1], expected, rtol=1e-6)  # CUDA: mixed precision


def write_trajectory(path, frames, box):
    with open(path, "w") as f:
        for x in frames:
            f.write(f"{N}\n{' '.join(f'{v:.12f}' for v in box.ravel())}\n"
                    + "".join(f"X {p[0]:.12f} {p[1]:.12f} {p[2]:.12f}\n" for p in x))


def plumed_driver(tmp_path, frames, box, definition):
    executable = shutil.which("plumed")
    assert executable, "PLUMM_TEST_PLUMED requested but no plumed executable found"
    write_trajectory(tmp_path/"trajectory.xyz", frames, box)
    (tmp_path/"plumed.dat").write_text(definition+"\nRESTRAINT ARG=cv AT=0 KAPPA=0 SLOPE=1\n"
                                       "PRINT ARG=cv FILE=COLVAR FMT=%.14f\n")
    subprocess.run([executable, "driver", "--ixyz", "trajectory.xyz", "--length-units", "nm",
                    "--dump-forces", "forces", "--dump-forces-fmt", "%.14f"],
                   cwd=tmp_path, check=True, capture_output=True, text=True)
    values = np.loadtxt(tmp_path/"COLVAR", comments="#", ndmin=2)[:, 1]
    blocks = (tmp_path/"forces").read_text().split("\n")
    forces = [np.array([[float(v) for v in row.split()[1:]] for row in blocks[k*(N+2)+2:(k+1)*(N+2)]])
              for k in range(len(frames))]
    return values, forces


def oracle_frames():
    frames = [configuration(seed) for seed in range(4)]
    # Contacts at x = 1 (r = r_0) and just off it, where PLUMED switches to its expansion; and at D_0.
    x = configuration(9)
    x[12] = x[2]+[0.3, 0, 0]
    x[4] = x[13]+[0, 0.3*(1+3e-6), 0]
    x[30] = x[3]+[0, 0, 0.5*(1-2e-6)]
    x[22] = x[8]+[0.05, 0, 0]
    frames.append(x)
    return frames


@pytest.mark.plumed
@pytest.mark.skipif(os.getenv("PLUMM_TEST_PLUMED") != "1", reason="Set PLUMM_TEST_PLUMED=1 for external oracle")
@pytest.mark.parametrize("case", sorted(CASES))
@pytest.mark.parametrize("box", ["cubic", "triclinic"])
def test_matches_plumed(tmp_path, case, box, implementation, platform_name):
    make, definition = CASES[case]
    vectors = np.eye(3)*BOX if box == "cubic" else TRICLINIC
    frames = oracle_frames()
    values, forces = plumed_driver(tmp_path, frames, vectors, definition)
    for x, value, expected in zip(frames, values, forces):
        v, f = value_and_forces(make(), x, vectors, platform_name)
        assert v == pytest.approx(value, abs=1e-12, rel=1e-11)
        np.testing.assert_allclose(f, expected, atol=1e-8 if platform_name == "CUDA" else 1e-11, rtol=1e-9)


@pytest.mark.plumed
@pytest.mark.skipif(os.getenv("PLUMM_TEST_PLUMED") != "1", reason="Set PLUMM_TEST_PLUMED=1 for external oracle")
def test_cvpack_radius_of_gyration_is_plumed_gyration(tmp_path):
    """GYRATION TYPE=RADIUS (no MASS_WEIGHTED) is CVPack's RadiusOfGyration of a whole molecule."""
    frames = oracle_frames()[:4]  # The last one breaks the chain, which PLUMED would rebuild.
    values, forces = plumed_driver(tmp_path, frames, np.eye(3)*BOX, "cv: GYRATION TYPE=RADIUS ATOMS=1-10")
    for x, value, expected in zip(frames, values, forces):
        v, f = value_and_forces(cvpack.RadiusOfGyration(range(10)), x, np.eye(3)*BOX)
        assert v == pytest.approx(value, rel=1e-11)
        np.testing.assert_allclose(f, expected, atol=1e-11)


def test_water_reordering_on_the_device(platform_name):
    """Atoms of a periodic switching sum may be reordered and wrapped by the platform (CUDA reorders molecules,
    identical ones included): the device values still match a Python evaluation at the downloaded positions."""
    require_native()
    if platform_name != "CUDA":
        pytest.skip("atom reordering is a CUDA feature")
    forcefield = app.ForceField("amber14/tip3p.xml")
    modeller = app.Modeller(app.Topology(), [])
    modeller.addSolvent(forcefield, boxSize=mm.Vec3(2.4, 2.4, 2.4)*unit.nanometer)
    system = forcefield.createSystem(modeller.topology, nonbondedMethod=app.PME, nonbondedCutoff=0.9*unit.nanometer,
                                     constraints=app.HBonds)
    oxygens = [a.index for a in modeller.topology.atoms() if a.element.symbol == "O"]
    def cvs():
        return [Coordination([Center(oxygens[:4])], oxygens[4:], switch=RationalSwitch(0.4, nn=2, mm=6)),
                ContactMap([(oxygens[10], oxygens[50]), (oxygens[20], Center(oxygens[30:33]))],
                           RationalSwitch(0.5, nn=6, mm=8), weights=[0.7, -0.2])]
    for cv in cvs():
        cv.addToSystem(system)
    integrator = mm.LangevinMiddleIntegrator(300, 1, 0.002)
    integrator.setIntegrationForceGroups({0})
    simulation = app.Simulation(modeller.topology, system, integrator, mm.Platform.getPlatformByName("CUDA"),
                                {"Precision": "double"})
    simulation.context.setPositions(modeller.positions)
    simulation.minimizeEnergy(maxIterations=200)
    added = cvs()
    groups = [f.getForceGroup() for f in system.getForces()[-2:]]
    for _ in range(4):
        simulation.step(1000)
        state = simulation.context.getState(getPositions=True)
        x = state.getPositions(asNumpy=True).value_in_unit(unit.nanometer)
        box = state.getPeriodicBoxVectors(asNumpy=True).value_in_unit(unit.nanometer)
        for cv, group in zip(added, groups):
            device = simulation.context.getState(getEnergy=True, groups={group}).getPotentialEnergy()
            expected = _SwitchingKernel(cv._terms, True).evaluate(x[cv._particles], box)[0]
            assert device.value_in_unit(unit.kilojoule_per_mole) == pytest.approx(expected, rel=1e-10)
