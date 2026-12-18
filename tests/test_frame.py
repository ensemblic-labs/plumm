"""CVs in the frame of PLUMED's FIT_TO_TEMPLATE TYPE=OPTIMAL (FrameDistance, FrameCoordination)."""

import os
import shutil
import subprocess

import cvpack
import numpy as np
import openmm as mm
from openmm import app, unit
import pytest

from plumm import (BiasStack, Center, FittedFrame, FrameCoordination, FrameDistance, Metadynamics, OPESExplore,
                   RationalSwitch, UpperWall, Variable)
from plumm.frame import _FrameCV, _FrameCVKernel, _FrameKernel
from plumm.io import read_table
from conftest import require_native

N = 40
BOX = 3.0
TRICLINIC = np.array([[BOX, 0, 0], [0.7, BOX, 0], [-0.6, 0.9, BOX]])
FUNNEL = "(sqrt(x*x+y*y)+0.5*(-1.6+z))*step(-z+1.2)+(sqrt(x*x+y*y)-0.2)*step(z-1.2)"


def configuration(seed=1):
    """A 12-atom template chain (atoms 0-11), a 3-atom ligand (12-14) and scattered atoms."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(0, BOX, (N, 3))
    x[:12] = 1.5+np.cumsum(rng.normal(scale=0.15, size=(12, 3)), axis=0)
    x[12:15] = x[5]+[0.4, 0.2, -0.3]+rng.normal(scale=0.08, size=(3, 3))
    return x


def template(seed=1):
    """A reference for the template: the chain perturbed and rotated, with occupancy weights (Å in the PDB)."""
    rng = np.random.default_rng(seed+100)
    x = configuration(seed)[:12]
    ref = x+rng.normal(scale=0.08, size=(12, 3))
    theta = 0.5
    rotation = np.array([[np.cos(theta), -np.sin(theta), 0], [np.sin(theta), np.cos(theta), 0], [0, 0, 1]])
    ref = (ref-ref.mean(0)) @ rotation.T+[1.4, 1.6, 1.5]
    return np.round(ref*10, 3)/10, np.round(rng.uniform(0.5, 1.5, 12), 2)


def write_template(path):
    ref, weights = template()
    lines = [f"ATOM  {i+1:5d}  CA  ALA A{i+1:4d}    {p[0]:8.3f}{p[1]:8.3f}{p[2]:8.3f}{weights[i]:6.2f}{1.0:6.2f}"
             for i, p in enumerate(ref*10)]
    path.write_text("\n".join(lines)+"\nEND\n")


def frame():
    ref, weights = template()
    return FittedFrame(ref, range(12), weights)


V1, V9 = (1.2, 1.5, 1.3), (1.9, 1.1, 1.7)
PLUMED_HEAD = ("FIT_TO_TEMPLATE STRIDE=1 REFERENCE=fit.pdb TYPE=OPTIMAL\nv1: FIXEDATOM AT=1.2,1.5,1.3\n"
               "v9: FIXEDATOM AT=1.9,1.1,1.7\nlig: CENTER ATOMS=13,14,15\nd1: DISTANCE ATOMS=v1,lig COMPONENTS\n")
CASES = {
    "z": (lambda: FrameDistance(frame(), V1, Center([12, 13, 14]), "z"), "cv: COMBINE ARG=d1.z PERIODIC=NO"),
    "radius": (lambda: FrameDistance(frame(), V1, Center([12, 13, 14]), "sqrt(x*x+y*y)"),
               "cv: MATHEVAL ARG=d1.x,d1.y VAR=x,y FUNC=sqrt(x*x+y*y) PERIODIC=NO"),
    "funnel": (lambda: FrameDistance(frame(), V1, Center([12, 13, 14]), FUNNEL),
               "radius: MATHEVAL ARG=d1.x,d1.y VAR=x,y FUNC=sqrt(x*x+y*y) PERIODIC=NO\n"
               "cv: MATHEVAL ARG=radius,d1.z VAR=r,z FUNC=(r+0.5*(-1.6+z))*step(-z+1.2)+(r-0.2)*step(z-1.2) "
               "PERIODIC=NO"),
    "atom": (lambda: FrameDistance(frame(), V9, 20, "x+2*y-z"),
             "d9: DISTANCE ATOMS=v9,21 COMPONENTS\ncv: COMBINE ARG=d9.x,d9.y,d9.z COEFFICIENTS=1,2,-1 PERIODIC=NO"),
    "coordination": (lambda: FrameCoordination(frame(), V9, range(15, N),
                                               switch=RationalSwitch(0.35, nn=6, mm=10, d_max=1.0)),
                     "cv: COORDINATION GROUPA=v9 GROUPB=16-40 SWITCH={RATIONAL R_0=0.35 NN=6 MM=10 D_MAX=1.0}"),
    "coordination-wide": (lambda: FrameCoordination(frame(), V1, range(15, N), switch=RationalSwitch(0.4, nn=2, mm=6)),
                          "cv: COORDINATION GROUPA=v1 GROUPB=16-40 SWITCH={RATIONAL R_0=0.4 NN=2 MM=6}"),
}


def periodic_system(box, mass=1.0):
    system = mm.System()
    nonbonded = mm.NonbondedForce()
    for _ in range(N):
        system.addParticle(mass)
        nonbonded.addParticle(0, 0.1, 0)
    nonbonded.setNonbondedMethod(mm.NonbondedForce.CutoffPeriodic)
    nonbonded.setCutoffDistance(1.0)
    system.addForce(nonbonded)
    system.setDefaultPeriodicBoxVectors(*(mm.Vec3(*row) for row in box))
    return system


@pytest.fixture(params=["python", "native"])
def implementation(request, monkeypatch):
    if request.param == "native":
        require_native()
    monkeypatch.setattr(_FrameCV, "_use_native", request.param == "native")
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


def python_value_and_forces(cv, x, box):
    value, derivatives = _FrameCVKernel(cv._spec).evaluate(x[cv._particles], box)
    forces = np.zeros((N, 3))
    np.add.at(forces, cv._particles, -derivatives)
    return value, forces


def test_forces_share_one_alignment(monkeypatch, platform_name):
    """Frame CVs in separate forces evaluated together (one force evaluation): the later ones reuse the first's
    alignment of the same template, a CV on another template does not, and every force gives what it gives alone,
    at these positions and again after the positions change."""
    require_native()
    monkeypatch.setattr(_FrameCV, "_use_native", True)
    ref, weights = template(seed=3)
    other = FittedFrame(ref, range(12), weights)
    cvs = [CASES["z"][0](), CASES["funnel"][0](), CASES["coordination"][0](),
           FrameDistance(other, V1, Center([12, 13, 14]), "z", name="other")]
    box = np.diag([BOX]*3)
    system = periodic_system(box)
    for cv in cvs:
        cv.addToSystem(system)
    properties = {"Precision": "double"} if platform_name == "CUDA" else {}
    context = mm.Context(system, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName(platform_name), properties)
    for seed in (1, 2):
        x = configuration(seed)
        context.setPositions(x)
        together = context.getState(getForces=True).getForces(asNumpy=True).value_in_unit(
            unit.kilojoule_per_mole/unit.nanometer)
        alone = np.zeros((N, 3))
        for cv in cvs:
            alone += value_and_forces(cv, x, box, platform_name)[1]
        np.testing.assert_allclose(together, alone, rtol=1e-10, atol=1e-9)
        assert np.abs(alone).max() > 0.1  # the CVs act


@pytest.mark.parametrize("case", sorted(CASES))
@pytest.mark.parametrize("box", ["cubic", "triclinic"])
def test_native_matches_python(case, box, platform_name):
    require_native()
    vectors = np.eye(3)*BOX if box == "cubic" else TRICLINIC
    x = configuration()
    v1, f1 = python_value_and_forces(CASES[case][0](), x, vectors)
    v2, f2 = value_and_forces(CASES[case][0](), x, vectors, platform_name)
    assert v2 == pytest.approx(v1, rel=1e-11, abs=1e-12)
    np.testing.assert_allclose(f2, f1, atol=1e-8 if platform_name == "CUDA" else 1e-11)


@pytest.mark.parametrize("case", sorted(CASES))
def test_forces_are_minus_the_gradient(case, implementation, platform_name):
    x = configuration(seed=3)
    cv = CASES[case][0]()
    value, forces = value_and_forces(cv, x, TRICLINIC, platform_name)
    kernel = _FrameCVKernel(cv._spec)
    particles = cv._particles
    assert value == pytest.approx(kernel.evaluate(x[particles], TRICLINIC)[0], rel=1e-11, abs=1e-12)
    numeric = np.zeros((N, 3))
    for i in particles:
        for k in range(3):
            step = np.zeros((N, 3))
            step[i, k] = 1e-6
            numeric[i, k] = (kernel.evaluate((x+step)[particles], TRICLINIC)[0] -
                             kernel.evaluate((x-step)[particles], TRICLINIC)[0])/2e-6
    np.testing.assert_allclose(-forces, numeric, atol=2e-7)


def test_lattice_shifts_change_nothing(implementation, platform_name):
    x = configuration()
    shifted = x+np.random.default_rng(5).integers(-2, 3, (N, 3)) @ TRICLINIC
    for name in ("funnel", "coordination"):
        v1, f1 = value_and_forces(CASES[name][0](), x, TRICLINIC, platform_name)
        v2, f2 = value_and_forces(CASES[name][0](), shifted, TRICLINIC, platform_name)
        assert v2 == pytest.approx(v1, rel=1e-10)
        np.testing.assert_allclose(f2, f1, atol=1e-8)


@pytest.mark.parametrize("case", ["atom", "coordination"])
def test_native_describe_round_trips_the_spec(case):
    require_native()
    from plumm import native
    cv = CASES[case][0]()
    system = periodic_system(np.eye(3)*BOX)
    cv.addToSystem(system)
    described = native.describe(system.getForce(system.getNumForces()-1))["cvs"][0]
    spec = cv._native_spec()
    assert described["type"] == native.FRAME_CV and described["atoms"] == spec["atoms"]
    for key in ("mode", "frame_pbc", "point_pbc", "frame_atoms", "partners", "point_members"):
        assert described[key] == spec.get(key, [] if key in ("partners", "point_members") else False), key
    np.testing.assert_allclose(described["frame_reference"], spec["frame_reference"], rtol=1e-15)
    np.testing.assert_allclose(described["origin"], spec["origin"], rtol=1e-15)
    if case == "coordination":
        np.testing.assert_allclose(described["switch"], spec["switch"])
    else:
        assert described["expression"] == spec["expression"] and "switch" not in described


def test_from_pdb_and_validation(tmp_path):
    write_template(tmp_path/"fit.pdb")
    loaded = FittedFrame.from_pdb(tmp_path/"fit.pdb")
    reference, weights = template()
    assert loaded.atoms == list(range(12))
    np.testing.assert_allclose(loaded.reference, reference)
    np.testing.assert_allclose(loaded.weights, weights)
    with pytest.raises(ValueError, match="sum to zero"):
        FittedFrame(reference, range(12), np.zeros(12))
    with pytest.raises(ValueError, match="origin"):
        FrameDistance(loaded, (1, 2), 13, "z")
    (tmp_path/"bad.pdb").write_text("ATOM      1  CA  ALA A   1       1.000   2.000\nEND\n")
    with pytest.raises(ValueError, match="Malformed PDB atom record"):
        FittedFrame.from_pdb(tmp_path/"bad.pdb")


@pytest.mark.parametrize("case", ["funnel", "coordination"])
def test_without_periodic_boundaries(case, implementation, platform_name):
    """pbc=False on the CV and its frame: the CV runs in a non-periodic System and needs no box."""
    reference, weights = template()
    frame = FittedFrame(reference, range(12), weights, pbc=False)
    cv = (FrameDistance(frame, V1, Center([12, 13, 14]), FUNNEL, pbc=False) if case == "funnel" else
          FrameCoordination(frame, V9, range(15, N), switch=RationalSwitch(0.35, nn=6, mm=10, d_max=1.0), pbc=False))
    assert not cv.usesPeriodicBoundaryConditions()
    system = mm.System()
    for _ in range(N):
        system.addParticle(1.0)
    cv.addToSystem(system)
    properties = {"Precision": "double"} if platform_name == "CUDA" else {}
    context = mm.Context(system, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName(platform_name), properties)
    x = configuration()
    context.setPositions(x)
    value = cv.getValue(context).value_in_unit(cv.getUnit())
    forces = context.getState(getForces=True, groups={cv.getForceGroup()}).getForces(asNumpy=True)
    expected, expected_forces = python_value_and_forces(cv, x, None)
    assert value == pytest.approx(expected, rel=1e-11, abs=1e-12)
    np.testing.assert_allclose(forces.value_in_unit(unit.kilojoule_per_mole/unit.nanometer), expected_forces,
                               atol=1e-8)
    periodic = FrameDistance(FittedFrame(reference, range(12), weights), V1, Center([12, 13, 14]), "z", pbc=False)
    assert periodic.usesPeriodicBoundaryConditions()  # the frame's pbc still needs a box
    with pytest.raises(ValueError, match="periodic System"):
        periodic.addToSystem(mm.System())


@pytest.mark.parametrize("backend", ["host", "device"])
def test_serializes_and_drives_a_bias(tmp_path, implementation, platform_name, backend):
    if backend == "device":
        require_native()
    x = configuration()
    cv = CASES["radius"][0]()
    clone = mm.XmlSerializer.deserialize(mm.XmlSerializer.serialize(cv))
    assert clone.usesPeriodicBoundaryConditions()
    expected = python_value_and_forces(CASES["radius"][0](), x, np.eye(3)*BOX)[0]
    system = periodic_system(np.eye(3)*BOX, mass=0.0)
    with Metadynamics(system, [Variable(cv, 0.02, 0.0, 2.0)], height=1.0, pace=1, report_interval=1,
                      output_dir=tmp_path, backend=backend) as bias:
        sim = app.Simulation(app.Topology(), system, mm.VerletIntegrator(0.001),
                             mm.Platform.getPlatformByName(platform_name))
        sim.context.setPositions(x)
        bias.step(sim, 3)
    _, _, hills = read_table(tmp_path/"HILLS")
    np.testing.assert_allclose(hills[:, 1], expected, rtol=1e-6)  # CUDA: mixed precision


@pytest.mark.parametrize("stacked", [False, True])
def test_checkpoint_moves_to_another_cpu(tmp_path, monkeypatch, stacked):
    """A checkpoint restores where BLAS centres the template's reference with other last bits (another CPU): the CV
    functions are compared to rounding, the System as the checkpoint's host serialized it (a wall's CV in no bias
    included; in a stack, also for a member without frame CVs, restored first); a real change is refused."""
    require_native()
    centre = _FrameKernel.__init__

    def build(shift):
        def shifted(self, spec):
            centre(self, spec)
            self.center = self.center*(1+shift)
            self.reference = np.array(spec["frame_reference"])-self.center
        monkeypatch.setattr(_FrameKernel, "__init__", shifted)
        system = periodic_system(np.eye(3)*BOX)
        UpperWall(system, Variable(CASES["funnel"][0](), 0.05, -2.0, 2.0), 0.0, 100.0)  # a frame CV in no bias
        bias = OPESExplore(system, [Variable(CASES["z"][0](), 0.05, -1.0, 2.0)], barrier=5.0, pace=2,
                           temperature=300.0, report_interval=2, output_dir=tmp_path)
        other = Metadynamics(system, [Variable(cvpack.Distance(12, 20, name="r"), 0.05, 0.0, 3.0)], height=1.0, pace=3,
                             report_interval=3, output_dir=tmp_path/"metad") if stacked else None
        driver = BiasStack([other, bias]) if stacked else bias
        sim = app.Simulation(app.Topology(), system, mm.LangevinMiddleIntegrator(300.0, 1.0, 0.001),
                             mm.Platform.getPlatformByName("Reference"))
        sim.context.setPositions(configuration())
        return driver, sim

    driver, sim = build(0.0)
    driver.step(sim, 6)
    driver.save_checkpoint(sim, tmp_path/"chk.zip")
    driver.close()
    for shift in (2**-52, 1e-6):
        driver, sim = build(shift)
        if shift > 1e-12:
            with pytest.raises(ValueError, match="configuration does not match"):
                driver.load_checkpoint(sim, tmp_path/"chk.zip")
        else:
            driver.load_checkpoint(sim, tmp_path/"chk.zip")
            assert sim.currentStep == 6
            driver.step(sim, 2)
        driver.close()


@pytest.mark.plumed
@pytest.mark.skipif(os.getenv("PLUMM_TEST_PLUMED") != "1", reason="Set PLUMM_TEST_PLUMED=1 for external oracle")
@pytest.mark.parametrize("case", sorted(CASES))
@pytest.mark.parametrize("box", ["cubic", "triclinic"])
def test_matches_plumed(tmp_path, case, box, implementation, platform_name):
    make, definition = CASES[case]
    vectors = np.eye(3)*BOX if box == "cubic" else TRICLINIC
    write_template(tmp_path/"fit.pdb")
    frames = [configuration(seed) for seed in range(4)]
    # A template split across the box, which both rebuild in order.
    split = configuration(7)
    split[3:12] += vectors[0]
    frames.append(split)
    with open(tmp_path/"trajectory.xyz", "w") as f:
        for x in frames:
            f.write(f"{N}\n{' '.join(f'{v:.12f}' for v in vectors.ravel())}\n"
                    + "".join(f"X {p[0]:.12f} {p[1]:.12f} {p[2]:.12f}\n" for p in x))
    (tmp_path/"plumed.dat").write_text(PLUMED_HEAD+definition+"\nRESTRAINT ARG=cv AT=0 KAPPA=0 SLOPE=1\n"
                                       "PRINT ARG=cv FILE=COLVAR FMT=%.14f\n")
    subprocess.run([shutil.which("plumed"), "driver", "--ixyz", "trajectory.xyz", "--length-units", "nm",
                    "--dump-forces", "forces", "--dump-forces-fmt", "%.14f"],
                   cwd=tmp_path, check=True, capture_output=True, text=True)
    values = np.loadtxt(tmp_path/"COLVAR", comments="#", ndmin=2)[:, 1]
    blocks = (tmp_path/"forces").read_text().split("\n")
    for k, (x, value) in enumerate(zip(frames, values)):
        expected = np.array([[float(v) for v in row.split()[1:]] for row in blocks[k*(N+2)+2:(k+1)*(N+2)]])
        v, f = value_and_forces(make(), x, vectors, platform_name)
        # PLUMED moves every atom into the fitted frame, PLUMM the fixed point into the lab frame: rounding differs.
        assert v == pytest.approx(value, abs=1e-11, rel=1e-10)
        np.testing.assert_allclose(f, expected, atol=1e-8 if platform_name == "CUDA" else 1e-9, rtol=1e-8)


def test_water_reordering_on_the_device(platform_name):
    """The atoms of periodic frame CVs may be reordered and wrapped by the platform (CUDA): after dynamics the
    device values still match a Python evaluation at the downloaded positions."""
    require_native()
    if platform_name != "CUDA":
        pytest.skip("atom reordering is a CUDA feature")
    forcefield = app.ForceField("amber14/tip3p.xml")
    modeller = app.Modeller(app.Topology(), [])
    modeller.addSolvent(forcefield, boxSize=mm.Vec3(2.4, 2.4, 2.4)*unit.nanometer)
    system = forcefield.createSystem(modeller.topology, nonbondedMethod=app.PME, nonbondedCutoff=0.9*unit.nanometer,
                                     constraints=app.HBonds)
    oxygens = [a.index for a in modeller.topology.atoms() if a.element.symbol == "O"]
    x0 = modeller.positions.value_in_unit(unit.nanometer)
    def cvs():
        reference = np.array([x0[i] for i in oxygens[:8]])+0.05
        fitted = FittedFrame(reference, oxygens[:8])
        return [FrameDistance(fitted, (1.0, 1.1, 1.2), Center(oxygens[20:23]), "sqrt(x*x+y*y)"),
                FrameCoordination(fitted, (1.2, 1.2, 1.2), oxygens[8:], switch=RationalSwitch(0.3, nn=6, mm=10,
                                                                                               d_max=0.8))]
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
            expected = _FrameCVKernel(cv._spec).evaluate(x[cv._particles], box)[0]
            assert device.value_in_unit(unit.kilojoule_per_mole) == pytest.approx(expected, rel=1e-9)
