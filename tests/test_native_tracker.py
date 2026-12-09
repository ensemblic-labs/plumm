import shutil

import cvpack
import numpy as np
import openmm as mm
from openmm import app, unit
import pytest

from plumm import OPES, OPESExplore, HarmonicRestraint, Variable, native
from plumm.cli import main
from plumm.io import read_table
from plumm.systems import alanine, oscillator
from plumm.variables import attach_force
from conftest import make_simulation, require_native


@pytest.fixture(autouse=True)
def _native():
    require_native()


def alanine_rmsd():
    topology, system, positions, _ = alanine()
    heavy = [a.index for a in topology.atoms() if a.element.symbol != "H"]
    reference = positions.value_in_unit(unit.nanometer)+np.random.default_rng(4).normal(0, .03, (len(positions), 3))
    rmsd = cvpack.RMSD(reference*unit.nanometer, heavy, system.getNumParticles(), name="rmsd")
    return topology, system, positions, [Variable(rmsd, .02, 0, 1)]


SYSTEMS = {"oscillator": oscillator, "alanine": alanine, "alanine-rmsd": alanine_rmsd}
SIGMA_MIN = {"oscillator": .01, "alanine": .1, "alanine-rmsd": .01}


def adaptive_bias(system_name, path, tracker, bias_class, **options):
    topology, system, positions, variables = SYSTEMS[system_name]()
    extra = ([HarmonicRestraint(system, variables[0], .4, 30)]
             if bias_class is OPES and system_name == "oscillator" else [])
    settings = dict(pace=10, report_interval=5, sigma_mode="adaptive", adaptive_sigma_stride=20,
                    sigma_min=[SIGMA_MIN[system_name]]*len(variables),
                    extra_biases=extra, output_dir=path)
    settings.update(options)
    bias = bias_class(system, variables, sigma_tracker=tracker, **settings)
    return system, positions, bias, .001 if system_name == "oscillator" else .002


def summary(bias, sim):
    positions = sim.context.getState(positions=True).getPositions(asNumpy=True).value_in_unit(unit.nanometer)
    return (bias.grid.copy(), np.array(bias.estimator.kernels), bias._adaptive_mean.copy(),
            bias._adaptive_m2.copy(), bias.sigma0.copy(), positions)


@pytest.mark.parametrize("system_name", list(SYSTEMS))
@pytest.mark.parametrize("bias_class", [OPES, OPESExplore])
@pytest.mark.parametrize("window", [False, True])
def test_device_tracker_matches_host(tmp_path, platform_name, system_name, bias_class, window):
    options = dict(update_from=.004, update_until=.06 if system_name == "oscillator" else .2) if window else {}
    results = {}
    for tracker in ("host", "device"):
        system, positions, bias, dt = adaptive_bias(system_name, tmp_path/tracker, tracker, bias_class, **options)
        sim = make_simulation(system, positions, platform_name, dt=dt, langevin=True)
        bias.step(sim, 23)
        bias.step(sim, 31)
        bias.freeze()
        bias.step(sim, 7)
        bias.unfreeze()
        bias.step(sim, 40)
        results[tracker] = (bias._adaptive_counter, bias.deposition_count, bias._update_started, summary(bias, sim))
        bias.close()
    host, device = results["host"], results["device"]
    assert host[:3] == device[:3]
    assert host[1] > 0
    for a, b in zip(host[3], device[3]):
        np.testing.assert_allclose(a, b, atol=1e-9, rtol=0)
    for name in ("KERNELS", "COLVAR"):
        np.testing.assert_allclose(read_table(tmp_path/"host"/name)[2], read_table(tmp_path/"device"/name)[2],
                                   atol=1e-8, rtol=0)


@pytest.mark.parametrize("bias_class", [OPES, OPESExplore])
@pytest.mark.parametrize("checkpoint_step", [13, 37])
def test_device_tracker_checkpoint_and_freeze(tmp_path, platform_name, bias_class, checkpoint_step):
    system, positions, bias, dt = adaptive_bias("oscillator", tmp_path/"original", "device", bias_class)
    sim = make_simulation(system, positions, platform_name, dt=dt, langevin=True)
    bias.step(sim, checkpoint_step)
    if checkpoint_step == 37:
        bias.freeze()
    bias.save_checkpoint(sim, tmp_path/"restart.zip")
    shutil.copytree(tmp_path/"original", tmp_path/"resumed")
    bias.step(sim, 17)
    bias.unfreeze()
    bias.step(sim, 30)
    expected = (bias._adaptive_counter, bias.deposition_count, summary(bias, sim))
    bias.close()

    system, positions, restored, dt = adaptive_bias("oscillator", tmp_path/"resumed", "device", bias_class)
    sim = make_simulation(system, positions, platform_name, dt=dt, langevin=True)
    restored.load_checkpoint(sim, tmp_path/"restart.zip")
    assert restored.frozen == (checkpoint_step == 37)
    restored.step(sim, 17)
    restored.unfreeze()
    restored.step(sim, 30)
    assert (restored._adaptive_counter, restored.deposition_count) == expected[:2]
    for a, b in zip(summary(restored, sim), expected[2]):
        np.testing.assert_allclose(a, b, atol=1e-12, rtol=0)
    restored.close()


def raw_tracker(system, variables, platform_name, positions, stride=5, **window):
    cvs = mm.CustomCVForce("0")
    for i, v in enumerate(variables):
        cvs.addCollectiveVariable(f"s{i}", v.clone_force())
    attach_force(system, cvs)
    tracker = native.DeviceTracker(system, variables, stride, force_group=cvs.getForceGroup(), **window)
    sim = make_simulation(system, positions, platform_name, langevin=True)
    return sim, cvs, tracker


def host_statistics(variables, samples, stride):
    mean, m2 = np.zeros(len(variables)), np.zeros(len(variables))
    for count, values in enumerate(samples, 1):
        tau = min(count, stride)
        for i, v in enumerate(variables):
            delta = float(v.difference(values[i], mean[i]))
            mean[i] += delta/tau
            m2[i] += delta*float(v.difference(values[i], mean[i]))
    return mean, m2


def test_tracker_samples_once_per_step(platform_name):
    _, system, positions, variables = oscillator()
    sim, cvs, tracker = raw_tracker(system, variables, platform_name, positions)
    sim.step(3)  # Inactive: no samples, and the start flag is untouched.
    assert tracker.pull(sim.context)["started"] is False
    tracker.activate(sim.context, include_current=True)
    samples = []
    for step in range(25):
        if step:
            samples.append([v.normalize(x) for v, x in zip(variables, cvs.getCollectiveVariableValues(sim.context))])
        for _ in range(3):  # Repeated force/energy evaluations within a step are not samples.
            sim.context.getState(energy=True, forces=True)
        sim.step(1)
    state = tracker.pull(sim.context)  # Processes the final, pending step.
    samples.append([v.normalize(x) for v, x in zip(variables, cvs.getCollectiveVariableValues(sim.context))])
    mean, m2 = host_statistics(variables, samples, 5)
    assert (state["count"], state["started"], state["started_step"]) == (25, True, 3)
    np.testing.assert_allclose(state["mean"], mean, atol=1e-12, rtol=0)
    np.testing.assert_allclose(state["m2"], m2, atol=1e-12, rtol=0)
    tracker.deactivate(sim.context)
    sim.step(4)
    assert tracker.pull(sim.context)["count"] == 25


def test_tracker_time_window():
    _, system, positions, variables = oscillator()
    sim, cvs, tracker = raw_tracker(system, variables, "Reference", positions, update_from=.0025, update_until=.009)
    tracker.activate(sim.context, include_current=True)
    for _ in range(20):
        sim.step(1)
        tracker.pull(sim.context)
    state = tracker.pull(sim.context)
    # Steps 3..8 are inside [0.0025, 0.009) ps: step 3 starts updates, 4..8 are samples.
    assert (state["started_step"], state["count"]) == (3, 5)


def periodic_fixture(triclinic):
    """Argon-like fluid plus tracked atoms spanning separate molecules."""
    rng = np.random.default_rng(7)
    n = 300
    a = mm.Vec3(2.2, 0, 0)
    b = mm.Vec3(.4, 2.1, 0) if triclinic else mm.Vec3(0, 2.1, 0)
    c = mm.Vec3(-.3, .5, 2.0) if triclinic else mm.Vec3(0, 0, 2.0)
    system = mm.System()
    system.setDefaultPeriodicBoxVectors(a, b, c)
    nb = mm.NonbondedForce()
    nb.setNonbondedMethod(mm.NonbondedForce.CutoffPeriodic)
    nb.setCutoffDistance(.7)
    for _ in range(n):
        system.addParticle(39.9)
        nb.addParticle(0, .3, .5)
    system.addForce(nb)
    grid = np.array([[i, j, k] for i in range(7) for j in range(7) for k in range(7)])[:n]
    box = np.array([[*a], [*b], [*c]])
    positions = (grid/7+rng.uniform(-.01, .01, grid.shape))@box
    positions[5] += 3*box[0]  # Unwrapped input coordinates.
    # The RMSD group spans separate molecules and includes the unwrapped atom.
    group = [5, 40, 41, 77, 150, 151, 152, 290]
    reference = positions.copy()
    reference[group] += rng.normal(0, .05, (len(group), 3))
    cvs = [cvpack.Distance(5, 120, pbc=True, name="dpbc"),
           cvpack.Torsion(10, 11, 18, 250, pbc=True, name="tpbc"),
           cvpack.Distance(31, 32, pbc=False, name="dnopbc"),
           cvpack.RMSD(reference*unit.nanometer, group, n, name="rmsd")]
    variables = [Variable(cvs[0], .05, 0, 3), Variable(cvs[1], .3, -np.pi, np.pi),
                 Variable(cvs[2], .05, 0, 30), Variable(cvs[3], .05, 0, 30)]
    return system, positions*unit.nanometer, variables


@pytest.mark.parametrize("triclinic", [False, True])
@pytest.mark.parametrize("precision", ["double", "mixed"])
def test_tracker_periodic_values_and_reordering(platform_name, triclinic, precision):
    """Tracker alone (no CustomCVForce pinning its atoms) through CUDA atom reordering."""
    if platform_name != "CUDA" and precision == "mixed":
        pytest.skip("precision applies to CUDA")
    system, positions, variables = periodic_fixture(triclinic)
    tracker = native.DeviceTracker(system, variables, 1000, force_group=3)
    integrator = mm.LangevinMiddleIntegrator(300, 1, .002)
    integrator.setRandomNumberSeed(3)
    properties = {"Precision": precision} if platform_name == "CUDA" else {}
    context = mm.Context(system, integrator, mm.Platform.getPlatformByName(platform_name), properties)
    context.setPositions(positions)
    mm.LocalEnergyMinimizer.minimize(context, 1, 50)
    context.setVelocitiesToTemperature(300, 3)
    # Independent double-precision evaluation of the CVPack definitions.
    reference = mm.System()
    for _ in range(system.getNumParticles()):
        reference.addParticle(1)
    cvs = mm.CustomCVForce("0")
    for i, v in enumerate(variables):
        cvs.addCollectiveVariable(f"s{i}", v.clone_force())
    reference.addForce(cvs)
    check = mm.Context(reference, mm.VerletIntegrator(.001), mm.Platform.getPlatformByName("Reference"))
    tracker.activate(context, include_current=True)
    worst = 0
    # 1,200 steps: the CUDA platform reorders atoms every 250 steps.
    for _ in range(12):
        integrator.step(100)
        values = tracker.pull(context)["values"]
        state = context.getState(positions=True)
        check.setPeriodicBoxVectors(*state.getPeriodicBoxVectors())
        check.setPositions(state.getPositions())
        expected = [v.normalize(x) for v, x in zip(variables, cvs.getCollectiveVariableValues(check))]
        diff = np.array(values)-expected
        diff[1] = (diff[1]+np.pi) % (2*np.pi)-np.pi
        worst = max(worst, np.max(np.abs(diff)))
    assert worst < 1e-10


def test_serialization_and_validation():
    system, _, variables = periodic_fixture(True)
    tracker = native.DeviceTracker(system, variables, 7, force_group=4, update_from=.5).force
    copy = mm.XmlSerializer.deserialize(mm.XmlSerializer.serialize(system))
    xml = mm.XmlSerializer.serialize(copy)
    assert xml == mm.XmlSerializer.serialize(system)
    assert "PlummCVBiasForce" in xml
    restored, original = native.describe(copy.getForce(copy.getNumForces()-1)), native.describe(tracker.force)
    assert restored == original
    assert [cv["type"] for cv in restored["cvs"]] == [0, 1, 0, 2]
    assert (restored["stride"], restored["update_from"], restored["force_group"]) == (7, .5, 4)
    assert restored["cvs"][3]["atoms"] == [5, 40, 41, 77, 150, 151, 152, 290]
    np.testing.assert_allclose(restored["cvs"][3]["reference"],
                               np.array(variables[3].cv.getReferencePositions().value_in_unit(unit.nanometer))[
                                   restored["cvs"][3]["atoms"]], rtol=0, atol=0)
    # The C++ validation runs when OpenMM deserializes the XML.
    bad = native.force_xml([(native.TORSION, [1, 1, 2, 3], False, None)], "bad")
    with pytest.raises(mm.OpenMMException, match="distinct"):
        mm.XmlSerializer.deserialize(bad)
    _, system, _, variables = oscillator()
    bias = OPES(system, variables, sigma_mode="adaptive", sigma_tracker="device", sigma_min=[.01])
    info = native.describe(bias._tracker.force.force)
    assert (info["stride"], len(info["cvs"]), info["force_group"]) == (5000, 1, bias.force.getForceGroup())
    _, system, _, variables = oscillator()
    with pytest.raises(ValueError, match="requires sigma_mode='adaptive'"):
        OPES(system, variables, sigma_tracker="device")
    with pytest.raises(ValueError, match="host' or 'device"):
        OPES(system, variables, sigma_mode="adaptive", sigma_tracker="gpu")
    rg = Variable(cvpack.ShortestDistance([0], [1], 2, name="sd"), .02, 0, 1)
    with pytest.raises(ValueError, match="ShortestDistance is not supported"):
        OPES(system, [rg], sigma_mode="adaptive", sigma_tracker="device")
    assert len(system.getForces()) == 1  # Validation precedes installing any force.


def test_cli_device_tracker(tmp_path):
    common = ["run", "--system", "alanine", "--method", "opes", "--platform", "Reference", "--steps", "300",
              "--pace", "20", "--report-interval", "20", "--adaptive-sigma", "--adaptive-sigma-stride", "40",
              "--sigma-min", ".1", ".1"]
    main(common+["--output", str(tmp_path/"host")])
    main(common+["--output", str(tmp_path/"device"), "--sigma-tracker", "device"])
    for name in ("KERNELS", "COLVAR"):
        np.testing.assert_allclose(read_table(tmp_path/"host"/name)[2], read_table(tmp_path/"device"/name)[2],
                                   atol=1e-8, rtol=0)
    with pytest.raises(SystemExit):
        main(["run", "--method", "metadynamics", "--sigma-tracker", "device", "--output", str(tmp_path/"x")])
