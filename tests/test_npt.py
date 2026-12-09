"""Biases at constant pressure (MonteCarloBarostat): the native CVs, walls, OPES on the device, OPESExpanded and
replica exchange follow a changing box."""

import shutil

import cvpack
import numpy as np
import openmm as mm
from openmm import app, unit
import pytest

from plumm import (BiasStack, Center, Coordination, ExtendedABF, FittedFrame, FrameCoordination, FrameDistance,
                   MultiThermal, OPESExpanded, OPESExplore, RationalSwitch, ReplicaExchange, UpperWall, Variable)
from plumm.io import read_table
from plumm.frame import _FrameCVKernel
from plumm.switching import _SwitchingKernel
from conftest import require_native


def water_box(size=1.8):
    forcefield = app.ForceField("amber14/tip3p.xml")
    modeller = app.Modeller(app.Topology(), [])
    modeller.addSolvent(forcefield, boxSize=mm.Vec3(size, size, size)*unit.nanometer)
    system = forcefield.createSystem(modeller.topology, nonbondedMethod=app.PME, nonbondedCutoff=0.7*unit.nanometer,
                                     constraints=app.HBonds)
    system.addForce(mm.MonteCarloBarostat(1*unit.bar, 300*unit.kelvin, 5))
    oxygens = [a.index for a in modeller.topology.atoms() if a.element.symbol == "O"]
    return modeller, system, oxygens


def simulation(modeller, system, platform_name, seed=1):
    integrator = mm.LangevinMiddleIntegrator(300, 5, 0.002)
    integrator.setRandomNumberSeed(seed)
    properties = {"Precision": "double"} if platform_name == "CUDA" else {}
    sim = app.Simulation(modeller.topology, system, integrator, mm.Platform.getPlatformByName(platform_name),
                         properties)
    sim.context.setPositions(modeller.positions)
    sim.minimizeEnergy(maxIterations=100)
    sim.context.setVelocitiesToTemperature(300, seed)
    return sim


def volume(state):
    a, b, c = state.getPeriodicBoxVectors(asNumpy=True).value_in_unit(unit.nanometer)
    return a[0]*b[1]*c[2]


def test_native_cvs_and_biases_follow_the_box(tmp_path, platform_name):
    require_native()
    modeller, system, oxygens = water_box()
    x0 = modeller.positions.value_in_unit(unit.nanometer)
    frame = FittedFrame(np.array([x0[i] for i in oxygens[:6]])+0.03, oxygens[:6])
    cvs = [Coordination([Center(oxygens[:4])], oxygens[4:], switch=RationalSwitch(0.4, nn=2, mm=6)),
           FrameDistance(frame, (0.8, 0.9, 1.0), Center(oxygens[10:12]), "sqrt(x*x+y*y)"),
           FrameCoordination(frame, (0.9, 0.9, 0.9), oxygens[6:], switch=RationalSwitch(0.3, nn=6, mm=10, d_max=0.8))]
    bias = OPESExplore(system, [Variable(cvs[0], 0.2, 0.0, 20.0, 401)], temperature=300, barrier=10, pace=20,
                       output_dir=tmp_path, backend="device")
    UpperWall(system, Variable(cvs[1], None, 0.0, 5.0, 11), 0.5, 50, backend="device")
    probes = []
    for cv in cvs[1:]:
        probe = type(cv)(**{k: v for k, v in cv._args.items() if k != "name"})
        probe.addToSystem(system)
        probes.append(probe)
    sim = simulation(modeller, system, platform_name)
    sim.integrator.setIntegrationForceGroups({g for g in range(32)}-{p.getForceGroup() for p in probes})
    start = volume(sim.context.getState())
    for _ in range(4):
        bias.step(sim, 200)
        state = sim.context.getState(getPositions=True)
        x = state.getPositions(asNumpy=True).value_in_unit(unit.nanometer)
        box = state.getPeriodicBoxVectors(asNumpy=True).value_in_unit(unit.nanometer)
        device = bias.force.getCollectiveVariableValues(sim.context)[0]
        assert device == pytest.approx(_SwitchingKernel(cvs[0]._terms, True).evaluate(x[cvs[0]._particles], box)[0],
                                       rel=1e-9)
        for probe in probes:
            assert probe.getValue(sim.context).value_in_unit(probe.getUnit()) == pytest.approx(
                _FrameCVKernel(probe._spec).evaluate(x[probe._particles], box)[0], rel=1e-9)
    assert abs(volume(sim.context.getState())/start-1) > 1e-3  # The box changed.
    assert bias.kernel_count > 0  # OPES deposited while the barostat moved the box.
    bias.close()


def test_expanded_energy_follows_the_box(platform_name):
    require_native()
    modeller, system, _ = water_box()
    reference = mm.XmlSerializer.deserialize(mm.XmlSerializer.serialize(system))
    reference.removeForce(reference.getNumForces()-1)  # The barostat.
    bias = OPESExpanded(system, MultiThermal(temp_max=330, temp_steps=3), temperature=300, pace=10,
                        observation_steps=2, backend="device")
    sim = simulation(modeller, system, platform_name)
    context = mm.Context(reference, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("Reference"))
    start = volume(sim.context.getState())
    for _ in range(3):
        bias.step(sim, 200)
        state = sim.context.getState(getPositions=True)
        context.setPeriodicBoxVectors(*state.getPeriodicBoxVectors())
        context.setPositions(state.getPositions())
        expected = context.getState(getEnergy=True).getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
        assert bias._energy(sim.context) == pytest.approx(expected, rel=1e-6)
    assert abs(volume(sim.context.getState())/start-1) > 1e-3


def test_expanded_energy_reorders_in_the_current_box(platform_name):
    """The expanded force's inner Context gets the box before it may reorder its atoms (it reorders at the first
    evaluation). A reorder against a stale box gives a wrong energy for that evaluation, then NaN under a barostat
    (openmm#4851 for ATMForce): here the System's default box is wrong and the Context's is set before stepping."""
    require_native()
    modeller, system, _ = water_box()
    box = modeller.topology.getPeriodicBoxVectors()
    system.setDefaultPeriodicBoxVectors(*[v*1.5 for v in box])
    reference = mm.XmlSerializer.deserialize(mm.XmlSerializer.serialize(system))
    reference.removeForce(reference.getNumForces()-1)  # The barostat.
    bias = OPESExpanded(system, MultiThermal(temp_max=330, temp_steps=3), temperature=300, pace=10,
                        observation_steps=2, backend="device")
    integrator = mm.LangevinMiddleIntegrator(300, 5, 0.002)
    properties = {"Precision": "double"} if platform_name == "CUDA" else {}
    sim = app.Simulation(modeller.topology, system, integrator, mm.Platform.getPlatformByName(platform_name),
                         properties)
    sim.context.setPeriodicBoxVectors(*box)
    sim.context.setPositions(modeller.positions)
    context = mm.Context(reference, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("Reference"))
    context.setPeriodicBoxVectors(*box)
    context.setPositions(modeller.positions)
    expected = context.getState(getEnergy=True).getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
    assert bias._energy(sim.context) == pytest.approx(expected, rel=1e-6)


def test_replica_exchange_carries_the_box(platform_name):
    """With identical Hamiltonians every exchange is accepted; a configuration keeps its box (an exchange that
    swapped positions without boxes would put molecules on top of each other)."""
    replicas, simulations, stacks = 2, [], []
    for r in range(replicas):
        modeller, system, oxygens = water_box()
        UpperWall(system, Variable(Coordination([oxygens[0]], oxygens[1:], switch=RationalSwitch(0.35)), None,
                                   0.0, 400.0, 11), 50.0, 1.0)
        sim = simulation(modeller, system, platform_name, seed=r+3)
        sim.step(300*(r+1))  # Different volumes.
        sim.context.setStepCount(1)  # The barostat (every 5 steps) leaves the step before the exchange alone.
        simulations.append(sim)
        stacks.append(None)
    before = [volume(s.context.getState()) for s in simulations]
    assert before[0] != before[1]
    with ReplicaExchange(simulations, stacks, temperature=300, exchange_interval=1, seed=7) as hrex:
        hrex.step(1)
        assert hrex.accepted[0] == 1
    after = [volume(s.context.getState()) for s in simulations]
    assert after == pytest.approx(before[::-1], rel=1e-14)
    for sim in simulations:
        state = sim.context.getState(getPositions=True, getEnergy=True)
        x = state.getPositions(asNumpy=True).value_in_unit(unit.nanometer)
        box = state.getPeriodicBoxVectors(asNumpy=True).value_in_unit(unit.nanometer)
        o = x[oxygens]
        d = o[:, None]-o[None]
        d -= np.einsum("ijk,kl->ijl", np.round(np.einsum("ijk,kl->ijl", d, np.linalg.inv(box))), box)
        r = np.linalg.norm(d, axis=-1)+np.eye(len(o))*10
        assert r.min() > 0.2
        assert state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole) < 0


def test_checkpoint_restores_the_state_and_keeps_going(tmp_path, platform_name):
    """With a barostat the Context is rebuilt from the restored state (_restore.py: OpenMM's CUDA barostat fails after
    loading the checkpoint of a long run). The state, the box and the bias are those of the checkpoint."""
    require_native()

    def build(output):
        modeller, system, oxygens = water_box()
        cv = Coordination([Center(oxygens[:4])], oxygens[4:], switch=RationalSwitch(0.4, nn=2, mm=6))
        bias = OPESExplore(system, [Variable(cv, 0.2, 0.0, 20.0, 401)], temperature=300, barrier=10, pace=20,
                           output_dir=output, backend="device")
        return simulation(modeller, system, platform_name), bias

    sim, bias = build(tmp_path/"original")
    bias.step(sim, 200)
    bias.save_checkpoint(sim, tmp_path/"restart.zip")
    saved = sim.context.getState(getPositions=True, getVelocities=True)
    saved_kernels = bias.kernel_count
    bias.close()
    del sim, bias
    shutil.copytree(tmp_path/"original", tmp_path/"resumed")
    sim2, bias2 = build(tmp_path/"resumed")
    bias2.load_checkpoint(sim2, tmp_path/"restart.zip")
    assert sim2.currentStep == 200
    restored = sim2.context.getState(getPositions=True, getVelocities=True)
    for name, unit_ in (("Positions", unit.nanometer), ("Velocities", unit.nanometer/unit.picosecond),
                        ("PeriodicBoxVectors", unit.nanometer)):
        np.testing.assert_allclose(getattr(restored, f"get{name}")(asNumpy=True).value_in_unit(unit_),
                                   getattr(saved, f"get{name}")(asNumpy=True).value_in_unit(unit_), atol=1e-6, rtol=0)
    assert bias2.kernel_count == saved_kernels
    bias2.step(sim2, 200)  # continues across the barostat's moves and deposits more
    assert sim2.currentStep == 400
    assert np.isfinite(sim2.context.getState(getPositions=True).getPositions(asNumpy=True)
                       .value_in_unit(unit.nanometer)).all()
    assert bias2.kernel_count >= saved_kernels
    bias2.close()


@pytest.mark.parametrize("backend", ["host", "device"])
def test_abf_checkpoint_rebuilds_the_context(tmp_path, platform_name, backend, monkeypatch):
    """ExtendedABF restores like the grid biases with a barostat: the Context is rebuilt from the restored state,
    and the extended system (on the device, too) continues from the checkpoint."""
    if backend == "device":
        require_native()
    import plumm._restore
    import plumm.abf
    rebuilds = []
    original = plumm._restore.rebuild_context_from_state
    monkeypatch.setattr(plumm.abf, "rebuild_context_from_state", lambda sim: (rebuilds.append(1), original(sim)))

    def build(output):
        modeller, system, oxygens = water_box()
        cv = cvpack.Distance(oxygens[0], oxygens[1], name="d", pbc=True)
        abf = ExtendedABF(system, [Variable(cv, None, 0.0, 1.0, 51)], temperature=300, seed=3, full_samples=10,
                          output_dir=output, backend=backend)
        return simulation(modeller, system, platform_name), abf

    sim, abf = build(tmp_path/"original")
    abf.step(sim, 50)
    abf.save_checkpoint(sim, tmp_path/"restart.zip")
    saved, counts = sim.context.getState(getPositions=True), abf.czar.counts.copy()
    lam = abf.extended_coordinates
    abf.close()
    del sim, abf
    shutil.copytree(tmp_path/"original", tmp_path/"resumed")
    sim2, abf2 = build(tmp_path/"resumed")
    abf2.load_checkpoint(sim2, tmp_path/"restart.zip")
    assert rebuilds == [1] and sim2.currentStep == 50
    np.testing.assert_allclose(sim2.context.getState(getPositions=True).getPositions(asNumpy=True)._value,
                               saved.getPositions(asNumpy=True)._value, atol=1e-6, rtol=0)
    np.testing.assert_array_equal(abf2.czar.counts, counts)
    np.testing.assert_allclose(abf2.extended_coordinates, lam)
    abf2.step(sim2, 50)
    assert sim2.currentStep == 100 and abf2.czar.counts.sum() > counts.sum()
    abf2.close()


@pytest.mark.parametrize("stacked", [False, True])
def test_restored_kernels_survive_the_context_rebuild(tmp_path, platform_name, stacked):
    """The rebuilt Context's force starts without kernels: the restored set is uploaded to it again. A BiasStack
    rebuilds once after every member has restored, so its members' kernels must not go into the Context that is
    then replaced (every OPES kernel would be lost at each restart, and the biases rebuilt from nothing)."""
    require_native()

    def build(output):
        modeller, system, oxygens = water_box()
        cv = Coordination([Center(oxygens[:4])], oxygens[4:], switch=RationalSwitch(0.4, nn=2, mm=6))
        bias = OPESExplore(system, [Variable(cv, 0.2, 0.0, 20.0, 401)], temperature=300, barrier=10, pace=10,
                           report_interval=10, compression_threshold=0.2, output_dir=output/"opes", backend="device")
        return simulation(modeller, system, platform_name), bias, BiasStack([bias]) if stacked else bias

    sim, bias, driver = build(tmp_path/"original")
    driver.step(sim, 600)
    driver.save_checkpoint(sim, tmp_path/"restart.zip")
    saved = np.array(bias.force.getKernelSet(sim.context))
    assert len(saved) >= 10
    driver.close()
    del sim, bias, driver
    shutil.copytree(tmp_path/"original", tmp_path/"resumed")
    sim2, bias2, driver2 = build(tmp_path/"resumed")
    driver2.load_checkpoint(sim2, tmp_path/"restart.zip")
    np.testing.assert_allclose(np.array(bias2.force.getKernelSet(sim2.context)), saved, atol=1e-12, rtol=0)
    driver2.step(sim2, 20)  # deposits onto the restored set, not a new one (merges may remove a few)
    fields, _, rows = read_table(tmp_path/"resumed"/"opes"/"COLVAR")
    assert rows[-1, fields.index("opes.nker")] >= len(saved)//2
    driver2.close()
