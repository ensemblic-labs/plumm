"""Hamiltonian replica exchange without GROMACS: bookkeeping, exactness and sampling."""

from functools import partial
import math
import os
from pathlib import Path

import cvpack
import numpy as np
import openmm as mm
from openmm import app, unit
import pytest

from plumm import HarmonicRestraint, Metadynamics, OPES, ReplicaExchange, Variable
from plumm.io import read_table
from plumm.replica_exchange import _uniform
from conftest import require_native

R = unit.MOLAR_GAS_CONSTANT_R.value_in_unit(unit.kilojoule_per_mole/unit.kelvin)


def pair_system(barrier=20.0, mass=12.0):
    """Two particles in a double well along r (minima 0.4 and 0.6 nm)."""
    system = mm.System()
    system.addParticle(mass)
    system.addParticle(mass)
    bond = mm.CustomBondForce(f"{barrier}*((r-0.5)^2/0.01-1)^2")
    bond.addBond(0, 1, [])
    system.addForce(bond)
    return system


def distance(name="r"):
    return Variable(cvpack.Distance(0, 1, name=name), 0.02, 0.2, 0.9, 141)


def simulation(system, platform_name="Reference", langevin=True, seed=1, x=0.4):
    integrator = mm.LangevinMiddleIntegrator(300, 5, 0.002) if langevin else mm.VerletIntegrator(0.002)
    if langevin:
        integrator.setRandomNumberSeed(seed)
    properties = {"Precision": "double", "DeterministicForces": "true"} if platform_name == "CUDA" else {}
    sim = app.Simulation(app.Topology(), system, integrator, mm.Platform.getPlatformByName(platform_name), properties)
    sim.context.setPositions([[0, 0, 0], [x, 0, 0]])
    sim.context.setVelocitiesToTemperature(300, seed)
    return sim


def energy(simulation, positions):
    context = mm.Context(simulation.system, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("Reference"))
    context.setPositions(positions)
    return context.getState(getEnergy=True).getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)


def test_exchange_criterion_and_swaps(tmp_path):
    """Massless particles stay put, so each attempt's delta can be recomputed from independent Contexts."""
    simulations = []
    for k, x in enumerate((0.41, 0.47, 0.52, 0.66)):
        system = pair_system(barrier=5.0*(k+1), mass=0)
        if k in (1, 3):
            HarmonicRestraint(system, distance(), 0.45+0.05*k, 800)
        simulations.append(simulation(system, langevin=False, x=x))
    hrex = ReplicaExchange(simulations, temperature=300, exchange_interval=1, seed=42, output_dir=tmp_path)
    beta = 1/(R*300)
    checked = 0
    for step in range(1, 9):
        before = [s.context.getState(getPositions=True).getPositions(asNumpy=True)._value for s in simulations]
        hrex.step(1)
        _, _, rows = read_table(tmp_path/"EXCHANGES")
        pairs = [(0, 1), (2, 3)] if step % 2 else [(1, 2)]
        attempt_rows = rows[rows[:, 1] == step]
        assert [(int(r[2]), int(r[3])) for r in attempt_rows] == pairs
        after = list(before)
        for (_, _, a, b, delta, probability, accepted) in attempt_rows:
            a, b = int(a), int(b)
            expected = beta*(energy(simulations[a], before[b])-energy(simulations[a], before[a]) +
                             energy(simulations[b], before[a])-energy(simulations[b], before[b]))
            assert delta == pytest.approx(expected, rel=1e-10, abs=1e-10)
            assert probability == pytest.approx(1.0 if delta <= 0 else math.exp(-delta))
            assert bool(accepted) == (delta <= 0 or _uniform(42, step, b) < math.exp(-delta))
            if accepted:
                after[a], after[b] = before[b], before[a]
            checked += 1
        for sim, positions in zip(simulations, after):
            np.testing.assert_array_equal(sim.context.getState(getPositions=True).getPositions(asNumpy=True)._value,
                                          positions)
    hrex.close()
    _, _, rows = read_table(tmp_path/"EXCHANGES")
    assert checked == 12 and 0 < rows[:, 6].sum() < len(rows)
    _, _, index = read_table(tmp_path/"REPLICA_INDEX")
    assert sorted(index[-1, 2:].astype(int)) == [0, 1, 2, 3] and len(index) == 9


@pytest.mark.parametrize("bias_order", ["consistent", "plumed"])
@pytest.mark.parametrize("backend", ["host", "device"])
@pytest.mark.parametrize("kind", ["metad", "opes"])
def test_exchange_bias_order(tmp_path, kind, backend, bias_order):
    """At an exchange step each bias updates at the replica's own pre-exchange configuration. "consistent":
    delta uses every bias before that update; "plumed" (PLUMED's GREX): own terms before, partner terms after.
    Massless particles stay put, so the expected energies are the live replicas' at each other's positions
    just before the step (and, for "plumed" partner terms, just after it)."""
    if backend == "device":
        require_native()
    simulations, biases = [], []
    for k, x in enumerate((0.42, 0.55, 0.61)):
        system = pair_system(barrier=5.0, mass=0)
        out = tmp_path/f"replica{k}"
        bias = (Metadynamics(system, [distance()], height=1.0+k, pace=1, report_interval=1, output_dir=out,
                             backend=backend) if kind == "metad" else
                OPES(system, [distance()], barrier=10+5*k, pace=1, report_interval=1, output_dir=out,
                     backend=backend))
        simulations.append(simulation(system, langevin=False, x=x))
        biases.append(bias)
    hrex = ReplicaExchange(simulations, biases, temperature=300, exchange_interval=1, seed=3, output_dir=tmp_path,
                           bias_order=bias_order)
    beta = 1/(R*300)
    hrex.step(1)

    def energy_at(sim, positions):
        own = sim.context.getState(getPositions=True).getPositions(asNumpy=True)
        sim.context.setPositions(positions)
        value = sim.context.getState(getEnergy=True).getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
        sim.context.setPositions(own)
        return value

    accepted, differs = 0, 0
    for step in range(2, 12):
        positions = [s.context.getState(getPositions=True).getPositions(asNumpy=True) for s in simulations]
        pairs = [(0, 1)] if step % 2 else [(1, 2)]
        own = [energy_at(s, p) for s, p in zip(simulations, positions)]
        before = {(a, b): (energy_at(simulations[a], positions[b]), energy_at(simulations[b], positions[a]))
                  for a, b in pairs}
        counts = [b.hill_count if kind == "metad" else b.deposition_count for b in biases]
        hrex.step(1)
        # Replicas own their Hamiltonians (biases included); after an accepted swap their contexts hold the
        # partner's positions, which energy_at restores.
        after = {(a, b): (energy_at(simulations[a], positions[b]), energy_at(simulations[b], positions[a]))
                 for a, b in pairs}
        partner = before if bias_order == "consistent" else after
        _, _, rows = read_table(tmp_path/"EXCHANGES")
        for row in rows[rows[:, 1] == step]:
            a, b = int(row[2]), int(row[3])
            expected = beta*(partner[(a, b)][0]-own[a]+partner[(a, b)][1]-own[b])
            assert row[4] == pytest.approx(expected, rel=1e-9, abs=1e-9)
            differs += abs(after[(a, b)][0]+after[(a, b)][1]-sum(before[(a, b)])) > 1e-6
            accepted += int(row[6])
        # This step's deposition happened, after the attempt.
        assert [b.hill_count if kind == "metad" else b.deposition_count for b in biases] != counts
    hrex.close()
    assert accepted > 0 and differs > 0
    if kind == "metad":
        # Each replica's hill at step n sits at the configuration it held during that step, before the swap.
        _, _, index = read_table(tmp_path/"REPLICA_INDEX")
        starts = (0.42, 0.55, 0.61)
        for k, bias in enumerate(biases):
            _, _, hills = read_table(bias.output_dir/"HILLS")
            for time, center in hills[:, :2]:
                step = int(round(time/0.002))
                held = int(index[index[:, 1] == step-1][0, 2+k])
                assert center == pytest.approx(starts[held], abs=1e-6)


def test_bias_order_is_checked_and_checkpointed(tmp_path):
    def build(bias_order):
        return ReplicaExchange([simulation(pair_system(), x=0.4+0.1*k) for k in range(2)], temperature=300,
                               exchange_interval=10, seed=1, bias_order=bias_order)
    with pytest.raises(ValueError, match="bias_order"):
        build("after")
    hrex = build("plumed")
    hrex.step(20)
    paths = [tmp_path/f"{k}.zip" for k in range(2)]
    hrex.save_checkpoint(paths, tmp_path/"exchange.zip")
    with pytest.raises(ValueError, match="configuration does not match"):
        build("consistent").load_checkpoint(paths, tmp_path/"exchange.zip")
    build("plumed").load_checkpoint(paths, tmp_path/"exchange.zip")


def run_hrex(tmp_path, name, chunks, platform_name, checkpoint_after=None):
    def build():
        simulations, biases = [], []
        for k in range(3):
            system = pair_system()
            HarmonicRestraint(system, distance(), 0.4+0.1*k, 300)
            bias = OPES(system, [distance()], barrier=15, pace=50, report_interval=50,
                        output_dir=tmp_path/name/f"replica{k}") if k == 1 else None
            biases.append(bias)
            simulations.append(simulation(system, platform_name, seed=10+k, x=0.4+0.1*k))
        return ReplicaExchange(simulations, biases, temperature=300, exchange_interval=40, seed=7,
                               output_dir=tmp_path/name)
    hrex = build()
    for i, n in enumerate(chunks):
        hrex.step(n)
        if checkpoint_after == i:
            paths = [tmp_path/f"{name}{k}.zip" for k in range(3)]
            hrex.save_checkpoint(paths, tmp_path/f"{name}.zip")
            hrex.close()
            hrex = build()
            hrex.load_checkpoint(paths, tmp_path/f"{name}.zip")
    hrex.close()
    return hrex, [s.context.getState(getPositions=True).getPositions(asNumpy=True)._value for s in hrex.simulations]


@pytest.mark.parametrize("platform_name", ["Reference", "CUDA"])
def test_chunking_and_checkpoints_are_exact(tmp_path, platform_name):
    if platform_name == "CUDA":
        import os
        if os.getenv("PLUMM_TEST_CUDA") != "1":
            pytest.skip("Set PLUMM_TEST_CUDA=1")
    else:
        # The Reference platform's Langevin random numbers are one stream for every Context in the process:
        # chunking changes their interleaving, so only CUDA (one stream per Context) can be chunk-invariant.
        pytest.skip("the Reference random numbers are shared between Contexts")
    one, positions = run_hrex(tmp_path, "one", [600], platform_name)
    chunks, chunk_positions = run_hrex(tmp_path, "chunks", [1, 39, 0, 200, 117, 243], platform_name)
    restored, restored_positions = run_hrex(tmp_path, "restored", [280, 320], platform_name, checkpoint_after=0)
    for other, other_positions, name in ((chunks, chunk_positions, "chunks"), (restored, restored_positions,
                                                                               "restored")):
        for a, b in zip(other_positions, positions):
            np.testing.assert_array_equal(a, b)
        assert other.configurations == one.configurations and other.accepted == one.accepted
        for file in ("EXCHANGES", "REPLICA_INDEX", "replica1/KERNELS", "replica1/COLVAR",
                     "0/trajectory.xtc", "1/trajectory.xtc", "2/trajectory.xtc"):
            assert (tmp_path/name/file).read_bytes() == (tmp_path/"one"/file).read_bytes(), file
    assert sum(one.attempts) == 15 and 0 < sum(one.accepted) < 15


def test_rejected_attempts_leave_trajectories_unchanged(tmp_path):
    """Evaluating cross energies restores each replica's coordinates exactly (Verlet: deterministic)."""
    def build(interval):
        sims = []
        for k in range(2):
            system = pair_system(barrier=20)
            HarmonicRestraint(system, distance(), 0.4 if k == 0 else 0.6, 50000)  # Far apart: never accepted.
            sims.append(simulation(system, langevin=False, x=0.4 if k == 0 else 0.6))
        return ReplicaExchange(sims, temperature=300, exchange_interval=interval, seed=1)
    with_attempts, without = build(10), build(10_000)
    with_attempts.step(500)
    without.step(500)
    # Two replicas: their one pair (0, 1) is attempted at every other attempt, as GROMACS.
    assert sum(with_attempts.attempts) == 25 and sum(with_attempts.accepted) == 0
    for a, b in zip(with_attempts.simulations, without.simulations):
        state_a = a.context.getState(getPositions=True, getVelocities=True)
        state_b = b.context.getState(getPositions=True, getVelocities=True)
        np.testing.assert_array_equal(state_a.getPositions(asNumpy=True)._value, state_b.getPositions(asNumpy=True)._value)
        np.testing.assert_array_equal(state_a.getVelocities(asNumpy=True)._value,
                                      state_b.getVelocities(asNumpy=True)._value)


def test_ground_replica_samples_boltzmann(tmp_path):
    """Replicas with lowered barriers let the full-barrier replica cross: its r distribution is
    p(r) ~ r^2 exp(-U(r)/kT), which it does not reach alone in this run."""
    barriers = [20.0, 12.0, 6.0, 2.0]
    simulations = [simulation(pair_system(barrier=b), seed=20+k, x=0.4) for k, b in enumerate(barriers)]
    hrex = ReplicaExchange(simulations, temperature=300, exchange_interval=50, seed=3, output_dir=tmp_path)
    samples = []
    for _ in range(1600):
        hrex.step(50)
        r = np.linalg.norm(np.diff(simulations[0].context.getState(getPositions=True).getPositions(asNumpy=True)._value,
                                   axis=0))
        samples.append(r)
    hrex.close()
    samples = np.array(samples[100:])
    kT = R*300
    grid = np.linspace(0.25, 0.75, 2001)
    weight = grid**2*np.exp(-20*((grid-0.5)**2/0.01-1)**2/kT)
    expected_right = weight[grid >= 0.5].sum()/weight.sum()
    assert np.mean(samples >= 0.5) == pytest.approx(expected_right, abs=0.07)
    assert min(hrex.acceptance) > 0.2
    # The configurations moved through the ladder.
    _, _, index = read_table(tmp_path/"REPLICA_INDEX")
    assert len(set(index[:, 2].astype(int))) == 4


def build_replica(index, platform_name="Reference", output=None, fail=None, backend=None):
    """Replica ``index`` of a 3-replica umbrella ladder; replica 1 carries OPES (module level: picklable)."""
    if index == fail:
        raise RuntimeError("replica build failed on purpose")
    system = pair_system()
    HarmonicRestraint(system, distance(), 0.4+0.1*index, 300)
    bias = OPES(system, [distance()], barrier=15, pace=50, report_interval=50, backend=backend,
                output_dir=None if output is None else Path(output)/f"replica{index}") if index == 1 else None
    sim = simulation(system, platform_name, seed=10+index, x=0.4+0.1*index)
    return sim if bias is None else (sim, bias)


def run_processes(tmp_path, name, chunks, platform_name, checkpoint_after=None):
    def build():
        return ReplicaExchange.in_processes(partial(build_replica, platform_name=platform_name,
                                                    output=str(tmp_path/name)), 3, temperature=300,
                                            exchange_interval=40, seed=7, output_dir=tmp_path/name)
    hrex = build()
    for i, n in enumerate(chunks):
        hrex.step(n)
        if checkpoint_after == i:
            paths = [tmp_path/f"{name}{k}.zip" for k in range(3)]
            hrex.save_checkpoint(paths, tmp_path/f"{name}.zip")
            hrex.close()
            hrex = build()
            hrex.load_checkpoint(paths, tmp_path/f"{name}.zip")
    positions = [r.state()["positions"] for r in hrex._replicas]
    hrex.close()
    return hrex, positions



def test_processes_are_exact_on_reference(tmp_path):
    """Each worker has its own Reference random-number stream: chunked and restored runs are bit-identical."""
    require_native()
    one, positions = run_processes(tmp_path, "one", [600], "Reference")
    chunks, chunk_positions = run_processes(tmp_path, "chunks", [1, 39, 0, 200, 117, 243], "Reference")
    restored, restored_positions = run_processes(tmp_path, "restored", [280, 320], "Reference", checkpoint_after=0)
    for other, other_positions, name in ((chunks, chunk_positions, "chunks"),
                                         (restored, restored_positions, "restored")):
        for a, b in zip(other_positions, positions):
            np.testing.assert_array_equal(a, b)
        assert other.configurations == one.configurations and other.accepted == one.accepted
        for file in ("EXCHANGES", "REPLICA_INDEX", "replica1/KERNELS", "replica1/COLVAR",
                     "0/trajectory.xtc", "1/trajectory.xtc", "2/trajectory.xtc"):
            assert (tmp_path/name/file).read_bytes() == (tmp_path/"one"/file).read_bytes(), file
    assert sum(one.attempts) == 15 and 0 < sum(one.accepted) < 15


def test_processes_match_one_process_on_cuda(tmp_path):
    if os.getenv("PLUMM_TEST_CUDA") != "1":
        pytest.skip("Set PLUMM_TEST_CUDA=1")
    _, process_positions = run_processes(tmp_path, "processes", [400], "CUDA")
    threads, thread_positions = run_hrex(tmp_path, "threads", [400], "CUDA")
    for a, b in zip(process_positions, thread_positions):
        np.testing.assert_array_equal(a, b)
    for file in ("EXCHANGES", "REPLICA_INDEX", "replica1/KERNELS", "0/trajectory.xtc",
                 "1/trajectory.xtc", "2/trajectory.xtc"):
        assert (tmp_path/"processes"/file).read_bytes() == (tmp_path/"threads"/file).read_bytes(), file


def test_worker_errors_are_reported(tmp_path):
    with pytest.raises(RuntimeError, match="replica build failed on purpose"):
        ReplicaExchange.in_processes(partial(build_replica, fail=2, backend="host"), 3, temperature=300,
                                     exchange_interval=10)


class _EnergyReporter:
    """An OpenMM reporter that evaluates the energy every ``interval`` steps, as most do."""

    def __init__(self, interval):
        self.interval = interval

    def describeNextReport(self, simulation):
        return dict(steps=self.interval-simulation.currentStep % self.interval, periodic=False, include=["energy"])

    def report(self, simulation, state):
        pass


@pytest.mark.parametrize("kind", ["explore", "adaptive"])
def test_reporters_do_not_process_held_steps(tmp_path, platform_name, kind):
    """A native force processes a step at its first evaluation, and reporters evaluate the energy at the last step
    of each integration chunk. At an exchange step that step is held for the release, which must not process it
    again: every deposition (and tracker sample) there would happen twice. Reporters change nothing."""
    from plumm import BiasStack, OPESExplore
    from plumm.systems import oscillator
    from conftest import make_simulation, require_native
    require_native()

    def run(directory, reporter):
        replicas = []
        for r in range(3):
            _, system, positions, variables = oscillator()
            if kind == "explore":
                bias = OPESExplore(system, variables, temperature=300, barrier=10, pace=20, report_interval=10,
                                   output_dir=directory/str(r), backend="device")
            else:
                bias = OPES(system, variables, pace=20, report_interval=10, sigma_mode="adaptive",
                            adaptive_sigma_stride=20, sigma_min=[.01], output_dir=directory/str(r),
                            bias_backend="device", sigma_tracker="device")
            simulation = make_simulation(system, positions, platform_name, langevin=True)
            if reporter:
                simulation.reporters.append(_EnergyReporter(5))
            replicas.append((simulation, bias))
        with ReplicaExchange([s for s, _ in replicas], [BiasStack([b]) for _, b in replicas], temperature=300,
                             exchange_interval=10, seed=1, bias_order="plumed", output_dir=directory) as hrex:
            hrex.step(600)
        return [b.deposition_count for _, b in replicas], [read_table(directory/str(r)/"KERNELS")[2] for r in range(3)]

    counts, kernels = run(tmp_path/"plain", False)
    reported_counts, reported_kernels = run(tmp_path/"reported", True)
    assert counts == reported_counts
    assert counts[0] >= 25  # every PACE from 20 to 600 (after the adaptive warm-up)
    for plain, reported in zip(kernels, reported_kernels):
        assert len(np.unique(plain[:, 0])) == len(plain)  # one kernel per deposition time
        np.testing.assert_allclose(reported, plain, atol=1e-10, rtol=0)


def test_default_per_replica_trajectories_and_demux_alignment(tmp_path):
    """By default, HREX writes {rank}/trajectory.xtc for every replica aligned with post-swap REPLICA_INDEX."""
    from openmm.app.internal.xtc_utils import read_xtc

    starts = (0.41, 0.47, 0.52, 0.66)
    simulations = []
    for k, x in enumerate(starts):
        system = pair_system(barrier=5.0*(k+1), mass=0)
        if k in (1, 3):
            HarmonicRestraint(system, distance(), 0.45+0.05*k, 800)
        simulations.append(simulation(system, langevin=False, x=x))
    out = tmp_path/"default"
    with ReplicaExchange(simulations, temperature=300, exchange_interval=2, seed=42, output_dir=out) as hrex:
        hrex.step(12)

    _, _, index = read_table(out/"REPLICA_INDEX")
    assert len(index) == 7  # steps 0, 2, 4, 6, 8, 10, 12
    for rank in range(4):
        traj = out/str(rank)/"trajectory.xtc"
        assert traj.is_file()
        coords, boxes, times, steps = read_xtc(os.fsencode(traj))
        np.testing.assert_array_equal(steps, np.arange(0, 14, 2, dtype=np.int32))
        np.testing.assert_allclose(times, steps*0.002, atol=1e-5)
        np.testing.assert_array_equal(boxes, 0.0)
        # Demux alignment: each frame at step s holds the post-swap configuration recorded in REPLICA_INDEX.
        for frame_i in range(len(steps)):
            cfg = int(index[frame_i, 2+rank])
            assert coords[1, 0, frame_i] == pytest.approx(starts[cfg], abs=1e-3)

    # Custom stride (both finer and coarser than exchange_interval), and disabling via 0 / False.
    for tag, interval, expected_steps in (
        ("finer", 1, [0, 1, 2, 3, 4]),
        ("coarser", 4, [0, 4]),
        ("zero", 0, None),
        ("false", False, None),
    ):
        sims = [simulation(pair_system(), seed=10+k, x=0.4+0.1*k) for k in range(2)]
        sub = tmp_path/tag
        with ReplicaExchange(sims, temperature=300, exchange_interval=2, seed=5,
                             output_dir=sub, trajectory_interval=interval) as hrex:
            hrex.step(4)
        for rank in range(2):
            traj = sub/str(rank)/"trajectory.xtc"
            if expected_steps is None:
                assert not traj.exists()
            else:
                _, _, _, steps = read_xtc(os.fsencode(traj))
                np.testing.assert_array_equal(steps, expected_steps)

    # Checkpoint rejects mismatched trajectory_interval loudly.
    sims_a = [simulation(pair_system(), seed=1+k, x=0.4+0.1*k) for k in range(2)]
    sub_ckpt = tmp_path/"ckpt"
    with ReplicaExchange(sims_a, temperature=300, exchange_interval=5, seed=1,
                         output_dir=sub_ckpt, trajectory_interval=5) as hrex:
        hrex.step(10)
        paths = [tmp_path/f"r{k}.zip" for k in range(2)]
        hrex.save_checkpoint(paths, tmp_path/"ex.zip")
    sims_b = [simulation(pair_system(), seed=1+k, x=0.4+0.1*k) for k in range(2)]
    with ReplicaExchange(sims_b, temperature=300, exchange_interval=5, seed=1,
                         output_dir=sub_ckpt, trajectory_interval=10) as hrex:
        with pytest.raises(ValueError, match="configuration does not match"):
            hrex.load_checkpoint(paths, tmp_path/"ex.zip")


def test_default_trajectories_skip_existing_reporter(tmp_path):
    """When trajectory_interval is left at default, a replica with its own XTCReporter is not duplicated."""
    from plumm.systems import alanine

    sims = []
    for k in range(2):
        top, sys_, pos, _ = alanine()
        sim = app.Simulation(top, sys_, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("Reference"))
        sim.context.setPositions(pos)
        sim.context.setVelocitiesToTemperature(300, 10+k)
        if k == 0:
            sim.reporters.append(app.XTCReporter(str(tmp_path/"custom-0.xtc"), 5))
        sims.append(sim)
    out = tmp_path/"run"
    with ReplicaExchange(sims, temperature=300, exchange_interval=5, seed=1, output_dir=out) as hrex:
        hrex.step(10)
    assert (tmp_path/"custom-0.xtc").is_file()
    assert not (out/"0"/"trajectory.xtc").exists()
    assert (out/"1"/"trajectory.xtc").is_file()


def test_checkpoint_validates_trajectories_and_legacy_checkpoints(tmp_path):
    """Non-MPI load_checkpoint validates trajectory.xtc digests and rejects legacy/missing files loudly."""
    import json
    import zipfile

    def make_sims():
        return [simulation(pair_system(), seed=10+k, x=0.4+0.1*k) for k in range(2)]

    # 1. Post-checkpoint trajectory frames (with EXCHANGES and REPLICA_INDEX untouched) fail loudly.
    out = tmp_path/"overrun"
    paths = [tmp_path/f"r{k}.zip" for k in range(2)]
    ex_ckpt = tmp_path/"ex.zip"
    with ReplicaExchange(make_sims(), temperature=300, exchange_interval=10, seed=1,
                         output_dir=out, trajectory_interval=5) as hrex:
        hrex.step(10)
        hrex.save_checkpoint(paths, ex_ckpt)
        # Step 5 more: writes frame 15 to {0,1}/trajectory.xtc without touching EXCHANGES or REPLICA_INDEX.
        exchanges_before = (out/"EXCHANGES").read_bytes()
        index_before = (out/"REPLICA_INDEX").read_bytes()
        hrex.step(5)
        assert (out/"EXCHANGES").read_bytes() == exchanges_before
        assert (out/"REPLICA_INDEX").read_bytes() == index_before

    with ReplicaExchange(make_sims(), temperature=300, exchange_interval=10, seed=1,
                         output_dir=out, trajectory_interval=5) as hrex:
        with pytest.raises(ValueError, match="Output logs differ from checkpoint"):
            hrex.load_checkpoint(paths, ex_ckpt)

    # 2. Missing trajectory file fails with ValueError (not bare FileNotFoundError).
    out_missing = tmp_path/"missing"
    paths_m = [tmp_path/f"rm{k}.zip" for k in range(2)]
    ex_m = tmp_path/"exm.zip"
    with ReplicaExchange(make_sims(), temperature=300, exchange_interval=5, seed=2, output_dir=out_missing) as hrex:
        hrex.step(10)
        hrex.save_checkpoint(paths_m, ex_m)
    (out_missing/"0"/"trajectory.xtc").unlink()
    with ReplicaExchange(make_sims(), temperature=300, exchange_interval=5, seed=2, output_dir=out_missing) as hrex:
        with pytest.raises(ValueError, match="Output file missing"):
            hrex.load_checkpoint(paths_m, ex_m)

    # 3. Pre-trajectory checkpoint (no trajectory_interval or trajectory digests in exchange.json):
    #    default trajectory_interval fails loudly with guidance; trajectory_interval=0 resumes cleanly.
    out_legacy = tmp_path/"legacy"
    paths_l = [tmp_path/f"rl{k}.zip" for k in range(2)]
    ex_l = tmp_path/"exl.zip"
    with ReplicaExchange(make_sims(), temperature=300, exchange_interval=5, seed=3,
                         output_dir=out_legacy, trajectory_interval=0) as hrex:
        hrex.step(10)
        hrex.save_checkpoint(paths_l, ex_l)
    with zipfile.ZipFile(ex_l) as archive:
        meta = json.loads(archive.read("exchange.json"))
    meta.pop("trajectory_interval", None)
    meta.pop("last_trajectory", None)
    with zipfile.ZipFile(ex_l, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("exchange.json", json.dumps(meta, sort_keys=True))

    with ReplicaExchange(make_sims(), temperature=300, exchange_interval=5, seed=3, output_dir=out_legacy) as hrex:
        with pytest.raises(ValueError, match="trajectory_interval=0"):
            hrex.load_checkpoint(paths_l, ex_l)
    with ReplicaExchange(make_sims(), temperature=300, exchange_interval=5, seed=3,
                         output_dir=out_legacy, trajectory_interval=0) as hrex:
        hrex.load_checkpoint(paths_l, ex_l)
        hrex.step(10)
        assert not (out_legacy/"0"/"trajectory.xtc").exists()

    # 4. Mismatched per-replica trajectory set (custom reporter dropped on resume) fails loudly.
    from plumm.systems import alanine

    def make_ala_sims(with_custom):
        sims = []
        for k in range(2):
            top, sys_, pos, _ = alanine()
            sim = app.Simulation(top, sys_, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("Reference"))
            sim.context.setPositions(pos)
            sim.context.setVelocitiesToTemperature(300, 20+k)
            if with_custom and k == 0:
                sim.reporters.append(app.XTCReporter(str(tmp_path/"ala-custom-0.xtc"), 5))
            sims.append(sim)
        return sims

    out_custom = tmp_path/"custom_ckpt"
    paths_c = [tmp_path/f"rc{k}.zip" for k in range(2)]
    ex_c = tmp_path/"exc.zip"
    with ReplicaExchange(make_ala_sims(True), temperature=300, exchange_interval=5, seed=4,
                         output_dir=out_custom) as hrex:
        hrex.step(10)
        hrex.save_checkpoint(paths_c, ex_c)
    with ReplicaExchange(make_ala_sims(False), temperature=300, exchange_interval=5, seed=4,
                         output_dir=out_custom) as hrex:
        with pytest.raises(ValueError, match="trajectory configuration"):
            hrex.load_checkpoint(paths_c, ex_c)
