"""BiasStack: several driving biases on one Simulation."""

import io
import math

import cvpack
import numpy as np
import openmm as mm
import pytest

from plumm import BiasStack, Metadynamics, OPES, OPESExplore, ReplicaExchange, Variable
from plumm.io import read_table
from conftest import make_simulation, require_native


def three_particles(mass):
    system = mm.System()
    for _ in range(3):
        system.addParticle(mass)
    bond = mm.HarmonicBondForce()
    bond.addBond(0, 1, 0.5, 200)
    bond.addBond(1, 2, 0.5, 200)
    system.addForce(bond)
    return system


def variables():
    return (Variable(cvpack.Distance(0, 1, name="r1"), .05, 0, 1.5, 301),
            Variable(cvpack.Distance(1, 2, name="r2"), .05, 0, 1.5, 301))


def make_biases(system, out, backend, which=(0, 1, 2)):
    """Three biases on different schedules: OPES Explore on r1, OPES on r2, Metadynamics on r1."""
    r1, r2 = variables()
    makers = [
        lambda: OPESExplore(system, [r1], barrier=10, pace=2, report_interval=1, output_dir=out/"explore",
                            label="explore", backend=backend),
        lambda: OPES(system, [r2], barrier=15, pace=3, report_interval=2, output_dir=out/"opes", backend=backend),
        lambda: Metadynamics(system, [r1], height=1.0, pace=5, report_interval=3, output_dir=out/"metad",
                             backend=backend),
    ]
    return [makers[i]() for i in which]


def path(n):
    t = np.arange(n)
    return [[[0, 0, 0], [0.5+0.2*math.sin(0.3*k), 0, 0], [0.5+0.2*math.sin(0.3*k), 0.45+0.15*math.cos(0.17*k), 0]]
            for k in t]


@pytest.mark.parametrize("backend", ["host", "device"])
def test_stack_matches_each_bias_alone(tmp_path, backend):
    """Massless particles on a prescribed path: each bias depends only on its own CV and energy, so the stack
    writes exactly what each bias writes alone."""
    if backend == "device":
        require_native()
    frames = path(31)

    def run(which, out):
        system = three_particles(0.0)
        biases = make_biases(system, out, backend, which)
        driver = BiasStack(biases) if len(biases) > 1 else biases[0]
        sim = make_simulation(system, frames[0])
        driver.step(sim, 0)
        for frame in frames[1:]:
            sim.context.setPositions(frame)
            driver.step(sim, 1)
        for bias in biases:
            bias.close()

    run((0, 1, 2), tmp_path/"stack")
    for i, name in enumerate(("explore", "opes", "metad")):
        run((i,), tmp_path/f"alone{i}")
        for file in sorted(p.name for p in (tmp_path/"stack"/name).iterdir()):
            assert (tmp_path/"stack"/name/file).read_bytes() == (tmp_path/f"alone{i}"/name/file).read_bytes(), file


def save_version1(stack, sim, path):
    """The archive of the first BiasStack checkpoint format: a Context checkpoint in every bias's checkpoint."""
    import json
    import zipfile
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("stack.json", json.dumps(dict(version=1, biases=len(stack.biases))))
        for i, bias in enumerate(stack.biases):
            member = path.parent/f"bias{i}.zip"
            bias.save_checkpoint(sim, member)
            archive.write(member, member.name)
            member.unlink()


def run_dynamics(out, chunks, checkpoint_after=None, backend="host", save=None):
    def build():
        system = three_particles(12.0)
        stack = BiasStack(make_biases(system, out, backend))
        return stack, make_simulation(system, [[0, 0, 0], [0.5, 0, 0], [0.5, 0.45, 0]])
    stack, sim = build()
    for i, n in enumerate(chunks):
        stack.step(sim, n)
        if checkpoint_after == i:
            (save or stack.save_checkpoint.__func__)(stack, sim, out/"stack.zip")
            stack.close()
            stack, sim = build()
            stack.load_checkpoint(sim, out/"stack.zip")
    stack.close()
    return sim.context.getState(getPositions=True).getPositions(asNumpy=True)._value


@pytest.mark.parametrize("backend", ["host", "device"])
def test_stack_chunking_and_checkpoints_are_exact(tmp_path, backend):
    if backend == "device":
        require_native()
    one = run_dynamics(tmp_path/"one", [60], backend=backend)
    chunks = run_dynamics(tmp_path/"chunks", [1, 0, 13, 7, 39], backend=backend)
    restored = run_dynamics(tmp_path/"restored", [23, 37], checkpoint_after=0, backend=backend)
    old = run_dynamics(tmp_path/"old", [23, 37], checkpoint_after=0, backend=backend, save=save_version1)
    for other, name in ((chunks, "chunks"), (restored, "restored"), (old, "old")):
        np.testing.assert_array_equal(other, one)
        for bias in ("explore", "opes", "metad"):
            for file in sorted(p.name for p in (tmp_path/"one"/bias).iterdir()):
                assert (tmp_path/name/bias/file).read_bytes() == (tmp_path/"one"/bias/file).read_bytes(), file


def test_stack_checkpoint_holds_one_context_checkpoint(tmp_path):
    import zipfile
    system = three_particles(12.0)
    stack = BiasStack(make_biases(system, tmp_path, "host"))
    sim = make_simulation(system, [[0, 0, 0], [0.5, 0, 0], [0.5, 0.45, 0]])
    stack.step(sim, 10)
    stack.save_checkpoint(sim, tmp_path/"stack.zip")
    stack.close()
    with zipfile.ZipFile(tmp_path/"stack.zip") as archive:
        assert sorted(archive.namelist()) == ["bias0.zip", "bias1.zip", "bias2.zip", "context.chk", "stack.json"]
        for i in range(3):
            with zipfile.ZipFile(io.BytesIO(archive.read(f"bias{i}.zip"))) as member:
                assert "context.chk" not in member.namelist()
    from plumm.mpi import _validate_replica
    _validate_replica(tmp_path/"stack.zip", 10)


def test_stack_validation(tmp_path):
    a, b = three_particles(1.0), three_particles(1.0)
    r1, r2 = variables()
    with pytest.raises(ValueError, match="same System"):
        BiasStack([OPESExplore(a, [r1], pace=2, backend="host"), OPESExplore(b, [r2], pace=2, backend="host")])
    with pytest.raises(ValueError, match="own output_dir"):
        BiasStack([OPESExplore(a, [r1], pace=2, output_dir=tmp_path, backend="host"),
                   OPESExplore(a, [r2], pace=2, output_dir=tmp_path, backend="host")])
    with pytest.raises(TypeError, match="cannot be stacked"):
        BiasStack([object()])
    system = three_particles(1.0)
    first = OPESExplore(system, [r1], pace=2, backend="host")
    second = OPESExplore(system, [r2], pace=2, backend="host")
    stack = BiasStack([first, second])
    sim = make_simulation(system, [[0, 0, 0], [0.5, 0, 0], [0.5, 0.45, 0]])
    stack.step(sim, 4)
    with pytest.raises(ValueError, match="BiasStack"):
        first.step(sim, 1)  # Stacked biases advance together.
    with pytest.raises(ValueError, match="one BiasStack"):
        BiasStack([first])
    sim.step(1)
    with pytest.raises(ValueError, match="bias.step"):
        stack.step(sim, 1)


@pytest.mark.parametrize("bias_order", ["consistent", "plumed"])
def test_stacks_in_replica_exchange(tmp_path, bias_order):
    """Stacked replicas exchange with each bias before (or, "plumed", after for the partner) this step's update,
    as single-bias replicas do: massless particles stay put, so the expected energies are the live ones."""
    stacks, simulations = [], []
    for k, x in enumerate((0.42, 0.55)):
        system = three_particles(0.0)
        biases = make_biases(system, tmp_path/f"replica{k}", "host")
        for bias in biases:
            bias.pace, bias.report_interval = 1, 1
        stacks.append(BiasStack(biases))
        simulations.append(make_simulation(system, [[0, 0, 0], [x, 0, 0], [x, 0.4+0.1*k, 0]]))
    hrex = ReplicaExchange(simulations, stacks, temperature=300, exchange_interval=1, seed=3, output_dir=tmp_path,
                           bias_order=bias_order)
    hrex.step(1)
    beta = 1/(0.0083144626181532*300)

    def energy_at(sim, positions):
        own = sim.context.getState(getPositions=True).getPositions(asNumpy=True)
        sim.context.setPositions(positions)
        value = sim.context.getState(getEnergy=True).getPotentialEnergy()._value
        sim.context.setPositions(own)
        return value

    accepted = 0
    for step in range(2, 10):
        positions = [s.context.getState(getPositions=True).getPositions(asNumpy=True) for s in simulations]
        own = [energy_at(s, p) for s, p in zip(simulations, positions)]
        before = (energy_at(simulations[0], positions[1]), energy_at(simulations[1], positions[0]))
        counts = [[b.deposition_count if hasattr(b, "deposition_count") else b.hill_count for b in s.biases]
                  for s in stacks]
        hrex.step(1)
        after = (energy_at(simulations[0], positions[1]), energy_at(simulations[1], positions[0]))
        partner = before if bias_order == "consistent" else after
        _, _, rows = read_table(tmp_path/"EXCHANGES")
        for row in rows[rows[:, 1] == step]:
            assert row[4] == pytest.approx(beta*(partner[0]-own[0]+partner[1]-own[1]), rel=1e-9, abs=1e-9)
            accepted += int(row[6])
        assert [[b.deposition_count if hasattr(b, "deposition_count") else b.hill_count for b in s.biases]
                for s in stacks] != counts
    hrex.close()
    assert accepted > 0
