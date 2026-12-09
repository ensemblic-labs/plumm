"""MPIReplicaExchange worker for tests/test_mpi.py; run under mpirun with two ranks.

    hrex_worker.py run DIR STEPS      fresh run with outputs in DIR; final positions to DIR.positions-RANK.npy
    hrex_worker.py nooutput           two step() calls without an output directory
    hrex_worker.py fresh DIR          100 steps, checkpoint, 100 more; positions and EXCHANGES kept beside DIR
    hrex_worker.py resume DIR         restore DIR's checkpoint, extend by 100 steps, compare with fresh

Replicas are alanine dipeptide in vacuum on the Reference platform, each with OPES on a different torsion.
"""
from pathlib import Path
import shutil
import sys

from mpi4py import MPI
import numpy as np
import openmm as mm
from openmm import app, unit

from plumm import MPIReplicaExchange, OPES, ReplicaExchange
from plumm.systems import alanine

OPTIONS = dict(temperature=300, exchange_interval=20, seed=42, bias_order="plumed")


def build(rank, directory=None, *, langevin=False, append=False):
    """Replica rank: (Simulation, OPES bias). Verlet dynamics are deterministic, so an MPI run can be
    compared exactly with the in-process ReplicaExchange (whose Reference contexts share one RNG)."""
    topology, system, positions, variables = alanine()
    bias = OPES(system, [variables[rank % 2]], temperature=300, barrier=10, pace=10, report_interval=10,
                output_dir=None if directory is None else Path(directory)/str(rank))
    if langevin:
        integrator = mm.LangevinMiddleIntegrator(300, 1, 0.001)
        integrator.setRandomNumberSeed(100+rank)
    else:
        integrator = mm.VerletIntegrator(0.001)
    simulation = app.Simulation(topology, system, integrator, mm.Platform.getPlatformByName("Reference"))
    simulation.context.setPositions(positions)
    simulation.context.setVelocitiesToTemperature(300*unit.kelvin, 200+rank)
    if langevin and directory is not None:
        # Rolled back on restore: XTCReporter keeps only its file name. A file outside the bundle directory is not.
        Path(directory).mkdir(parents=True, exist_ok=True)
        path = Path(directory)/f"trajectory-{rank}.xtc"
        simulation.reporters.append(app.XTCReporter(str(path), 50, append=append))
        simulation.reporters.append(OutsideReporter(Path(directory).parent/f"{Path(directory).name}.outside-{rank}"))
    return simulation, bias


class OutsideReporter:
    def __init__(self, path):
        self.file = open(path, "a")

    def describeNextReport(self, simulation):
        return (50, False, False, False, False)

    def report(self, simulation, state):
        self.file.write(f"{simulation.currentStep}\n")
        self.file.flush()


def positions(simulation):
    return simulation.context.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(unit.nanometer)


def in_process(directory, steps, replicas=2):
    """The same run with ReplicaExchange in one process (the reference for the MPI run)."""
    pairs = [build(rank, directory) for rank in range(replicas)]
    with ReplicaExchange([s for s, _ in pairs], [b for _, b in pairs], output_dir=directory, **OPTIONS) as hrex:
        hrex.step(steps)
        return [positions(s) for s, _ in pairs]


def main():
    comm = MPI.COMM_WORLD
    rank, mode = comm.rank, sys.argv[1]
    if mode == "nooutput":
        simulation, bias = build(rank)
        with MPIReplicaExchange(simulation, bias, comm=comm, **OPTIONS) as hrex:
            hrex.step(40)
            hrex.step(40)
            assert simulation.currentStep == 80 and hrex.attempts == [2]  # odd attempts only, with two replicas
    elif mode == "run":
        base, steps = Path(sys.argv[2]), int(sys.argv[3])
        simulation, bias = build(rank, base)
        with MPIReplicaExchange(simulation, bias, output_dir=base, comm=comm, **OPTIONS) as hrex:
            hrex.step(steps)
            np.save(f"{base}.positions-{rank}.npy", positions(simulation))
    else:
        base = Path(sys.argv[2])
        expected = base.parent/f"{base.name}.expected"
        if mode == "resume":
            hrex = MPIReplicaExchange.from_storage(lambda r, append: build(r, base, langevin=True, append=append),
                                                   base, comm=comm, **OPTIONS)
        else:
            hrex = MPIReplicaExchange(*build(rank, base, langevin=True), output_dir=base, comm=comm, **OPTIONS)
        simulation = hrex.local.simulation
        with hrex:
            if mode == "resume":
                assert simulation.currentStep == 100
                if rank == 0:
                    assert (base/'analysis-notes.txt').read_text() == 'updated after checkpoint'
                hrex.extend(100)
                np.testing.assert_array_equal(positions(simulation), np.load(f"{expected}-{rank}.npy"))
                if rank == 0:
                    assert (base/"EXCHANGES").read_bytes() == Path(f"{expected}-EXCHANGES").read_bytes()
                assert (base/f"trajectory-{rank}.xtc").read_bytes() == Path(f"{expected}-{rank}.xtc").read_bytes()
            else:
                hrex.step(100)
                if rank == 0:
                    (base/'analysis-notes.txt').write_text('before checkpoint')
                hrex.save_bundle(base)
                if rank == 0:
                    (base/'analysis-notes.txt').write_text('updated after checkpoint')
                hrex.step(100)
                np.save(f"{expected}-{rank}.npy", positions(simulation))
                shutil.copyfile(base/f"trajectory-{rank}.xtc", f"{expected}-{rank}.xtc")
                if rank == 0:
                    shutil.copyfile(base/"EXCHANGES", f"{expected}-EXCHANGES")
    if rank == 0:
        print("PASS", mode, flush=True)


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        import traceback
        traceback.print_exc()
        sys.stdout.flush()
        MPI.COMM_WORLD.Abort(1)
