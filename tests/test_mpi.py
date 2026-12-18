"""MPIReplicaExchange under mpirun with two ranks (tests/mpi/hrex_worker.py).

Skipped unless mpirun and mpi4py work together; PLUMM_TEST_MPI=1 makes a broken MPI setup fail instead.
"""
import functools
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pytest

WORKER = Path(__file__).parent/"mpi"/"hrex_worker.py"


@functools.cache
def _mpi_problem():
    mpirun = shutil.which("mpirun")
    if mpirun is None:
        return "mpirun not found"
    probe = subprocess.run([mpirun, "-np", "1", sys.executable, "-c", "from mpi4py import MPI"],
                           capture_output=True, text=True, timeout=120)
    return None if probe.returncode == 0 else f"mpi4py does not load under mpirun: {probe.stderr.strip()[-300:]}"


@pytest.fixture
def mpirun():
    problem = _mpi_problem()
    if problem:
        if os.getenv("PLUMM_TEST_MPI") == "1":
            pytest.fail(problem)
        pytest.skip(f"{problem} (set PLUMM_TEST_MPI=1 to require MPI)")

    def run(*args):
        result = subprocess.run([shutil.which("mpirun"), "-np", "2", sys.executable, str(WORKER), *map(str, args)],
                                capture_output=True, text=True, timeout=600)
        assert result.returncode == 0 and f"PASS {args[0]}" in result.stdout, result.stdout+result.stderr
    return run


def test_matches_in_process_replica_exchange(mpirun, tmp_path):
    """Same systems, biases and seed: the MPI run makes the same exchange decisions and ends at the same
    coordinates as ReplicaExchange in one process."""
    sys.path.insert(0, str(WORKER.parent))
    try:
        from hrex_worker import in_process
    finally:
        sys.path.remove(str(WORKER.parent))
    mpirun("run", tmp_path/"mpi", 200)
    expected = in_process(tmp_path/"serial", 200)
    exchanges = (tmp_path/"serial"/"EXCHANGES").read_bytes()
    assert exchanges.count(b"\n") == 6  # header and five attempts (odd attempts only, with two replicas)
    assert (tmp_path/"mpi"/"EXCHANGES").read_bytes() == exchanges
    assert (tmp_path/"mpi"/"REPLICA_INDEX").read_bytes() == (tmp_path/"serial"/"REPLICA_INDEX").read_bytes()
    for rank in range(2):
        np.testing.assert_array_equal(np.load(tmp_path/f"mpi.positions-{rank}.npy"), expected[rank])
        assert (tmp_path/"mpi"/str(rank)/"KERNELS").read_bytes() == (tmp_path/"serial"/str(rank)/"KERNELS").read_bytes()
        assert (tmp_path/"mpi"/str(rank)/"trajectory.xtc").read_bytes() == (
            tmp_path/"serial"/str(rank)/"trajectory.xtc").read_bytes()


def test_steps_without_output_directory(mpirun):
    """Repeated step() calls stay collective when no output files are written."""
    mpirun("nooutput")


def test_restart_continues_exactly(mpirun, tmp_path):
    """A fresh process restored from save_bundle() reproduces the uninterrupted run, and rolls back the
    outputs written after the checkpoint."""
    mpirun("fresh", tmp_path/"run")
    mpirun("resume", tmp_path/"run")


def test_reporter_outputs_include_openmm_file_reporters(tmp_path):
    """Output discovery for rollback: OpenMM's file reporters and a reporter holding an open file."""
    from openmm import app
    from plumm.mpi import _reporter_outputs

    class Own:
        def __init__(self, path):
            self.file = open(path, "a")

    reporters = [app.XTCReporter(str(tmp_path/"t.xtc"), 10), app.DCDReporter(str(tmp_path/"t.dcd"), 10),
                 app.StateDataReporter(str(tmp_path/"state.csv"), 10, step=True), Own(tmp_path/"ENERGY")]
    assert _reporter_outputs(reporters) == {(tmp_path/n).resolve() for n in ("t.xtc", "t.dcd", "state.csv", "ENERGY")}


def test_validate_replica_accepts_abf_and_bare_context_checkpoints(tmp_path):
    """Replica checkpoints without an OPES-style grid: ExtendedABF's, and a replica without a bias."""
    from plumm import ExtendedABF
    from plumm.mpi import _validate_replica
    from test_abf import double_well_system, distance_variable, simulation as abf_simulation
    system = double_well_system()
    abf = ExtendedABF(system, [distance_variable()], temperature=300, output_dir=tmp_path/"abf")
    simulation = abf_simulation(system)
    abf.step(simulation, 10)
    abf.save_checkpoint(simulation, tmp_path/"abf.zip")
    _validate_replica(tmp_path/"abf.zip", 10)
    with pytest.raises(ValueError, match="step"):
        _validate_replica(tmp_path/"abf.zip", 20)
    (tmp_path/"bare.chk").write_bytes(simulation.context.createCheckpoint())
    _validate_replica(tmp_path/"bare.chk", 10)
    (tmp_path/"empty.chk").write_bytes(b"")
    with pytest.raises(ValueError, match="Empty"):
        _validate_replica(tmp_path/"empty.chk", 10)


@pytest.mark.parametrize("damage", ["manifest", "payload", "step"])
def test_restore_falls_back_to_previous_valid_bundle(tmp_path, damage):
    import json
    import zipfile
    import io
    grid = io.BytesIO()
    np.save(grid, np.zeros(2), allow_pickle=False)
    from plumm.mpi import MPIReplicaExchange

    class Comm:
        def Get_rank(self): return 0
        def Get_size(self): return 2
        def bcast(self, value, root): return value

    (tmp_path / 'output').write_bytes(b'abcdef')
    old = tmp_path / 'checkpoint.old'
    old.mkdir()
    (old / 'run.json').write_text(json.dumps({'step': 100, 'seconds': 1, 'sizes': {'output': 3}}))
    for name in ('exchange.zip', 'replica-0.zip', 'replica-1.zip'):
        with zipfile.ZipFile(old / name, 'w') as archive:
            if name == 'exchange.zip':
                archive.writestr('exchange.json', json.dumps(dict(version=1, step=100, n=2,
                    configurations=[0, 1], attempts=[0], accepted=[0], probability_sums=[0],
                    temperature=300, exchange_interval=10, seed=1, outputs={}, last_attempt=100)))
            else:
                archive.writestr('metadata.json', json.dumps(dict(version=1, step=100, config={}, hill_count=0, adaptive_state={}, outputs={}, system_hash="test", integrator_xml="test")))
                archive.writestr('context.chk', b'context')
                archive.writestr('grid.npy', grid.getvalue())
    current = tmp_path / 'checkpoint'
    current.mkdir()
    if damage == 'manifest':
        (current / 'run.json').write_bytes(b'')
    else:
        shutil.copytree(old, current, dirs_exist_ok=True)
        with zipfile.ZipFile(current / 'replica-0.zip', 'w') as archive:
            if damage == 'payload':
                archive.writestr('unrelated.txt', 'not a checkpoint')
            else:
                archive.writestr('metadata.json', json.dumps(dict(version=1, step=200, config={}, hill_count=0, adaptive_state={}, outputs={}, system_hash="test", integrator_xml="test")))
                archive.writestr('context.chk', b'context')
                archive.writestr('grid.npy', grid.getvalue())
    (tmp_path / 'notes.txt').write_text('keep this analysis')
    run = MPIReplicaExchange.restore_outputs(tmp_path, Comm())
    assert (tmp_path / 'notes.txt').read_text() == 'keep this analysis'
    assert run['step'] == 100
    assert (tmp_path / 'output').read_bytes() == b'abc'
    assert (current / 'run.json').stat().st_size > 0


def test_mpi_default_trajectories_and_bundle_rollback(tmp_path):
    """MPIReplicaExchange writes {rank}/trajectory.xtc for all ranks by default and rolls them back on restore."""
    import threading
    import openmm as mm
    from openmm import app, unit
    from openmm.app.internal.xtc_utils import read_xtc
    from plumm.mpi import MPIReplicaExchange
    from plumm.systems import alanine

    class _Hub:
        def __init__(self, size):
            self.size = size
            self.barrier = threading.Barrier(size)
            self.bcast_val = None
            self.gathered = [None] * size

    class _Comm:
        def __init__(self, hub, rank):
            self.hub, self.rank = hub, rank

        def Get_rank(self):
            return self.rank

        def Get_size(self):
            return self.hub.size

        def bcast(self, value, root=0):
            if self.rank == root:
                self.hub.bcast_val = value
            self.hub.barrier.wait()
            out = self.hub.bcast_val
            self.hub.barrier.wait()
            return out

        def allgather(self, value):
            self.hub.gathered[self.rank] = value
            self.hub.barrier.wait()
            out = list(self.hub.gathered)
            self.hub.barrier.wait()
            return out

    def make_sim(rank):
        top, system, pos, _ = alanine()
        sim = app.Simulation(top, system, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("Reference"))
        sim.context.setPositions(pos)
        sim.context.setVelocitiesToTemperature(300 * unit.kelvin, 200 + rank)
        return sim, None

    def run_in_threads(fn):
        hub = _Hub(2)
        errors = []

        def target(rank):
            try:
                fn(_Comm(hub, rank), rank)
            except BaseException as exc:
                errors.append((rank, exc))

        threads = [threading.Thread(target=target, args=(r,)) for r in range(2)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        if errors:
            raise errors[0][1]

    # Run 40 steps, checkpoint at 20, overrun to 40, then restore and extend to 40: trajectories match byte-for-byte.
    out = tmp_path / "run"
    expected = {}

    def fresh(comm, rank):
        sim, bias = make_sim(rank)
        with MPIReplicaExchange(sim, bias, temperature=300, exchange_interval=10,
                                seed=11, output_dir=out, comm=comm) as hrex:
            hrex.step(20)
            hrex.save_bundle(out)
            hrex.step(20)
            expected[rank] = (out / str(rank) / "trajectory.xtc").read_bytes()

    run_in_threads(fresh)
    for rank in range(2):
        _, _, _, steps = read_xtc(os.fsencode(out / str(rank) / "trajectory.xtc"))
        np.testing.assert_array_equal(steps, [0, 10, 20, 30, 40])

    def resume(comm, rank):
        with MPIReplicaExchange.from_storage(
            lambda r, append=True: make_sim(r), out, comm=comm,
            temperature=300, exchange_interval=10, seed=11,
        ) as hrex:
            hrex.extend(20)

    run_in_threads(resume)
    for rank in range(2):
        assert (out / str(rank) / "trajectory.xtc").read_bytes() == expected[rank]
