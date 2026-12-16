"""Collective MPI replica exchange with sampler-level checkpoints.

Every rank calls the same methods; each rank owns one Simulation and bias.
MPI is imported lazily so serial PLUMM installations need no MPI runtime.
"""
import json
import io
import math
import os
from pathlib import Path
import tempfile
import traceback
import zipfile

from .replica_exchange import ReplicaExchange, _LocalReplica


def _validate_replica(source, step, nested=False, shared_context=False):
    if not nested and not zipfile.is_zipfile(source):
        # A replica without a bias saves the bare (opaque) Context checkpoint.
        if Path(source).stat().st_size == 0:
            raise ValueError('Empty replica checkpoint')
        return
    with zipfile.ZipFile(source) as archive:
        if archive.testzip() is not None:
            raise ValueError('Corrupt replica checkpoint')
        names = archive.namelist()
        if 'stack.json' in names:
            meta = json.loads(archive.read('stack.json'))
            count = meta['biases']
            if meta['version'] not in (1, 2) or type(count) is not int or count < 1:
                raise ValueError('Invalid bias stack checkpoint')
            shared = meta['version'] == 2  # one Context checkpoint for every bias
            if shared and not archive.read('context.chk'):
                raise ValueError('Empty replica checkpoint payload')
            for i in range(count):
                _validate_replica(io.BytesIO(archive.read(f'bias{i}.zip')), step, nested=True, shared_context=shared)
            return
        meta = json.loads(archive.read('metadata.json'))
        # Grid biases (OPES, metadynamics, OPESExpanded) save their grid and deposition state; ExtendedABF its state.
        grid = 'grid.npy' in names
        for key in ('outputs', 'system_hash', 'integrator_xml',
                    *(('hill_count', 'adaptive_state') if grid else ('state',))):
            if key not in meta:
                raise ValueError(f'Missing bias checkpoint field: {key}')
        if meta['version'] != 1 or meta['step'] != step or not isinstance(meta['config'], dict):
            raise ValueError('Replica checkpoint step or schema mismatch')
        if not shared_context and not archive.read('context.chk'):
            raise ValueError('Empty replica checkpoint payload')
        if grid:
            import numpy as np
            values = np.load(io.BytesIO(archive.read('grid.npy')), allow_pickle=False)
            if not np.all(np.isfinite(values)):
                raise ValueError('Invalid checkpoint grid')


def _reporter_outputs(reporters):
    """The files the reporters append to: a path or an open file in ``path``, ``file`` or ``_out``, and the
    file name of OpenMM's XTCReporter (``_fileName``; it reopens the file at every report)."""
    paths = set()
    for reporter in reporters:
        for attr in ('path', 'file', '_out', '_fileName'):
            value = getattr(reporter, attr, None)
            value = getattr(value, 'name', value) if not isinstance(value, (str, Path)) else value
            if isinstance(value, (str, Path)):
                paths.add(Path(value).resolve())
    return paths


def _validate_bundle(directory, base, replicas):
    """Validate a complete generation before changing any output files."""
    run = json.loads((directory / 'run.json').read_text())
    if type(run.get('step')) is not int or run['step'] < 0 or not isinstance(run.get('sizes'), dict):
        raise ValueError('Invalid checkpoint manifest')
    if not isinstance(run.get('seconds'), (int, float)) or not math.isfinite(run['seconds']) or run['seconds'] < 0:
        raise ValueError('Invalid checkpoint elapsed time')
    with zipfile.ZipFile(directory / 'exchange.zip') as archive:
        if archive.testzip() is not None:
            raise ValueError('Corrupt exchange checkpoint')
        meta = json.loads(archive.read('exchange.json'))
        for key in ('temperature', 'exchange_interval', 'seed', 'outputs', 'last_attempt'):
            if key not in meta:
                raise ValueError(f'Missing exchange checkpoint field: {key}')
        if meta['version'] != 1 or meta['step'] != run['step'] or meta['n'] != replicas:
            raise ValueError('Exchange checkpoint step or replica count mismatch')
        if sorted(meta['configurations']) != list(range(replicas)):
            raise ValueError('Invalid replica configuration permutation')
        for key in ('attempts', 'accepted', 'probability_sums'):
            if len(meta[key]) != replicas-1:
                raise ValueError('Invalid exchange statistics')
    for rank in range(replicas):
        _validate_replica(directory / f'replica-{rank}.zip', run['step'])
    for name, size in run['sizes'].items():
        relative = Path(name)
        if relative.is_absolute() or '..' in relative.parts or not isinstance(size, int) or size < 0:
            raise ValueError(f'Invalid checkpoint output: {name}')
        path = base / relative
        if not path.resolve().is_relative_to(base.resolve()):
            raise ValueError(f'Checkpoint output escapes run directory: {name}')
        if not path.is_file() or path.stat().st_size < size:
            raise ValueError(f'Missing or truncated checkpoint output: {path}')
    return run


def _sync_directory(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


class _ReplicaProxy:
    def __init__(self, driver, owner):
        self.driver, self.owner = driver, owner

    def __getattr__(self, name):
        return lambda *args: self.driver._call(
            self.owner, lambda: getattr(self.driver.local, name)(*args))


class MPIReplicaExchange(ReplicaExchange):
    """One replica per MPI rank, with the ReplicaExchange stepping/checkpoint API.

    Construct with the local Simulation and optional bias on every rank.
    All ranks must call step(), save_checkpoint(), load_checkpoint() and close()
    collectively, with identical arguments and paths on a shared filesystem.
    Checkpoints preserve OpenMM context and PLUMM bias state, and therefore
    require compatible hardware and OpenMM versions when restored.
    """

    def __init__(self, simulation, bias=None, *, temperature, exchange_interval,
                 seed=None, output_dir=None, bias_order="consistent", trajectory_interval=None, comm=None):
        if comm is None:
            from mpi4py import MPI
            comm = MPI.COMM_WORLD
        self.comm = comm
        self.rank = comm.Get_rank()
        self.local = _LocalReplica(simulation, bias)
        self.simulations = [simulation]
        self.biases = [bias]
        self.concurrent = True
        self.elapsed_seconds = 0.0
        self._registered_outputs = set()
        if seed is None:
            seed = self._call(0, lambda: int.from_bytes(os.urandom(8), "little") >> 1)
        self._setup([_ReplicaProxy(self, r) for r in range(comm.Get_size())],
                    temperature, exchange_interval, seed, output_dir, bias_order, trajectory_interval)

    @classmethod
    def from_storage(cls, build, directory, *, comm=None, **options):
        """Restore a sampler using build(rank, append=True) on every rank.

        The factory returns (Simulation, bias) with the original systems and
        settings. All reporter paths must be below directory.
        """
        if comm is None:
            from mpi4py import MPI
            comm = MPI.COMM_WORLD
        run = cls.restore_outputs(directory, comm)
        simulation, bias = build(comm.Get_rank(), append=True)
        sampler = cls(simulation, bias, output_dir=directory, comm=comm, **options)
        checkpoint = Path(directory) / 'checkpoint'
        sampler.load_checkpoint([checkpoint / f'replica-{r}.zip' for r in range(comm.Get_size())],
                                checkpoint / 'exchange.zip')
        sampler.elapsed_seconds = run['seconds']
        return sampler

    def extend(self, steps):
        """Advance by additional steps and save a complete bundle to output_dir."""
        import time
        if self.output_dir is None:
            raise ValueError('extend() requires output_dir for checkpoint storage')
        start = time.perf_counter()
        self.step(steps)
        self.elapsed_seconds += max(self.comm.allgather(time.perf_counter() - start))
        self.save_bundle(self.output_dir, self.elapsed_seconds)

    def _call(self, owner, function):
        result = None
        if self.rank == owner:
            try:
                result = (True, function())
            except BaseException:
                result = (False, traceback.format_exc())
        ok, value = self.comm.bcast(result, root=owner)
        if not ok:
            self._failed = True
            raise RuntimeError(f"MPI replica {owner} failed:\n{value}")
        return value

    def _advance(self, steps, hold=False):
        error = None
        try:
            self.local.advance(steps, hold)
        except BaseException:
            error = traceback.format_exc()
        errors = self.comm.allgather(error)
        if any(errors):
            self._failed = True
            raise RuntimeError(f"MPI propagation failed: {errors}")

    def _open_outputs(self, append):
        self._call(0, lambda: self._open_tables(append))
        error = None
        if self.output_dir is not None and self._trajectory_enabled[self.rank]:
            path = self.output_dir/str(self.rank)/"trajectory.xtc"
            try:
                self.local.open_trajectory(str(path), append)
                self.register_output(path)
            except BaseException:
                error = traceback.format_exc()
        errors = self.comm.allgather(error)
        if any(errors):
            self._failed = True
            raise RuntimeError(f"MPI trajectory setup failed: {errors}")
        # Parent step() opens outputs while the writer mapping is empty; mark it on every rank (rank 0 has
        # no writers without output_dir), or later step() calls would desynchronise the collectives.
        self._writers.setdefault("_mpi_initialized", None)

    def _write_trajectories(self, step):
        if not self._writes_trajectories:
            return
        error = None
        if self._trajectory_enabled[self.rank]:
            try:
                self.local.write_trajectory(None)
            except BaseException:
                error = traceback.format_exc()
        errors = self.comm.allgather(error)
        if any(errors):
            self._failed = True
            raise RuntimeError(f"MPI trajectory write failed: {errors}")
        self._last_trajectory = step

    def _time(self):
        return self.local.time()

    def _current_step(self):
        steps = self.comm.allgather(self.local.step_count())
        if len(set(steps)) != 1:
            raise ValueError("All replicas must be at the same step")
        return steps[0]

    def save_checkpoint(self, paths, path):
        paths = list(paths)
        if len(paths) != len(self):
            raise ValueError("Pass one checkpoint path per replica")
        step = self._current_step()
        for replica, replica_path in zip(self._replicas, paths):
            replica.save(str(replica_path))
        # Parent metadata calls _current_step: all ranks participate.
        import hashlib
        metadata = dict(version=1, n=len(self), temperature=self.temperature,
                        exchange_interval=self.exchange_interval, trajectory_interval=self.trajectory_interval,
                        seed=self.seed, bias_order=self.bias_order, step=step, configurations=self.configurations,
                        attempts=self.attempts, accepted=self.accepted,
                        probability_sums=self.probability_sums, last_attempt=self._last_attempt,
                        last_trajectory=self._last_trajectory)
        def write():
            metadata['outputs'] = {name: hashlib.sha256(w.path.read_bytes()).hexdigest()
                                   for name, w in self._writers.items() if w is not None}
            target = Path(path)
            target.parent.mkdir(parents=True, exist_ok=True)
            fd, temporary = tempfile.mkstemp(dir=target.parent, prefix=target.name+'.')
            try:
                with os.fdopen(fd, 'wb') as stream:
                    with zipfile.ZipFile(stream, 'w', zipfile.ZIP_DEFLATED) as archive:
                        archive.writestr('exchange.json', json.dumps(metadata, sort_keys=True))
                os.replace(temporary, target)
            finally:
                if os.path.exists(temporary):
                    os.unlink(temporary)
        self._call(0, write)

    def close(self):
        if self._closed:
            return
        def close_writers():
            for writer in self._writers.values():
                if writer is not None:
                    writer.close()
        self._call(0, close_writers)
        for replica in self._replicas:
            replica.close()
        self._closed = True

    def save_bundle(self, directory, seconds=0.0):
        """Collectively checkpoint replicas, exchange state and output lengths.

        Call after step(), with all output files below directory. Retains the
        previous complete checkpoint until the new generation is published.
        """
        import shutil
        base = Path(directory)
        current, temporary, old = [base / n for n in ('checkpoint', 'checkpoint.new', 'checkpoint.old')]
        for owner in range(len(self)):
            self._call(owner, lambda: [r.flush() for r in self.local.simulation.reporters
                                      if hasattr(r, 'flush')])
        def prepare():
            shutil.rmtree(temporary, ignore_errors=True)
            temporary.mkdir(parents=True)
        self._call(0, prepare)
        self.save_checkpoint([temporary / f'replica-{r}.zip' for r in range(len(self))],
                             temporary / 'exchange.zip')
        step = self._current_step()
        paths = set(self._registered_outputs)
        bias = self.local.bias
        owners = [self, *getattr(bias, 'biases', [bias])]
        for owner in owners:
            for writer in getattr(owner, '_writers', {}).values():
                if writer is not None:
                    paths.add(Path(writer.path).resolve())
        paths.update(_reporter_outputs(self.local.simulation.reporters))
        all_paths = self.comm.allgather(list(paths))
        def publish():
            # Outputs outside the bundle directory are not rolled back (as before output registration).
            root = base.resolve()
            sizes = {str(p.relative_to(root)): p.stat().st_size
                     for group in all_paths for p in group if p.is_file() and p.is_relative_to(root)}
            (temporary / 'run.json').write_text(json.dumps(dict(step=step, seconds=seconds, sizes=sizes)))
            _validate_bundle(temporary, base, len(self))
            for name in sizes:
                with (base / name).open('rb') as stream:
                    os.fsync(stream.fileno())
            for path in temporary.iterdir():
                if path.is_file():
                    with path.open('rb') as stream:
                        os.fsync(stream.fileno())
            _sync_directory(temporary)
            shutil.rmtree(old, ignore_errors=True)
            if current.exists():
                os.replace(current, old)
                _sync_directory(base)
            os.replace(temporary, current)
            _sync_directory(base)
        self._call(0, publish)

    def register_output(self, path):
        """Register an additional output for checkpoint rollback, below the bundle directory.

        Bias writers and common OpenMM reporter file handles are discovered automatically.
        Call on the rank owning a custom reporter before saving a bundle.
        """
        self._registered_outputs.add(Path(path).resolve())

    @staticmethod
    def restore_outputs(directory, comm):
        """Collectively roll output files back before constructing append reporters.

        Returns the saved step and elapsed simulation time. Then construct the
        sampler and call load_checkpoint() using the checkpoint directory.
        """
        base = Path(directory)
        result = None
        if comm.Get_rank() == 0:
            try:
                current, old = base/'checkpoint', base/'checkpoint.old'
                errors = []
                for candidate in (current, old):
                    try:
                        run = _validate_bundle(candidate, base, comm.Get_size())
                        break
                    except (OSError, ValueError, KeyError, TypeError, AttributeError, EOFError, zipfile.BadZipFile) as exc:
                        errors.append(f'{candidate}: {exc}')
                else:
                    raise ValueError('No valid checkpoint generation: ' + '; '.join(errors))
                if candidate == old:
                    import shutil
                    if current.exists():
                        shutil.rmtree(current)
                    os.replace(old, current)
                    _sync_directory(base)
                for name, size in run['sizes'].items():
                    with open(base/name, 'r+b') as stream:
                        stream.truncate(size)
                # Files absent from the saved manifest may be user analysis or notes.
                # Only outputs explicitly recorded by that generation are rolled back.
                result = (True, run)
            except BaseException:
                result = (False, traceback.format_exc())
        ok, value = comm.bcast(result, root=0)
        if not ok:
            raise RuntimeError(value)
        return value
