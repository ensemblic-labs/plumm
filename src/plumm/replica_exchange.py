"""Hamiltonian replica exchange with PLUMM biases on any replica (GROMACS + PLUMED -hrex semantics)."""

import hashlib
import json
import math
import os
from pathlib import Path
import multiprocessing
import tempfile
import threading
import traceback
import zipfile

import numpy as np
import openmm as mm
from openmm import unit

from .abf import _MASK, _splitmix
from ._restore import has_barostat, rebuild_context_from_state
from .io import TableWriter, XTCWriter
from .variables import positive_int, scalar
from .walkers import device_rings, finish


def _resolve_trajectory_interval(trajectory_interval, exchange_interval):
    """Return (interval, auto_skip_existing) for per-replica XTC trajectory output."""
    if trajectory_interval is None:
        return exchange_interval, True
    if trajectory_interval is False or (not isinstance(trajectory_interval, bool) and trajectory_interval == 0):
        return 0, False
    return positive_int(trajectory_interval, "trajectory_interval"), False


def _file_sha256(path):
    """Streaming SHA-256 hex digest of a file (handles large XTC trajectories without reading them whole)."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while chunk := stream.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def _uniform(seed, attempt, pair):
    """Uniform deviate in [0, 1) for one pair of one exchange attempt (counter-based, as plumm.abf.gaussian)."""
    h = _splitmix(_splitmix(_splitmix(seed) ^ (attempt & _MASK)) ^ pair)
    return (h >> 11)*2.0**-53




class _LocalReplica:
    """A replica in this process: its Simulation and optional driving bias, behind the calls the exchange needs."""

    def __init__(self, simulation, bias=None):
        if bias is not None:
            if not callable(getattr(bias, "step", None)):
                raise TypeError("A replica bias must provide step(simulation, steps)")
            system = getattr(bias, "_system", None)
            if system is not None and system is not simulation.system:
                raise ValueError("Each bias must be built on its own replica's System")
            if getattr(bias, "_walkers", None) is not None:
                raise ValueError("A replica bias cannot also belong to MultipleWalkers")
        self.simulation, self.bias = simulation, bias
        self._trajectory = None

    def describe(self):
        from openmm import app
        getter = getattr(self.simulation.integrator, "getTemperature", None)
        has_traj = any(isinstance(r, (app.XTCReporter, app.DCDReporter)) for r in self.simulation.reporters)
        return dict(particles=self.simulation.system.getNumParticles(),
                    temperature=None if getter is None else scalar(getter(), unit.kelvin),
                    has_trajectory_reporter=has_traj)

    def step_count(self):
        return self.simulation.currentStep

    def time(self):
        return self.simulation.context.getTime().value_in_unit(unit.picosecond)

    def advance(self, steps, hold=False):
        """Integrate; with hold, the bias keeps its last step's update (and reports) for release()."""
        if self.bias is None:
            self.simulation.step(steps)
            return
        holding = hold and hasattr(self.bias, "_hold")
        if holding:
            self.bias._hold = True
        try:
            self.bias.step(self.simulation, steps)
        finally:
            if holding:
                self.bias._hold = False

    def release(self):
        """Process a held step at this replica's own (pre-exchange) configuration."""
        if self.bias is not None and getattr(self.bias, "_held", False):
            self.bias.step(self.simulation, 0)

    def state(self):
        """Positions (nm), velocities (nm/ps), box vectors (nm) and potential energy (kJ/mol), as plain arrays."""
        state = self.simulation.context.getState(getPositions=True, getVelocities=True, getEnergy=True)
        return dict(positions=state.getPositions(asNumpy=True).value_in_unit(unit.nanometer),
                    velocities=state.getVelocities(asNumpy=True).value_in_unit(unit.nanometer/unit.picosecond),
                    box=np.array(state.getPeriodicBoxVectors(asNumpy=True).value_in_unit(unit.nanometer)),
                    energy=state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole))

    def set_configuration(self, state, velocities=True):
        context = self.simulation.context
        context.setPeriodicBoxVectors(*(mm.Vec3(*row) for row in state["box"]))
        context.setPositions(state["positions"])
        if velocities:
            context.setVelocities(state["velocities"])
        # The first energy evaluation after the box or positions are replaced is occasionally wrong (by up to 1e8
        # MJ) when the System has a compiled ExpandedEnergyForce (OPES_EXPANDED, on the device), and a later
        # evaluation at the same configuration is right. Make that evaluation here, so that neither the swap
        # energies nor the next integration step see it.
        context.getState(getEnergy=True)

    def energy_at(self, own, other):
        """This replica's potential energy at another configuration; its own coordinates are then restored."""
        self.set_configuration(other, velocities=False)
        energy = self.simulation.context.getState(getEnergy=True).getPotentialEnergy()
        self.set_configuration(own, velocities=False)
        return energy.value_in_unit(unit.kilojoule_per_mole)

    def save(self, path):
        if self.bias is None:
            Path(path).write_bytes(self.simulation.context.createCheckpoint())
        else:
            self.bias.save_checkpoint(self.simulation, path)

    def load(self, path):
        if self.bias is None:
            self.simulation.context.loadCheckpoint(Path(path).read_bytes())
            if has_barostat(self.simulation.system):  # see _restore.py
                rebuild_context_from_state(self.simulation)
        else:
            self.bias.load_checkpoint(self.simulation, path)

    def open_trajectory(self, path, append=False):
        self._trajectory = XTCWriter(path, self.simulation.system.getNumParticles(), append=append)

    def write_trajectory(self, state=None):
        if self._trajectory is None:
            return
        periodic = self.simulation.system.usesPeriodicBoundaryConditions()
        if state is None:
            s = self.simulation.context.getState(getPositions=True)
            positions = s.getPositions(asNumpy=True).value_in_unit(unit.nanometer)
            box = np.array(s.getPeriodicBoxVectors(asNumpy=True).value_in_unit(unit.nanometer)) if periodic else None
        else:
            positions = state["positions"]
            box = state["box"] if periodic else None
        self._trajectory.write(positions, box, self.time(), self.step_count())

    def close(self):
        if self._trajectory is not None:
            self._trajectory.close()
            self._trajectory = None
        if self.bias is not None and hasattr(self.bias, "close"):
            self.bias.close()


def _replica_worker(connection, build, index):
    """Worker process: build replica ``index`` with build(index), then serve _LocalReplica calls."""
    try:
        built = build(index)
        replica = _LocalReplica(*built) if isinstance(built, tuple) else _LocalReplica(built)
        connection.send(("ok", replica.describe()))
    except BaseException:
        connection.send(("error", traceback.format_exc()))
        return
    while True:
        try:
            name, args = connection.recv()
        except EOFError:
            break
        try:
            connection.send(("ok", getattr(replica, name)(*args)))
        except BaseException:
            connection.send(("error", traceback.format_exc()))
        if name == "close":
            break


class _ProcessReplica:
    """A replica in its own worker process (see ReplicaExchange.in_processes): the _LocalReplica calls by pipe."""

    def __init__(self, context, build, index):
        self.connection, child = context.Pipe()
        self.process = context.Process(target=_replica_worker, args=(child, build, index),
                                       name=f"plumm-replica-{index}", daemon=True)
        self.process.start()
        child.close()
        self.index = index
        self._description = self._receive()

    def _receive(self):
        try:
            status, value = self.connection.recv()
        except EOFError:
            raise RuntimeError(f"Replica {self.index}'s worker process exited") from None
        if status == "error":
            raise RuntimeError(f"Replica {self.index} failed in its worker process:\n{value}")
        return value

    def send(self, name, *args):
        self.connection.send((name, args))

    def call(self, name, *args):
        self.send(name, *args)
        return self._receive()

    def describe(self):
        return self._description

    def __getattr__(self, name):
        if name in ("step_count", "time", "advance", "release", "state", "set_configuration", "energy_at", "save",
                    "load", "open_trajectory", "write_trajectory"):
            return lambda *args: self.call(name, *args)
        raise AttributeError(name)

    def close(self):
        if self.process.is_alive():
            try:
                self.call("close")
            finally:
                self.process.join(timeout=60)
        self.connection.close()


class ReplicaExchange:
    """Hamiltonian replica exchange between neighbouring replicas, as GROMACS mdrun -replex with PLUMED (-hrex).

    ``simulations`` are N OpenMM Simulations, one per replica, each with its
    own System. The Hamiltonians may differ in any way: different forces or
    parameters, PLUMM restraints and walls (ordinary forces in a System), and
    at most one PLUMM bias per replica that drives its integration
    (``biases[i]``: OPES, OPESExplore, Metadynamics, ExtendedABF or
    MovingRestraint, built on that replica's System; None for plain
    ``Simulation.step``). Each bias belongs to its replica's Hamiltonian and
    stays with it; configurations move.

    Every ``exchange_interval`` steps (from the first multiple after step 0),
    neighbours (i-1, i) with i % 2 == (step/exchange_interval) % 2 attempt an
    exchange, as GROMACS. Each replica's full potential energy, biases
    included, is evaluated at its partner's coordinates (and box):

        delta = beta*[U_a(x_b) - U_a(x_a) + U_b(x_a) - U_b(x_b)]

    When an attempt falls on a step where a bias updates (deposits a hill,
    updates OPES), ``bias_order`` sets which bias each term sees:

    - "consistent" (default): all four terms use each bias before this step's
      update, so delta is a Metropolis ratio of one joint distribution. Each
      bias then updates at its own pre-exchange configuration, and the
      configurations swap.
    - "plumed": as GROMACS + PLUMED (PLUMED's GREX): U_a(x_a) before the
      update, U_a(x_b) after it, so a new hill at x_a counts only in the
      partner term (delta larger by V_hill(x_b) >= 0). Use it to reproduce
      GROMACS + PLUMED exchange statistics (on alanine dipeptide it lowered
      an unbiased/METAD pair's acceptance from 0.528 to 0.507, as GROMACS).

    Only biases that hold their update for the exchange (OPES, OPESExplore,
    Metadynamics) are affected; ExtendedABF and MovingRestraint update
    before both terms in either order.

    The exchange is accepted if delta <= 0, else with probability exp(-delta)
    (0 beyond delta = 100), from a counter-based uniform deviate keyed by
    ``seed``, the attempt and the pair, so runs are chunk-invariant and
    restart exactly. Accepted pairs swap positions, velocities and box
    vectors. All replicas share ``temperature``; integrators with a
    temperature must use it.

    Between attempts the replicas integrate in threads; those on one GPU take
    turns (see plumm.walkers.device_rings and ``concurrent``). With
    ReplicaExchange.in_processes each replica runs in its own worker process
    instead, all concurrently (on one GPU, overlapping under CUDA MPS).
    Outputs in ``output_dir``:
    ``EXCHANGES`` (one row per attempted pair: time, step, replicas, delta,
    probability, accepted), ``REPLICA_INDEX`` (after each attempt, the
    configuration in each replica, as GROMACS demux's replica_index.xvg), and
    per-replica compressed trajectories ``{rank}/trajectory.xtc`` for every
    replica (controlled by ``trajectory_interval``; defaults to
    ``exchange_interval``, skipping replicas that already have an OpenMM
    ``XTCReporter`` or ``DCDReporter``; pass ``0`` or ``False`` to disable).
    """

    def __init__(self, simulations, biases=None, *, temperature, exchange_interval, seed=None, output_dir=None,
                 concurrent=None, bias_order="consistent", trajectory_interval=None):
        self.simulations = list(simulations)
        n = len(self.simulations)
        self.biases = [None]*n if biases is None else list(biases)
        if len(self.biases) != n:
            raise ValueError("Pass one bias (or None) per replica")
        if len({id(s.context) for s in self.simulations}) != n or len({id(s.system) for s in self.simulations}) != n:
            raise ValueError("Each replica needs its own Simulation and System")
        if concurrent not in (None, True, False):
            raise ValueError("concurrent must be None (by device), True or False")
        self.concurrent = concurrent
        self._setup([_LocalReplica(s, b) for s, b in zip(self.simulations, self.biases)], temperature,
                    exchange_interval, seed, output_dir, bias_order, trajectory_interval)

    @classmethod
    def in_processes(cls, build, replicas, *, temperature, exchange_interval, seed=None, output_dir=None,
                     start_method="spawn", bias_order="consistent", trajectory_interval=None):
        """Run each replica in its own worker process, built there by ``build(index)``.

        ``build`` must be picklable (a module-level function) and return the
        replica's Simulation, or (Simulation, driving bias). Replicas then
        integrate concurrently between attempts: on one GPU, CUDA MPS lets
        their kernels overlap (each process is one MPS client). Exchanges, the
        criterion and the outputs are those of ReplicaExchange; each worker
        writes its bias's outputs, trajectory and checkpoints itself. Errors
        in a worker are raised here with its traceback. ``simulations`` and
        ``biases`` are None (they live in the workers).
        """
        self = cls.__new__(cls)
        self.simulations = self.biases = None
        self.concurrent = True
        context = multiprocessing.get_context(start_method)
        handles = []
        try:
            for index in range(int(replicas)):
                handles.append(_ProcessReplica(context, build, index))
            self._setup(handles, temperature, exchange_interval, seed, output_dir, bias_order, trajectory_interval)
        except BaseException:
            for handle in handles:
                handle.close()
            raise
        return self

    def _setup(self, replicas, temperature, exchange_interval, seed, output_dir, bias_order, trajectory_interval=None):
        if bias_order not in ("consistent", "plumed"):
            raise ValueError('bias_order must be "consistent" or "plumed"')
        self.bias_order = bias_order
        self._replicas = replicas
        n = len(replicas)
        if n < 2:
            raise ValueError("Replica exchange needs at least two replicas")
        descriptions = [r.describe() for r in replicas]
        if len({d["particles"] for d in descriptions}) != 1:
            raise ValueError("All replicas must have the same particles")
        self.temperature = scalar(temperature, unit.kelvin)
        if self.temperature <= 0:
            raise ValueError("temperature must be positive")
        self.beta = 1/(unit.MOLAR_GAS_CONSTANT_R.value_in_unit(unit.kilojoule_per_mole/unit.kelvin)*self.temperature)
        for d in descriptions:
            if d["temperature"] is not None and abs(d["temperature"]-self.temperature) > 1e-9*self.temperature:
                raise ValueError("Every integrator must use the replica-exchange temperature (Hamiltonian exchange)")
        self.exchange_interval = positive_int(exchange_interval, "exchange_interval")
        self.trajectory_interval, self._trajectory_auto = _resolve_trajectory_interval(
            trajectory_interval, self.exchange_interval)
        self.seed = int.from_bytes(os.urandom(8), "little") >> 1 if seed is None else int(seed)
        if not 0 <= self.seed < 2**63:
            raise ValueError("seed must be in [0, 2**63)")
        self.output_dir = None if output_dir is None else Path(output_dir)
        self._trajectory_enabled = [
            self.output_dir is not None and self.trajectory_interval > 0
            and not (self._trajectory_auto and d.get("has_trajectory_reporter", False))
            for d in descriptions
        ]
        self._writes_trajectories = any(self._trajectory_enabled)
        # configurations[i]: the configuration (by starting replica) now in replica i.
        self.configurations = list(range(n))
        self.attempts = [0]*(n-1)
        self.accepted = [0]*(n-1)
        self.probability_sums = [0.0]*(n-1)
        self._last_attempt = 0
        self._last_trajectory = -1
        self._cached_states = None
        self._writers = {}
        self._failed = False
        self._closed = False

    def __len__(self):
        return len(self._replicas)

    @property
    def acceptance(self):
        """Accepted/attempted exchanges per neighbouring pair (i, i+1); NaN before any attempt."""
        return [a/t if t else math.nan for a, t in zip(self.accepted, self.attempts)]

    @property
    def mean_probability(self):
        """Mean acceptance probability per pair, as GROMACS's "average probabilities"."""
        return [p/t if t else math.nan for p, t in zip(self.probability_sums, self.attempts)]

    # Stepping.

    def step(self, steps):
        """Advance every replica by ``steps``, attempting exchanges at multiples of exchange_interval."""
        if self._closed:
            raise RuntimeError("This replica exchange has been closed")
        if self._failed:
            raise RuntimeError("A replica failed; the replicas are no longer synchronised")
        if isinstance(steps, bool) or int(steps) != steps or steps < 0:
            raise ValueError("steps must be a nonnegative integer")
        current = self._current_step()
        if not self._writers:
            self._open_outputs(append=False)
            if current == 0:
                if "REPLICA_INDEX" in self._writers:
                    self._writers["REPLICA_INDEX"].write([self._time(), 0, *self.configurations])
                self._write_trajectories(0)
        target = current+int(steps)
        while True:
            current = self._current_step()
            if current > 0 and current % self.exchange_interval == 0 and current > self._last_attempt:
                self._attempt(current)
            if (self._writes_trajectories and current > 0 and current % self.trajectory_interval == 0
                    and current > self._last_trajectory):
                self._write_trajectories(current)
            if current >= target:
                break
            end = min(target, current+self.exchange_interval-current % self.exchange_interval)
            if self._writes_trajectories:
                end = min(end, current+self.trajectory_interval-current % self.trajectory_interval)
            self._advance(end-current, hold=end % self.exchange_interval == 0)

    def _current_step(self):
        steps = {r.step_count() for r in self._replicas}
        if len(steps) != 1:
            raise ValueError("All replicas must be at the same step")
        return steps.pop()

    def _time(self):
        return self._replicas[0].time()

    def _advance(self, steps, hold=False):
        self._cached_states = None
        errors = []
        if self.simulations is None:
            # Worker processes: start all, then wait for all.
            for replica in self._replicas:
                replica.send("advance", steps, hold)
            for replica in self._replicas:
                try:
                    replica._receive()
                except BaseException as error:
                    errors.append(error)
            if errors:
                self._failed = True
                raise errors[0]
            return
        rings = device_rings(self.simulations, self.concurrent)

        def run(ring):
            try:
                for rank in ring:
                    self._replicas[rank].advance(steps, hold)
                    if len(ring) > 1:
                        finish(self.simulations[rank])
            except BaseException as error:
                errors.append(error)

        if len(rings) == 1:
            run(rings[0])
        else:
            threads = [threading.Thread(target=run, args=(ring,), name=f"plumm-replicas-{k}", daemon=True)
                       for k, ring in enumerate(rings)]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()
        if errors:
            self._failed = True
            raise errors[0]

    # Exchanges.

    def _attempt(self, step):
        """One exchange attempt at this step (all replicas there), as GROMACS's neighbour exchange."""
        attempt = step//self.exchange_interval
        parity = attempt % 2
        replicas = self._replicas
        states = [r.state() for r in replicas]
        time = self._time()
        decisions = []
        # Own energies (in states) are before this step's bias update; "plumed" updates before the partner terms.
        if self.bias_order == "plumed":
            self._release()
        for i in range(1, len(self)):
            if i % 2 != parity:
                continue
            a, b = i-1, i
            u_ab = replicas[a].energy_at(states[a], states[b])
            u_ba = replicas[b].energy_at(states[b], states[a])
            delta = self.beta*(u_ab-states[a]["energy"]+u_ba-states[b]["energy"])
            if not math.isfinite(delta):
                raise FloatingPointError(f"Non-finite exchange energy between replicas {a} and {b}")
            if delta <= 0:
                probability, accept = 1.0, True
            else:
                probability = 0.0 if delta > 100 else math.exp(-delta)
                accept = _uniform(self.seed, attempt, i) < probability
            decisions.append((a, b, delta, probability, accept))
        # Then each bias updates (deposits, reports) at its own configuration, as PLUMED's at this step,
        # before the configurations move.
        if self.bias_order == "consistent":
            self._release()
        for a, b, delta, probability, accept in decisions:
            self.attempts[a] += 1
            self.probability_sums[a] += probability
            if accept:
                self.accepted[a] += 1
                replicas[a].set_configuration(states[b])
                replicas[b].set_configuration(states[a])
                states[a], states[b] = states[b], states[a]
                self.configurations[a], self.configurations[b] = self.configurations[b], self.configurations[a]
            if "EXCHANGES" in self._writers:
                self._writers["EXCHANGES"].write([time, step, a, b, delta, probability, int(accept)])
        self._last_attempt = step
        if self.simulations is not None and len(self.simulations) == len(self._replicas):
            self._cached_states = (step, states)
        if "REPLICA_INDEX" in self._writers:
            self._writers["REPLICA_INDEX"].write([time, step, *self.configurations])

    def _release(self):
        if self.simulations is None:
            for replica in self._replicas:
                replica.send("release")
            errors = []
            for replica in self._replicas:
                try:
                    replica._receive()
                except BaseException as error:
                    errors.append(error)
            if errors:
                self._failed = True
                raise errors[0]
            return
        for replica in self._replicas:
            replica.release()

    # Outputs and checkpoints.

    def _schemas(self):
        n = len(self)
        return {"EXCHANGES": ["time", "step", "replica_a", "replica_b", "delta", "probability", "accepted"],
                "REPLICA_INDEX": ["time", "step", *(f"replica{i}" for i in range(n))]}

    def _open_tables(self, append):
        if self.output_dir is None:
            return
        for name, fields in self._schemas().items():
            if not append and (self.output_dir/name).exists():
                raise FileExistsError(self.output_dir/name)
            self._writers[name] = TableWriter(self.output_dir/name, fields, append=append, fmt=" %.17g")

    def _open_trajectories(self, append):
        if self.output_dir is None or not self._writes_trajectories:
            return
        for rank, (replica, enabled) in enumerate(zip(self._replicas, self._trajectory_enabled)):
            if enabled:
                replica.open_trajectory(str(self.output_dir/str(rank)/"trajectory.xtc"), append)

    def _open_outputs(self, append):
        self._open_tables(append)
        self._open_trajectories(append)

    def _write_trajectories(self, step):
        if not self._writes_trajectories:
            return
        cached = self._cached_states if self._cached_states is not None and self._cached_states[0] == step else None
        self._cached_states = None
        if self.simulations is None:
            active = [r for r, enabled in zip(self._replicas, self._trajectory_enabled) if enabled]
            for replica in active:
                replica.send("write_trajectory", None)
            errors = []
            for replica in active:
                try:
                    replica._receive()
                except BaseException as error:
                    errors.append(error)
            if errors:
                self._failed = True
                raise errors[0]
        else:
            for rank, (replica, enabled) in enumerate(zip(self._replicas, self._trajectory_enabled)):
                if enabled:
                    replica.write_trajectory(None if cached is None else cached[1][rank])
        self._last_trajectory = step

    def _output_digests(self):
        digests = {name: _file_sha256(w.path) for name, w in self._writers.items() if w is not None}
        if self.output_dir is not None and self._writers:
            for rank, enabled in enumerate(self._trajectory_enabled):
                if enabled:
                    rel = f"{rank}/trajectory.xtc"
                    digests[rel] = _file_sha256(self.output_dir/rel)
        return digests

    def _metadata(self):
        return dict(version=1, n=len(self), temperature=self.temperature, exchange_interval=self.exchange_interval,
                    trajectory_interval=self.trajectory_interval, seed=self.seed, bias_order=self.bias_order,
                    step=self._current_step(), configurations=self.configurations, attempts=self.attempts,
                    accepted=self.accepted, probability_sums=self.probability_sums, last_attempt=self._last_attempt,
                    last_trajectory=self._last_trajectory, outputs=self._output_digests())

    def save_checkpoint(self, paths, path):
        """Write each replica's checkpoint to paths[i] (its bias's save_checkpoint, or the Simulation's) and
        the exchange state to ``path`` (atomically)."""
        paths = list(paths)
        if len(paths) != len(self):
            raise ValueError("Pass one checkpoint path per replica")
        self._current_step()
        for replica, replica_path in zip(self._replicas, paths):
            replica.save(str(replica_path))
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, temporary = tempfile.mkstemp(dir=path.parent, prefix=path.name+".")
        try:
            with os.fdopen(fd, "wb") as stream:
                with zipfile.ZipFile(stream, "w", zipfile.ZIP_DEFLATED) as archive:
                    archive.writestr("exchange.json", json.dumps(self._metadata(), sort_keys=True))
            os.replace(temporary, path)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)

    def load_checkpoint(self, paths, path):
        """Restore fresh replicas (and biases) from save_checkpoint's files, before the first step()."""
        if self._writers:
            raise ValueError("Restore before the first step()")
        with zipfile.ZipFile(path) as archive:
            metadata = json.loads(archive.read("exchange.json"))
        expected = dict(n=len(self), temperature=self.temperature, exchange_interval=self.exchange_interval,
                        seed=self.seed, bias_order=self.bias_order)
        metadata.setdefault("bias_order", "consistent")
        if metadata["version"] != 1 or any(metadata[k] != v for k, v in expected.items()):
            raise ValueError("Checkpoint replica-exchange configuration does not match")
        if "trajectory_interval" not in metadata:
            if self._writes_trajectories:
                raise ValueError(
                    "Checkpoint was saved without per-replica trajectories; pass trajectory_interval=0 to resume it")
        elif metadata["trajectory_interval"] != self.trajectory_interval:
            raise ValueError("Checkpoint replica-exchange configuration does not match")
        for replica, replica_path in zip(self._replicas, paths):
            replica.load(str(replica_path))
        if self._current_step() != metadata["step"]:
            raise ValueError("Checkpoint step mismatch")
        if bool(metadata["outputs"]) != (self.output_dir is not None):
            raise ValueError("Checkpoint and run must use the same output policy")
        if self.output_dir is not None:
            expected_outputs = set(self._schemas())
            for rank, enabled in enumerate(self._trajectory_enabled):
                if enabled:
                    expected_outputs.add(f"{rank}/trajectory.xtc")
            if set(metadata["outputs"]) != expected_outputs:
                raise ValueError(
                    "Checkpoint output files do not match this run's trajectory configuration; "
                    "pass matching reporters and trajectory_interval")
            for name, digest in metadata["outputs"].items():
                output_path = self.output_dir/name
                if not output_path.is_file():
                    raise ValueError(f"Output file missing for checkpoint: {output_path}; "
                                     "restore matching outputs or use a new run")
                if _file_sha256(output_path) != digest:
                    raise ValueError("Output logs differ from checkpoint; restore matching logs or use a new run")
        self.configurations = metadata["configurations"]
        self.attempts, self.accepted = metadata["attempts"], metadata["accepted"]
        self.probability_sums = metadata["probability_sums"]
        self._last_attempt = metadata["last_attempt"]
        self._last_trajectory = metadata.get("last_trajectory", metadata["step"])
        self._open_outputs(append=True)

    def close(self):
        if self._closed:
            return
        for writer in self._writers.values():
            writer.close()
        for replica in self._replicas:
            replica.close()
        self._closed = True

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
