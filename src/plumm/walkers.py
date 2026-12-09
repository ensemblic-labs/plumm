"""Multiple walkers sharing one adaptive bias (PLUMED WALKERS_MPI)."""

import threading

from openmm import unit


def device_rings(simulations, concurrent=None):
    """Groups of simulations (indices) that integrate in turn: those sharing a GPU, the CPU platform or Reference.

    concurrent=True runs every simulation concurrently (except on Reference,
    whose random numbers are one stream for every Context in the process),
    False makes all of them take turns. See MultipleWalkers.
    """
    if concurrent is False:
        return [list(range(len(simulations)))]
    rings = {}
    for rank, simulation in enumerate(simulations):
        platform = simulation.context.getPlatform()
        name = platform.getName()
        if name == "Reference":
            key = (name,)
        elif concurrent:
            key = rank
        elif name == "CPU":
            key = (name,)  # The simulations would share the same cores.
        else:
            properties = [p for p in ("OpenCLPlatformIndex", "DeviceIndex") if p in platform.getPropertyNames()]
            key = (name, *(platform.getPropertyValue(simulation.context, p) for p in properties))
        rings.setdefault(key, []).append(rank)
    return list(rings.values())


def finish(simulation):
    """Wait until the device has run this simulation's queued work.

    Simulation.step returns once its kernels are queued. When simulations take
    turns on one GPU, the next Context would start while this one still runs,
    and the GPU time-slices between them: about 15% of throughput lost with
    1000-step turns and half with 100-step turns (alanine dipeptide, GTX 1650
    Ti). A positions download blocks; an empty getState does not.
    """
    simulation.context.getState(getPositions=True)


class WalkerAborted(RuntimeError):
    """Raised in a walker whose exchange was abandoned because another walker failed."""


class _Exchange:
    """Allgather between walker threads: each deposition is one rendezvous of all walkers.

    Walkers in one ring (see MultipleWalkers._rings) also integrate one at a
    time, in rank order. Every walker makes the same sequence of integration
    calls, so the turns stay aligned.
    """

    def __init__(self, size):
        self.size = size
        self._barrier = threading.Barrier(size)
        self._items = [None]*size
        self._rings = {}  # rank -> the ranks it takes turns with
        self._turn = {}   # ring -> the rank whose turn it is
        self._turns = threading.Condition()
        self._aborted = False

    def set_rings(self, rings):
        rings = [tuple(ring) for ring in rings if len(ring) > 1]
        self._rings = {rank: ring for ring in rings for rank in ring}
        self._turn = {ring: ring[0] for ring in rings}

    def integrate(self, rank, simulation, steps):
        ring = self._rings.get(rank)
        if ring is None:
            simulation.step(steps)
            return
        with self._turns:
            self._turns.wait_for(lambda: self._turn[ring] == rank or self._aborted)
            if self._aborted:
                raise WalkerAborted("Another walker failed")
            try:
                simulation.step(steps)
                finish(simulation)
            finally:
                self._turn[ring] = ring[(ring.index(rank)+1) % len(ring)]
                self._turns.notify_all()

    def allgather(self, rank, step, item):
        self._items[rank] = (step, item)
        self._wait()
        items = list(self._items)
        # Nobody overwrites a slot for the next exchange until everyone has read this one.
        self._wait()
        if any(s != step for s, _ in items):
            raise RuntimeError(f"Walkers deposited at different steps: {[s for s, _ in items]}")
        return [item for _, item in items]

    def _wait(self):
        try:
            self._barrier.wait()
        except threading.BrokenBarrierError:
            raise WalkerAborted("Another walker failed; this walker stopped at its next deposition") from None

    def abort(self):
        self._barrier.abort()
        with self._turns:
            self._aborted = True
            self._turns.notify_all()


class MultipleWalkers:
    """Several simulations that build one bias together, as PLUMED's WALKERS_MPI.

    ``biases`` are identically configured OPES, OPESExplore or Metadynamics
    instances, one per walker, each built on its own System (the walkers may
    use different starting structures, seeds or platforms, but the same step
    size). At every deposition each walker computes its kernel or hill from
    its own CVs and bias, and every walker then adds all of them in walker
    order, so all walkers hold the same bias at all times:

    - METAD: each walker's height comes from its own bias energy.
    - OPES_METAD: the walkers' weights are summed first, so the sample size
      that shrinks the bandwidths (neff, or the counter in EXPLORE) counts
      every walker; each kernel uses its walker's own adaptive-sigma estimate;
      the kernels are compressed in turn and the normalisation is updated once.

    ``step(simulations, steps)`` advances all walkers by ``steps``, each in its
    own thread. Walkers on different GPUs integrate concurrently (OpenMM
    releases the GIL). Walkers that share a GPU, or the CPU platform, take
    turns in walker order: OpenMM Contexts on one GPU do not run concurrently,
    and competing threads only cost CPU time and throughput. ``concurrent=True``
    runs every walker concurrently and ``concurrent=False`` makes all of them
    take turns. Reference walkers always take turns, because that platform's
    random number generator is one stream shared by every Context in the
    process (and is not thread-safe). Only
    the first walker writes KERNELS/HILLS (and DeltaF); every walker writes
    its own COLVAR, so outputs need one directory per walker.

    Not supported: device-resident deposition (deposition='device', implied by
    backend='device'), since every deposition needs the other walkers; use
    bias_backend='device' (and sigma_tracker='device') instead. A walker in an
    OPES excluded region contributes no kernel at that deposition (PLUMED
    leaves this case undefined).
    """

    def __init__(self, biases, *, concurrent=None):
        self.biases = list(biases)
        if concurrent not in (None, True, False):
            raise ValueError("concurrent must be None (by device), True or False")
        self.concurrent = concurrent
        if not self.biases:
            raise ValueError("MultipleWalkers needs at least one bias")
        first = self.biases[0]
        from .abf import ExtendedABF
        if any(isinstance(b, ExtendedABF) for b in self.biases):
            raise ValueError("MultipleWalkers supports OPES, OPESExplore and Metadynamics, not ExtendedABF")
        if len({id(b) for b in self.biases}) != len(self.biases):
            raise ValueError("Each walker needs its own bias instance")
        if len({id(b._system) for b in self.biases}) != len(self.biases):
            raise ValueError("Each walker needs its own System")
        for bias in self.biases:
            if type(bias) is not type(first) or bias._config != first._config:
                raise ValueError("All walkers must use the same bias class and configuration")
            if bias.deposition == "device":
                raise ValueError("Multiple walkers exchange every deposition, which deposition='device' (or "
                                 "backend='device') keeps inside each Context; use bias_backend='device' "
                                 "(and sigma_tracker='device') instead")
            if bias._walkers is not None or bias._simulation is not None:
                raise ValueError("Group fresh biases, before their first step()")
        directories = [b.output_dir.resolve() for b in self.biases if b.output_dir is not None]
        if len(set(directories)) != len(directories):
            raise ValueError("Each walker needs its own output_dir")
        self._exchange = _Exchange(len(self.biases))
        self._failed = False
        for rank, bias in enumerate(self.biases):
            bias._walkers = self._exchange
            bias._walker_rank = rank
            # Checkpoints restore only into the same walker of a group of the same size.
            bias._config.update(walkers=len(self.biases), walker=rank)

    def __len__(self):
        return len(self.biases)

    def step(self, simulations, steps):
        """Advance every walker by ``steps``; walker i drives simulations[i]."""
        simulations = list(simulations)
        if len(simulations) != len(self.biases):
            raise ValueError("Pass one Simulation per walker")
        if isinstance(steps, bool) or int(steps) != steps or steps < 0:
            raise ValueError("steps must be a nonnegative integer")
        if self._failed:
            raise RuntimeError("A walker failed; the walkers no longer share one bias")
        if len({s.currentStep for s in simulations}) != 1:
            raise ValueError("All walkers must be at the same step")
        sizes = {s.integrator.getStepSize().value_in_unit(unit.picosecond) for s in simulations}
        if len(sizes) != 1:
            raise ValueError("All walkers must use the same step size (depositions are scheduled by time)")
        self._exchange.set_rings(self._rings(simulations))
        errors = [None]*len(self.biases)

        def run(rank):
            try:
                self.biases[rank].step(simulations[rank], int(steps))
            except BaseException as error:
                errors[rank] = error
                self._exchange.abort()

        threads = [threading.Thread(target=run, args=(rank,), name=f"plumm-walker-{rank}", daemon=True)
                   for rank in range(len(self.biases))]
        for thread in threads:
            thread.start()
        try:
            for thread in threads:
                thread.join()
        except BaseException:
            # Interrupted: stop the others at their next deposition.
            self._failed = True
            self._exchange.abort()
            raise
        failures = [e for e in errors if e is not None]
        if failures:
            self._failed = True
            # Report the walker that failed, not those stopped because of it.
            raise next((e for e in failures if not isinstance(e, WalkerAborted)), failures[0])

    def _rings(self, simulations):
        """Groups of walkers that integrate in turn: those sharing a device (see the class docstring)."""
        return device_rings(simulations, self.concurrent)

    def freeze(self):
        """Keep applying the shared bias without updating it (OPES only)."""
        for bias in self.biases:
            bias.freeze()

    def unfreeze(self):
        for bias in self.biases:
            bias.unfreeze()

    def save_checkpoint(self, simulations, paths):
        """One checkpoint per walker (see GridBias.save_checkpoint), all at the same step."""
        simulations, paths = list(simulations), list(paths)
        if len(simulations) != len(self.biases) or len(paths) != len(self.biases):
            raise ValueError("Pass one Simulation and one path per walker")
        if len({s.currentStep for s in simulations}) != 1:
            raise ValueError("All walkers must be at the same step")
        for bias, simulation, path in zip(self.biases, simulations, paths):
            bias.save_checkpoint(simulation, path)

    def load_checkpoint(self, simulations, paths):
        """Restore every walker from save_checkpoint's files, before the first step()."""
        simulations, paths = list(simulations), list(paths)
        if len(simulations) != len(self.biases) or len(paths) != len(self.biases):
            raise ValueError("Pass one Simulation and one path per walker")
        for bias, simulation, path in zip(self.biases, simulations, paths):
            bias.load_checkpoint(simulation, path)
        if len({s.currentStep for s in simulations}) != 1:
            raise ValueError("The checkpoints are from different steps")

    def close(self):
        for bias in self.biases:
            bias.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
