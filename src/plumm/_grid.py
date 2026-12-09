"""Shared native OpenMM grid infrastructure for adaptive biases."""

import hashlib
import io
import json
import math
import os
from pathlib import Path
import pickle
import re
import tempfile
import zipfile

import numpy as np
import openmm as mm
from openmm import unit
from scipy.special import logsumexp

from ._driver import drive
from ._restore import has_barostat, rebuild_context_from_state
from .io import TableWriter
from .variables import attach_force, scalar

_PYTHON_FUNCTION = re.compile(r'function="([0-9a-f]+)"')


def _rounded_arrays(saved, current, found):
    """Whether two unpickled CV functions are equal but for float arrays that agree to rounding (1e-12 of the
    array's scale); adds {this run's array bytes: the checkpoint's} for those to found."""
    if type(saved) is not type(current):
        return False
    if isinstance(saved, np.ndarray):
        if saved.shape != current.shape or saved.dtype != current.dtype:
            return False
        if np.array_equal(saved, current):
            return True
        scale = max(1.0, float(np.abs(saved).max()))
        if saved.dtype.kind != "f" or not np.allclose(saved, current, rtol=0, atol=1e-12*scale):
            return False
        found[np.ascontiguousarray(current).tobytes()] = np.ascontiguousarray(saved).tobytes()
        return True
    if isinstance(saved, dict):
        return saved.keys() == current.keys() and all(_rounded_arrays(saved[k], current[k], found) for k in saved)
    if isinstance(saved, (list, tuple)):
        return len(saved) == len(current) and all(_rounded_arrays(x, y, found) for x, y in zip(saved, current))
    if hasattr(saved, "__dict__") and not isinstance(saved, type):
        return _rounded_arrays(vars(saved), vars(current), found)
    return saved == current


def _swap_arrays(xml, swaps):
    """xml with the array bytes in its PythonForce pickles swapped as swaps gives."""
    def swap(match):
        data = bytes.fromhex(match.group(1))
        for new, old in swaps.items():
            data = data.replace(new, old)
        return f'function="{data.hex()}"'
    return _PYTHON_FUNCTION.sub(swap, xml) if swaps else xml


def _rounding_swaps(saved, current, found=None):
    """Match a checkpoint's bias configuration to this run's, allowing CV functions (PythonForce pickles) whose float
    arrays differ only by rounding: BLAS centres a FittedFrame's reference with other last bits on other CPUs.
    Returns {this run's array bytes: the checkpoint's}, which turn every pickle of this run into the checkpoint's,
    or None when the configurations differ."""
    found = {} if found is None else found
    if type(saved) is not type(current):
        return None
    if isinstance(saved, dict):
        if saved.keys() != current.keys():
            return None
        return found if all(_rounding_swaps(saved[k], current[k], found) is not None for k in saved) else None
    if isinstance(saved, list):
        if len(saved) != len(current):
            return None
        return found if all(_rounding_swaps(x, y, found) is not None for x, y in zip(saved, current)) else None
    if saved == current:
        return found
    if not isinstance(saved, str) or _PYTHON_FUNCTION.sub("", saved) != _PYTHON_FUNCTION.sub("", current):
        return None
    for old, new in zip(_PYTHON_FUNCTION.findall(saved), _PYTHON_FUNCTION.findall(current)):
        if old != new and not _rounded_arrays(pickle.loads(bytes.fromhex(old)), pickle.loads(bytes.fromhex(new)),
                                              found):
            return None
    return found if _swap_arrays(current, found) == saved else None


class GridBias:
    """Shared OpenMM grid lifecycle, IO, and exact checkpoints."""

    # Set when the device holds a newer bias grid than the host copy.
    _grid_stale = False

    @property
    def grid(self):
        if self._grid_stale:
            self._sync_grid()
        return self._grid

    @grid.setter
    def grid(self, value):
        self._grid = value

    # Device-resident deposition (deposition="device"): the force deposits by itself.
    deposition = "host"
    _device_dirty = True

    # Multiple walkers (plumm.walkers.MultipleWalkers): the shared exchange and this walker's rank.
    _walkers = None
    _walker_rank = 0

    def _exchange(self, step, item):
        """Every walker's item for this deposition, in walker order (PLUMED's Allgather)."""
        return self._walkers.allgather(self._walker_rank, step, item)

    def _integrate(self, simulation, steps):
        if self._walkers is None:
            simulation.step(steps)
        else:
            self._walkers.integrate(self._walker_rank, simulation, steps)

    def _deposition_paused(self):
        return False

    # The last step that deposited. A step deposits once: a second deposition at it means the step was processed
    # twice (an energy evaluation that processed a held step, a restore that replayed one), which no later check
    # of the bias can tell from a real kernel.
    _deposited_step = -1

    def _claim_deposition(self, step):
        if step <= self._deposited_step:
            raise RuntimeError(f"{self.label}: step {step} deposits twice (the last deposition was at step "
                               f"{self._deposited_step}); the bias cannot be trusted from here")
        self._deposited_step = step

    def _stepping_forces(self):
        """The native forces that process a step (deposit, sample) at its first evaluation while this bias drives."""
        return [self.force] if self.deposition == "device" and not self._deposition_paused() else []

    # Replica exchange (plumm.ReplicaExchange): with _hold set, step() stops before the last step's events
    # (reports, deposition, sampling), so that the exchange sees the bias before this step's update, as PLUMED's.
    # The next step() call, step(simulation, 0) in the exchange, processes them first.
    _hold = False
    _held = False

    def step(self, simulation, steps):
        """Advance in chunks between events, reporting before deposition at shared boundaries.

        Step zero is reported but does not deposit (as in PLUMED). Splitting a
        run into arbitrary chunk lengths preserves event scheduling.
        """
        if self._stack is not None:
            raise ValueError("This bias belongs to a BiasStack; advance it with the stack's step()")
        drive([self], simulation, steps, self._hold)

    # The BiasStack that drives this bias, if any.
    _stack = None
    # Set by BiasStack.load_checkpoint: the System before any member restored its grid into it, and the rounding swaps
    # (_rounding_swaps) of all members' checkpoints.
    _pristine_system_xml = None
    _restore_swaps = None

    # Driver hooks (plumm._driver.drive). With device-resident deposition the
    # force deposits by itself; Python stops only at reports and at the end to
    # read its state and records (outputs, diagnostics, errors).

    def _drive_begin(self, simulation, fresh):
        if self.deposition != "device":
            self._host_begin(simulation, fresh)
            return
        context = simulation.context
        if self._device_dirty:
            self._push_device(context)
            self._device_dirty = False
        held, self._held = self._held, False
        self.force.setActive(context, not self._deposition_paused(), fresh or held)
        if held:
            self._device_events(simulation)
        if fresh:
            try:
                values, energy, time = self._observe_device(simulation)
                self._open_outputs()
                self.force.processCurrentStep(context)
                self._pull_device(context)
                self._report(time, values, energy)
            except Exception:
                self.close()
                raise

    def _drive_next(self, simulation, target):
        current = simulation.currentStep
        if self.deposition != "device":
            return self._host_next(simulation, target)
        return min(target, current+self.report_interval-current % self.report_interval)

    def _drive_events(self, simulation, step):
        if self.deposition != "device":
            self._host_events(simulation, step)
        else:
            # A report, or the end of this call: a deposition due there happens now.
            self._device_events(simulation)

    def _drive_hold(self):
        if self.deposition != "device":
            self._host_hold()
        else:
            self._held = True

    def _drive_end(self, simulation):
        if self.deposition == "device":
            self.force.setActive(simulation.context, False)
        else:
            self._host_end(simulation)

    def _host_end(self, simulation):
        pass

    def _device_events(self, simulation):
        """The current step's report and deposition (its first processing), then the device records."""
        context = simulation.context
        if simulation.currentStep % self.report_interval == 0:
            values, energy, time = self._observe_device(simulation)
            self.force.processCurrentStep(context)
            self._pull_device(context)
            self._report(time, values, energy)
        else:
            if simulation.currentStep % self.pace == 0:
                self.force.processCurrentStep(context)
            self._pull_device(context)

    def _observe_device(self, simulation):
        """CVs and the bias before this step's deposition (PLUMED PRINT order), without processing the step."""
        values, _, time = self._observe(simulation, include_energy=False)
        energy = self.force.getBiasEnergy(simulation.context)
        if not math.isfinite(energy):
            raise ValueError("Non-finite bias energy")
        return values, energy, time

    def _device_records(self, context):
        """Return (state, counts, deposited records as [time, step, record], log)."""
        from . import native
        state, counts = self.force.getDepositionState(context)
        log = self.force.getDepositionLog(context)
        return state, counts, log[log[:, 2+native.R_STATUS] == 1], log

    def _raise_device_errors(self, state, log):
        """Raise a device deposition error, after the caller has written the records before it."""
        from . import native
        for row in log:
            if row[2+native.R_STATUS] < 0:
                self._device_error(state, int(row[1]))
        if state[native.S_ERROR] != 0:
            self._device_error(state, None)

    def _device_error(self, state, step):
        from . import native
        code, index, value = int(state[native.S_ERROR]), int(state[native.S_ERROR_INDEX]), state[native.S_ERROR_VALUE]
        where = "" if step is None else f" (deposition at step {step})"
        if code == native.E_DOMAIN:
            raise ValueError(f"CV {self.variables[index].name}={value} left its finite grid domain{where}")
        messages = {
            native.E_WEIGHT: (FloatingPointError, "OPES reweighting overflow/underflow"),
            native.E_WARMUP: (ValueError, "Adaptive sigma warmup is incomplete"),
            native.E_ADAPTIVE_SIGMA: (ValueError, "Adaptive sigma is too small; provide sigma_min or a longer warmup"),
            native.E_BANDWIDTH: (ValueError, "OPES bandwidth became smaller than twice the grid spacing; "
                                             "increase grid_points or sigma_min"),
            native.E_NORMALIZATION: (FloatingPointError, "Invalid OPES normalisation"),
        }
        error, message = messages[code]
        raise error(message+where)

    def _sync_grid(self):
        """Download the device bias grid node values."""
        self._grid_stale = False
        self._grid[:] = self.force.getBiasGridInContext(self._simulation.context).reshape(self._grid.shape)

    def _validate_basins(self, basins):
        if basins is None:
            return None
        if self.bias_factor is None:
            raise ValueError("DeltaF estimation currently requires well-tempered metadynamics")
        if len(basins) != 2:
            raise ValueError("basins must contain regions A and B")
        converted = []
        masks = []
        for region in basins:
            if len(region) != len(self.variables):
                raise ValueError("Each basin needs one (lower, upper) pair per CV")
            converted.append([])
            mask = np.ones(self.grid.shape, dtype=bool)
            for i, (bounds, v) in enumerate(zip(region, self.variables)):
                low, high = [scalar(b, v.cv.getUnit()) for b in bounds]
                if not v.minimum <= low < high <= v.maximum:
                    raise ValueError("Basin bounds must be ordered and inside the grid")
                converted[-1].append([low, high])
                shape = [1]*len(self.variables)
                shape[-1-i] = v.grid_points
                mask &= ((v.axis >= low) & (v.axis < high)).reshape(shape)
            if not np.any(mask):
                raise ValueError("Basin contains no grid points")
            masks.append(mask)
        if np.any(masks[0] & masks[1]):
            raise ValueError("Basins must not overlap")
        self._basin_masks = masks
        return converted

    def _open_outputs(self, append=False):
        if self.output_dir is None:
            return
        schemas = self._schemas()
        if self._walker_rank > 0:
            # The walkers share one bias: as in PLUMED, only the first writes KERNELS/HILLS (and DeltaF).
            schemas = {name: schema for name, schema in schemas.items() if name == "COLVAR"}
        if not append:
            for name in schemas:
                if (self.output_dir/name).exists():
                    raise FileExistsError(self.output_dir/name)
        for name, (fields, constants) in schemas.items():
            self._writers[name] = TableWriter(self.output_dir/name, fields, constants, append,
                                              fmt="%23.16g" if name in {"HILLS", "KERNELS"} else " %f",
                                              allow_nonfinite=name == "DeltaF")

    def _bind(self, simulation, restoring=False):
        if self._closed:
            raise RuntimeError("This bias has been closed")
        if simulation.system is not self._system:
            raise ValueError("Simulation must use the System given to the bias")
        if self._simulation is not None and self._simulation is not simulation:
            raise ValueError("A bias instance can only drive one Simulation")
        if self._simulation is None:
            if simulation.currentStep != 0 and not restoring:
                raise ValueError("Start at step zero or restore a PLUMM checkpoint")
            if not (simulation.integrator.getIntegrationForceGroups() & (1 << self.force.getForceGroup())):
                raise ValueError("The integrator excludes the bias force group")
            self._simulation = simulation
            self._last_step = simulation.currentStep
            self._system_hash = hashlib.sha256(
                (self._pristine_system_xml or mm.XmlSerializer.serialize(self._system)).encode()).hexdigest()
            self._integrator_xml = mm.XmlSerializer.serialize(simulation.integrator)
        if simulation.currentStep != self._last_step:
            raise ValueError("Use bias.step(), not simulation.step(), during adaptive biasing")

    def _observe(self, simulation, include_energy=True):
        """Read validated CVs; return ``None`` for energy when it is not needed."""
        values = [v.normalize(value) for v, value in zip(
            self.variables, self.force.getCollectiveVariableValues(simulation.context))]
        for value, v in zip(values, self.variables):
            if not math.isfinite(value) or (not v.periodic and not v.minimum <= value <= v.maximum):
                raise ValueError(f"CV {v.name}={value} left its finite grid domain")
        if not include_energy:
            return values, None, simulation.context.getTime().value_in_unit(unit.picosecond)
        state = simulation.context.getState(energy=True, groups={self.force.getForceGroup()})
        energy = state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
        if not math.isfinite(energy):
            raise ValueError("Non-finite bias energy")
        return values, energy, state.getTime().value_in_unit(unit.picosecond)

    def _update_context(self, context):
        if self.table is None:
            # Device backend: the grid values replace the spline coefficients in place.
            self.force.updateBiasGridInContext(context, self.grid.ravel().tolist())
            return
        args = [] if len(self.variables) == 1 else self._widths
        self.table.setFunctionParameters(*args, self.grid.ravel(), *self._limits)
        self.force.updateParametersInContext(context)

    def delta_f(self):
        """F_B-F_A from grid Boltzmann integrals over disjoint half-open basins."""
        if self.basins is None:
            raise ValueError("Define two basins to calculate DeltaF")
        weights = -self.free_energy()/self.kT
        a, b = (logsumexp(weights[mask]) for mask in self._basin_masks)
        return float(-self.kT*(b-a))

    def save_checkpoint(self, simulation, path, *, context=True):
        """Atomically bundle OpenMM RNG/integrator state, bias, and log hashes.

        Restore with the same system, integrator settings, platform and hardware.
        Logs must be exactly those present when the checkpoint was written.
        context=False leaves out the Context checkpoint (a BiasStack stores one for all its biases).
        """
        if self._held:
            raise RuntimeError("This bias holds a step for replica exchange; checkpoint after the exchange")
        if self._simulation is None:
            raise ValueError("Call bias.step(simulation, 0) before saving an initial checkpoint")
        self._bind(simulation)
        hashes = {name: hashlib.sha256(writer.path.read_bytes()).hexdigest()
                  for name, writer in self._writers.items()}
        metadata = dict(version=1, config=self._config, step=simulation.currentStep,
                        hill_count=self.hill_count, adaptive_state=self._adaptive_state(), outputs=hashes,
                        system_hash=self._system_hash, integrator_xml=self._integrator_xml,
                        verify=self._verification(simulation))
        grid_bytes = io.BytesIO()
        np.save(grid_bytes, self.grid, allow_pickle=False)
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, temporary = tempfile.mkstemp(dir=path.parent, prefix=path.name+".")
        try:
            with os.fdopen(fd, "wb") as stream:
                with zipfile.ZipFile(stream, "w", zipfile.ZIP_DEFLATED) as archive:
                    archive.writestr("metadata.json", json.dumps(metadata, sort_keys=True))
                    archive.writestr("grid.npy", grid_bytes.getvalue())
                    if context:
                        archive.writestr("context.chk", simulation.context.createCheckpoint())
            os.replace(temporary, path)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)

    def load_checkpoint(self, simulation, path, rebuild_context=True, context_bytes=None):
        """Restore before the first call to step(); validates configuration/logs.

        With a barostat in the System the Context is rebuilt from the restored state (see _restore.py); a stack of
        biases passes rebuild_context=False, restores them all, then rebuilds once. context_bytes is the Context
        checkpoint of an archive saved with context=False.

        The restored Context must then reproduce what the checkpoint recorded of the bias (_verify_restored).
        """
        self._load(simulation, path, rebuild_context, context_bytes)
        self._loaded(simulation.context)
        if rebuild_context:  # a stack verifies its biases after its own rebuild
            self._verify_restored(simulation)

    def _load(self, simulation, path, rebuild_context, context_bytes):
        if self._simulation is not None:
            raise ValueError("Restore into a fresh bias and Simulation")
        with zipfile.ZipFile(path) as archive:
            metadata = json.loads(archive.read("metadata.json"))
            grid = np.load(io.BytesIO(archive.read("grid.npy")), allow_pickle=False)
            if "context.chk" in archive.namelist():
                context_bytes = archive.read("context.chk")
            elif context_bytes is None:
                raise ValueError("The checkpoint holds no Context checkpoint")
        swaps = _rounding_swaps(metadata["config"], self._config)
        if metadata["version"] != 1 or swaps is None:
            raise ValueError("Checkpoint bias configuration does not match")
        if grid.shape != self.grid.shape or not np.all(np.isfinite(grid)):
            raise ValueError("Invalid checkpoint bias grid")
        for name, digest in metadata["outputs"].items():
            if self.output_dir is None or hashlib.sha256((self.output_dir/name).read_bytes()).hexdigest() != digest:
                raise ValueError("Output logs differ from checkpoint; restore matching logs or use a new run")
        if bool(metadata["outputs"]) != (self.output_dir is not None):
            raise ValueError("Checkpoint and run must use the same output policy")
        self._bind(simulation, restoring=True)
        system_hash = self._system_hash
        swaps = {**swaps, **(self._restore_swaps or {})}
        if swaps:  # the System as the checkpoint's host serialized it, walls' CV functions included
            xml = _swap_arrays(self._pristine_system_xml or mm.XmlSerializer.serialize(self._system), swaps)
            system_hash = hashlib.sha256(xml.encode()).hexdigest()
        if system_hash != metadata["system_hash"] or self._integrator_xml != metadata["integrator_xml"]:
            raise ValueError("Checkpoint system or integrator does not match")
        self.grid[:] = grid
        self._update_context(simulation.context)
        simulation.context.loadCheckpoint(context_bytes)
        if simulation.currentStep != metadata["step"]:
            raise ValueError("Checkpoint step mismatch")
        if rebuild_context and has_barostat(simulation.system):
            rebuild_context_from_state(simulation)
            self._context_rebuilt(simulation.context)
            self._update_context(simulation.context)  # subclasses push the rest after this returns (_push_restored)
        self._last_step = metadata["step"]
        # A checkpoint is written after its step's events: nothing deposits at that step again.
        self._deposited_step = metadata["step"]
        self._verify = metadata.get("verify")  # absent in checkpoints from before the record
        self.hill_count = metadata["hill_count"]
        self._restore_adaptive_state(metadata.get("adaptive_state"))
        self._open_outputs(append=True)

    def _loaded(self, context):
        """The checkpoint's state is in this object: put what the bias keeps in the Context beyond its grid."""
        self._push_restored(context)

    _verify = None

    def _verification(self, simulation):
        """What a restore has to reproduce: the bias energy of the state being saved."""
        state = simulation.context.getState(energy=True, groups={self.force.getForceGroup()})
        return dict(energy=state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole))

    def _verify_restored(self, simulation):
        """Raise unless the restored Context gives the bias the checkpoint recorded.

        The checks before this one compare what was saved with what was read; this one asks the Context that
        will run. A restore that leaves part of the bias out of it (a grid, a kernel set, after a rebuild of the
        Context) fails here, not at the end of the run. The tolerance, 0.01 kT and one part in 1e5, is far above
        the rounding of a rebuilt single-precision Context and far below any lost bias.
        """
        if self._verify is None:
            return
        saved = self._verify["energy"]
        energy = self._verification(simulation)["energy"]
        if not abs(energy-saved) <= 0.01*self.kT+1e-5*abs(saved):
            raise RuntimeError(f"{self.label}: the restored bias energy is {energy:.6g} kJ/mol, the checkpoint "
                               f"recorded {saved:.6g} at step {simulation.currentStep}; the restore lost part of "
                               "the bias")

    def _context_rebuilt(self, context):
        """The Context was just rebuilt (_restore.rebuild_context_from_state): drop what is cached for the old one."""

    def _push_restored(self, context):
        """Data a restored bias keeps in the Context beyond its grid (subclasses)."""

    def _after_context_rebuild(self, context):
        """A BiasStack rebuilt the Context after restoring every bias: push this bias's data into it again."""
        self._context_rebuilt(context)
        self._update_context(context)
        self._push_restored(context)

    def close(self):
        for writer in self._writers.values():
            writer.close()
        self._closed = True

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def _adaptive_state(self):
        return None

    def _restore_adaptive_state(self, state):
        if state is not None:
            raise ValueError("Unexpected adaptive state in checkpoint")

    @staticmethod
    def _resolve_backend(backend, sigma_mode=None, sigma_tracker=None, bias_backend=None, deposition=None,
                         extra_biases=()):
        """Map backend='device'/'host' onto (sigma_tracker, bias_backend, deposition).

        backend='device' selects every compiled feature the bias can use: the
        device bias, device-resident deposition and, for adaptive widths, the
        device tracker. It cannot be combined with the individual options;
        without it they default to the host/CustomCVForce path.
        """
        if backend is None:
            return sigma_tracker or "host", bias_backend or "customcv", deposition or "host"
        if backend not in {"host", "device"}:
            raise ValueError("backend must be 'host' or 'device'")
        if (sigma_tracker, bias_backend, deposition) != (None, None, None):
            raise ValueError("Pass backend or sigma_tracker/bias_backend/deposition, not both")
        if backend == "host":
            return "host", "customcv", "host"
        if extra_biases:
            raise ValueError("backend='device' deposits on the device, which cannot see extra_biases; "
                             "use bias_backend='device' (and sigma_tracker='device') instead")
        return "device" if sigma_mode == "adaptive" else "host", "device", "device"

    @staticmethod
    def _check_backend(bias_backend, variables):
        """Validate before anything is added to the System."""
        if bias_backend not in {"customcv", "device"}:
            raise ValueError("bias_backend must be 'customcv' or 'device'")
        if bias_backend == "device":
            from . import native
            native.check_supported(variables)

    def _setup_grid(self, system, basins, initial_value=0.0, force_name="PLUMM metadynamics",
                    bias_backend="customcv", tracking=None):
        """tracking=(stride, update_from, update_until) enables device tracking in a device bias."""
        shape = tuple(v.grid_points for v in reversed(self.variables))
        if math.prod(shape) > 8_000_000:
            raise ValueError("Grid exceeds the limit of 8 million nodes")
        self.grid = np.full(shape, initial_value, dtype=float)
        self.basins = self._validate_basins(basins)
        self.axes = tuple(v.axis for v in self.variables)
        self._limits = [x for v in self.variables for x in (v.minimum, v.maximum)]
        self._widths = [v.grid_points for v in self.variables]
        self.bias_backend = bias_backend
        if bias_backend == "device":
            # CVs, spline bias and forces evaluated by the compiled CVBiasForce.
            from . import native
            self.force = native.CVBiasForce(system, self.variables, force_name, grid=self.grid, tracking=tracking)
            self.table = None
        else:
            self.force = mm.CustomCVForce("bias("+",".join(f"s{i}" for i in range(len(self.variables)))+")")
            for i, v in enumerate(self.variables):
                self.force.addCollectiveVariable(f"s{i}", v.clone_force())
            periodic = self.variables[0].periodic
            constructor = getattr(mm, f"Continuous{len(self.variables)}DFunction")
            args = [] if len(self.variables) == 1 else self._widths
            self.table = constructor(*args, self.grid.ravel(), *self._limits, periodic)
            self.force.addTabulatedFunction("bias", self.table)
            self.force.setName(force_name)
        attach_force(system, self.force if self.table is not None else self.force.force)
        self._system = system
        self._writers = {}
        self._simulation = None
        self._last_step = None
        self._closed = False
        self.hill_count = 0
