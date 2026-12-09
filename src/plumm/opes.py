"""OPES_METAD and OPES_METAD_EXPLORE with direct native OpenMM kernel bias forces."""

import math
from pathlib import Path

import numpy as np
import openmm as mm
from openmm import unit
from scipy.special import logsumexp

from ._grid import GridBias
from ._opes_kernels import DeviceKernelEstimator, KernelEstimator
from .io import TableWriter, bound_string, periodic_metadata
from .variables import positive_int, scalar


def _incremental_error(previous, maximum, amplitude_sum, deltas):
    """Error bound after one compensated incremental update of P (see OPES._accumulate_compensated).

    P is held as an unevaluated double-double high+low. The terms of removed
    kernels are recomputed bitwise and cancel exactly, and TwoSum makes every
    addition exact except the accumulation into low, which rounds at eps^2
    relative to the running sums (at most max(P) plus the delta amplitudes).
    The bound therefore grows by O(eps^2) per update, where plain double
    accumulation grows by O(eps). At high barriers (epsilon ~ 1e-9) that keeps
    incremental updates within OPES's 1e-5*epsilon tolerance, so full rebuilds
    happen only at the periodic refresh.
    """
    eps = np.finfo(float).eps
    return previous+4*(deltas+2)*eps*eps*(maximum+amplitude_sum)


class OPES(GridBias):
    """OPES with specified or fluctuation-estimated bandwidths.

    Implements PLUMED OPES_METAD (not OPES_METAD_EXPLORE). ``Variable.sigma``
    supplies SIGMA in sigma_mode='specified'. sigma_mode='adaptive' selects
    PLUMED's fluctuation estimator, measured every active integration step.
    ``adaptive_sigma`` separately controls Silverman sample-size shrinking
    (PLUMED's inverse of FIXED_SIGMA).

    CV evaluation and bias forces run in OpenMM. Compression, normalisation,
    and table updates run in Python at ``pace`` intervals. With
    sigma_tracker='device', the compiled tracker in plumm.native samples
    adaptive-sigma statistics inside OpenMM instead of reading CVs on the host
    every step (the CVs plumm.native supports). bias_backend='device'
    evaluates those CVs and the exact kernel bias with PLUMED's forces in the plugin
    instead of a CustomCVForce, and deposition='device' deposits inside that
    force without stopping at each pace. backend='device' selects all of these
    (the tracker only with sigma_mode='adaptive'). The bias remains
    unshifted so logged energies, applied energies and reweighting agree.
    Additional biases must already be attached in dedicated force groups.
    Update windows use ps and exclude update_until. Excluded regions are
    half-open CV boxes; freeze() pauses updates while retaining the force.
    """

    _explore = False
    _algorithm = "OPES_METAD"
    # With the device backend the kernel density lives on the device; the host
    # grid and probability arrays are refreshed only when read (see GridBias.grid).
    _device_kde = False

    def __init__(self, system, variables, *, temperature=300, barrier=40,
                 bias_factor=None, pace=500, report_interval=500,
                 compression_threshold=1.0, adaptive_sigma=True, sigma_min=None,
                 epsilon=None, kernel_cutoff=None, output_dir=None, label="opes",
                 basins=None, sigma_mode="specified", adaptive_sigma_stride=None,
                 extra_biases=(), excluded_regions=None, update_from=0, update_until=None,
                 sigma_tracker=None, bias_backend=None, deposition=None, backend=None):
        # PLUMED's exact OPES forces cannot be represented by CustomCVForce's
        # derivative of an energy table. Use the compiled force by default.
        if backend is None and bias_backend is None:
            bias_backend = "device"
        sigma_tracker, bias_backend, deposition = self._resolve_backend(
            backend, sigma_mode, sigma_tracker, bias_backend, deposition, extra_biases)
        self.variables = tuple(variables)
        if not 1 <= len(self.variables) <= 3:
            raise ValueError("OPES supports one to three variables")
        if any(v.sigma is None for v in self.variables):
            raise ValueError("Every Variable needs a sigma (the kernel width)")
        if len({v.name for v in self.variables}) != len(self.variables):
            raise ValueError("CV names must be unique")
        if len({v.periodic for v in self.variables}) != 1:
            raise ValueError("Mixed periodic/nonperiodic grids are not supported by OpenMM")
        if any(v.name == "logweight" for v in self.variables):
            raise ValueError("logweight is a reserved KERNELS field")
        if not label.isidentifier():
            raise ValueError("label must be an identifier")
        self.label = label
        self.temperature = scalar(temperature, unit.kelvin)
        self.barrier = scalar(barrier, unit.kilojoule_per_mole)
        if self.temperature <= 0 or self.barrier <= 0:
            raise ValueError("temperature and barrier must be positive")
        self.kT = self.temperature*unit.MOLAR_GAS_CONSTANT_R.value_in_unit(unit.kilojoule_per_mole/unit.kelvin)
        self.bias_factor = self.barrier/self.kT if bias_factor is None else float(bias_factor)
        if math.isnan(self.bias_factor) or self.bias_factor <= 1:
            raise ValueError("bias_factor must be > 1 (or inf); raise barrier or set bias_factor explicitly")
        if self._explore and not math.isfinite(self.bias_factor):
            raise ValueError("OPESExplore requires a finite bias_factor")
        self.prefactor = self.bias_factor-1 if self._explore else 1-1/self.bias_factor
        self.epsilon = math.exp(-self.barrier/(self.prefactor*self.kT)) if epsilon is None else float(epsilon)
        if not math.isfinite(self.epsilon) or not 0 < self.epsilon < 1:
            raise ValueError("epsilon must be finite and between zero and one; barrier may be too large")
        cutoff_prefactor = 1 if self._explore else self.prefactor
        self.kernel_cutoff = (math.sqrt(2*self.barrier/(cutoff_prefactor*self.kT))
                              if kernel_cutoff is None else float(kernel_cutoff))
        self.compression_threshold = float(compression_threshold)
        if not math.isfinite(self.kernel_cutoff) or self.kernel_cutoff <= 0:
            raise ValueError("kernel_cutoff must be finite and positive")
        if not math.isfinite(self.compression_threshold) or not 0 <= self.compression_threshold < self.kernel_cutoff:
            raise ValueError("Require 0 <= compression_threshold < kernel_cutoff")
        if not isinstance(adaptive_sigma, bool):
            raise TypeError("adaptive_sigma must be a boolean")
        self.adaptive_sigma = adaptive_sigma
        if sigma_mode not in {"specified", "adaptive"}:
            raise ValueError("sigma_mode must be 'specified' or 'adaptive'")
        self.sigma_mode = sigma_mode
        if sigma_mode == "adaptive" and not math.isfinite(self.bias_factor):
            raise ValueError("Adaptive sigma requires a finite bias_factor")
        if sigma_mode == "specified" and adaptive_sigma_stride is not None:
            raise ValueError("adaptive_sigma_stride requires sigma_mode='adaptive'")
        self.adaptive_sigma_stride = (positive_int(10*pace if adaptive_sigma_stride is None else
                                                   adaptive_sigma_stride, "adaptive_sigma_stride")
                                      if sigma_mode == "adaptive" else None)
        if self.adaptive_sigma_stride is not None and self.adaptive_sigma_stride < pace:
            raise ValueError("adaptive_sigma_stride must be at least pace")
        if sigma_tracker not in {"host", "device"}:
            raise ValueError("sigma_tracker must be 'host' or 'device'")
        if sigma_tracker == "device":
            if sigma_mode != "adaptive":
                raise ValueError("sigma_tracker='device' requires sigma_mode='adaptive'")
            from . import native
            native.check_supported(self.variables)
        self._check_backend(bias_backend, self.variables)
        if bias_backend == "customcv":
            import warnings
            warnings.warn("OPES CustomCVForce uses conservative spline derivatives, not PLUMED 2.9.x forces; "
                          "use bias_backend='device' for direct kernel energy and force compatibility.",
                          RuntimeWarning, stacklevel=2)
        if deposition not in {"host", "device"}:
            raise ValueError("deposition must be 'host' or 'device'")
        if deposition == "device":
            if bias_backend != "device":
                raise ValueError("deposition='device' requires bias_backend='device'")
            if sigma_mode == "adaptive" and sigma_tracker != "device":
                raise ValueError("deposition='device' with sigma_mode='adaptive' requires sigma_tracker='device'")
            if extra_biases:
                raise ValueError("deposition='device' does not support extra_biases")
        self.deposition = deposition
        self.sigma_tracker = sigma_tracker
        self._device_kde = bias_backend == "device"
        self._probability_max = None
        self._tracker = None
        self._tracker_started_step = -1
        self._tracker_seen = None
        self._adaptive_counter = 0
        self._adaptive_mean = np.zeros(len(self.variables))
        self._adaptive_m2 = np.zeros(len(self.variables))
        self._adaptive_initialized = False
        self._update_started = False
        self._frozen = False
        self.update_from = scalar(update_from, unit.picosecond)
        self.update_until = None if update_until is None else scalar(update_until, unit.picosecond)
        if self.update_from < 0 or (self.update_until is not None and self.update_until < self.update_from):
            raise ValueError("Require 0 <= update_from <= update_until (ps)")
        self.excluded_regions = self._validate_exclusions(excluded_regions)
        self._extra_groups, extra_indices = self._configure_extra_biases(system, extra_biases)
        self.sigma0 = np.array([v.sigma for v in self.variables])
        if self._explore:
            self.sigma0 *= math.sqrt(self.bias_factor)
        if sigma_min is None:
            self.sigma_min = np.zeros(len(self.variables))
        else:
            if len(sigma_min) != len(self.variables):
                raise ValueError("sigma_min must have one value per CV")
            self.sigma_min = np.array([scalar(s, v.cv.getUnit()) for s, v in zip(sigma_min, self.variables)])
            if np.any(self.sigma_min <= 0) or (sigma_mode == "specified" and np.any(self.sigma_min > self.sigma0)):
                raise ValueError("Require 0 < sigma_min <= initial sigma")
        self.pace = positive_int(pace, "pace")
        self.report_interval = positive_int(report_interval, "report_interval")
        self.output_dir = None if output_dir is None else Path(output_dir)
        initial_weight = self.epsilon**self.prefactor
        if initial_weight == 0:
            raise ValueError("Initial OPES weight underflow; lower barrier or increase epsilon")
        self.estimator = KernelEstimator(self.variables, self.kernel_cutoff, self.compression_threshold,
                                         initial_weight, explore=self._explore)
        self.deposition_count = 0
        self._probability_sum = None
        self._probability_low = None  # Low part of the double-double probability grid (incremental updates).
        self._probability_updates = 0
        self._probability_error = 0.0
        self._probability_revision = -1
        tracking = ((self.adaptive_sigma_stride, self.update_from, self.update_until)
                    if sigma_tracker == "device" and bias_backend == "device" else None)
        self._setup_grid(system, basins, self.prefactor*self.kT*math.log(self.epsilon), "PLUMM "+self._algorithm,
                         bias_backend, tracking)
        if self._device_kde:
            # Kernels, compression and normalisation live in the device force.
            self.estimator = DeviceKernelEstimator(self.variables, self.kernel_cutoff, self.compression_threshold,
                                                   initial_weight, force=self.force, explore=self._explore)
        if sigma_tracker == "device":
            from .native import DeviceTracker
            # A device bias tracks in the same force; otherwise add a tracking-only force.
            self._tracker = DeviceTracker(system, self.variables, self.adaptive_sigma_stride,
                                          force_group=self.force.getForceGroup(), update_from=self.update_from,
                                          update_until=self.update_until,
                                          force=self.force if bias_backend == "device" else None)
        self._config = dict(algorithm=self._algorithm,
                            opes_force_evaluation="plumed-2.9-direct" if self._device_kde else "conservative-spline",
                            variables=[v.metadata() for v in self.variables],
                            temperature=self.temperature, barrier=self.barrier,
                            bias_factor="inf" if math.isinf(self.bias_factor) else self.bias_factor,
                            epsilon=self.epsilon, kernel_cutoff=self.kernel_cutoff,
                            compression_threshold=self.compression_threshold,
                            adaptive_sigma=self.adaptive_sigma, sigma_min=self.sigma_min.tolist(),
                            pace=self.pace, report_interval=self.report_interval, label=label, basins=self.basins)

        # Keep default configurations identical so existing checkpoints load.
        if sigma_mode != "specified":
            self._config.update(sigma_mode=sigma_mode, adaptive_sigma_stride=self.adaptive_sigma_stride)
        if extra_indices:
            self._config["extra_bias_indices"] = extra_indices
        if self.excluded_regions:
            self._config["excluded_regions"] = self.excluded_regions
        if self.update_from != 0 or self.update_until is not None:
            self._config.update(update_from=self.update_from, update_until=self.update_until)
        if deposition == "device":
            self._config["deposition"] = deposition

    def _validate_exclusions(self, regions):
        result = []
        for region in (() if regions is None else regions):
            if len(region) != len(self.variables):
                raise ValueError("Each excluded region needs one pair of bounds per CV")
            box = []
            for bounds, v in zip(region, self.variables):
                if len(bounds) != 2:
                    raise ValueError("Excluded region bounds must be pairs")
                low, high = [scalar(x, v.cv.getUnit()) for x in bounds]
                if not v.minimum <= low < high <= v.maximum:
                    raise ValueError("Excluded region bounds must be ordered and inside the grid")
                box.append([low, high])
            result.append(box)
        return result

    def _configure_extra_biases(self, system, biases):
        forces = [getattr(bias, "force", bias) for bias in biases]
        # A device wall's force is a native.CVBiasForce handle around the OpenMM Force.
        forces = [f if isinstance(f, mm.Force) else getattr(f, "force", f) for f in forces]
        self._extra_forces = forces
        if forces and self._explore:
            raise ValueError("EXTRA_BIAS is supported only by OPES_METAD")
        installed = list(system.getForces())
        def groups(force):
            result = {force.getForceGroup()}
            if isinstance(force, mm.NonbondedForce) and force.getReciprocalSpaceForceGroup() >= 0:
                result.add(force.getReciprocalSpaceForceGroup())
            return result
        indices, selected = [], set()
        for force in forces:
            if not isinstance(force, mm.Force):
                raise TypeError("extra_biases must contain OpenMM forces or objects with a .force")
            index = next((i for i, f in enumerate(installed) if int(f.this) == int(force.this)), None)
            if index is None or index in indices:
                raise ValueError("Each additional bias must already be in the System exactly once")
            own = groups(force)
            if any(own & groups(f) for i, f in enumerate(installed) if i != index):
                raise ValueError("Additional biases require dedicated force groups")
            indices.append(index)
            selected.update(own)
        return selected, indices

    def _bind(self, simulation, restoring=False):
        if self._extra_forces:
            groups, indices = self._configure_extra_biases(self._system, self._extra_forces)
            if groups != self._extra_groups or indices != self._config["extra_bias_indices"]:
                raise ValueError("Additional bias force groups changed after construction")
            if any(not simulation.integrator.getIntegrationForceGroups() & (1 << g) for g in groups):
                raise ValueError("The integrator excludes an additional bias force group")
        super()._bind(simulation, restoring)

    def _extra_energy(self, context):
        if not self._extra_groups:
            return 0.0
        state = context.getState(energy=True, groups=self._extra_groups)
        return scalar(state.getPotentialEnergy(), unit.kilojoule_per_mole)

    @property
    def frozen(self):
        """Whether freeze() has explicitly paused statistical updates."""
        return self._frozen

    def freeze(self):
        """Keep applying the current bias and reporting, without updating it."""
        self._frozen = True

    def unfreeze(self):
        """Resume updates within the configured time window, preserving statistics."""
        self._frozen = False

    def _updates_enabled(self, time):
        return (not self._frozen and time >= self.update_from and
                (self.update_until is None or time < self.update_until))

    def _sample_sigma(self, values):
        self._adaptive_counter += 1
        tau = min(self._adaptive_counter, self.adaptive_sigma_stride)
        for i, v in enumerate(self.variables):
            delta = float(v.difference(values[i], self._adaptive_mean[i]))
            self._adaptive_mean[i] += delta/tau
            self._adaptive_m2[i] += delta*float(v.difference(values[i], self._adaptive_mean[i]))

    def _tracker_begin(self, context, include_current):
        if self._frozen:
            self._tracker.deactivate(context)
        else:
            self._tracker.activate(context, include_current=include_current)

    def _pull_tracker(self, context):
        state = self._tracker.pull(context)
        # The tracker samples a step once: more samples than steps since the last pull is a step sampled twice.
        seen, self._tracker_seen = self._tracker_seen, (self._simulation.currentStep, state["count"])
        if seen is not None and state["count"]-seen[1] > self._tracker_seen[0]-seen[0]:
            raise RuntimeError(f"{self.label}: the sigma tracker took {state['count']-seen[1]} samples in the "
                               f"{self._tracker_seen[0]-seen[0]} steps to step {self._tracker_seen[0]}; a step was "
                               "sampled twice")
        self._adaptive_counter = state["count"]
        self._adaptive_mean[:] = state["mean"]
        self._adaptive_m2[:] = state["m2"]
        self._update_started = state["started"]
        self._tracker_started_step = state["started_step"]

    def _push_tracker(self, context):
        self._tracker.push(context, self._adaptive_counter, self._update_started,
                           self._adaptive_mean, self._adaptive_m2)
        self._tracker_seen = (self._simulation.currentStep, self._adaptive_counter)

    def _process_update(self, step, values, energy, context, time, extra_energy=0.0):
        if not self._updates_enabled(time):
            return
        if self._tracker is not None:
            # The device tracker has already applied this step's start or sample.
            if not self._update_started or self._tracker_started_step == step:
                return
        # PLUMED skips the first update call, including with UPDATE_FROM.
        elif not self._update_started:
            self._update_started = True
            return
        elif self.sigma_mode == "adaptive":
            self._sample_sigma(values)
        if (self.sigma_mode == "adaptive" and self._adaptive_counter < self.adaptive_sigma_stride and
                self.deposition_count == 0):
            return
        excluded = any(all(lo <= x < hi for x, (lo, hi) in zip(values, box))
                       for box in self.excluded_regions)
        if step % self.pace == 0 and (not excluded or self._walkers is not None):
            self._claim_deposition(step)
            # Every walker takes part in the exchange; an excluded one contributes no kernel.
            self._deposit(values, energy, context, time, extra_energy=extra_energy, step=step,
                          contribute=not excluded)

    @property
    def kernel_count(self):
        return self.estimator.kernel_count

    @property
    def neff(self):
        e = self.estimator
        return (1+e.sum_weights)**2/(1+e.sum_weights_sq)

    @property
    def rct(self):
        return self.kT*math.log(self.estimator.sum_weights/(1+self.deposition_count))

    def _schemas(self):
        names = [v.name for v in self.variables]
        constants = dict(action=self._algorithm+"_kernels", biasfactor=format(self.bias_factor, ".16g"),
                         epsilon=format(self.epsilon, ".16g"), kernel_cutoff=format(self.kernel_cutoff, ".16g"),
                         compression_threshold=format(self.compression_threshold, ".16g"),
                         **periodic_metadata(self.variables))
        schemas = {
            "KERNELS": (["time", *names, *("sigma_"+n for n in names), "height", "logweight"], constants),
            "COLVAR": (["time", *names, *(self.label+"."+x for x in ("bias", "rct", "zed", "neff", "nker"))],
                       periodic_metadata(self.variables)),
        }
        if self._extra_groups:
            schemas["COLVAR"][0].extend(self.label+"."+name for name in ("extra_bias", "total_bias", "logweight"))
        if self.basins is not None:
            schemas["DeltaF"] = (["time", "deltaF"], {})
        return schemas

    def _report(self, time, values, energy, extra_energy=0.0):
        if "COLVAR" in self._writers:
            row = [time, *values, energy, self.rct, self.estimator.Zed, self.neff, self.kernel_count]
            if self._extra_groups:
                row.extend([extra_energy, energy+extra_energy, (energy+extra_energy)/self.kT])
            self._writers["COLVAR"].write(row)
        if "DeltaF" in self._writers:
            self._writers["DeltaF"].write([time, self.delta_f()])

    def _host_begin(self, simulation, fresh):
        tracker = self._tracker
        if tracker is not None:
            self._tracker_begin(simulation.context, include_current=fresh or self._held)
        if fresh:
            try:
                if tracker is not None:
                    self._pull_tracker(simulation.context)
                values, energy, time = self._observe(simulation)
                self._open_outputs()
                extra = self._extra_energy(simulation.context)
                self._process_update(simulation.currentStep, values, energy, simulation.context, time, extra)
                self._report(time, values, energy, extra)
            except Exception:
                self.close()
                raise
        if self._held:
            self._held = False
            self._events(simulation, simulation.currentStep, self._held_sampling)

    def _host_next(self, simulation, target):
        tracker = self._tracker
        current = simulation.currentStep
        next_step = min(target, current+self.pace-current % self.pace,
                        current+self.report_interval-current % self.report_interval)
        time = simulation.context.getTime().value_in_unit(unit.picosecond)
        # Fluctuation statistics follow PLUMED's every-step sampling. Host
        # tracking reads the CV after every step; the device tracker samples
        # inside OpenMM, so steps run uninterrupted to the next event.
        sampling = tracker is None and self.sigma_mode == "adaptive" and not self._frozen and (
            self.update_until is None or time < self.update_until)
        if sampling or (tracker is None and not self._update_started and not self._frozen and
                        (self.update_until is None or time < self.update_until)):
            # Every step from update_from on is observed (the first is skipped, as PLUMED does); a step before it
            # changes nothing, so integrate to just short of it (one step's margin for the rounding of the time).
            step_size = self._fixed_step_size(simulation)
            if time < self.update_from and step_size:
                next_step = min(next_step, current+max(1, int((self.update_from-time)/step_size)-1))
            else:
                next_step = min(next_step, current+1)
        self._pending_sampling = sampling
        return next_step

    @staticmethod
    def _fixed_step_size(simulation):
        integrator = simulation.integrator
        if isinstance(integrator, (mm.VariableLangevinIntegrator, mm.VariableVerletIntegrator)):
            return None
        try:
            return integrator.getStepSize().value_in_unit(unit.picosecond)
        except AttributeError:  # e.g. a CompoundIntegrator
            return None

    def _host_events(self, simulation, step):
        self._events(simulation, step, self._pending_sampling)

    def _host_hold(self):
        self._held, self._held_sampling = True, self._pending_sampling

    def _host_end(self, simulation):
        if self._tracker is not None:
            self._tracker.deactivate(simulation.context)

    def _events(self, simulation, step, sampling):
        """The current step's sampling, update and report."""
        tracker = self._tracker
        deposit, report = step % self.pace == 0, step % self.report_interval == 0
        if tracker is not None:
            self._pull_tracker(simulation.context)
        if deposit or report or sampling or (tracker is None and not self._update_started):
            # Variance statistics need the CV, but the current bias energy
            # is used only for deposition weights and pre-update reports.
            # Avoid a second force-group evaluation on ordinary steps.
            values, energy, time = self._observe(simulation, include_energy=deposit or report)
            extra = self._extra_energy(simulation.context) if deposit or report else 0.0
            self._process_update(step, values, energy, simulation.context, time, extra)
            # PLUMED PRINT sees pre-update bias but updated OPES diagnostics.
            if report:
                self._report(time, values, energy, extra)

    def _deposition_paused(self):
        return self._frozen

    def _stepping_forces(self):
        forces = super()._stepping_forces()
        if self._tracker is not None and not self._frozen and all(f is not self._tracker.force for f in forces):
            forces.append(self._tracker.force)
        return forces

    def _push_device(self, context):
        """Configure device-resident deposition and upload the estimator state."""
        from . import native
        e = self.estimator
        parameters = np.zeros(native.DEPOSITION_PARAMETERS)
        parameters[[native.P_TYPE, native.P_PACE, native.P_KT, native.P_BIAS_FACTOR, native.P_PREFACTOR,
                    native.P_EPSILON, native.P_CUTOFF2, native.P_VALUE_AT_CUTOFF, native.P_THRESHOLD2,
                    native.P_ADAPTIVE_SIGMA, native.P_SIGMA_MODE, native.P_STRIDE, native.P_NUM_EXCLUDED]] = [
            native.DEPOSIT_OPES_EXPLORE if self._explore else native.DEPOSIT_OPES, self.pace, self.kT,
            self.bias_factor, self.prefactor, self.epsilon, e.kernel_cutoff2, e.val_at_cutoff,
            e.compression_threshold2, self.adaptive_sigma, self.sigma_mode == "adaptive",
            self.adaptive_sigma_stride or 0, len(self.excluded_regions)]
        excluded = [bound for box in self.excluded_regions for pair in box for bound in pair]
        self.force.configureDeposition(context, parameters, excluded, self.update_from, self.update_until)
        state = np.zeros(native.DEPOSITION_STATE)
        n = len(self.variables)
        state[[native.S_COUNT, native.S_SUM_WEIGHTS, native.S_SUM_WEIGHTS_SQ, native.S_REVISION, native.S_ZED,
               native.S_ADAPTIVE_INITIALIZED, native.S_HAS_MAX, native.S_MAX, native.S_UPDATES, native.S_ERROR_BOUND,
               native.S_PROBABILITY_REVISION, native.S_SKIP, native.S_OLD_NORMALIZATION]] = [
            self.deposition_count, e.sum_weights, e.sum_weights_sq, e._kernel_revision, e.Zed,
            self._adaptive_initialized, self._probability_max is not None, self._probability_max or 0,
            self._probability_updates, self._probability_error, self._probability_revision, 1, e._old_KDEnorm]
        state[native.S_SIGMA0:native.S_SIGMA0+n] = self.sigma0
        state[native.S_SIGMA_MIN:native.S_SIGMA_MIN+n] = self.sigma_min
        state[native.S_SIGMAS:native.S_SIGMAS+n] = e.sigma_vals
        self.force.setDepositionState(context, state, self._update_started)
        e.context = context
        e.upload()
        if self._tracker is not None:
            self._push_tracker(context)

    def _pull_device(self, context):
        """Read the device estimator state, write KERNELS for new depositions, raise device errors."""
        from . import native
        state, counts, records, log = self._device_records(context)
        n = len(self.variables)
        steps = [int(row[1]) for row in records]
        if "KERNELS" in self._writers:
            for row in records:
                record = row[2:]
                self._writers["KERNELS"].write([row[0], *record[native.R_VALUES:native.R_VALUES+n],
                                                *record[native.R_SIGMAS:native.R_SIGMAS+n],
                                                record[native.R_AMPLITUDE], record[native.R_LOGWEIGHT]])
        if self._tracker is not None:
            self._pull_tracker(context)
        else:
            self._update_started = bool(counts[3])
        e = self.estimator
        changed = int(state[native.S_REVISION]) != e._kernel_revision
        self.deposition_count = int(state[native.S_COUNT])
        e.sum_weights, e.sum_weights_sq = float(state[native.S_SUM_WEIGHTS]), float(state[native.S_SUM_WEIGHTS_SQ])
        e._kernel_revision = int(state[native.S_REVISION])
        e.Zed = e.Zn = float(state[native.S_ZED])
        e.sigma_vals = state[native.S_SIGMAS:native.S_SIGMAS+n].tolist()
        e._old_KDEnorm, e._old_nker = float(state[native.S_OLD_NORMALIZATION]), int(counts[2])
        e._count, e._delta_count, e._delta_sum = int(counts[0]), int(counts[1]), float(state[native.S_DELTA_SUM])
        self.sigma0[:] = state[native.S_SIGMA0:native.S_SIGMA0+n]
        self.sigma_min[:] = state[native.S_SIGMA_MIN:native.S_SIGMA_MIN+n]
        self._adaptive_initialized = bool(state[native.S_ADAPTIVE_INITIALIZED])
        self._probability_max = float(state[native.S_MAX]) if state[native.S_HAS_MAX] else None
        self._probability_updates = int(state[native.S_UPDATES])
        self._probability_error = float(state[native.S_ERROR_BOUND])
        self._probability_revision = int(state[native.S_PROBABILITY_REVISION])
        if changed:
            e._stale = True
            self._grid_stale = True
        self._raise_device_errors(state, log)
        for step in steps:  # after the records are written, as the device errors
            self._claim_deposition(step)

    def _deposit(self, values, energy, context, time=0.0, *, extra_energy=0.0, step=None, contribute=True):
        """Deposit this step's kernel; with multiple walkers, every walker's, in walker order.

        As PLUMED OPES_METAD with WALKERS_MPI, the walkers' weights are summed
        first (the sample size that shrinks the bandwidths counts all of them),
        then each walker's kernel uses its own bandwidth estimate.
        """
        logweight = (energy+extra_energy)/self.kT
        weight = math.exp(logweight)
        e = self.estimator
        if contribute and (not math.isfinite(weight) or weight <= 0):
            raise FloatingPointError("OPES reweighting overflow/underflow")
        weights = [weight] if contribute else []
        if self._walkers is not None:
            weights = [w for w in self._exchange(step, weight if contribute else None) if w is not None]
        neff = (1+(e.sum_weights+sum(weights)))**2/(1+(e.sum_weights_sq+sum(w*w for w in weights)))
        size = self.deposition_count+1+len(weights) if self._explore else neff
        kernel = self._kernel(values, weight, logweight, size, context) if contribute else None
        kernels = [kernel] if contribute else []
        if self._walkers is not None:
            kernels = [k for k in self._exchange(step, kernel) if k is not None]
        if not kernels:
            return
        if self._device_kde:
            e.context = context
        e.deposit_batch([k[:3] for k in kernels], weights)
        self.deposition_count += len(kernels)
        if self._device_kde:
            self._rebuild_device_grid(context)
        else:
            self._rebuild_grid(incremental=True)
            self._update_context(context)
        if "KERNELS" in self._writers:
            for center, sigmas, amplitude, kernel_logweight in kernels:
                self._writers["KERNELS"].write([time, *center, *sigmas, amplitude, kernel_logweight])

    def _kernel(self, values, weight, logweight, size, context):
        """(values, sigmas, amplitude, logweight) of this walker's new kernel."""
        factor = (size*(len(self.variables)+2)/4)**(-1/(len(self.variables)+4)) if self.adaptive_sigma else 1
        base_sigmas = self.sigma0
        if self.sigma_mode == "adaptive":
            if self._adaptive_counter < self.adaptive_sigma_stride:
                raise ValueError("Adaptive sigma warmup is incomplete")
            variance = self._adaptive_m2.copy()
            divisor = 1 if self._explore else self.bias_factor
            if not self._adaptive_initialized:
                variance *= self.bias_factor
            base_sigmas = np.sqrt(np.maximum(variance, 0)/self._adaptive_counter/divisor)
            if not self._adaptive_initialized:
                if not np.any(self.sigma_min) and np.any(base_sigmas <= 1e-6):
                    raise ValueError("Adaptive sigma is too small; provide sigma_min or a longer warmup")
                initial_sigma = np.maximum(base_sigmas, self.sigma_min)
            else:
                initial_sigma = self.sigma0
                if not np.any(self.sigma_min) and np.any(base_sigmas < 1e-6):
                    self.sigma_min[:] = 1e-6
            base_sigmas = np.maximum(base_sigmas, self.sigma_min)
        sigmas = np.maximum(base_sigmas*factor, self.sigma_min)
        # Prevent a silently unresolved narrow KDE on a fixed spline grid.
        spacing = np.array([(v.maximum-v.minimum)/(v.grid_points-1) for v in self.variables])
        if not self._device_kde and np.any(sigmas < 2*spacing):
            raise ValueError("OPES bandwidth became smaller than twice the grid spacing; increase grid_points or sigma_min")
        if self.sigma_mode == "adaptive" and not self._adaptive_initialized:
            self._adaptive_m2[:] = variance
            self.sigma0[:] = initial_sigma
            self._adaptive_initialized = True
            if self._tracker is not None:
                self._push_tracker(context)
        amplitude = (1.0 if self._explore else weight)*float(np.prod(self.sigma0/sigmas))
        return list(values), sigmas.tolist(), amplitude, logweight

    def _accumulate_grid(self, probability, centers, sigmas, amplitudes):
        batch_size = max(1, min(32, 2_000_000//self.grid.size))
        for start in range(0, len(amplitudes), batch_size):
            centers_batch, sigma_batch = centers[start:start+batch_size], sigmas[start:start+batch_size]
            count = len(centers_batch)
            q = np.zeros((count, *self.grid.shape))
            for i, v in enumerate(self.variables):
                delta = v.axis[None, :]-centers_batch[:, i, None]
                if v.periodic:
                    width = v.maximum-v.minimum
                    delta -= width*np.round(delta/width)
                shape = [count]+[1]*self.grid.ndim
                shape[-1-i] = v.grid_points
                q += ((delta/sigma_batch[:, i, None])**2).reshape(shape)
            kernels = np.where(q < self.estimator.kernel_cutoff2,
                               np.exp(-0.5*q)-self.estimator.val_at_cutoff, 0)
            probability += np.einsum('k,k...->...', amplitudes[start:start+batch_size], kernels)

    def _accumulate_compensated(self, high, low, centers, sigmas, amplitudes):
        """Add kernel terms (in order) to the double-double P = high+low with TwoSum, then renormalise.

        The terms are those of _accumulate_grid, one kernel at a time. After
        renormalisation high == fl(high+low), so high is P rounded to double.
        """
        for k in range(len(amplitudes)):
            term = np.zeros_like(high)
            self._accumulate_grid(term, centers[k:k+1], sigmas[k:k+1], amplitudes[k:k+1])
            total = high+term
            virtual = total-high
            low += (high-(total-virtual))+(term-virtual)
            high[...] = total
        total = high+low
        virtual = total-high
        low[...] = (high-(total-virtual))+(low-virtual)
        high[...] = total

    def _rebuild_grid(self, incremental=False):
        e = self.estimator
        deltas = e._delta_kernels
        use_delta = (incremental and self._probability_sum is not None and
                     self._probability_revision == e._revision_before and
                     self._probability_updates < 128 and 0 < len(deltas) < self.kernel_count)
        if use_delta:
            amps = np.array([d[0] for d in deltas])
            error = _incremental_error(self._probability_error, np.max(self._probability_sum), np.sum(np.abs(amps)),
                                       len(deltas))
            use_delta = error <= 1e-5*self.epsilon*e.normalization*e.Zed
        if use_delta:
            if self._probability_low is None:
                self._probability_low = np.zeros_like(self._probability_sum)
            self._accumulate_compensated(self._probability_sum, self._probability_low,
                                         np.array([d[1] for d in deltas]), np.array([d[2] for d in deltas]), amps)
            negative = self._probability_sum < 0
            self._probability_sum[negative] = 0
            self._probability_low[negative] = 0
            self._probability_updates += 1
            self._probability_error = error
        else:
            self._probability_sum = np.zeros_like(self.grid)
            self._accumulate_grid(self._probability_sum, e._np_centers, e._np_sigmas, e._np_amps)
            self._probability_low = np.zeros_like(self.grid)
            self._probability_updates = 0
            self._probability_error = 0.0
        self._probability_revision = e._kernel_revision
        self._grid_from_probability()

    def _rebuild_device_grid(self, context):
        """_rebuild_grid on the device: the same incremental/full decision, with
        the device's max(P) in the error bound; the device kernel set (or its
        last deltas), accumulation, the bias grid and its splines are all in the
        CVBiasForce."""
        e = self.estimator
        use_delta = (self._probability_max is not None and self._probability_revision == e._revision_before and
                     self._probability_updates < 128 and 0 < e.delta_count < e.kernel_count)
        if use_delta:
            error = _incremental_error(self._probability_error, self._probability_max, e.delta_amplitude_sum,
                                       e.delta_count)
            use_delta = error <= 1e-5*self.epsilon*e.normalization*e.Zed
        self._probability_max = self.force.updateBiasFromKernelSet(
            context, deltas=use_delta, reset=not use_delta, clamp_negative=use_delta,
            normalization=e.normalization*e.Zed, prefactor_kT=self.prefactor*self.kT, epsilon=self.epsilon,
            cutoff2=e.kernel_cutoff2, value_at_cutoff=e.val_at_cutoff)
        if use_delta:
            self._probability_updates += 1
            self._probability_error = error
        else:
            self._probability_updates = 0
            self._probability_error = 0.0
        self._probability_revision = e._kernel_revision
        self._grid_stale = True

    def _sync_grid(self):
        """Download the device probability grid and recompute the host bias grid from it."""
        self._grid_stale = False
        context = self._simulation.context if self._simulation is not None else self.estimator.context
        self._probability_sum = self.force.getProbabilityGrid(context).reshape(self._grid.shape)
        self._probability_low = self.force.getProbabilityGrid(context, residual=True).reshape(self._grid.shape)
        self._grid_from_probability()

    def _grid_from_probability(self):
        e = self.estimator
        self.grid[:] = self.prefactor*self.kT*np.log(self._probability_sum/(e.normalization*e.Zed)+self.epsilon)
        for i, v in enumerate(self.variables):
            if v.periodic:
                first, last = [slice(None)]*self.grid.ndim, [slice(None)]*self.grid.ndim
                first[-1-i], last[-1-i] = 0, -1
                self.grid[tuple(last)] = self.grid[tuple(first)]

    def evaluate(self, points):
        """Direct KDE bias and CV derivatives, independent of spline interpolation."""
        points = np.asarray(points, dtype=float)
        if points.ndim < 1 or points.shape[-1] != len(self.variables) or not np.all(np.isfinite(points)):
            raise ValueError("points must be finite with last dimension equal to number of CVs")
        probability = np.zeros(points.shape[:-1])
        gradient = np.zeros_like(points)
        e = self.estimator
        for center, sigma, amp in zip(e._np_centers, e._np_sigmas, e._np_amps):
            delta = np.stack([v.difference(points[..., i], center[i]) for i, v in enumerate(self.variables)], axis=-1)
            norm2 = np.sum((delta/sigma)**2, axis=-1)
            exp = np.where(norm2 < e.kernel_cutoff2, np.exp(-.5*norm2), 0)
            probability += amp*np.where(norm2 < e.kernel_cutoff2, exp-e.val_at_cutoff, 0)
            kernel = np.where(norm2 < e.kernel_cutoff2, exp-e.val_at_cutoff, 0)
            gradient -= amp*(kernel if self._device_kde else exp)[..., None]*delta/sigma**2
        regularized = probability/(e.normalization*e.Zed)+self.epsilon
        bias = self.prefactor*self.kT*np.log(regularized)
        derivative = self.prefactor*self.kT*gradient/(e.normalization*e.Zed*regularized[..., None])
        return bias, derivative

    def free_energy(self, *, regularized=False):
        """KDE FES; unsupported grid nodes are +inf.

        METAD returns -kT log P. EXPLORE returns -gamma kT log p_target,
        an asymptotic diagnostic, not a reweighted equilibrium estimate.

        ``regularized=True`` returns the finite bias-inversion diagnostic.
        Array axes follow OpenMM (CV0 fastest). No arbitrary shift is applied.
        """
        scale = self.bias_factor if self._explore else 1.0
        if self._grid_stale:
            self._sync_grid()
        if regularized:
            return -scale*self.grid.copy()/self.prefactor
        if self._probability_sum is None:
            return np.full_like(self.grid, np.inf)
        with np.errstate(divide="ignore"):
            return -scale*self.kT*np.log(self._probability_sum/self.estimator.normalization)

    def delta_f(self):
        if self.basins is None:
            raise ValueError("Define two basins to calculate DeltaF")
        logp = -self.free_energy()/self.kT
        integrals = [logsumexp(logp[m]) for m in self._basin_masks]
        if not all(np.isfinite(integrals)):
            return float("nan")
        return float(-self.kT*(integrals[1]-integrals[0]))

    def write_fes(self, path):
        """Export the KDE estimate, preserving unexplored nodes as +inf."""
        axes = [v.axis[:-1] if v.periodic else v.axis for v in self.variables]
        mesh = np.meshgrid(*reversed(axes), indexing="ij")
        points = np.stack(list(reversed(mesh)), axis=-1).reshape(-1, len(self.variables))
        constants = {}
        for v, axis in zip(self.variables, axes):
            constants.update({f"min_{v.name}": bound_string(v.minimum), f"max_{v.name}": bound_string(v.maximum),
                              f"nbins_{v.name}": str(len(axis)), f"periodic_{v.name}": str(v.periodic).lower()})
        slices = tuple(slice(None, -1) if v.periodic else slice(None) for v in reversed(self.variables))
        with TableWriter(path, [v.name for v in self.variables]+["file.free"], constants, allow_nonfinite=True) as writer:
            for point, value in zip(points, self.free_energy()[slices].ravel()):
                writer.write([*point, value])

    def _verify_restored(self, simulation):
        if self._device_kde:
            # The kernel set the device compresses the next kernel into, against the one that was restored.
            e = self.estimator
            d = len(self.variables)
            host = np.array([[*k[:2*d], e._kernel_amplitude(k)] for k in e.kernels]).reshape(-1, 2*d+1)
            device = self.force.getKernelSet(simulation.context)
            if device.shape != host.shape or not np.allclose(device, host, rtol=1e-5, atol=0):
                raise RuntimeError(f"{self.label}: the restored Context holds {len(device)} kernels, the "
                                   f"checkpoint {len(host)}"+(" with other values" if len(device) == len(host)
                                                                else "")+"; the restore lost the kernel set")
        super()._verify_restored(simulation)

    def _context_rebuilt(self, context):
        # The rebuilt Context's force holds no kernels: the restored set goes up again with the device state (a
        # BiasStack rebuilds after every member has restored and uploaded into the Context that is replaced).
        if self._device_kde:
            self.estimator._upload = True

    def _push_restored(self, context):
        self._device_dirty = True
        if self._device_kde:
            self.estimator.context = context
            self.estimator.upload()
            if self._probability_sum is not None:
                self.force.setProbabilityGrid(context, self._probability_sum.ravel())
                if self._probability_low is not None:
                    self.force.setProbabilityGrid(context, self._probability_low.ravel(), residual=True)
                self._probability_max = float(np.max(self._probability_sum))
                # Rebuild the bias from P on the device, as during the run (the uploaded host grid can differ
                # in the last bit). With no deltas after the upload this adds nothing to P.
                e = self.estimator
                self.force.updateBiasFromKernelSet(
                    context, deltas=True, reset=False, clamp_negative=False,
                    normalization=e.normalization*e.Zed, prefactor_kT=self.prefactor*self.kT, epsilon=self.epsilon,
                    cutoff2=e.kernel_cutoff2, value_at_cutoff=e.val_at_cutoff)
        if self._tracker is not None:
            self._push_tracker(context)

    def _adaptive_state(self):
        if self._grid_stale:
            self._sync_grid()
        return dict(estimator=self.estimator.state(), deposition_count=self.deposition_count,
                    adaptive_counter=self._adaptive_counter, adaptive_mean=self._adaptive_mean.tolist(),
                    adaptive_m2=self._adaptive_m2.tolist(), adaptive_initialized=self._adaptive_initialized,
                    sigma0=self.sigma0.tolist(), sigma_min=self.sigma_min.tolist(),
                    update_started=self._update_started, frozen=self._frozen,
                    probability_sum=None if self._probability_sum is None else self._probability_sum.tolist(),
                    probability_low=None if self._probability_low is None else self._probability_low.tolist(),
                    probability_updates=self._probability_updates, probability_error=self._probability_error,
                    probability_revision=self._probability_revision)

    def _restore_adaptive_state(self, state):
        if state is None:
            raise ValueError("Missing OPES checkpoint state")
        self.estimator.restore(state["estimator"])
        self.deposition_count = state["deposition_count"]
        self._adaptive_counter = state.get("adaptive_counter", 0)
        self._adaptive_mean[:] = state.get("adaptive_mean", self._adaptive_mean)
        self._adaptive_m2[:] = state.get("adaptive_m2", self._adaptive_m2)
        self._adaptive_initialized = state.get("adaptive_initialized", False)
        self.sigma0[:] = state.get("sigma0", self.sigma0)
        self.sigma_min[:] = state.get("sigma_min", self.sigma_min)
        self._update_started = state.get("update_started", True)
        self._frozen = state.get("frozen", False)
        self._probability_sum = None if state["probability_sum"] is None else np.array(state["probability_sum"])
        low = state.get("probability_low")  # Absent in checkpoints from before compensated updates.
        self._probability_low = (None if self._probability_sum is None else
                                 np.zeros_like(self._probability_sum) if low is None else np.array(low))
        self._probability_updates = state["probability_updates"]
        self._probability_error = state["probability_error"]
        self._probability_revision = state["probability_revision"]


class OPESExplore(OPES):
    """OPES_METAD_EXPLORE with the same API as OPES.

    The unweighted KDE estimates the sampled target distribution. Input
    Variable.sigma is multiplied by sqrt(bias_factor), matching PLUMED SIGMA.
    Bandwidth shrinking uses the deposition counter, including its initial
    pseudocount. SIGMA_MIN is an absolute width after scaling. A finite
    bias_factor > 1 is required. Free energies and DeltaF are asymptotic
    target-distribution diagnostics, not reweighted equilibrium estimates.
    """

    _explore = True
    _algorithm = "OPES_METAD_EXPLORE"
