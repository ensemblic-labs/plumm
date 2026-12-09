"""Native OpenMM grid metadynamics with PLUMED-compatible hill semantics."""

import math
from pathlib import Path

import numpy as np
from openmm import unit

from .io import periodic_metadata
from ._grid import GridBias
from .variables import positive_int, scalar

# PLUMED 2.10's default stretched Gaussian (tools/Tools.h).
CUTOFF = 6.25
STRETCH = 1.0/(1.0-math.exp(-CUTOFF))

class Metadynamics(GridBias):
    """Standard or well-tempered metadynamics on 1–3 CVPack variables.

    ``bias_factor=None`` selects standard metadynamics; otherwise gamma > 1.
    Energies are kJ/mol, temperature is kelvin, time is ps. The GPU evaluates
    CVs and the spline bias each integration step. Python deposits hills only
    every ``pace`` steps and reads observables every ``report_interval`` steps.

    OpenMM's spline table requires either all or no axes to be periodic.
    Nonperiodic domains must cover the sampled region; leaving one raises at
    the next scheduled observation (the OpenMM table is zero outside it).
    Use physical confinement or restraints and generous bounds.

    ``bias_backend="device"`` evaluates supported CVs (plumm.native), the spline
    bias and its forces in the compiled plugin (plumm.native) instead of a
    CustomCVForce, and adds hills to the grid on the device; deposition="device"
    also deposits inside that force. backend="device" selects both.
    """

    def __init__(self, system, variables, *, temperature=300, height=1.2,
                 pace=500, bias_factor=6, report_interval=500, output_dir=None,
                 label="metad", basins=None, bias_backend=None, deposition=None, backend=None):
        _, bias_backend, deposition = self._resolve_backend(backend, bias_backend=bias_backend,
                                                            deposition=deposition)
        self.variables = tuple(variables)
        if not 1 <= len(self.variables) <= 3:
            raise ValueError("Metadynamics supports one to three variables")
        if any(v.sigma is None for v in self.variables):
            raise ValueError("Every Variable needs a sigma (the kernel width)")
        names = [v.name for v in self.variables]
        if len(set(names)) != len(names):
            raise ValueError("CV names must be unique")
        if len({v.periodic for v in self.variables}) != 1:
            raise ValueError("Mixed periodic/nonperiodic grids are not supported by OpenMM")
        if not label.isidentifier():
            raise ValueError("label must be an identifier")
        self.temperature = scalar(temperature, unit.kelvin)
        self.height = scalar(height, unit.kilojoule_per_mole)
        if self.temperature <= 0 or self.height <= 0:
            raise ValueError("temperature and height must be positive")
        self.bias_factor = None if bias_factor is None else float(bias_factor)
        if self.bias_factor is not None and (not math.isfinite(self.bias_factor) or self.bias_factor <= 1):
            raise ValueError("bias_factor must be finite and > 1, or None")
        self.kT = self.temperature*unit.MOLAR_GAS_CONSTANT_R.value_in_unit(unit.kilojoule_per_mole/unit.kelvin)
        self.pace = positive_int(pace, "pace")
        self.report_interval = positive_int(report_interval, "report_interval")
        self.label = label
        self.output_dir = None if output_dir is None else Path(output_dir)
        self._check_backend(bias_backend, self.variables)
        if deposition not in {"host", "device"}:
            raise ValueError("deposition must be 'host' or 'device'")
        if deposition == "device" and bias_backend != "device":
            raise ValueError("deposition='device' requires bias_backend='device'")
        self.deposition = deposition
        self._setup_grid(system, basins, bias_backend=bias_backend)
        self._config = dict(variables=[v.metadata() for v in self.variables],
                            temperature=self.temperature, height=self.height,
                            pace=self.pace, bias_factor=self.bias_factor,
                            report_interval=self.report_interval, label=label,
                            basins=self.basins)
        if deposition == "device":
            self._config["deposition"] = deposition

    def _schemas(self):
        names = [v.name for v in self.variables]
        periodic = periodic_metadata(self.variables)
        schemas = {
            "HILLS": (["time", *names, *("sigma_"+n for n in names), "height", "biasf"],
                      {"multivariate": "false", "kerneltype": "stretched-gaussian", **periodic}),
            "COLVAR": (["time", *names, self.label+".bias"], periodic),
        }
        if self.basins is not None:
            schemas["DeltaF"] = (["time", "deltaF"], {})
        return schemas

    def _report(self, time, values, energy):
        if "COLVAR" in self._writers:
            self._writers["COLVAR"].write([time, *values, energy])
        if "DeltaF" in self._writers:
            self._writers["DeltaF"].write([time, self.delta_f()])

    def _host_begin(self, simulation, fresh):
        if fresh:
            try:
                values, energy, time = self._observe(simulation)
                self._open_outputs()
                self._report(time, values, energy)
            except Exception:
                self.close()
                raise
        if self._held:
            self._held = False
            self._events(simulation)

    def _host_next(self, simulation, target):
        current = simulation.currentStep
        return min(target, current+self.pace-current % self.pace,
                   current+self.report_interval-current % self.report_interval)

    def _host_events(self, simulation, step):
        self._events(simulation)

    def _host_hold(self):
        self._held = True

    def _events(self, simulation):
        """The current step's report and hill (both from the bias before this step's update)."""
        step = simulation.currentStep
        deposit = step % self.pace == 0
        report = step % self.report_interval == 0
        if deposit or report:
            values, energy, time = self._observe(simulation)
            if report:
                self._report(time, values, energy)
            if deposit:
                height = self.height
                if self.bias_factor is not None:
                    height *= math.exp(-energy/(self.kT*(self.bias_factor-1)))
                hills = [(values, height)]
                if self._walkers is not None:
                    # PLUMED METAD WALKERS_MPI: every walker adds all walkers' hills, in walker order.
                    hills = self._exchange(step, (values, height))
                self._claim_deposition(step)
                for center, hill_height in hills:
                    self._deposit(center, hill_height, simulation.context, update=False)
                if self.table is not None:
                    self._update_context(simulation.context)
                self.hill_count += len(hills)
                if "HILLS" in self._writers:
                    scale = 1 if self.bias_factor is None else self.bias_factor/(self.bias_factor-1)
                    for center, hill_height in hills:
                        self._writers["HILLS"].write([
                            time, *center, *(v.sigma for v in self.variables),
                            hill_height*scale, self.bias_factor or -1,
                        ])

    def _push_device(self, context):
        """Configure device-resident hill deposition with the current hill count."""
        from . import native
        parameters = np.zeros(native.DEPOSITION_PARAMETERS)
        parameters[[native.P_TYPE, native.P_PACE, native.P_KT, native.P_BIAS_FACTOR, native.P_HEIGHT,
                    native.P_CUTOFF2, native.P_VALUE_AT_CUTOFF, native.P_STRETCH]] = [
            native.DEPOSIT_METAD, self.pace, self.kT, self.bias_factor or 0, self.height, CUTOFF,
            math.exp(-CUTOFF), STRETCH]
        parameters[native.P_SIGMA:native.P_SIGMA+len(self.variables)] = [v.sigma for v in self.variables]
        self.force.configureDeposition(context, parameters, [], 0.0, None)
        state = np.zeros(native.DEPOSITION_STATE)
        state[native.S_COUNT] = self.hill_count
        state[native.S_SKIP] = 1
        # A fresh run starts updates at its first step; a restored one has started (no hill at step 0).
        self.force.setDepositionState(context, state, self._simulation.currentStep > 0 or self.hill_count > 0)

    def _pull_device(self, context):
        """Read the hill count, write HILLS for new hills, raise device errors."""
        from . import native
        state, _, records, log = self._device_records(context)
        n = len(self.variables)
        steps = [int(row[1]) for row in records]
        if "HILLS" in self._writers:
            scale = 1 if self.bias_factor is None else self.bias_factor/(self.bias_factor-1)
            for row in records:
                record = row[2:]
                self._writers["HILLS"].write([row[0], *record[native.R_VALUES:native.R_VALUES+n],
                                              *record[native.R_SIGMAS:native.R_SIGMAS+n],
                                              record[native.R_AMPLITUDE]*scale, self.bias_factor or -1])
        if int(state[native.S_COUNT]) != self.hill_count:
            self.hill_count = int(state[native.S_COUNT])
            self._grid_stale = True
        self._raise_device_errors(state, log)
        for step in steps:  # after the records are written, as the device errors
            self._claim_deposition(step)

    def _push_restored(self, context):
        self._device_dirty = True

    def _deposit(self, values, height, context, update=True):
        """Add a hill; update=False defers the host grid upload to the caller's _update_context."""
        if self.table is None:
            # Device backend: the hill is added to the device grid; the host copy syncs when read.
            self.force.addHillToBiasGrid(context, values, [v.sigma for v in self.variables], height,
                                         cutoff=CUTOFF, value_at_cutoff=math.exp(-CUTOFF), stretch=STRETCH)
            self._grid_stale = True
            return
        q = np.zeros_like(self.grid)
        for i, (v, center) in enumerate(zip(self.variables, values)):
            shape = [1]*len(self.variables)
            shape[-1-i] = v.grid_points
            q += (0.5*(v.difference(v.axis, center)/v.sigma)**2).reshape(shape)
        hill = np.where(q < CUTOFF, STRETCH*(np.exp(-q)-math.exp(-CUTOFF)), 0)
        self.grid += height*hill
        # Enforce bitwise-equal endpoints for OpenMM's periodic spline checks.
        for i, v in enumerate(self.variables):
            if v.periodic:
                last = [slice(None)]*self.grid.ndim
                first = last.copy()
                last[-1-i], first[-1-i] = -1, 0
                self.grid[tuple(last)] = self.grid[tuple(first)]
        if update:
            self._update_context(context)

    def free_energy(self):
        """WT asymptotic estimate in kJ/mol, axes reversed (x varies fastest).

        This is a convergence diagnostic, not proof of an equilibrated FES.
        """
        if self.bias_factor is None:
            raise ValueError("A standard MetaD bias is not a converged free-energy estimator")
        return -self.bias_factor/(self.bias_factor-1)*self.grid.copy()
