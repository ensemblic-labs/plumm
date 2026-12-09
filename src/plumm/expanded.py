"""OPES_EXPANDED with ECV_MULTITHERMAL: a bias on the potential energy that samples a range of temperatures."""

from bisect import bisect_left
import math
from pathlib import Path

import numpy as np
import openmm as mm
from openmm import unit

from ._grid import GridBias
from ._restore import has_barostat, is_barostat
from .io import TableWriter
from .variables import attach_force, positive_int, scalar

# Forces with no potential energy of their own; they stay outside the expanded bias.
_NOT_ENERGY = (mm.CMMotionRemover, mm.AndersenThermostat, mm.MonteCarloBarostat, mm.MonteCarloAnisotropicBarostat,
               mm.MonteCarloFlexibleBarostat, mm.MonteCarloMembraneBarostat)


def _stays_outside(force):
    """PLUMM's own forces, and the forces with no energy: OpenMM's, and any barostat (a plugin's included, such as
    cuPotential's nv.MonteCarloBarostat; inside the expanded bias's energy evaluation it would never move the box)."""
    return force.getName().startswith("PLUMM") or isinstance(force, _NOT_ENERGY) or is_barostat(force)


def _check_box_safety(forces, barostat):
    """A force that sizes its cell grid from whether its Context has a barostat (cuPotential's NonbondedForce with
    the automatic box safety factor, 0) would size it for a fixed box inside the expanded bias's energy evaluation,
    which has no barostat: under a barostat the grid then overflows as soon as the box grows."""
    if not barostat:
        return
    for force in forces:
        get = getattr(force, "getBoxSafetyFactor", None)
        if callable(get) and get() == 0:
            raise ValueError(
                f"{force.getName()} chooses its cell-grid headroom from its Context's System, and OPESExpanded "
                "evaluates it without the barostat, so its grid would be sized for a fixed box: give it an explicit "
                "box safety factor, e.g. nv.NonbondedForce(force, nv.NonbondedForce.DefaultNPTBoxSafety), "
                "large enough for the run's largest box")


class MultiThermal:
    """PLUMED's ECV_MULTITHERMAL: the temperatures OPESExpanded samples, from TEMP_MIN to TEMP_MAX.

    Give ``temp_max`` (and optionally ``temp_min``, default the simulation
    temperature) and either ``temp_steps`` or nothing, in which case the number
    of temperatures is estimated from the energies seen during the
    observation steps, as PLUMED. ``temperatures`` sets them all explicitly
    (TEMP_SET_ALL). The temperatures are geometrically spaced in inverse
    temperature unless ``geometric=False`` (NO_GEOM_SPACING).
    """

    def __init__(self, temp_max=None, temp_min=None, *, temp_steps=None, temperatures=None, geometric=True):
        if temperatures is not None:
            if temp_max is not None or temp_min is not None or temp_steps is not None:
                raise ValueError("Give temperatures, or temp_min/temp_max/temp_steps")
            temperatures = [scalar(t, unit.kelvin) for t in temperatures]
            if len(temperatures) < 2 or any(b < a for a, b in zip(temperatures, temperatures[1:])):
                raise ValueError("temperatures needs at least two values in increasing order")
        elif temp_max is None and temp_min is None:
            raise ValueError("Give temp_max, temp_min or both")
        self.temp_min = None if temp_min is None else scalar(temp_min, unit.kelvin)
        self.temp_max = None if temp_max is None else scalar(temp_max, unit.kelvin)
        self.temp_steps = None if temp_steps is None else positive_int(temp_steps, "temp_steps")
        self.temperatures = temperatures
        self.geometric = bool(geometric)

    def config(self):
        return dict(temp_min=self.temp_min, temp_max=self.temp_max, temp_steps=self.temp_steps,
                    temperatures=self.temperatures, geometric=self.geometric)


def _steps(lambda_min, lambda_max, count, geometric, shift):
    """ExpansionCVs::getSteps."""
    if lambda_min == lambda_max and count > 1:
        raise ValueError("Cannot have several temperatures when TEMP_MIN == TEMP_MAX")
    if count == 1:
        return [(lambda_min+lambda_max)/2.]
    if geometric:
        lo, hi = lambda_min+shift, lambda_max+shift
        if lo <= 0 or hi <= 0:
            raise ValueError("Geometric spacing needs positive inverse temperatures")
        log_lo, log_hi = math.log(lo), math.log(hi)
        return [math.exp(log_lo+k*(log_hi-log_lo)/(count-1))-shift for k in range(count)]
    return [lambda_min+k*(lambda_max-lambda_min)/(count-1) for k in range(count)]


def _estimate_steps(left, right, observations):
    """ExpansionCVs::estimateNumSteps: the spacing from where the effective sample size of the
    reweighted observations halves, on each side."""
    if left == 0 and right == 0:
        return 1
    obs = np.asarray(observations, dtype=float)

    def func(delta):
        shift = obs.max() if delta < 0 else obs.min()
        w = np.exp(-delta*(obs-shift))
        return w.sum()**2/(w*w).sum()/len(obs)-0.5

    def hwhm(side):
        a, func_a = 0.0, 0.5
        b, func_b = side, func(side)
        if func_b >= 0:
            return 0.0
        if b < 0:
            a, b = b, a
            func_a, func_b = func_b, func_a
        c, func_c = a, func_a
        while abs(func_c) > 1e-4:
            if func_a*func_c > 0:
                a, func_a = c, func_c
            else:
                b, func_b = c, func_c
            c = (a*func_b-b*func_a)/(func_b-func_a)
            func_c = func(c)
        return abs(c)

    left_hwhm = hwhm(left) if left != 0 else 0.0
    right_hwhm = hwhm(right) if right != 0 else 0.0
    if left_hwhm == 0:
        right_hwhm *= 2
    if right_hwhm == 0:
        left_hwhm *= 2
    spacing = left_hwhm+right_hwhm
    steps = math.ceil(abs(right-left)/spacing) if spacing > 0 else 0
    return 2 if steps < 2 or spacing == 0 else steps


def _sum_force(forces):
    """A CustomCVForce whose energy is the sum of those of ``forces`` (at most 32)."""
    total = mm.CustomCVForce("+".join(f"u{k}" for k in range(len(forces))))
    for k, force in enumerate(forces):
        total.addCollectiveVariable(f"u{k}", force)
    return total


def _plus_log1p_exp(x):
    """log(1+exp(x)) as PLUMED writes it, safe from overflow."""
    return x+math.log1p(math.exp(-x)) if x > 0 else math.log1p(math.exp(x))


def _constraint_angles(system, forces, label):
    """A zero-strength copy of the HarmonicAngleForce terms among ``forces``, for OpenMM's constraint solver.

    CCMA, which constrains the bonds SETTLE and SHAKE cannot take (between heavy atoms, with all-bonds
    constraints), builds its coupling matrix from the angles of the System's HarmonicAngleForce
    (IntegrationUtilities). With the angle force moved into the inner Context it converges in twice the
    iterations, each three tiny kernels and, every fourth, a host sync, which costs a protein with all bonds
    constrained about a third of its speed. The copy keeps the angles in the System at no energy (k = 0). None when every constraint has
    an atom with no other constraint, as SETTLE and SHAKE handle those without angles.
    """
    count = {}
    for i in range(system.getNumConstraints()):
        a, b, _ = system.getConstraintParameters(i)
        count[a] = count.get(a, 0)+1
        count[b] = count.get(b, 0)+1
    if not any(count[system.getConstraintParameters(i)[0]] > 1 and count[system.getConstraintParameters(i)[1]] > 1
               for i in range(system.getNumConstraints())):
        return None
    copy = mm.HarmonicAngleForce()
    for force in forces:
        if isinstance(force, mm.HarmonicAngleForce):
            for j in range(force.getNumAngles()):
                a, b, c, angle, _ = force.getAngleParameters(j)
                copy.addAngle(a, b, c, angle, 0.0)
    if copy.getNumAngles() == 0:
        return None
    copy.setName("PLUMM "+label+" (constraint angles)")
    return copy


class OPESExpanded(GridBias):
    """PLUMED's OPES_EXPANDED with ECV_MULTITHERMAL on the potential energy.

    The bias V(U) = -kT log[(1/N) sum_i exp(-(beta_i-beta) U + DeltaF_i/kT)]
    makes the simulation at ``temperature`` sample the N temperatures of
    ``ecv``, each with the same weight. DeltaF_i are estimated on the fly
    every ``pace`` steps, after ``observation_steps`` unbiased observations
    (in units of pace) set their initial values and, if not given, the number
    of temperatures, as PLUMED.

    U is the System's potential energy without PLUMM's biases (PLUMED's
    ENERGY). The System's other forces with energy (everything not named
    "PLUMM ...", and not a barostat, thermostat or CMMotionRemover; any force with
    getDefaultPressure counts as a barostat, so a plugin's stays outside too) are moved
    into this bias's CustomCVForce, whose energy is U + V(U): OpenMM then
    scales their forces by 1 + dV/dU, with any integrator. Do not use Python
    references to those forces afterwards; the System no longer holds them.

    The expression has ``max_temperatures`` slots when the number of
    temperatures is estimated (exactly N otherwise). Outputs in ``output_dir``:
    COLVAR (time, the energy and the bias before each update, every
    ``report_interval`` steps) and DELTAFS (PLUMED's FILE: time, c(t) and
    DeltaF per temperature, at initialization and every ``print_stride``
    updates).
    """

    def __init__(self, system, ecv, *, temperature=300, pace=500, observation_steps=100, print_stride=100,
                 report_interval=None, output_dir=None, label="opesX", energy_name="ene", max_temperatures=100,
                 backend="host"):
        if not isinstance(ecv, MultiThermal):
            raise TypeError("ecv must be a MultiThermal")
        if not label.isidentifier() or not energy_name.isidentifier():
            raise ValueError("label and energy_name must be identifiers")
        if backend not in ("host", "device"):
            raise ValueError("backend must be 'host' or 'device'")
        self.backend = backend
        self.ecv = ecv
        self.temperature = scalar(temperature, unit.kelvin)
        if self.temperature <= 0:
            raise ValueError("temperature must be positive")
        self.kT = self.temperature*unit.MOLAR_GAS_CONSTANT_R.value_in_unit(unit.kilojoule_per_mole/unit.kelvin)
        self.pace = positive_int(pace, "pace")
        self.observation_steps = positive_int(observation_steps, "observation_steps")
        self.print_stride = positive_int(print_stride, "print_stride")
        self.report_interval = positive_int(report_interval or pace, "report_interval")
        self.label, self.energy_name = label, energy_name
        self.output_dir = None if output_dir is None else Path(output_dir)
        # derECVs: beta_i - beta for each temperature (two ends until the steps are known).
        beta = 1/self.kT
        if ecv.temperatures is not None:
            self._der = [(self.temperature/t-1.)/self.kT for t in ecv.temperatures]
            self._automatic = False
        else:
            temp_min = self.temperature if ecv.temp_min is None else ecv.temp_min
            temp_max = self.temperature if ecv.temp_max is None else ecv.temp_max
            if temp_max < temp_min:
                raise ValueError("temp_max must not be below temp_min")
            ends = [(self.temperature/temp_min-1.)/self.kT, (self.temperature/temp_max-1.)/self.kT]
            steps = ecv.temp_steps if ecv.temp_steps is not None else (1 if temp_min == temp_max else None)
            self._automatic = steps is None
            self._der = ends if self._automatic else _steps(*ends, steps, ecv.geometric, beta)
        self.slots = positive_int(max_temperatures, "max_temperatures") if self._automatic else len(self._der)
        if len(self._der) > self.slots:
            raise ValueError("More temperatures than slots")
        self._first, self._observations, self.delta_f_values, self._shift_energy = True, [], [], 0.0
        self._context_parameters, self._parameters_context = {}, None
        if backend == "device":
            from . import native
            native.load()
        self._wrap(system)
        self.variables = ()
        self.grid = np.zeros(1)  # GridBias checkpoints a grid; this bias has none.
        self._system = system
        self._writers = {}
        self._simulation = None
        self._last_step = None
        self._closed = False
        self.hill_count = 0
        self.basins = None
        # PLUMED's state: observations, then DeltaF_i, c(t) and the update counter.
        self._first = True
        self._observations = []
        self.delta_f_values = []
        self.rct = 0.0
        self.counter = 0
        self._shift_energy = 0.0
        self._config = dict(algorithm="OPES_EXPANDED", ecv=ecv.config(), temperature=self.temperature,
                            pace=self.pace, observation_steps=self.observation_steps, print_stride=self.print_stride,
                            report_interval=self.report_interval, label=label, energy_name=energy_name,
                            slots=self.slots, backend=backend)

    # The CustomCVForce: U + V(U).

    def _wrap(self, system):
        indices = [i for i, f in enumerate(system.getForces()) if not _stays_outside(f)]
        if not indices:
            raise ValueError("The System has no forces with potential energy")
        _check_box_safety([system.getForce(i) for i in indices], has_barostat(system))
        angles = _constraint_angles(system, [system.getForce(i) for i in indices], self.label)
        # V(U) = -kT [a_r(U) + log((1/n) sum_k exp(a_k(U)-a_r(U)))] with a_k = DeltaF_k/kT-(beta_k-beta) U,
        # the same function as PLUMED's (which subtracts the largest a_k). The shift a_r is the largest a_k at
        # the energy U0 of the last update, so a_k-a_r = c_k-e_k (U-U0) with c_k <= 0: its own term is
        # exp(0), and overflow would need U to move by ~700/max|e_k| kJ/mol between updates. (A max() over
        # the slots would make OpenMM's symbolic derivatives grow with their cube.)
        if self.backend == "device":
            # The compiled ExpandedEnergyForce: U, V(U) and the scaling stay on the device.
            from . import native
            force = native.expanded_force([system.getForce(i) for i in indices], self.slots, self.kT,
                                          "PLUMM "+self.label+" (OPES_EXPANDED)")
            for i in reversed(indices):
                system.removeForce(i)
            attach_force(system, force)
            if angles is not None:
                system.addForce(angles)
            self.force = self.table = force
            return
        p = self.label+"_"
        total = "+".join(f"exp({p}c{k}-{p}e{k}*(U-{p}U0))" for k in range(self.slots))
        expression = "; ".join([f"U+{p}bias", f"{p}bias = -{self.kT!r}*({p}fr-{p}dr*U+log(({total})/{p}n))"])
        force = mm.CustomCVForce(expression)
        force.setName("PLUMM "+self.label+" (OPES_EXPANDED)")
        for name, value in self._parameters().items():
            force.addGlobalParameter(name, value)
        # U is one variable, the energy of an inner CustomCVForce holding the forces: OpenMM evaluates the
        # derivative of the expression once per variable, every step.
        clones = []
        for i in indices:
            clone = mm.XmlSerializer.deserialize(mm.XmlSerializer.serialize(system.getForce(i)))
            clone.setForceGroup(0)
            if isinstance(clone, mm.NonbondedForce):
                clone.setReciprocalSpaceForceGroup(-1)
            clones.append(clone)
        while len(clones) > 32:  # a CustomCVForce has at most 32 variables: sums of sums
            clones = [_sum_force(clones[k:k+32]) for k in range(0, len(clones), 32)]
        energy = _sum_force(clones)
        force.addCollectiveVariable("U", energy)
        for i in reversed(indices):
            system.removeForce(i)
        attach_force(system, force)
        if angles is not None:
            system.addForce(angles)
        self.force = force
        self.table = force  # GridBias treats a non-None table as the host (CustomCVForce) path.

    def _parameters(self):
        """The CustomCVForce parameters for the current DeltaF (all slots); before initialization a single
        zero slot, so that V = 0 exactly."""
        p = self.label+"_"
        n = len(self.delta_f_values)
        values = {p+"n": float(max(n, 1)), p+"U0": self._shift_energy, p+"fr": 0.0, p+"dr": 0.0}
        if n == 0:
            for k in range(self.slots):
                values[f"{p}c{k}"], values[f"{p}e{k}"] = (0.0 if k == 0 else -1e300), 0.0
            return values
        a = [f/self.kT-d*self._shift_energy for d, f in zip(self._der, self.delta_f_values)]
        r = int(np.argmax(a))
        values[p+"fr"], values[p+"dr"] = self.delta_f_values[r]/self.kT, self._der[r]
        for k in range(self.slots):
            values[f"{p}c{k}"] = a[k]-a[r] if k < n else -1e300
            values[f"{p}e{k}"] = self._der[k]-self._der[r] if k < n else 0.0
        return values

    def _update_context(self, context):
        if self.backend == "device":
            from . import native
            n = len(self.delta_f_values)
            native.expanded_set_parameters(self.force, context, self._der[:n],
                                           [f/self.kT for f in self.delta_f_values])
            return
        # Only the changed values: the unused slots, and the used ones' slopes, rarely change.
        cache = self._context_parameters if self._parameters_context is context else {}
        for name, value in self._parameters().items():
            if cache.get(name) != value:
                context.setParameter(name, value)
                cache[name] = value
        self._context_parameters, self._parameters_context = cache, context

    # Observation and PLUMED's arithmetic.

    def _energy(self, context):
        if self.backend == "device":
            # The force's last evaluation was at the start of the step: evaluate it at the current positions.
            from . import native
            context.getState(getEnergy=True, groups={self.force.getForceGroup()})
            return float(native.expanded_energies(self.force, context)[0])
        return float(sum(self.force.getCollectiveVariableValues(context)))

    def bias(self, energy):
        """V(U) in kJ/mol with the current DeltaF (0 before initialization), as PLUMED's calculate()."""
        if not self.delta_f_values:
            return 0.0
        diff = [-d*energy+f/self.kT for d, f in zip(self._der, self.delta_f_values)]
        top = max(diff)
        total = sum(math.exp(x-top) for x in diff)
        return -self.kT*(top+math.log(total/len(diff)))

    @property
    def temperatures(self):
        """The temperatures (K) once known."""
        return None if self._automatic else [self.temperature/(d*self.kT+1) for d in self._der]

    def _lambda_names(self):
        # ECVmultiThermal::getLambdas: temp_k printed with C++'s default stream precision (6 significant digits).
        return [f"DeltaF_{format(t, '.6g')}" for t in self.temperatures]

    def _initialize(self, time):
        """OPESexpanded::init_fromObs."""
        obs = self._observations
        if self._automatic:
            count = _estimate_steps(self._der[0], self._der[1], obs)
            if count > self.slots:
                raise ValueError(f"{count} temperatures estimated, more than max_temperatures={self.slots}")
            self._der = _steps(self._der[0], self._der[1], count, self.ecv.geometric, 1/self.kT)
            self._automatic = False
        delta_f = [0.0+self.kT*d*obs[0] for d in self._der]  # += onto zeros, as PLUMED (no -0)
        for t in range(1, len(obs)):
            for i, d in enumerate(self._der):
                diff = -d*obs[t]+delta_f[i]/self.kT-math.log(t)
                delta_f[i] -= self.kT*(_plus_log1p_exp(diff)+math.log1p(-1./(1.+t)))
        self.delta_f_values = delta_f
        self._observations = []
        self.counter = 1
        self._open_delta_fs(append=False)
        self._print_delta_f(time)

    def _update_delta_f(self, bias, energy):
        """OPESexpanded::updateDeltaF."""
        self.counter += 1
        increment = self.kT*_plus_log1p_exp((bias-self.rct)/self.kT-math.log(self.counter-1.))
        for i, d in enumerate(self._der):
            diff = -d*energy+(bias-self.rct+self.delta_f_values[i])/self.kT-math.log(self.counter-1.)
            self.delta_f_values[i] += increment-self.kT*_plus_log1p_exp(diff)
        self.rct += increment+self.kT*math.log1p(-1./self.counter)

    def _update(self, simulation, step, energy, bias, time):
        """OPESexpanded::update at a PACE step (the first update call is skipped, as PLUMED)."""
        if self._first:
            self._first = False
            if self.observation_steps != 1:
                return
        if step % self.pace != 0:
            return
        self._claim_deposition(step)
        if not self.delta_f_values:
            self._observations.append(energy)
            if len(self._observations) == self.observation_steps:
                self._initialize(time)
                self._shift_energy = energy
                self._update_context(simulation.context)
            return
        self._update_delta_f(bias, energy)
        if (self.counter-1) % self.print_stride == 0:
            self._print_delta_f(time)
        self._shift_energy = energy
        self._update_context(simulation.context)

    # Outputs.

    def _schemas(self):
        return {"COLVAR": (["time", self.energy_name, self.label+".bias"], {})}

    def _open_delta_fs(self, append):
        if self.output_dir is not None:
            # PLUMED's default field format, and its padded print_stride constant.
            self._writers["DELTAFS"] = TableWriter(self.output_dir/"DELTAFS", ["time", "rct", *self._lambda_names()],
                                                   {"print_stride": f" {self.print_stride}"}, append)

    def _print_delta_f(self, time):
        if "DELTAFS" in self._writers:
            self._writers["DELTAFS"].write([time, self.rct, *self.delta_f_values])

    def _report(self, time, energy, bias):
        if "COLVAR" in self._writers:
            self._writers["COLVAR"].write([time, energy, bias])

    # Driver hooks (plumm._driver.drive).

    def _events(self, simulation, step):
        report = step % self.report_interval == 0
        if not (report or step % self.pace == 0 or (self._first and self.observation_steps == 1)):
            if self._first:
                self._first = False
            return
        energy = self._energy(simulation.context)
        bias = self.bias(energy)
        time = simulation.context.getTime().value_in_unit(unit.picosecond)
        if report:
            self._report(time, energy, bias)
        self._update(simulation, step, energy, bias, time)

    def _host_begin(self, simulation, fresh):
        if fresh:
            try:
                self._open_outputs()
                self._events(simulation, simulation.currentStep)
            except Exception:
                self.close()
                raise
        if self._held:
            self._held = False
            self._events(simulation, simulation.currentStep)

    def _host_next(self, simulation, target):
        current = simulation.currentStep
        return min(target, current+self.pace-current % self.pace,
                   current+self.report_interval-current % self.report_interval)

    def _host_events(self, simulation, step):
        self._events(simulation, step)

    def _host_hold(self):
        self._held = True

    # Checkpoints: GridBias's archive, with this state.

    def _adaptive_state(self):
        return dict(first=self._first, observations=self._observations, der=self._der, automatic=self._automatic,
                    delta_f=self.delta_f_values, rct=self.rct, counter=self.counter, shift_energy=self._shift_energy)

    def _restore_adaptive_state(self, state):
        if state is None:
            raise ValueError("Missing OPES_EXPANDED checkpoint state")
        self._first, self._observations = state["first"], list(state["observations"])
        self._der, self._automatic = list(state["der"]), state["automatic"]
        self.delta_f_values, self.rct, self.counter = list(state["delta_f"]), state["rct"], state["counter"]
        self._shift_energy = state["shift_energy"]

    def _loaded(self, context):
        self._context_rebuilt(context)
        self._update_context(context)
        if self.delta_f_values:
            self._open_delta_fs(append=True)

    def _context_rebuilt(self, context):
        self._parameters_context = None  # The checkpoint restored every parameter: set them all again.
