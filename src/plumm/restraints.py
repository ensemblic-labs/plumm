"""Restraints, walls and moving restraints evaluated by OpenMM (PLUMED semantics)."""

import math
from pathlib import Path

import numpy as np
import openmm as mm
from openmm import unit

from .io import TableWriter, periodic_metadata
from .variables import Variable, attach_force, positive_int, scalar


def _displacement(variable, center, symbol="s"):
    """Lepton expression for symbol-center, with the minimum image for periodic CVs (PLUMED's difference)."""
    displacement = f"({symbol}-({center}))"
    if variable.periodic:
        width = variable.maximum-variable.minimum
        displacement = f"({displacement}-{width:.17g}*floor({displacement}/{width:.17g}+0.5))"
    return displacement


def _difference(variable, a, b):
    """b-a, with the minimum image for periodic CVs, as the expression above."""
    d = b-a
    if variable.periodic:
        width = variable.maximum-variable.minimum
        d -= width*math.floor(d/width+0.5)
    return d


def _static_force(system, variable, expression, name, backend):
    """A force whose energy is expression(symbol) of the CV: OpenMM's CustomCVForce (backend "host", evaluated on
    the host every step), or a native CVBiasForce evaluating it on the platform (backend "device")."""
    if backend == "device":
        from . import native
        force = native.CVBiasForce(system, [variable], name, expression=expression("s0"))
        attach_force(system, force.force)
        return force
    if backend != "host":
        raise ValueError('backend must be "host" or "device"')
    force = mm.CustomCVForce(expression("s"))
    force.addCollectiveVariable("s", variable.clone_force())
    force.setName(name)
    attach_force(system, force)
    return force


class HarmonicRestraint:
    """Add 0.5*k*(s-center)^2; k has units kJ/mol/(CV unit)^2.

    Uses the shortest periodic displacement for periodic CVs. Advance ordinary
    OpenMM Simulation.step(); there is no Python callback per integration step.
    backend="device" evaluates it on the platform (native backend), without the host round trip of OpenMM's
    CustomCVForce.
    """

    def __init__(self, system, variable: Variable, center, k, *, label="restraint", backend="host"):
        if not label.isidentifier():
            raise ValueError("label must be an identifier")
        self.variables = (variable,)
        self.label = label
        center = scalar(center, variable.cv.getUnit())
        k = scalar(k, unit.kilojoule_per_mole / variable.cv.getUnit()**2)
        if k < 0:
            raise ValueError("k must be nonnegative")
        self.force = _static_force(
            system, variable, lambda s: f"0.5*({k:.17g})*{_displacement(variable, f'{center:.17g}', s)}^2",
            "PLUMM harmonic restraint", backend)


class _Wall:
    """PLUMED UPPER_WALLS/LOWER_WALLS on one CV (see UpperWall and LowerWall)."""

    _upper = True

    def __init__(self, system, variable: Variable, at, kappa, *, exp=2.0, eps=1.0, offset=0.0, label=None,
                 backend="host"):
        label = label or ("uwall" if self._upper else "lwall")
        if not label.isidentifier():
            raise ValueError("label must be an identifier")
        cv_unit = variable.cv.getUnit()
        self.variables = (variable,)
        self.label = label
        self.at = scalar(at, cv_unit)
        self.offset = scalar(offset, cv_unit)
        self.eps = scalar(eps, cv_unit)
        self.exp = scalar(exp, unit.dimensionless)
        self.kappa = scalar(kappa, unit.kilojoule_per_mole)
        if self.kappa < 0 or self.eps <= 0 or self.exp < 1:
            raise ValueError("Require kappa >= 0, eps > 0 and exp >= 1")
        # system=None: no force of its own, for combine_walls.
        self.force = None if system is None else _static_force(
            system, variable, self.expression, "PLUMM "+("upper" if self._upper else "lower")+" wall", backend)

    def expression(self, symbol):
        """The wall energy as a Lepton expression of the CV's symbol."""
        variable = self.variables[0]
        d = _displacement(variable, f"{self.at:.17g}", symbol)
        if self._upper:
            scaled = f"max(0,({d}+({self.offset:.17g}))/({self.eps:.17g}))"
        else:
            scaled = f"max(0,-({d}-({self.offset:.17g}))/({self.eps:.17g}))"
        return f"({self.kappa:.17g})*{scaled}^({self.exp:.17g})"

    def energy(self, value):
        """The wall energy at a CV value, as PLUMED computes it."""
        cv = _difference(self.variables[0], self.at, value)
        scale = (cv+self.offset)/self.eps if self._upper else -(cv-self.offset)/self.eps
        return self.kappa*scale**self.exp if scale > 0 else 0.0


def combine_walls(system, walls, backend="host", name="PLUMM walls"):
    """One force for several walls built with ``system=None``: its energy is the sum of theirs, with each CV
    evaluated once however many walls act on it.

    Walls as separate forces each evaluate their CV and, on the device, launch their own kernels one after
    another (a wall on a FittedFrame CV aligns the template every time); in one force the CVs are computed
    together and the walls cost one evaluation. On the host, one CustomCVForce round trip instead of one per
    wall. Every wall's ``force`` becomes the shared force: in ``extra_biases``, pass it once. Returns the force.
    """
    walls = list(walls)
    if not walls or any(not isinstance(w, _Wall) or w.force is not None for w in walls):
        raise ValueError("combine_walls takes walls built with system=None")
    variables, symbols, terms = [], {}, []
    for wall in walls:
        variable = wall.variables[0]
        key = id(variable.cv)  # not the name: different CVs may share one (cvpack's defaults)
        if key not in symbols:
            symbols[key] = f"s{len(variables)}"
            variables.append(variable)
        terms.append(wall.expression(symbols[key]))
    if backend == "device":
        from . import native
        force = native.CVBiasForce(system, variables, name, expression="+".join(terms))
        attach_force(system, force.force)
    elif backend == "host":
        force = mm.CustomCVForce("+".join(terms))
        for variable in variables:
            force.addCollectiveVariable(symbols[id(variable.cv)], variable.clone_force())
        force.setName(name)
        attach_force(system, force)
    else:
        raise ValueError('backend must be "host" or "device"')
    for wall in walls:
        wall.force = force
    return force


class UpperWall(_Wall):
    """PLUMED UPPER_WALLS: kappa*((s-at+offset)/eps)^exp where s-at+offset > 0, else 0.

    s-at uses the minimum image for periodic CVs. Units: at, offset and eps in
    the CV's unit; kappa in kJ/mol. backend="device" evaluates the wall on the
    platform (native backend) instead of in OpenMM's CustomCVForce, which
    reads the CV on the host every step. Advance with ordinary Simulation.step();
    use COLVARReporter for PLUMED-style logs, and pass a wall in extra_biases to
    include it in OPES reweighting.
    """

    _upper = True


class LowerWall(_Wall):
    """PLUMED LOWER_WALLS: kappa*(-(s-at-offset)/eps)^exp where s-at-offset < 0, else 0 (see UpperWall)."""

    _upper = False


class MovingRestraint:
    """PLUMED MOVINGRESTRAINT: a harmonic restraint whose centers and force constants follow a schedule.

    ``steps`` are increasing step numbers; ``at`` and ``kappa`` give, for each,
    one value per CV (bare numbers allowed for one CV). Between scheduled steps
    both are interpolated linearly in the step number, centers along the
    minimum image for periodic CVs; before the first and after the last they
    are constant. ``verse`` per CV is "B" (both sides), "U" (acts only above
    the center) or "L" (only below), as PLUMED VERSE.

    Advance with ``restraint.step(simulation, steps)``. Inside the schedule it
    updates the OpenMM parameters and reads the CVs every step to accumulate the
    work exactly as PLUMED (trapezoidal in the center and force constant), so it
    is slower there than plain Simulation.step(). Outside, it integrates in
    chunks. ``colvar`` writes PLUMED's components (bias, force2, per-CV _cntr,
    _work, _kappa, and the total work) every ``report_interval`` steps.
    Checkpoints are not supported.
    """

    def __init__(self, system, variables, steps, at, kappa, *, verse=None, label="moving", colvar=None,
                 report_interval=500):
        variables = tuple(variables) if isinstance(variables, (list, tuple)) else (variables,)
        if not label.isidentifier():
            raise ValueError("label must be an identifier")
        if len({v.name for v in variables}) != len(variables):
            raise ValueError("CV names must be unique")
        steps = [int(s) for s in steps]
        if not steps or any(b < a for a, b in zip(steps, steps[1:])) or steps[0] < 0:
            raise ValueError("steps must be nonnegative and nondecreasing")
        if len(at) != len(steps) or len(kappa) != len(steps):
            raise ValueError("Give one at and one kappa entry per scheduled step")
        rows = lambda values, target: np.array(
            [[scalar(x, target(v)) for x, v in zip(np.atleast_1d(row), variables)] for row in values])
        self.variables = variables
        self.label = label
        self.steps = steps
        self.at = rows(at, lambda v: v.cv.getUnit())
        self.kappa = rows(kappa, lambda v: unit.kilojoule_per_mole/v.cv.getUnit()**2)
        if self.at.shape != (len(steps), len(variables)) or self.kappa.shape != self.at.shape:
            raise ValueError("Each at and kappa entry needs one value per CV")
        if np.any(self.kappa < 0):
            raise ValueError("kappa must be nonnegative")
        self.verse = list(verse or ["B"]*len(variables))
        if len(self.verse) != len(variables) or any(x not in {"B", "U", "L"} for x in self.verse):
            raise ValueError("verse must give 'B', 'U' or 'L' per CV")
        terms = []
        self._parameters = []
        for i, (v, verse) in enumerate(zip(variables, self.verse)):
            at_name, kappa_name = f"{label}_at{i}", f"{label}_kappa{i}"
            self._parameters.append((at_name, kappa_name))
            d = _displacement(v, at_name, f"s{i}")
            side = {"B": d, "U": f"max(0,{d})", "L": f"min(0,{d})"}[verse]
            terms.append(f"0.5*{kappa_name}*{side}^2")
        self.force = mm.CustomCVForce("+".join(terms))
        for i, v in enumerate(variables):
            self.force.addCollectiveVariable(f"s{i}", v.clone_force())
        for (at_name, kappa_name), a, k in zip(self._parameters, self.at[0], self.kappa[0]):
            self.force.addGlobalParameter(at_name, a)
            self.force.addGlobalParameter(kappa_name, k)
        self.force.setName("PLUMM moving restraint")
        attach_force(system, self.force)
        self.report_interval = positive_int(report_interval, "report_interval")
        self._writer = None
        if colvar is not None:
            names = [v.name for v in variables]
            fields = ["time", *names, label+".bias", label+".force2"]
            for name in names:
                fields += [f"{label}.{name}_cntr", f"{label}.{name}_work", f"{label}.{name}_kappa"]
            fields.append(label+".work")
            self._writer = TableWriter(Path(colvar), fields, periodic_metadata(variables), fmt=" %f")
        n = len(variables)
        self.work = np.zeros(n)
        self._old = None  # (centers, force constants, forces, dpot/dk) of the previous evaluation
        self._f = np.zeros(n)
        self._dpotdk = np.zeros(n)
        self._simulation, self._evaluated = None, None

    def schedule(self, now):
        """Centers and force constants at a step number (PLUMED's interpolation; centers unwrapped)."""
        steps = self.steps
        if now <= steps[0]:
            return self.at[0].copy(), self.kappa[0].copy()
        if now >= steps[-1]:
            return self.at[-1].copy(), self.kappa[-1].copy()
        i = 1
        while i < len(steps)-1 and now >= steps[i]:
            i += 1
        c2 = (now-steps[i-1])/float(steps[i]-steps[i-1])
        c1 = 1.0-c2
        kk = c1*self.kappa[i-1]+c2*self.kappa[i]
        aa = np.array([c1*a1+c2*(a1+_difference(v, a1, a2))
                       for v, a1, a2 in zip(self.variables, self.at[i-1], self.at[i])])
        return aa, kk

    def _calculate(self, now, values):
        """PLUMED MovingRestraint::calculate at one step: bias, force2, centers, constants; updates the work."""
        aa, kk = self.schedule(now)
        if now <= self.steps[0]:
            # PLUMED resets the previous centers and constants here, keeping the previous forces.
            old_f, old_dpotdk = (self._old[2], self._old[3]) if self._old else (np.zeros_like(aa), np.zeros_like(aa))
            self._old = (aa.copy(), kk.copy(), old_f, old_dpotdk)
        energy = force2 = 0.0
        old = self._old
        for i, v in enumerate(self.variables):
            cv = _difference(v, aa[i], values[i])
            self._f[i] = -kk[i]*cv
            if (self.verse[i] == "U" and cv < 0) or (self.verse[i] == "L" and cv > 0):
                continue
            self._dpotdk[i] = 0.5*cv*cv
            if old is not None:  # No work before the first evaluation (PLUMED: empty previous values).
                old_aa, old_k, old_f, old_dpotdk = old
                self.work[i] += (0.5*(old_f[i]+self._f[i])*(aa[i]-old_aa[i]) +
                                 0.5*(self._dpotdk[i]+old_dpotdk[i])*(kk[i]-old_k[i]))
            energy += 0.5*kk[i]*cv*cv
            force2 += self._f[i]*self._f[i]
        self._old = (aa, kk, self._f.copy(), self._dpotdk.copy())
        return energy, force2, aa, kk

    def _apply(self, context, aa, kk):
        for (at_name, kappa_name), a, k in zip(self._parameters, aa, kk):
            context.setParameter(at_name, a)
            context.setParameter(kappa_name, k)

    def _values(self, context):
        return [v.normalize(x) for v, x in zip(self.variables, self.force.getCollectiveVariableValues(context))]

    def _report(self, context, values, energy, force2, aa, kk):
        row = [context.getTime().value_in_unit(unit.picosecond), *values, energy, force2]
        for i in range(len(self.variables)):
            row += [aa[i], self.work[i], kk[i]]
        self._writer.write(row+[float(np.sum(self.work))])

    def step(self, simulation, steps):
        """Advance, following the schedule and accumulating the work (evaluated at every step's start)."""
        if isinstance(steps, bool) or int(steps) != steps or steps < 0:
            raise ValueError("steps must be a nonnegative integer")
        self._simulation = simulation
        context = simulation.context
        target = simulation.currentStep+int(steps)
        while simulation.currentStep < target:
            now = simulation.currentStep
            if self._due(now):
                self._evaluate(context, now)
                simulation.step(1)
                continue
            # Outside the schedule the centers and constants are fixed and the work cannot change
            # (PLUMED's increments vanish), so integrate to the schedule, the next report or the end.
            self._apply(context, *self.schedule(now))
            stop = target if now > self.steps[-1] else min(target, self.steps[0])
            if self._writer is not None:
                stop = min(stop, now+self.report_interval-now % self.report_interval)
            simulation.step(stop-now)

    def _due(self, now):
        return self.steps[0] <= now <= self.steps[-1] or (self._writer is not None and now % self.report_interval == 0)

    def _evaluate(self, context, now):
        """Parameters, work and report of step ``now``, once: the step a call stops on is evaluated by the next
        call, or by total_work or close() at the configuration the Simulation stands on."""
        if self._evaluated == now:
            return
        values = self._values(context)
        energy, force2, aa, kk = self._calculate(now, values)
        self._apply(context, aa, kk)
        if self._writer is not None and now % self.report_interval == 0:
            self._report(context, values, energy, force2, aa, kk)
        self._evaluated = now

    def _finish(self):
        simulation = self._simulation
        if simulation is not None and self._due(simulation.currentStep):
            self._evaluate(simulation.context, simulation.currentStep)

    @property
    def total_work(self):
        """The work up to the step the Simulation stands on (PLUMED's at that step, which is evaluated here
        if no step() has evaluated it yet)."""
        self._finish()
        return float(np.sum(self.work))

    def close(self):
        """Evaluate and report the step the Simulation stands on (as PLUMED does at an MD run's last step),
        then close the COLVAR file."""
        self._finish()
        self._simulation = None
        if self._writer is not None:
            self._writer.close()
