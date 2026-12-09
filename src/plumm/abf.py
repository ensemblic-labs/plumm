"""Extended-system adaptive biasing force (eABF), as PLUMED's DRR action.

Each CV s_i is coupled to a fictitious coordinate lambda_i by a spring,
0.5*kappa_i*(s_i-lambda_i)^2. The lambdas follow their own Langevin dynamics
(mass kappa*tau^2/(4 pi^2)), and ABF acts on them: in the lambda bin, the
running mean of the spring force kappa*(s-lambda) is subtracted, ramped in
between full_samples/2 and full_samples samples. The CZAR estimator gives the
free-energy gradient of the physical CVs from the spring forces binned by s.
"""

import hashlib
import json
import math
import os
from pathlib import Path
import secrets
import tempfile
import zipfile

import numpy as np
import openmm as mm
from openmm import unit
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import LinearOperator, cg, spsolve

from ._restore import has_barostat, rebuild_context_from_state
from .io import TableWriter, periodic_metadata
from .restraints import _displacement
from .variables import attach_force, positive_int, scalar

_MASK = (1 << 64)-1


def _splitmix(x):
    x = (x+0x9E3779B97F4A7C15) & _MASK
    x = ((x ^ (x >> 30))*0xBF58476D1CE4E5B9) & _MASK
    x = ((x ^ (x >> 27))*0x94D049BB133111EB) & _MASK
    return x ^ (x >> 31)


def gaussian(seed, step, index):
    """Normal deviate `index` of integration step `step`: counter-based (splitmix64, Box-Muller), as on the device.

    Keyed by the step, a run gives the same numbers however it is split into
    step() calls or restored from checkpoints.
    """
    h = _splitmix(_splitmix(_splitmix(seed) ^ (step & _MASK)) ^ index)
    u1 = ((h >> 11)+1)*2.0**-53
    u2 = (_splitmix(h) >> 11)*2.0**-53
    return math.sqrt(-2*math.log(u1))*math.cos(2*math.pi*u2)


class _Grid:
    """PLUMED DRR's force grid: bins of [min, max], dimension 0 fastest, with counts and summed forces."""

    def __init__(self, minima, maxima, bins, periodic):
        self.minima = np.asarray(minima, dtype=float)
        self.maxima = np.asarray(maxima, dtype=float)
        self.bins = np.asarray(bins, dtype=int)
        self.widths = (self.maxima-self.minima)/self.bins
        self.periodic = list(periodic)
        self.shifts = np.cumprod([1, *self.bins[:-1]])
        self.size = int(np.prod(self.bins))
        self.counts = np.zeros(self.size, dtype=np.int64)
        self.sums = np.zeros((self.size, len(self.bins)))

    def address(self, position):
        """The bin of position, or None outside [min, max] (bounds included, as PLUMED)."""
        if np.any(position < self.minima) or np.any(position > self.maxima):
            return None
        index = np.floor((position-self.minima)/self.widths).astype(int)
        index = np.where(index == self.bins, self.bins-1, index)
        return int(np.dot(self.shifts, index))

    def centers(self):
        """Bin centers, one row per bin in address order."""
        axes = [self.minima[i]+self.widths[i]*(np.arange(n)+0.5) for i, n in enumerate(self.bins)]
        mesh = np.meshgrid(*axes, indexing="ij")
        return np.stack([m.ravel(order="F") for m in mesh], axis=1)

    def file_order(self):
        """Bin addresses in the row order of DRR's text files (the last dimension fastest)."""
        index = np.indices(self.bins).reshape(len(self.bins), -1).T
        return index @ self.shifts

    def mean_gradient(self):
        """-sum/count, zero in empty bins (PLUMED's .abf.grad and .zgrad)."""
        result = np.zeros_like(self.sums)
        filled = self.counts > 0
        result[filled] = -self.sums[filled]/self.counts[filled, None]
        return result

    def real_periodic(self, i, domain):
        return self.periodic[i] and abs(domain[1]-self.maxima[i]) < self.widths[i] and \
            abs(domain[0]-self.minima[i]) < self.widths[i]

    def log_count_derivative(self, address, real_periodic):
        """d ln(count)/dz at a bin, by PLUMED's finite differences (DRRForceGrid::getCountsLogDerivative)."""
        counts, result = self.counts, np.zeros(len(self.bins))
        for i, (shift, n, w) in enumerate(zip(self.shifts, self.bins, self.widths)):
            if n == 1 or (n == 2 and not real_periodic[i]):
                continue  # the stencil would reach past the dimension (PLUMED reads beyond its grid there)
            index = (address//shift) % n
            first = address-shift*index
            last = first+shift*(n-1)
            this = counts[address]
            if address == first:
                if real_periodic[i]:
                    following, previous = counts[address+shift], counts[last]
                    if following and previous:
                        result[i] = (math.log(following)-math.log(previous))/(2*w)
                else:
                    following, second = counts[address+shift], counts[address+2*shift]
                    if following and this and second:
                        result[i] = (-math.log(second)+4*math.log(following)-3*math.log(this))/(2*w)
            elif address == last:
                if real_periodic[i]:
                    previous, following = counts[address-shift], counts[first]
                    if following and previous:
                        result[i] = (math.log(following)-math.log(previous))/(2*w)
                else:
                    previous, second = counts[address-shift], counts[address-2*shift]
                    if previous and this and second:
                        result[i] = (3*math.log(this)-4*math.log(previous)+math.log(second))/(2*w)
            else:
                previous, following = counts[address-shift], counts[address+shift]
                if following and previous:
                    result[i] = (math.log(following)-math.log(previous))/(2*w)
        return result

    def log_count_derivatives(self, real_periodic):
        """log_count_derivative at every bin, one row per bin in address order."""
        counts = self.counts
        values, inverse = np.unique(counts, return_inverse=True)
        logs = np.array([math.log(v) if v > 0 else 0.0 for v in values])[inverse.ravel()]  # math.log, as above
        sampled = counts > 0
        result = np.zeros((self.size, len(self.bins)))
        addresses = np.arange(self.size)
        for i, (shift, n, w) in enumerate(zip(self.shifts, self.bins, self.widths)):
            if n == 1 or (n == 2 and not real_periodic[i]):
                continue  # as log_count_derivative
            index = (addresses//shift) % n
            first, last = addresses[index == 0], addresses[index == n-1]
            middle = addresses[(index > 0) & (index < n-1)]
            central = [(middle-shift, middle+shift, middle)]
            if real_periodic[i]:
                central += [(first+shift*(n-1), first+shift, first), (last-shift, last-shift*(n-1), last)]
            else:
                f, s = first+shift, first+2*shift
                ok = sampled[f] & sampled[first] & sampled[s]
                result[first[ok], i] = (-logs[s[ok]]+4*logs[f[ok]]-3*logs[first[ok]])/(2*w)
                p, s = last-shift, last-2*shift
                ok = sampled[p] & sampled[last] & sampled[s]
                result[last[ok], i] = (3*logs[last[ok]]-4*logs[p[ok]]+logs[s[ok]])/(2*w)
            for previous, following, at in central:
                ok = sampled[following] & sampled[previous]
                result[at[ok], i] = (logs[following[ok]]-logs[previous[ok]])/(2*w)
        return result

    def header(self):
        lines = [f"# {len(self.bins)}"]
        for i in range(len(self.bins)):
            lines.append(f"# {self.minima[i]:.17f} {self.widths[i]:.17f} {self.bins[i]} {int(self.periodic[i])}")
        return "\n".join(lines)+"\n"

    def state(self):
        return dict(counts=self.counts.tolist(), sums=self.sums.tolist())

    def restore(self, state):
        counts, sums = np.array(state["counts"], dtype=np.int64), np.array(state["sums"], dtype=float)
        if counts.shape != self.counts.shape or sums.shape != self.sums.shape:
            raise ValueError("Checkpoint grid does not match")
        self.counts[:], self.sums[:] = counts, sums


def integrate_gradient(gradient, counts, bins, widths, periodic):
    """Free energy per bin (DRR address order, dimension 0 fastest) from its gradient, by least squares.

    Each pair of neighbouring sampled bins (counts > 0) contributes
    F_j+1 - F_j = w (g_j + g_j+1)/2, wrapping the dimensions where periodic is
    true; in one dimension this is the trapezoid rule. F is shifted to a
    minimum of zero and is NaN in unsampled bins. Separate sampled regions
    are each placed by the minimum-norm solution (mean zero before the shift).
    """
    gradient, counts = np.asarray(gradient, dtype=float), np.asarray(counts)
    bins, widths = np.asarray(bins, dtype=int), np.asarray(widths, dtype=float)
    shifts, size = np.cumprod([1, *bins[:-1]]), int(np.prod(bins))
    gradient = gradient.reshape(size, len(bins))
    sampled = counts.reshape(size) > 0
    starts, ends, rhs = [], [], []
    addresses = np.arange(size)
    for i, (shift, n, w) in enumerate(zip(shifts, bins, widths)):
        index = (addresses//shift) % n
        a = addresses[(index < n-1) | bool(periodic[i])]
        b = np.where((a//shift) % n < n-1, a+shift, a-shift*(n-1))
        keep = sampled[a] & sampled[b]
        a, b = a[keep], b[keep]
        starts.append(a)
        ends.append(b)
        rhs.append(w*(gradient[a, i]+gradient[b, i])/2)
    a, b, rhs = np.concatenate(starts), np.concatenate(ends), np.concatenate(rhs)
    free = np.full(size, np.nan)
    if not len(rhs):
        return free
    # The normal equations (a graph Laplacian), solved directly with one bin per connected region held at zero.
    m = len(rhs)
    matrix = coo_matrix((np.tile([1.0, -1.0], m), (np.repeat(np.arange(m), 2), np.stack([b, a], axis=1).ravel())),
                        shape=(m, size)).tocsr()
    laplacian, target = (matrix.T @ matrix).tocsr(), matrix.T @ rhs
    _, region = connected_components(laplacian, directed=False)
    linked = np.zeros(size, dtype=bool)
    linked[a] = linked[b] = True
    nodes = np.flatnonzero(linked)
    pinned = np.zeros(size, dtype=bool)
    pinned[nodes[np.unique(region[nodes], return_index=True)[1]]] = True
    unknown = linked & ~pinned
    solution = np.zeros(size)
    if unknown.any():
        reduced = laplacian[unknown][:, unknown]
        if len(bins) < 3:
            solution[unknown] = spsolve(reduced.tocsc(), target[unknown])
        else:  # a direct factorization of a 3D Laplacian fills in beyond memory; conjugate gradients, from Jacobi
            diagonal = reduced.diagonal()
            preconditioner = LinearOperator(reduced.shape, matvec=lambda x: x/diagonal)
            scale = max(np.abs(target[unknown]).max(), 1e-300)
            solution[unknown], info = cg(reduced, target[unknown], rtol=1e-14, atol=1e-14*scale,
                                         maxiter=100*reduced.shape[0], M=preconditioner)
            if info:
                raise RuntimeError("integrate_gradient: conjugate gradients did not converge")
    # The minimum-norm solution: each region's mean is zero (bins without a sampled neighbour stay at zero).
    mean = np.bincount(region[nodes], solution[nodes])/np.maximum(np.bincount(region[nodes]), 1)
    solution[nodes] -= mean[region[nodes]]
    free[sampled] = solution[sampled]
    return free-np.nanmin(free)


def read_gradients(prefix, estimator="czar"):
    """Read DRR TEXTOUTPUT files ({prefix}.{estimator}.grad and .count), from PLUMM or PLUMED.

    Returns a dict with minima, widths, bins, periodic, and per bin in DRR
    address order (dimension 0 fastest): centers, gradient and counts.
    """
    def table(path):
        lines = Path(path).read_text().splitlines()
        d = int(lines[0].split()[1])
        axes = [line.split()[1:] for line in lines[1:1+d]]
        rows = np.array([line.split() for line in lines[1+d:] if line.strip()], dtype=float)
        return d, axes, rows
    d, axes, grad_rows = table(f"{prefix}.{estimator}.grad")
    _, _, count_rows = table(f"{prefix}.{estimator}.count")
    minima = np.array([float(a[0]) for a in axes])
    widths = np.array([float(a[1]) for a in axes])
    bins = np.array([int(a[2]) for a in axes])
    periodic = [a[3] == "1" for a in axes]
    shifts = np.cumprod([1, *bins[:-1]])
    index = np.floor((grad_rows[:, :d]-minima)/widths).astype(int)
    address = index @ shifts
    size = int(np.prod(bins))
    centers, gradient, counts = np.zeros((size, d)), np.zeros((size, d)), np.zeros(size, dtype=np.int64)
    centers[address], gradient[address] = grad_rows[:, :d], grad_rows[:, d:]
    count_address = np.floor((count_rows[:, :d]-minima)/widths).astype(int) @ shifts
    counts[count_address] = count_rows[:, d].astype(np.int64)
    return dict(minima=minima, widths=widths, bins=bins, periodic=periodic, centers=centers, gradient=gradient,
                counts=counts)


class ExtendedABF:
    """Extended-system ABF (eABF) with the CZAR estimator, as PLUMED DRR.

    ``variables`` are 1-3 Variables (``sigma`` is unused and may be None);
    each spans its grid [minimum, maximum] with ``bins`` bins (default
    grid_points-1). Parameters follow DRR:

    - ``kappa``: spring constants (kJ/mol/unit^2), default kT_ext/bin_width^2.
    - ``tau`` (ps): the lambdas' period, setting their mass kappa*tau^2/(4 pi^2).
    - ``friction`` (1/ps) and ``extended_temperature`` (K, default
      ``temperature``): the lambdas' Langevin thermostat, BAOAB-like as DRR,
      with counter-based random numbers from ``seed``.
    - ``full_samples``, ``max_factor``: the ABF ramp.
    - ``extended_walls``: per CV, None or (lower, upper) harmonic walls on
      lambda, ``extended_wall_kappa``*(lambda-at)^2 beyond them (PLUMED
      LOWER_WALLS/UPPER_WALLS on the DRR ``_fict`` component).

    Advance with ``step(simulation, n)``. Each integration step is processed
    once, at its first evaluation: the spring force from the CV and the current
    lambda acts on the atoms; the ABF and CZAR samples are stored; lambda moves
    to its next step. Outputs in ``output_dir``: COLVAR every
    ``report_interval`` steps (DRR components), and every ``output_interval``
    steps the DRR TEXTOUTPUT files ({label}.abf.grad, .abf.count, .czar.grad,
    .czar.count, .zgrad, .zcount, and for one CV .abf.pmf, .czar.pmf), written
    before that step's sample as DRR does.
    """

    def __init__(self, system, variables, *, temperature=300, bins=None, kappa=None, tau=0.5, friction=8.0,
                 extended_temperature=None, full_samples=500, max_factor=1.0, extended_walls=None,
                 extended_wall_kappa=None, seed=None, report_interval=500, output_interval=None, output_dir=None,
                 label="eabf", backend="host"):
        self.variables = tuple(variables)
        d = len(self.variables)
        if not 1 <= d <= 3:
            raise ValueError("ExtendedABF supports one to three variables")
        if len({v.name for v in self.variables}) != d:
            raise ValueError("CV names must be unique")
        if not label.isidentifier():
            raise ValueError("label must be an identifier")
        if backend not in {"host", "device"}:
            raise ValueError("backend must be 'host' or 'device'")
        self.label, self.backend = label, backend
        r = unit.MOLAR_GAS_CONSTANT_R.value_in_unit(unit.kilojoule_per_mole/unit.kelvin)
        self.temperature = scalar(temperature, unit.kelvin)
        self.extended_temperature = (self.temperature if extended_temperature is None else
                                     scalar(extended_temperature, unit.kelvin))
        if self.temperature <= 0 or self.extended_temperature <= 0:
            raise ValueError("Temperatures must be positive")
        self.kT, self.extended_kT = r*self.temperature, r*self.extended_temperature

        def per_cv(value, name, to_unit):
            values = list(value) if np.ndim(value) else [value]*d
            if len(values) != d:
                raise ValueError(f"{name} needs one value per CV")
            return np.array([scalar(x, to_unit(v)) for x, v in zip(values, self.variables)])

        bins = [v.grid_points-1 for v in self.variables] if bins is None else bins
        bins = [positive_int(b, "bins") for b in (list(bins) if np.ndim(bins) else [bins]*d)]
        if len(bins) != d:
            raise ValueError("bins needs one value per CV")
        self.grid = _Grid([v.minimum for v in self.variables], [v.maximum for v in self.variables], bins,
                          [v.periodic for v in self.variables])
        self.czar = _Grid(self.grid.minima, self.grid.maxima, bins, self.grid.periodic)
        self._real_periodic = [self.grid.real_periodic(i, (v.minimum, v.maximum)) and v.periodic
                               for i, v in enumerate(self.variables)]
        self.kappa = (self.extended_kT/self.grid.widths**2 if kappa is None else
                      per_cv(kappa, "kappa", lambda v: unit.kilojoule_per_mole/v.cv.getUnit()**2))
        self.tau = per_cv(tau, "tau", lambda v: unit.picosecond)
        self.friction = per_cv(friction, "friction", lambda v: unit.picosecond**-1)
        self.max_factor = per_cv(max_factor, "max_factor", lambda v: unit.dimensionless)
        if np.any(self.kappa <= 0) or np.any(self.tau <= 0) or np.any(self.friction < 0) or np.any(self.max_factor < 0):
            raise ValueError("Require kappa > 0, tau > 0, friction >= 0 and max_factor >= 0")
        self.full_samples = float(full_samples)
        if not self.full_samples > 0:
            raise ValueError("full_samples must be positive")
        self.mass = self.kappa*self.tau**2/(4*math.pi**2)
        if extended_walls is None:
            extended_walls = [None]*d
        if len(extended_walls) != d:
            raise ValueError("extended_walls needs one entry (None or (lower, upper)) per CV")
        self.extended_walls = [None if w is None else tuple(scalar(x, v.cv.getUnit()) for x in w)
                               for w, v in zip(extended_walls, self.variables)]
        if any(w is not None and not w[0] < w[1] for w in self.extended_walls):
            raise ValueError("Each extended wall needs lower < upper")
        self.extended_wall_kappa = None
        if any(w is not None for w in self.extended_walls):
            if extended_wall_kappa is None:
                raise ValueError("extended_walls needs extended_wall_kappa")
            self.extended_wall_kappa = per_cv(extended_wall_kappa, "extended_wall_kappa",
                                              lambda v: unit.kilojoule_per_mole/v.cv.getUnit()**2)
            if np.any(self.extended_wall_kappa < 0):
                raise ValueError("extended_wall_kappa must be nonnegative")
        self.seed = secrets.randbits(63) if seed is None else int(seed)
        if not 0 <= self.seed < 2**63:
            raise ValueError("seed must be in [0, 2**63)")
        self.report_interval = positive_int(report_interval, "report_interval")
        self.output_interval = None if output_interval is None else positive_int(output_interval, "output_interval")
        self.output_dir = None if output_dir is None else Path(output_dir)
        self.fmt = "%.9f"

        # Extended system: lambda for the next step, the lambda acting in the processed step, velocities.
        self._lambda = None
        self._lambda_force = np.zeros(d)
        self._velocity = np.zeros(d)
        self._velocity_last = np.zeros(d)  # After the first thermostat half step: DRR's reported velocity.
        self._velocity_reported = np.zeros(d)
        self._bias_force = np.zeros(d)
        self._spring_force = np.zeros(d)
        self._energy = 0.0
        self._last_processed = -1

        if backend == "device":
            # The compiled CVBiasForce evaluates the CVs and processes each step inside OpenMM.
            from . import native
            self.force = native.CVBiasForce(system, self.variables, "PLUMM eABF",
                                            extended=(bins, self.grid.minima, self.grid.maxima))
            attach_force(system, self.force.force)
        else:
            energy = "+".join(f"0.5*{k:.17g}*{_displacement(v, f'{label}_lambda{i}', f's{i}')}^2"
                              for i, (k, v) in enumerate(zip(self.kappa, self.variables)))
            self.force = mm.CustomCVForce(energy)
            for i, v in enumerate(self.variables):
                self.force.addCollectiveVariable(f"s{i}", v.clone_force())
                self.force.addGlobalParameter(f"{label}_lambda{i}", 0.0)
            self.force.setName("PLUMM eABF")
            attach_force(system, self.force)
        self._system = system
        self._simulation = None
        self._writers = {}
        self._closed = False
        self._config = dict(algorithm="eABF", variables=[v.metadata() for v in self.variables],
                            temperature=self.temperature, extended_temperature=self.extended_temperature,
                            bins=bins, kappa=self.kappa.tolist(), tau=self.tau.tolist(),
                            friction=self.friction.tolist(), full_samples=self.full_samples,
                            max_factor=self.max_factor.tolist(), extended_walls=self.extended_walls,
                            extended_wall_kappa=None if self.extended_wall_kappa is None else
                            self.extended_wall_kappa.tolist(), seed=self.seed,
                            report_interval=self.report_interval, output_interval=self.output_interval,
                            label=label, backend=backend)

    # Extended dynamics (DynamicReferenceRestraining::calculate and ::update).

    def _calculate(self, values):
        if self._lambda is None:
            self._lambda = values.copy()
        s = np.array([v.difference(x, lam) for v, x, lam in zip(self.variables, values, self._lambda)])
        self._spring_force = self.kappa*s
        self._energy = float(np.sum(0.5*self.kappa*s*s))
        self._lambda = np.array([v.normalize(lam) for v, lam in zip(self.variables, self._lambda)])
        self._lambda_force = self._lambda.copy()
        self._velocity_reported = self._velocity_last.copy()
        self._bias_force = self._store_bias(self._lambda, self._spring_force)
        address = self.czar.address(values)
        if address is not None:
            self.czar.counts[address] += 1
            self.czar.sums[address] += self._spring_force

    def _store_bias(self, position, force):
        """ABF::store_getbias: accumulate at lambda's bin and return the ramped bias force."""
        address = self.grid.address(position)
        if address is None:
            return np.zeros(len(self.variables))
        self.grid.counts[address] += 1
        count = self.grid.counts[address]
        factor = 2*count/self.full_samples-1
        self.grid.sums[address] += force
        result = np.empty(len(self.variables))
        for i in range(len(self.variables)):
            # Clamped in turn by each CV's maximum, as DRR does.
            factor = min(max(factor, 0.0), self.max_factor[i])
            result[i] = -factor*self.grid.sums[address, i]/count
        return result

    def _wall_force(self, position):
        force = np.zeros(len(self.variables))
        for i, wall in enumerate(self.extended_walls):
            if wall is None:
                continue
            if position[i] < wall[0]:
                force[i] = -2*self.extended_wall_kappa[i]*(position[i]-wall[0])
            elif position[i] > wall[1]:
                force[i] = -2*self.extended_wall_kappa[i]*(position[i]-wall[1])
        return force

    def _update(self, step):
        force = self._spring_force+self._bias_force+self._wall_force(self._lambda)
        v, half = self._velocity, 0.5*self._dt/self.mass
        v = v+force*half
        for k in range(2):
            noise = np.array([gaussian(self.seed, step, 2*i+k) if self._c2[i] else 0.0
                              for i in range(len(self.variables))])
            v = self._c1*v+self._c2*noise
            if k == 0:
                self._velocity_last = v.copy()
        v = v+force*half
        self._velocity = v
        self._lambda = self._lambda+v*self._dt

    # Simulation driver.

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
                raise ValueError("The integrator excludes the eABF force group")
            if isinstance(simulation.integrator, (mm.VariableLangevinIntegrator, mm.VariableVerletIntegrator)):
                raise ValueError("eABF needs a fixed step size")
            self._simulation = simulation
            self._dt = simulation.integrator.getStepSize().value_in_unit(unit.picosecond)
            self._c1 = np.exp(-0.5*self.friction*self._dt)
            self._c2 = np.sqrt(self.extended_kT*(1-self._c1**2)/self.mass)
            self._system_hash = hashlib.sha256(mm.XmlSerializer.serialize(self._system).encode()).hexdigest()
            self._integrator_xml = mm.XmlSerializer.serialize(simulation.integrator)
            if self._last_processed < 0:
                self._last_processed = simulation.currentStep-1
            if self.backend == "device":
                self._configure_device(simulation.context)

    def step(self, simulation, steps):
        """Advance by ``steps``; every step from the current one to the last is processed once."""
        if isinstance(steps, bool) or int(steps) != steps or steps < 0:
            raise ValueError("steps must be a nonnegative integer")
        fresh = self._simulation is None
        self._bind(simulation)
        if simulation.currentStep not in (self._last_processed, self._last_processed+1):
            raise ValueError("Use bias.step(), not simulation.step(), during eABF")
        if fresh:
            self._open_outputs()
        target = simulation.currentStep+int(steps)
        context = simulation.context
        if self.backend == "device":
            self._step_device(simulation, target)
            return
        while True:
            current = simulation.currentStep
            if current > self._last_processed:
                self._process(context, current)
            if current >= target:
                break
            simulation.step(1)

    def _process(self, context, step):
        values = np.array([v.normalize(x) for v, x in zip(self.variables,
                                                          self.force.getCollectiveVariableValues(context))])
        if not np.all(np.isfinite(values)):
            raise ValueError("Non-finite CV value")
        if self.output_interval is not None and step != 0 and step % self.output_interval == 0:
            self.write_gradients()
        self._calculate(values)
        for i, lam in enumerate(self._lambda_force):
            context.setParameter(f"{self.label}_lambda{i}", lam)
        self._update(step)
        self._last_processed = step
        if step % self.report_interval == 0 and "COLVAR" in self._writers:
            time = context.getTime().value_in_unit(unit.picosecond)
            self._writers["COLVAR"].write([time, *values, self._energy, *self._lambda_force,
                                           *self._velocity_reported, *self._bias_force, *self._spring_force])

    # Device backend: the force processes each step; Python stops for outputs and at the end of step().

    def _configure_device(self, context):
        from . import native
        parameters = np.zeros(native.EXTENDED_PARAMETERS)
        for i, v in enumerate(self.variables):
            wall = self.extended_walls[i]
            row = [self.grid.minima[i], self.grid.maxima[i], self.grid.bins[i], float(v.periodic), self.kappa[i],
                   self.mass[i], self._c1[i], self._c2[i], self.max_factor[i],
                   *((wall[0], wall[1], self.extended_wall_kappa[i]) if wall is not None else (0.0, 0.0, 0.0))]
            parameters[i*native.X_STRIDE:(i+1)*native.X_STRIDE] = row
        parameters[[native.X_FULL_SAMPLES, native.X_DT, native.X_NUM_CVS]] = [self.full_samples, self._dt,
                                                                           len(self.variables)]
        self.force.configureExtendedSystem(context, parameters, self.seed)

    def _push_device(self, context):
        from . import native
        d = len(self.variables)
        state = np.zeros(native.EXTENDED_STATE)
        state[native.XS_INITIALIZED] = self._lambda is not None
        for offset, value in ((native.XS_LAMBDA, self._lambda), (native.XS_LAMBDA_FORCE, self._lambda_force),
                              (native.XS_VELOCITY, self._velocity), (native.XS_VELOCITY_LAST, self._velocity_last),
                              (native.XS_VELOCITY_REPORTED, self._velocity_reported),
                              (native.XS_BIAS_FORCE, self._bias_force), (native.XS_SPRING_FORCE, self._spring_force)):
            if value is not None:
                state[offset:offset+d] = value
        state[native.XS_ENERGY] = self._energy
        self.force.setExtendedState(context, state)
        self.force.setExtendedGrids(context, self.grid.counts, self.grid.sums, self.czar.counts, self.czar.sums)

    def _pull_device(self, context):
        from . import native
        d = len(self.variables)
        state = self.force.getExtendedState(context)
        self._lambda = state[native.XS_LAMBDA:native.XS_LAMBDA+d].copy() if state[native.XS_INITIALIZED] else None
        self._lambda_force = state[native.XS_LAMBDA_FORCE:native.XS_LAMBDA_FORCE+d].copy()
        self._velocity = state[native.XS_VELOCITY:native.XS_VELOCITY+d].copy()
        self._velocity_last = state[native.XS_VELOCITY_LAST:native.XS_VELOCITY_LAST+d].copy()
        self._velocity_reported = state[native.XS_VELOCITY_REPORTED:native.XS_VELOCITY_REPORTED+d].copy()
        self._bias_force = state[native.XS_BIAS_FORCE:native.XS_BIAS_FORCE+d].copy()
        self._spring_force = state[native.XS_SPRING_FORCE:native.XS_SPRING_FORCE+d].copy()
        self._energy = float(state[native.XS_ENERGY])

    def _pull_grids(self, context):
        abf_counts, abf_sums, czar_counts, czar_sums = self.force.getExtendedGrids(context)
        self.grid.counts[:], self.grid.sums[:] = abf_counts.astype(np.int64), abf_sums
        self.czar.counts[:], self.czar.sums[:] = czar_counts.astype(np.int64), czar_sums

    def _step_device(self, simulation, target):
        context = simulation.context
        self.force.setActive(context, True, simulation.currentStep > self._last_processed)
        try:
            while True:
                current = simulation.currentStep
                if current > self._last_processed:
                    self._stop_device(context, current)
                if current >= target:
                    break
                stops = [target, current+self.report_interval-current % self.report_interval]
                if self.output_interval is not None:
                    stops.append(current+self.output_interval-current % self.output_interval)
                # Steps up to the stop are processed by the force; the stop itself at the next iteration.
                simulation.step(min(stops)-current)
        finally:
            self.force.setActive(context, False)
            self._pull_device(context)
            self._pull_grids(context)

    def _stop_device(self, context, step):
        """Process this step through the force, with the outputs the host path writes around it."""
        if self.output_interval is not None and step != 0 and step % self.output_interval == 0:
            self._pull_grids(context)
            self.write_gradients()
        report = step % self.report_interval == 0 and "COLVAR" in self._writers
        if report:
            values = [v.normalize(x) for v, x in zip(self.variables, self.force.getCollectiveVariableValues(context))]
        self.force.processCurrentStep(context)
        self._last_processed = step
        if report:
            self._pull_device(context)
            time = context.getTime().value_in_unit(unit.picosecond)
            self._writers["COLVAR"].write([time, *values, self._energy, *self._lambda_force,
                                           *self._velocity_reported, *self._bias_force, *self._spring_force])

    # Outputs and estimators.

    def _schemas(self):
        names = [v.name for v in self.variables]
        fields = ["time", *names, self.label+".bias"]
        for suffix in ("fict", "vfict", "biasforce", "springforce"):
            fields += [f"{self.label}.{n}_{suffix}" for n in names]
        return {"COLVAR": (fields, periodic_metadata(self.variables))}

    def _open_outputs(self, append=False):
        if self.output_dir is None:
            return
        for name, (fields, constants) in self._schemas().items():
            if not append and (self.output_dir/name).exists():
                raise FileExistsError(self.output_dir/name)
            self._writers[name] = TableWriter(self.output_dir/name, fields, constants, append, fmt=" %.12g")

    def gradients(self, estimator="czar"):
        """(bin centers, free-energy gradient) per bin in DRR order (dimension 0 fastest).

        estimator: "czar" (unbiased), "abf" (naive, from the lambda bins) or "z"
        (minus the mean spring force in the CV bins).
        """
        if estimator == "abf":
            return self.grid.centers(), self.grid.mean_gradient()
        if estimator == "z":
            return self.czar.centers(), self.czar.mean_gradient()
        if estimator != "czar":
            raise ValueError("estimator must be 'czar', 'abf' or 'z'")
        result = self.czar.mean_gradient()
        filled = self.czar.counts > 0
        result[filled] -= self.kT*self.czar.log_count_derivatives(self._real_periodic)[filled]
        return self.czar.centers(), result

    def counts(self, estimator="czar"):
        return (self.grid if estimator == "abf" else self.czar).counts.copy()

    def free_energy(self, estimator="czar"):
        """(bin centers, F) from the gradient by least squares (see integrate_gradient); NaN where unsampled."""
        centers, gradient = self.gradients(estimator)
        grid = self.grid if estimator == "abf" else self.czar
        return centers, integrate_gradient(gradient, grid.counts, grid.bins, grid.widths, self._real_periodic)

    def write_gradients(self, prefix=None):
        """Write DRR's TEXTOUTPUT files ({prefix}.abf.grad, ...); prefix defaults to output_dir/label."""
        if prefix is None:
            if self.output_dir is None:
                return
            prefix = self.output_dir/self.label
        prefix = str(prefix)
        Path(prefix).parent.mkdir(parents=True, exist_ok=True)
        fmt = " "+self.fmt
        for name, grid, gradient in (("abf", self.grid, self.gradients("abf")[1]),
                                     ("czar", self.czar, self.gradients("czar")[1])):
            self._write_table(f"{prefix}.{name}.grad", grid, gradient, fmt)
            self._write_counts(f"{prefix}.{name}.count", grid, fmt)
            if len(self.variables) == 1:
                edges = grid.minima[0]+grid.widths[0]*np.arange(grid.bins[0]+1)
                pmf = np.concatenate([[0.0], np.cumsum(gradient[:, 0]*grid.widths[0])])
                Path(f"{prefix}.{name}.pmf").write_text(
                    "".join(f"{self.fmt % x} {self.fmt % y}\n" for x, y in zip(edges, pmf)))
        self._write_counts(f"{prefix}.zcount", self.czar, " %.9f")
        self._write_table(f"{prefix}.zgrad", self.czar, self.czar.mean_gradient(), " %.9f")

    @staticmethod
    def _write_table(path, grid, values, fmt):
        order = grid.file_order()
        rows = np.concatenate([grid.centers()[order], values[order]], axis=1).tolist()
        line = fmt*len(rows[0])+"\n"
        Path(path).write_text(grid.header()+"".join(line % tuple(row) for row in rows))

    @staticmethod
    def _write_counts(path, grid, fmt):
        order = grid.file_order()
        line = fmt*len(grid.bins)+" %d\n"
        Path(path).write_text(grid.header()+"".join(
            line % (*row, count) for row, count in zip(grid.centers()[order].tolist(), grid.counts[order].tolist())))

    @property
    def extended_coordinates(self):
        """lambda for the next step to be processed (None before the first)."""
        return None if self._lambda is None else self._lambda.copy()

    # Checkpoints.

    def _state(self):
        return dict(lambda_=None if self._lambda is None else self._lambda.tolist(),
                    lambda_force=self._lambda_force.tolist(), velocity=self._velocity.tolist(),
                    velocity_last=self._velocity_last.tolist(),
                    velocity_reported=self._velocity_reported.tolist(), bias_force=self._bias_force.tolist(),
                    spring_force=self._spring_force.tolist(), energy=self._energy,
                    last_processed=self._last_processed, abf=self.grid.state(), czar=self.czar.state())

    def _restore(self, state):
        self._lambda = None if state["lambda_"] is None else np.array(state["lambda_"])
        self._lambda_force = np.array(state["lambda_force"])
        self._velocity = np.array(state["velocity"])
        self._velocity_last = np.array(state["velocity_last"])
        self._velocity_reported = np.array(state["velocity_reported"])
        self._bias_force = np.array(state["bias_force"])
        self._spring_force = np.array(state["spring_force"])
        self._energy = state["energy"]
        self._last_processed = state["last_processed"]
        self.grid.restore(state["abf"])
        self.czar.restore(state["czar"])

    def save_checkpoint(self, simulation, path):
        """Bundle the OpenMM checkpoint, the extended system, the estimators and output hashes, atomically."""
        if self._simulation is None:
            raise ValueError("Call bias.step(simulation, 0) before saving an initial checkpoint")
        self._bind(simulation)
        hashes = {name: hashlib.sha256(writer.path.read_bytes()).hexdigest() for name, writer in self._writers.items()}
        metadata = dict(version=1, config=self._config, step=simulation.currentStep, state=self._state(),
                        outputs=hashes, system_hash=self._system_hash, integrator_xml=self._integrator_xml)
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, temporary = tempfile.mkstemp(dir=path.parent, prefix=path.name+".")
        try:
            with os.fdopen(fd, "wb") as stream:
                with zipfile.ZipFile(stream, "w", zipfile.ZIP_DEFLATED) as archive:
                    archive.writestr("metadata.json", json.dumps(metadata, sort_keys=True))
                    archive.writestr("context.chk", simulation.context.createCheckpoint())
            os.replace(temporary, path)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)

    def load_checkpoint(self, simulation, path):
        """Restore into a fresh bias and Simulation, before the first step()."""
        if self._simulation is not None:
            raise ValueError("Restore into a fresh bias and Simulation")
        with zipfile.ZipFile(path) as archive:
            metadata = json.loads(archive.read("metadata.json"))
            context_bytes = archive.read("context.chk")
        if metadata["version"] != 1 or metadata["config"] != json.loads(json.dumps(self._config)):
            raise ValueError("Checkpoint eABF configuration does not match")
        for name, digest in metadata["outputs"].items():
            if self.output_dir is None or hashlib.sha256((self.output_dir/name).read_bytes()).hexdigest() != digest:
                raise ValueError("Output logs differ from checkpoint; restore matching logs or use a new run")
        if bool(metadata["outputs"]) != (self.output_dir is not None):
            raise ValueError("Checkpoint and run must use the same output policy")
        self._restore(metadata["state"])
        self._bind(simulation, restoring=True)
        if self._system_hash != metadata["system_hash"] or self._integrator_xml != metadata["integrator_xml"]:
            raise ValueError("Checkpoint system or integrator does not match")
        simulation.context.loadCheckpoint(context_bytes)
        if simulation.currentStep != metadata["step"]:
            raise ValueError("Checkpoint step mismatch")
        if has_barostat(simulation.system):  # see _restore.py; the rebuilt Context needs the device setup again
            rebuild_context_from_state(simulation)
            if self.backend == "device":
                self._configure_device(simulation.context)
        if self.backend == "device":
            self._push_device(simulation.context)
        else:
            for i, lam in enumerate(self._lambda_force):
                simulation.context.setParameter(f"{self.label}_lambda{i}", lam)
        self._open_outputs(append=True)

    def close(self):
        for writer in self._writers.values():
            writer.close()
        self._closed = True

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
