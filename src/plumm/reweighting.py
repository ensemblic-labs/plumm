"""Trajectory reweighting with log weights and contiguous-block jackknife errors.

Weights undo the total applied static/quasi-static bias: log(w) = V_total/kT.
No OPES rct subtraction is made. Users select an equilibrated trajectory and
blocks longer than its correlation time; these estimators do not establish
that an evolving bias has reached a quasi-static regime.
"""

from dataclasses import dataclass
import math

import numpy as np
from openmm import unit
from scipy.special import logsumexp

from .analysis import _bound
from .io import TableWriter, bound_string, read_table
from .variables import positive_int, scalar


@dataclass
class ReweightedEstimate:
    value: object
    standard_error: object
    effective_sample_size: float
    n_samples: int


@dataclass
class ReweightedFES:
    edges: tuple
    density: np.ndarray
    free_energy: np.ndarray
    standard_error: object
    effective_sample_size: float
    n_samples: int
    names: tuple
    periodic: tuple

    @property
    def centers(self):
        return tuple((edge[:-1]+edge[1:])/2 for edge in self.edges)

    def write(self, path):
        """Export bin centers, FES and optional errors; CV0 varies fastest."""
        metadata = {}
        for name, edge, period in zip(self.names, self.edges, self.periodic):
            metadata.update({"min_"+name: bound_string(edge[0]), "max_"+name: bound_string(edge[-1]),
                             "nbins_"+name: str(len(edge)-1), "periodic_"+name: str(period is not None).lower()})
        metadata["grid_kind"] = "histogram_bin_centers"
        fields = [*self.names, "file.free"]
        if self.standard_error is not None:
            fields.append("file.free_error")
        mesh = np.meshgrid(*self.centers, indexing="ij")
        columns = [x.ravel(order="F") for x in mesh]+[self.free_energy.ravel(order="F")]
        if self.standard_error is not None:
            columns.append(self.standard_error.ravel(order="F"))
        with TableWriter(path, fields, metadata, allow_nonfinite=True) as writer:
            for row in zip(*columns):
                writer.write(row)


class TrajectoryReweighting:
    """Reweight finite CV samples with supplied dimensionless log weights.

    ``values`` has shape (frames, CVs), or (frames,) for one CV. ``periodic``
    contains (lower, upper) bounds or None for each CV. ``blocks=0`` disables
    errors; otherwise equal contiguous blocks are deleted in turn to compute
    a jackknife standard error. The sample count must be divisible by blocks.
    Effective sample size measures weight concentration, not time correlation.
    """

    def __init__(self, values, log_weights, *, temperature=300, names=None, periodic=None):
        values = np.asarray(values, dtype=float)
        if values.ndim == 1:
            values = values[:, None]
        weights = np.asarray(log_weights, dtype=float)
        if (values.ndim != 2 or values.shape[0] == 0 or values.shape[1] == 0 or
                weights.shape != (values.shape[0],) or not np.all(np.isfinite(values)) or
                not np.all(np.isfinite(weights))):
            raise ValueError("Require finite samples (frames, CVs) and one finite log weight per frame")
        self.temperature = scalar(temperature, unit.kelvin)
        if self.temperature <= 0:
            raise ValueError("temperature must be positive")
        self.kT = self.temperature*unit.MOLAR_GAS_CONSTANT_R.value_in_unit(unit.kilojoule_per_mole/unit.kelvin)
        self.values = values.copy()
        with np.errstate(over="ignore"):
            self.log_weights = weights-weights.max()
        if not np.all(np.isfinite(self.log_weights)):
            raise ValueError("Log-weight range exceeds floating-point precision")
        self.names = tuple(f"cv{i}" for i in range(values.shape[1])) if names is None else tuple(names)
        if (len(self.names) != values.shape[1] or len(set(self.names)) != len(self.names) or
                any(not isinstance(n, str) or not n.isidentifier() for n in self.names)):
            raise ValueError("Provide a unique identifier for each CV name")
        self.periodic = tuple([None]*values.shape[1] if periodic is None else periodic)
        if len(self.periodic) != values.shape[1]:
            raise ValueError("Provide periodic bounds or None for each CV")
        for i, bounds in enumerate(self.periodic):
            if bounds is not None:
                if len(bounds) != 2 or not np.all(np.isfinite(bounds)) or bounds[1] <= bounds[0]:
                    raise ValueError("Periodic bounds must be finite and ordered")
                lo, hi = bounds
                self.values[:, i] = lo+(self.values[:, i]-lo) % (hi-lo)
        self.n_samples = len(weights)
        self.effective_sample_size = float(np.exp(2*logsumexp(self.log_weights)-logsumexp(2*self.log_weights)))

    @classmethod
    def from_colvar(cls, path, cvs, *, temperature=300, bias_columns=None, start=0, stop=None, stride=1):
        """Read aligned CVs and total-bias log weights from a PLUMED-style table.

        Automatically chooses the single *.total_bias column when present,
        otherwise the single *.bias column. Ambiguous files require explicit
        bias_columns, whose energies are summed (kJ/mol). start/stop/stride
        select rows, allowing removal of initial equilibration.
        """
        fields, metadata, rows = read_table(path)
        if start < 0 or int(start) != start or isinstance(start, bool):
            raise ValueError("start must be a nonnegative integer")
        if stop is not None and (isinstance(stop, bool) or int(stop) != stop or stop <= start):
            raise ValueError("stop must be an integer greater than start")
        stride = positive_int(stride, "stride")
        cvs = [cvs] if isinstance(cvs, str) else list(cvs)
        if bias_columns is None:
            bias_columns = [f for f in fields if f.endswith(".total_bias")]
            if not bias_columns:
                bias_columns = [f for f in fields if f.endswith(".bias")]
            if len(bias_columns) != 1:
                raise ValueError("Specify bias_columns explicitly when total bias is ambiguous")
        bias_columns = [bias_columns] if isinstance(bias_columns, str) else list(bias_columns)
        if not bias_columns or len(set(bias_columns)) != len(bias_columns):
            raise ValueError("bias_columns must be nonempty and unique")
        if any(name not in fields for name in [*cvs, *bias_columns]):
            raise ValueError("Requested column is missing from COLVAR")
        rows = rows[int(start):None if stop is None else int(stop):stride]
        temp = scalar(temperature, unit.kelvin)
        if temp <= 0:
            raise ValueError("temperature must be positive")
        kT = temp*unit.MOLAR_GAS_CONSTANT_R.value_in_unit(unit.kilojoule_per_mole/unit.kelvin)
        energies = rows[:, [fields.index(name) for name in bias_columns]]
        periodic = [(_bound(metadata["min_"+n]), _bound(metadata["max_"+n]))
                    if "min_"+n in metadata else None for n in cvs]
        result = cls(rows[:, [fields.index(n) for n in cvs]], np.sum(energies, axis=1)/kT,
                     temperature=temp, names=cvs, periodic=periodic)
        result.columns = {name: rows[:, i] for i, name in enumerate(fields)}
        result.bias_columns = tuple(bias_columns)
        return result

    def _jackknife(self, estimator, blocks):
        if blocks == 0:
            return None
        blocks = positive_int(blocks, "blocks")
        if blocks < 2 or self.n_samples % blocks or self.n_samples < 2*blocks:
            raise ValueError("Use at least two equal blocks of at least two frames; frames must be divisible by blocks")
        size = self.n_samples//blocks
        replicas = []
        for i in range(blocks):
            keep = np.ones(self.n_samples, dtype=bool)
            keep[i*size:(i+1)*size] = False
            replicas.append(estimator(keep))
        replicas = np.asarray(replicas)
        supported = np.all(np.isfinite(replicas), axis=0)
        safe = np.where(supported, replicas, 0.0)
        errors = np.sqrt((blocks-1)/blocks*np.sum((safe-safe.mean(axis=0))**2, axis=0))
        return np.where(supported, errors, np.nan)

    def mean(self, observable, *, blocks=0):
        """Weighted mean of scalar or vector observables aligned to the frames."""
        observable = np.asarray(observable, dtype=float)
        if observable.ndim < 1 or observable.shape[0] != self.n_samples or not np.all(np.isfinite(observable)):
            raise ValueError("Provide a finite observable for each selected frame")
        def estimate(keep):
            logw = self.log_weights[keep]
            weights = np.exp(logw-logsumexp(logw))
            return np.tensordot(weights, observable[keep], axes=(0, 0))
        value = estimate(slice(None))
        return ReweightedEstimate(value, self._jackknife(estimate, blocks), self.effective_sample_size, self.n_samples)

    def fes(self, edges, *, blocks=0):
        """Histogram FES with bin-volume correction and no pseudocounts.

        Pass one strictly increasing edge array per CV. Every sample must be
        inside the supplied domain. Array axes follow CV order (NumPy's
        histogramdd convention). Unobserved bins have +inf FES. Errors use a
        fixed reference bin: the minimum-FES bin of the full estimate. A bin
        absent from any jackknife replicate has NaN error.
        """
        edges = tuple(np.asarray(edge, dtype=float) for edge in edges)
        if len(edges) != self.values.shape[1]:
            raise ValueError("Provide one edge array per CV")
        indices = []
        widths = []
        for i, edge in enumerate(edges):
            if edge.ndim != 1 or len(edge) < 2 or not np.all(np.isfinite(edge)) or np.any(np.diff(edge) <= 0):
                raise ValueError("Bin edges must be finite and strictly increasing")
            period = self.periodic[i]
            if period is not None and not np.allclose([edge[0], edge[-1]], period, atol=1e-12, rtol=0):
                raise ValueError("Periodic histogram edges must span the full period")
            x = self.values[:, i]
            if np.any(x < edge[0]) or np.any(x > edge[-1]):
                raise ValueError("Samples outside histogram domain; select a wider domain")
            indices.append(np.minimum(np.searchsorted(edge, x, side="right")-1, len(edge)-2))
            widths.append(np.diff(edge))
        shape = tuple(len(w) for w in widths)
        if math.prod(shape) > 8_000_000:
            raise ValueError("Histogram exceeds the limit of 8 million bins")
        volume = np.ones(shape)
        for i, width in enumerate(widths):
            reshape = [1]*len(shape)
            reshape[i] = len(width)
            volume *= width.reshape(reshape)
        flat = np.ravel_multi_index(indices, shape)
        def log_density(keep):
            logw = self.log_weights[keep]
            sums = np.full(np.prod(shape), -np.inf)
            np.logaddexp.at(sums, flat[keep], logw)
            return sums.reshape(shape)-logsumexp(logw)-np.log(volume)
        logp = log_density(slice(None))
        raw_fes = -self.kT*logp
        reference = np.unravel_index(np.argmin(raw_fes), shape)
        fes = raw_fes-raw_fes[reference]
        def relative_fes(keep):
            raw = -self.kT*log_density(keep)
            if not np.isfinite(raw[reference]):
                return np.full(shape, np.nan)
            return raw-raw[reference]
        return ReweightedFES(edges, np.exp(logp), fes, self._jackknife(relative_fes, blocks),
                             self.effective_sample_size, self.n_samples, self.names, self.periodic)
