"""Umbrella-sampling analysis: MBAR and WHAM for harmonic windows.

Each window holds CV samples drawn under a harmonic restraint
0.5*sum_i kappa_i*(s_i-center_i)^2 (minimum image for periodic CVs, as
HarmonicRestraint and PLUMED RESTRAINT). Samples should be roughly
uncorrelated (subsample by the correlation time) and from equilibrated windows;
the estimators do not check either.
"""

from dataclasses import dataclass, field
import math

import numpy as np
from openmm import unit
from scipy.optimize import minimize
from scipy.special import logsumexp

from .io import read_table
from .reweighting import ReweightedFES
from .variables import scalar


def _kT(temperature):
    return scalar(temperature, unit.kelvin)*unit.MOLAR_GAS_CONSTANT_R.value_in_unit(
        unit.kilojoule_per_mole/unit.kelvin)


@dataclass
class UmbrellaWindow:
    """CV samples (n, d) or (n,) with the window's restraint centers and force constants (one per CV).

    Units are the CVs' (nm, radians, ...) and kJ/mol/(CV unit)^2.
    """
    values: np.ndarray
    center: np.ndarray
    kappa: np.ndarray
    label: str = ""
    times: np.ndarray = field(default=None, repr=False)

    def __post_init__(self):
        self.values = np.asarray(self.values, dtype=float)
        if self.values.ndim == 1:
            self.values = self.values[:, None]
        self.center = np.atleast_1d(np.asarray(self.center, dtype=float))
        self.kappa = np.atleast_1d(np.asarray(self.kappa, dtype=float))
        if self.values.ndim != 2 or len(self.values) == 0:
            raise ValueError("A window needs at least one sample")
        if self.center.shape != (self.values.shape[1],) or self.kappa.shape != self.center.shape:
            raise ValueError("Give one center and one kappa per CV")
        if np.any(self.kappa < 0) or not np.all(np.isfinite(self.values)):
            raise ValueError("kappa must be nonnegative and samples finite")

    @classmethod
    def from_colvar(cls, path, names, center, kappa, *, discard=0.0, start=0, stride=1):
        """Read a COLVAR file (e.g. from COLVARReporter): columns ``names`` from time ``discard`` (ps)
        and row ``start`` on, every ``stride``-th row."""
        names = [names] if isinstance(names, str) else list(names)
        fields, _, rows = read_table(path)
        data = np.asarray(rows, dtype=float)
        missing = [n for n in names if n not in fields]
        if missing:
            raise ValueError(f"{path} has no column(s) {missing}")
        keep = data[:, fields.index("time")] >= discard if "time" in fields else np.ones(len(data), bool)
        data = data[keep][start::stride]
        return cls(data[:, [fields.index(n) for n in names]], center, kappa, label=str(path),
                   times=data[:, fields.index("time")] if "time" in fields else None)

    def bias(self, values, periods):
        """Restraint energy (kJ/mol) of each sample in values (n, d)."""
        d = np.asarray(values, dtype=float)-self.center
        for i, period in enumerate(periods):
            if period is not None:
                d[:, i] -= period*np.floor(d[:, i]/period+0.5)
        return 0.5*np.sum(self.kappa*d*d, axis=1)


def mbar(reduced_potentials, counts, *, tolerance=1e-10, max_iterations=1000):
    """Dimensionless free energies f_k (f_0 = 0) of K states from pooled samples.

    reduced_potentials[k, n] is beta*u_k(x_n) for every pooled sample n, and
    counts[k] the number of samples drawn from state k. Minimises the convex
    MBAR objective (Shirts and Chodera, J. Chem. Phys. 129, 124105, 2008) by
    trust-region Newton steps with the exact Hessian.
    """
    u = np.asarray(reduced_potentials, dtype=float)
    counts = np.asarray(counts, dtype=float)
    if u.ndim != 2 or u.shape[0] != len(counts) or u.shape[1] != counts.sum():
        raise ValueError("reduced_potentials must be (K, sum(counts))")
    if np.any(counts <= 0):
        raise ValueError("Every state needs samples")
    log_counts = np.log(counts)
    if len(counts) == 1:
        return np.zeros(1)

    def terms(free):
        f = np.concatenate([[0.0], free])
        a = log_counts[:, None]+f[:, None]-u
        log_denominator = logsumexp(a, axis=0)
        return f, a, log_denominator

    def objective(free):
        f, _, log_denominator = terms(free)
        return float(np.sum(log_denominator)-np.dot(counts, f))

    def gradient(free):
        _, a, log_denominator = terms(free)
        p = np.exp(a-log_denominator)
        return (p.sum(axis=1)-counts)[1:]

    def hessian(free):
        _, a, log_denominator = terms(free)
        p = np.exp(a-log_denominator)
        h = np.diag(p.sum(axis=1))-p@p.T
        return h[1:, 1:]

    # Start from the mean reduced potential differences (a reasonable scale), then Newton.
    start = (u.mean(axis=1)-u[0].mean())[1:]
    result = minimize(objective, start, jac=gradient, hess=hessian, method="trust-exact",
                      options=dict(gtol=tolerance*counts.sum(), maxiter=max_iterations))
    if not np.all(np.isfinite(result.x)) or np.max(np.abs(gradient(result.x))) > 1e-6*counts.sum():
        raise RuntimeError(f"MBAR did not converge: {result.message}")
    return np.concatenate([[0.0], result.x])


def mbar_log_weights(reduced_potentials, counts, free_energies, target=None):
    """Log weights of the pooled samples in a target state (default: unbiased, reduced potential 0)."""
    u = np.asarray(reduced_potentials, dtype=float)
    log_denominator = logsumexp(np.log(np.asarray(counts, float))[:, None]+np.asarray(free_energies)[:, None]-u,
                                axis=0)
    target = 0.0 if target is None else np.asarray(target, dtype=float)
    return -target-log_denominator


def wham(histograms, bias_energies, counts, kT, *, tolerance=1e-12, max_iterations=100000):
    """Binned WHAM: unbiased bin probabilities and dimensionless window free energies.

    histograms[k, b] are sample counts per bin, bias_energies[k, b] the bias of
    window k at bin b's center (kJ/mol), counts[k] the window sizes.
    """
    h = np.asarray(histograms, dtype=float)
    w = np.asarray(bias_energies, dtype=float)/kT
    counts = np.asarray(counts, dtype=float)
    total = h.sum(axis=0)
    occupied = total > 0
    log_total = np.full(total.shape, -np.inf)
    log_total[occupied] = np.log(total[occupied])
    f = np.zeros(len(counts))
    for _ in range(max_iterations):
        log_p = log_total-logsumexp(np.log(counts)[:, None]+f[:, None]-w, axis=0)
        log_p -= logsumexp(log_p[occupied])
        new = -logsumexp(log_p[None, occupied]-w[:, occupied], axis=1)
        new -= new[0]
        if np.max(np.abs(new-f)) < tolerance:
            f = new
            break
        f = new
    else:
        raise RuntimeError("WHAM did not converge")
    return np.exp(log_p), f


class UmbrellaAnalysis:
    """Free energies from harmonic umbrella windows with MBAR (binless) or WHAM (binned).

    ``variables`` are plumm Variables (or names) in the windows' CV order; their
    periodicity sets the minimum image of each restraint. ``temperature`` in K.
    """

    def __init__(self, windows, variables, temperature=300):
        self.windows = list(windows)
        if not self.windows:
            raise ValueError("No windows")
        self.variables = tuple(variables)
        d = len(self.variables)
        if any(w.values.shape[1] != d for w in self.windows):
            raise ValueError("Every window needs one column per variable")
        self.periods = [v.maximum-v.minimum if getattr(v, "periodic", False) else None for v in self.variables]
        self.names = tuple(getattr(v, "name", str(v)) for v in self.variables)
        self.kT = _kT(temperature)

    def _pooled(self, windows):
        samples = np.concatenate([w.values for w in windows])
        counts = np.array([len(w.values) for w in windows])
        reduced = np.array([w.bias(samples, self.periods) for w in windows])/self.kT
        return samples, counts, reduced

    def window_free_energies(self, method="mbar", edges=None):
        """Free energies of the biased windows relative to the first, in kJ/mol."""
        if method == "mbar":
            _, counts, reduced = self._pooled(self.windows)
            return self.kT*mbar(reduced, counts)
        return self.kT*self._wham(self.windows, self._edges(edges))[1]

    def _edges(self, edges):
        if edges is None:
            raise ValueError("Give bin edges (one array per variable)")
        if len(self.variables) == 1 and np.ndim(edges[0]) == 0:
            edges = [edges]  # A single edge array for one CV.
        edges = [np.asarray(e, dtype=float) for e in edges]
        if len(edges) != len(self.variables) or any(e.ndim != 1 or len(e) < 2 or np.any(np.diff(e) <= 0)
                                                    for e in edges):
            raise ValueError("Bin edges must be increasing, one array per variable")
        return edges

    def _wham(self, windows, edges):
        centers = np.meshgrid(*[(e[:-1]+e[1:])/2 for e in edges], indexing="ij")
        points = np.stack([c.ravel() for c in centers], axis=1)
        histograms = np.array([np.histogramdd(w.values, bins=edges)[0].ravel() for w in windows])
        bias = np.array([w.bias(points, self.periods) for w in windows])
        # WHAM's window sizes are the samples inside the binned range, not all samples.
        inside = histograms.sum(axis=1)
        if np.any(inside == 0):
            raise ValueError("Every window needs samples inside the bin range for WHAM")
        probability, f = wham(histograms, bias, inside, self.kT)
        return probability.reshape(centers[0].shape), f

    def _profile(self, windows, edges, method):
        if method == "wham":
            probability = self._wham(windows, edges)[0]
        else:
            samples, counts, reduced = self._pooled(windows)
            log_w = mbar_log_weights(reduced, counts, mbar(reduced, counts))
            probability = np.histogramdd(samples, bins=edges, weights=np.exp(log_w-log_w.max()))[0]
        probability = probability/probability.sum()
        with np.errstate(divide="ignore"):
            free = -self.kT*np.log(probability)
        return probability, free-np.min(free[np.isfinite(free)])

    def fes(self, edges, *, method="mbar", bootstrap=0, blocks=10, seed=1234):
        """Unbiased free energy on histogram bins (minimum zero; empty bins are inf).

        bootstrap > 0 resamples ``blocks`` contiguous blocks per window with
        replacement and reports the standard deviation of each bin's free
        energy over the resamples (shifted, like the estimate, to a zero minimum).
        """
        if method not in {"mbar", "wham"}:
            raise ValueError("method must be 'mbar' or 'wham'")
        edges = self._edges(edges)
        density, free = self._profile(self.windows, edges, method)
        error = None
        if bootstrap:
            rng = np.random.default_rng(seed)
            samples = []
            for _ in range(int(bootstrap)):
                resampled = []
                for w in self.windows:
                    parts = np.array_split(np.arange(len(w.values)), min(blocks, len(w.values)))
                    chosen = np.concatenate([parts[i] for i in rng.integers(len(parts), size=len(parts))])
                    resampled.append(UmbrellaWindow(w.values[chosen], w.center, w.kappa))
                samples.append(self._profile(resampled, edges, method)[1])
            samples = np.array(samples)
            with np.errstate(invalid="ignore"):
                error = np.where(np.all(np.isfinite(samples), axis=0), np.std(samples, axis=0, ddof=1), np.inf)
        n = sum(len(w.values) for w in self.windows)
        return ReweightedFES(edges=tuple(edges), density=density, free_energy=free, standard_error=error,
                             effective_sample_size=float(n), n_samples=n, names=self.names,
                             periodic=tuple(self.periods))

    def delta_f(self, region_a, region_b, *, method="mbar"):
        """F_B - F_A (kJ/mol) for two boxes of [lower, upper) per CV, from MBAR sample weights."""
        if method != "mbar":
            raise ValueError("delta_f uses MBAR sample weights")
        samples, counts, reduced = self._pooled(self.windows)
        log_w = mbar_log_weights(reduced, counts, mbar(reduced, counts))
        inside = lambda box: np.all([(samples[:, i] >= lo) & (samples[:, i] < hi)
                                     for i, (lo, hi) in enumerate(box)], axis=0)
        a, b = inside(region_a), inside(region_b)
        if not a.any() or not b.any():
            raise ValueError("Both regions need samples")
        return float(-self.kT*(logsumexp(log_w[b])-logsumexp(log_w[a])))
