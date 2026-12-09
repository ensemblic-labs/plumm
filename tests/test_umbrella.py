"""MBAR/WHAM umbrella analysis against exact answers on exactly sampled windows."""

import math
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.special import logsumexp

from plumm.io import TableWriter
from plumm.umbrella import UmbrellaAnalysis, UmbrellaWindow, mbar, mbar_log_weights, _kT

KT = _kT(300)


def double_well():
    return (lambda x: 5*(x**2-1)**2), SimpleNamespace(name="x", periodic=False, minimum=-2.0, maximum=2.0)


def cosine():
    return (lambda x: 6*np.cos(x)+2*np.cos(2*x)), SimpleNamespace(name="phi", periodic=True, minimum=-math.pi,
                                                                    maximum=math.pi)


def make_windows(potential, variable, centers, kappa, n, seed=7):
    """Independent samples of each window's biased distribution by inverse transform on a fine grid."""
    rng = np.random.default_rng(seed)
    grid = np.linspace(variable.minimum, variable.maximum, 50_001)
    period = variable.maximum-variable.minimum if variable.periodic else None
    windows = []
    for center in centers:
        window = UmbrellaWindow(np.zeros(1), center, kappa)
        log_p = -(potential(grid)+window.bias(grid[:, None], [period]))/KT
        p = np.exp(log_p-log_p.max())
        cdf = np.concatenate([[0], np.cumsum((p[1:]+p[:-1])/2)])
        samples = np.interp(rng.random(n)*cdf[-1], cdf, grid)
        windows.append(UmbrellaWindow(samples, center, kappa))
    return windows, grid


def exact_window_free_energies(potential, variable, windows, grid):
    period = variable.maximum-variable.minimum if variable.periodic else None
    dx = grid[1]-grid[0]
    f = np.array([-logsumexp(-(potential(grid)+w.bias(grid[:, None], [period]))/KT)-math.log(dx) for w in windows])
    return f-f[0]


def exact_profile(potential, edges):
    free = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        x = np.linspace(lo, hi, 2001)
        free.append(-KT*logsumexp(-potential(x)/KT))
    free = np.array(free)
    return free-free.min()


@pytest.mark.parametrize("system", [double_well, cosine])
def test_mbar_recovers_exact_free_energies(system):
    potential, variable = system()
    if variable.periodic:
        centers, kappa = np.linspace(-math.pi, math.pi, 12, endpoint=False), 40.0
    else:
        centers, kappa = np.linspace(-1.6, 1.6, 17), 200.0
    windows, grid = make_windows(potential, variable, centers, kappa, 4000)
    analysis = UmbrellaAnalysis(windows, [variable])
    exact = exact_window_free_energies(potential, variable, windows, grid)
    f = analysis.window_free_energies()/KT
    # Statistical error: over 8 seeds the mean error is <= 0.012 kT and the spread up to 0.09 kT.
    assert np.max(np.abs(f-exact)) < 0.3
    edges = np.linspace(-1.5, 1.5, 31) if not variable.periodic else np.linspace(-math.pi, math.pi, 37)
    expected = exact_profile(potential, edges)
    for method in ("mbar", "wham"):
        result = analysis.fes(edges, method=method)
        difference = result.free_energy-expected
        difference -= difference.mean()
        assert np.sqrt(np.mean(difference**2)) < 0.25 and np.max(np.abs(difference)) < 0.6, method
    mbar_profile = analysis.fes(edges).free_energy
    wham_profile = analysis.fes(edges, method="wham").free_energy
    # WHAM evaluates each bias at bin centers, which costs accuracy in steep, sparsely sampled edge bins.
    assert np.max(np.abs(mbar_profile-wham_profile)) < 0.3


def test_single_window_reduces_to_exact_reweighting():
    potential, variable = double_well()
    windows, _ = make_windows(potential, variable, [0.4], 30.0, 2000)
    analysis = UmbrellaAnalysis(windows, [variable])
    edges = np.linspace(-1.5, 1.5, 16)
    w = windows[0]
    weights = np.exp(w.bias(w.values, [None])/KT)
    histogram = np.histogram(w.values[:, 0], bins=edges, weights=weights)[0]
    with np.errstate(divide="ignore"):
        expected = -KT*np.log(histogram/histogram.sum())
    expected -= expected[np.isfinite(expected)].min()
    np.testing.assert_allclose(analysis.fes(edges).free_energy, expected, rtol=1e-12, atol=1e-12)


def test_delta_f_and_bootstrap_errors():
    potential, variable = double_well()
    windows, grid = make_windows(potential, variable, np.linspace(-1.6, 1.6, 17), 200.0, 3000)
    analysis = UmbrellaAnalysis(windows, [variable])
    x = np.linspace(-2, 2, 40001)
    exact = -KT*(logsumexp(-potential(x[x >= .5])/KT)-logsumexp(-potential(x[(x >= -.5) & (x < .5)])/KT))
    assert analysis.delta_f([(-.5, .5)], [(.5, 2)]) == pytest.approx(exact, abs=0.3)
    result = analysis.fes(np.linspace(-1.5, 1.5, 16), bootstrap=20, blocks=10)
    assert np.all(result.standard_error[np.isfinite(result.free_energy)] < 0.5)
    assert np.count_nonzero(result.standard_error > 0) > 10


def test_windows_from_colvar_and_validation(tmp_path):
    with TableWriter(tmp_path/"COLVAR", ["time", "phi", "restraint.bias"], {}) as writer:
        for i in range(10):
            writer.write([i*0.5, -3.1+0.01*i, 0.0])
    window = UmbrellaWindow.from_colvar(tmp_path/"COLVAR", "phi", 3.1, 10, discard=1.0, stride=2)
    np.testing.assert_allclose(window.values[:, 0], [-3.08, -3.06, -3.04, -3.02])
    # Minimum image: -3.08 is 2*pi-6.18 = 0.1032 rad from 3.1.
    assert window.bias(window.values[:1], [2*math.pi])[0] == pytest.approx(0.5*10*(2*math.pi-6.18)**2)
    with pytest.raises(ValueError, match="no column"):
        UmbrellaWindow.from_colvar(tmp_path/"COLVAR", "psi", 0, 1)
    with pytest.raises(ValueError, match="one center"):
        UmbrellaWindow(np.zeros((3, 2)), [0], [1])


def test_mbar_matches_pymbar():
    pymbar = pytest.importorskip("pymbar")
    potential, variable = double_well()
    windows, _ = make_windows(potential, variable, np.linspace(-1.6, 1.6, 9), 120.0, 500)
    analysis = UmbrellaAnalysis(windows, [variable])
    samples, counts, reduced = analysis._pooled(windows)
    reference = pymbar.MBAR(reduced, counts, solver_protocol="robust").f_k
    np.testing.assert_allclose(mbar(reduced, counts), reference-reference[0], atol=1e-6)
    np.testing.assert_allclose(np.exp(mbar_log_weights(reduced, counts, mbar(reduced, counts))).sum(),
                               np.exp(mbar_log_weights(reduced, counts, reference-reference[0])).sum(), rtol=1e-6)


def test_cli_umbrella(tmp_path):
    import json
    from plumm.cli import main
    potential, variable = cosine()
    windows, _ = make_windows(potential, variable, np.linspace(-math.pi, math.pi, 12, endpoint=False), 40.0, 400)
    arguments = []
    for i, w in enumerate(windows):
        with TableWriter(tmp_path/f"COLVAR{i}", ["time", "phi", "restraint.bias"], {}) as writer:
            for j, x in enumerate(w.values[:, 0]):
                writer.write([j*.1, x, 0.0])
        arguments += ["--window", str(tmp_path/f"COLVAR{i}"), str(w.center[0]), "40"]
    main(["umbrella", "--cvs", "phi", "--grid-min", str(-math.pi), "--grid-max", str(math.pi), "--bins", "24",
          "--period", str(2*math.pi), "--bootstrap", "5", "--output", str(tmp_path/"out")]+arguments)
    summary = json.loads((tmp_path/"out"/"summary.json").read_text())
    expected = UmbrellaAnalysis(windows, [variable]).window_free_energies()
    # The COLVAR files hold the samples at %f precision.
    np.testing.assert_allclose(summary["window_free_energies"], expected, atol=1e-3)
    with pytest.raises(SystemExit):
        main(["umbrella", "--cvs", "phi", "--output", str(tmp_path/"x")])
