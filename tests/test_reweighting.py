import math

import numpy as np
import pytest

from plumm import TrajectoryReweighting
from plumm.cli import main
from plumm.io import TableWriter, read_table


def test_reweighting_exact_discrete_distribution_and_large_offsets():
    samples = np.repeat([-1., 0., 1.], [10, 80, 10])
    logw = np.where(samples == 0, 0., np.log(4))
    trajectory = TrajectoryReweighting(samples, logw+1e6)
    fes = trajectory.fes([[-1.5, -.5, .5, 1.5]])
    np.testing.assert_allclose(fes.density, [.25, .5, .25], atol=1e-11)
    np.testing.assert_allclose(fes.free_energy, trajectory.kT*np.array([np.log(2), 0, np.log(2)]), atol=1e-10)
    assert trajectory.mean(samples**2).value == pytest.approx(.5)
    assert trajectory.effective_sample_size == pytest.approx(160**2/400)
    # A very unlikely bin retains a finite FES even if density underflows.
    rare = TrajectoryReweighting([0, 1], [0, -1000])
    result = rare.fes([[-.5, .5, 1.5]])
    assert result.free_energy[1] == pytest.approx(1000*rare.kT)


def test_nonuniform_bins_and_empty_bin_errors():
    t = TrajectoryReweighting([.5, 2, .5, 2, .5, 2, .5, 2], np.zeros(8))
    fes = t.fes([[0, 1, 3, 4]], blocks=2)
    np.testing.assert_allclose(fes.density, [.5, .25, 0])
    assert fes.free_energy[1] == pytest.approx(t.kT*np.log(2))
    assert np.isinf(fes.free_energy[2])
    np.testing.assert_array_equal(fes.standard_error[:2], 0)
    assert np.isnan(fes.standard_error[2])
    sparse = TrajectoryReweighting([0, 0, 1, 1], np.zeros(4)).fes([[-.5, .5, 1.5]], blocks=2)
    assert np.all(np.isnan(sparse.standard_error))


def test_weighted_observable_jackknife():
    x = np.arange(12.)
    logw = x*.1
    observable = np.stack([x, x**2], axis=1)
    t = TrajectoryReweighting(x, logw)
    result = t.mean(observable, blocks=3)
    weights = np.exp(logw)
    expected = np.average(observable, weights=weights, axis=0)
    replicas = []
    for block in range(3):
        keep = np.ones(12, dtype=bool)
        keep[block*4:(block+1)*4] = False
        replicas.append(np.average(observable[keep], weights=weights[keep], axis=0))
    replicas = np.asarray(replicas)
    error = np.sqrt(2/3*np.sum((replicas-replicas.mean(axis=0))**2, axis=0))
    np.testing.assert_allclose(result.value, expected)
    np.testing.assert_allclose(result.standard_error, error)


def test_periodic_two_dimensional_export(tmp_path):
    t = TrajectoryReweighting([[math.pi, .25], [-math.pi, 1.25], [0, .25], [2*math.pi, 1.25]],
                              [0, 0, 0, 0], names=["phi", "r"], periodic=[(-math.pi, math.pi), None])
    result = t.fes([[-math.pi, 0, math.pi], [0, 1, 2]])
    np.testing.assert_allclose(result.density, 1/(2*math.pi*2))
    result.write(tmp_path/"FES")
    names, metadata, rows = read_table(tmp_path/"FES")
    assert names == ["phi", "r", "file.free"]
    assert metadata["periodic_phi"] == "true"
    np.testing.assert_allclose(rows[:, :2], [[-math.pi/2, .5], [math.pi/2, .5],
                                           [-math.pi/2, 1.5], [math.pi/2, 1.5]])


def test_colvar_total_bias_selection_and_cli(tmp_path):
    path = tmp_path/"COLVAR"
    with TableWriter(path, ["time", "r", "opes.bias", "opes.extra_bias", "opes.total_bias", "opes.rct"], {}) as writer:
        for i in range(12):
            writer.write([i, .2+.01*i, i*.1, i*.2, i*.3, -100+i])
    t = TrajectoryReweighting.from_colvar(path, ["r"], start=2, stride=2)
    np.testing.assert_allclose(t.log_weights, (.3*np.arange(2, 12, 2)-3)/t.kT)
    components = TrajectoryReweighting.from_colvar(path, ["r"], start=2, stride=2,
                                                   bias_columns=["opes.bias", "opes.extra_bias"])
    np.testing.assert_allclose(t.log_weights, components.log_weights)
    main(["reweight", "--colvar", str(path), "--cvs", "r", "--grid-min", "0", "--grid-max", "1",
          "--bins", "5", "--blocks", "3", "--output", str(tmp_path/"analysis")])
    assert (tmp_path/"analysis"/"summary.json").exists()
    assert read_table(tmp_path/"analysis"/"FES")[0][-1] == "file.free_error"


def test_analysis_validation_and_ambiguous_bias(tmp_path):
    for values, logw in (([], []), ([1, 2], [0]), ([np.nan], [0]), ([1], [np.inf])):
        with pytest.raises(ValueError):
            TrajectoryReweighting(values, logw)
    t = TrajectoryReweighting(np.arange(6), np.zeros(6))
    for blocks in (1, 4, -1):
        with pytest.raises(ValueError):
            t.mean(t.values, blocks=blocks)
    with pytest.raises(ValueError, match="outside"):
        t.fes([[0, 2]])
    with pytest.raises(ValueError):
        t.fes([[0, 2, 1]])
    with pytest.raises(ValueError, match="range"):
        TrajectoryReweighting([0, 1], [1e308, -1e308])
    with pytest.raises(ValueError, match="million"):
        TrajectoryReweighting(np.zeros((4, 2)), np.zeros(4)).fes([np.arange(3001), np.arange(3001)])
    with TableWriter(tmp_path/"COLVAR", ["r", "a.bias", "b.bias"], {}) as writer:
        writer.write([1, 2, 3])
    with pytest.raises(ValueError, match="ambiguous"):
        TrajectoryReweighting.from_colvar(tmp_path/"COLVAR", ["r"])
    t = TrajectoryReweighting.from_colvar(tmp_path/"COLVAR", ["r"], bias_columns=["a.bias", "b.bias"])
    assert t.n_samples == 1
