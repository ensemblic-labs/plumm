"""EXPLORE-specific statistical conventions, beyond shared force/restart tests."""

import math

import numpy as np
import pytest

from plumm import OPESExplore
from plumm.cli import main
from plumm.io import read_table
from conftest import make_simulation, require_native
from test_biases import pair
from test_opes import distance, setup


def test_explore_defaults_and_validation():
    require_native()
    bias = OPESExplore(pair(), [distance()], barrier=20)
    gamma = 20/bias.kT
    assert bias.prefactor == pytest.approx(gamma-1)
    assert bias.epsilon == pytest.approx(math.exp(-20/((gamma-1)*bias.kT)))
    assert bias.kernel_cutoff == pytest.approx(math.sqrt(40/bias.kT))
    assert bias.sigma0[0] == pytest.approx(.05*math.sqrt(gamma))
    assert bias.estimator.normalization == 1
    assert bias.estimator.sum_weights == pytest.approx(math.exp(-20/bias.kT))
    assert bias.grid.min() == pytest.approx(-20)
    for gamma in (float("inf"), float("nan"), 1, 0):
        system = pair()
        with pytest.raises(ValueError):
            OPESExplore(system, [distance()], bias_factor=gamma)
        assert system.getNumForces() == 0
    system = pair()
    with pytest.raises(ValueError, match="underflow"):
        OPESExplore(system, [distance()], barrier=2000)
    assert system.getNumForces() == 0


def test_explore_kde_independent_of_reweighting_statistics():
    biases = []
    # Same CV path, deliberately different bias energies: only diagnostics
    # should change. EXPLORE bandwidths and KDE do not use reweighting factors.
    for energy in (-20, 4):
        system = pair(mass=0)
        bias = OPESExplore(system, [distance()], backend="host", barrier=20, compression_threshold=0)
        sim = make_simulation(system, [[0, 0, 0], [.3, 0, 0]])
        for i, x in enumerate((.25, .3, .4, .45)):
            bias._deposit([x], energy, sim.context)
            counter = i+2
            sigma = .05*math.sqrt(bias.bias_factor)*(counter*3/4)**(-1/5)
            assert bias.estimator.sigma_vals[0] == pytest.approx(sigma)
            assert bias.estimator.normalization == counter
            assert bias.estimator.kernels[-1][-2] == pytest.approx(bias.sigma0[0]/sigma)
        biases.append(bias)
    a, b = biases
    assert a.neff != b.neff
    assert a.rct != b.rct
    assert a.estimator.sum_weights != b.estimator.sum_weights
    np.testing.assert_array_equal(a.estimator.kernels, b.estimator.kernels)
    np.testing.assert_array_equal(a.grid, b.grid)
    assert a.estimator.Zed == b.estimator.Zed


def test_explore_floor_and_fes_scaling():
    system = pair(mass=0)
    # Floor applies after sqrt(gamma), so it can exceed the input SIGMA.
    bias = OPESExplore(system, [distance()], backend="host", barrier=20, bias_factor=4,
                       sigma_min=[.08], basins=[[(.1, .3)], [(.3, .5)]])
    sim = make_simulation(system, [[0, 0, 0], [.3, 0, 0]])
    for _ in range(25):
        bias._deposit([.3], float(bias.evaluate([.3])[0]), sim.context)
    assert bias.estimator.sigma_vals == pytest.approx([.08])
    p = bias._probability_sum/bias.estimator.normalization
    with np.errstate(divide="ignore"):
        np.testing.assert_allclose(bias.free_energy(), -4*bias.kT*np.log(p))
    np.testing.assert_allclose(bias.free_energy(regularized=True), -4/3*bias.grid)
    mass = [np.sum(p[mask]**4) for mask in bias._basin_masks]
    assert bias.delta_f() == pytest.approx(-bias.kT*math.log(mass[1]/mass[0]))


def test_explore_rejects_metad_checkpoint(tmp_path):
    require_native()
    sim, bias = setup()
    bias.step(sim, 10)
    bias.save_checkpoint(sim, tmp_path/"metad.zip")
    bias.close()
    del sim, bias
    sim, bias = setup(bias_class=OPESExplore)
    with pytest.raises(ValueError, match="configuration"):
        bias.load_checkpoint(sim, tmp_path/"metad.zip")


def test_explore_cli_and_restart(tmp_path):
    require_native()
    args = ["run", "--method", "opes-explore", "--platform", "Reference",
            "--steps", "20", "--pace", "10", "--report-interval", "10", "--output", str(tmp_path)]
    main(args)
    _, metadata, rows = read_table(tmp_path/"KERNELS")
    assert metadata["action"] == "OPES_METAD_EXPLORE_kernels"
    assert rows.shape[0] == 2
    main(args+["--resume", str(tmp_path/"restart.zip")])
    assert read_table(tmp_path/"KERNELS")[2].shape[0] == 4
    assert (tmp_path/"FES.40").exists()
