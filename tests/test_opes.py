import math
import shutil

import cvpack
import numpy as np
import openmm as mm
from openmm import unit
import pytest

from plumm import OPES, OPESExplore, Variable
from plumm.io import read_table
from plumm.runtime import simulation_factory
from plumm.systems import oscillator
from conftest import make_simulation, require_native
from test_biases import pair, state


def distance():
    return Variable(cvpack.Distance(0, 1, name="r"), .05, 0, 1, 1001)


def setup(output=None, platform="Reference", bias_class=OPES, **kwargs):
    _, system, positions, variables = oscillator()
    bias = bias_class(system, variables, pace=10, report_interval=7, output_dir=output, **kwargs)
    return make_simulation(system, positions, platform, langevin=True), bias


def test_opes_default_conventions_and_validation():
    require_native()
    opes = OPES(pair(), [distance()], barrier=40)
    assert opes.bias_factor == pytest.approx(40/opes.kT)
    assert opes.grid.min() == pytest.approx(-40)
    assert opes.estimator.sum_weights == pytest.approx(math.exp(-40/opes.kT))
    for options in ({"barrier": 0}, {"bias_factor": 1}, {"epsilon": 0}, {"epsilon": float("nan")},
                    {"compression_threshold": -1}, {"sigma_min": [.1]}):
        system = pair()
        with pytest.raises(ValueError):
            OPES(system, [distance()], **options)
        assert system.getNumForces() == 0


@pytest.mark.parametrize("bias_class", [OPES, OPESExplore])
def test_opes_force_and_offset(platform_name, bias_class):
    system = pair()
    opes = bias_class(system, [distance()], barrier=20, adaptive_sigma=False, backend="host")
    sim = make_simulation(system, [[0, 0, 0], [.32, 0, 0]], platform_name)
    assert state(sim, opes)[0] == pytest.approx(-20, abs=1e-8)
    opes._deposit([.3], -20, sim.context)
    for r in [.32, .36, .42]:
        sim.context.setPositions([[0, 0, 0], [r, 0, 0]])
        energy, forces = state(sim, opes)
        expected, gradient = opes.evaluate([r])
        assert energy == pytest.approx(float(expected), abs=2e-5)
        assert forces[1, 0] == pytest.approx(-gradient[0], abs=.003)
        eps = 1e-5
        energies = []
        for r2 in (r-eps, r+eps):
            sim.context.setPositions([[0, 0, 0], [r2, 0, 0]])
            energies.append(state(sim, opes)[0])
        assert forces[1, 0] == pytest.approx(-(energies[1]-energies[0])/(2*eps), abs=.001)


@pytest.mark.parametrize("bias_class", [OPES, OPESExplore])
def test_opes_schedule_and_outputs(tmp_path, platform_name, bias_class):
    require_native()
    system = pair(mass=0)
    with bias_class(system, [distance()], pace=4, report_interval=3, output_dir=tmp_path,
              adaptive_sigma=False, basins=[[(.1, .2)], [(.6, .7)]]) as bias:
        sim = make_simulation(system, [[0, 0, 0], [.3, 0, 0]], platform_name)
        for n in [1, 2, 2, 3, 4]:
            bias.step(sim, n)
        fields, constants, kernels = read_table(tmp_path/"KERNELS")
        assert fields == ["time", "r", "sigma_r", "height", "logweight"]
        assert constants["action"] == bias_class._algorithm+"_kernels"
        np.testing.assert_allclose(kernels[:, 0], [.004, .008, .012])
        assert kernels[0, -1] == pytest.approx(-40/bias.kT, abs=1e-7)
        assert bias.deposition_count == 3
        assert bias.kernel_count == 1
        _, _, rows = read_table(tmp_path/"COLVAR")
        np.testing.assert_allclose(rows[:, 0], [0, .003, .006, .009, .012])
        assert rows[0, 2] == pytest.approx(-40)
        assert rows[-1, -1] == 1
        assert not (tmp_path/"HILLS").exists()
        assert np.isnan(read_table(tmp_path/"DeltaF")[2][0, 1])


@pytest.mark.parametrize("bias_class", [OPES, OPESExplore])
def test_incremental_grid_normalisation_and_cache(bias_class):
    system = pair(mass=0)
    bias = bias_class(system, [distance()], barrier=15, compression_threshold=.4, backend="host")
    sim = make_simulation(system, [[0, 0, 0], [.3, 0, 0]])
    rng = np.random.default_rng(1234)
    incremental_updates = 0
    for i in range(250):
        x = .5+.3*np.sin(i*.37)+rng.normal(0, .025)
        energy = float(bias.evaluate([x])[0])
        bias._deposit([x], energy, sim.context)
        incremental_updates += bias._probability_updates > 0
        e = bias.estimator
        expected_z = sum(e._evaluateKernel(k, c) for c in e._np_centers for k in e.kernels)/e.normalization/len(e.kernels)
        assert e.Zed == pytest.approx(expected_z, rel=2e-12)
        if i % 17 == 0:
            cached_grid = bias.grid.copy()
            bias._rebuild_grid()  # full reference rebuild
            np.testing.assert_allclose(cached_grid, bias.grid, atol=2e-8)
            bias._rebuild_grid(incremental=True)  # repeated revision must not double-add
            np.testing.assert_allclose(cached_grid, bias.grid, atol=2e-8)
    assert incremental_updates > 100
    assert bias.kernel_count < bias.deposition_count


@pytest.mark.parametrize("bias_class", [OPES, OPESExplore])
def test_opes_periodic_merging(platform_name, bias_class):
    system = mm.System()
    for _ in range(4):
        system.addParticle(0)
    variable = Variable(cvpack.Torsion(0, 1, 2, 3, name="phi"), .2, -math.pi, math.pi, 513)
    bias = bias_class(system, [variable], barrier=15, adaptive_sigma=False, backend="host")
    sim = make_simulation(system, [[0, 1, 0], [0, 0, 0], [1, 0, 0], [1, -1, .01]], platform_name)
    for x in [math.pi-.02, -math.pi+.02]:
        bias._deposit([x], float(bias.evaluate([x])[0]), sim.context)
    assert bias.kernel_count == 1
    assert abs(bias.estimator.kernels[0][0]) > 3
    assert bias.grid[0] == bias.grid[-1]
    left, _ = bias.evaluate([-math.pi+1e-8])
    right, _ = bias.evaluate([math.pi-1e-8])
    assert float(left) == pytest.approx(float(right), abs=1e-6)


@pytest.mark.parametrize("bias_class", [OPES, OPESExplore])
def test_opes_stochastic_checkpoint(tmp_path, platform_name, bias_class):
    require_native()
    sim, bias = setup(tmp_path/"original", platform_name, bias_class=bias_class)
    bias.step(sim, 53)
    bias.save_checkpoint(sim, tmp_path/"restart.zip")
    shutil.copytree(tmp_path/"original", tmp_path/"resumed")
    bias.step(sim, 47)
    expected_grid = bias.grid.copy()
    expected_kernels = np.array(bias.estimator.kernels)
    expected = sim.context.getState(positions=True).getPositions(asNumpy=True).value_in_unit(unit.nanometer)
    bias.close()
    del sim, bias
    sim, bias = setup(tmp_path/"resumed", platform_name, bias_class=bias_class)
    bias.load_checkpoint(sim, tmp_path/"restart.zip")
    assert bias.deposition_count == 5
    bias.step(sim, 47)
    actual = sim.context.getState(positions=True).getPositions(asNumpy=True).value_in_unit(unit.nanometer)
    np.testing.assert_allclose(actual, expected, atol=1e-10, rtol=0)
    np.testing.assert_allclose(bias.grid, expected_grid, atol=1e-8, rtol=0)
    np.testing.assert_allclose(bias.estimator.kernels, expected_kernels, atol=1e-8, rtol=0)
    assert bias.deposition_count == 10
    bias.close()
    for name in ("KERNELS", "COLVAR"):
        np.testing.assert_allclose(read_table(tmp_path/"original"/name)[2],
                                   read_table(tmp_path/"resumed"/name)[2], atol=1e-8, rtol=0)


def test_opes_checkpoint_rejects_parameter_changes(tmp_path):
    require_native()
    sim, bias = setup(tmp_path/"logs")
    bias.step(sim, 10)
    bias.save_checkpoint(sim, tmp_path/"restart.zip")
    bias.close()
    sim2, bias2 = setup(tmp_path/"logs", barrier=30)
    with pytest.raises(ValueError, match="configuration"):
        bias2.load_checkpoint(sim2, tmp_path/"restart.zip")


@pytest.mark.parametrize("bias_class", [OPES, OPESExplore])
def test_opes_initial_checkpoint_without_outputs(tmp_path, bias_class):
    require_native()
    sim, bias = setup(bias_class=bias_class)
    bias.step(sim, 0)
    bias.save_checkpoint(sim, tmp_path/"initial.zip")
    bias.step(sim, 20)
    expected_grid = bias.grid.copy()
    expected_kernels = np.array(bias.estimator.kernels)
    del sim, bias
    sim2, bias2 = setup(bias_class=bias_class)
    bias2.load_checkpoint(sim2, tmp_path/"initial.zip")
    bias2.step(sim2, 20)
    np.testing.assert_array_equal(bias2.grid, expected_grid)
    np.testing.assert_array_equal(bias2.estimator.kernels, expected_kernels)


@pytest.mark.parametrize("bias_class", [OPES, OPESExplore])
def test_opes_three_dimensional_grid(platform_name, bias_class):
    system = mm.System()
    for _ in range(6):
        system.addParticle(0)
    variables = [Variable(cvpack.Distance(i, i+1, name=f"r{i}"), .1, 0, 1, 51)
                 for i in (0, 2, 4)]
    bias = bias_class(system, variables, barrier=15, adaptive_sigma=False, backend="host")
    positions = [[0, 0, 0], [.32, 0, 0], [0, 1, 0], [.44, 1, 0], [0, 2, 0], [.56, 2, 0]]
    sim = make_simulation(system, positions, platform_name)
    bias._deposit([.3, .4, .5], -15, sim.context)
    energy, forces = state(sim, bias)
    expected, gradient = bias.evaluate([.32, .44, .56])
    assert energy == pytest.approx(float(expected), abs=1e-8)
    np.testing.assert_allclose(forces[[1, 3, 5], 0], -gradient, atol=.01)
    # Native spline Cartesian derivatives must be internally consistent too.
    eps = 1e-5
    for particle in (1, 3, 5):
        energies = []
        for sign in (-1, 1):
            shifted = np.array(positions)
            shifted[particle, 0] += sign*eps
            sim.context.setPositions(shifted)
            energies.append(state(sim, bias)[0])
        assert forces[particle, 0] == pytest.approx(-(energies[1]-energies[0])/(2*eps), abs=1e-5)


@pytest.mark.parametrize("bias_class", [OPES, OPESExplore])
def test_opes_fes_and_sigma_floor(tmp_path, bias_class):
    system = pair(mass=0)
    bias = bias_class(system, [distance()], barrier=15, sigma_min=[.04], backend="host")
    sim = make_simulation(system, [[0, 0, 0], [.3, 0, 0]])
    assert np.all(np.isinf(bias.free_energy()))
    for _ in range(30):
        bias._deposit([.3], float(bias.evaluate([.3])[0]), sim.context)
    assert min(bias.estimator.sigma_vals) >= .04
    fes = bias.free_energy()
    probability = np.array([bias.estimator._evaluate_probability_kernel_set([x]) for x in bias.axes[0]])
    with np.errstate(divide="ignore"):
        np.testing.assert_allclose(fes, -(bias.bias_factor if bias_class is OPESExplore else 1)*bias.kT*np.log(probability), atol=1e-9)
    assert np.isinf(fes[-1])
    bias.write_fes(tmp_path/"FES")
    fields, _, data = read_table(tmp_path/"FES")
    assert fields == ["r", "file.free"]
    np.testing.assert_allclose(data[:, 1], fes)


@pytest.mark.parametrize("bias_class", [OPES, OPESExplore])
def test_opes_alanine(tmp_path, platform_name, bias_class):
    require_native()
    sim, bias, _ = simulation_factory("alanine", "opes-explore" if bias_class is OPESExplore else "opes", platform_name, output_dir=tmp_path,
                                     pace=100, report_interval=100)
    with bias:
        bias.step(sim, 2000)
        assert bias.deposition_count == 20
        assert bias.kernel_count <= 20
        assert np.isfinite(sim.context.getState(energy=True).getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole))
