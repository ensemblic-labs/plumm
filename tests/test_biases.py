import math

import cvpack
import numpy as np
import openmm as mm
from openmm import unit
import pytest

from plumm import HarmonicRestraint, Metadynamics, Variable
from plumm.io import read_table
from plumm.analysis import evaluate_hills
from conftest import make_simulation, require_native


def pair(mass=12):
    system = mm.System()
    system.addParticle(mass)
    system.addParticle(mass)
    return system


def variable(**kwargs):
    return Variable(cvpack.Distance(0, 1, name="r"), **dict(sigma=0.05, minimum=0, maximum=1, grid_points=501, **kwargs))


def state(sim, bias):
    s = sim.context.getState(energy=True, forces=True, groups={bias.force.getForceGroup()})
    return (s.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole),
            s.getForces(asNumpy=True).value_in_unit(unit.kilojoule_per_mole/unit.nanometer))


@pytest.mark.parametrize("backend", ["host", "device"])
def test_restraint_units_and_gradient(platform_name, backend):
    if backend == "device":
        require_native()
    system = pair()
    cv = variable()
    bias = HarmonicRestraint(system, cv, 5*unit.angstrom, 100*unit.kilojoule_per_mole/unit.nanometer**2,
                             backend=backend)
    sim = make_simulation(system, [[0, 0, 0], [0.6, 0, 0]], platform_name)
    energy, forces = state(sim, bias)
    assert energy == pytest.approx(0.5, abs=2e-6)
    np.testing.assert_allclose(forces, [[10, 0, 0], [-10, 0, 0]], atol=2e-5)
    # The caller still owns a CV that can be used in another bias.
    HarmonicRestraint(pair(), cv, 0.5, 100)


def test_deposited_hill_analytic_force(platform_name):
    system = pair()
    bias = Metadynamics(system, [variable()], height=2)
    sim = make_simulation(system, [[0, 0, 0], [0.324, 0, 0]], platform_name)
    bias._deposit([0.3], 2, sim.context)
    energy, forces = state(sim, bias)
    q = 0.5*((0.324-0.3)/0.05)**2
    expected = 2*(math.exp(-q)-math.exp(-6.25))/(1-math.exp(-6.25))
    expected_force = 2*math.exp(-q)/(1-math.exp(-6.25))*(0.324-0.3)/0.05**2
    assert energy == pytest.approx(expected, abs=2e-6)
    assert forces[1, 0] == pytest.approx(expected_force, abs=5e-4)
    epsilon = 1e-5
    energies = []
    for r in (0.324-epsilon, 0.324+epsilon):
        sim.context.setPositions([[0, 0, 0], [r, 0, 0]])
        energies.append(state(sim, bias)[0])
    assert forces[1, 0] == pytest.approx(-(energies[1]-energies[0])/(2*epsilon), abs=1e-4)
    sim.context.setPositions([[0, 0, 0], [0.8, 0, 0]])
    assert abs(state(sim, bias)[0]) < 1e-12


def test_schedule_tempering_and_hills(tmp_path, platform_name):
    system = pair(mass=0)
    with Metadynamics(system, [variable()], height=1.2, pace=4, report_interval=3,
                      output_dir=tmp_path) as bias:
        sim = make_simulation(system, [[0, 0, 0], [0.3, 0, 0]], platform_name)
        for steps in [1, 2, 2, 3, 4]:
            bias.step(sim, steps)
        fields, constants, hills = read_table(tmp_path/"HILLS")
        np.testing.assert_allclose(hills[:, 0], [0.004, 0.008, 0.012])
        assert fields == ["time", "r", "sigma_r", "height", "biasf"]
        assert constants["kerneltype"] == "stretched-gaussian"
        assert hills[0, -2] == pytest.approx(1.44)
        assert hills[1, -2] == pytest.approx(1.44*math.exp(-1.2/(5*bias.kT)), abs=2e-7)
        assert np.all(np.diff(hills[:, -2]) < 0)
        _, _, colvar = read_table(tmp_path/"COLVAR")
        np.testing.assert_allclose(colvar[:, 0], [0, .003, .006, .009, .012])
        # PRINT precedes deposition at shared boundaries.
        assert colvar[-1, -1] == pytest.approx(np.sum(hills[:2, -2])*5/6, abs=1e-6)
        fes, _ = evaluate_hills(tmp_path/"HILLS", bias.axes[0][:, None])
        np.testing.assert_allclose(fes, bias.free_energy(), atol=1e-8)


def test_standard_metadynamics(tmp_path):
    system = pair(mass=0)
    with Metadynamics(system, [variable()], bias_factor=None, pace=2,
                      output_dir=tmp_path) as bias:
        sim = make_simulation(system, [[0, 0, 0], [0.3, 0, 0]])
        bias.step(sim, 6)
        _, _, hills = read_table(tmp_path/"HILLS")
        np.testing.assert_allclose(hills[:, -2], 1.2)
        np.testing.assert_allclose(hills[:, -1], -1)
        with pytest.raises(ValueError):
            bias.free_energy()


def test_periodic_two_dimensional_seam(platform_name):
    system = mm.System()
    for _ in range(8):
        system.addParticle(12)
    variables = [Variable(cvpack.Torsion(*range(i, i+4), name=name), .2, -math.pi, math.pi, 193)
                 for i, name in [(0, "phi"), (4, "psi")]]
    bias = Metadynamics(system, variables)
    positions = [[0, 1, 0], [0, 0, 0], [1, 0, 0], [1, -1, 0],
                 [0, 1, 2], [0, 0, 2], [1, 0, 2], [1, -1, 2]]
    sim = make_simulation(system, positions, platform_name)
    bias._deposit([math.pi-.05, -math.pi+.05], 1, sim.context)
    np.testing.assert_array_equal(bias.grid[0], bias.grid[-1])
    np.testing.assert_array_equal(bias.grid[:, 0], bias.grid[:, -1])
    energies, force_list = [], []
    for epsilon in (-1e-6, 1e-6):
        positions[3][2] = epsilon
        sim.context.setPositions(positions)
        e, f = state(sim, bias)
        energies.append(e)
        force_list.append(f)
    assert abs(energies[1]-energies[0]) < 1e-5
    np.testing.assert_allclose(force_list[0], force_list[1], atol=1e-4)


def test_three_dimensional_axis_order(platform_name):
    system = mm.System()
    for _ in range(6):
        system.addParticle(12)
    variables = [Variable(cvpack.Distance(i, i+1, name=f"d{i}"), .05, 0, 1, 51)
                 for i in (0, 2, 4)]
    bias = Metadynamics(system, variables)
    sim = make_simulation(system, [[0, 0, 0], [.2, 0, 0], [0, 2, 0], [.4, 2, 0],
                                   [0, 4, 0], [.6, 4, 0]], platform_name)
    bias._deposit([.2, .4, .6], 2.5, sim.context)
    assert state(sim, bias)[0] == pytest.approx(2.5, abs=1e-5)
    assert bias.grid[30, 20, 10] == pytest.approx(2.5)


def test_delta_f_sign_and_volume():
    bias = Metadynamics(pair(), [variable()], basins=[[(.1, .3)], [(.5, .7)]])
    assert bias.delta_f() == pytest.approx(0, abs=1e-12)
    bias.grid[bias._basin_masks[1]] = 2
    assert bias.delta_f() == pytest.approx(-2.4, abs=1e-12)


def test_invalid_basins_do_not_mutate_system():
    system = pair()
    with pytest.raises(ValueError, match="overlap"):
        Metadynamics(system, [variable()], basins=[[(.1, .4)], [(.2, .5)]])
    assert system.getNumForces() == 0


@pytest.mark.parametrize("kwargs", [{"sigma": 0}, {"minimum": 2}, {"grid_points": 2}, {"sigma": float("nan")}])
def test_invalid_variable(kwargs):
    params = dict(sigma=.05, minimum=0, maximum=1, grid_points=101)
    params.update(kwargs)
    with pytest.raises(ValueError):
        Variable(cvpack.Distance(0, 1), **params)


def test_wrong_force_type_and_mixed_periodicity():
    with pytest.raises(TypeError):
        Variable(mm.CustomBondForce("r"), .1, 0, 1)
    torsion = Variable(cvpack.Torsion(0, 1, 2, 3), .1, -math.pi, math.pi)
    with pytest.raises(ValueError, match="Mixed"):
        Metadynamics(pair(), [variable(), torsion])


def test_accidental_stepping_and_outside_grid():
    system = pair()
    bias = Metadynamics(system, [variable()], pace=2, report_interval=1)
    sim = make_simulation(system, [[0, 0, 0], [.3, 0, 0]])
    bias.step(sim, 1)
    sim.step(1)
    with pytest.raises(ValueError, match="bias.step"):
        bias.step(sim, 1)
    system = pair()
    bias = Metadynamics(system, [variable()])
    sim = make_simulation(system, [[0, 0, 0], [1.1, 0, 0]])
    with pytest.raises(ValueError, match="grid domain"):
        bias.step(sim, 1)
