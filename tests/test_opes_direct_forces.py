"""Forces of the native OPES bias against PLUMED's kernel derivative."""
import math
import os
import shutil
import subprocess

import cvpack
import numpy as np
import openmm as mm
from openmm import unit
import pytest

from plumm import OPES, OPESExplore, Variable
from conftest import make_simulation, require_native


def setup(dim, platform, cls=OPESExplore, barrier=3, points=4):
    require_native()
    system = mm.System()
    for _ in range(2*dim):
        system.addParticle(0)
    variables = [Variable(cvpack.Distance(2*i, 2*i+1, name=f'r{i}'), .2, 0, 2, points)
                 for i in range(dim)]
    bias = cls(system, variables, temperature=340, barrier=barrier, adaptive_sigma=False,
               compression_threshold=0, bias_backend='device')
    positions = [[0, 2*i, 0] if j == 0 else [.5, 2*i, 0] for i in range(dim) for j in range(2)]
    sim = make_simulation(system, positions, platform)
    return sim, bias, np.array(positions, dtype=float)


def expected(bias, point):
    """Independent scalar reference: PLUMED 2.9 OPESmetad.cpp evaluateKernel."""
    p, dp = 0., np.zeros(len(point))
    dim = len(point)
    for row in bias.estimator.kernels:
        center, sigma = np.array(row[:dim]), np.array(row[dim:2*dim])
        amp = row[2*dim]*row[2*dim+1]
        delta = np.array(point)-center
        q = np.sum((delta/sigma)**2)
        if q >= bias.kernel_cutoff**2:
            continue
        value = amp*(math.exp(-q/2)-math.exp(-bias.kernel_cutoff**2/2))
        p += value
        dp -= delta/sigma**2*value
    norm = bias.estimator.normalization*bias.estimator.Zed
    value = bias.prefactor*bias.kT*math.log(p/norm+bias.epsilon)
    grad = bias.prefactor*bias.kT*dp/(p+norm*bias.epsilon)
    return value, grad


@pytest.mark.parametrize('dim', [1, 2, 3])
@pytest.mark.parametrize('cls', [OPES, OPESExplore])
@pytest.mark.parametrize('barrier', [3, 50])
def test_direct_force_matches_plumed_formula_on_coarse_grid(platform_name, dim, cls, barrier):
    sim, bias, positions = setup(dim, platform_name, cls, barrier)
    # More rows than the initial device capacity: also exercise buffer resizing.
    for k in range(20):
        center = [.45+.003*k]*dim
        bias._deposit(center, float(bias.evaluate(center)[0]), sim.context)
    point = [.7-.02*i for i in range(dim)]
    positions[1::2, 0] = point
    sim.context.setPositions(positions)
    state = sim.context.getState(getEnergy=True, getForces=True)
    energy, gradient = expected(bias, point)
    reported_energy, reported_gradient = bias.evaluate(point)
    assert float(reported_energy) == pytest.approx(energy, abs=2e-9)
    np.testing.assert_allclose(np.asarray(reported_gradient).reshape(-1), gradient, atol=2e-9)
    actual_energy = state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
    actual_force = state.getForces(asNumpy=True).value_in_unit(unit.kilojoule_per_mole/unit.nanometer)
    assert actual_energy == pytest.approx(energy, abs=2e-7)
    np.testing.assert_allclose(actual_force[1::2, 0], -gradient, atol=2e-7, rtol=2e-9)
    np.testing.assert_allclose(actual_force[::2, 0], gradient, atol=2e-7, rtol=2e-9)
    bias.close()


@pytest.mark.parametrize('dim', [1, 3])
@pytest.mark.parametrize('cls', [OPES, OPESExplore])
def test_direct_force_with_more_kernels_than_threads(platform_name, dim, cls):
    """300 kernels: several per thread of the device work group (128), not a multiple of it, some beyond the cutoff."""
    sim, bias, positions = setup(dim, platform_name, cls, barrier=50)
    for k in range(300):
        center = [.1+.0055*k+.01*i for i in range(dim)]
        bias._deposit(center, float(bias.evaluate(center)[0]), sim.context)
    assert bias.estimator.kernel_count == 300
    point = [.95-.03*i for i in range(dim)]
    positions[1::2, 0] = point
    sim.context.setPositions(positions)
    state = sim.context.getState(getEnergy=True, getForces=True)
    energy, gradient = expected(bias, point)
    assert float(bias.evaluate(point)[0]) == pytest.approx(energy, abs=2e-9)
    actual_energy = state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
    actual_force = state.getForces(asNumpy=True).value_in_unit(unit.kilojoule_per_mole/unit.nanometer)
    assert actual_energy == pytest.approx(energy, abs=2e-7)
    np.testing.assert_allclose(actual_force[1::2, 0], -gradient, atol=2e-7, rtol=2e-9)
    bias.close()


def test_low_barrier_regression_anchor(platform_name):
    sim, bias, positions = setup(1, platform_name)
    bias._deposit([.5], -3, sim.context)
    positions[1,0] = .7
    sim.context.setPositions(positions)
    state = sim.context.getState(getForces=True)
    force = state.getForces(asNumpy=True).value_in_unit(unit.kilojoule_per_mole/unit.nanometer)[1,0]
    # Independent analytic expectation; PLUMED returns about 0.815485.
    _, gradient = expected(bias, [.7])
    assert force == pytest.approx(-gradient[0], abs=2e-8)
    assert force == pytest.approx(.815485, abs=3e-6)
    bias.close()


@pytest.mark.plumed
@pytest.mark.skipif(os.getenv('PLUMM_TEST_PLUMED') != '1', reason='Set PLUMM_TEST_PLUMED=1 for external force oracle')
@pytest.mark.parametrize('barrier', [3, 50])
def test_actual_plumed_driver_forces(tmp_path, platform_name, barrier):
    executable = shutil.which('plumed')
    assert executable
    (tmp_path/'trajectory.xyz').write_text(''.join(
        f'2\n10 10 10\nC 0 0 0\nC {r} 0 0\n' for r in (.5,.5,.5,.7)))
    (tmp_path/'plumed.dat').write_text(
        f'r: DISTANCE ATOMS=1,2 NOPBC\nopes: OPES_METAD_EXPLORE ARG=r SIGMA=0.2 BARRIER={barrier} TEMP=340 PACE=2 FIXED_SIGMA\n'
        'PRINT ARG=r,opes.bias FILE=COLVAR STRIDE=1 FMT=%.16g\n')
    subprocess.run([executable,'driver','--ixyz','trajectory.xyz','--length-units','nm',
                    '--timestep','.002','--dump-forces','forces.xyz','--dump-forces-fmt','%.16g'],
                   cwd=tmp_path, capture_output=True, text=True, check=True)
    oracle_energy = np.loadtxt(tmp_path/'COLVAR',comments='#')[-1,2]
    oracle_force = float((tmp_path/'forces.xyz').read_text().splitlines()[-1].split()[1])
    require_native()
    # PLUMED uses its own molar gas constant. Explicitly match kT.
    scale = .0083144621/unit.MOLAR_GAS_CONSTANT_R.value_in_unit(unit.kilojoule_per_mole/unit.kelvin)
    system=mm.System(); system.addParticle(0); system.addParticle(0)
    variable=Variable(cvpack.Distance(0,1,name='r'),.2,0,2,4)
    bias=OPESExplore(system,[variable],temperature=340*scale,barrier=barrier,
                     adaptive_sigma=False,bias_backend='device')
    sim=make_simulation(system,[[0,0,0],[.5,0,0]],platform_name)
    bias._deposit([.5],-barrier,sim.context,time=.004,step=2)
    sim.context.setPositions([[0,0,0],[.7,0,0]])
    state=sim.context.getState(getEnergy=True,getForces=True)
    assert state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole) == pytest.approx(oracle_energy,abs=2e-8)
    actual=state.getForces(asNumpy=True).value_in_unit(unit.kilojoule_per_mole/unit.nanometer)[1,0]
    assert actual == pytest.approx(oracle_force,abs=2e-8)
    bias.close()


@pytest.mark.parametrize('cls', [OPES, OPESExplore])
def test_periodic_force_across_branch_cut(platform_name, cls):
    require_native()
    system = mm.System()
    for _ in range(4):
        system.addParticle(0)
    cv = cvpack.Torsion(0, 1, 2, 3, name='phi')
    variable = Variable(cv, .2, -math.pi, math.pi, 5)
    bias = cls(system, [variable], temperature=340, barrier=3,
               adaptive_sigma=False, bias_backend='device')
    positions = [[0, 1, 0], [0, 0, 0], [1, 0, 0], [1, -1, -.1]]
    sim = make_simulation(system, positions, platform_name)
    point = float(bias.force.getCollectiveVariableValues(sim.context)[0])
    # The center is across the periodic boundary from the evaluated point.
    center = point + (2*math.pi if point < 0 else -2*math.pi) + .15
    bias._deposit([center], -3, sim.context)
    # Compare the chain rule against an independently differentiated torsion.
    reference = mm.System()
    for _ in range(4):
        reference.addParticle(0)
    reference.addForce(cvpack.Torsion(0, 1, 2, 3, name='phi'))
    ref = make_simulation(reference, positions, platform_name)
    row = bias.estimator.kernels[0]
    delta = point-row[0]
    delta -= 2*math.pi*math.floor(delta/(2*math.pi)+.5)
    value = row[2]*row[3]*(math.exp(-.5*(delta/row[1])**2)-math.exp(-.5*bias.kernel_cutoff**2))
    norm = bias.estimator.normalization*bias.estimator.Zed
    gradient = -bias.prefactor*bias.kT*delta/row[1]**2*value/(value+norm*bias.epsilon)
    actual = sim.context.getState(getForces=True).getForces(asNumpy=True)._value
    torsion_force = ref.context.getState(getForces=True).getForces(asNumpy=True)._value
    np.testing.assert_allclose(actual, gradient*torsion_force, atol=2e-7, rtol=2e-8)
    bias.close()


def test_checkpoint_rejects_another_force_convention(tmp_path):
    import json
    import zipfile

    sim, bias, _ = setup(1, 'Reference')
    bias.step(sim, 0)
    checkpoint = tmp_path/'current.zip'
    bias.save_checkpoint(sim, checkpoint)
    other = tmp_path/'other.zip'
    with zipfile.ZipFile(checkpoint) as source, zipfile.ZipFile(other, 'w') as target:
        for name in source.namelist():
            content = source.read(name)
            if name == 'metadata.json':
                data = json.loads(content)
                assert data['config'].pop('opes_force_evaluation') == 'plumed-2.9-direct'
                content = json.dumps(data).encode()
            target.writestr(name, content)
    other_sim, other_bias, _ = setup(1, 'Reference')
    with pytest.raises(ValueError, match='configuration'):
        other_bias.load_checkpoint(other_sim, other)
    bias.close()
    other_bias.close()


def test_default_backend_uses_plumed_forces():
    require_native()
    system = mm.System()
    system.addParticle(0)
    system.addParticle(0)
    variable = Variable(cvpack.Distance(0, 1, name='r'), .2, 0, 2, 4)
    bias = OPESExplore(system, [variable], barrier=3, temperature=340)
    assert bias._device_kde
    assert bias._config['opes_force_evaluation'] == 'plumed-2.9-direct'
    bias.close()


def test_low_barrier_checkpoint_restores_direct_force(tmp_path, platform_name):
    sim, bias, positions = setup(1, platform_name)
    bias.step(sim, 0)
    bias._deposit([.5], -3, sim.context)
    positions[1, 0] = .7
    sim.context.setPositions(positions)
    bias.freeze()
    energy, gradient = expected(bias, [.7])
    checkpoint = tmp_path/'restart.zip'
    bias.save_checkpoint(sim, checkpoint)
    bias.close()
    del sim, bias
    sim, bias, _ = setup(1, platform_name)
    bias.load_checkpoint(sim, checkpoint)
    bias.step(sim, 5)
    state = sim.context.getState(getEnergy=True, getForces=True)
    assert bias.deposition_count == 1
    assert state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole) == pytest.approx(energy, abs=2e-8)
    forces = state.getForces(asNumpy=True).value_in_unit(unit.kilojoule_per_mole/unit.nanometer)
    assert forces[1, 0] == pytest.approx(-gradient[0], abs=2e-8)
    bias.close()
