"""ExtendedABF without PLUMED: exactness, thermostat, estimators and integration."""

import math

import cvpack
import numpy as np
import openmm as mm
from openmm import app, unit
import pytest

from plumm import ExtendedABF, Variable
from plumm.abf import gaussian
from plumm.io import read_table
from conftest import require_native

R = unit.MOLAR_GAS_CONSTANT_R.value_in_unit(unit.kilojoule_per_mole/unit.kelvin)


def double_well_system():
    """Two particles bound by a double well in r: F(r) = U(r) - 2kT ln r along the distance."""
    system = mm.System()
    system.addParticle(12)
    system.addParticle(12)
    bond = mm.CustomBondForce("20*((r-0.5)^2/0.01-1)^2")
    bond.addBond(0, 1, [])
    system.addForce(bond)
    return system


def distance_variable():
    return Variable(cvpack.Distance(0, 1, name="r"), None, 0.3, 0.7, 41)


def simulation(system, seed=7, platform_name="Reference"):
    integrator = mm.LangevinMiddleIntegrator(300, 5, 0.002)
    integrator.setRandomNumberSeed(seed)
    properties = {"Precision": "double", "DeterministicForces": "true"} if platform_name == "CUDA" else {}
    sim = app.Simulation(app.Topology(), system, integrator, mm.Platform.getPlatformByName(platform_name), properties)
    sim.context.setPositions([[0, 0, 0], [0.4, 0, 0]])
    sim.context.setVelocitiesToTemperature(300, seed)
    return sim


def run(tmp_path, name, chunks, checkpoint_at=None, platform_name="Reference", **options):
    """Run eABF over sum(chunks) steps; optionally checkpoint after that chunk and continue in a fresh pair."""
    system = double_well_system()
    options = dict(dict(friction=4.0, seed=11, full_samples=20, report_interval=5, output_interval=50), **options)
    abf = ExtendedABF(system, [distance_variable()], output_dir=tmp_path/name, **options)
    sim = simulation(system, platform_name=platform_name)
    for i, n in enumerate(chunks):
        abf.step(sim, n)
        if checkpoint_at == i:
            abf.save_checkpoint(sim, tmp_path/f"{name}.zip")
            abf.close()
            system = double_well_system()
            abf = ExtendedABF(system, [distance_variable()], output_dir=tmp_path/name, **options)
            sim = simulation(system, platform_name=platform_name)
            sim.context.setPositions([[0, 0, 0], [0.6, 0, 0]])  # Overwritten by the checkpoint.
            abf.load_checkpoint(sim, tmp_path/f"{name}.zip")
    abf.close()
    state = sim.context.getState(positions=True)
    return abf, state.getPositions(asNumpy=True)._value


@pytest.mark.parametrize("backend", ["host", "device"])
def test_chunking_and_checkpoints_are_exact(tmp_path, backend, platform_name):
    if backend == "device":
        require_native()
    elif platform_name != "Reference":
        pytest.skip("the host backend is platform independent")
    options = dict(backend=backend, platform_name=platform_name)
    reference, positions = run(tmp_path, "one", [300], **options)
    chunked, chunk_positions = run(tmp_path, "chunks", [1, 0, 77, 100, 122], **options)
    restored, restored_positions = run(tmp_path, "restored", [150, 150], checkpoint_at=0, **options)
    for other, other_positions, name in ((chunked, chunk_positions, "chunks"),
                                         (restored, restored_positions, "restored")):
        np.testing.assert_array_equal(other_positions, positions)
        np.testing.assert_array_equal(other.extended_coordinates, reference.extended_coordinates)
        for grid in ("grid", "czar"):
            np.testing.assert_array_equal(getattr(other, grid).counts, getattr(reference, grid).counts)
            np.testing.assert_array_equal(getattr(other, grid).sums, getattr(reference, grid).sums)
        for file in ("COLVAR", "eabf.czar.grad", "eabf.abf.count"):
            assert (tmp_path/name/file).read_bytes() == (tmp_path/"one"/file).read_bytes()
    assert reference.grid.counts.sum() == 301


def test_device_matches_host():
    """The Reference platform runs the same logic as the host (PlummExtendedLogic.inc): with the lambda
    thermostat, walls and the ramp, trajectories agree to the CV evaluations' rounding. The atoms use Verlet:
    the Reference platform's Langevin random numbers are one stream for every Context in the process."""
    require_native()
    results = {}
    for backend in ("host", "device"):
        system = double_well_system()
        abf = ExtendedABF(system, [distance_variable()], kappa=4000, tau=0.1, friction=10, full_samples=40, seed=3,
                          extended_walls=[(0.35, 0.65)], extended_wall_kappa=[20000], backend=backend)
        sim = app.Simulation(app.Topology(), system, mm.VerletIntegrator(0.002),
                             mm.Platform.getPlatformByName("Reference"))
        sim.context.setPositions([[0, 0, 0], [0.4, 0, 0]])
        sim.context.setVelocities([[0, 0, 0], [0.3, 0, 0]])
        abf.step(sim, 400)
        results[backend] = (abf, sim.context.getState(positions=True).getPositions(asNumpy=True)._value)
    (host, host_positions), (device, device_positions) = results["host"], results["device"]
    np.testing.assert_allclose(device_positions, host_positions, rtol=0, atol=1e-9)
    np.testing.assert_allclose(device.extended_coordinates, host.extended_coordinates, rtol=1e-9)
    np.testing.assert_array_equal(device.grid.counts, host.grid.counts)
    np.testing.assert_allclose(device.grid.sums, host.grid.sums, rtol=1e-9, atol=1e-6)
    np.testing.assert_allclose(device.gradients()[1], host.gradients()[1], rtol=1e-8, atol=1e-6)
    assert np.count_nonzero(host.grid.counts) > 5


def test_gaussian_is_standard_normal():
    values = np.array([gaussian(3, step, index) for step in range(20000) for index in range(2)])
    assert abs(values.mean()) < 0.02 and abs(values.var()-1) < 0.03
    assert gaussian(3, 5, 1) == gaussian(3, 5, 1) != gaussian(4, 5, 1)


def test_extended_thermostat_temperature(tmp_path):
    """With the CV fixed (massless atoms) and no ABF force, lambda is a thermostatted oscillator."""
    system = mm.System()
    system.addParticle(0)
    system.addParticle(0)
    abf = ExtendedABF(system, [distance_variable()], kappa=2000, tau=0.2, friction=20, extended_temperature=450,
                      full_samples=1e12, seed=5, report_interval=1, output_dir=tmp_path)
    sim = app.Simulation(app.Topology(), system, mm.VerletIntegrator(0.002), mm.Platform.getPlatformByName("Reference"))
    sim.context.setPositions([[0, 0, 0], [0.5, 0, 0]])
    abf.step(sim, 40000)
    abf.close()
    fields, _, rows = read_table(tmp_path/"COLVAR")
    rows = rows[2000:]
    kT = R*450
    lam, v = rows[:, fields.index("eabf.r_fict")], rows[:, fields.index("eabf.r_vfict")]
    assert np.var(lam-0.5) == pytest.approx(kT/2000, rel=0.05)
    assert np.mean(v**2) == pytest.approx(kT/abf.mass[0], rel=0.05)
    assert np.all(rows[:, fields.index("eabf.r_biasforce")] == 0)


def test_free_energy_integration_recovers_known_profiles():
    system = mm.System()
    for _ in range(8):
        system.addParticle(1)
    phi = Variable(cvpack.Torsion(0, 1, 2, 3, name="phi"), None, -math.pi, math.pi, 37)
    psi = Variable(cvpack.Torsion(4, 5, 6, 7, name="psi"), None, -math.pi, math.pi, 25)
    abf = ExtendedABF(system, [phi, psi], seed=1)
    centers = abf.grid.centers()
    x, y = centers[:, 0], centers[:, 1]
    target = 3*np.cos(x)+2*np.sin(2*y)+np.cos(x+y)
    gradient = np.stack([-3*np.sin(x)-np.sin(x+y), 4*np.cos(2*y)-np.sin(x+y)], axis=1)
    abf.grid.counts[:] = 1
    abf.grid.sums[:] = -gradient
    _, free = abf.free_energy("abf")
    # Second-order (trapezoid) accuracy on 36 x 24 bins, up to the additive constant (range 0-12 kJ/mol).
    error = free-target
    assert np.max(np.abs(error-error.mean())) < 0.08

    distance = distance_variable()
    system1 = mm.System()
    system1.addParticle(1)
    system1.addParticle(1)
    abf1 = ExtendedABF(system1, [distance], seed=1)
    r = abf1.grid.centers()[:, 0]
    abf1.grid.counts[:] = 1
    abf1.grid.counts[5] = 0  # A hole splits the profile: F is NaN there.
    abf1.grid.sums[:, 0] = -(2*(r-0.5))*100
    _, free1 = abf1.free_energy("abf")
    assert np.isnan(free1[5]) and np.all(np.isfinite(np.delete(free1, 5)))
    expected = 100*(r-0.5)**2
    np.testing.assert_allclose(free1[6:]-free1[6], expected[6:]-expected[6], atol=1e-10)


def test_czar_recovers_double_well(tmp_path):
    """CZAR on a two-particle distance: F(r) = U(r) - 2kT ln r (barrier 20 kJ/mol at r = 0.5)."""
    system = double_well_system()
    abf = ExtendedABF(system, [distance_variable()], kappa=4000, tau=0.1, friction=10, full_samples=200, seed=3,
                      extended_walls=[(0.35, 0.65)], extended_wall_kappa=[20000], report_interval=1000)
    sim = simulation(system, seed=1)
    abf.step(sim, 60000)
    centers, free = abf.free_energy("czar")
    r = centers[:, 0]
    kT = R*300
    exact = 20*((r-0.5)**2/0.01-1)**2-2*kT*np.log(r)
    inside = (r > 0.37) & (r < 0.63) & np.isfinite(free)
    assert inside.sum() > 20
    difference = (free-exact)[inside]
    assert np.sqrt(np.mean((difference-difference.mean())**2)) < 1.5
    # The barrier was crossed repeatedly.
    assert abf.czar.counts[(r > 0.45) & (r < 0.55)].min() > 20


def test_validation_errors():
    system = mm.System()
    system.addParticle(1)
    system.addParticle(1)
    v = distance_variable()
    with pytest.raises(ValueError, match="one value per CV"):
        ExtendedABF(system, [v], kappa=[1, 2])
    with pytest.raises(ValueError, match="extended_wall_kappa"):
        ExtendedABF(system, [v], extended_walls=[(0.3, 0.6)])
    with pytest.raises(ValueError, match="lower < upper"):
        ExtendedABF(system, [v], extended_walls=[(0.6, 0.3)], extended_wall_kappa=1)
    with pytest.raises(ValueError, match="Without sigma"):
        Variable(cvpack.Distance(0, 1, name="r"), None, 0.3, 0.7)
    from plumm import OPES
    with pytest.raises(ValueError, match="needs a sigma"):
        OPES(system, [v])


@pytest.mark.parametrize("bins, periodic", [([7], [False]), ([7], [True]), ([5, 4], [False, True]),
                                            ([6, 3, 4], [True, False, False]), ([2, 5], [False, False]),
                                            ([1, 5], [True, False])])
def test_count_log_derivatives_match_the_per_bin_differences(bins, periodic):
    from plumm.abf import _Grid
    grid = _Grid([0]*len(bins), [1]*len(bins), bins, periodic)
    grid.counts[:] = np.random.default_rng(len(bins)).integers(0, 4, grid.size)
    expected = np.array([grid.log_count_derivative(a, periodic) for a in range(grid.size)])
    np.testing.assert_array_equal(grid.log_count_derivatives(periodic), expected)
    if min(bins) < 3:  # no difference along a dimension too short for its stencil (PLUMED reads past it)
        assert not np.any(expected[:, int(np.argmin(bins))])


@pytest.mark.parametrize("bins, periodic", [([40], [True]), ([12, 9], [False, True]), ([6, 5, 4], [False, True, False])])
def test_integrate_gradient_is_the_minimum_norm_least_squares_solution(bins, periodic):
    """Against a dense pseudo-inverse: holes, separate regions and periodic wrapping included."""
    from plumm.abf import integrate_gradient
    rng = np.random.default_rng(7)
    size, widths = int(np.prod(bins)), np.full(len(bins), 0.1)
    gradient = rng.normal(size=(size, len(bins)))
    counts = (rng.random(size) > 0.3).astype(int)
    shifts = np.cumprod([1, *bins[:-1]])
    rows, rhs = [], []
    for i, (shift, n, w) in enumerate(zip(shifts, bins, widths)):
        for a in range(size):
            index = (a//shift) % n
            if index == n-1 and not periodic[i]:
                continue
            b = a+shift if index < n-1 else a-shift*(n-1)
            if counts[a] and counts[b]:
                row = np.zeros(size)
                row[b] += 1
                row[a] -= 1
                rows.append(row)
                rhs.append(w*(gradient[a, i]+gradient[b, i])/2)
    expected = np.linalg.pinv(np.array(rows), rcond=1e-10) @ np.array(rhs)
    expected = np.where(counts > 0, expected, np.nan)
    np.testing.assert_allclose(integrate_gradient(gradient, counts, bins, widths, periodic),
                               expected-np.nanmin(expected), atol=1e-10)
