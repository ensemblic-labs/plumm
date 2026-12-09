import shutil

import cvpack
import numpy as np
import openmm as mm
from openmm import unit
import pytest

from plumm import Metadynamics, OPES, OPESExplore, Variable, native
from plumm._opes_kernels import DeviceKernelEstimator, KernelEstimator
from plumm.cli import main
from plumm.io import read_table
from plumm.systems import alanine, oscillator
from conftest import make_simulation, require_native


@pytest.fixture(autouse=True)
def _native():
    require_native()


def alanine_rmsd():
    topology, system, positions, _ = alanine()
    heavy = [a.index for a in topology.atoms() if a.element.symbol != "H"]
    reference = positions.value_in_unit(unit.nanometer)+np.random.default_rng(9).normal(0, .05, (len(positions), 3))
    return topology, system, positions, [Variable(cvpack.RMSD(reference*unit.nanometer, heavy, system.getNumParticles(),
                                                              name="rmsd"), .02, 0, .6)]


def alanine_torsions3():
    topology, system, positions, variables = alanine()
    omega = cvpack.Torsion(1, 4, 6, 8, name="omega")
    return topology, system, positions, [Variable(v.cv, .3, -np.pi, np.pi, 18) for v in variables] + \
        [Variable(omega, .3, -np.pi, np.pi, 16)]


def alanine_distances3():
    topology, system, positions, _ = alanine()
    return topology, system, positions, [Variable(cvpack.Distance(*pair, name=f"d{i}"), .03, 0, 1, n)
                                         for i, (pair, n) in enumerate([((4, 14), 30), ((1, 8), 26), ((6, 16), 20)])]


def alanine_angle():
    topology, system, positions, _ = alanine()
    return topology, system, positions, [Variable(cvpack.Angle(4, 6, 8, name="angle"), .05, 0, np.pi, 60)]


def alanine_radius_of_gyration():
    topology, system, positions, _ = alanine()
    heavy = [a.index for a in topology.atoms() if a.element.symbol != "H"]
    return topology, system, positions, [
        Variable(cvpack.RadiusOfGyration(heavy, name="rg"), .01, .1, .45, 40),
        Variable(cvpack.RadiusOfGyrationSq(list(range(22)), name="rg2"), .005, 0, .2, 30)]


def alanine_centroids():
    topology, system, positions, _ = alanine()
    nm = unit.nanometer
    return topology, system, positions, [
        Variable(cvpack.CentroidFunction("distance(g1,g2)", nm, [list(range(6)), list(range(16, 22))], name="com"),
                 .03, 0, 1.5, 40),
        Variable(cvpack.CentroidFunction("distance(g1,g2)", nm, [[4, 6, 8], [14, 16, 18]], weighByMass=False,
                                         name="cog"), .03, 0, 1.5, 36)]


def alanine_contacts():
    topology, system, positions, _ = alanine()
    nonbonded = next(f for f in system.getForces() if isinstance(f, mm.NonbondedForce))
    heavy = [a.index for a in topology.atoms() if a.element.symbol != "H"]
    # Overlapping groups and the molecule's bonded exclusions.
    contacts = cvpack.NumberOfContacts(heavy, list(range(22)), nonbonded, thresholdDistance=.25, name="contacts")
    return topology, system, positions, [Variable(contacts, .5, 0, 80, 60)]


def periodic_contacts():
    """Random particles in a periodic box: overlapping groups, exclusions, minimum image, two step functions."""
    rng = np.random.default_rng(12)
    n, box = 64, 2.0
    system = mm.System()
    system.setDefaultPeriodicBoxVectors(mm.Vec3(box, 0, 0), mm.Vec3(0, box, 0), mm.Vec3(0, 0, box))
    nonbonded = mm.NonbondedForce()
    nonbonded.setNonbondedMethod(mm.NonbondedForce.CutoffPeriodic)
    nonbonded.setCutoffDistance(.9)
    for _ in range(n):
        system.addParticle(12)
        nonbonded.addParticle(0, .3, 0)
    for i in range(0, n-1, 3):
        nonbonded.addException(i, i+1, 0, .3, 0)
    nonbonded.addException(0, n-1, 0, .3, 0)  # Across the box boundary, below.
    system.addForce(nonbonded)
    positions = rng.uniform(0, box, (n, 3))
    positions[n-1] = positions[0]+[box-.2, 0, 0]  # Close to particle 0 through the boundary.
    first = cvpack.NumberOfContacts(list(range(40)), list(range(24, n)), nonbonded, thresholdDistance=.35,
                                    name="contacts")
    second = cvpack.NumberOfContacts(list(range(0, n, 2)), list(range(1, n, 2)), nonbonded, reference=10,
                                     stepFunction="1/(1+x^8)", thresholdDistance=.3, switchFactor=None,
                                     name="contacts8")
    return None, system, positions*unit.nanometer, [Variable(first, .5, 0, 200, 50), Variable(second, .05, 0, 30, 40)]


CASES = {"distance-1d": oscillator, "torsions-2d": alanine, "rmsd-1d": alanine_rmsd,
         "torsions-3d": alanine_torsions3, "distances-3d": alanine_distances3, "angle-1d": alanine_angle,
         "rg-2d": alanine_radius_of_gyration, "centroids-2d": alanine_centroids,
         "contacts-alanine-1d": alanine_contacts, "contacts-periodic-2d": periodic_contacts}


def random_grid(bias, seed=5):
    grid = np.random.default_rng(seed).normal(0, 3, bias.grid.shape)
    if bias.variables[0].periodic:
        for axis in range(grid.ndim):
            last, first = [slice(None)]*grid.ndim, [slice(None)]*grid.ndim
            last[axis], first[axis] = -1, 0
            grid[tuple(last)] = grid[tuple(first)]
    return grid


def evaluate(case, backend, platform, precision=None, trials=6, scale=.04):
    _, system, positions, variables = CASES[case]()
    bias = Metadynamics(system, variables, bias_backend=backend)
    properties = {"Precision": precision} if precision else {}
    context = mm.Context(system, mm.VerletIntegrator(.001), mm.Platform.getPlatformByName(platform), properties)
    context.setPositions(positions)
    bias.grid[:] = random_grid(bias)
    bias._update_context(context)
    results = []
    for trial in range(trials):
        noise = np.random.default_rng(trial).normal(0, scale, (system.getNumParticles(), 3))
        context.setPositions(positions.value_in_unit(unit.nanometer)+noise)
        state = context.getState(energy=True, forces=True, positions=True, groups={bias.force.getForceGroup()})
        results.append((state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole),
                        state.getForces(asNumpy=True).value_in_unit(unit.kilojoule_per_mole/unit.nanometer),
                        np.array(bias.force.getCollectiveVariableValues(context)),
                        state.getPositions(asNumpy=True).value_in_unit(unit.nanometer)))
    return results


@pytest.mark.parametrize("case", list(CASES))
def test_device_bias_matches_customcv(platform_name, case):
    """Energies, forces and CVs at identical coordinates on non-trivial random grids."""
    expected = evaluate(case, "customcv", platform_name, "double" if platform_name == "CUDA" else None)
    actual = evaluate(case, "device", platform_name, "double" if platform_name == "CUDA" else None)
    for (e0, f0, s0, _), (e1, f1, s1, _) in zip(expected, actual):
        assert e1 == pytest.approx(e0, abs=1e-9)
        np.testing.assert_allclose(f1, f0, atol=2e-6*max(1, np.abs(f0).max()), rtol=0)
        np.testing.assert_allclose(s1, s0, atol=1e-12, rtol=0)
    assert any(np.abs(f0).max() > 10 for _, f0, _, _ in expected)


@pytest.mark.parametrize("case", list(CASES))
@pytest.mark.parametrize("precision", ["mixed", "single"])
def test_device_bias_cuda_precision(platform_name, case, precision):
    """Device evaluation from single-precision coordinates matches double precision at those coordinates."""
    if platform_name != "CUDA":
        pytest.skip("CUDA precision modes")
    cuda = evaluate(case, "device", "CUDA", precision)
    _, system, _, variables = CASES[case]()
    bias = Metadynamics(system, variables, bias_backend="device")
    reference = mm.Context(system, mm.VerletIntegrator(.001), mm.Platform.getPlatformByName("Reference"))
    reference.setPositions(cuda[0][3])
    bias.grid[:] = random_grid(bias)
    bias._update_context(reference)
    # In single precision CUDA keeps particles wrapped into the box as floats and adds the cell offset back in
    # float in getState(), so periodic positions reach the Reference oracle rounded to ~1e-7.
    rounded = precision == "single" and system.usesPeriodicBoundaryConditions()
    for energy, forces, values, positions in cuda:
        reference.setPositions(positions)
        state = reference.getState(energy=True, forces=True, groups={bias.force.getForceGroup()})
        np.testing.assert_allclose(values, bias.force.getCollectiveVariableValues(reference), rtol=1e-6 if rounded else 0,
                                   atol=1e-12)
        assert energy == pytest.approx(state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole),
                                       abs=1e-5 if precision == "single" else 1e-9)
        expected = state.getForces(asNumpy=True).value_in_unit(unit.kilojoule_per_mole/unit.nanometer)
        np.testing.assert_allclose(forces, expected, atol=(5e-5 if rounded else 2e-6)*max(1, np.abs(expected).max()),
                                   rtol=0)


@pytest.mark.parametrize("case", list(CASES))
def test_device_bias_finite_differences(platform_name, case):
    _, system, positions, variables = CASES[case]()
    bias = Metadynamics(system, variables, bias_backend="device")
    properties = {"Precision": "double"} if platform_name == "CUDA" else {}
    context = mm.Context(system, mm.VerletIntegrator(.001), mm.Platform.getPlatformByName(platform_name), properties)
    bias.grid[:] = random_grid(bias)
    bias._update_context(context)
    x = positions.value_in_unit(unit.nanometer)+np.random.default_rng(3).normal(0, .03, (system.getNumParticles(), 3))
    group = {bias.force.getForceGroup()}

    def energy(coordinates):
        context.setPositions(coordinates)
        return context.getState(energy=True, groups=group).getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)

    context.setPositions(x)
    forces = context.getState(forces=True, groups=group).getForces(asNumpy=True).value_in_unit(
        unit.kilojoule_per_mole/unit.nanometer)
    atoms = np.argsort(-np.abs(forces).sum(axis=1))[:4]
    h = 1e-6
    for atom in atoms:
        for k in range(3):
            plus, minus = x.copy(), x.copy()
            plus[atom, k] += h
            minus[atom, k] -= h
            numeric = -(energy(plus)-energy(minus))/(2*h)
            assert forces[atom, k] == pytest.approx(numeric, abs=1e-3*max(1, abs(numeric)))


def test_device_bias_outside_nonperiodic_grid_is_zero(platform_name):
    _, system, positions, variables = oscillator()
    short = [Variable(variables[0].cv, .025, .01, .25)]
    bias = Metadynamics(system, short, bias_backend="device")
    properties = {"Precision": "double"} if platform_name == "CUDA" else {}
    context = mm.Context(system, mm.VerletIntegrator(.001), mm.Platform.getPlatformByName(platform_name), properties)
    bias.grid[:] = 5.0
    bias._update_context(context)
    context.setPositions([[0, 0, 0], [.3, 0, 0]])  # r = 0.3 nm, beyond the grid maximum.
    state = context.getState(energy=True, forces=True, groups={bias.force.getForceGroup()})
    assert state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole) == 0
    assert np.all(state.getForces(asNumpy=True)._value == 0)
    context.setPositions([[0, 0, 0], [.2, 0, 0]])
    assert context.getState(energy=True, groups={bias.force.getForceGroup()}).getPotentialEnergy()._value == \
        pytest.approx(5.0)


def run_bias(kind, backend, path, platform, tracker="host", steps=(23, 31, 40)):
    _, system, positions, variables = (oscillator() if kind != "alanine" else alanine())
    dt = .001 if kind != "alanine" else .002
    if kind == "metad":
        bias = Metadynamics(system, variables, pace=10, report_interval=5, height=.5, bias_factor=6,
                            output_dir=path, bias_backend=backend)
    else:
        cls = OPESExplore if kind == "explore" else OPES
        adaptive = tracker == "device" or kind == "adaptive"
        bias = cls(system, variables, pace=10, report_interval=5, output_dir=path, bias_backend=backend,
                   sigma_mode="adaptive" if adaptive else "specified",
                   adaptive_sigma_stride=20 if adaptive else None,
                   sigma_min=[.01 if kind != "alanine" else .1]*len(variables) if adaptive else None,
                   sigma_tracker=tracker)
    sim = make_simulation(system, positions, platform, dt=dt, langevin=True)
    for n in steps:
        bias.step(sim, n)
    result = (bias.grid.copy(), sim.context.getState(positions=True).getPositions(asNumpy=True)._value)
    bias.close()
    return result


# OPES native forces reproduce PLUMED's kernel derivative;
# CustomCVForce differentiates its energy spline, so trajectory equality is invalid.
@pytest.mark.parametrize("kind,tracker", [("metad", "host")])
def test_biased_runs_match_customcv(tmp_path, platform_name, kind, tracker):
    expected = run_bias(kind, "customcv", tmp_path/"customcv", platform_name, tracker)
    actual = run_bias(kind, "device", tmp_path/"device", platform_name, tracker)
    for a, b in zip(expected, actual):
        np.testing.assert_allclose(b, a, atol=1e-8, rtol=0)
    names = ["COLVAR", "HILLS" if kind == "metad" else "KERNELS"]
    for name in names:
        np.testing.assert_allclose(read_table(tmp_path/"device"/name)[2], read_table(tmp_path/"customcv"/name)[2],
                                   atol=1e-8, rtol=0)


@pytest.mark.parametrize("tracker", ["host", "device"])
def test_device_bias_checkpoint(tmp_path, platform_name, tracker):
    _, system, positions, variables = oscillator()

    def make(path):
        _, system, positions, variables = oscillator()
        bias = OPES(system, variables, pace=10, report_interval=5, sigma_mode="adaptive", adaptive_sigma_stride=20,
                    sigma_min=[.01], output_dir=path, bias_backend="device", sigma_tracker=tracker)
        return bias, make_simulation(system, positions, platform_name, langevin=True)

    bias, sim = make(tmp_path/"original")
    bias.step(sim, 37)
    bias.save_checkpoint(sim, tmp_path/"restart.zip")
    shutil.copytree(tmp_path/"original", tmp_path/"resumed")
    bias.step(sim, 41)
    expected = (bias.grid.copy(), bias._adaptive_m2.copy(), sim.context.getState(positions=True).getPositions(asNumpy=True)._value)
    bias.close()
    restored, sim = make(tmp_path/"resumed")
    restored.load_checkpoint(sim, tmp_path/"restart.zip")
    restored.step(sim, 41)
    actual = (restored.grid, restored._adaptive_m2, sim.context.getState(positions=True).getPositions(asNumpy=True)._value)
    for a, b in zip(expected, actual):
        np.testing.assert_allclose(b, a, atol=1e-12, rtol=0)
    restored.close()


def test_device_bias_serialization_and_validation():
    _, system, _, variables = alanine()
    bias = OPES(system, variables, bias_backend="device", sigma_mode="adaptive", sigma_tracker="device",
                sigma_min=[.1, .1])
    assert sum(1 for f in system.getForces() if native.is_cv_bias_force(f)) == 1
    xml = mm.XmlSerializer.serialize(system)
    copy = mm.XmlSerializer.deserialize(xml)
    assert mm.XmlSerializer.serialize(copy) == xml
    restored = native.describe(copy.getForce(copy.getNumForces()-1))
    assert restored["grid"]["periodic"] and restored["stride"] > 0
    assert restored["grid"]["sizes"] == [v.grid_points for v in variables]
    np.testing.assert_array_equal(restored["grid"]["values"], bias.grid.ravel())
    _, system, _, variables = oscillator()
    with pytest.raises(ValueError, match="customcv' or 'device"):
        Metadynamics(system, variables, bias_backend="gpu")
    rg = Variable(cvpack.ShortestDistance([0], [1], 2, name="sd"), .02, 0, 1)
    with pytest.raises(ValueError, match="ShortestDistance is not supported"):
        OPES(system, [rg], bias_backend="device")
    assert len(system.getForces()) == 1  # Validation precedes installing any force.
    xml = native.force_xml([(native.DISTANCE, [0, 1], False, None)], "mismatch",
                           grid=([4, 4], [0, 0], [1, 1], [0.0]*16, False))
    system.addForce(mm.XmlSerializer.deserialize(xml))
    with pytest.raises(mm.OpenMMException, match="one axis per CV"):
        mm.Context(system, mm.VerletIntegrator(.001), mm.Platform.getPlatformByName("Reference"))


def test_cli_device_bias(tmp_path):
    common = ["run", "--system", "alanine", "--method", "opes", "--platform", "Reference", "--steps", "200",
              "--pace", "20", "--report-interval", "20"]
    main(common+["--output", str(tmp_path/"customcv")])
    main(common+["--output", str(tmp_path/"device"), "--bias-backend", "device"])
    for name in ("KERNELS", "COLVAR"):
        np.testing.assert_allclose(read_table(tmp_path/"device"/name)[2], read_table(tmp_path/"customcv"/name)[2],
                                   atol=1e-8, rtol=0)
    with pytest.raises(SystemExit):
        main(["run", "--method", "restraint", "--bias-backend", "device", "--output", str(tmp_path/"x")])


@pytest.mark.parametrize("case", ["torsions-2d", "torsions-3d", "distances-3d", "rmsd-1d"])
def test_device_bias_repeated_grid_updates(platform_name, case):
    """Spline fields rebuilt on each update match CustomCVForce after every update."""
    properties = {"Precision": "double"} if platform_name == "CUDA" else {}
    contexts = {}
    for backend in ("customcv", "device"):
        _, system, positions, variables = CASES[case]()
        bias = Metadynamics(system, variables, bias_backend=backend)
        context = mm.Context(system, mm.VerletIntegrator(.001), mm.Platform.getPlatformByName(platform_name),
                             properties)
        x = positions.value_in_unit(unit.nanometer)+np.random.default_rng(2).normal(0, .04, (len(positions), 3))
        context.setPositions(x)
        contexts[backend] = (bias, context)
    for seed in range(4):
        results = []
        for bias, context in contexts.values():
            bias.grid[:] = random_grid(bias, seed)
            bias._update_context(context)
            state = context.getState(energy=True, forces=True, groups={bias.force.getForceGroup()})
            results.append((state.getPotentialEnergy()._value, state.getForces(asNumpy=True)._value))
        (e0, f0), (e1, f1) = results
        assert e1 == pytest.approx(e0, abs=1e-9)
        np.testing.assert_allclose(f1, f0, atol=2e-6*max(1, np.abs(f0).max()), rtol=0)


def test_device_bias_rejects_mismatched_periodic_endpoints(platform_name):
    _, system, positions, variables = alanine()
    bias = Metadynamics(system, variables, bias_backend="device")
    context = mm.Context(system, mm.VerletIntegrator(.001), mm.Platform.getPlatformByName(platform_name))
    grid = random_grid(bias)
    grid[3, -1] += 1e-6  # Break periodicity along x in one line.
    with pytest.raises(mm.OpenMMException, match="equal first and last points"):
        bias.force.updateBiasGridInContext(context, grid.ravel().tolist())


@pytest.mark.parametrize("case", ["distance-1d", "torsions-2d", "distances-3d", "torsions-3d"])
@pytest.mark.parametrize("reset", [True, False])
def test_device_kernel_density_matches_host(platform_name, case, reset):
    """Device KDE accumulation and bias grid versus OPES._accumulate_grid on random kernels."""
    _, system, positions, variables = CASES[case]()
    bias = OPES(system, variables, bias_backend="device", barrier=20)
    properties = {"Precision": "double"} if platform_name == "CUDA" else {}
    context = mm.Context(system, mm.VerletIntegrator(.001), mm.Platform.getPlatformByName(platform_name), properties)
    context.setPositions(positions)
    rng = np.random.default_rng(11)
    n, d = 40, len(variables)
    low, high = np.array([v.minimum for v in variables]), np.array([v.maximum for v in variables])
    centers = low+(high-low)*rng.random((n, d))
    sigmas = np.array([[v.sigma for v in variables]])*(0.5+rng.random((n, d)))
    amplitudes = rng.normal(1, .5, n)
    e = bias.estimator
    start = np.abs(rng.normal(0, 1e-3, bias.grid.shape))
    expected = np.zeros_like(bias.grid) if reset else start.copy()
    bias._accumulate_grid(expected, centers, sigmas, amplitudes)
    if not reset:
        np.maximum(expected, 0, out=expected)
        bias.force.setProbabilityGrid(context, start.ravel())
    density = dict(normalization=3.0, prefactor_kT=bias.prefactor*bias.kT, epsilon=bias.epsilon,
                   cutoff2=e.kernel_cutoff2, value_at_cutoff=e.val_at_cutoff)
    maximum = bias.force.updateBiasFromKernels(context, centers, sigmas, amplitudes, reset=reset,
                                               clamp_negative=not reset, **density)
    actual = bias.force.getProbabilityGrid(context).reshape(expected.shape)
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12*np.abs(expected).max())
    assert maximum == pytest.approx(expected.max(), rel=1e-12)
    # The bias grid built on the device from P gives CustomCVForce-equivalent energies.
    host = bias.prefactor*bias.kT*np.log(expected/3.0+bias.epsilon)
    for i, v in enumerate(bias.variables):
        if v.periodic:
            first, last = [slice(None)]*host.ndim, [slice(None)]*host.ndim
            first[-1-i], last[-1-i] = 0, -1
            host[tuple(last)] = host[tuple(first)]
    reference = Metadynamics(*CASES[case]()[1:2], CASES[case]()[3], bias_backend="customcv")
    ref_system = reference._system
    ref_context = mm.Context(ref_system, mm.VerletIntegrator(.001), mm.Platform.getPlatformByName("Reference"))
    reference.grid[:] = host
    reference._update_context(ref_context)
    for trial in range(4):
        x = positions.value_in_unit(unit.nanometer)+np.random.default_rng(trial).normal(0, .04, (len(positions), 3))
        context.setPositions(x)
        ref_context.setPositions(x)
        e1 = context.getState(energy=True, groups={bias.force.getForceGroup()}).getPotentialEnergy()._value
        e0 = ref_context.getState(energy=True, groups={reference.force.getForceGroup()}).getPotentialEnergy()._value
        assert e1 == pytest.approx(e0, abs=1e-8)


def test_device_kde_incremental_updates_match_host(tmp_path, platform_name):
    """A low barrier keeps the error bound loose, so incremental (delta) updates are taken."""
    results = []
    for backend in ("customcv", "device"):
        _, system, positions, variables = oscillator()
        bias = OPES(system, variables, barrier=4, pace=5, report_interval=5, output_dir=tmp_path/backend,
                    bias_backend=backend)
        for particle in range(system.getNumParticles()):
            system.setParticleMass(particle, 0)
        sim = make_simulation(system, positions, platform_name, langevin=True)
        updates = []
        # Replay identical deposits, including weights: the applied native KDE
        # and CustomCV spline energies need not match between grid nodes.
        for i in range(60):
            point = [.4+.2*np.sin(.37*(i//2))]
            bias._deposit(point, 0., sim.context)
            updates.append(bias._probability_updates)
        results.append((bias.grid.copy(), bias._probability_sum.copy(), updates,
                        sim.context.getState(positions=True).getPositions(asNumpy=True)._value,
                        np.array(bias.estimator.kernels), bias.estimator.Zed))
        bias.close()
    (g0, p0, u0, x0, k0, z0), (g1, p1, u1, x1, k1, z1) = results
    assert u0 == u1 and max(u1) > 3  # Same decisions, and the incremental path was used.
    np.testing.assert_allclose(k1, k0, rtol=1e-8, atol=1e-10)
    assert z1 == pytest.approx(z0, rel=1e-8)
    # Summation order differs between device gather and NumPy einsum.
    np.testing.assert_allclose(p1, p0, rtol=1e-8, atol=1e-10*np.abs(p0).max())
    np.testing.assert_allclose(g1, g0, atol=1e-8, rtol=0)
    np.testing.assert_allclose(x1, x0, atol=1e-8, rtol=0)


def _kernel_set_context(case, platform_name):
    _, system, positions, variables = CASES[case]()
    bias = OPES(system, variables, bias_backend="device", barrier=20)
    properties = {"Precision": "double"} if platform_name == "CUDA" else {}
    context = mm.Context(system, mm.VerletIntegrator(.001), mm.Platform.getPlatformByName(platform_name), properties)
    context.setPositions(positions)
    return bias, context


def _random_depositions(variables, count, seed):
    """Kernels clustered around a few points so that compression merges recursively."""
    rng = np.random.default_rng(seed)
    low, high = np.array([v.minimum for v in variables]), np.array([v.maximum for v in variables])
    sigma0 = np.array([v.sigma for v in variables])
    anchors = low+(high-low)*rng.random((4, len(variables)))
    for _ in range(count):
        center = anchors[rng.integers(4)]+rng.normal(0, 3/len(variables), len(variables))*sigma0
        if variables[0].periodic:
            center = low+np.mod(center-low, high-low)
        else:
            center = np.clip(center, low, high)
        weight = float(np.exp(rng.normal(0, 1)))
        yield center, sigma0*(0.5+rng.random(len(variables))), weight, weight*float(rng.random())


def _rows(kernels):
    return np.array([[*k[:-2], k[-2]*k[-1]] for k in kernels])


@pytest.mark.parametrize("case", ["distance-1d", "torsions-2d", "distances-3d", "torsions-3d"])
@pytest.mark.parametrize("threshold", [1.0, 0.0])
def test_device_kernel_set_matches_estimator(platform_name, case, threshold):
    """Device compression, deltas and incremental Zed versus KernelEstimator at every deposition."""
    bias, context = _kernel_set_context(case, platform_name)
    host = KernelEstimator(bias.variables, bias.kernel_cutoff, threshold, 1e-3)
    density = dict(cutoff2=host.kernel_cutoff2, value_at_cutoff=host.val_at_cutoff)
    zed, merged, max_deltas = host.Zed, 0, 0
    for step, (center, sigma, weight, amplitude) in enumerate(_random_depositions(bias.variables, 150, 7)):
        old_normalization = host.normalization
        host.deposit(center, sigma.tolist(), weight, amplitude)
        zed, count, deltas, delta_sum = bias.force.depositKernel(
            context, center, sigma, amplitude, threshold2=host.compression_threshold2,
            old_normalization=old_normalization, normalization=host.normalization, old_zed=zed, **density)
        assert (count, deltas) == (len(host.kernels), len(host._delta_kernels))
        merged += deltas > 1
        max_deltas = max(max_deltas, deltas)
        assert zed == pytest.approx(host.Zed, rel=1e-10)
        assert delta_sum == pytest.approx(sum(abs(d[0]) for d in host._delta_kernels), rel=1e-12)
        np.testing.assert_allclose(bias.force.getKernelSet(context), _rows(host.kernels), rtol=1e-12, atol=1e-14)
        expected = np.array([[*d[1], *d[2], d[0]] for d in host._delta_kernels])
        np.testing.assert_allclose(bias.force.getKernelSet(context, deltas=True), expected, rtol=1e-12, atol=1e-14)
        if step % 50 == 49:
            host._updateZn_full()
            full = bias.force.computeKernelNormalization(context, normalization=host.normalization, **density)
            assert full == pytest.approx(host.Zed, rel=1e-12)
            zed = full
    # Compression merged kernels, also recursively; without it the set outgrew the initial device capacity (64).
    assert (merged > 50 and max_deltas >= 3) if threshold else len(host.kernels) == 150


def test_device_kernel_set_round_trip_and_validation(platform_name):
    bias, context = _kernel_set_context("torsions-2d", platform_name)
    rows = np.array([[.1, -.2, .1, .2, 1.5], [3., -3., .15, .1, .5]])
    bias.force.setKernelSet(context, rows)
    np.testing.assert_array_equal(bias.force.getKernelSet(context), rows)
    assert bias.force.getKernelSet(context, deltas=True).shape == (0, 5)
    density = dict(cutoff2=bias.estimator.kernel_cutoff2, value_at_cutoff=bias.estimator.val_at_cutoff)
    with pytest.raises(mm.OpenMMException, match="positive"):
        bias.force.setKernelSet(context, [[0, 0, -.1, .1, 1]])
    with pytest.raises(mm.OpenMMException, match="widths"):
        bias.force.depositKernel(context, [0, 0], [0, .1], 1, threshold2=1, old_normalization=1, normalization=2,
                                 old_zed=1, **density)
    with pytest.raises(mm.OpenMMException, match="2\\*numCVs\\+1"):
        bias.force.setKernelSet(context, [0, 0, .1])
    np.testing.assert_array_equal(bias.force.getKernelSet(context), rows)


def test_device_estimator_restore_continues_on_device(platform_name):
    """DeviceKernelEstimator state round trip: a restored estimator in a new Context continues identically."""
    depositions = list(_random_depositions(alanine()[3], 80, 3))
    bias, context = _kernel_set_context("torsions-2d", platform_name)
    host = KernelEstimator(bias.variables, bias.kernel_cutoff, 1.0, 1e-3)
    device = DeviceKernelEstimator(bias.variables, bias.kernel_cutoff, 1.0, 1e-3, force=bias.force)
    device.context = context
    for center, sigma, weight, amplitude in depositions[:50]:
        host.deposit(center, sigma.tolist(), weight, amplitude)
        device.deposit(center, sigma.tolist(), weight, amplitude)
    state = device.state()
    bias2, context2 = _kernel_set_context("torsions-2d", platform_name)
    restored = DeviceKernelEstimator(bias.variables, bias.kernel_cutoff, 1.0, 1e-3, force=bias2.force)
    restored.restore(state)
    restored.context = context2
    for center, sigma, weight, amplitude in depositions[50:]:
        host.deposit(center, sigma.tolist(), weight, amplitude)
        restored.deposit(center, sigma.tolist(), weight, amplitude)
        assert restored.kernel_count == len(host.kernels)
    assert restored.Zed == pytest.approx(host.Zed, rel=1e-10)
    np.testing.assert_allclose(_rows(restored.kernels), _rows(host.kernels), rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(restored._np_amps, host._np_amps, rtol=1e-12)
    assert restored.sum_weights == host.sum_weights and restored._kernel_revision == host._kernel_revision


@pytest.mark.parametrize("case", ["distance-1d", "torsions-2d", "distances-3d", "torsions-3d"])
def test_device_hills_match_host(platform_name, case):
    """addHillToBiasGrid versus Metadynamics._deposit on the host, hill by hill."""
    _, system, positions, variables = CASES[case]()
    host = Metadynamics(system, variables, bias_backend="customcv")
    _, system, positions, variables = CASES[case]()
    device = Metadynamics(system, variables, bias_backend="device")
    properties = {"Precision": "double"} if platform_name == "CUDA" else {}
    context = mm.Context(system, mm.VerletIntegrator(.001), mm.Platform.getPlatformByName(platform_name), properties)
    context.setPositions(positions)
    host_context = mm.Context(host._system, mm.VerletIntegrator(.001), mm.Platform.getPlatformByName("Reference"))
    rng = np.random.default_rng(4)
    low, high = np.array([v.minimum for v in variables]), np.array([v.maximum for v in variables])
    for _ in range(25):
        # Include centers near and beyond the domain edges.
        center = low+(high-low)*rng.uniform(-.05, 1.05, len(variables))
        height = float(rng.uniform(.1, 2))
        host._deposit(center, height, host_context)
        device._deposit(center, height, context)
    actual = device.force.getBiasGridInContext(context).reshape(host.grid.shape)
    np.testing.assert_allclose(actual, host.grid, rtol=0, atol=1e-12*np.abs(host.grid).max())
    for i, v in enumerate(variables):
        if v.periodic:
            first, last = [slice(None)]*actual.ndim, [slice(None)]*actual.ndim
            first[-1-i], last[-1-i] = 0, -1
            np.testing.assert_array_equal(actual[tuple(last)], actual[tuple(first)])
    # The device spline built from the hills gives the host table's energies.
    for trial in range(4):
        x = positions.value_in_unit(unit.nanometer)+np.random.default_rng(trial).normal(0, .04, (len(positions), 3))
        context.setPositions(x)
        host_context.setPositions(x)
        e1 = context.getState(energy=True, groups={device.force.getForceGroup()}).getPotentialEnergy()._value
        e0 = host_context.getState(energy=True, groups={host.force.getForceGroup()}).getPotentialEnergy()._value
        assert e1 == pytest.approx(e0, abs=1e-8)
    with pytest.raises(mm.OpenMMException, match="widths"):
        device.force.addHillToBiasGrid(context, center, [0]*len(variables), 1.0, cutoff=6.25, value_at_cutoff=0,
                                       stretch=1)


def test_device_metadynamics_checkpoint(tmp_path, platform_name):
    def make(path):
        _, system, positions, variables = alanine()
        bias = Metadynamics(system, variables, pace=10, report_interval=5, height=.5, bias_factor=6,
                            output_dir=path, bias_backend="device")
        return bias, make_simulation(system, positions, platform_name, dt=.002, langevin=True)

    bias, sim = make(tmp_path/"original")
    bias.step(sim, 37)
    bias.save_checkpoint(sim, tmp_path/"restart.zip")
    shutil.copytree(tmp_path/"original", tmp_path/"resumed")
    bias.step(sim, 41)
    expected = (bias.grid.copy(), sim.context.getState(positions=True).getPositions(asNumpy=True)._value)
    assert bias.hill_count == 7
    bias.close()
    restored, sim = make(tmp_path/"resumed")
    restored.load_checkpoint(sim, tmp_path/"restart.zip")
    restored.step(sim, 41)
    actual = (restored.grid, sim.context.getState(positions=True).getPositions(asNumpy=True)._value)
    for a, b in zip(expected, actual):
        np.testing.assert_allclose(b, a, atol=1e-12, rtol=0)
    restored.close()


def test_new_cv_types_serialize_round_trip(platform_name):
    _, system, positions, variables = alanine_centroids()
    variables = variables+alanine_contacts()[3][:1]
    bias = Metadynamics(system, variables, bias_backend="device")
    copy = mm.XmlSerializer.deserialize(mm.XmlSerializer.serialize(system))
    original, restored = native.describe(bias.force.force), native.describe(copy.getForce(copy.getNumForces()-1))
    assert restored == original
    assert [cv["type"] for cv in restored["cvs"]] == [native.CENTROID_DISTANCE]*2+[native.PAIR_SUM]
    assert restored["cvs"][2]["exclusions"] and "x=r/" in restored["cvs"][2]["expression"]
    energies = []
    for s in (system, copy):
        force = s.getForce(s.getNumForces()-1)
        context = mm.Context(s, mm.VerletIntegrator(.001), mm.Platform.getPlatformByName(platform_name),
                             {"Precision": "double"} if platform_name == "CUDA" else {})
        context.setPositions(positions)
        values = native.CVBiasForce.__new__(native.CVBiasForce)
        values.force, values.size = force, len(variables)
        energies.append(values.getCollectiveVariableValues(context))
    np.testing.assert_array_equal(energies[0], energies[1])


def test_opes_on_contacts_and_rg_matches_customcv(tmp_path, platform_name):
    def run(backend):
        topology, system, positions, _ = alanine()
        nonbonded = next(f for f in system.getForces() if isinstance(f, mm.NonbondedForce))
        heavy = [a.index for a in topology.atoms() if a.element.symbol != "H"]
        variables = [Variable(cvpack.NumberOfContacts(heavy, heavy, nonbonded, thresholdDistance=.3, name="nc"),
                              2, 0, 60, 150),
                     Variable(cvpack.RadiusOfGyration(heavy, name="rg"), .03, .1, .45, 80)]
        options = dict(backend="device") if backend == "device" else {}
        bias = OPES(system, variables, pace=10, report_interval=10, barrier=20, output_dir=tmp_path/backend, **options)
        sim = make_simulation(system, positions, platform_name, dt=.002, langevin=True)
        bias.step(sim, 200)
        result = (bias.grid.copy(), sim.context.getState(positions=True).getPositions(asNumpy=True)._value,
                  bias.deposition_count)
        bias.close()
        return result
    expected, actual = run("customcv"), run("device")
    assert expected[2] == actual[2] > 0
    np.testing.assert_allclose(actual[1], expected[1], atol=1e-8, rtol=0)
    np.testing.assert_allclose(actual[0], expected[0], atol=1e-8, rtol=0)
    for name in ("KERNELS", "COLVAR"):
        np.testing.assert_allclose(read_table(tmp_path/"device"/name)[2], read_table(tmp_path/"customcv"/name)[2],
                                   atol=1e-8, rtol=1e-10)


@pytest.mark.parametrize("offset", [0., 1e8])
def test_native_merge_large_offset(platform_name, offset):
    bias, context = _kernel_set_context("distance-1d", platform_name)
    zed = 1.0
    for n in range(2):
        zed, count, _, _ = bias.force.depositKernel(
            context, [offset], [.01], 1., threshold2=1.,
            old_normalization=1.+n, normalization=2.+n, old_zed=zed,
            cutoff2=16., value_at_cutoff=np.exp(-8.))
    rows = bias.force.getKernelSet(context)
    assert count == 1
    assert rows[0, 1] == pytest.approx(.01, rel=1e-12)
