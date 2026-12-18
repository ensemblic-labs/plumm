"""Multiple walkers: shared bias, equivalence with one walker, chunking, checkpoints, failures."""

import math
import shutil

import numpy as np
import openmm as mm
from openmm import app, unit
import pytest

from plumm import Metadynamics, MultipleWalkers, OPES, OPESExplore, native
from plumm._opes_kernels import KernelEstimator
from plumm.io import read_table
from plumm.systems import alanine, oscillator
from plumm.walkers import WalkerAborted
from conftest import require_native

OPTIONS = {
    OPES: dict(barrier=8, pace=10, report_interval=10),
    OPESExplore: dict(barrier=8, pace=10, report_interval=10, sigma_mode="adaptive", adaptive_sigma_stride=20,
                      sigma_min=[.006]),
    Metadynamics: dict(height=.5, pace=10, report_interval=10),
}


def simulation(system, positions, platform_name="Reference", seed=123, stochastic=True):
    if stochastic:
        integrator = mm.LangevinMiddleIntegrator(300, 1, .001)
        integrator.setRandomNumberSeed(seed)
    else:
        integrator = mm.VerletIntegrator(.001)
    properties = {"Precision": "double"} if platform_name == "CUDA" else {}
    sim = app.Simulation(app.Topology(), system, integrator, mm.Platform.getPlatformByName(platform_name), properties)
    sim.context.setPositions(positions)
    sim.context.setVelocitiesToTemperature(300*unit.kelvin, seed)
    return sim


def walkers(bias_class, count, output=None, platform_name="Reference", system=oscillator, stochastic=True,
            **options):
    """count walkers on oscillator (or alanine) copies with different starting points and seeds."""
    biases, simulations = [], []
    for w in range(count):
        _, sys, positions, variables = system()
        positions = np.array(positions.value_in_unit(unit.nanometer))
        if system is oscillator:
            positions[1, 0] = .25+.05*w
        biases.append(bias_class(sys, variables, output_dir=None if output is None else output/f"walker{w}",
                                 **{**OPTIONS[bias_class], **options}))
        simulations.append(simulation(sys, positions, platform_name, seed=11+w, stochastic=stochastic))
    return biases, simulations


def positions(sim):
    return sim.context.getState(positions=True).getPositions(asNumpy=True).value_in_unit(unit.nanometer)


@pytest.mark.parametrize("bias_class", [OPES, OPESExplore, Metadynamics])
def test_one_walker_group_is_the_plain_bias(tmp_path, bias_class):
    if bias_class is not Metadynamics:
        require_native()
    (plain,), (sim,) = walkers(bias_class, 1, tmp_path/"plain")
    plain.step(sim, 300)
    plain.close()
    (bias,), (sim2,) = walkers(bias_class, 1, tmp_path/"group")
    with MultipleWalkers([bias]) as group:
        group.step([sim2], 300)
    np.testing.assert_array_equal(bias.grid, plain.grid)
    np.testing.assert_array_equal(positions(sim2), positions(sim))
    for path in (tmp_path/"plain"/"walker0").iterdir():
        assert (tmp_path/"group"/"walker0"/path.name).read_bytes() == path.read_bytes()


@pytest.mark.parametrize("bias_class", [OPES, OPESExplore, Metadynamics])
def test_walkers_share_one_bias(tmp_path, bias_class):
    if bias_class is not Metadynamics:
        require_native()
    biases, simulations = walkers(bias_class, 3, tmp_path)
    with MultipleWalkers(biases) as group:
        group.step(simulations, 300)
    for bias in biases[1:]:
        np.testing.assert_array_equal(bias.grid, biases[0].grid)
    # The walkers explored different regions, and every deposition holds all three.
    assert len({float(positions(s)[1, 0]-positions(s)[0, 0]) for s in simulations}) == 3
    count = biases[0].hill_count if bias_class is Metadynamics else biases[0].deposition_count
    assert count == 3*(30 if bias_class is not OPESExplore else 29)
    log = "HILLS" if bias_class is Metadynamics else "KERNELS"
    assert len(read_table(tmp_path/"walker0"/log)[2]) == count
    for w in (1, 2):
        assert [p.name for p in (tmp_path/f"walker{w}").iterdir()] == ["COLVAR"]
        assert len(read_table(tmp_path/f"walker{w}"/"COLVAR")[2]) == 31
    if bias_class is not Metadynamics:
        assert biases[0].neff == biases[2].neff and biases[0].estimator.Zed == biases[2].estimator.Zed


@pytest.mark.parametrize("bias_class", [OPES, Metadynamics])
def test_chunked_steps_and_checkpoints(tmp_path, bias_class, platform_name):
    if bias_class is not Metadynamics:
        require_native()
    # The Reference platform's random numbers are one stream shared by all Contexts: how walkers' steps
    # interleave changes what each draws, so stochastic walkers there are not chunk-invariant.
    setup = dict(platform_name=platform_name, stochastic=platform_name != "Reference")
    biases, simulations = walkers(bias_class, 2, tmp_path/"continuous", **setup)
    with MultipleWalkers(biases) as group:
        group.step(simulations, 200)
    expected = biases[0].grid.copy(), [positions(s) for s in simulations]

    biases, simulations = walkers(bias_class, 2, tmp_path/"chunked", **setup)
    group = MultipleWalkers(biases)
    group.step(simulations, 73)
    group.save_checkpoint(simulations, [tmp_path/f"restart{w}.zip" for w in range(2)])
    shutil.copytree(tmp_path/"chunked", tmp_path/"resumed")
    group.step(simulations, 0)
    group.step(simulations, 127)
    group.close()
    np.testing.assert_array_equal(biases[0].grid, expected[0])
    for sim, reference in zip(simulations, expected[1]):
        np.testing.assert_array_equal(positions(sim), reference)

    biases, simulations = walkers(bias_class, 2, tmp_path/"resumed", **setup)
    group = MultipleWalkers(biases)
    with pytest.raises(ValueError, match="configuration"):
        biases[0].load_checkpoint(simulations[0], tmp_path/"restart1.zip")
    biases, simulations = walkers(bias_class, 2, tmp_path/"resumed", **setup)
    with MultipleWalkers(biases) as group:
        group.load_checkpoint(simulations, [tmp_path/f"restart{w}.zip" for w in range(2)])
        group.step(simulations, 127)
    np.testing.assert_array_equal(biases[1].grid, expected[0])
    for sim, reference in zip(simulations, expected[1]):
        np.testing.assert_array_equal(positions(sim), reference)
    for w in range(2):
        for path in (tmp_path/"continuous"/f"walker{w}").iterdir():
            assert (tmp_path/"resumed"/f"walker{w}"/path.name).read_bytes() == path.read_bytes()


def test_failing_walker_stops_the_others():
    require_native()
    biases, simulations = walkers(OPES, 3)
    # Walker 1 starts beyond the grid (1.5 nm): it fails at its first observation, the others at their first
    # deposition, where they would wait for it.
    simulations[1].context.setPositions([[0, 0, 0], [1.6, 0, 0]])
    group = MultipleWalkers(biases)
    with pytest.raises(ValueError, match="left its finite grid domain"):
        group.step(simulations, 50)
    with pytest.raises(RuntimeError, match="failed"):
        group.step(simulations, 10)


def test_excluded_walker_contributes_no_kernel():
    """OPES excluded regions: a walker inside one takes part in the exchange without a kernel."""
    require_native()
    biases, simulations = walkers(OPES, 2, excluded_regions=[[(.2, .27)]])
    # Zero masses keep walker 0 (r = 0.25) inside the excluded region and walker 1 (r = 0.3) outside it.
    for system in [b._system for b in biases]:
        for i in range(system.getNumParticles()):
            system.setParticleMass(i, 0)
    for sim in simulations:
        sim.context.reinitialize(preserveState=True)
    with MultipleWalkers(biases) as group:
        group.step(simulations, 100)
    assert biases[0].deposition_count == biases[1].deposition_count == 10
    np.testing.assert_allclose(biases[0].estimator._np_centers, [[.3]], rtol=0, atol=1e-15)


def test_walkers_sharing_a_device_take_turns(platform_name):
    require_native()
    biases, simulations = walkers(OPES, 3, platform_name=platform_name)
    # Reference: one shared random number stream; CUDA: Contexts on one GPU do not run concurrently.
    assert MultipleWalkers(biases)._rings(simulations) == [[0, 1, 2]]
    assert MultipleWalkers(walkers(OPES, 3)[0], concurrent=False)._rings(simulations) == [[0, 1, 2]]
    expected = [[0, 1, 2]] if platform_name == "Reference" else [[0], [1], [2]]
    assert MultipleWalkers(walkers(OPES, 3)[0], concurrent=True)._rings(simulations) == expected
    with pytest.raises(ValueError, match="concurrent"):
        MultipleWalkers(walkers(OPES, 1)[0], concurrent="yes")


def test_validation(tmp_path):
    require_native()
    biases, simulations = walkers(OPES, 2)
    with pytest.raises(ValueError, match="configuration"):
        MultipleWalkers([biases[0], walkers(OPES, 1, barrier=9)[0][0]])
    with pytest.raises(ValueError, match="same bias class"):
        MultipleWalkers([walkers(Metadynamics, 1)[0][0], walkers(OPES, 1)[0][0]])
    with pytest.raises(ValueError, match="own bias"):
        MultipleWalkers([biases[0], biases[0]])
    shared = walkers(OPES, 2)[0]
    shared[1].output_dir = tmp_path
    shared[0].output_dir = tmp_path
    with pytest.raises(ValueError, match="own output_dir"):
        MultipleWalkers(shared)
    group = MultipleWalkers(biases)
    with pytest.raises(ValueError, match="fresh"):
        MultipleWalkers(biases)
    with pytest.raises(ValueError, match="one Simulation per walker"):
        group.step(simulations[:1], 10)
    simulations[1].integrator.setStepSize(.002)
    with pytest.raises(ValueError, match="step size"):
        group.step(simulations, 10)
    simulations[1].integrator.setStepSize(.001)
    simulations[1].step(1)
    with pytest.raises(ValueError, match="same step"):
        group.step(simulations, 10)


@pytest.mark.parametrize("adaptive", [False, True])
def test_device_walkers(tmp_path, platform_name, adaptive):
    """Native walkers agree with host/device sigma tracking; device deposition is refused."""
    require_native()
    with pytest.raises(ValueError, match="deposition='device'"):
        MultipleWalkers(walkers(OPES, 2, backend="device")[0])
    results = {}
    for backend in ("host", "device"):
        options = dict(bias_backend="device", compression_threshold=1.0)
        if adaptive:
            options.update(sigma_mode="adaptive", adaptive_sigma_stride=30, sigma_min=[.1, .1],
                           sigma_tracker="device" if backend == "device" else "host")
        biases, simulations = walkers(OPES, 2, tmp_path/backend, platform_name, system=alanine,
                                      stochastic=platform_name != "Reference", **options)
        with MultipleWalkers(biases) as group:
            group.step(simulations, 200)
        results[backend] = biases
        for bias in biases[1:]:
            np.testing.assert_array_equal(bias.grid, biases[0].grid)
    host, device = results["host"][0], results["device"][0]
    assert device.deposition_count == host.deposition_count == (36 if adaptive else 40)
    np.testing.assert_allclose(read_table(tmp_path/"device"/"walker0"/"KERNELS")[2],
                               read_table(tmp_path/"host"/"walker0"/"KERNELS")[2], rtol=1e-7, atol=1e-9)
    np.testing.assert_allclose(device.grid, host.grid, rtol=0, atol=1e-6)
    assert device.estimator.Zed == pytest.approx(host.estimator.Zed, rel=1e-8)


@pytest.mark.parametrize("threshold", [1.0, 0.0])
def test_kernel_batches(platform_name, threshold):
    """deposit_batch: incremental Zed from all the batch's deltas equals the full sum; the device batch
    (depositKernels) matches the host kernel set, deltas and Zed."""
    from test_native_bias import _kernel_set_context, _random_depositions, _rows
    host = KernelEstimator(alanine()[3], 2.5, threshold, 1e-3)
    depositions = list(_random_depositions(alanine()[3], 240, 5))
    device = None
    if native.available():
        bias, context = _kernel_set_context("torsions-2d", platform_name)
        density = dict(cutoff2=host.kernel_cutoff2, value_at_cutoff=host.val_at_cutoff)
        zed = host.Zed
    merged = 0
    for start in range(0, len(depositions), 4):
        batch = depositions[start:start+4]
        old_normalization = host.normalization
        host.deposit_batch([(c, s.tolist(), a) for c, s, _, a in batch], [w for _, _, w, _ in batch])
        merged += sum(d[0] < 0 for d in host._delta_kernels) > 1
        full = KernelEstimator(alanine()[3], 2.5, threshold, 1e-3)
        full.restore(host.state())
        full._updateZn_full()
        assert host.Zed == pytest.approx(full.Zed, rel=1e-11)
        if native.available():
            zed, count, deltas, _ = bias.force.depositKernels(
                context, [[*c, *s, a] for c, s, _, a in batch], threshold2=host.compression_threshold2,
                old_normalization=old_normalization, normalization=host.normalization, old_zed=zed, **density)
            assert (count, deltas) == (len(host.kernels), len(host._delta_kernels))
            assert zed == pytest.approx(host.Zed, rel=1e-10)
            np.testing.assert_allclose(bias.force.getKernelSet(context), _rows(host.kernels), rtol=1e-12, atol=1e-14)
            expected = np.array([[*d[1], *d[2], d[0]] for d in host._delta_kernels])
            np.testing.assert_allclose(bias.force.getKernelSet(context, deltas=True), expected, rtol=1e-12,
                                       atol=1e-14)
    assert host._kernel_revision == 240
    # Batches where several kernels merged, so the deltas hold several removals.
    assert merged > 10 if threshold else len(host.kernels) == 240
