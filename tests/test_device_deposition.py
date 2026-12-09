"""Device-resident deposition (deposition="device") against host-driven deposition on the same device backend."""

import shutil

import numpy as np
import openmm as mm
from openmm import unit
import pytest

from plumm import Metadynamics, OPES, OPESExplore, native
from plumm.io import read_table
from plumm.systems import alanine, oscillator
from conftest import make_simulation, require_native


@pytest.fixture(autouse=True)
def _native():
    require_native()


def make_bias(kind, deposition, path, **options):
    _, system, positions, variables = oscillator() if kind in ("opes", "explore", "adaptive", "metad") else alanine()
    if kind == "metad":
        defaults = dict(pace=10, report_interval=5)
        defaults.update(options)
        bias = Metadynamics(system, variables, height=.5, bias_factor=6, output_dir=path, bias_backend="device",
                            deposition=deposition, **defaults)
    else:
        cls = OPESExplore if kind == "explore" else OPES
        adaptive = kind in ("adaptive", "alanine")
        defaults = dict(pace=10, report_interval=5, sigma_mode="adaptive" if adaptive else "specified",
                        adaptive_sigma_stride=20 if adaptive else None,
                        sigma_min=[.01 if kind != "alanine" else .1]*len(variables) if adaptive else None,
                        sigma_tracker="device" if adaptive else "host")
        defaults.update(options)
        bias = cls(system, variables, output_dir=path, bias_backend="device", deposition=deposition, **defaults)
    return bias, system, positions


def run(kind, deposition, path, platform, steps=(23, 31, 40), **options):
    bias, system, positions = make_bias(kind, deposition, path, **options)
    sim = make_simulation(system, positions, platform, dt=.002 if kind == "alanine" else .001, langevin=True)
    for n in steps:
        bias.step(sim, n)
    result = dict(grid=bias.grid.copy(), positions=sim.context.getState(positions=True).getPositions(asNumpy=True)._value)
    if kind == "metad":
        result["count"] = bias.hill_count
    else:
        e = bias.estimator
        result.update(count=bias.deposition_count, kernels=np.array(e.kernels), zed=e.Zed, sum_weights=e.sum_weights,
                      sigma0=bias.sigma0.copy(), updates=bias._probability_updates, revision=e._kernel_revision)
    bias.close()
    return result


def compare(path, kind, expected, actual, atol=1e-8):
    assert actual["count"] == expected["count"] > 0
    for key, value in expected.items():
        if key != "count":
            np.testing.assert_allclose(actual[key], value, atol=atol, rtol=1e-10, err_msg=key)
    for name in ["HILLS" if kind == "metad" else "KERNELS", "COLVAR"]:
        np.testing.assert_allclose(read_table(path/"device"/name)[2], read_table(path/"host"/name)[2],
                                   atol=atol, rtol=1e-10, err_msg=name)


@pytest.mark.parametrize("kind", ["opes", "explore", "adaptive", "metad", "alanine"])
def test_device_deposition_matches_host(tmp_path, platform_name, kind):
    expected = run(kind, "host", tmp_path/"host", platform_name)
    actual = run(kind, "device", tmp_path/"device", platform_name)
    compare(tmp_path, kind, expected, actual)


@pytest.mark.parametrize("kind", ["alanine", "metad"])
def test_many_depositions_between_syncs(tmp_path, platform_name, kind):
    """Hundreds of depositions between host stops: record spills, kernel-capacity growth and incremental grids."""
    options = dict(pace=2, report_interval=700)
    if kind == "alanine":
        options.update(barrier=8, compression_threshold=0.0)  # Many kernels; a loose bound takes incremental updates.
    expected = run(kind, "host", tmp_path/"host", platform_name, steps=(1400,), **options)
    actual = run(kind, "device", tmp_path/"device", platform_name, steps=(1400,), **options)
    if kind == "alanine":
        assert actual["kernels"].shape[0] > 300 and actual["updates"] > 0
    # Long trajectories amplify last-bit differences between device and NumPy exp/log.
    compare(tmp_path, kind, expected, actual, atol=1e-6)


def test_device_deposition_windows_exclusions_and_freeze(tmp_path, platform_name):
    options = dict(update_from=.012, update_until=.09, excluded_regions=[[(.25, .3)]])
    results = []
    for deposition in ("host", "device"):
        bias, system, positions = make_bias("opes", deposition, tmp_path/deposition, **options)
        sim = make_simulation(system, positions, platform_name, langevin=True)
        bias.step(sim, 37)
        bias.freeze()
        bias.step(sim, 20)
        bias.unfreeze()
        bias.step(sim, 50)
        results.append((bias.deposition_count, bias.grid.copy(), np.array(bias.estimator.kernels)))
        bias.close()
    (c0, g0, k0), (c1, g1, k1) = results
    assert c0 == c1 > 0
    np.testing.assert_allclose(g1, g0, atol=1e-8, rtol=0)
    np.testing.assert_allclose(k1, k0, atol=1e-10, rtol=1e-10)
    np.testing.assert_allclose(read_table(tmp_path/"device"/"KERNELS")[2], read_table(tmp_path/"host"/"KERNELS")[2],
                               atol=1e-10, rtol=1e-10)


@pytest.mark.parametrize("kind", ["alanine", "metad"])
def test_device_deposition_checkpoint(tmp_path, platform_name, kind):
    bias, system, positions = make_bias(kind, "device", tmp_path/"original")
    sim = make_simulation(system, positions, platform_name, dt=.002 if kind == "alanine" else .001, langevin=True)
    bias.step(sim, 47)
    bias.save_checkpoint(sim, tmp_path/"restart.zip")
    shutil.copytree(tmp_path/"original", tmp_path/"resumed")
    bias.step(sim, 63)
    expected = (bias.grid.copy(), sim.context.getState(positions=True).getPositions(asNumpy=True)._value)
    bias.close()
    restored, system, positions = make_bias(kind, "device", tmp_path/"resumed")
    sim = make_simulation(system, positions, platform_name, dt=.002 if kind == "alanine" else .001, langevin=True)
    restored.load_checkpoint(sim, tmp_path/"restart.zip")
    restored.step(sim, 63)
    actual = (restored.grid, sim.context.getState(positions=True).getPositions(asNumpy=True)._value)
    for a, b in zip(expected, actual):
        np.testing.assert_allclose(b, a, atol=1e-12, rtol=0)
    name = "HILLS" if kind == "metad" else "KERNELS"
    np.testing.assert_array_equal(read_table(tmp_path/"resumed"/name)[2], read_table(tmp_path/"original"/name)[2])
    restored.close()


def test_deposition_happens_once_at_the_first_evaluation(platform_name):
    """The first evaluation of a due step deposits from the bias before it and reports the bias after it,
    so repeated evaluations (e.g. a barostat's) all see one bias."""
    _, system, positions, variables = alanine()
    bias = Metadynamics(system, variables, pace=1, bias_backend="device", deposition="device")
    properties = {"Precision": "double"} if platform_name == "CUDA" else {}
    context = mm.Context(system, mm.VerletIntegrator(.001), mm.Platform.getPlatformByName(platform_name), properties)
    context.setPositions(positions)
    bias._simulation = type("Bound", (), {"currentStep": 0, "context": context})()
    bias._push_device(context)
    bias.force.setActive(context, True, True)
    group = {bias.force.getForceGroup()}
    energy = lambda: context.getState(energy=True, groups=group).getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
    assert energy() == 0  # Step 0 starts updates without a hill.
    context.setStepCount(1)
    assert bias.force.getBiasEnergy(context) == 0  # Reading the bias does not process the step.
    e1 = energy()
    assert 1.0 < e1 < 1.2+1e-6  # The first hill (full height 1.2) interpolated at its own center.
    assert bias.force.getDepositionLog(context).shape[0] == 1
    assert energy() == e1 == bias.force.getBiasEnergy(context)
    state, _ = bias.force.getDepositionState(context)
    assert state[native.S_COUNT] == 1
    context.setStepCount(2)
    assert energy() > e1  # The next hill, with a well-tempered height below 1.2.
    log = bias.force.getDepositionLog(context)
    assert log.shape == (1, 2+native.DEPOSITION_RECORD) and log[0, 1] == 2


def test_device_deposition_reports_device_errors(tmp_path, platform_name):
    # The distance CV leaves its grid ([0.01, 1.5] nm): the device records the error, Python raises at the next stop.
    bias, system, positions = make_bias("opes", "device", tmp_path, pace=1, report_interval=1000)
    sim = make_simulation(system, positions, platform_name, langevin=True)
    bias.step(sim, 5)
    sim.context.setPositions(np.array([[0, 0, 0], [5.0, 0, 0]]))
    written = len(read_table(tmp_path/"KERNELS")[2])
    with pytest.raises(ValueError, match=r"left its finite grid domain \(deposition at step"):
        bias.step(sim, 3)
    bias.close()
    # Depositions before the failing one were written (none happen after it).
    assert len(read_table(tmp_path/"KERNELS")[2]) == written == bias.deposition_count


def test_device_deposition_validation():
    _, system, _, variables = alanine()
    with pytest.raises(ValueError, match="requires bias_backend='device'"):
        OPES(system, variables, deposition="device", bias_backend="customcv")
    _, system, _, variables = alanine()
    with pytest.raises(ValueError, match="requires sigma_tracker='device'"):
        OPES(system, variables, bias_backend="device", deposition="device", sigma_mode="adaptive")
    _, system, _, variables = alanine()
    with pytest.raises(ValueError, match="deposition must be"):
        Metadynamics(system, variables, bias_backend="device", deposition="gpu")


def test_cli_device_deposition(tmp_path):
    from plumm.cli import main
    common = ["run", "--system", "alanine", "--method", "opes", "--platform", "Reference", "--steps", "200",
              "--pace", "20", "--report-interval", "40", "--bias-backend", "device"]
    main(common+["--output", str(tmp_path/"host")])
    main(common+["--output", str(tmp_path/"device"), "--deposition", "device"])
    for name in ("KERNELS", "COLVAR"):
        np.testing.assert_allclose(read_table(tmp_path/"device"/name)[2], read_table(tmp_path/"host"/name)[2],
                                   atol=1e-10, rtol=0)
    with pytest.raises(SystemExit):
        main(["run", "--method", "opes", "--deposition", "device", "--output", str(tmp_path/"x")])


def test_backend_switch_selects_all_device_features():
    _, system, _, variables = alanine()
    bias = OPES(system, variables, backend="device")
    assert (bias.sigma_tracker, bias._device_kde, bias.deposition) == ("host", True, "device")
    _, system, _, variables = alanine()
    bias = OPES(system, variables, backend="device", sigma_mode="adaptive", sigma_min=[.1, .1])
    assert (bias.sigma_tracker, bias._device_kde, bias.deposition) == ("device", True, "device")
    assert bias._tracker.force is bias.force
    _, system, _, variables = alanine()
    bias = Metadynamics(system, variables, backend="device")
    assert bias.table is None and bias.deposition == "device"
    _, system, _, variables = alanine()
    bias = OPES(system, variables, backend="host")
    assert bias.table is not None and bias.deposition == "host"
    _, system, _, variables = alanine()
    with pytest.raises(ValueError, match="not both"):
        OPES(system, variables, backend="device", bias_backend="device")
    _, system, _, variables = alanine()
    with pytest.raises(ValueError, match="backend must be"):
        Metadynamics(system, variables, backend="gpu")


def test_backend_switch_rejects_extra_biases():
    from plumm import HarmonicRestraint
    _, system, _, variables = alanine()
    restraint = HarmonicRestraint(system, variables[0], center=-1, k=10)
    with pytest.raises(ValueError, match="cannot see extra_biases"):
        OPES(system, variables[1:], backend="device", extra_biases=[restraint])


def test_cli_backend_device(tmp_path):
    from plumm.cli import main
    common = ["run", "--system", "alanine", "--method", "opes", "--platform", "Reference", "--steps", "200",
              "--pace", "20", "--report-interval", "40"]
    main(common+["--output", str(tmp_path/"flags"), "--bias-backend", "device", "--deposition", "device"])
    main(common+["--output", str(tmp_path/"switch"), "--backend", "device"])
    for name in ("KERNELS", "COLVAR"):
        np.testing.assert_array_equal(read_table(tmp_path/"switch"/name)[2], read_table(tmp_path/"flags"/name)[2])
    with pytest.raises(SystemExit):
        main(common+["--output", str(tmp_path/"x"), "--backend", "device", "--deposition", "device"])
