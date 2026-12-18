import shutil

import numpy as np
import openmm as mm
from openmm import unit
import pytest

from plumm import OPES, OPESExplore, HarmonicRestraint
from plumm.io import read_table
from plumm.cli import main
from plumm.systems import oscillator
from plumm.profiling import WallProfiler
from conftest import make_simulation, require_native
from test_opes import distance
from test_biases import pair


def adaptive_setup(path, platform, bias_class):
    _, system, positions, variables = oscillator()
    extra = [HarmonicRestraint(system, variables[0], .4, 30)] if bias_class is OPES else []
    bias = bias_class(system, variables, pace=10, report_interval=5, sigma_mode="adaptive",
                      adaptive_sigma_stride=20, sigma_min=[.01], extra_biases=extra, output_dir=path)
    return make_simulation(system, positions, platform, langevin=True), bias


@pytest.mark.parametrize("bias_class", [OPES, OPESExplore])
def test_adaptive_reads_energy_only_at_deposit_or_report(tmp_path, platform_name, bias_class):
    require_native()
    _, system, positions, variables = oscillator()
    bias = bias_class(system, variables, pace=4, report_interval=3,
                      sigma_mode="adaptive", adaptive_sigma_stride=8,
                      sigma_min=[.01], output_dir=tmp_path)
    sim = make_simulation(system, positions, platform_name, langevin=True)
    with WallProfiler() as profiler:
        profiler.attach(sim, bias)
        bias.step(sim, 12)
    bias.close()
    counts = {name: values["calls"] for name, values in profiler.snapshot().items()}
    assert counts["cv_read"] == 13  # Initial observation and every integrated step.
    assert counts["bias_energy_read"] == 7  # Initial, steps 3, 4, 6, 8, 9, 12.
    assert counts["sigma_statistics"] == 12
    assert counts["deposition"] == 2  # Step 4 is still in adaptive warmup.
    assert len(read_table(tmp_path/"COLVAR")[2]) == 5


@pytest.mark.parametrize("bias_class", [OPES, OPESExplore])
def test_skipping_energy_reads_preserves_adaptive_trajectory(tmp_path, platform_name, bias_class):
    require_native()
    results = []
    for redundant_reads in (False, True):
        path = tmp_path/("original_schedule" if redundant_reads else "reduced_schedule")
        sim, bias = adaptive_setup(path, platform_name, bias_class)
        if redundant_reads:
            observe = bias._observe
            bias._observe = lambda simulation, include_energy=True: observe(simulation, include_energy=True)
        bias.step(sim, 47)
        results.append((bias.grid.copy(), np.array(bias.estimator.kernels),
                        bias._adaptive_m2.copy(), bias._adaptive_counter,
                        sim.context.getState(positions=True).getPositions(asNumpy=True).value_in_unit(unit.nanometer)))
        bias.close()
    for reduced, redundant in zip(*results):
        np.testing.assert_allclose(reduced, redundant, atol=1e-8, rtol=0)
    for name in ("KERNELS", "COLVAR"):
        reduced = read_table(tmp_path/"reduced_schedule"/name)[2]
        redundant = read_table(tmp_path/"original_schedule"/name)[2]
        np.testing.assert_allclose(reduced, redundant, atol=1e-8, rtol=0)


@pytest.mark.parametrize("bias_class", [OPES, OPESExplore])
@pytest.mark.parametrize("checkpoint_step", [13, 37])
def test_adaptive_checkpoint_and_freeze(tmp_path, platform_name, bias_class, checkpoint_step):
    require_native()
    sim, bias = adaptive_setup(tmp_path/"original", platform_name, bias_class)
    bias.step(sim, checkpoint_step)
    if checkpoint_step == 13:
        assert bias.deposition_count == 0
    else:
        bias.freeze()
    bias.save_checkpoint(sim, tmp_path/"restart.zip")
    shutil.copytree(tmp_path/"original", tmp_path/"resumed")
    counter = bias._adaptive_counter
    grid = bias.grid.copy()
    bias.step(sim, 17)
    if checkpoint_step == 37:
        assert bias._adaptive_counter == counter
        np.testing.assert_array_equal(bias.grid, grid)
    bias.unfreeze()
    bias.step(sim, 40)
    expected = (bias.grid.copy(), np.array(bias.estimator.kernels), bias._adaptive_mean.copy(),
                bias._adaptive_m2.copy(), bias._adaptive_counter, bias.sigma0.copy(),
                sim.context.getState(positions=True).getPositions(asNumpy=True).value_in_unit(unit.nanometer))
    bias.close()
    del sim, bias
    sim, bias = adaptive_setup(tmp_path/"resumed", platform_name, bias_class)
    bias.load_checkpoint(sim, tmp_path/"restart.zip")
    assert bias.frozen == (checkpoint_step == 37)
    bias.step(sim, 17)
    bias.unfreeze()
    bias.step(sim, 40)
    actual = (bias.grid, bias.estimator.kernels, bias._adaptive_mean, bias._adaptive_m2,
              bias._adaptive_counter, bias.sigma0,
              sim.context.getState(positions=True).getPositions(asNumpy=True).value_in_unit(unit.nanometer))
    for a, b in zip(actual, expected):
        np.testing.assert_allclose(a, b, atol=1e-8, rtol=0)
    bias.close()
    for name in ("KERNELS", "COLVAR"):
        np.testing.assert_allclose(read_table(tmp_path/"original"/name)[2],
                                   read_table(tmp_path/"resumed"/name)[2], atol=1e-8, rtol=0)


@pytest.mark.parametrize("bias_class", [OPES, OPESExplore])
def test_update_window_and_exclusion(tmp_path, bias_class):
    require_native()
    system = pair(mass=0)
    bias = bias_class(system, [distance()], pace=3, report_interval=2, update_from=.0025,
                      update_until=.0105, excluded_regions=[[ (.4, .6) ]], output_dir=tmp_path)
    sim = make_simulation(system, [[0, 0, 0], [.3, 0, 0]])
    bias.step(sim, 6)
    assert bias.deposition_count == 1  # step 3 skips the first eligible update
    sim.context.setPositions([[0, 0, 0], [.5, 0, 0]])
    bias.step(sim, 4)
    assert bias.deposition_count == 1  # step 9 excluded
    sim.context.setPositions([[0, 0, 0], [.3, 0, 0]])
    bias.step(sim, 5)
    assert bias.deposition_count == 1  # step 12 outside update window
    bias.close()
    np.testing.assert_allclose(read_table(tmp_path/"KERNELS")[2][:, 0], [.006])
    assert len(read_table(tmp_path/"COLVAR")[2]) == 8


@pytest.mark.parametrize("sigma_mode", ["specified", "adaptive"])
def test_steps_before_update_from_integrate_in_chunks(tmp_path, sigma_mode):
    """Before update_from nothing is observed, so the host path integrates up to it in a few calls, and every
    output equals that of a run stepped one step at a time (each step's events processed)."""
    def run(name, chunks):
        system = pair(mass=12.0)
        bond = mm.HarmonicBondForce()
        bond.addBond(0, 1, 0.5, 50.0)
        system.addForce(bond)
        options = dict(adaptive_sigma_stride=6, sigma_min=[0.01]) if sigma_mode == "adaptive" else {}
        bias = OPES(system, [distance()], pace=5, report_interval=50, update_from=0.2, sigma_mode=sigma_mode,
                    output_dir=tmp_path/name, backend="host", **options)
        sim = make_simulation(system, [[0, 0, 0], [.5, 0, 0]], langevin=True)
        calls = []
        original = sim.step
        sim.step = lambda n: (calls.append(n), original(n))
        for n in chunks:
            bias.step(sim, n)
        positions = sim.context.getState(positions=True).getPositions(asNumpy=True).value_in_unit(unit.nanometer)
        bias.close()
        return calls, positions
    calls, positions = run("chunked", [300])
    _, expected = run("single", [1]*300)
    assert sum(calls) == 300 and len([n for n in calls if n > 1]) >= 1
    assert len([c for c in calls[:10] if c == 1]) < 10  # the 200 steps to update_from (0.2 ps) take few calls
    np.testing.assert_array_equal(positions, expected)
    for name in ("KERNELS", "COLVAR"):
        assert (tmp_path/"chunked"/name).read_bytes() == (tmp_path/"single"/name).read_bytes()


def test_extra_bias_applied_energy_and_logging(tmp_path, platform_name):
    require_native()
    system = pair(mass=0)
    v = distance()
    restraint = HarmonicRestraint(system, v, .5, 30)
    second = HarmonicRestraint(system, v, .1, 10)
    bias = OPES(system, [v], pace=4, report_interval=4, extra_biases=[restraint, second.force], output_dir=tmp_path)
    sim = make_simulation(system, [[0, 0, 0], [.3, 0, 0]], platform_name)
    bias.step(sim, 8)
    bias.close()
    fields, _, colvar = read_table(tmp_path/"COLVAR")
    np.testing.assert_allclose(colvar[:, fields.index("opes.extra_bias")], .8)
    np.testing.assert_allclose(colvar[:, fields.index("opes.total_bias")], colvar[:, fields.index("opes.bias")]+.8)
    kernels = read_table(tmp_path/"KERNELS")[2]
    assert kernels[0, -1] == pytest.approx((-40+.8)/bias.kT, abs=1e-7)
    assert colvar[0, fields.index("opes.logweight")] == pytest.approx((-40+.8)/bias.kT, abs=1e-6)


def test_controls_validation():
    require_native()
    for kwargs in ({"sigma_mode": "bad"}, {"adaptive_sigma_stride": 10},
                   {"sigma_mode": "adaptive", "bias_factor": float("inf")},
                   {"sigma_mode": "adaptive", "adaptive_sigma_stride": 2},
                   {"update_from": -1}, {"update_until": -1},
                   {"excluded_regions": [[(.6, .4)]]}):
        system = pair()
        with pytest.raises(ValueError):
            OPES(system, [distance()], **kwargs)
        assert system.getNumForces() == 0
    system = pair()
    f = mm.CustomBondForce("r")
    with pytest.raises(ValueError, match="already"):
        OPES(system, [distance()], extra_biases=[f])
    system.addForce(f)
    other = mm.CustomBondForce("r")
    system.addForce(other)
    with pytest.raises(ValueError, match="dedicated"):
        OPES(system, [distance()], extra_biases=[f])
    with pytest.raises(ValueError, match="only"):
        OPESExplore(system, [distance()], extra_biases=[f])


def test_extra_bias_groups_cannot_be_changed_or_excluded():
    require_native()
    system = pair(mass=0)
    restraint = HarmonicRestraint(system, distance(), .5, 30)
    bias = OPES(system, [distance()], extra_biases=[restraint])
    sim = make_simulation(system, [[0, 0, 0], [.3, 0, 0]])
    sim.integrator.setIntegrationForceGroups(1 << bias.force.getForceGroup())
    with pytest.raises(ValueError, match="excludes"):
        bias.step(sim, 0)


def test_cli_adaptive_freeze_persists_and_unfreeze(tmp_path):
    require_native()
    args = ["run", "--method", "opes", "--platform", "Reference", "--steps", "40", "--pace", "10",
            "--report-interval", "10", "--adaptive-sigma", "--adaptive-sigma-stride", "20",
            "--sigma-min", ".01", "--output", str(tmp_path)]
    main(args)
    assert len(read_table(tmp_path/"KERNELS")[2]) == 3
    resume = args+["--resume", str(tmp_path/"restart.zip")]
    main(resume+["--freeze"])
    assert len(read_table(tmp_path/"KERNELS")[2]) == 3
    main(resume)
    assert len(read_table(tmp_path/"KERNELS")[2]) == 3
    main(resume+["--unfreeze"])
    assert len(read_table(tmp_path/"KERNELS")[2]) == 7
