"""Compensated (double-double) incremental updates of the OPES probability grid at high barriers."""

import numpy as np
import pytest

from plumm import OPES
from plumm.systems import alanine, oscillator
from conftest import make_simulation, require_native


def test_added_then_removed_kernel_cancels_exactly():
    _, system, _, variables = alanine()
    bias = OPES(system, variables, backend="host")
    rng = np.random.default_rng(3)
    centers = rng.uniform(-3, 3, (40, 2))
    sigmas = rng.uniform(.1, .4, (40, 2))
    amplitudes = rng.lognormal(0, 2, 40)
    high = np.zeros_like(bias.grid)
    bias._accumulate_grid(high, centers, sigmas, amplitudes)
    low = np.zeros_like(high)
    before = high.copy()
    # A wide, large kernel: plain double addition and subtraction would not restore P.
    extra = (np.array([[.3, -.2]]), np.array([[1.5, 1.5]]), np.array([1e6]))
    bias._accumulate_compensated(high, low, *extra)
    bias._accumulate_compensated(high, low, extra[0], extra[1], -extra[2])
    np.testing.assert_array_equal(high, before)
    np.testing.assert_array_equal(low, 0)
    plain = before.copy()
    bias._accumulate_grid(plain, *extra)
    bias._accumulate_grid(plain, extra[0], extra[1], -extra[2])
    assert np.any(plain != before)


def run(backend, platform, steps=600, barrier=50, replay=False):
    _, system, positions, variables = oscillator()
    bias = OPES(system, variables, barrier=barrier, pace=5, report_interval=10**6, bias_backend=backend)
    sim = make_simulation(system, positions, platform, langevin=True)
    updates = []
    for i in range(steps//10):
        if replay:
            # Keep centers and weights identical across force conventions.
            for _ in range(2):
                bias._deposit([.5+.05*np.sin(i*.3)], 0., sim.context)
        else:
            bias.step(sim, 10)
        updates.append(bias._probability_updates)
    e = bias.estimator
    full = np.zeros_like(bias.grid)
    bias._accumulate_grid(full, e._np_centers, e._np_sigmas, e._np_amps)
    result = dict(updates=updates, probability=bias._probability_sum.copy(), full=full, grid=bias.grid.copy(),
                  epsilon=bias.epsilon, kernels=bias.kernel_count)
    bias.close()
    return result


def test_high_barrier_takes_incremental_updates_within_tolerance(platform_name):
    result = run("customcv", platform_name)
    # epsilon ~ 1e-9: plain double accumulation failed the 1e-5*epsilon bound at every deposition.
    assert result["epsilon"] < 1e-8
    assert max(result["updates"]) > 50 and result["kernels"] > 1
    # Incremental P stays within rounding of a fresh full rebuild from the final kernels.
    np.testing.assert_allclose(result["probability"], result["full"], rtol=1e-12,
                               atol=1e-12*np.abs(result["full"]).max())


def test_high_barrier_device_decisions_match_host(platform_name):
    require_native()
    host = run("customcv", platform_name, steps=300, replay=True)
    device = run("device", platform_name, steps=300, replay=True)
    assert device["updates"] == host["updates"] and max(host["updates"]) > 10
    # Compare the same deposited kernels independently of the integration force.
    np.testing.assert_allclose(device["probability"], host["probability"], rtol=1e-8,
                               atol=1e-10*np.abs(host["probability"]).max())
    np.testing.assert_allclose(device["probability"], device["full"], rtol=1e-12,
                               atol=1e-12*np.abs(device["full"]).max())


def test_checkpoints_without_residual_still_restore(tmp_path):
    _, system, positions, variables = oscillator()
    bias = OPES(system, variables, barrier=50, pace=5, report_interval=5, output_dir=tmp_path, backend="host")
    sim = make_simulation(system, positions, langevin=True)
    bias.step(sim, 200)
    state = bias._adaptive_state()
    assert state["probability_low"] is not None
    del state["probability_low"]  # As written before compensated updates.
    bias._restore_adaptive_state(state)
    np.testing.assert_array_equal(bias._probability_low, 0)
    updates = []
    for _ in range(20):
        bias.step(sim, 10)
        updates.append(bias._probability_updates)
    assert max(updates) > 0
    bias.close()
