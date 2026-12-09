from types import SimpleNamespace

import pytest

from plumm.profiling import WallProfiler


def test_nested_exclusive_accounting(monkeypatch):
    ticks = iter([0., 1., 3., 5.])
    monkeypatch.setattr("plumm.profiling.perf_counter", lambda: next(ticks))
    profiler = WallProfiler()
    with profiler.measure("outer"):
        with profiler.measure("inner"):
            pass
    records = profiler.snapshot()
    assert records["outer"] == dict(calls=1, inclusive_seconds=5., exclusive_seconds=3.)
    assert records["inner"] == dict(calls=1, inclusive_seconds=2., exclusive_seconds=2.)
    assert sum(r["exclusive_seconds"] for r in records.values()) == 5


def test_wrappers_restore_instance_and_class_methods_on_error():
    class Target:
        def method(self, value):
            if value < 0:
                raise ValueError("negative")
            return value*2

    target = Target()
    override = SimpleNamespace(method=lambda value: value+1)
    original = override.method
    with pytest.raises(ValueError, match="negative"):
        with WallProfiler() as profiler:
            profiler.wrap(target, "method", "target")
            profiler.wrap(override, "method", "override")
            assert target.method(3) == 6
            assert override.method(3) == 4
            target.method(-1)
    assert "method" not in vars(target)
    assert override.method is original
    assert profiler.snapshot()["target"]["calls"] == 2
    assert not profiler._stack


def test_attach_times_the_device_kernel_set_update():
    """With device KDE, deposition goes through CVBiasForce.depositKernels, which the profiler times."""
    import openmm as mm
    from openmm import app
    from conftest import require_native
    from plumm import OPES
    from plumm.systems import alanine
    require_native()
    topology, system, positions, variables = alanine()
    bias = OPES(system, variables, temperature=300, barrier=30, pace=10, report_interval=10)
    assert bias._device_kde
    simulation = app.Simulation(topology, system, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("Reference"))
    simulation.context.setPositions(positions)
    with WallProfiler() as profiler:
        profiler.attach(simulation, bias)
        bias.step(simulation, 30)
    assert profiler.snapshot()["kernel_set_update"]["calls"] == 3
    bias.close()
