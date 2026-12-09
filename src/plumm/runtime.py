"""Measure platform choice using fresh disposable simulations."""

import gc
from pathlib import Path
import statistics
import tempfile
import time

import openmm as mm
from openmm import app, unit

from . import COLVARReporter, HarmonicRestraint, Metadynamics, OPES, OPESExplore
from .systems import build


def simulation_factory(system_name, method, platform_name, *, output_dir=None,
                       cpu_threads=1, pace=500, report_interval=500, seed=1234, barrier=40,
                       bias_factor=None, adaptive_sigma=True, compression_threshold=1.0,
                       sigma_mode="specified", adaptive_sigma_stride=None, sigma_min=None,
                       excluded_regions=None, update_from=0, update_until=None, sigma_tracker=None,
                       bias_backend=None, deposition=None, backend=None):
    topology, system, positions, variables = build(system_name)
    bias = None
    restraint = None
    if method in {"metadynamics", "opes", "opes-explore"}:
        basins = ([[(0.2, 0.3)], [(0.3, 0.4)]] if system_name == "oscillator" else
                  [[(-3.141592653589793, 0), (-3.141592653589793, 3.141592653589793)],
                   [(0, 3.141592653589793), (-3.141592653589793, 3.141592653589793)]])
        if method == "metadynamics":
            bias = Metadynamics(system, variables, pace=pace, report_interval=report_interval,
                                height=0.5 if system_name == "oscillator" else 1.2,
                                bias_factor=6 if bias_factor is None else bias_factor,
                                output_dir=output_dir, basins=basins, bias_backend=bias_backend,
                                deposition=deposition, backend=backend)
        else:
            bias_class = OPESExplore if method == "opes-explore" else OPES
            bias = bias_class(system, variables, pace=pace, report_interval=report_interval, barrier=barrier,
                        bias_factor=bias_factor, adaptive_sigma=adaptive_sigma,
                        compression_threshold=compression_threshold,
                        sigma_mode=sigma_mode, adaptive_sigma_stride=adaptive_sigma_stride, sigma_min=sigma_min,
                        excluded_regions=excluded_regions, update_from=update_from, update_until=update_until,
                        sigma_tracker=sigma_tracker, bias_backend=bias_backend, deposition=deposition,
                        backend=backend,
                        output_dir=output_dir, basins=basins)
    elif method == "restraint":
        restraint = HarmonicRestraint(system, variables[0], center=0.6 if system_name == "oscillator" else -1,
                                      k=2000 if system_name == "oscillator" else 100)
    elif method != "unbiased":
        raise ValueError(f"Unknown method {method}")
    dt = 0.004
    integrator = mm.LangevinMiddleIntegrator(300*unit.kelvin, 1/unit.picosecond, dt*unit.picosecond)
    integrator.setRandomNumberSeed(seed)
    platform = mm.Platform.getPlatformByName(platform_name)
    properties = {}
    if platform_name == "CPU":
        properties["Threads"] = str(cpu_threads)
    elif platform_name == "CUDA":
        properties.update(Precision="mixed", DeterministicForces="true")
    simulation = app.Simulation(topology, system, integrator, platform, properties)
    simulation.context.setPositions(positions)
    simulation.minimizeEnergy(maxIterations=1000)
    simulation.context.setVelocitiesToTemperature(300*unit.kelvin, seed)
    if restraint is not None and output_dir is not None:
        reporter = COLVARReporter(Path(output_dir)/"COLVAR", restraint, report_interval)
        reporter.initialize(simulation)
        simulation.reporters.append(reporter)
    return simulation, bias, variables


def benchmark(system_name, method="metadynamics", *, steps=3000, repeats=3,
              warmup=500, pace=500, report_interval=500, **bias_options):
    """Benchmark actual biased workloads including reporting and deposition.

    Synchronize at timing boundaries; use medians over repeated step chunks.
    Record unavailable platforms rather than silently treating them as CPU.
    """
    if steps <= 0 or repeats <= 0 or warmup < 0:
        raise ValueError("Invalid benchmark lengths")
    records = []
    for name, threads in [("Reference", 1), ("CPU", 1), ("CPU", 2), ("CUDA", 1)]:
        record = dict(platform=name, cpu_threads=threads)
        simulation = bias = None
        try:
            with tempfile.TemporaryDirectory(prefix="plumm-bench-") as output:
                simulation, bias, _ = simulation_factory(
                    system_name, method, name, cpu_threads=threads, output_dir=output,
                    pace=pace, report_interval=report_interval, **bias_options)
                step = (lambda n: bias.step(simulation, n)) if bias else simulation.step
                step(warmup)
                simulation.context.getState(energy=True)
                seconds = []
                for _ in range(repeats):
                    start = time.perf_counter()
                    step(steps)
                    simulation.context.getState(energy=True)
                    seconds.append(time.perf_counter()-start)
                median = statistics.median(seconds)
                dt = simulation.integrator.getStepSize().value_in_unit(unit.picosecond)
                record.update(seconds=seconds, median_seconds=median,
                              ns_per_day=steps*dt/1000*86400/median,
                              steps_per_second=steps/median)
        except mm.OpenMMException as error:
            record["unavailable"] = str(error)
        finally:
            if bias is not None:
                bias.close()
            if simulation is not None:
                for reporter in simulation.reporters:
                    reporter.close()
            del simulation, bias
            gc.collect()
        records.append(record)
    usable = [r for r in records if "median_seconds" in r]
    if not usable:
        raise RuntimeError(f"No usable platforms: {records}")
    selected = min(usable, key=lambda r: r["median_seconds"])
    return dict(system=system_name, method=method, steps=steps, repeats=repeats,
                warmup=warmup, pace=pace, report_interval=report_interval,
                openmm_version=mm.__version__, results=records,
                selected=dict(platform=selected["platform"], cpu_threads=selected["cpu_threads"]))
