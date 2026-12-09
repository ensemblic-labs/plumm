"""Run and benchmark PLUMM examples, reweight recorded trajectories, analyse umbrella windows, check a run, or
replay its biases through PLUMED."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
from openmm import unit

from .analysis import write_fes
from .runtime import benchmark, simulation_factory
from .opes import OPES
from .reweighting import TrajectoryReweighting
from .umbrella import UmbrellaAnalysis, UmbrellaWindow


def _reweight(args, parser):
    if args.colvar is None or not args.cvs or args.grid_min is None or args.grid_max is None:
        parser.error("reweight requires --colvar, --cvs, --grid-min and --grid-max")
    bins = args.bins*len(args.cvs) if len(args.bins) == 1 else args.bins
    if not len(args.cvs) == len(bins) == len(args.grid_min) == len(args.grid_max):
        parser.error("Provide bounds and bin counts for each CV (or one shared bin count)")
    if any(n < 1 or hi <= lo for n, lo, hi in zip(bins, args.grid_min, args.grid_max)):
        parser.error("Require positive bin counts and ordered grid bounds")
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("Analysis output directory must be empty")
    trajectory = TrajectoryReweighting.from_colvar(
        args.colvar, args.cvs, temperature=args.temperature, bias_columns=args.bias_columns,
        start=args.discard, stride=args.stride)
    edges = [np.linspace(lo, hi, n+1) for n, lo, hi in zip(bins, args.grid_min, args.grid_max)]
    fes = trajectory.fes(edges, blocks=args.blocks)
    estimate = trajectory.mean(trajectory.values, blocks=args.blocks)
    args.output.mkdir(parents=True, exist_ok=True)
    fes.write(args.output/"FES")
    summary = dict(n_samples=trajectory.n_samples, effective_sample_size=trajectory.effective_sample_size,
                   colvar=str(args.colvar), temperature=trajectory.temperature,
                   bias_columns=list(trajectory.bias_columns), discard=args.discard, stride=args.stride,
                   cvs=args.cvs, mean=np.asarray(estimate.value).tolist(), blocks=args.blocks,
                   mean_standard_error=None if estimate.standard_error is None else
                   np.asarray(estimate.standard_error).tolist())
    (args.output/"summary.json").write_text(json.dumps(summary, indent=2)+"\n")
    print(json.dumps(summary, indent=2))


def _umbrella(args, parser):
    if not args.window or not args.cvs or len(args.cvs) != 1 or args.grid_min is None or args.grid_max is None:
        parser.error("umbrella requires --window (repeated), one --cvs name, --grid-min and --grid-max")
    if args.grid_max[0] <= args.grid_min[0] or args.bins[0] < 1:
        parser.error("Require a positive bin count and ordered grid bounds")
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("Analysis output directory must be empty")
    windows = []
    for path, center, kappa in args.window:
        try:
            windows.append(UmbrellaWindow.from_colvar(Path(path), args.cvs[0], float(center), float(kappa),
                                                      start=args.discard, stride=args.stride))
        except ValueError as error:
            parser.error(str(error))
    variable = argparse.Namespace(name=args.cvs[0], periodic=args.period is not None,
                                  minimum=args.grid_min[0], maximum=args.grid_min[0]+(args.period or 0))
    analysis = UmbrellaAnalysis(windows, [variable], temperature=args.temperature)
    edges = np.linspace(args.grid_min[0], args.grid_max[0], args.bins[0]+1)
    fes = analysis.fes(edges, method=args.estimator, bootstrap=args.bootstrap, blocks=args.blocks or 10)
    args.output.mkdir(parents=True, exist_ok=True)
    fes.write(args.output/"FES")
    summary = dict(estimator=args.estimator, temperature=args.temperature, cv=args.cvs[0], period=args.period,
                   windows=[dict(colvar=path, center=float(c), kappa=float(k), samples=len(w.values))
                            for (path, c, k), w in zip(args.window, windows)],
                   window_free_energies=analysis.window_free_energies(args.estimator, edges).tolist(),
                   bootstrap=args.bootstrap, blocks=args.blocks or 10, discard=args.discard, stride=args.stride)
    (args.output/"summary.json").write_text(json.dumps(summary, indent=2)+"\n")
    print(json.dumps({k: v for k, v in summary.items() if k != "windows"}, indent=2))


def _check(args, parser):
    from .doctor import check_run, replica_consistency
    if args.path is None:
        parser.error("check requires the run directory: plumm check DIRECTORY")
    try:
        report = check_run(args.path, kernels_per_deposition=args.walkers)
    except FileNotFoundError as error:
        parser.error(str(error))
    result = report.to_dict()
    lines = [str(report)]
    if args.basins:
        if not args.cvs or len(args.cvs) != 1:
            parser.error("check --basins requires one --cvs name")
        try:
            rows, findings = replica_consistency(args.path, args.cvs[0], (args.basins[:2], args.basins[2:]),
                                                 temperature=args.temperature, discard=args.discard_time,
                                                 blocks=args.blocks or 5)
        except ValueError as error:
            parser.error(str(error))
        result["replica_consistency"] = rows
        result["findings"] += [vars(finding) for finding in findings]
        lines += [str(finding) for finding in findings]
        lines += [f"replica {row['replica']}: dF = {row['delta_f']:.3f} +- {row['error']:.3f} kJ/mol "
                  f"({row['samples']} samples, {row['effective_samples']:.0f} effective)" for row in rows]
    print(json.dumps(result, indent=2) if args.json else "\n".join(lines))
    return 0 if report.ok else 1


def _replay(args, parser):
    from .replay import replay_run
    if args.path is None:
        parser.error("replay requires the run directory: plumm replay DIRECTORY")
    try:
        report = replay_run(args.path, checkpoint=args.checkpoint, plumed=args.plumed, rtol=args.rtol, atol=args.atol,
                            keep=args.keep)
    except FileNotFoundError as error:
        parser.error(str(error))
    lines = [str(report)]
    for name, table in report.summary["tables"].items():
        worst = ", ".join(f"{column} {value:.1e}" for column, value in table["max_deviation"].items())
        rounding = table.get("cv_rounding")
        if rounding and rounding["rows"]:
            worst += (f"; {rounding['rows']} rows where the printed CV leaves the bias open by up to "
                      f"{rounding['largest']:.1e}")
        lines.append(f"{name}: {table['rows']} rows; largest deviations: {worst}")
    print(json.dumps(report.to_dict(), indent=2) if args.json else "\n".join(lines))
    return 0 if report.ok else 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["run", "benchmark", "reweight", "umbrella", "check", "replay"])
    parser.add_argument("path", nargs="?", type=Path, help="check, replay: the run directory")
    parser.add_argument("--walkers", type=int, default=1, help="check: walkers that share each bias")
    parser.add_argument("--basins", type=float, nargs=4, metavar=("A_MIN", "A_MAX", "B_MIN", "B_MAX"),
                        help="check: also compare F_B-F_A of the --cvs column between the replicas")
    parser.add_argument("--discard-time", type=float, default=0, help="check --basins: ps left out at the start")
    parser.add_argument("--json", action="store_true", help="check, replay: print the report as JSON")
    parser.add_argument("--checkpoint", type=Path, help="replay: the directory of replica-N.zip archives (default "
                        "DIRECTORY/checkpoint), or the archive of a single simulation")
    parser.add_argument("--plumed", default="plumed", help="replay: the PLUMED executable")
    parser.add_argument("--rtol", type=float, default=1e-6, help="replay: relative tolerance")
    parser.add_argument("--atol", type=float, default=1e-4, help="replay: absolute tolerance in kJ/mol")
    parser.add_argument("--keep", type=Path, help="replay: keep PLUMED's input and output in this directory")
    parser.add_argument("--system", choices=["oscillator", "alanine"], default="oscillator")
    parser.add_argument("--method", choices=["unbiased", "restraint", "metadynamics", "opes", "opes-explore"], default="metadynamics")
    parser.add_argument("--platform", choices=["auto", "CUDA", "CPU", "Reference"], default="auto")
    parser.add_argument("--steps", type=int, default=10000)
    parser.add_argument("--pace", type=int, default=500)
    parser.add_argument("--report-interval", type=int, default=500)
    parser.add_argument("--cpu-threads", type=int, default=1)
    parser.add_argument("--output", type=Path, default=Path("outputs/run"))
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--barrier", type=float, default=40, help="OPES barrier in kJ/mol")
    parser.add_argument("--bias-factor", type=float, help="Override the target bias factor")
    parser.add_argument("--fixed-sigma", action="store_true", help="Disable OPES Silverman bandwidth shrinking")
    parser.add_argument("--compression-threshold", type=float, default=1.0)
    parser.add_argument("--adaptive-sigma", action="store_true", help="Estimate OPES widths from every-step CV fluctuations")
    parser.add_argument("--adaptive-sigma-stride", type=int)
    parser.add_argument("--backend", choices=["host", "device"],
                        help="device: all compiled features (device bias, device deposition and, with "
                             "--adaptive-sigma, the device tracker); not combined with the three options below")
    parser.add_argument("--sigma-tracker", choices=["host", "device"],
                        help="Sample adaptive-sigma statistics on the host or with the compiled tracker")
    parser.add_argument("--bias-backend", choices=["customcv", "device"],
                        help="Evaluate the grid bias with OpenMM CustomCVForce or the compiled CV bias force")
    parser.add_argument("--deposition", choices=["host", "device"],
                        help="Deposit from Python at each pace, or inside the compiled bias force "
                             "(requires --bias-backend device)")
    parser.add_argument("--sigma-min", type=float, nargs="+")
    parser.add_argument("--exclude-region", type=float, nargs="+", action="append",
                        help="Excluded box: lower upper per CV; repeat for multiple boxes")
    parser.add_argument("--update-from", type=float, default=0, help="Begin OPES updates at this time in ps")
    parser.add_argument("--update-until", type=float, help="Stop OPES updates at this time in ps (exclusive)")
    freeze = parser.add_mutually_exclusive_group()
    freeze.add_argument("--freeze", action="store_true", help="Apply a static OPES bias; preserve it on restart")
    freeze.add_argument("--unfreeze", action="store_true", help="Resume updates of a frozen OPES checkpoint")
    parser.add_argument("--colvar", type=Path)
    parser.add_argument("--cvs", nargs="+")
    parser.add_argument("--bias-columns", nargs="+")
    parser.add_argument("--temperature", type=float, default=300, help="Analysis temperature in kelvin")
    parser.add_argument("--grid-min", nargs="+", type=float)
    parser.add_argument("--grid-max", nargs="+", type=float)
    parser.add_argument("--bins", nargs="+", type=int, default=[100])
    parser.add_argument("--discard", type=int, default=0, help="Discard this many initial COLVAR rows")
    parser.add_argument("--stride", type=int, default=1, help="Analyze every Nth retained row")
    parser.add_argument("--blocks", type=int, default=0, help="Equal contiguous jackknife blocks; zero disables errors")
    parser.add_argument("--window", nargs=3, action="append", metavar=("COLVAR", "CENTER", "KAPPA"),
                        help="umbrella: one harmonic window (repeat); KAPPA in kJ/mol/(CV unit)^2")
    parser.add_argument("--estimator", choices=["mbar", "wham"], default="mbar", help="umbrella estimator")
    parser.add_argument("--bootstrap", type=int, default=0,
                        help="umbrella: block-bootstrap resamples for errors (blocks per window: --blocks or 10)")
    parser.add_argument("--period", type=float, help="umbrella: CV period for a periodic CV (e.g. 6.2831853 rad)")
    args = parser.parse_args(argv)
    if args.command == "check":
        return _check(args, parser)
    if args.command == "replay":
        return _replay(args, parser)
    if args.path is not None:
        parser.error(f"unrecognized argument {args.path}")
    if args.command == "reweight":
        return _reweight(args, parser)
    if args.command == "umbrella":
        return _umbrella(args, parser)
    if args.temperature != 300:
        parser.error("--temperature applies to reweight and umbrella; bundled simulations use 300 K")
    if args.method not in {"opes", "opes-explore"} and (
        args.adaptive_sigma or args.adaptive_sigma_stride is not None or args.sigma_min is not None or
        args.sigma_tracker not in {None, "host"} or
        args.exclude_region or args.update_from != 0 or args.update_until is not None
    ):
        parser.error("Adaptive-sigma and update controls require --method opes or opes-explore")
    if min(args.steps, args.pace, args.report_interval, args.cpu_threads) <= 0:
        parser.error("steps, pace, report-interval and cpu-threads must be positive")
    if args.resume and (args.method not in {"metadynamics", "opes", "opes-explore"} or args.platform == "auto"):
        parser.error("Resume requires metadynamics/opes/opes-explore and the original explicit platform")
    if args.backend and (args.sigma_tracker or args.bias_backend or args.deposition):
        parser.error("--backend cannot be combined with --sigma-tracker, --bias-backend or --deposition")
    if ((args.backend == "device" or args.bias_backend not in {None, "customcv"}) and
            args.method not in {"metadynamics", "opes", "opes-explore"}):
        parser.error("--backend/--bias-backend device requires metadynamics, opes or opes-explore")
    if args.deposition == "device" and args.bias_backend != "device":
        parser.error("--deposition device requires --bias-backend device")
    if (args.freeze or args.unfreeze) and args.method not in {"opes", "opes-explore"}:
        parser.error("freeze/unfreeze requires OPES")
    regions = []
    for region in args.exclude_region or []:
        if len(region) % 2:
            parser.error("Excluded regions require lower/upper pairs")
        regions.append(list(zip(region[::2], region[1::2])))
    bias_options = dict(barrier=args.barrier, bias_factor=args.bias_factor,
                        adaptive_sigma=not args.fixed_sigma, compression_threshold=args.compression_threshold,
                        sigma_mode="adaptive" if args.adaptive_sigma else "specified",
                        adaptive_sigma_stride=args.adaptive_sigma_stride, sigma_min=args.sigma_min,
                        sigma_tracker=args.sigma_tracker, bias_backend=args.bias_backend,
                        deposition=args.deposition, backend=args.backend, excluded_regions=regions, update_from=args.update_from, update_until=args.update_until)
    measurements = None
    if args.command == "benchmark" or args.platform == "auto":
        measurements = benchmark(args.system, args.method, steps=args.steps if args.command == "benchmark" else 3000,
                                 pace=args.pace, report_interval=args.report_interval, **bias_options)
        print(json.dumps(measurements, indent=2))
        if args.command == "benchmark":
            return
        args.platform = measurements["selected"]["platform"]
        args.cpu_threads = measurements["selected"]["cpu_threads"]
    if args.output.exists() and any(args.output.iterdir()) and not args.resume:
        parser.error("Output directory is nonempty; choose a new path or resume a checkpoint")
    args.output.mkdir(parents=True, exist_ok=True)
    simulation, bias, variables = simulation_factory(
        args.system, args.method, args.platform, output_dir=args.output,
        cpu_threads=args.cpu_threads, pace=args.pace, report_interval=args.report_interval, **bias_options)
    try:
        if args.resume:
            bias.load_checkpoint(simulation, args.resume)
        if args.freeze:
            bias.freeze()
        elif args.unfreeze:
            bias.unfreeze()
        start = time.perf_counter()
        if bias:
            bias.step(simulation, args.steps)
        else:
            simulation.step(args.steps)
        state = simulation.context.getState(energy=True, positions=True)
        elapsed = time.perf_counter()-start
        if not np.isfinite(state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)):
            raise ValueError("Nonfinite simulation energy")
        if bias:
            bias.save_checkpoint(simulation, args.output/"restart.zip")
            fes = args.output/f"FES.{simulation.currentStep}"
            if isinstance(bias, OPES):
                bias.write_fes(fes)
            else:
                write_fes(args.output/"HILLS", fes, variables)
        else:
            simulation.saveCheckpoint(str(args.output/"restart.chk"))
        dt = simulation.integrator.getStepSize().value_in_unit(unit.picosecond)
        result = dict(system=args.system, method=args.method, platform=args.platform,
                      cpu_threads=args.cpu_threads, step=simulation.currentStep,
                      elapsed_seconds=elapsed, ns_per_day=args.steps*dt/1000*86400/elapsed,
                      hill_count=bias.hill_count if bias else 0,
                      final_energy_kj_mol=state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole),
                      platform_benchmark=measurements)
        if isinstance(bias, OPES):
            result.pop("hill_count")
            result.update(deposition_count=bias.deposition_count, kernel_count=bias.kernel_count,
                          neff=bias.neff, zed=bias.estimator.Zed, frozen=bias.frozen, sigma_mode=bias.sigma_mode)
        if args.system == "oscillator":
            positions = state.getPositions(asNumpy=True).value_in_unit(unit.nanometer)
            result["final_distance_nm"] = float(np.linalg.norm(positions[1]-positions[0]))
        (args.output/f"summary.{simulation.currentStep}.json").write_text(json.dumps(result, indent=2)+"\n")
        print(json.dumps(result, indent=2))
    finally:
        if bias:
            bias.close()
        for reporter in simulation.reporters:
            reporter.close()


if __name__ == "__main__":
    main()
