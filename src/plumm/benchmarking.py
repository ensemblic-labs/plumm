"""Reproducible solvated-protein OPES performance experiments.

Run with ``python -m plumm.benchmarking --help``. Preparation and each case
run in separate processes in a suite. Timed windows exclude setup/warmup.
"""

import argparse
from collections import Counter
from contextlib import nullcontext
import csv
import hashlib
import json
import math
from pathlib import Path
import platform as host_platform
import random
import statistics
import subprocess
import sys
import time

import cvpack
import numpy as np
import openmm as mm
from openmm import app, unit

from .opes import OPES, OPESExplore
from .profiling import WallProfiler
from .variables import Variable


DEFAULT_CASES = ("unbiased", "unbiased-single-step", "frozen", "frozen-single-step", "fixed", "adaptive")
CASES = (*DEFAULT_CASES, "frozen-cv-read", "frozen-derivatives-single-step", "frozen-derivative-read",
         "adaptive-device", "frozen-device-bias", "fixed-device-bias", "adaptive-device-bias",
         "fixed-device-deposit", "adaptive-device-deposit")
ADAPTIVE_CASES = ("adaptive", "adaptive-device", "adaptive-device-bias", "adaptive-device-deposit")
# backend="device": deposition inside the force too, with no host stop until the end of a window.
DEVICE_DEPOSIT_CASES = ("fixed-device-deposit", "adaptive-device-deposit")
# Cases whose bias, CVs and forces are evaluated by the compiled CVBiasForce.
DEVICE_BIAS_CASES = ("frozen-device-bias", "fixed-device-bias", "adaptive-device-bias")
DERIVATIVE_CASES = ("frozen-derivatives-single-step", "frozen-derivative-read")
CVS = ("torsions", "rmsd", "contacts")
GPU_FIELDS = ("uuid", "timestamp", "pstate", "temperature.gpu", "power.draw", "enforced.power.limit",
              "clocks.current.graphics", "clocks.current.memory",
              "clocks_event_reasons.sw_thermal_slowdown", "clocks_event_reasons.hw_thermal_slowdown",
              "clocks_event_reasons_counters.sw_thermal_slowdown",
              "clocks_event_reasons_counters.hw_thermal_slowdown")


def _write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False)+"\n")


def _sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _command_output(command):
    try:
        result = subprocess.run(command, capture_output=True, text=True, check=True, timeout=10)
        return result.stdout.strip()
    except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired):
        return None


def environment():
    return dict(python=sys.version, openmm=mm.__version__, cvpack=cvpack.__version__,
                numpy=np.__version__, host=host_platform.platform(),
                cpu=host_platform.processor(),
                gpu=_command_output(["nvidia-smi", "--query-gpu=name,driver_version,memory.total",
                                     "--format=csv,noheader"]),
                git_commit=_command_output(["git", "rev-parse", "HEAD"]),
                git_status=_command_output(["git", "status", "--short"]))


def gpu_telemetry(args):
    """Query outside timing windows; counters detect transient thermal events."""
    if args.platform != "CUDA":
        return None
    raw = _command_output(["nvidia-smi", f"--id={args.device}",
                           "--query-gpu="+",".join(GPU_FIELDS), "--format=csv,noheader,nounits"])
    if raw is None:
        return None
    return [dict(zip(GPU_FIELDS, (item.strip() for item in row))) for row in csv.reader(raw.splitlines())]


def hardware_warnings(before, after):
    warnings = []
    if before is None or after is None:
        return warnings
    for new in after:
        old = next((r for r in before if r["uuid"] == new["uuid"]), {})
        for kind in ("sw", "hw"):
            active = f"clocks_event_reasons.{kind}_thermal_slowdown"
            counter = f"clocks_event_reasons_counters.{kind}_thermal_slowdown"
            increased = (new.get(counter, "").isdigit() and old.get(counter, "").isdigit()
                         and int(new[counter]) > int(old[counter]))
            if new.get(active) == "Active" or old.get(active) == "Active" or increased:
                warnings.append(f"{new['uuid']}: {kind} thermal throttling during timed window")
        try:
            if float(new["enforced.power.limit"]) < .9*float(old["enforced.power.limit"]):
                warnings.append(f"{new['uuid']}: enforced power limit fell during timed window")
        except (KeyError, ValueError):
            pass
    return warnings


def platform_settings(name, cpu_threads=1, device="0"):
    platform = mm.Platform.getPlatformByName(name)
    properties = {}
    if name == "CUDA":
        properties = dict(Precision="mixed", DeterministicForces="true", DeviceIndex=device)
    elif name == "CPU":
        properties = dict(Threads=str(cpu_threads))
    return platform, properties


def make_simulation(topology, system, args):
    integrator = mm.LangevinMiddleIntegrator(300*unit.kelvin, 1/unit.picosecond,
                                           .002*unit.picosecond)
    integrator.setRandomNumberSeed(args.seed)
    platform, properties = platform_settings(args.platform, args.cpu_threads, args.device)
    return app.Simulation(topology, system, integrator, platform, properties)


def prepare(args):
    """Cache a solvated villin system using OpenMM's bundled starting structure."""
    if args.box_edge < 5 or args.equilibration < 0:
        raise ValueError("Require box-edge >= 5 nm and nonnegative equilibration")
    args.output.mkdir(parents=True, exist_ok=False)
    data = Path(app.__file__).parent/"data"
    source = data/"test.pdb" if args.pdb is None else args.pdb
    pdb = app.PDBFile(str(source))
    model = app.Modeller(pdb.topology, pdb.positions)
    # The benchmark accepts a complete, protonated protein. Strip solvent/ions
    # and retain residues with alpha carbons; fail in createSystem if incomplete.
    model.delete([r for r in model.topology.residues()
                  if not any(a.name == "CA" for a in r.atoms())])
    if model.topology.getNumAtoms() == 0:
        raise ValueError("No protein residues with alpha carbons in input")
    protein_atoms = model.topology.getNumAtoms()
    forcefield = app.ForceField("amber14-all.xml", "amber14/tip3p.xml")
    random.seed(args.seed)  # Modeller selects replacement ions using Python RNG.
    model.addSolvent(forcefield, model="tip3p", boxSize=mm.Vec3(*([args.box_edge]*3))*unit.nanometer,
                     ionicStrength=.15*unit.molar, neutralize=True)
    system = forcefield.createSystem(model.topology, nonbondedMethod=app.PME,
                                    nonbondedCutoff=1*unit.nanometer, constraints=app.HBonds,
                                    rigidWater=True, ewaldErrorTolerance=5e-4)
    sim = make_simulation(model.topology, system, args)
    sim.context.setPositions(model.positions)
    print(f"Preparing {system.getNumParticles()} atoms ({protein_atoms} protein); minimizing", flush=True)
    sim.minimizeEnergy(maxIterations=1000)
    sim.context.setVelocitiesToTemperature(300*unit.kelvin, args.seed)
    print(f"Equilibrating for {args.equilibration} steps", flush=True)
    sim.step(args.equilibration)
    sim.context.setTime(0)
    sim.context.setStepCount(0)
    state = sim.context.getState(positions=True, velocities=True, energy=True)
    energy = state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
    if not np.isfinite(energy):
        raise RuntimeError("Non-finite prepared energy")
    (args.output/"system.xml").write_text(mm.XmlSerializer.serialize(system))
    (args.output/"state.xml").write_text(mm.XmlSerializer.serialize(state))
    with (args.output/"topology.pdb").open("w") as handle:
        app.PDBFile.writeFile(model.topology, state.getPositions(), handle)
    # Include all Amber14 XMLs: amber14-all.xml includes subsidiary files.
    ff_paths = [data/"amber14-all.xml", *sorted((data/"amber14").glob("*.xml"))]
    metadata = dict(schema_version=1, source=str(source.resolve()), source_sha256=_sha256(source),
                    description="Solvated protein performance fixture; short NVT relaxation, not a production ensemble",
                    atoms=system.getNumParticles(), protein_atoms=protein_atoms,
                    residues=dict(Counter(r.name for r in model.topology.residues())),
                    box_edge_nm=args.box_edge, temperature_K=300, timestep_ps=.002,
                    friction_per_ps=1, forcefields=["amber14-all.xml", "amber14/tip3p.xml"],
                    nonbonded_method="PME", cutoff_nm=1, ewald_error_tolerance=5e-4,
                    constraints="HBonds", rigid_water=True, ionic_strength_M=.15,
                    seed=args.seed, equilibration_steps=args.equilibration,
                    potential_energy_kJ_mol=energy, environment=environment(),
                    forcefield_sha256={str(p.relative_to(data)): _sha256(p) for p in ff_paths},
                    files={name: _sha256(args.output/name)
                           for name in ("system.xml", "state.xml", "topology.pdb")})
    _write_json(args.output/"metadata.json", metadata)
    print(json.dumps(dict(prepared=str(args.output), atoms=metadata["atoms"])), flush=True)


def load_prepared(path):
    metadata = json.loads((path/"metadata.json").read_text())
    for name, digest in metadata["files"].items():
        if _sha256(path/name) != digest:
            raise ValueError(f"Prepared fixture checksum mismatch: {name}")
    topology = app.PDBFile(str(path/"topology.pdb")).topology
    system = mm.XmlSerializer.deserialize((path/"system.xml").read_text())
    state = mm.XmlSerializer.deserialize((path/"state.xml").read_text())
    return topology, system, state, metadata


def make_variables(topology, system, positions, kind):
    residues = [r for r in topology.residues() if any(a.name == "CA" for a in r.atoms())]
    if kind == "torsions":
        # Find an interior residue with complete phi/psi atom names, avoiding
        # chain boundaries; choose near the centre of the protein.
        candidates = []
        for before, middle, after in zip(residues, residues[1:], residues[2:]):
            if not before.chain is middle.chain is after.chain:
                continue
            maps = [{a.name: a.index for a in r.atoms()} for r in (before, middle, after)]
            if "C" in maps[0] and {"N", "CA", "C"} <= maps[1].keys() and "N" in maps[2]:
                candidates.append(maps)
        if not candidates:
            raise ValueError("No complete interior protein residue for phi/psi")
        before, middle, after = candidates[len(candidates)//2]
        indices = [(before["C"], middle["N"], middle["CA"], middle["C"]),
                   (middle["N"], middle["CA"], middle["C"], after["N"])]
        return [Variable(cvpack.Torsion(*atoms, pbc=True, name=name), .25, -math.pi, math.pi, 129)
                for atoms, name in zip(indices, ("phi", "psi"))], [.1, .1]
    if kind == "rmsd":
        group = [a.index for r in residues for a in r.atoms() if a.element != app.element.hydrogen]
        if len({r.chain.index for r in residues}) != 1:
            raise ValueError("RMSD benchmark requires one connected protein chain")
        return [Variable(cvpack.RMSD(positions, group, system.getNumParticles(), name="rmsd"),
                         .03, 0, 1.5, 401)], [.01]
    if kind == "contacts":
        # Heavy-atom contacts (normalised by their initial count) and radius of gyration: a 2D protein workload.
        group = [a.index for r in residues for a in r.atoms() if a.element != app.element.hydrogen]
        nonbonded = next(f for f in system.getForces() if isinstance(f, mm.NonbondedForce))
        counter = cvpack.NumberOfContacts(group, group, nonbonded, thresholdDistance=.45*unit.nanometer)
        probe = mm.System()
        for i in range(system.getNumParticles()):
            probe.addParticle(system.getParticleMass(i))
        probe.setDefaultPeriodicBoxVectors(*system.getDefaultPeriodicBoxVectors())
        probe.addForce(mm.XmlSerializer.deserialize(mm.XmlSerializer.serialize(counter)))
        context = mm.Context(probe, mm.VerletIntegrator(.001), mm.Platform.getPlatformByName("Reference"))
        context.setPositions(positions)
        initial = context.getState(energy=True).getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
        del context
        xyz = np.array(positions.value_in_unit(unit.nanometer))[group]
        rg = float(np.sqrt(np.mean(np.sum((xyz-xyz.mean(axis=0))**2, axis=1))))
        contacts = cvpack.NumberOfContacts(group, group, nonbonded, reference=initial,
                                           thresholdDistance=.45*unit.nanometer, name="contacts")
        return [Variable(contacts, .02, .5, 1.5, 201),
                Variable(cvpack.RadiusOfGyration(group, name="rg"), .01, rg-.3, rg+.3, 121)], [.005, .003]
    raise ValueError(f"Unknown CV workload: {kind}")


def bias_snapshot(bias):
    if bias is None:
        return None
    return dict(depositions=bias.deposition_count, kernels=bias.kernel_count,
                sigma_samples=bias._adaptive_counter, sigmas=list(bias.estimator.sigma_vals))


def add_cv_probes(bias):
    """Benchmark-only CV readout through dV/dp at p=0; call before Context creation.

    The added linear terms leave the potential unchanged at zero parameters.
    Reading parameter derivatives avoids the inner getState(Energy) call and its
    unused kinetic energy calculation. This still evaluates CustomCVForce and
    returns scalar values to the host; it is not device-resident tracking.
    """
    names = [f"plumm_benchmark_probe_{i}" for i in range(len(bias.variables))]
    expression = bias.force.getEnergyFunction()
    for i, name in enumerate(names):
        bias.force.addGlobalParameter(name, 0)
        bias.force.addEnergyParameterDerivative(name)
        expression += f"+{name}*s{i}"
    bias.force.setEnergyFunction(expression)
    return names


def read_cv_probes(bias, names, get_state):
    """Use a saved getState binding to avoid mislabelling this as an energy read."""
    state = get_state(parameterDerivatives=True, groups={bias.force.getForceGroup()})
    derivatives = state.getEnergyParameterDerivatives()
    return [derivatives[name] for name in names]


def profile_markdown(result):
    records = result["profile"]
    total = records["measurement"]["inclusive_seconds"]
    lines = [f"# {result['cv']} / {result['case']} host timing profile", "",
             "Instrumented wall times, including waits inside OpenMM; inclusive categories overlap.", ""]
    if not result["valid_for_comparison"]:
        lines.extend(["**Hardware throttling detected: unsuitable for throughput comparisons.**", ""])
    lines.extend(["| Category | Calls | Inclusive ms | Exclusive ms | Exclusive % of window |",
                  "| --- | ---: | ---: | ---: | ---: |"])
    for name, record in records.items():
        lines.append(f"| {name} | {record['calls']} | {1000*record['inclusive_seconds']:.3f} | "
                     f"{1000*record['exclusive_seconds']:.3f} | {100*record['exclusive_seconds']/total:.2f} |")
    return "\n".join(lines)+"\n"


def validate_run(args):
    if args.steps <= 0 or args.repeats <= 0 or args.pace <= 0 or args.sigma_stride < args.pace:
        raise ValueError("Positive steps/repeats/pace and sigma-stride >= pace required")
    if args.warmup < args.sigma_stride or args.warmup % args.pace or args.steps % args.pace:
        raise ValueError("Warmup must cover sigma-stride; warmup and steps must be multiples of pace")
    if args.nvtx and not args.profile:
        raise ValueError("--nvtx requires --profile")
    if args.output.suffix != ".json":
        raise ValueError("Run output must have a .json extension")
    if args.output.exists():
        raise FileExistsError(args.output)
    if args.profile and args.output.with_suffix(".md").exists():
        raise FileExistsError(args.output.with_suffix(".md"))


def run(args):
    validate_run(args)
    topology, system, state, prepared = load_prepared(args.prepared)
    variables, sigma_min = make_variables(topology, system, state.getPositions(), args.cv)
    bias = None
    if not args.case.startswith("unbiased"):
        cls = OPES if args.method == "opes" else OPESExplore
        if args.case in DEVICE_DEPOSIT_CASES:
            backend = dict(backend="device", report_interval=10**12)
        else:
            backend = dict(report_interval=args.pace,
                           sigma_tracker="device" if args.case in {"adaptive-device", "adaptive-device-bias"} else "host",
                           bias_backend="device" if args.case in DEVICE_BIAS_CASES else "customcv")
        bias = cls(system, variables, pace=args.pace, barrier=20, bias_factor=8, adaptive_sigma=args.shrink,
                   sigma_mode="adaptive" if args.case in ADAPTIVE_CASES else "specified",
                   adaptive_sigma_stride=args.sigma_stride if args.case in ADAPTIVE_CASES else None,
                   sigma_min=sigma_min, **backend)
    probe_names = add_cv_probes(bias) if args.case in DERIVATIVE_CASES else []
    sim = make_simulation(topology, system, args)
    sim.context.setState(state)
    sim.context.setTime(0)
    sim.context.setStepCount(0)
    properties = {name: sim.context.getPlatform().getPropertyValue(sim.context, name)
                  for name in sim.context.getPlatform().getPropertyNames()}
    # Populate a nonconstant grid before freezing. Adaptive warmup is finished
    # before timing. No file reporters are installed in any case.
    if bias is not None:
        bias.step(sim, args.warmup)
        if args.case.startswith("frozen"):
            bias.freeze()
    else:
        sim.step(args.warmup)
    get_state = sim.context.getState  # retain unwrapped boundary synchronization
    get_state(energy=True)
    profiler = WallProfiler(nvtx=args.nvtx) if args.profile else None
    windows = []
    try:
        if profiler is not None:
            profiler.attach(sim, bias)
        for index in range(args.repeats):
            before = bias_snapshot(bias)
            start_step = sim.currentStep
            gpu_before = gpu_telemetry(args)
            start = time.perf_counter()
            with profiler.measure("measurement") if profiler else nullcontext():
                if args.case in {"fixed", "fixed-device-bias", *ADAPTIVE_CASES, *DEVICE_DEPOSIT_CASES}:
                    bias.step(sim, args.steps)
                elif args.case.endswith("single-step") or args.case in {"frozen-cv-read", "frozen-derivative-read"}:
                    for _ in range(args.steps):
                        sim.step(1)
                        if args.case == "frozen-cv-read":
                            values = bias.force.getCollectiveVariableValues(sim.context)
                        elif args.case == "frozen-derivative-read":
                            with profiler.measure("cv_derivative_read") if profiler else nullcontext():
                                values = read_cv_probes(bias, probe_names, get_state)
                        else:
                            continue
                        if not all(math.isfinite(value) for value in values):
                            raise RuntimeError("Non-finite CV observation")
                else:
                    sim.step(args.steps)
                with profiler.measure("boundary_sync") if profiler else nullcontext():
                    final_state = get_state(energy=True)
            elapsed = time.perf_counter()-start
            gpu_after = gpu_telemetry(args)
            energy = final_state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
            if not math.isfinite(energy) or sim.currentStep-start_step != args.steps:
                raise RuntimeError("Non-finite energy or incorrect step count in benchmark")
            windows.append(dict(index=index, seconds=elapsed, steps=args.steps,
                                ns_per_day=args.steps*.002/1000*86400/elapsed,
                                start_step=start_step, end_step=sim.currentStep,
                                potential_energy_kJ_mol=energy, before=before, after=bias_snapshot(bias),
                                gpu_before=gpu_before, gpu_after=gpu_after,
                                hardware_warnings=hardware_warnings(gpu_before, gpu_after)))
            print(json.dumps(dict(case=args.case, cv=args.cv, profile=args.profile,
                                  window=index, seconds=elapsed)), flush=True)
            if windows[-1]["hardware_warnings"]:
                break  # Persist diagnostics, then fail rather than rank invalid runs.
        median = statistics.median(w["seconds"] for w in windows)
        telemetry_available = all(w["gpu_before"] and w["gpu_after"] for w in windows)
        comparison_valid = (not any(w["hardware_warnings"] for w in windows)
                            and (args.platform != "CUDA" or telemetry_available))
        # Outside timing: fingerprints make matched frozen trajectories auditable.
        coordinates = get_state(positions=True, velocities=True)
        fingerprints = {
            "positions": hashlib.sha256(np.asarray(coordinates.getPositions(asNumpy=True)
                        .value_in_unit(unit.nanometer), dtype="<f8").tobytes()).hexdigest(),
            "velocities": hashlib.sha256(np.asarray(coordinates.getVelocities(asNumpy=True)
                         .value_in_unit(unit.nanometer/unit.picosecond), dtype="<f8").tobytes()).hexdigest(),
        }
        result = dict(schema_version=1, case=args.case, cv=args.cv, method=args.method,
                      instrumented=args.profile, nvtx=args.nvtx, platform=args.platform,
                      platform_properties=properties, seed=args.seed,
                      prepared_metadata_sha256=_sha256(args.prepared/"metadata.json"),
                      prepared=prepared, environment=environment(),
                      settings=dict(steps=args.steps, repeats=args.repeats, warmup=args.warmup,
                                    pace=args.pace, sigma_stride=args.sigma_stride,
                                    sample_size_shrinking=args.shrink, barrier_kJ_mol=20,
                                    bias_factor=8, sigma_min=sigma_min,
                                    variables=[v.metadata() for v in variables], file_reporting=False,
                                    cv_probe_parameters=probe_names),
                      windows=windows, median_seconds=median,
                      valid_for_comparison=comparison_valid,
                      gpu_telemetry_available=bool(telemetry_available),
                      ns_per_day=args.steps*.002/1000*86400/median,
                      final_state_sha256=fingerprints,
                      profile=profiler.snapshot() if profiler else None)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        _write_json(args.output, result)
        if profiler is not None:
            args.output.with_suffix(".md").write_text(profile_markdown(result))
        if not comparison_valid:
            raise RuntimeError(f"Hardware throttling or missing GPU telemetry invalidated this run; "
                               f"diagnostics saved to {args.output}")
        return result
    finally:
        if profiler is not None:
            profiler.close()
        if bias is not None:
            bias.close()


def suite(args):
    """Serial fresh-process cases in a recorded, seeded shuffled order."""
    if not 0 <= args.cooldown <= 60:
        raise ValueError("cooldown must be between 0 and 60 seconds")
    if len(set(args.cases)) != len(args.cases) or len(set(args.cvs)) != len(args.cvs):
        raise ValueError("Duplicate cases/CV workloads are not allowed")
    args.output.mkdir(parents=True, exist_ok=False)
    jobs = [(cv, case) for cv in args.cvs for case in args.cases]
    random.Random(args.seed).shuffle(jobs)
    results = []
    for index, (cv, case) in enumerate(jobs):
        if index and args.cooldown:
            print(f"Cooling down for {args.cooldown:g} seconds", flush=True)
            time.sleep(args.cooldown)
        output = args.output/f"{cv}-{case}.json"
        command = [sys.executable, "-m", "plumm.benchmarking", "run",
                   "--prepared", str(args.prepared), "--output", str(output), "--cv", cv,
                   "--case", case, "--method", args.method, "--platform", args.platform,
                   "--cpu-threads", str(args.cpu_threads), "--device", args.device,
                   "--seed", str(args.seed), "--steps", str(args.steps), "--repeats", str(args.repeats),
                   "--warmup", str(args.warmup), "--pace", str(args.pace),
                   "--sigma-stride", str(args.sigma_stride)]
        if args.shrink:
            command.append("--shrink")
        if args.profile:
            command.append("--profile")
        if args.nvtx:
            command.append("--nvtx")
        subprocess.run(command, check=True)
        result = json.loads(output.read_text())
        results.append(dict(cv=cv, case=case, ns_per_day=result["ns_per_day"],
                            median_seconds=result["median_seconds"], file=output.name))
        _write_json(args.output/"summary.json", dict(order=jobs, instrumented=args.profile,
                                                    cooldown_seconds=args.cooldown, results=results))
    lines = ["| CV | Case | ns/day | Throughput / unbiased |", "| --- | --- | ---: | ---: |"]
    for result in sorted(results, key=lambda r: (r["cv"], CASES.index(r["case"]))):
        baseline = next((r["ns_per_day"] for r in results
                         if r["cv"] == result["cv"] and r["case"] == "unbiased"), None)
        relative = "—" if baseline is None else f"{result['ns_per_day']/baseline:.3f}"
        lines.append(f"| {result['cv']} | {result['case']} | {result['ns_per_day']:.2f} | {relative} |")
    (args.output/"summary.md").write_text("\n".join(lines)+"\n")
    print("\n".join(lines), flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare", help="Build/minimize/relax and cache the protein fixture")
    prep.add_argument("--output", type=Path, required=True)
    prep.add_argument("--pdb", type=Path, help="Complete protonated protein; default: OpenMM bundled villin")
    prep.add_argument("--box-edge", type=float, default=7, help="Cubic solvent box edge in nm")
    prep.add_argument("--equilibration", type=int, default=10000)
    single = commands.add_parser("run", help="One case, optionally instrumented")
    single.add_argument("--case", choices=CASES, required=True)
    single.add_argument("--cv", choices=CVS, default="torsions")
    batch = commands.add_parser("suite", help="Run cases serially in fresh child processes")
    batch.add_argument("--cases", nargs="+", choices=CASES, default=list(DEFAULT_CASES))
    batch.add_argument("--cvs", nargs="+", choices=CVS, default=list(CVS))
    batch.add_argument("--cooldown", type=float, default=0, help="Idle seconds between cases (0–60)")
    for p in (single, batch):
        p.add_argument("--prepared", type=Path, required=True)
        p.add_argument("--output", type=Path, required=True)
        p.add_argument("--steps", type=int, default=10000)
        p.add_argument("--repeats", type=int, default=3)
        p.add_argument("--warmup", type=int, default=1000)
        p.add_argument("--pace", type=int, default=500)
        p.add_argument("--sigma-stride", type=int, default=500)
        p.add_argument("--method", choices=("opes", "opes-explore"), default="opes")
        p.add_argument("--shrink", action="store_true", help="Enable Silverman shrinking in both sigma modes")
        p.add_argument("--profile", action="store_true", help="Instrument host calls; use separate runs for throughput")
        p.add_argument("--nvtx", action="store_true", help="Emit nested NVTX ranges (requires --profile and NVTX library)")
    for p in (prep, single, batch):
        p.add_argument("--platform", choices=("CUDA", "CPU", "Reference"), default="CUDA")
        p.add_argument("--cpu-threads", type=int, default=1)
        p.add_argument("--device", default="0")
        p.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args(argv)
    {"prepare": prepare, "run": run, "suite": suite}[args.command](args)


if __name__ == "__main__":
    main()
