import json
from pathlib import Path
from types import SimpleNamespace

import openmm as mm
import numpy as np
from openmm import app, unit
import pytest

from plumm.benchmarking import (CASES, DERIVATIVE_CASES, DEVICE_BIAS_CASES, DEVICE_DEPOSIT_CASES, _sha256, add_cv_probes,
                                hardware_warnings, load_prepared, make_variables,
                                read_cv_probes, run, validate_run)
from plumm.opes import OPES
from conftest import require_native


@pytest.fixture
def prepared(tmp_path):
    """Small synthetic backbone fixture; benchmark plumbing, not protein physics."""
    path = tmp_path/"prepared"
    path.mkdir()
    topology, system = app.Topology(), mm.System()
    chain = topology.addChain()
    positions = []
    force = mm.CustomExternalForce("1000*((x-x0)^2+(y-y0)^2+(z-z0)^2)")
    for name in ("x0", "y0", "z0"):
        force.addPerParticleParameter(name)
    previous = None
    for i in range(4):
        residue = topology.addResidue("ALA", chain)
        for j, (name, element) in enumerate((("N", app.element.nitrogen), ("CA", app.element.carbon),
                                             ("C", app.element.carbon))):
            atom = topology.addAtom(name, element, residue)
            if previous is not None:
                topology.addBond(previous, atom)
            previous = atom
            position = [.1*(3*i+j), .1*(j % 2), .05*((i+j) % 2)]
            positions.append(position)
            system.addParticle(12)
            force.addParticle(atom.index, position)
    system.addForce(force)
    integrator = mm.VerletIntegrator(.002)
    context = mm.Context(system, integrator, mm.Platform.getPlatformByName("Reference"))
    context.setPositions(positions)
    context.setVelocitiesToTemperature(300*unit.kelvin, 17)
    state = context.getState(positions=True, velocities=True)
    (path/"system.xml").write_text(mm.XmlSerializer.serialize(system))
    (path/"state.xml").write_text(mm.XmlSerializer.serialize(state))
    with (path/"topology.pdb").open("w") as handle:
        app.PDBFile.writeFile(topology, positions*unit.nanometer, handle)
    metadata = dict(atoms=system.getNumParticles(), files={name: _sha256(path/name)
                     for name in ("system.xml", "state.xml", "topology.pdb")})
    (path/"metadata.json").write_text(json.dumps(metadata))
    return path


def arguments(prepared, tmp_path, case="adaptive", cv="torsions", profile=True):
    return SimpleNamespace(prepared=prepared, output=tmp_path/f"{case}-{cv}-{profile}.json",
                           case=case, cv=cv, method="opes", platform="Reference", cpu_threads=1,
                           device="0", seed=17, steps=20, repeats=2, warmup=10, pace=5,
                           sigma_stride=10, shrink=False, profile=profile, nvtx=False)


@pytest.mark.parametrize("case", CASES)
def test_benchmark_cases_and_profile_counts(prepared, tmp_path, case):
    if case in {"adaptive-device", *DEVICE_BIAS_CASES, *DEVICE_DEPOSIT_CASES}:
        require_native()
    args = arguments(prepared, tmp_path, case)
    result = run(args)
    assert "Exclusive % of window" in args.output.with_suffix(".md").read_text()
    assert result["ns_per_day"] > 0
    assert len(result["windows"]) == 2
    profile = result["profile"]
    assert profile["measurement"]["calls"] == 2
    assert profile["boundary_sync"]["calls"] == 2
    every_step = case in {"adaptive", "frozen-cv-read", "frozen-derivative-read"} or case.endswith("single-step")
    # The device tracker samples inside OpenMM, so it integrates between events.
    evented = {"fixed", "adaptive-device", "fixed-device-bias", "adaptive-device-bias"}
    # Device-resident deposition integrates each window in one call and reads only at its end.
    resident = case in DEVICE_DEPOSIT_CASES
    expected_calls = 40 if every_step else 8 if case in evented else 2
    # Native step processing (the device tracker, device deposition) integrates each chunk's last step on its own
    # (plumm._driver._integrate).
    stepping = case in {"adaptive-device", "adaptive-device-bias"} or resident
    assert profile["integration"]["calls"] == expected_calls*(2 if stepping else 1)
    reads = 40 if case in {"adaptive", "frozen-cv-read"} else 8 if case in evented else 0
    assert profile.get("cv_read", {}).get("calls", 0) == reads
    assert profile.get("cv_derivative_read", {}).get("calls", 0) == (40 if case == "frozen-derivative-read" else 0)
    biased = {"adaptive", *evented}
    assert profile.get("bias_energy_read", {}).get("calls", 0) == (8 if case in biased else 0)
    assert profile.get("sigma_statistics", {}).get("calls", 0) == (40 if case == "adaptive" else 0)
    tracked = {"adaptive-device", "adaptive-device-bias"}
    tracker_reads = 8 if case in tracked else 2 if case == "adaptive-device-deposit" else 0
    assert profile.get("tracker_read", {}).get("calls", 0) == tracker_reads
    for category in ("deposition", "grid_construction", "table_parameters", "table_upload"):
        # The device bias has no OpenMM table object, and OPES builds its grid from the
        # kernel density on the device, so nothing is uploaded.
        uses_table = case in biased and not (category in {"table_parameters", "table_upload"} and
                                             case in DEVICE_BIAS_CASES)
        assert profile.get(category, {}).get("calls", 0) == (8 if uses_table else 0)
    for window in result["windows"]:
        assert window["end_step"]-window["start_step"] == 20
        if not case.startswith("unbiased"):
            deposits = window["after"]["depositions"]-window["before"]["depositions"]
            assert deposits == (4 if case in biased or resident else 0)
    # Every nested duration is accounted once in the exclusive total.
    assert sum(r["exclusive_seconds"] for r in profile.values()) == pytest.approx(
        profile["measurement"]["inclusive_seconds"], abs=1e-10)


@pytest.mark.parametrize("cv", ["torsions", "rmsd"])
@pytest.mark.parametrize("method", ["opes", "opes-explore"])
@pytest.mark.parametrize("device_case", ["adaptive-device", "adaptive-device-bias"])
def test_device_tracker_case_matches_host_adaptive(prepared, tmp_path, method, cv, device_case, monkeypatch):
    require_native()
    # Isolate the tracker: both runs must use the same force convention.
    if device_case == "adaptive-device-bias":
        import plumm.benchmarking as benchmark
        name = "OPES" if method == "opes" else "OPESExplore"
        cls = getattr(benchmark, name)
        def native_bias(*args, **kwargs):
            kwargs["bias_backend"] = "device"
            return cls(*args, **kwargs)
        monkeypatch.setattr(benchmark, name, native_bias)
    results = []
    for case in ("adaptive", device_case):
        args = arguments(prepared, tmp_path, case, cv=cv, profile=False)
        args.method = method
        results.append(run(args))
    host, device = results
    for a, b in zip(host["windows"], device["windows"]):
        sigmas = (a["after"].pop("sigmas"), b["after"].pop("sigmas"))
        np.testing.assert_allclose(*sigmas, atol=1e-12, rtol=0)
        assert a["after"] == b["after"]
        assert a["potential_energy_kJ_mol"] == pytest.approx(b["potential_energy_kJ_mol"], abs=1e-9)


@pytest.mark.parametrize("cv", ["torsions", "rmsd"])
@pytest.mark.parametrize("method", ["opes", "opes-explore"])
def test_instrumentation_preserves_dynamics(prepared, tmp_path, cv, method):
    plain_args = arguments(prepared, tmp_path, cv=cv, profile=False)
    timed_args = arguments(prepared, tmp_path, cv=cv, profile=True)
    plain_args.method = timed_args.method = method
    plain = run(plain_args)
    timed = run(timed_args)
    for a, b in zip(plain["windows"], timed["windows"]):
        assert a["potential_energy_kJ_mol"] == pytest.approx(b["potential_energy_kJ_mol"], abs=1e-10)
        assert a["after"] == b["after"]
    assert plain["final_state_sha256"] == timed["final_state_sha256"]
    assert plain["profile"] is None


@pytest.mark.parametrize("cv", ["torsions", "rmsd"])
def test_frozen_readouts_preserve_values_forces_and_trajectory(prepared, tmp_path, cv, platform_name):
    from plumm.benchmarking import make_simulation

    states = []
    for case in ("frozen-single-step", "frozen-cv-read", *DERIVATIVE_CASES):
        args = arguments(prepared, tmp_path, case=case, cv=cv)
        args.platform = platform_name
        topology, system, state, _ = load_prepared(prepared)
        variables, sigma_min = make_variables(topology, system, state.getPositions(), cv)
        bias = OPES(system, variables, pace=5, barrier=20, bias_factor=8,
                    adaptive_sigma=False, sigma_min=sigma_min, bias_backend="customcv")
        names = add_cv_probes(bias) if case in DERIVATIVE_CASES else []
        sim = make_simulation(topology, system, args)
        sim.context.setState(state)
        bias.step(sim, 10)
        bias.freeze()
        for _ in range(20):
            sim.step(1)
            if case == "frozen-cv-read":
                bias.force.getCollectiveVariableValues(sim.context)
            elif case == "frozen-derivative-read":
                read_cv_probes(bias, names, sim.context.getState)
        # Check both read methods at the final coordinates, outside integration.
        if names:
            direct = bias.force.getCollectiveVariableValues(sim.context)
            probed = read_cv_probes(bias, names, sim.context.getState)
            np.testing.assert_allclose(probed, direct, rtol=0, atol=1e-10)
        final = sim.context.getState(positions=True, velocities=True, forces=True, energy=True)
        states.append((final.getPositions(asNumpy=True).value_in_unit(unit.nanometer),
                       final.getVelocities(asNumpy=True).value_in_unit(unit.nanometer/unit.picosecond),
                       final.getForces(asNumpy=True).value_in_unit(unit.kilojoule_per_mole/unit.nanometer),
                       final.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)))
        bias.close()
        del sim, bias
    for state in states[1:]:
        for observed, reference in zip(state, states[0]):
            np.testing.assert_allclose(observed, reference, rtol=0, atol=1e-7)


def test_prepared_checksum_and_cv_selection(prepared):
    topology, system, state, _ = load_prepared(prepared)
    variables, _ = make_variables(topology, system, state.getPositions(), "torsions")
    assert len(variables) == 2 and all(v.periodic for v in variables)
    variables, _ = make_variables(topology, system, state.getPositions(), "rmsd")
    assert len(variables) == 1 and not variables[0].periodic
    with (prepared/"system.xml").open("a") as handle:
        handle.write(" ")
    with pytest.raises(ValueError, match="checksum"):
        load_prepared(prepared)


@pytest.mark.parametrize("change", [dict(steps=0), dict(repeats=0), dict(pace=0),
                                    dict(warmup=5), dict(steps=21), dict(sigma_stride=1),
                                    dict(nvtx=True, profile=False)])
def test_bad_benchmark_parameters(tmp_path, change):
    args = arguments(Path("unused"), tmp_path)
    vars(args).update(change)
    with pytest.raises(ValueError):
        validate_run(args)


def test_transient_thermal_events_and_power_changes_are_flagged():
    before = {"uuid": "test", "clocks_event_reasons.sw_thermal_slowdown": "Not Active",
              "clocks_event_reasons_counters.sw_thermal_slowdown": "100", "enforced.power.limit": "35"}
    after = dict(before)
    assert not hardware_warnings([before], [after])
    after["clocks_event_reasons_counters.sw_thermal_slowdown"] = "200"
    assert "thermal" in hardware_warnings([before], [after])[0]
    after["enforced.power.limit"] = "10"
    assert len(hardware_warnings([before], [after])) == 2
    assert not hardware_warnings(None, None)


def test_throttled_run_saves_diagnostics_and_stops(prepared, tmp_path, monkeypatch):
    telemetry = [{"uuid": "test", "clocks_event_reasons.sw_thermal_slowdown": "Active"}]
    monkeypatch.setattr("plumm.benchmarking.gpu_telemetry", lambda args: telemetry)
    args = arguments(prepared, tmp_path)
    with pytest.raises(RuntimeError, match="throttling"):
        run(args)
    result = json.loads(args.output.read_text())
    assert result["valid_for_comparison"] is False
    assert len(result["windows"]) == 1
    assert result["windows"][0]["hardware_warnings"]
