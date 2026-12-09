import os
import numpy as np
from openmm import unit
import pytest

from plumm.runtime import simulation_factory
from plumm.systems import alanine
from plumm.io import read_table


def test_alanine_cv_atom_mapping():
    topology, system, _, variables = alanine()
    assert system.getNumParticles() == 22
    atoms = list(topology.atoms())
    for variable, indices, names in zip(variables, [(4, 6, 8, 14), (6, 8, 14, 16)],
                                       [("C", "N", "CA", "C"), ("N", "CA", "C", "N")]):
        assert tuple(atoms[i].name for i in indices) == names
        assert variable.periodic


def test_restraint_stretches_oscillator(platform_name):
    sim, _, _ = simulation_factory("oscillator", "restraint", platform_name)
    # Mechanical minimum is (1000*0.3+2000*0.6)/3000 = 0.5 nm;
    # the 3D radial Jacobian adds a small positive thermal shift.
    sim.step(5000)
    distances = []
    for _ in range(100):
        sim.step(200)
        positions = sim.context.getState(positions=True).getPositions(asNumpy=True).value_in_unit(unit.nanometer)
        distances.append(np.linalg.norm(positions[1]-positions[0]))
    assert np.mean(distances) == pytest.approx(.5033, abs=.025)


def test_vacuum_alanine_dynamics(tmp_path, platform_name):
    sim, bias, _ = simulation_factory("alanine", "metadynamics", platform_name,
                                     output_dir=tmp_path, pace=100, report_interval=100)
    with bias:
        bias.step(sim, 1000)
        energy = sim.context.getState(energy=True).getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
        assert np.isfinite(energy)
        assert bias.hill_count == 10
        assert np.all(np.isfinite(bias.grid))


def test_static_bias_colvar(tmp_path):
    sim, _, _ = simulation_factory("oscillator", "restraint", "Reference",
                                    output_dir=tmp_path, report_interval=100)
    sim.step(250)
    for reporter in sim.reporters:
        reporter.close()
    fields, _, data = read_table(tmp_path/"COLVAR")
    assert fields == ["time", "r", "restraint.bias"]
    np.testing.assert_allclose(data[:, 0], [0, .4, .8])
    np.testing.assert_allclose(data[:, -1], 1000*(data[:, 1]-.6)**2, atol=2e-4)


# Each examples/<name>/run.py, briefly, on the CPU (CUDA with PLUMM_TEST_CUDA=1): it runs and writes its outputs.
EXAMPLES = {"opes_python": (2000, "COLVAR"), "gromacs_plumed": (1000, "opes/COLVAR"),
            "amber_umbrella": (200, "fes.dat"), "eabf": (2000, "COLVAR"), "replica_exchange": (2000, "EXCHANGES"),
            "pdb_to_opes": (200, "opes/COLVAR")}


@pytest.mark.parametrize("name", sorted(EXAMPLES))
def test_example_runs(name, tmp_path):
    import subprocess
    import sys
    from pathlib import Path
    from conftest import require_native
    require_native()  # the examples use the compiled backend
    if name == "pdb_to_opes":
        pytest.importorskip("pdbfixer")
        pytest.importorskip("openff.toolkit")
    steps, product = EXAMPLES[name]
    script = Path(__file__).resolve().parents[1]/"examples"/name/"run.py"
    platform = "CUDA" if os.getenv("PLUMM_TEST_CUDA") == "1" else "CPU"
    result = subprocess.run([sys.executable, str(script), "--steps", str(steps), "--platform", platform,
                             "--output", str(tmp_path/"out")], capture_output=True, text=True, timeout=900)
    assert result.returncode == 0, result.stdout[-2000:]+result.stderr[-4000:]
    assert (tmp_path/"out"/product).exists()
