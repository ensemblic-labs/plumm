"""OPESExpanded with NVIDIA cuPotential's OpenMM plugin (nv_openmm_plugin): its barostat stays in the System it
drives, and its NonbondedForce, moved into the expanded bias's energy evaluation, needs an explicit box safety factor
under a barostat. Skipped unless the plugin loads (PLUMM_TEST_CUPOTENTIAL=1 requires it); the plugin needs a CUDA
13.4 driver."""

import os

import numpy as np
import openmm as mm
from openmm import app, unit
import pytest

from plumm import MultiThermal, OPESExpanded
from conftest import require_native


def load_plugin():
    try:
        import nv_openmm_plugin as nv
        nv.MonteCarloBarostat  # loads the plugin's libraries
        return nv
    except (ImportError, RuntimeError) as error:
        if os.getenv("PLUMM_TEST_CUPOTENTIAL") == "1":
            raise
        pytest.skip(f"cuPotential's OpenMM plugin is not available ({str(error).splitlines()[0]})")


def water_box(nv, factor):
    """About 2,200 TIP3P waters, PME 0.9 nm, the NonbondedForce cuPotential's with box safety factor ``factor``."""
    forcefield = app.ForceField("amber14/tip3p.xml")
    modeller = app.Modeller(app.Topology(), [])
    modeller.addSolvent(forcefield, model="tip3p", boxSize=mm.Vec3(2.8, 2.8, 2.8)*unit.nanometer)
    system = forcefield.createSystem(modeller.topology, nonbondedMethod=app.PME, nonbondedCutoff=0.9*unit.nanometer,
                                     constraints=app.HBonds, rigidWater=True)
    for i in reversed(range(system.getNumForces())):
        if isinstance(system.getForce(i), mm.CMMotionRemover):
            system.removeForce(i)
    i = next(i for i, f in enumerate(system.getForces()) if isinstance(f, mm.NonbondedForce))
    system.addForce(nv.NonbondedForce(system.getForce(i), factor))
    system.removeForce(i)
    return system, modeller.positions


def test_cupotential_barostat_moves_the_box_of_an_expanded_run(tmp_path):
    require_native()
    nv = load_plugin()
    system, positions = water_box(nv, nv.NonbondedForce.DefaultNPTBoxSafety)
    # Before the bias, as a production script adds it: it must not end up inside the energy evaluation.
    system.addForce(nv.MonteCarloBarostat(1*unit.bar, 300*unit.kelvin, frequency=10, seed=5))
    bias = OPESExpanded(system, MultiThermal(temp_max=400, temp_steps=3), pace=20, observation_steps=5,
                        output_dir=tmp_path, backend="device")
    assert "NvMonteCarloBarostat" in [f.getName() for f in system.getForces()]
    integrator = nv.LangevinMiddleIntegrator(300*unit.kelvin, 1/unit.picosecond, 0.002*unit.picosecond, seed=7)
    simulation = app.Simulation(app.Topology(), system, integrator, mm.Platform.getPlatformByName("CUDA"),
                                {"Precision": "mixed"})
    simulation.context.setPositions(positions)
    mm.LocalEnergyMinimizer.minimize(simulation.context, 10, 100)
    simulation.context.setVelocitiesToTemperature(300*unit.kelvin, 7)
    volumes = []
    for _ in range(10):
        bias.step(simulation, 200)  # 20 volume moves each
        volumes.append(simulation.context.getState().getPeriodicBoxVolume().value_in_unit(unit.nanometer**3))
    assert len(set(np.round(volumes, 6))) > 5, volumes
    assert np.all(np.abs(np.array(volumes)/2.8**3-1) < 0.2), volumes
    assert bias.counter > 1
    bias.close()


def test_cupotential_automatic_cell_grid_is_refused_under_a_barostat():
    nv = load_plugin()
    system, _ = water_box(nv, nv.NonbondedForce.AutoBoxSafety)
    OPESExpanded(mm.XmlSerializer.clone(system), MultiThermal(temp_max=400), pace=20)  # fixed box: fine
    system.addForce(nv.MonteCarloBarostat(1*unit.bar, 300*unit.kelvin))
    with pytest.raises(ValueError, match="explicit box safety factor"):
        OPESExpanded(system, MultiThermal(temp_max=400), pace=20)
