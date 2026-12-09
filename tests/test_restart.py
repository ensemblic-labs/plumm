import shutil

import numpy as np
from openmm import unit
import pytest

from plumm import Metadynamics
from plumm.systems import oscillator
from conftest import make_simulation


def setup(output, platform_name="Reference", height=.5):
    _, system, positions, variables = oscillator()
    bias = Metadynamics(system, variables, pace=10, report_interval=7, height=height, output_dir=output)
    sim = make_simulation(system, positions, platform_name, langevin=True)
    return sim, bias


def test_checkpoint_restores_rng_bias_and_logs(tmp_path, platform_name):
    sim, bias = setup(tmp_path/"original", platform_name)
    bias.step(sim, 23)
    bias.save_checkpoint(sim, tmp_path/"restart.zip")
    shutil.copytree(tmp_path/"original", tmp_path/"resumed")
    bias.step(sim, 27)
    expected_positions = sim.context.getState(positions=True).getPositions(asNumpy=True).value_in_unit(unit.nanometer)
    expected_grid = bias.grid.copy()
    bias.close()
    # Release the first context before constructing the next CUDA context.
    del sim, bias
    sim2, bias2 = setup(tmp_path/"resumed", platform_name)
    bias2.load_checkpoint(sim2, tmp_path/"restart.zip")
    assert sim2.currentStep == 23
    bias2.step(sim2, 27)
    actual = sim2.context.getState(positions=True).getPositions(asNumpy=True).value_in_unit(unit.nanometer)
    np.testing.assert_allclose(actual, expected_positions, atol=1e-11, rtol=0)
    np.testing.assert_allclose(bias2.grid, expected_grid, atol=1e-10, rtol=0)
    assert bias2.hill_count == 5
    bias2.close()
    for filename in ("HILLS", "COLVAR"):
        # CUDA reorder/checkpoint may differ in the final floating point bits.
        from plumm.io import read_table
        np.testing.assert_allclose(read_table(tmp_path/"original"/filename)[2],
                                   read_table(tmp_path/"resumed"/filename)[2], atol=1e-10, rtol=0)


def test_changed_configuration_or_logs_rejected(tmp_path):
    sim, bias = setup(tmp_path/"run")
    bias.step(sim, 20)
    bias.save_checkpoint(sim, tmp_path/"restart.zip")
    bias.close()
    sim2, bias2 = setup(tmp_path/"run", height=.8)
    with pytest.raises(ValueError, match="configuration"):
        bias2.load_checkpoint(sim2, tmp_path/"restart.zip")
    with (tmp_path/"run"/"COLVAR").open("a") as f:
        f.write("0 0 0\n")
    sim3, bias3 = setup(tmp_path/"run")
    with pytest.raises(ValueError, match="logs differ"):
        bias3.load_checkpoint(sim3, tmp_path/"restart.zip")


def test_existing_output_is_not_overwritten(tmp_path):
    (tmp_path/"HILLS").write_text("keep me")
    sim, bias = setup(tmp_path)
    with pytest.raises(FileExistsError):
        bias.step(sim, 2)
    assert (tmp_path/"HILLS").read_text() == "keep me"
