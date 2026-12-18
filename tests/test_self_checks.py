"""State changes that check themselves: a step deposits once, and a restored Context reproduces its checkpoint."""

import io
import json
import shutil
import zipfile

import numpy as np
import pytest

from plumm import BiasStack, Metadynamics, MultiThermal, OPES, OPESExpanded, OPESExplore
from plumm._opes_kernels import DeviceKernelEstimator
from plumm.systems import oscillator
from conftest import make_simulation, require_native
from test_expanded import POSITIONS, chain


def build(kind, output, platform="Reference", **options):
    """A bias of every kind on the oscillator (the expanded one on the chain), with pace 10."""
    if kind == "expanded":
        system = chain()
        bias = OPESExpanded(system, MultiThermal(temp_max=600, temp_steps=4), pace=10, observation_steps=1,
                            output_dir=output, **options)
        return make_simulation(system, POSITIONS, platform, langevin=True), bias
    _, system, positions, variables = oscillator()
    if kind == "metad":
        bias = Metadynamics(system, variables, height=0.5, bias_factor=6, pace=10, report_interval=5,
                            output_dir=output, **options)
    else:
        cls = OPESExplore if kind == "explore" else OPES
        if kind == "device":
            defaults = dict(bias_backend="device")
        elif {"backend", "bias_backend", "sigma_tracker", "deposition"} & options.keys():
            defaults = {}
        else:
            defaults = dict(backend="host")
        bias = cls(system, variables, barrier=10, pace=10, report_interval=5, output_dir=output,
                   **{**defaults, **options})
    return make_simulation(system, positions, platform, langevin=True), bias


def rewrite(path, change):
    """Rewrite a checkpoint archive after ``change(members)``, a dict of member name to bytes."""
    with zipfile.ZipFile(path) as archive:
        members = {name: archive.read(name) for name in archive.namelist()}
    change(members)
    with zipfile.ZipFile(path, "w") as archive:
        for name, data in members.items():
            archive.writestr(name, data)


def shift_grid(members, by=1.0):
    grid = np.load(io.BytesIO(members["grid.npy"]))
    stream = io.BytesIO()
    np.save(stream, grid+by)
    members["grid.npy"] = stream.getvalue()


def scale_kernels(members, by=10.0):
    """An OPES bias is the logarithm of its kernel density: the grid file alone decides nothing."""
    shift_grid(members)
    metadata = json.loads(members["metadata.json"])
    state = metadata["adaptive_state"]
    state["probability_sum"] = (np.array(state["probability_sum"])*by).tolist()
    for kernel in state["estimator"]["kernels"]:
        kernel[-2] *= by
    members["metadata.json"] = json.dumps(metadata, sort_keys=True)


def shift_delta_f(members, by=5.0):
    """An OPESExpanded bias is in its state, not in a grid."""
    metadata = json.loads(members["metadata.json"])
    metadata["adaptive_state"]["delta_f"] = [f+by*i for i, f in enumerate(metadata["adaptive_state"]["delta_f"])]
    members["metadata.json"] = json.dumps(metadata, sort_keys=True)


def drop_record(members):
    metadata = json.loads(members["metadata.json"])
    del metadata["verify"]
    members["metadata.json"] = json.dumps(metadata, sort_keys=True)


@pytest.mark.parametrize("kind", ["opes", "explore", "metad", "expanded"])
def test_a_step_deposits_once(tmp_path, kind):
    """The events of a step that has deposited cannot run again (the exchange that processed a held step twice
    wrote two kernels per pace for 250 ns)."""
    sim, bias = build(kind, tmp_path/"out")
    bias.step(sim, 20)
    replay = {"metad": lambda: bias._events(sim), "expanded": lambda: bias._events(sim, 20)}.get(
        kind, lambda: bias._events(sim, 20, False))
    with pytest.raises(RuntimeError, match="step 20 deposits twice"):
        replay()
    bias.close()


@pytest.mark.parametrize("kind", ["opes", "metad"])
def test_a_device_step_deposits_once(tmp_path, platform_name, kind):
    """A native force deposits at the first evaluation of a due step; armed again at that step it deposits again,
    and the next read of its log refuses the second record."""
    require_native()
    sim, bias = build(kind, tmp_path/"out", platform_name, bias_backend="device", deposition="device")
    bias.step(sim, 20)
    bias.force.setActive(sim.context, True, True)
    bias.force.processCurrentStep(sim.context)
    with pytest.raises(RuntimeError, match="step 20 deposits twice"):
        bias.step(sim, 5)
    bias.close()


def test_the_tracker_samples_a_step_once(tmp_path, platform_name):
    require_native()
    sim, bias = build("opes", tmp_path/"out", platform_name, sigma_mode="adaptive", adaptive_sigma_stride=20,
                      sigma_min=[0.01], sigma_tracker="device")
    bias.step(sim, 37)
    bias._tracker.activate(sim.context, include_current=True)
    bias._tracker.pull(sim.context)
    with pytest.raises(RuntimeError, match="sampled twice"):
        bias.step(sim, 3)
    bias.close()


@pytest.mark.parametrize("kind", ["opes", "explore", "metad", "expanded", "device"])
@pytest.mark.parametrize("stacked", [False, True])
def test_a_restore_reproduces_the_recorded_bias(tmp_path, platform_name, kind, stacked):
    """The checkpoint records the bias energy of its state; a restore whose Context gives another one stops."""
    if kind == "device":
        require_native()

    def start(output):
        sim, bias = build(kind, output, platform_name)
        return sim, bias, BiasStack([bias]) if stacked else bias

    sim, bias, driver = start(tmp_path/"original")
    driver.step(sim, 60)
    driver.save_checkpoint(sim, tmp_path/"restart.zip")
    driver.close()

    def member(change):
        """Apply ``change`` to the bias's own archive, inside the stack's when stacked."""
        if not stacked:
            return change

        def nested(members):
            path = tmp_path/"member.zip"
            path.write_bytes(members["bias0.zip"])
            rewrite(path, change)
            members["bias0.zip"] = path.read_bytes()
        return nested

    def restore(name, change=None):
        shutil.copytree(tmp_path/"original", tmp_path/name)
        shutil.copy(tmp_path/"restart.zip", tmp_path/(name+".zip"))
        if change is not None:
            rewrite(tmp_path/(name+".zip"), member(change))
        sim, bias, driver = start(tmp_path/name)
        try:
            driver.load_checkpoint(sim, tmp_path/(name+".zip"))
            driver.step(sim, 20)
        finally:
            driver.close()
        return sim

    assert restore("intact").currentStep == 80
    assert restore("old", drop_record).currentStep == 80  # a checkpoint from before the record still loads
    damage = {"metad": shift_grid, "expanded": shift_delta_f}.get(kind, scale_kernels)
    with pytest.raises(RuntimeError, match="restored bias energy"):
        restore("damaged", damage)


@pytest.mark.parametrize("stacked", [False, True])
def test_a_restore_that_loses_the_kernels_stops(tmp_path, platform_name, stacked, monkeypatch):
    """A restore in which the bias grid arrives in the Context but the kernel set does not would let the next
    depositions build a new bias on nothing: the restore compares the device's set with the checkpoint's."""
    require_native()

    def start(output):
        sim, bias = build("device", output, platform_name)
        return sim, bias, BiasStack([bias]) if stacked else bias

    sim, bias, driver = start(tmp_path/"original")
    driver.step(sim, 60)
    driver.save_checkpoint(sim, tmp_path/"restart.zip")
    assert bias.kernel_count > 0
    driver.close()
    shutil.copytree(tmp_path/"original", tmp_path/"resumed")
    sim, bias, driver = start(tmp_path/"resumed")
    monkeypatch.setattr(DeviceKernelEstimator, "upload", lambda self: None)
    with pytest.raises(RuntimeError, match="holds 0 kernels.*lost the kernel set"):
        driver.load_checkpoint(sim, tmp_path/"restart.zip")
    driver.close()
