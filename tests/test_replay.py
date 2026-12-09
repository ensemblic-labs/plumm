"""plumm.replay: PLUMED rebuilds the biases of a finished run from its tables, and the run must agree."""

import math
import os
import shutil

import cvpack
import numpy as np
import openmm as mm
import pytest

from plumm import OPES, OPESExplore, Variable
from plumm.cli import main
from plumm.io import read_table
from plumm.replay import NotReplayable, _steps, _timestep, replay_bias, replay_run
from conftest import make_simulation, require_native
from test_exact_models import REPLICAS, miniature

plumed = pytest.mark.skipif(os.getenv("PLUMM_TEST_PLUMED") != "1", reason="Set PLUMM_TEST_PLUMED=1 for external oracle")
STEPS = 40_000


def test_rows_are_matched_by_step_through_the_drift_of_summed_times():
    """After 10^8 steps OpenMM's time is 10^-4 ps from step*dt, more than the digits COLVAR prints."""
    steps = np.arange(0, 100_000_001, 100_000)
    times = steps*0.002*(1+5e-10)
    assert _timestep(times, 100_000) == pytest.approx(0.002, rel=1e-8)
    assert abs(times[-1]-200_000) > 5e-5
    np.testing.assert_array_equal(_steps(times, 100_000, 0.002), steps)
    np.testing.assert_array_equal(_steps(np.round(times, 6), 500, 0.002), steps)
    with pytest.raises(NotReplayable, match="not multiples"):
        _steps([0.0, 0.3, 1.0], 500, 0.002)
    assert _timestep(np.array([4.0]), 100) is None


def test_what_plumed_cannot_rebuild_is_refused(tmp_path):
    for config, reason in ((dict(algorithm="eABF"), "eABF is not replayed"), (dict(), "this bias is not replayed"),
                           (dict(algorithm="OPES_METAD", variables=[], sigma_mode="adaptive"), "adaptive"),
                           (dict(algorithm="OPES_METAD", variables=[], extra_bias_indices=[1]), "extra biases"),
                           (dict(algorithm="OPES_METAD", variables=[], excluded_regions=[[0, 1]]), "excluded"),
                           (dict(algorithm="OPES_METAD", variables=[], temperature=300), "missing table"),
                           (dict(algorithm="OPES_EXPANDED", ecv={}, pace=50, report_interval=20), "every PACE step")):
        with pytest.raises(NotReplayable, match=reason):
            replay_bias(tmp_path, config)
    with pytest.raises(FileNotFoundError, match="No checkpoint archives"):
        replay_run(tmp_path)


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    """The OneOPES ladder in miniature on the device backend: a stack per replica, exchanges and a restart."""
    require_native()
    out = tmp_path_factory.mktemp("run")
    miniature(out, "device", False, steps=STEPS, chunk=STEPS//4)
    return out


def configs(run):
    from plumm.doctor import _bias_metadata
    return {(k, metadata["config"]["label"]): metadata["config"]
            for k in range(REPLICAS) for _, metadata in _bias_metadata(run/f"replica-{k}.zip")}


@plumed
@pytest.mark.plumed
def test_a_stacked_exchange_run_with_a_restart_replays_to_double_precision(run, capsys):
    report = replay_run(run, checkpoint=run)
    assert not report.findings, str(report)
    tables = report.summary["tables"]
    assert len(tables) == 2*REPLICAS+2*(REPLICAS-1)+2*(REPLICAS-2)
    for name, table in tables.items():
        worst = table["max_deviation"]
        if name.endswith("KERNELS"):
            assert table["rows"] == STEPS//(100 if "aux" in name else 50)
            assert max(worst.values()) < 1e-9, (name, worst)
        elif name.endswith("DELTAFS"):
            assert len(worst) == 4 and max(worst.values()) < 1e-7, (name, worst)
        else:  # COLVAR holds six decimals
            assert table["rows"] == STEPS//50+1 and max(worst.values()) < 1e-6, (name, worst)
            assert worst.get("nker", 0) == 0
    # The exploring bias is reported between its deposits, from printed CVs.
    assert tables["1/aux/COLVAR"]["cv_rounding"]["rows"] > 0 and tables["0/opes/COLVAR"]["cv_rounding"]["rows"] == 0

    assert main(["replay", str(run), "--checkpoint", str(run)]) == 0
    printed = capsys.readouterr().out
    assert "0 errors, 0 warnings in 18 tables" in printed and "3/thermal/DELTAFS: 9 rows" in printed


@plumed
@pytest.mark.plumed
@pytest.mark.parametrize("key,value,columns", [
    ("compression_threshold", 0.5, {"height", "logweight", "nker"}),
    ("bias_factor", 1.01, {"height", "logweight", "bias"}),
    ("epsilon", 1.01, {"height", "logweight", "bias"}),
    ("kernel_cutoff", 0.99, {"height", "logweight", "bias"}),
    ("sigma", 1.01, {"sigma_r", "height", "logweight", "bias"}),
    ("temperature", 301.0, {"bias", "rct"}),  # the weights of OPES are in kT: only the energies follow kT
    ("pace", 100, None),
])
def test_a_run_that_is_not_the_function_of_its_configuration_fails(run, key, value, columns):
    """PLUMED is told another bias than the run's: the tables no longer follow."""
    config = dict(configs(run)[0, "opes"])
    if key == "sigma":
        config["variables"] = [dict(config["variables"][0], sigma=config["variables"][0]["sigma"]*value)]
    elif key in ("bias_factor", "epsilon", "kernel_cutoff"):
        config[key] *= value
    else:
        config[key] = value
    if columns is None:
        with pytest.raises(NotReplayable, match="not multiples of 100 steps"):
            replay_bias(run/"0"/"opes", config, timestep=0.002)
        return
    summary, findings = replay_bias(run/"0"/"opes", config, timestep=0.002)
    assert findings and all(f.level == "error" and f.check == "replay" for f in findings)
    assert columns <= {f.message.split()[0] for f in findings}, [str(f) for f in findings]


def rewrite(path, change):
    """Apply ``change`` to the data lines of a table."""
    lines = path.read_text().splitlines(keepends=True)
    head = [line for line in lines if line.startswith("#")]
    path.write_text("".join(head+change([line for line in lines if not line.startswith("#")])))


def with_column(line, column, edit):
    words = line.split()
    words[column] = edit(words[column])
    return " ".join(words)+"\n"


@plumed
@pytest.mark.plumed
def test_tables_that_are_not_their_own_history_fail(run, tmp_path, capsys):
    copy = tmp_path/"run"
    shutil.copytree(run, copy)
    assert replay_run(copy, checkpoint=copy).ok

    # A kernel missing from the record: those after it have weights it explains no longer.
    rewrite(copy/"0"/"opes"/"KERNELS", lambda rows: rows[:300]+rows[301:])
    # One reported bias, 0.01 kJ/mol off.
    rewrite(copy/"1"/"opes"/"COLVAR", lambda rows: rows[:500]+[
        with_column(rows[500], 2, lambda x: f"{float(x)+0.01:.6f}")]+rows[501:])
    # A normalisation one kernel short, from one report on.
    rewrite(copy/"2"/"aux"/"COLVAR", lambda rows: rows[:600]+[
        with_column(row, 6, lambda x: f"{float(x)-1:.6f}") for row in rows[600:]])
    # A free-energy estimate, and an energy the estimates were made from.
    rewrite(copy/"2"/"thermal"/"DELTAFS", lambda rows: rows[:-1]+[
        with_column(rows[-1], 3, lambda x: f"{float(x)+0.001:.16g}")])
    rewrite(copy/"3"/"thermal"/"COLVAR", lambda rows: rows[:200]+[
        with_column(rows[200], 1, lambda x: f"{float(x)+5:.6f}")]+rows[201:])

    report = replay_run(copy, checkpoint=copy)
    found = {(f.where, f.message.split()[0]) for f in report.errors}
    assert {("0/opes/KERNELS", "height"), ("0/opes/KERNELS", "logweight"), ("1/opes/COLVAR", "bias"),
            ("2/aux/COLVAR", "nker"), ("2/thermal/DELTAFS", "DeltaF_319.374"), ("3/thermal/COLVAR", "bias"),
            ("3/thermal/DELTAFS", "rct")} <= found, str(report)
    untouched = {"1/opes/KERNELS", "1/aux/KERNELS", "1/aux/COLVAR", "2/opes/KERNELS", "2/opes/COLVAR",
                 "2/aux/KERNELS", "2/thermal/COLVAR", "3/opes/KERNELS", "3/opes/COLVAR", "3/aux/KERNELS",
                 "3/aux/COLVAR"}
    assert not untouched & {f.where for f in report.findings}, str(report)
    first = next(f for f in report.errors if f.where == "1/opes/COLVAR")
    assert "in 1 of 801 rows, first at 50 ps" in first.message
    assert main(["replay", str(copy), "--checkpoint", str(copy), "--json"]) == 1
    assert '"ok": false' in capsys.readouterr().out


def torsions():
    """Two four-particle chains with stiff bonds and angles and free torsions."""
    system, bonds, angles = mm.System(), mm.HarmonicBondForce(), mm.HarmonicAngleForce()
    positions = []
    for chain in range(2):
        start = system.getNumParticles()
        for i in range(4):
            system.addParticle(12.0)
            if i:
                bonds.addBond(start+i-1, start+i, 0.15, 2e5)
            if i > 1:
                angles.addAngle(start+i-2, start+i-1, start+i, 1.9, 500.0)
        positions += [[0, 0.14, chain], [0, 0, chain], [0.15, 0, chain], [0.2, 0.1, chain+0.1]]
    system.addForce(bonds)
    system.addForce(angles)
    return system, positions


def lost_at_restart(first, second):
    """The tables of a run whose bias was empty again after a restart: a second run's rows, later in time."""
    for name in ("KERNELS", "COLVAR"):
        shift = read_table(first/name)[2][-1, 0]
        rows = [line for line in (second/name).read_text().splitlines() if not line.startswith("#")]
        with open(first/name, "a") as stream:
            for row in rows[name == "COLVAR":]:
                stream.write(with_column(row, 0, lambda x: f"{float(x)+shift:.16g}"))


@plumed
@pytest.mark.plumed
@pytest.mark.parametrize("bias_class", [OPES, OPESExplore])
def test_a_periodic_two_dimensional_bias_replays_and_a_kernel_set_lost_at_a_restart_does_not(tmp_path, bias_class):
    require_native()
    folders = []
    for name in ("run", "again"):
        system, positions = torsions()
        variables = [Variable(cvpack.Torsion(*range(i, i+4), name=name_), 0.3, -math.pi, math.pi, 101)
                     for i, name_ in ((0, "phi"), (4, "psi"))]
        bias = bias_class(system, variables, barrier=20, pace=50, report_interval=20, output_dir=tmp_path/name,
                          backend="device")
        sim = make_simulation(system, positions, dt=0.002, langevin=True)
        bias.step(sim, 5_000)
        if name == "run":  # a checkpoint, a new Context and a restore
            bias.save_checkpoint(sim, tmp_path/"restart.zip")
            bias.close()
            system, _ = torsions()
            bias = bias_class(system, variables, barrier=20, pace=50, report_interval=20, output_dir=tmp_path/name,
                              backend="device")
            sim = make_simulation(system, positions, dt=0.002, langevin=True)
            bias.load_checkpoint(sim, tmp_path/"restart.zip")
            bias.step(sim, 5_000)
        config = bias._config
        bias.save_checkpoint(sim, tmp_path/f"{name}.zip")
        bias.close()
        folders.append(tmp_path/name)

    report = replay_run(folders[0], checkpoint=tmp_path/"run.zip")
    assert not report.findings, str(report)
    tables = report.summary["tables"]
    assert tables["KERNELS"]["rows"] == 200 and tables["COLVAR"]["rows"] == 501
    assert max(tables["KERNELS"]["max_deviation"].values()) < 1e-9
    assert max(tables["COLVAR"]["max_deviation"].values()) < 1e-6
    assert tables["COLVAR"]["cv_rounding"]["largest"] > 0  # three of five reports fall between deposits

    lost_at_restart(*folders)
    summary, findings = replay_bias(folders[0], config, timestep=0.002)
    assert summary["KERNELS"]["rows"] == 300
    messages = {f.where.rsplit("/", 1)[1]+" "+f.message.split()[0]: f.message for f in findings}
    assert {"KERNELS height", "KERNELS logweight", "COLVAR bias", "COLVAR nker", "COLVAR rct"} <= set(messages)
    assert "in 100 of 300 rows, first at 20.1 ps" in messages["KERNELS logweight"]
    assert "first at 20.04 ps" in messages["COLVAR nker"]


@plumed
@pytest.mark.plumed
def test_the_host_backend_replays_to_the_accuracy_of_its_grid(tmp_path):
    """The host backend evaluates its bias on a spline of a grid: the kernels' widths, the ladder and the counts
    are PLUMED's, the bias is within the interpolation error."""
    miniature(tmp_path, "host", False, steps=STEPS, chunk=STEPS//4)
    assert replay_run(tmp_path, checkpoint=tmp_path).errors
    report = replay_run(tmp_path, checkpoint=tmp_path, rtol=1e-2, atol=0.25)
    assert not report.findings, str(report)
    for name, table in report.summary["tables"].items():
        worst = table["max_deviation"]
        if name.endswith("KERNELS"):
            assert max(value for column, value in worst.items() if column.startswith("sigma")) < 1e-8
        elif name.endswith("DELTAFS"):
            assert max(worst.values()) < 1e-7
        else:
            assert worst.get("nker", 0) == 0
