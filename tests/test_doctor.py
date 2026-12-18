"""The run doctor: invariants of the output tables that hold whatever the system and the answer."""

import json

import numpy as np
import pytest

from plumm import BiasStack, OPESExplore, ReplicaExchange
from plumm.cli import main
from plumm.doctor import Doctor, check_run, replica_consistency
from plumm.io import TableWriter, read_table
from plumm.systems import oscillator

from conftest import make_simulation, require_native

DT = 0.002
COLVAR = ["time", "r", "opes.bias", "opes.rct", "opes.zed", "opes.neff", "opes.nker"]
KERNELS = ["time", "r", "sigma_r", "height", "logweight"]


def write(path, fields, rows, append=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    with TableWriter(path, fields, append=append) as table:
        for row in rows:
            table.write(row)


def colvar_rows(times, kernels=None):
    kernels = np.minimum(np.arange(len(times)), 40) if kernels is None else kernels
    return [[t, 0.3, -1.0, 0.5, 1.0, 10.0, n] for t, n in zip(times, kernels)]


def kernel_rows(times):
    return [[t, 0.3, 0.02, 1.0, 0.0] for t in times]


def checks(report, level="error"):
    return sorted({f.check for f in report.findings if f.level == level})


def test_clean_tables_pass(tmp_path):
    # The times of a long run drift in the last digits (69997.999997): strides are judged with a tolerance.
    times = np.arange(1, 2001)*1.0-np.linspace(0, 3e-6, 2000)
    write(tmp_path/"COLVAR", COLVAR, colvar_rows(times))
    write(tmp_path/"KERNELS", KERNELS, kernel_rows(times[19::20]))
    report = check_run(tmp_path)
    assert report.ok and not report.findings
    assert report.summary["tables"]["COLVAR"] == dict(rows=2000, first=1.0, last=pytest.approx(2000), stride=pytest.approx(1))


@pytest.mark.parametrize("fault, check, where", [
    ("two kernels per pace", "one-per-pace", "KERNELS"),
    ("kernels lost", "kernel-count", "COLVAR"),
    ("rows missing", "time-stride", "COLVAR"),
    ("rows twice", "time-order", "COLVAR"),
    ("not rolled back", "time-order", "COLVAR"),
    ("nan", "table-rows", "COLVAR"),
])
def test_each_fault_is_named(tmp_path, fault, check, where):
    times = np.arange(1, 401)*1.0
    colvar, kernels = colvar_rows(times), kernel_rows(times[19::20])
    if fault == "two kernels per pace":  # a step deposited twice, e.g. at an exchange
        kernels = [row for row in kernels for _ in range(2)]
    elif fault == "kernels lost":  # a restart that lost the kernels: nker 995 -> 0, rct and zed unchanged
        colvar = colvar_rows(times, np.where(times < 200, 40, np.minimum(times-200, 40)))
    elif fault == "rows missing":
        del colvar[100:150]
    elif fault == "rows twice":
        colvar[100:100] = colvar[100:103]
    elif fault == "not rolled back":  # a resume from 300 ps that appended to tables ending at 400 ps
        colvar += colvar_rows(times[300:], np.full(100, 40))
    elif fault == "nan":
        colvar[50][2] = float("nan")
    path = tmp_path/"COLVAR"
    path.parent.mkdir(exist_ok=True)
    with TableWriter(path, COLVAR, allow_nonfinite=True) as table:
        for row in colvar:
            table.write(row)
    write(tmp_path/"KERNELS", KERNELS, kernels)
    report = check_run(tmp_path)
    assert not report.ok
    assert {(f.check, f.where) for f in report.errors} == {(check, where)}


def test_walkers_write_one_kernel_each(tmp_path):
    times = np.repeat(np.arange(1, 101)*20.0, 4)
    write(tmp_path/"KERNELS", KERNELS, kernel_rows(times))
    assert checks(check_run(tmp_path)) == ["one-per-pace"]
    assert check_run(tmp_path, kernels_per_deposition=4).ok


def test_appended_rows_are_checked_once_and_torn_rows_wait(tmp_path):
    times = np.arange(1, 301)*1.0
    rows = colvar_rows(times)
    write(tmp_path/"COLVAR", COLVAR, rows[:100])
    doctor = Doctor(tmp_path)
    assert doctor.update().summary["tables"]["COLVAR"]["rows"] == 100
    whole = "".join("%23.16g" % v for v in rows[100])+"\n"
    with open(tmp_path/"COLVAR", "a") as stream:  # a row being written when the doctor looks
        stream.write(whole[:40])
    report = doctor.update()
    assert report.ok and report.summary["tables"]["COLVAR"]["rows"] == 100
    with open(tmp_path/"COLVAR", "a") as stream:
        stream.write(whole[40:])
    write(tmp_path/"COLVAR", COLVAR, rows[101:200], append=True)
    assert doctor.update().summary["tables"]["COLVAR"]["rows"] == 200
    # A fault that spans two reads: the repeated time is the last row of one and the first of the next.
    write(tmp_path/"COLVAR", COLVAR, rows[199:], append=True)
    report = doctor.update()
    assert checks(report) == ["time-order"] and report.summary["tables"]["COLVAR"]["rows"] == 301
    assert [(f.check, f.message) for f in report.errors] == [(f.check, f.message) for f in check_run(tmp_path).errors]


def test_a_restore_starts_the_check_again(tmp_path):
    times = np.arange(1, 301)*1.0
    write(tmp_path/"COLVAR", COLVAR, colvar_rows(times))
    doctor = Doctor(tmp_path)
    doctor.update()
    lines = (tmp_path/"COLVAR").read_text().splitlines(keepends=True)
    (tmp_path/"COLVAR").write_text("".join(lines[:201]))  # restore_outputs truncates to the checkpoint
    assert doctor.update().summary["tables"]["COLVAR"]["rows"] == 200
    write(tmp_path/"COLVAR", COLVAR, colvar_rows(times[200:], np.full(100, 40)), append=True)
    report = doctor.update()
    assert report.ok and report.summary["tables"]["COLVAR"]["rows"] == 300


def exchange_run(directory, attempts=3000, replicas=4, interval=100, pace=1000, deposition_shift=0.0, seed=3,
                 mean=1.5):
    """EXCHANGES and REPLICA_INDEX as plumm.ReplicaExchange writes them, with delta of two equilibrium ensembles:
    a Gaussian of variance twice its mean satisfies P(-delta) = exp(-delta) P(delta). Replicas 1 and 2 deposit
    every ``pace`` steps; ``deposition_shift`` is added to the deltas of those steps."""
    rng = np.random.default_rng(seed)
    exchanges, index, permutation = [], [[0.0, 0, *range(replicas)]], list(range(replicas))
    for attempt in range(1, attempts+1):
        step = attempt*interval
        for i in range(1, replicas):
            if i % 2 != attempt % 2:
                continue
            delta = rng.normal(mean, np.sqrt(2*mean))+(deposition_shift if step % pace == 0 else 0)
            probability = 1.0 if delta <= 0 else np.exp(-delta)
            accepted = int(rng.random() < probability)
            if accepted:
                permutation[i-1], permutation[i] = permutation[i], permutation[i-1]
            exchanges.append([step*DT, step, i-1, i, delta, probability, accepted])
        index.append([step*DT, step, *permutation])
    fields = ["time", "step", "replica_a", "replica_b", "delta", "probability", "accepted"]
    write(directory/"EXCHANGES", fields, exchanges)
    write(directory/"REPLICA_INDEX", ["time", "step"]+[f"replica{i}" for i in range(replicas)], index)
    steps = np.arange(1, attempts*interval//pace+1)*pace
    for replica in range(replicas):
        times = np.arange(1, attempts+1)*interval*DT
        write(directory/str(replica)/"opes"/"COLVAR", COLVAR, colvar_rows(times))
        if replica in (1, 2):
            write(directory/str(replica)/"opes"/"KERNELS", KERNELS, kernel_rows(steps*DT))
    return exchanges, index


def test_equilibrium_exchanges_pass(tmp_path):
    exchange_run(tmp_path)
    report = check_run(tmp_path)
    assert report.ok and not report.warnings
    pairs = report.summary["exchanges"]
    assert sorted(pairs) == ["0-1", "1-2", "2-3"]
    for name, pair in pairs.items():
        assert pair["acceptance"] == pytest.approx(pair["mean_probability"], abs=0.03)
        kinds = [k for k in ("deposition_steps", "other_steps") if k in pair]
        # Depositions fall on even attempts, the attempts of pair 1-2 alone.
        assert kinds == (["deposition_steps", "other_steps"] if name == "1-2" else ["other_steps"])
        for kind in kinds:
            assert pair[kind]["uphill_weight"] == pytest.approx(pair[kind]["downhill_fraction"], abs=0.05)
    assert report.summary["replicas_visited"] == [4, 4, 4, 4]


def test_a_deposition_inside_the_exchange_breaks_the_balance(tmp_path):
    """On deposition steps delta is lower (a kernel deposited under the configuration before its energy was taken);
    every other attempt, and the acceptance against the probabilities, look right."""
    exchange_run(tmp_path, attempts=6000, deposition_shift=-6.0)
    report = check_run(tmp_path)
    assert [(f.check, f.where) for f in report.errors] == [("exchange-balance", "EXCHANGES pair 1-2")]
    assert "deposition steps" in report.errors[0].message
    assert report.summary["exchanges"]["1-2"]["other_steps"]["z"] == pytest.approx(0, abs=4)


def test_exchange_bookkeeping_faults(tmp_path):
    fields = ["time", "step", "replica_a", "replica_b", "delta", "probability", "accepted"]
    exchanges, index = exchange_run(tmp_path/"rule")
    for row in exchanges:
        row[6] = 1  # every attempt accepted whatever its probability
    (tmp_path/"rule"/"EXCHANGES").unlink()
    write(tmp_path/"rule"/"EXCHANGES", fields, exchanges)
    assert "exchange-rule" in checks(check_run(tmp_path/"rule"))

    exchanges, index = exchange_run(tmp_path/"probability")
    exchanges[10][5] = 0.5*exchanges[10][5]+0.25
    (tmp_path/"probability"/"EXCHANGES").unlink()
    write(tmp_path/"probability"/"EXCHANGES", fields, exchanges)
    assert checks(check_run(tmp_path/"probability")) == ["exchange-rule"]

    exchanges, index = exchange_run(tmp_path/"index")
    index[500][2], index[500][3] = index[500][3], index[500][2]
    (tmp_path/"index"/"REPLICA_INDEX").unlink()
    write(tmp_path/"index"/"REPLICA_INDEX", ["time", "step"]+[f"replica{i}" for i in range(4)], index)
    assert checks(check_run(tmp_path/"index")) == ["replica-index"]


def test_a_copy_taken_mid_run_is_not_an_error(tmp_path):
    """rsync of a running directory: REPLICA_INDEX ahead of EXCHANGES, EXCHANGES cut inside an attempt, and one
    replica's tables behind the others."""
    exchanges, index = exchange_run(tmp_path)
    fields = ["time", "step", "replica_a", "replica_b", "delta", "probability", "accepted"]
    (tmp_path/"EXCHANGES").unlink()
    write(tmp_path/"EXCHANGES", fields, exchanges[:len(exchanges)-151])
    (tmp_path/"3"/"opes"/"COLVAR").unlink()
    write(tmp_path/"3"/"opes"/"COLVAR", COLVAR, colvar_rows(np.arange(1, 2801)*100*DT))
    report = check_run(tmp_path)
    assert report.ok
    assert [(f.check, f.where) for f in report.warnings] == [("replica-length", "3/opes/COLVAR")]


def hrex(directory, steps, reporter=False):
    replicas = []
    for r in range(3):
        _, system, positions, variables = oscillator()
        bias = OPESExplore(system, variables, temperature=300, barrier=10, pace=20, report_interval=10,
                           output_dir=directory/str(r)/"opes")
        replicas.append((make_simulation(system, positions, "Reference", langevin=True), bias))
    with ReplicaExchange([s for s, _ in replicas], [BiasStack([b]) for _, b in replicas], temperature=300,
                         exchange_interval=10, seed=1, output_dir=directory) as run:
        run.step(steps)
    return replicas


def test_a_real_run_passes_and_the_cli_reports_it(tmp_path, capsys):
    require_native()
    hrex(tmp_path/"run", 6000)
    report = check_run(tmp_path/"run")
    assert report.ok and not report.warnings, str(report)
    assert set(report.summary["tables"]) == {f"{r}/opes/{name}" for r in range(3) for name in ("COLVAR", "KERNELS")}
    assert report.summary["tables"]["1/opes/KERNELS"]["rows"] == 300
    assert report.summary["exchanges"]["0-1"]["attempts"] == 300
    assert main(["check", str(tmp_path/"run")]) == 0
    assert "0 errors, 0 warnings in 6 tables" in capsys.readouterr().out

    # The same run with every kernel written twice, as a step processed twice writes them.
    fields, _, rows = read_table(tmp_path/"run"/"1"/"opes"/"KERNELS")
    (tmp_path/"run"/"1"/"opes"/"KERNELS").unlink()
    write(tmp_path/"run"/"1"/"opes"/"KERNELS", fields, np.repeat(rows, 2, axis=0))
    assert main(["check", str(tmp_path/"run"), "--json"]) == 1
    result = json.loads(capsys.readouterr().out)
    assert not result["ok"]
    assert [(f["check"], f["where"]) for f in result["findings"]] == [("one-per-pace", "1/opes/KERNELS")]


def biased_samples(rng, bias, count):
    """Exact samples of x in a double well exp(-(x^2-1)^2/0.08-0.3x) under exp(-bias(x)) (kT = 1), by rejection."""
    x = rng.uniform(-2, 2, 40*count)
    log_density = -(x**2-1)**2/0.08-0.3*x-bias(x)
    return x[np.log(rng.random(len(x))) < log_density-log_density.max()][:count]


def test_replicas_reweighted_with_their_own_biases_agree(tmp_path, capsys):
    rng = np.random.default_rng(5)
    kT = 0.0083144626*300
    biases = [lambda x: 0*x, lambda x: -1.6*x, lambda x: (x**2-1)**2/0.16, lambda x: 0.5*x+0.2*x**2]
    fields = ["time", "x", "opes.bias"]
    for replica, bias in enumerate(biases):
        x = biased_samples(rng, bias, 20000)
        assert len(x) == 20000
        half = 0.5*bias(x)*kT  # the bias of a replica is spread over two tables, the second at twice the stride
        write(tmp_path/str(replica)/"opes"/"COLVAR", fields, np.column_stack([np.arange(20000)*1.0, x, half]))
        write(tmp_path/str(replica)/"opesE1"/"COLVAR", ["time", "y", "opesE1.bias"],
              np.column_stack([np.arange(0, 20000, 2)*1.0, x[::2], half[::2]]))
    grid = np.linspace(-2, 2, 40001)
    density = np.exp(-(grid**2-1)**2/0.08-0.3*grid)
    exact = -kT*np.log(density[grid >= 0].sum()/density[grid < 0].sum())
    rows, findings = replica_consistency(tmp_path, "x", ((-2, 0), (0, 2)), temperature=300)
    assert not findings
    assert [row["samples"] for row in rows] == [10000]*4
    for row in rows:
        assert row["delta_f"] == pytest.approx(exact, abs=5*row["error"]+0.05)
        assert row["error"] < 0.15

    # A replica whose recorded bias is not the one it sampled (here half of it) stands out from the others.
    (tmp_path/"1"/"opesE1"/"COLVAR").unlink()
    write(tmp_path/"1"/"opesE1"/"COLVAR", ["time", "y", "opesE1.bias"],
          np.column_stack([np.arange(0, 20000, 2)*1.0, np.zeros(10000), np.zeros(10000)]))
    rows, findings = replica_consistency(tmp_path, "x", ((-2, 0), (0, 2)), temperature=300)
    assert [(f.check, f.where) for f in findings] == [("replica-consistency", "1")]
    capsys.readouterr()
    main(["check", str(tmp_path), "--cvs", "x", "--basins", "-2", "0", "0", "2", "--temperature", "300"])
    output = capsys.readouterr().out
    assert "replica-consistency" in output and "replica 3: dF = " in output
