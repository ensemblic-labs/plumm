"""Optional external oracle; PLUMED is never imported by the library."""

import os
import math
import shutil
import subprocess

import cvpack
import numpy as np
import openmm as mm
import pytest

from plumm import Metadynamics, Variable
from plumm.analysis import evaluate_hills, write_fes
from plumm.io import read_table, TableWriter
from conftest import make_simulation
from test_biases import pair, variable


@pytest.mark.plumed
@pytest.mark.skipif(os.getenv("PLUMM_TEST_PLUMED") != "1", reason="Set PLUMM_TEST_PLUMED=1 for external oracle")
def test_plumed_driver_and_sum_hills(tmp_path):
    executable = shutil.which("plumed")
    assert executable, "PLUMM_TEST_PLUMED requested but no plumed executable found"
    oracle = tmp_path/"oracle"
    oracle.mkdir()
    (oracle/"trajectory.xyz").write_text("2\n10 10 10\nC 0 0 0\nC 0.3 0 0\n"*11)
    (oracle/"plumed.dat").write_text(
        "r: DISTANCE ATOMS=1,2 NOPBC\n"
        "metad: METAD ARG=r SIGMA=0.05 HEIGHT=1.2 PACE=2 BIASFACTOR=6 TEMP=300 FILE=HILLS\n"
        "PRINT ARG=r,metad.bias STRIDE=1 FILE=COLVAR\n"
        "deltaF: CONSTANT VALUE=2.5\n"
        "PRINT ARG=deltaF STRIDE=1 FILE=DeltaF\n")
    subprocess.run([executable, "driver", "--ixyz", "trajectory.xyz", "--length-units", "nm",
                    "--timestep", "0.001"], cwd=oracle, check=True, capture_output=True, text=True)
    system = pair(mass=0)
    with Metadynamics(system, [variable()], pace=2, report_interval=1, output_dir=tmp_path/"plumm") as bias:
        sim = make_simulation(system, [[0, 0, 0], [.3, 0, 0]])
        bias.step(sim, 10)
    for filename in ("HILLS", "COLVAR"):
        p_fields, p_meta, p_data = read_table(tmp_path/"plumm"/filename)
        o_fields, o_meta, o_data = read_table(oracle/filename)
        assert p_fields == o_fields
        assert p_meta == o_meta
        np.testing.assert_allclose(p_data, o_data, atol=1e-6, rtol=2e-7)
        # Default numeric formatting, not only a whitespace-insensitive parser.
        p_line = next(x for x in (tmp_path/"plumm"/filename).read_text().splitlines() if not x.startswith("#"))
        o_line = next(x for x in (oracle/filename).read_text().splitlines() if not x.startswith("#"))
        assert p_line == o_line
    subprocess.run([executable, "sum_hills", "--hills", str(tmp_path/"plumm"/"HILLS"),
                    "--min", "0", "--max", "1", "--bin", "500", "--outfile", "fes.dat",
                    "--fmt", "%23.16g"], cwd=oracle, check=True, capture_output=True, text=True)
    _, _, data = read_table(oracle/"fes.dat")
    fes, derivative = evaluate_hills(tmp_path/"plumm"/"HILLS", data[:, :1])
    np.testing.assert_allclose(fes, data[:, 1], atol=1e-10, rtol=1e-10)
    np.testing.assert_allclose(derivative[:, 0], data[:, 2], atol=1e-9, rtol=1e-9)
    # DeltaF is a PRINT label, not a universally defined PLUMED action.
    with TableWriter(tmp_path/"DeltaF", ["time", "deltaF"], fmt=" %f") as writer:
        for i in range(11):
            writer.write([i*.001, 2.5])
    assert (tmp_path/"DeltaF").read_text() == (oracle/"DeltaF").read_text()


@pytest.mark.plumed
@pytest.mark.skipif(os.getenv("PLUMM_TEST_PLUMED") != "1", reason="Set PLUMM_TEST_PLUMED=1 for external oracle")
def test_plumed_two_periodic_cvs_and_fes_export(tmp_path):
    executable = shutil.which("plumed")
    assert executable
    positions = [[0, 1, 0], [0, 0, 0], [1, 0, 0], [1, -1, 0],
                 [0, 1, 2], [0, 0, 2], [1, 0, 2], [1, 0, 3]]
    system = mm.System()
    for _ in positions:
        system.addParticle(0)
    variables = [Variable(cvpack.Torsion(*range(i, i+4), name=name), .35, -math.pi, math.pi, 65)
                 for i, name in [(0, "phi"), (4, "psi")]]
    with Metadynamics(system, variables, pace=1, report_interval=1, output_dir=tmp_path/"plumm") as bias:
        sim = make_simulation(system, positions)
        bias.step(sim, 4)
    write_fes(tmp_path/"plumm"/"HILLS", tmp_path/"FES", variables)
    oracle = tmp_path/"oracle"
    oracle.mkdir()
    frame = "8\n10 10 10\n"+"".join("C "+" ".join(map(str, p))+"\n" for p in positions)
    (oracle/"trajectory.xyz").write_text(frame*5)
    (oracle/"plumed.dat").write_text(
        "phi: TORSION ATOMS=1,2,3,4 NOPBC\n"
        "psi: TORSION ATOMS=5,6,7,8 NOPBC\n"
        "metad: METAD ARG=phi,psi SIGMA=0.35,0.35 HEIGHT=1.2 PACE=1 BIASFACTOR=6 TEMP=300 FILE=HILLS\n"
        "PRINT ARG=phi,psi,metad.bias STRIDE=1 FILE=COLVAR\n")
    subprocess.run([executable, "driver", "--ixyz", "trajectory.xyz", "--length-units", "nm",
                    "--timestep", "0.001"], cwd=oracle, check=True, capture_output=True, text=True)
    for filename in ("HILLS", "COLVAR"):
        pf, pm, pd = read_table(tmp_path/"plumm"/filename)
        of, om, od = read_table(oracle/filename)
        assert (pf, pm) == (of, om)
        np.testing.assert_allclose(pd, od, atol=1e-6, rtol=2e-7)
    subprocess.run([executable, "sum_hills", "--hills", str(tmp_path/"plumm"/"HILLS"),
                    "--bin", "64,64", "--outfile", "fes.dat", "--fmt", "%23.16g"],
                   cwd=oracle, check=True, capture_output=True, text=True)
    pf, pm, pd = read_table(tmp_path/"FES")
    of, om, od = read_table(oracle/"fes.dat")
    assert (pf, pm) == (of, om)
    np.testing.assert_allclose(pd, od, atol=1e-9, rtol=1e-9)


def test_periodic_bounds_of_fields_headers():
    from plumm.analysis import _bound
    assert _bound("-pi") == -math.pi and _bound("pi") == math.pi and _bound("+pi") == math.pi
    assert _bound("2pi") == _bound("2*pi") == 2*math.pi and _bound("-pi/2") == -math.pi/2 and _bound("1.5") == 1.5
    for text in ("pipi", "pi/0", "pi.real"):
        with pytest.raises(ValueError, match="periodic bound"):
            _bound(text)
