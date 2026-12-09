"""ExtendedABF against PLUMED DRR (eABF) on prescribed CV paths.

With FRICTION=0 the extended dynamics are deterministic, so every step's
DRR components, the atom forces and the TEXTOUTPUT gradient/count files can
be compared. Needs PLUMED built with the drr module (and Boost serialization).
"""

import math
import os
from pathlib import Path
import shutil
import subprocess

import cvpack
import numpy as np
import openmm as mm
from openmm import unit
import pytest

from plumm import ExtendedABF, Variable
from plumm.abf import integrate_gradient, read_gradients
from plumm.io import read_table
from conftest import make_simulation, require_native

pytestmark = pytest.mark.skipif(os.getenv("PLUMM_TEST_PLUMED") != "1",
                                reason="Set PLUMM_TEST_PLUMED=1 for external oracle")

STEPS = 90
DT = 0.002
# PLUMED's kB (0.0083144621) differs from OpenMM's in the 8th digit: give PLUMM the temperatures of PLUMED's kT.
SCALE = 0.0083144621/unit.MOLAR_GAS_CONSTANT_R.value_in_unit(unit.kilojoule_per_mole/unit.kelvin)


def distance_frames():
    t = np.arange(STEPS)
    r = 0.5+0.22*np.sin(0.21*t)+0.03*np.sin(1.3*t)
    frames = [np.array([[0, 0, 0], [x, 0, 0], [0, 1, 0], [1, 1, 0]]) for x in r]
    return frames, Variable(cvpack.Distance(0, 1, name="r"), None, 0.2, 0.8, 13), "r: DISTANCE ATOMS=1,2 NOPBC\n"


def torsion_frames(second=False):
    t = np.arange(STEPS)
    phi = 2.9+0.6*np.sin(0.17*t)  # Crosses +-pi.
    psi = -1.0+1.4*np.sin(0.11*t+0.3)
    frames = []
    for a, b in zip(phi, psi):
        frames.append(np.array([[0, 1, 0], [0, 0, 0], [1, 0, 0], [1, math.cos(a), math.sin(a)],
                                [3, 1, 0], [3, 0, 0], [4, 0, 0], [4, math.cos(b), math.sin(b)]]))
    variables = [Variable(cvpack.Torsion(0, 1, 2, 3, name="phi"), None, -math.pi, math.pi, 25)]
    script = "phi: TORSION ATOMS=1,2,3,4 NOPBC\n"
    if second:
        variables.append(Variable(cvpack.Torsion(4, 5, 6, 7, name="psi"), None, -math.pi, math.pi, 19))
        script += "psi: TORSION ATOMS=5,6,7,8 NOPBC\n"
    return frames, variables, script


def run_plumed(directory, frames, script):
    executable = shutil.which("plumed")
    assert executable, "PLUMM_TEST_PLUMED requested but no plumed executable found"
    directory.mkdir()
    n = len(frames[0])
    (directory/"trajectory.xyz").write_text("".join(
        f"{n}\n10 10 10\n"+"".join("C "+" ".join(f"{x:.12f}" for x in p)+"\n" for p in frame) for frame in frames))
    (directory/"plumed.dat").write_text("UNITS LENGTH=nm ENERGY=kj/mol TIME=ps\n"+script)
    result = subprocess.run([executable, "driver", "--ixyz", "trajectory.xyz", "--length-units", "nm", "--timestep",
                             str(DT), "--dump-forces", "forces.xyz", "--dump-forces-fmt", "%.12f"],
                            cwd=directory, capture_output=True, text=True)
    if "DRR" in result.stdout+result.stderr and "not registered" in result.stdout+result.stderr:
        pytest.fail("PLUMED lacks the drr module (configure --enable-modules=drr --enable-boost_serialization)")
    assert result.returncode == 0, result.stdout+result.stderr
    forces, lines = [], (directory/"forces.xyz").read_text().splitlines()
    while lines:
        count = int(lines[0])
        forces.append(np.array([[float(x) for x in line.split()[1:4]] for line in lines[2:2+count]]))
        lines = lines[2+count:]
    return np.array(forces)


def frame_system(n):
    system = mm.System()
    for _ in range(n):
        system.addParticle(0)  # Massless: positions are prescribed frame by frame.
    return system


def read_grid_file(path):
    rows = [line.split() for line in Path(path).read_text().splitlines() if not line.startswith("#")]
    return np.array(rows, dtype=float)


CASES = {
    # name: (frames, variables, CV script, DRR options, PLUMM options, extra PLUMED lines)
    "distance-walls": lambda: (*distance_frames()[:1], [distance_frames()[1]], distance_frames()[2],
                               "KAPPA=800 TAU=0.06 FULLSAMPLES=8 MAXFACTOR=0.7",
                               dict(kappa=800, tau=0.06, full_samples=8, max_factor=0.7,
                                    extended_walls=[(0.3, 0.7)], extended_wall_kappa=[2000]),
                               "uw: UPPER_WALLS ARG=eabf.r_fict AT=0.7 KAPPA=2000\n"
                               "lw: LOWER_WALLS ARG=eabf.r_fict AT=0.3 KAPPA=2000\n"),
    "torsion-default-kappa": lambda: (*torsion_frames()[:1], torsion_frames()[1], torsion_frames()[2],
                                      "TAU=0.05 FULLSAMPLES=6 EXTTEMP=500",
                                      dict(tau=0.05, full_samples=6, extended_temperature=500*SCALE), ""),
    "torsions-2d": lambda: (*torsion_frames(True)[:1], torsion_frames(True)[1], torsion_frames(True)[2],
                            "KAPPA=300,200 TAU=0.05,0.08 FULLSAMPLES=4 MAXFACTOR=1,0.5",
                            dict(kappa=[300, 200], tau=[0.05, 0.08], full_samples=4, max_factor=[1, 0.5]), ""),
}


@pytest.mark.parametrize("backend", ["host", "device"])
@pytest.mark.parametrize("case", sorted(CASES))
def test_drr_matches_plumed(tmp_path, case, backend, platform_name):
    if backend == "device":
        require_native()
    elif platform_name != "Reference":
        pytest.skip("the host backend is platform independent")
    frames, variables, definition, drr_options, options, extra = CASES[case]()
    names = [v.name for v in variables]
    grid = " ".join([
        "GRID_MIN="+",".join("-pi" if v.minimum == -math.pi else str(v.minimum) for v in variables),
        "GRID_MAX="+",".join("pi" if v.maximum == math.pi else str(v.maximum) for v in variables),
        "GRID_BIN="+",".join(str(v.grid_points-1) for v in variables)])
    components = [f"eabf.{n}_{c}" for c in ("fict", "vfict", "biasforce", "springforce") for n in names]
    script = (definition+f"eabf: DRR ARG={','.join(names)} {grid} FRICTION={','.join(['0']*len(names))} TEMP=300 {drr_options} "
              "OUTPUTFREQ=40 TEXTOUTPUT\n"+extra +
              f"PRINT ARG={','.join(names)},eabf.bias,{','.join(components)} STRIDE=1 FILE=COLVAR FMT=%.14f\n")
    plumed_forces = run_plumed(tmp_path/"oracle", frames, script)
    _, _, expected = read_table(tmp_path/"oracle"/"COLVAR")

    system = frame_system(len(frames[0]))
    abf = ExtendedABF(system, variables, temperature=300*SCALE, friction=0, seed=1, report_interval=1,
                      output_interval=40, output_dir=tmp_path/"plumm", backend=backend, **options)
    sim = make_simulation(system, frames[0], platform_name, dt=DT)
    for index, (frame, plumed_force) in enumerate(zip(frames, plumed_forces)):
        sim.context.setPositions(frame)
        abf.step(sim, 0)  # Process this step at the prescribed positions.
        state = sim.context.getState(energy=True, forces=True, groups={abf.force.getForceGroup()})
        np.testing.assert_allclose(state.getForces(asNumpy=True).value_in_unit(unit.kilojoule_per_mole/unit.nanometer),
                                   plumed_force, atol=1e-7, err_msg=f"step {index}")
        sim.step(1)
    abf.close()
    fields, _, actual = read_table(tmp_path/"plumm"/"COLVAR")
    assert fields == ["time", *names, "eabf.bias", *components]
    np.testing.assert_allclose(actual, expected, rtol=1e-9, atol=1e-9)
    # The ramp and (if any) the walls acted.
    biasforce = expected[:, 2+len(names)+2*len(names):2+len(names)+3*len(names)]
    assert np.count_nonzero(biasforce) > STEPS//4

    # The files of the last output step (80): samples 0-79.
    for name in ("abf.grad", "abf.count", "czar.grad", "czar.count", "zgrad", "zcount"):
        ours, theirs = tmp_path/"plumm"/f"eabf.{name}", tmp_path/"oracle"/f"eabf.{name}"
        assert ours.read_text().splitlines()[:len(variables)+1] == theirs.read_text().splitlines()[:len(variables)+1]
        np.testing.assert_allclose(read_grid_file(ours), read_grid_file(theirs), rtol=0, atol=2.5e-9, err_msg=name)
    if len(variables) == 1:
        for name in ("abf.pmf", "czar.pmf"):
            np.testing.assert_allclose(read_grid_file(tmp_path/"plumm"/f"eabf.{name}"),
                                       read_grid_file(tmp_path/"oracle"/f"eabf.{name}"), atol=2.5e-9)
    assert np.count_nonzero(read_grid_file(tmp_path/"oracle"/"eabf.czar.grad")[:, len(variables):])
    # PLUMED's files read into DRR address order, and integrate as PLUMM's own.
    ours, theirs = read_gradients(tmp_path/"plumm"/"eabf"), read_gradients(tmp_path/"oracle"/"eabf")
    np.testing.assert_array_equal(theirs["counts"], ours["counts"])
    np.testing.assert_allclose(theirs["gradient"], ours["gradient"], atol=2.5e-9)
    free = integrate_gradient(theirs["gradient"], theirs["counts"], theirs["bins"], theirs["widths"],
                              theirs["periodic"])
    np.testing.assert_allclose(free, integrate_gradient(ours["gradient"], ours["counts"], ours["bins"],
                                                        ours["widths"], ours["periodic"]), atol=1e-7)
    assert np.count_nonzero(np.isfinite(free)) == np.count_nonzero(theirs["counts"])
