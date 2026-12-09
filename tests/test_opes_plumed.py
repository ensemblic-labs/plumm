"""Independent OPES_METAD oracle on prescribed CV paths (no dynamics drift)."""

import math
import os
import shutil
import subprocess

import cvpack
import numpy as np
import openmm as mm
from openmm import unit
import pytest

from plumm import OPES, OPESExplore, Variable, HarmonicRestraint, TrajectoryReweighting
from plumm.io import read_table
from conftest import make_simulation


pytestmark = [pytest.mark.plumed, pytest.mark.skipif(
    os.getenv("PLUMM_TEST_PLUMED") != "1", reason="Set PLUMM_TEST_PLUMED=1 for external oracle")]


@pytest.mark.parametrize("bias_class", [OPES, OPESExplore])
@pytest.mark.parametrize("overrides", [False, True])
@pytest.mark.parametrize("features", [False, True])
@pytest.mark.parametrize("periodic,adaptive,compression", [(False, False, 0), (False, True, 1), (True, True, 1)])
def test_opes_matches_plumed_path(tmp_path, periodic, adaptive, compression, bias_class, overrides, features):
    executable = shutil.which("plumed")
    assert executable
    n = 151
    t = np.arange(n)
    if periodic:
        path = np.stack([np.pi*np.sin(t*.077), np.pi*np.cos(t*.113)], axis=-1)
        variables = [Variable(cvpack.Torsion(*range(i, i+4), name=name), .35, -math.pi, math.pi, 193)
                     for i, name in [(0, "phi"), (4, "psi")]]
        frames = []
        for phi, psi in path:
            positions = [[0, 1, 0], [0, 0, 0], [1, 0, 0], [1, math.cos(phi), math.sin(phi)],
                         [0, 1, 2], [0, 0, 2], [1, 0, 2], [1, math.cos(psi), 2+math.sin(psi)]]
            frames.append(positions)
        definitions = "phi: TORSION ATOMS=1,2,3,4 NOPBC\npsi: TORSION ATOMS=5,6,7,8 NOPBC\n"
        names, sigma = "phi,psi", "0.35,0.35"
    else:
        path = (.5+.25*np.sin(t*.19))[:, None]
        variables = [Variable(cvpack.Distance(0, 1, name="r"), .05, 0, 1, 1001)]
        frames = [[[0, 0, 0], [float(x[0]), 0, 0]] for x in path]
        definitions, names, sigma = "r: DISTANCE ATOMS=1,2 NOPBC\n", "r", "0.05"
    oracle = tmp_path/"oracle"
    oracle.mkdir()
    (oracle/"trajectory.xyz").write_text("".join(
        f"{len(frame)}\n10 10 10\n"+"".join("C "+" ".join(format(x,'.17g') for x in pos)+"\n" for pos in frame)
        for frame in frames))
    fixed = "" if adaptive else " FIXED_SIGMA"
    extra, options = "", {}
    if overrides:
        floors = [.3, .3] if periodic else [.04]
        extra = " BIASFACTOR=5 EPSILON=0.02 KERNEL_CUTOFF=3.5 SIGMA_MIN="+",".join(map(str, floors))
        options = dict(bias_factor=5, epsilon=.02, kernel_cutoff=3.5, sigma_min=floors)
    if features:
        sigma = "ADAPTIVE"
        extra += " ADAPTIVE_SIGMA_STRIDE=8 UPDATE_FROM=0.0045 UPDATE_UNTIL=0.1205 EXCLUDED_REGION=excluded"
        bounds = [[[-.3, .3], [-math.pi, math.pi]]] if periodic else [[(.45, .55)]]
        expression = "step(x+0.3)*step(0.3-x)" if periodic else "step(x-0.45)*step(0.55-x)"
        definitions += f"excluded: CUSTOM ARG={names.split(',')[0]} FUNC={expression} PERIODIC=NO\n"
        options.update(sigma_mode="adaptive", adaptive_sigma_stride=8, update_from=.0045,
                       update_until=.1205, excluded_regions=bounds)
        if not overrides:
            floors = [.12, .12] if periodic else [.02]
            options["sigma_min"] = floors
            extra += " SIGMA_MIN="+",".join(map(str, floors))
        if bias_class is OPES:
            center = 0 if periodic else .5
            definitions += f"extra: RESTRAINT ARG={names.split(',')[0]} AT={center} KAPPA=3\n"
            extra += " EXTRA_BIAS=extra.bias"
    weight_action, weight_print = "", ""
    if features:
        components = "opes.bias,extra.bias" if bias_class is OPES else "opes.bias"
        weight_action = f"weight: REWEIGHT_BIAS ARG={components} TEMP=300\n"
        weight_print = ",extra.bias,weight" if bias_class is OPES else ",weight"
    (oracle/"plumed.dat").write_text(definitions+
        f"opes: {bias_class._algorithm} ARG={names} SIGMA={sigma} BARRIER=20 TEMP=300 PACE=2 COMPRESSION_THRESHOLD={compression}{fixed}{extra}\n"
        +weight_action+
        f"PRINT ARG={names},opes.bias,opes.rct,opes.zed,opes.neff,opes.nker{weight_print} STRIDE=1 FILE=COLVAR FMT=%23.16g\n")
    result = subprocess.run([executable, "driver", "--ixyz", "trajectory.xyz", "--length-units", "nm",
                             "--timestep", "0.001"], cwd=oracle, capture_output=True, text=True)
    assert result.returncode == 0, result.stdout+result.stderr
    system = mm.System()
    for _ in frames[0]:
        system.addParticle(0)
    if features and bias_class is OPES:
        options["extra_biases"] = [HarmonicRestraint(system, variables[0], center, 3)]
    # PLUMED 2.10 Tools.h uses this older molar Boltzmann constant.
    # Match kT explicitly so this comparison measures the algorithm.
    temperature = 300*0.0083144621/unit.MOLAR_GAS_CONSTANT_R.value_in_unit(
        unit.kilojoule_per_mole/unit.kelvin)
    bias = bias_class(system, variables, temperature=temperature, barrier=20, pace=2, adaptive_sigma=adaptive,
                compression_threshold=compression, output_dir=tmp_path/"plumm", **options)
    sim = make_simulation(system, frames[0])
    # Replay exact CV values, not the spline approximation, for a strict
    # estimator comparison; separate tests check native OpenMM forces/stepping.
    bias._open_outputs()
    recorded = []
    for i, point in enumerate(path):
        values = [v.normalize(float(x)) for v, x in zip(variables, point)]
        energy = float(bias.evaluate(values)[0])
        if features:
            sim.context.setPositions(frames[i])
            extra_energy = bias._extra_energy(sim.context)
            bias._process_update(i, values, energy, sim.context, i*.001, extra_energy)
        elif i and i % 2 == 0:
            bias._deposit(values, energy, sim.context, time=i*.001)
        recorded.append([i*.001, *values, energy, bias.rct, bias.estimator.Zed, bias.neff, bias.kernel_count])
        if features:
            if bias_class is OPES:
                recorded[-1].append(extra_energy)
            recorded[-1].append((energy+extra_energy)/bias.kT)
    bias.close()
    pf, pm, pd = read_table(tmp_path/"plumm"/"KERNELS")
    of, om, od = read_table(oracle/"KERNELS")
    assert pf == of
    assert pm.keys() == om.keys()
    for key in pm:
        if key in {"biasfactor", "epsilon", "kernel_cutoff", "compression_threshold"}:
            assert float(pm[key]) == pytest.approx(float(om[key]), rel=1e-12)
        else:
            assert pm[key] == om[key]
    np.testing.assert_allclose(pd, od, atol=1e-9, rtol=1e-9)
    _, _, reference = read_table(oracle/"COLVAR")
    np.testing.assert_allclose(recorded, reference, atol=1e-9, rtol=1e-9)
    if features:
        trajectory = TrajectoryReweighting.from_colvar(oracle/"COLVAR", names.split(","), temperature=temperature,
                                                       bias_columns=components.split(","))
        np.testing.assert_allclose(trajectory.log_weights, reference[:, -1]-reference[:, -1].max(), atol=1e-10)
