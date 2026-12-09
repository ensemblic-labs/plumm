"""Multiple walkers against PLUMED WALKERS_MPI (mpirun plumed driver --multi) on prescribed CV paths."""

import math
import os
import shutil
import subprocess
import threading

import cvpack
import numpy as np
import openmm as mm
from openmm import unit
import pytest

from plumm import Metadynamics, MultipleWalkers, OPES, OPESExplore, Variable
from plumm.io import read_table
from conftest import make_simulation


pytestmark = [pytest.mark.plumed, pytest.mark.skipif(
    os.getenv("PLUMM_TEST_PLUMED") != "1", reason="Set PLUMM_TEST_PLUMED=1 for external oracle")]

# PLUMED 2.10 Tools.h uses this older molar Boltzmann constant; match kT so the comparison measures the algorithm.
TEMPERATURE = 300*0.0083144621/unit.MOLAR_GAS_CONSTANT_R.value_in_unit(unit.kilojoule_per_mole/unit.kelvin)


def run_plumed(directory, walkers, plumed_input, trajectories):
    executable, mpirun = shutil.which("plumed"), shutil.which("mpirun")
    assert executable and mpirun
    directory.mkdir()
    for w, frames in enumerate(trajectories):
        (directory/f"trajectory.{w}.xyz").write_text("".join(
            f"{len(frame)}\n10 10 10\n"+"".join("C "+" ".join(format(x, '.17g') for x in pos)+"\n" for pos in frame)
            for frame in frames))
    (directory/"plumed.dat").write_text(plumed_input)
    result = subprocess.run([mpirun, "-np", str(walkers), executable, "driver", "--multi", str(walkers),
                             "--ixyz", "trajectory.xyz", "--length-units", "nm", "--timestep", "0.001"],
                            cwd=directory, capture_output=True, text=True)
    assert result.returncode == 0, result.stdout+result.stderr


def paths(periodic, walkers, n):
    """Per walker: CV path and the matching atom frames (distinct, crossing paths)."""
    t = np.arange(n)
    result = []
    for w in range(walkers):
        if periodic:
            path = np.stack([np.pi*np.sin(t*.077+2.1*w), np.pi*np.cos(t*.113+1.3*w)], axis=-1)
            frames = [[[0, 1, 0], [0, 0, 0], [1, 0, 0], [1, math.cos(phi), math.sin(phi)],
                       [0, 1, 2], [0, 0, 2], [1, 0, 2], [1, math.cos(psi), 2+math.sin(psi)]] for phi, psi in path]
        else:
            path = (.5+.25*np.sin(t*.19+1.7*w))[:, None]
            frames = [[[0, 0, 0], [float(x[0]), 0, 0]] for x in path]
        result.append((path, frames))
    return result


def variables_for(periodic):
    if periodic:
        return ([Variable(cvpack.Torsion(*range(i, i+4), name=name), .35, -math.pi, math.pi, 193)
                 for i, name in [(0, "phi"), (4, "psi")]],
                "phi: TORSION ATOMS=1,2,3,4 NOPBC\npsi: TORSION ATOMS=5,6,7,8 NOPBC\n", "phi,psi")
    return [Variable(cvpack.Distance(0, 1, name="r"), .05, 0, 1, 1001)], "r: DISTANCE ATOMS=1,2 NOPBC\n", "r"


@pytest.mark.parametrize("walkers", [2, 3])
@pytest.mark.parametrize("bias_class", [OPES, OPESExplore])
@pytest.mark.parametrize("periodic,adaptive,compression,sigma_mode",
                         [(False, False, 0, "specified"), (False, True, 1, "adaptive"), (True, True, 1, "adaptive")])
def test_opes_walkers_match_plumed(tmp_path, walkers, bias_class, periodic, adaptive, compression, sigma_mode):
    n = 121
    variables, definitions, names = variables_for(periodic)
    walker_paths = paths(periodic, walkers, n)
    sigma = ",".join(str(v.sigma) for v in variables) if sigma_mode == "specified" else "ADAPTIVE"
    options = dict(temperature=TEMPERATURE, barrier=20, pace=2, adaptive_sigma=adaptive,
                   compression_threshold=compression)
    extra = "" if adaptive else " FIXED_SIGMA"
    if sigma_mode == "adaptive":
        floors = [.12, .12] if periodic else [.02]
        options.update(sigma_mode="adaptive", adaptive_sigma_stride=8, sigma_min=floors)
        extra += " ADAPTIVE_SIGMA_STRIDE=8 SIGMA_MIN="+",".join(map(str, floors))
    run_plumed(tmp_path/"oracle", walkers, definitions +
               f"opes: {bias_class._algorithm} ARG={names} SIGMA={sigma} BARRIER=20 TEMP=300 PACE=2 "
               f"COMPRESSION_THRESHOLD={compression}{extra} WALKERS_MPI\n"
               f"PRINT ARG={names},opes.bias,opes.rct,opes.zed,opes.neff,opes.nker STRIDE=1 FILE=COLVAR "
               "FMT=%23.16g\n", [frames for _, frames in walker_paths])

    biases, simulations = [], []
    for w, (_, frames) in enumerate(walker_paths):
        system = mm.System()
        for _ in frames[0]:
            system.addParticle(0)
        biases.append(bias_class(system, variables, output_dir=tmp_path/f"plumm{w}", **options))
        simulations.append(make_simulation(system, frames[0]))
    group = MultipleWalkers(biases)
    # Replay exact CV values and KDE bias (not the spline) through the walkers' update path, one thread
    # per walker, as tests/test_opes_plumed.py does for one walker.
    recorded = [[] for _ in range(walkers)]
    errors = []

    def replay(w):
        bias, (path, _) = biases[w], walker_paths[w]
        try:
            bias._open_outputs()
            for i, point in enumerate(path):
                values = [v.normalize(float(x)) for v, x in zip(variables, point)]
                energy = float(bias.evaluate(values)[0])
                bias._process_update(i, values, energy, simulations[w].context, i*.001)
                recorded[w].append([i*.001, *values, energy, bias.rct, bias.estimator.Zed, bias.neff,
                                    bias.kernel_count])
        except BaseException as error:
            errors.append(error)
            group._exchange.abort()

    threads = [threading.Thread(target=replay, args=(w,)) for w in range(walkers)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    group.close()
    assert not errors, errors
    assert biases[0].deposition_count > 10*walkers
    pf, pm, pd = read_table(tmp_path/"plumm0"/"KERNELS")
    of, om, od = read_table(tmp_path/"oracle"/"KERNELS")
    assert pf == of
    assert pm.keys() == om.keys()
    np.testing.assert_allclose(pd, od, atol=1e-9, rtol=1e-9)
    for w in range(walkers):
        if w:
            assert sorted(p.name for p in (tmp_path/f"plumm{w}").iterdir()) == ["COLVAR"]
        _, _, reference = read_table(tmp_path/"oracle"/f"COLVAR.{w}")
        np.testing.assert_allclose(recorded[w], reference, atol=1e-9, rtol=1e-9)


@pytest.mark.parametrize("walkers", [2, 3])
@pytest.mark.parametrize("periodic", [False, True])
@pytest.mark.parametrize("bias_factor", [None, 6])
def test_metad_walkers_match_plumed(tmp_path, walkers, periodic, bias_factor):
    """Real stepping: zero-mass atoms stay put, and positions follow each walker's path between steps."""
    n = 41
    variables, definitions, names = variables_for(periodic)
    if periodic:
        # A finer grid: the spline error at the hills' cutoff kinks scales with the spacing.
        variables = [Variable(v.cv, v.sigma, v.minimum, v.maximum, 401) for v in variables]
    walker_paths = paths(periodic, walkers, n)
    sigma = ",".join(str(v.sigma) for v in variables)
    tempering = "" if bias_factor is None else f" BIASFACTOR={bias_factor}"
    run_plumed(tmp_path/"oracle", walkers, definitions +
               f"metad: METAD ARG={names} SIGMA={sigma} HEIGHT=1.2 PACE=2{tempering} TEMP=300 FILE=HILLS "
               "WALKERS_MPI\n"
               f"PRINT ARG={names},metad.bias STRIDE=1 FILE=COLVAR\n", [frames for _, frames in walker_paths])
    biases, simulations = [], []
    for w, (_, frames) in enumerate(walker_paths):
        system = mm.System()
        for _ in frames[0]:
            system.addParticle(0)
        biases.append(Metadynamics(system, variables, temperature=TEMPERATURE, pace=2, report_interval=1,
                                   bias_factor=bias_factor, output_dir=tmp_path/f"plumm{w}"))
        simulations.append(make_simulation(system, frames[0]))
    with MultipleWalkers(biases) as group:
        group.step(simulations, 0)
        for i in range(1, n):
            for simulation, (_, frames) in zip(simulations, walker_paths):
                simulation.context.setPositions(frames[i])
            group.step(simulations, 1)
    assert biases[0].hill_count == walkers*((n-1)//2)
    assert sorted(p.name for p in (tmp_path/"plumm1").iterdir()) == ["COLVAR"]
    pf, pm, pd = read_table(tmp_path/"plumm0"/"HILLS")
    of, om, od = read_table(tmp_path/"oracle"/"HILLS")
    assert (pf, pm) == (of, om)
    # Every walker's hill, in walker order: times, centers (to the torsion formulas' last bits) and widths
    # agree. Well-tempered heights come
    # from the bias at the walker's CV, which PLUMM reads from its spline grid and PLUMED sums from the hills;
    # the stretched Gaussian's derivative jumps at its cutoff, which the spline smooths over by ~h*jump/8.
    height = pf.index("height")
    np.testing.assert_allclose(np.delete(pd, height, axis=1), np.delete(od, height, axis=1), rtol=0, atol=1e-12)
    np.testing.assert_allclose(pd[:, height], od[:, height], rtol=1e-15 if bias_factor is None else 2e-5)
    for w in range(walkers):
        pf, pm, pd = read_table(tmp_path/f"plumm{w}"/"COLVAR")
        of, om, od = read_table(tmp_path/"oracle"/f"COLVAR.{w}")
        assert (pf, pm) == (of, om)
        np.testing.assert_allclose(pd[:, :-1], od[:, :-1], rtol=0, atol=1e-12)
        np.testing.assert_allclose(pd[:, -1], od[:, -1], rtol=0, atol=5e-5)
