"""Walls and moving restraints against PLUMED (driver on prescribed trajectories), plus PLUMED-free checks."""

import math
import os
import shutil
import subprocess

import cvpack
import numpy as np
import openmm as mm
from openmm import unit
import pytest

from plumm import LowerWall, MovingRestraint, UpperWall, Variable, combine_walls
from plumm.io import read_table
from conftest import make_simulation, require_native

plumed = pytest.mark.skipif(os.getenv("PLUMM_TEST_PLUMED") != "1",
                            reason="Set PLUMM_TEST_PLUMED=1 for external oracle")


def distance_frames():
    # r passes 0.2 -> 0.75 -> 0.25, crossing walls and the moving center.
    radii = np.concatenate([np.linspace(.2, .75, 9), np.linspace(.7, .25, 8)])
    return [np.array([[0, 0, 0], [r, 0, 0]]) for r in radii], Variable(
        cvpack.Distance(0, 1, name="r"), .05, 0, 1.5, 301), "r: DISTANCE ATOMS=1,2 NOPBC\n"


def torsion_frames():
    # The dihedral turns through +-pi.
    frames = []
    for angle in np.linspace(2.2, 4.1, 17):
        frames.append(np.array([[0, 1, 0], [0, 0, 0], [1, 0, 0], [1, math.cos(angle), math.sin(angle)]]))
    return frames, Variable(cvpack.Torsion(0, 1, 2, 3, name="phi"), .2, -math.pi, math.pi, 181), \
        "phi: TORSION ATOMS=1,2,3,4 NOPBC\n"


def run_plumed(tmp_path, frames, script):
    executable = shutil.which("plumed")
    assert executable, "PLUMM_TEST_PLUMED requested but no plumed executable found"
    oracle = tmp_path/"oracle"
    oracle.mkdir()
    n = len(frames[0])
    (oracle/"trajectory.xyz").write_text("".join(
        f"{n}\n10 10 10\n"+"".join("C "+" ".join(f"{x:.12f}" for x in p)+"\n" for p in frame) for frame in frames))
    (oracle/"plumed.dat").write_text("UNITS LENGTH=nm ENERGY=kj/mol TIME=ps\n"+script)
    subprocess.run([executable, "driver", "--ixyz", "trajectory.xyz", "--length-units", "nm", "--timestep", "0.001",
                    "--dump-forces", "forces.xyz", "--dump-forces-fmt", "%.12f"],
                   cwd=oracle, check=True, capture_output=True, text=True)
    forces = []
    lines = (oracle/"forces.xyz").read_text().splitlines()
    while lines:
        count = int(lines[0])
        forces.append(np.array([[float(x) for x in line.split()[1:4]] for line in lines[2:2+count]]))
        lines = lines[2+count:]
    return oracle, np.array(forces)


def frame_system(n):
    system = mm.System()
    for _ in range(n):
        system.addParticle(0)  # Massless: positions are prescribed frame by frame.
    return system


def group_state(sim, force):
    s = sim.context.getState(energy=True, forces=True, groups={force.getForceGroup()})
    return (s.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole),
            s.getForces(asNumpy=True).value_in_unit(unit.kilojoule_per_mole/unit.nanometer))


@plumed
@pytest.mark.parametrize("case", ["distance", "torsion"])
@pytest.mark.parametrize("backend", ["host", "device"])
def test_walls_match_plumed(tmp_path, case, backend, platform_name):
    if backend == "device":
        require_native()
    frames, variable, definition = distance_frames() if case == "distance" else torsion_frames()
    upper, lower = ((.6, .3) if case == "distance" else (2.9, -2.9))
    script = (definition +
              f"uwall: UPPER_WALLS ARG={variable.name} AT={upper} KAPPA=150 EXP=2 EPS=1 OFFSET=0.02\n"
              f"lwall: LOWER_WALLS ARG={variable.name} AT={lower} KAPPA=80 EXP=3 EPS=0.5 OFFSET=0.01\n"
              f"PRINT ARG=uwall.bias,uwall.force2,lwall.bias,lwall.force2 STRIDE=1 FILE=COLVAR FMT=%.12f\n")
    oracle, plumed_forces = run_plumed(tmp_path, frames, script)
    expected = read_table(oracle/"COLVAR")[2]
    system = frame_system(len(frames[0]))
    walls = [UpperWall(system, variable, upper, 150, exp=2, eps=1, offset=.02, backend=backend),
             LowerWall(system, variable, lower, 80, exp=3, eps=.5, offset=.01, backend=backend)]
    sim = make_simulation(system, frames[0], platform_name)
    for frame, row, plumed_force in zip(frames, expected, plumed_forces):
        sim.context.setPositions(frame)
        total = np.zeros_like(frame, dtype=float)
        for wall, (bias, _) in zip(walls, [(row[1], row[2]), (row[3], row[4])]):
            energy, forces = group_state(sim, wall.force)
            assert energy == pytest.approx(bias, rel=1e-11, abs=1e-9)
            value = wall.variables[0].normalize(wall.force.getCollectiveVariableValues(sim.context)[0])
            assert wall.energy(value) == pytest.approx(bias, rel=1e-11, abs=1e-9)
            total += forces
        np.testing.assert_allclose(total, plumed_force, atol=1e-7)
    assert np.count_nonzero(expected[:, 1]) and np.count_nonzero(expected[:, 3])  # Both walls were active.


@pytest.mark.parametrize("backend", ["host", "device"])
def test_combined_walls_equal_the_separate_ones(backend, platform_name):
    """combine_walls: one force whose energy and forces are the separate walls' sums, two walls on one CV and a
    third on another, the CV evaluated once each."""
    if backend == "device":
        require_native()
    frames, variable, _ = distance_frames()
    other = Variable(cvpack.Distance(0, 1, name="r2"), .05, 0, 1.5, 301)
    separate_system, combined_system = frame_system(2), frame_system(2)
    separate = [UpperWall(separate_system, variable, .6, 150, exp=2, eps=1, offset=.02, backend=backend),
                LowerWall(separate_system, variable, .3, 80, exp=3, eps=.5, offset=.01, backend=backend),
                UpperWall(separate_system, other, .5, 20, backend=backend)]
    walls = [UpperWall(None, variable, .6, 150, exp=2, eps=1, offset=.02),
             LowerWall(None, variable, .3, 80, exp=3, eps=.5, offset=.01), UpperWall(None, other, .5, 20)]
    assert all(w.force is None for w in walls)
    force = combine_walls(combined_system, walls, backend)
    assert all(w.force is force for w in walls)
    assert combined_system.getNumForces() == 1 and separate_system.getNumForces() == 3
    one, two = make_simulation(separate_system, frames[0], platform_name), make_simulation(combined_system, frames[0], platform_name)
    for frame in frames:
        one.context.setPositions(frame)
        two.context.setPositions(frame)
        energy, forces = 0.0, np.zeros_like(frame, dtype=float)
        for wall in separate:
            e, f = group_state(one, wall.force)
            energy, forces = energy+e, forces+f
        combined_energy, combined_forces = group_state(two, force)
        assert combined_energy == pytest.approx(energy, rel=1e-10, abs=1e-9)
        np.testing.assert_allclose(combined_forces, forces, atol=1e-7)
        values = force.getCollectiveVariableValues(two.context)
        assert len(values) == 2 and values[0] == pytest.approx(values[1])  # r and r2 are the same distance
    with pytest.raises(ValueError):
        combine_walls(frame_system(2), separate[:1], backend)  # already has a force


@plumed
@pytest.mark.parametrize("case,verse", [("distance", "B"), ("distance", "U"), ("torsion", "B")])
def test_moving_restraint_matches_plumed(tmp_path, case, verse):
    frames, variable, definition = distance_frames() if case == "distance" else torsion_frames()
    steps = [2, 8, 12]
    at = [.3, .6, .5] if case == "distance" else [2.6, -2.8, -2.5]
    kappa = [100, 300, 300]
    name = variable.name
    script = (definition +
              f"moving: MOVINGRESTRAINT ARG={name} VERSE={verse} "
              f"STEP0={steps[0]} AT0={at[0]} KAPPA0={kappa[0]} STEP1={steps[1]} AT1={at[1]} KAPPA1={kappa[1]} "
              f"STEP2={steps[2]} AT2={at[2]}\n"
              f"PRINT ARG={name},moving.bias,moving.force2,moving.{name}_cntr,moving.{name}_work,"
              f"moving.{name}_kappa,moving.work STRIDE=1 FILE=COLVAR\n")
    oracle, plumed_forces = run_plumed(tmp_path, frames, script)
    expected_fields, _, expected = read_table(oracle/"COLVAR")
    system = frame_system(len(frames[0]))
    restraint = MovingRestraint(system, variable, steps, at, kappa, verse=[verse], colvar=tmp_path/"COLVAR",
                                report_interval=1)
    sim = make_simulation(system, frames[0])
    stale = 0
    for index, (frame, plumed_force) in enumerate(zip(frames, plumed_forces)):
        sim.context.setPositions(frame)
        energy_step = sim.currentStep
        if index < len(frames)-1:
            restraint.step(sim, 1)
            assert sim.currentStep == energy_step+1
        else:
            restraint.total_work  # The last frame is the step the run stops on: evaluated without integrating.
        # The force applied for that step: the parameters set at its start.
        sim.context.setPositions(frame)
        energy, forces = group_state(sim, restraint.force)
        if energy == 0 and np.any(plumed_force != 0):
            # PLUMED never resets a bias's output forces, so a one-sided (VERSE) restraint that has just
            # switched off keeps applying its last force with zero energy. PLUMM applies none.
            assert verse != "B"
            np.testing.assert_allclose(plumed_force, plumed_forces[index-1], atol=1e-12)
            stale += 1
            continue
        np.testing.assert_allclose(forces, plumed_force, atol=1e-7)
    assert stale == 0 or verse == "U"
    restraint.close()
    fields, _, actual = read_table(tmp_path/"COLVAR")
    assert fields == expected_fields
    # PRINT's default %f format on both sides. On steps where a one-sided restraint is off, PLUMED also leaves
    # _kappa at its last printed value and drops that CV's work from the total; PLUMM reports the current
    # constant and the full total.
    active = expected[:, 2] != 0 if verse != "B" else np.ones(len(expected), bool)
    np.testing.assert_allclose(actual[active], expected[active], atol=1.5e-6, rtol=0)
    consistent = [i for i, f in enumerate(fields) if not f.endswith("_kappa") and f != "moving.work"]
    np.testing.assert_allclose(actual[:, consistent], expected[:, consistent], atol=1.5e-6, rtol=0)
    assert abs(actual[-1, -1]) > 1e-3  # Nonzero work.


def test_moving_restraint_schedule_and_chunked_stepping():
    """Outside the schedule the restraint integrates in chunks; inside, every step is evaluated."""
    frames, variable, _ = distance_frames()
    system = frame_system(2)
    restraint = MovingRestraint(system, variable, [10, 20], [.3, .5], [100, 200])
    aa, kk = restraint.schedule(15)
    assert aa[0] == pytest.approx(.4) and kk[0] == pytest.approx(150)
    assert restraint.schedule(0)[0][0] == .3 and restraint.schedule(99)[1][0] == 200
    sim = make_simulation(system, frames[3])
    calls = []
    original = sim.step
    sim.step = lambda n: (calls.append(n), original(n))
    restraint.step(sim, 40)
    assert calls == [10]+[1]*11+[19]
    assert sim.context.getParameter("moving_at0") == pytest.approx(.5)


@pytest.mark.parametrize("backend", ["host", "device"])
def test_combined_walls_on_cvs_that_share_a_name(backend):
    """Two different distances named alike (as cvpack's default names are) are two CVs of the combined force."""
    if backend == "device":
        require_native()
    a = Variable(cvpack.Distance(0, 1, name="d"), .05, 0, 1.5, 301)
    b = Variable(cvpack.Distance(1, 2, name="d"), .05, 0, 1.5, 301)
    system = frame_system(3)
    force = combine_walls(system, [UpperWall(None, a, .2, 100), UpperWall(None, b, .2, 100)], backend)
    sim = make_simulation(system, np.array([[0, 0, 0], [.5, 0, 0], [.5, .3, 0]]))
    np.testing.assert_allclose(force.getCollectiveVariableValues(sim.context), [.5, .3], rtol=1e-12)
    energy, _ = group_state(sim, force)
    assert energy == pytest.approx(100*(.3**2+.1**2), rel=1e-10)  # PLUMED: kappa*(s-at)^2


def test_moving_restraint_includes_the_last_step(tmp_path):
    """The step a run stops on counts: the work and COLVAR of step(100) equal those of 100 single steps, and a
    following step() does not evaluate that step again."""
    def run(chunks, name):
        system = frame_system(2)
        for i in range(2):
            system.setParticleMass(i, 1.0)
        bond = mm.HarmonicBondForce()
        bond.addBond(0, 1, 0.3, 50.0)
        system.addForce(bond)
        _, variable, _ = distance_frames()
        restraint = MovingRestraint(system, variable, [0, 100], [.3, .6], [500, 500], colvar=tmp_path/name,
                                    report_interval=10)
        sim = make_simulation(system, np.array([[0, 0, 0], [.3, 0, 0]]))
        works = []
        for n in chunks:
            restraint.step(sim, n)
            works.append(restraint.total_work)
        restraint.close()
        return works, read_table(tmp_path/name)[2]
    whole, colvar = run([100], "whole")
    pieces, colvar_pieces = run([1]*100, "pieces")
    split, colvar_split = run([37, 63, 5], "split")
    assert len(colvar) == 11 and colvar[-1, 0] == pytest.approx(0.1)  # steps 0, 10, ..., 100
    assert whole[-1] == pytest.approx(pieces[-1], rel=1e-12) and abs(whole[-1]) > 1
    np.testing.assert_array_equal(colvar_pieces, colvar)
    assert split[1] == pytest.approx(whole[-1], rel=1e-12) and split[2] == split[1]  # no work after the schedule
    np.testing.assert_array_equal(colvar_split[:11], colvar)


def test_moving_restraint_validation():
    _, variable, _ = distance_frames()
    with pytest.raises(ValueError, match="nondecreasing"):
        MovingRestraint(frame_system(2), variable, [5, 2], [.3, .5], [1, 1])
    with pytest.raises(ValueError, match="verse"):
        MovingRestraint(frame_system(2), variable, [0], [.3], [1], verse=["X"])
    with pytest.raises(ValueError, match="exp >= 1"):
        UpperWall(frame_system(2), variable, .5, 10, exp=.5)
