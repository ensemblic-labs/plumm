"""OPESExpanded (PLUMED OPES_EXPANDED with ECV_MULTITHERMAL)."""

import math
import os
from pathlib import Path
import shutil
import subprocess

import numpy as np
import openmm as mm
from openmm import app, unit
import pytest

from plumm import OPES, BiasStack, MultiThermal, OPESExpanded, OPESExplore, UpperWall, Variable
from plumm._restore import has_barostat, is_barostat
from plumm.expanded import _check_box_safety, _estimate_steps, _stays_outside
from plumm.io import read_table
from conftest import make_simulation, require_native

ORACLE = Path(__file__).parent/"oracles"/"plumed_energy_driver.c"


def chain(mass=12.0):
    """Four particles with bonds and an angle, and a CMMotionRemover (no energy)."""
    system = mm.System()
    for _ in range(4):
        system.addParticle(mass)
    bond = mm.HarmonicBondForce()
    for i in range(3):
        bond.addBond(i, i+1, 0.15, 2000)
    system.addForce(bond)
    angle = mm.HarmonicAngleForce()
    angle.addAngle(0, 1, 2, 2.0, 100)
    system.addForce(angle)
    system.addForce(mm.CMMotionRemover())
    return system


POSITIONS = [[0, 0, 0], [0.15, 0, 0], [0.15, 0.15, 0], [0.3, 0.15, 0.05]]


@pytest.fixture(params=["host", "device"])
def backend(request):
    if request.param == "device":
        require_native()
    return request.param


def test_energy_and_forces_are_scaled(tmp_path, backend, platform_name):
    system = chain()
    reference = mm.XmlSerializer.deserialize(mm.XmlSerializer.serialize(system))
    bias = OPESExpanded(system, MultiThermal(temp_max=600, temp_steps=4), pace=10, observation_steps=5,
                        output_dir=tmp_path, backend=backend)
    assert [f.getName() for f in system.getForces()] == ["CMMotionRemover", "PLUMM opesX (OPES_EXPANDED)"]
    sim = make_simulation(system, POSITIONS, platform_name=platform_name, langevin=True)
    bias.step(sim, 400)
    assert len(bias.delta_f_values) == 4 and bias.counter > 1
    state = sim.context.getState(getForces=True, getEnergy=True, getPositions=True)
    context = mm.Context(reference, mm.VerletIntegrator(1), mm.Platform.getPlatformByName("Reference"))
    context.setPositions(state.getPositions())
    plain = context.getState(getForces=True, getEnergy=True)
    energy = plain.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
    rel = 1e-12 if platform_name == "Reference" else 1e-7  # CUDA against the Reference platform
    assert bias._energy(sim.context) == pytest.approx(energy, rel=rel)
    assert state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole) == pytest.approx(
        energy+bias.bias(energy), rel=rel)
    slope = (bias.bias(energy+1e-4)-bias.bias(energy-1e-4))/2e-4
    np.testing.assert_allclose(state.getForces(asNumpy=True)._value, (1+slope)*plain.getForces(asNumpy=True)._value,
                               atol=1e-6 if platform_name == "Reference" else 1e-4)


def test_wraps_more_than_32_forces(backend):
    """The wrapped forces are collective variables of one force (host) or clones in one inner Context (device),
    not force groups: a System of many energy terms is scaled whole."""
    system = chain()
    for k in range(40):
        extra = mm.CustomExternalForce(f"{0.1*(k+1)!r}*x^2")
        extra.addParticle(k % 4, [])
        system.addForce(extra)
    reference = mm.XmlSerializer.deserialize(mm.XmlSerializer.serialize(system))
    bias = OPESExpanded(system, MultiThermal(temp_max=600, temp_steps=4), pace=10, backend=backend)
    sim = make_simulation(system, POSITIONS)
    context = mm.Context(reference, mm.VerletIntegrator(1), mm.Platform.getPlatformByName("Reference"))
    context.setPositions(POSITIONS)
    energy = context.getState(getEnergy=True).getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
    assert bias._energy(sim.context) == pytest.approx(energy, rel=1e-12)


def test_constraint_angles_stay_for_ccma(backend):
    """With constraints CCMA takes (a bond whose atoms both have other constraints), a zero-strength copy of the
    angle terms stays in the System for its coupling matrix; with SHAKE-able constraints only, nothing is added."""
    system = chain()
    for i in range(3):
        system.addConstraint(i, i+1, 0.15)
    OPESExpanded(system, MultiThermal(temp_max=500), pace=5, backend=backend)
    names = [f.getName() for f in system.getForces()]
    assert names == ["CMMotionRemover", "PLUMM opesX (OPES_EXPANDED)", "PLUMM opesX (constraint angles)"]
    copy = system.getForce(2)
    assert copy.getNumAngles() == 1 and copy.getAngleParameters(0) == [0, 1, 2, 2.0*unit.radian, 0.0*unit.kilojoule_per_mole/unit.radian**2]
    shake = chain()
    shake.addConstraint(0, 1, 0.15)
    shake.addConstraint(2, 3, 0.15)
    OPESExpanded(shake, MultiThermal(temp_max=500), pace=5, backend=backend)
    assert [f.getName() for f in shake.getForces()] == ["CMMotionRemover", "PLUMM opesX (OPES_EXPANDED)"]


def test_plumm_forces_stay_outside(tmp_path):
    from plumm import UpperWall
    import cvpack
    system = chain()
    wall = UpperWall(system, Variable(cvpack.Distance(0, 3, name="d"), None, 0, 2, 100), at=1.0, kappa=10)
    OPESExpanded(system, MultiThermal(temp_max=500), pace=5)
    names = [f.getName() for f in system.getForces()]
    assert "PLUMM upper wall" in names and "PLUMM opesX (OPES_EXPANDED)" in names and len(names) == 3


class PluginBarostat:
    """Stands for a plugin's barostat (cuPotential's nv.MonteCarloBarostat): no OpenMM class, but it sets a pressure."""

    def getName(self):
        return "NvMonteCarloBarostat"

    def getDefaultPressure(self):
        return 1.0


class CellGridForce:
    """Stands for cuPotential's NonbondedForce: a box safety factor of 0 means "chosen from the Context's System"."""

    def __init__(self, factor):
        self.factor = factor

    def getName(self):
        return "NonbondedForce"

    def getBoxSafetyFactor(self):
        return self.factor


def test_every_barostat_stays_outside():
    # A plugin's barostat inside the expanded bias's energy evaluation would never move the box: the run would keep
    # its starting volume to the last digit.
    assert is_barostat(PluginBarostat()) and _stays_outside(PluginBarostat())
    for force in (mm.MonteCarloBarostat(1, 300), mm.MonteCarloAnisotropicBarostat(mm.Vec3(1, 1, 1), 300),
                  mm.MonteCarloMembraneBarostat(1, 0, 300, mm.MonteCarloMembraneBarostat.XYIsotropic,
                                                mm.MonteCarloMembraneBarostat.ZFree),
                  mm.MonteCarloFlexibleBarostat(1, 300)):
        assert is_barostat(force) and _stays_outside(force)
    assert _stays_outside(mm.CMMotionRemover()) and not is_barostat(mm.CMMotionRemover())
    assert not _stays_outside(mm.HarmonicBondForce()) and not _stays_outside(CellGridForce(0))
    system = chain()
    system.addForce(mm.MonteCarloBarostat(1, 300))
    assert has_barostat(system)
    OPESExpanded(system, MultiThermal(temp_max=500), pace=5)
    assert [f.getName() for f in system.getForces()] == ["CMMotionRemover", "MonteCarloBarostat",
                                                         "PLUMM opesX (OPES_EXPANDED)"]


def test_automatic_cell_grid_is_refused_under_a_barostat():
    _check_box_safety([CellGridForce(0), mm.HarmonicBondForce()], barostat=False)  # fixed box: automatic is right
    _check_box_safety([CellGridForce(1.15)], barostat=True)
    with pytest.raises(ValueError, match="explicit box safety factor"):
        _check_box_safety([mm.HarmonicBondForce(), CellGridForce(0)], barostat=True)


def test_estimated_steps_match_hand_calculation():
    # A Gaussian energy with standard deviation s: reweighting by delta gives Neff/N = exp(-(delta s)^2),
    # which halves at delta = sqrt(log 2)/s on each side.
    rng = np.random.default_rng(1)
    energies = rng.normal(0, 20, 200_000)
    beta = 1/2.494
    right = 1/(2*2.494)-beta  # beta_max - beta for twice the temperature
    expected = math.ceil(abs(right)/(math.sqrt(math.log(2))/20*2))
    assert abs(_estimate_steps(0.0, right, energies)-expected) <= 1


def run(out, chunks, checkpoint_after=None, stacked=False, backend="host"):
    def build():
        system = chain()
        bias = OPESExpanded(system, MultiThermal(temp_max=600), pace=4, observation_steps=10, print_stride=3,
                            report_interval=6, output_dir=out/"expanded", backend=backend)
        if stacked:
            import cvpack
            explore = OPESExplore(system, [Variable(cvpack.Distance(0, 3, name="d"), 0.04, 0, 1.5, 301)],
                                  barrier=10, pace=5, output_dir=out/"explore", backend=backend)
            bias = BiasStack([bias, explore])
        return bias, make_simulation(system, POSITIONS)
    bias, sim = build()
    for i, n in enumerate(chunks):
        bias.step(sim, n)
        if checkpoint_after == i:
            bias.save_checkpoint(sim, out/"restart.zip")
            bias.close()
            bias, sim = build()
            bias.load_checkpoint(sim, out/"restart.zip")
    bias.close()
    return sim.context.getState(getPositions=True).getPositions(asNumpy=True)._value


@pytest.mark.parametrize("stacked", [False, True])
@pytest.mark.parametrize("split", [12, 57])  # Before and after initialization.
def test_chunking_and_checkpoints_are_exact(tmp_path, stacked, split, backend):
    one = run(tmp_path/"one", [120], stacked=stacked, backend=backend)
    chunks = run(tmp_path/"chunks", [1, 0, 30, 5, 84], stacked=stacked, backend=backend)
    restored = run(tmp_path/"restored", [split, 120-split], checkpoint_after=0, stacked=stacked, backend=backend)
    for other, name in ((chunks, "chunks"), (restored, "restored")):
        np.testing.assert_array_equal(other, one)
        for directory in sorted(p.name for p in (tmp_path/"one").iterdir() if p.is_dir()):
            for file in sorted(p.name for p in (tmp_path/"one"/directory).iterdir()):
                assert (tmp_path/name/directory/file).read_bytes() == (tmp_path/"one"/directory/file).read_bytes(), \
                    (directory, file)


def charged_box():
    """Twenty charged particles in a periodic box with PME, bonded in pairs, and their positions."""
    rng = np.random.default_rng(4)
    system = mm.System()
    system.setDefaultPeriodicBoxVectors(*(mm.Vec3(*row) for row in np.eye(3)*2.0))
    nonbonded = mm.NonbondedForce()
    nonbonded.setNonbondedMethod(mm.NonbondedForce.PME)
    nonbonded.setCutoffDistance(0.8)
    bonds = mm.HarmonicBondForce()
    for i in range(20):
        system.addParticle(14.0)
        nonbonded.addParticle(0.5 if i % 2 else -0.5, 0.3, 0.5)
    for i in range(0, 20, 2):
        bonds.addBond(i, i+1, 0.25, 1000)
        nonbonded.addException(i, i+1, 0, 1, 0)
    system.addForce(nonbonded)
    system.addForce(bonds)
    positions = rng.uniform(0, 2, (20, 3))
    positions[1::2] = positions[0::2]+[0.25, 0, 0]
    return system, positions


def test_device_matches_host_with_pme(platform_name):
    """Same positions and DeltaF: the same energy and forces, also after steps (charges must survive the copy of
    positions into the inner Context)."""
    require_native()
    results = {}
    for backend in ("host", "device"):
        system, positions = charged_box()
        bias = OPESExpanded(system, MultiThermal(temp_max=500, temp_steps=3), pace=5, observation_steps=3,
                            backend=backend)
        sim = make_simulation(system, positions, platform_name=platform_name)
        bias.step(sim, 0)
        results[backend] = (bias, sim)
    host, hsim = results["host"]
    device, dsim = results["device"]
    for _ in range(3):
        host.step(hsim, 20)
        device.step(dsim, 0)
        device._der, device.delta_f_values = list(host._der), list(host.delta_f_values)
        state = hsim.context.getState(getPositions=True)
        dsim.context.setPositions(state.getPositions())
        device._update_context(dsim.context)
        a = hsim.context.getState(getForces=True, getEnergy=True)
        b = dsim.context.getState(getForces=True, getEnergy=True)
        assert b.getPotentialEnergy()._value == pytest.approx(a.getPotentialEnergy()._value, rel=1e-9, abs=1e-6)
        np.testing.assert_allclose(b.getForces(asNumpy=True)._value, a.getForces(asNumpy=True)._value,
                                   rtol=1e-6, atol=1e-4)
        assert device._energy(dsim.context) == pytest.approx(host._energy(hsim.context), rel=1e-9, abs=1e-6)


def test_device_energy_through_atom_reordering(platform_name):
    """The inner Context takes no integration steps, so the kernel reorders its atoms (as integrators do): after
    hundreds of steps of dynamics, U is still the System's energy at the current positions."""
    require_native()
    system, positions = charged_box()
    bias = OPESExpanded(system, MultiThermal(temp_max=500, temp_steps=3), pace=5, observation_steps=3,
                        backend="device")
    sim = make_simulation(system, positions, platform_name=platform_name, dt=0.002, langevin=True)
    reference, _ = charged_box()
    context = mm.Context(reference, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("Reference"))
    for _ in range(3):
        bias.step(sim, 400)  # OpenMM reorders at most every 250 steps
        state = sim.context.getState(getPositions=True, enforcePeriodicBox=False)
        context.setPositions(state.getPositions())
        expected = context.getState(getEnergy=True).getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
        assert bias._energy(sim.context) == pytest.approx(expected, rel=1e-5, abs=1e-3)


def overlapped_run(tmp_path, monkeypatch, overlap):
    """A wall, OPES on a distance and OPESExpanded on PME on CUDA (mixed precision, as production; deterministic
    forces, without which PME differs between identical runs), with the CV forces' kernels on their own queue
    (PLUMM_OVERLAP=1) or in order with the rest (0)."""
    import cvpack
    monkeypatch.setenv("PLUMM_OVERLAP", overlap)
    system, positions = charged_box()
    UpperWall(system, Variable(cvpack.Distance(4, 6, pbc=True), None, 0.0, 1.5, 151), 0.9, 500.0, label="wall",
              backend="device")
    opes = OPES(system, [Variable(cvpack.Distance(0, 2, pbc=True), 0.05, 0.0, 1.5, 151)], temperature=300,
                barrier=10, pace=7, output_dir=tmp_path/overlap/"opes", backend="device")
    expanded = OPESExpanded(system, MultiThermal(temp_max=500, temp_steps=3), pace=5, observation_steps=3,
                            output_dir=tmp_path/overlap/"expanded", backend="device")
    integrator = mm.LangevinMiddleIntegrator(300, 1, 0.002)
    integrator.setRandomNumberSeed(123)
    sim = app.Simulation(app.Topology(), system, integrator, mm.Platform.getPlatformByName("CUDA"),
                         {"Precision": "mixed", "DeterministicForces": "true"})
    sim.context.setPositions(positions)
    sim.context.setVelocitiesToTemperature(300*unit.kelvin, 5)
    BiasStack([opes, expanded]).step(sim, 300)
    forces = sim.context.getState(getForces=True).getForces(asNumpy=True)._value
    energy = sim.context.getState(getEnergy=True).getPotentialEnergy()._value
    return sim.context.getState(getPositions=True).getPositions(asNumpy=True)._value, forces, energy, (opes.kernel_count, opes.rct)


@pytest.mark.skipif(os.getenv("PLUMM_TEST_CUDA") != "1", reason="Set PLUMM_TEST_CUDA=1: the queue is a device feature")
def test_overlapping_queue_changes_nothing(tmp_path, monkeypatch):
    """The CV forces' own queue changes when their kernels run, not what they compute: forces add up in fixed
    point, so trajectories, forces and energies are identical bit for bit."""
    require_native()
    first = overlapped_run(tmp_path, monkeypatch, "0")
    second = overlapped_run(tmp_path, monkeypatch, "1")
    assert first[3] == second[3] and first[3][0] > 1
    np.testing.assert_array_equal(second[0], first[0])
    np.testing.assert_array_equal(second[1], first[1])
    assert second[2] == first[2]


def plumed_driver(tmp_path):
    """Compile the energy-sequence oracle against the PLUMED that `plumed` belongs to."""
    executable = shutil.which("plumed")
    assert executable, "PLUMM_TEST_PLUMED requested but no plumed executable found"
    prefix = Path(executable).resolve().parent.parent
    configuration = subprocess.run([executable, "config", "makefile_conf"], capture_output=True, text=True).stdout
    flags = []
    for line in configuration.splitlines():
        if line.startswith("DYNAMIC_LIBS="):
            flags = [w for w in line.split("=", 1)[1].split() if w.startswith("-L")]
    mpi = subprocess.run([executable, "config", "has", "mpi"], capture_output=True).returncode == 0
    binary = tmp_path/"plumed_energy_driver"
    subprocess.run(["gcc", "-O2", "-o", str(binary), str(ORACLE), f"-I{prefix}/include/plumed/wrapper",
                    f"-L{prefix}/lib", "-Wl,--no-as-needed", "-lplumed", *flags, *(["-lmpich"] if mpi else []),
                    f"-Wl,-rpath,{prefix}/lib"], check=True)
    return binary


# PLUMED 2.10's molar Boltzmann constant (Tools.h): match kT explicitly so this compares the algorithm.
SCALE = 0.0083144621/unit.MOLAR_GAS_CONSTANT_R.value_in_unit(unit.kilojoule_per_mole/unit.kelvin)
CASES = {
    "auto": ("TEMP_MAX=600", dict(temp_max=600*SCALE), dict(pace=2, observation_steps=20, print_stride=1)),
    "steps-linear": ("TEMP_MIN=250 TEMP_MAX=500 TEMP_STEPS=7 NO_GEOM_SPACING",
                     dict(temp_min=250*SCALE, temp_max=500*SCALE, temp_steps=7, geometric=False),
                     dict(pace=3, observation_steps=7, print_stride=2)),
    "set-all": ("TEMP_SET_ALL=280,300,330,400", dict(temperatures=[t*SCALE for t in (280, 300, 330, 400)]),
                dict(pace=2, observation_steps=4, print_stride=5)),
    "one-observation": ("TEMP_MAX=450 TEMP_STEPS=3", dict(temp_max=450*SCALE, temp_steps=3),
                        dict(pace=1, observation_steps=1, print_stride=4)),
}


@pytest.mark.plumed
@pytest.mark.skipif(os.getenv("PLUMM_TEST_PLUMED") != "1", reason="Set PLUMM_TEST_PLUMED=1 for external oracle")
@pytest.mark.parametrize("case", list(CASES))
def test_matches_plumed_opes_expanded(tmp_path, case):
    binary = plumed_driver(tmp_path)
    plumed_ecv, ecv, options = CASES[case]
    t = np.arange(400)
    energies = -1000+60*np.sin(0.37*t)+25*np.cos(1.3*t)+0.05*t
    oracle = tmp_path/"oracle"
    oracle.mkdir()
    (oracle/"energies").write_text("".join(f"{float(e)!r}\n" for e in energies))
    (oracle/"plumed.dat").write_text(
        f"ene: ENERGY\necv: ECV_MULTITHERMAL ARG=ene TEMP=300 {plumed_ecv}\n"
        f"opesX: OPES_EXPANDED ARG=ecv.* PACE={options['pace']} OBSERVATION_STEPS={options['observation_steps']} "
        f"PRINT_STRIDE={options['print_stride']} FILE=DELTAFS\n"
        "PRINT ARG=ene,opesX.bias FILE=COLVAR STRIDE=1 FMT=%.12f\n")
    with open(oracle/"energies") as stream:
        subprocess.run([str(binary), "plumed.dat", "0.002"], cwd=oracle, stdin=stream, check=True,
                       capture_output=True)
    system = mm.System()
    system.addParticle(1.0)
    system.addForce(mm.CustomExternalForce("0"))
    bias = OPESExpanded(system, MultiThermal(**ecv), temperature=300*SCALE, output_dir=tmp_path/"plumm",
                        max_temperatures=200, **options)
    sim = make_simulation(system, [[0, 0, 0]])
    bias._open_outputs()
    biases = []
    for step, energy in enumerate(energies):
        biases.append(bias.bias(energy))
        bias._update(sim, step, float(energy), biases[-1], step*0.002)
    bias.close()
    fields, constants, rows = read_table(tmp_path/"plumm"/"DELTAFS")
    oracle_fields, oracle_constants, oracle_rows = read_table(oracle/"DELTAFS")
    assert fields == oracle_fields and constants == oracle_constants
    assert len(fields) > 4 or case != "auto"  # The estimate gives several temperatures.
    np.testing.assert_allclose(rows, oracle_rows, rtol=1e-12, atol=1e-11)
    _, _, colvar = read_table(oracle/"COLVAR")
    np.testing.assert_allclose(biases, colvar[:, 2], atol=2e-12, rtol=0)
