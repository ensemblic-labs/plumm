"""plumm.RMSD: PLUMED's RMSD (separate alignment and displacement weights) as an OpenMM CV."""

import os
import shutil
import subprocess

import cvpack
import numpy as np
import openmm as mm
from openmm import app, unit
import pytest

from plumm import Metadynamics, RMSD, Variable
from plumm.io import read_table
from plumm.rmsd import _PlumedRMSDKernel
from conftest import require_native

N = 12
BOX = 2.5


def structures(seed=1, frames=6, spread=0.06):
    """A reference and noisy, rotated and translated copies of it (nm)."""
    rng = np.random.default_rng(seed)
    reference = np.cumsum(rng.normal(scale=0.12, size=(N, 3)), axis=0)
    out = []
    for _ in range(frames):
        rotation = np.linalg.qr(rng.normal(size=(3, 3)))[0]
        rotation *= np.sign(np.linalg.det(rotation))
        out.append(reference @ rotation.T+rng.normal(scale=spread, size=(N, 3))+rng.uniform(0, BOX, 3))
    return reference, out


def weights(seed=2):
    rng = np.random.default_rng(seed)
    align, displace = rng.uniform(0.2, 1.5, N), rng.uniform(0.2, 1.5, N)
    align[[1, 7]] = 0
    displace[[0, 4, 9]] = 0
    return align, displace


def split(x):
    """The molecule centred on a box corner, every atom wrapped into the box: split across all faces."""
    x = x-x.mean(axis=0)
    return x-np.floor(x/BOX)*BOX


def periodic_system(mass=1.0):
    """N particles in a periodic System (a chargeless periodic NonbondedForce makes it so)."""
    system = mm.System()
    nonbonded = mm.NonbondedForce()
    for _ in range(N):
        system.addParticle(mass)
        nonbonded.addParticle(0, 0.1, 0)
    nonbonded.setNonbondedMethod(mm.NonbondedForce.CutoffPeriodic)
    nonbonded.setCutoffDistance(1.0)
    system.addForce(nonbonded)
    system.setDefaultPeriodicBoxVectors(*(mm.Vec3(*row) for row in np.eye(3)*BOX))
    return system


@pytest.fixture(params=["python", "native"])
def implementation(request, monkeypatch):
    """plumm.RMSD evaluated in Python (PythonForce) or by the compiled CVBiasForce."""
    if request.param == "native":
        require_native()
    monkeypatch.setattr(RMSD, "_use_native", request.param == "native")
    return request.param


def context(cv, positions, periodic=True, platform="Reference"):
    system = periodic_system()
    if not periodic:
        system = mm.System()
        for _ in range(N):
            system.addParticle(1.0)
    cv.addToSystem(system)
    properties = {"Precision": "double"} if platform == "CUDA" else {}
    c = mm.Context(system, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName(platform), properties)
    c.setPositions(positions)
    return c


def value_and_forces(cv, c):
    state = c.getState(getForces=True, groups={cv.getForceGroup()})
    return cv.getValue(c).value_in_unit(cv.getUnit()), state.getForces(asNumpy=True).value_in_unit(
        unit.kilojoule_per_mole/unit.nanometer)


def test_uniform_weights_match_cvpack(implementation, platform_name):
    reference, frames = structures()
    for x in frames:
        ours = RMSD(reference, range(N), type="optimal", pbc=False)
        theirs = cvpack.RMSD(reference, range(N), N)
        v1, f1 = value_and_forces(ours, context(ours, x, periodic=False, platform=platform_name))
        v2, f2 = value_and_forces(theirs, context(theirs, x, periodic=False))
        assert v1 == pytest.approx(v2, rel=1e-9)
        np.testing.assert_allclose(f1, f2, atol=1e-9)


@pytest.mark.parametrize("type", ["optimal", "simple"])
@pytest.mark.parametrize("squared", [False, True])
def test_forces_are_minus_the_gradient(type, squared, implementation, platform_name):
    reference, frames = structures()
    align, displace = weights()
    kernel = _PlumedRMSDKernel(reference, align, displace, type == "optimal", squared, False)
    assert not kernel.equal
    for x in frames[:3]:
        cv = RMSD(reference, range(N), align, displace, type=type, squared=squared, pbc=False)
        value, forces = value_and_forces(cv, context(cv, x, periodic=False, platform=platform_name))
        assert value == pytest.approx(kernel.evaluate(x)[0], rel=1e-11)
        numeric = np.zeros_like(x)
        for i in range(N):
            for k in range(3):
                step = np.zeros_like(x)
                step[i, k] = 1e-6
                numeric[i, k] = (kernel.evaluate(x+step)[0]-kernel.evaluate(x-step)[0])/2e-6
        np.testing.assert_allclose(-forces, numeric, atol=1e-8)


def test_atoms_are_made_whole_in_order(implementation, platform_name):
    reference, frames = structures()
    def make():
        return RMSD(reference, range(N), *weights(), type="optimal")
    whole = frames[0]
    wrapped = split(whole)
    assert np.ptp(wrapped, axis=0).max() > BOX/2  # Split across the box.
    cv1, cv2 = make(), make()
    v1, f1 = value_and_forces(cv1, context(cv1, whole, platform=platform_name))
    v2, f2 = value_and_forces(cv2, context(cv2, wrapped, platform=platform_name))
    assert v1 == pytest.approx(v2, rel=1e-10)
    np.testing.assert_allclose(f1, f2, atol=1e-9)
    with pytest.raises(ValueError, match="periodic"):
        context(make(), whole, periodic=False)
    system = mm.System()
    for _ in range(N):
        system.addParticle(1.0)
    with pytest.raises(ValueError, match="periodic"):
        Metadynamics(system, [Variable(make(), 0.02, 0.0, 1.0)])


def test_reference_rows_and_validation():
    reference, frames = structures()
    full = np.zeros((20, 3))
    atoms = [3, 11, 5, 17, 0, 8, 2, 14, 6, 19, 9, 12]
    full[atoms] = reference
    a = RMSD(full, atoms, type="simple", pbc=False)
    b = RMSD(reference, atoms, type="simple", pbc=False)
    assert a._args["referencePositions"] == b._args["referencePositions"]
    with pytest.raises(ValueError, match="type"):
        RMSD(reference, range(N), type="OPTIMAL")
    with pytest.raises(ValueError, match="distinct"):
        RMSD(reference, [0]*N, type="optimal")
    with pytest.raises(ValueError, match="align"):
        RMSD(reference, range(N), -np.ones(N), type="optimal")


def test_from_pdb(tmp_path):
    reference, _ = structures()
    align, displace = weights()
    atoms = [100005+k for k in range(N)]  # Serials above 99999 are hybrid-36.
    lines = ["REMARK ignored", "CRYST1   25.000   25.000   25.000  90.00  90.00  90.00 P 1"]
    for k, (i, p) in enumerate(zip(atoms, reference*10)):
        serial = np.base_repr(i+1-10**5+10*36**4, 36)
        lines.append(f"ATOM  {serial:>5s}  CA  ALA A{k+1:4d}    {p[0]:8.3f}{p[1]:8.3f}{p[2]:8.3f}"
                     f"{align[k]:6.2f}{displace[k]:6.2f}")
    lines += ["END", "ATOM  99999  CA  ALA A   1       0.000   0.000   0.000  1.00  1.00"]
    (tmp_path/"ref.pdb").write_text("\n".join(lines)+"\n")
    cv = RMSD.from_pdb(tmp_path/"ref.pdb", type="optimal", pbc=False)
    assert cv._args["atoms"] == atoms
    np.testing.assert_allclose(cv._args["referencePositions"], np.round(reference*10, 3)/10)
    np.testing.assert_allclose(cv._args["align"], np.round(align, 2))


@pytest.mark.parametrize("backend", ["host", "device"])
def test_serializes_and_drives_a_bias(tmp_path, implementation, platform_name, backend):
    if backend == "device":
        require_native()
    reference, frames = structures()
    cv = RMSD(reference, range(N), *weights(), type="optimal", name="r")
    clone = mm.XmlSerializer.deserialize(mm.XmlSerializer.serialize(cv))
    x = frames[0]
    assert clone.usesPeriodicBoundaryConditions()
    system = periodic_system(mass=0.0)  # Massless: the configuration stays put.
    variable = Variable(cv, 0.02, 0.0, 1.0)
    with Metadynamics(system, [variable], height=1.0, pace=1, report_interval=1, output_dir=tmp_path,
                      backend=backend) as bias:
        sim = app.Simulation(app.Topology(), system, mm.VerletIntegrator(0.001),
                             mm.Platform.getPlatformByName(platform_name))
        sim.context.setPositions(x)
        bias.step(sim, 3)
    _, _, hills = read_table(tmp_path/"HILLS")
    expected = _PlumedRMSDKernel(reference, *weights(), True, False, True).evaluate(x, np.eye(3)*BOX)[0]
    np.testing.assert_allclose(hills[:, 1], expected, rtol=1e-6)


@pytest.mark.plumed
@pytest.mark.skipif(os.getenv("PLUMM_TEST_PLUMED") != "1", reason="Set PLUMM_TEST_PLUMED=1 for external oracle")
@pytest.mark.parametrize("type", ["optimal", "simple"])
@pytest.mark.parametrize("squared", [False, True])
@pytest.mark.parametrize("weighting", ["uniform", "separate"])
def test_matches_plumed_rmsd(tmp_path, type, squared, weighting, implementation, platform_name):
    executable = shutil.which("plumed")
    assert executable, "PLUMM_TEST_PLUMED requested but no plumed executable found"
    reference, frames = structures(frames=8)
    align, displace = weights() if weighting == "separate" else (np.ones(N), np.ones(N))
    # PLUMED reads the reference from a PDB (Å, 3 decimals): use the rounded reference on both sides.
    reference = np.round(reference*10, 3)/10
    lines = [f"ATOM  {i+1:5d}  CA  ALA A{i+1:4d}    {p[0]:8.3f}{p[1]:8.3f}{p[2]:8.3f}{align[i]:6.2f}{displace[i]:6.2f}"
             for i, p in enumerate(reference*10)]
    (tmp_path/"ref.pdb").write_text("\n".join(lines)+"\nEND\n")
    align, displace = np.round(align, 2), np.round(displace, 2)
    # Half the frames split across the box, which both rebuild from the atom order.
    frames = [split(x) if k % 2 else x for k, x in enumerate(frames)]
    with open(tmp_path/"trajectory.xyz", "w") as f:
        for x in frames:
            f.write(f"{N}\n{BOX} {BOX} {BOX}\n"+"".join(f"X {p[0]:.12f} {p[1]:.12f} {p[2]:.12f}\n" for p in x))
    (tmp_path/"plumed.dat").write_text(
        f"r: RMSD REFERENCE=ref.pdb TYPE={type.upper()}{' SQUARED' if squared else ''}\n"
        "RESTRAINT ARG=r AT=0 KAPPA=0 SLOPE=1\n"
        "PRINT ARG=r FILE=COLVAR FMT=%.12f\n")
    subprocess.run([executable, "driver", "--ixyz", "trajectory.xyz", "--length-units", "nm",
                    "--dump-forces", "forces", "--dump-forces-fmt", "%.12f"],
                   cwd=tmp_path, check=True, capture_output=True, text=True)
    values = np.loadtxt(tmp_path/"COLVAR", comments="#")[:, 1]
    blocks = (tmp_path/"forces").read_text().split("\n")
    plumed_forces = []
    for k in range(len(frames)):
        rows = blocks[k*(N+2)+2:(k+1)*(N+2)]
        plumed_forces.append(np.array([[float(v) for v in row.split()[1:]] for row in rows]))
    for x, value, forces in zip(frames, values, plumed_forces):
        cv = RMSD.from_pdb(tmp_path/"ref.pdb", type=type, squared=squared)  # A System owns its forces.
        v, f = value_and_forces(cv, context(cv, x, platform=platform_name))
        assert v == pytest.approx(value, abs=2e-11, rel=1e-9)
        np.testing.assert_allclose(f, forces, atol=2e-9, rtol=1e-7)
