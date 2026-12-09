"""Models with known answers: the methods of a OneOPES run on systems whose free energies are one-dimensional
integrals, so a wrong bias, exchange or restart shows as a wrong number within seconds.

- A harmonic cluster (zero-length springs): Z(beta) ~ beta^(-n/2), so the free energies of a multithermal ladder
  and the mean energy of the ensemble it samples are closed forms.
- Harmonic wells along a distance: the acceptance of an exchange between two of them is a two-dimensional
  integral, and exchanges must leave each replica's own Boltzmann distribution alone.
- A chain of three particles, a tilted double well along its first bond and a spring along its second: the two
  bond lengths are independent, each with the density r^2 exp(-U(r)/kT), with or without a barostat (the
  molecule is then one of an ideal gas). On it runs a OneOPES ladder in miniature (OPES on the first bond in every replica,
  an auxiliary OPESExplore and a multithermal ladder in the higher ones) with an energy reporter, chunked
  integration and a restart, and every replica, reweighted with its own biases, must give the same exact
  free-energy difference between the wells.
"""

import math

import cvpack
import numpy as np
import openmm as mm
from openmm import app, unit
import pytest

from plumm import BiasStack, MultiThermal, OPES, OPESExpanded, OPESExplore, ReplicaExchange, Variable
from plumm.doctor import check_run, replica_consistency
from plumm.io import read_table
from conftest import require_native
from test_replica_exchange import _EnergyReporter

R = unit.MOLAR_GAS_CONSTANT_R.value_in_unit(unit.kilojoule_per_mole/unit.kelvin)
KT = R*300


def simulation(system, positions, seed, friction=5.0):
    integrator = mm.LangevinMiddleIntegrator(300, friction, 0.002)
    integrator.setRandomNumberSeed(seed)
    sim = app.Simulation(app.Topology(), system, integrator, mm.Platform.getPlatformByName("Reference"))
    sim.context.setPositions(positions)
    sim.context.setVelocitiesToTemperature(300, seed)
    return sim


def bond_length(sim, a=0, b=1):
    x = sim.context.getState(getPositions=True).getPositions(asNumpy=True)._value
    return float(np.linalg.norm(x[b]-x[a]))


# A harmonic cluster under a multithermal ladder.

def cluster(particles=5, k=500.0):
    """A chain of particles joined by zero-length springs: the energy is quadratic in 3*(particles-1) coordinates."""
    system = mm.System()
    bonds = mm.HarmonicBondForce()
    for i in range(particles):
        system.addParticle(12.0)
        if i:
            bonds.addBond(i-1, i, 0.0, k)
    system.addForce(bonds)
    return system


@pytest.mark.parametrize("backend", ["host", "device"])
def test_multithermal_ladder_of_a_harmonic_cluster(tmp_path, backend):
    """Z(T) ~ T^(n/2): DeltaF_i = -(n/2) kT ln(T_i/T), the energy of the ensemble at T_i averages (n/2) k T_i, the
    ladder samples them equally, and the bias reweights the run back to (n/2) kT."""
    if backend == "device":
        require_native()
    particles, n = 5, 12
    system = cluster(particles)
    bias = OPESExpanded(system, MultiThermal(temp_max=600, temp_steps=4), temperature=300, pace=10,
                        observation_steps=1, print_stride=100, report_interval=10, output_dir=tmp_path,
                        backend=backend)
    sim = simulation(system, np.random.default_rng(1).normal(0, 0.05, (particles, 3)), seed=1)
    bias.step(sim, 600_000)
    bias.close()

    fields, _, rows = read_table(tmp_path/"DELTAFS")
    temperatures = np.array([float(name.split("_")[1]) for name in fields[2:]])
    assert temperatures[0] == 300 and temperatures[-1] == 600 and len(temperatures) == 4
    np.testing.assert_allclose(rows[-1, 2:], -(n/2)*KT*np.log(temperatures/300), atol=0.3)

    _, _, colvar = read_table(tmp_path/"COLVAR")
    energy, weight = colvar[len(colvar)//5:, 1], np.exp(colvar[len(colvar)//5:, 2]/KT)
    assert energy.mean() == pytest.approx((n/2)*R*temperatures.mean(), rel=0.03)
    assert np.sum(weight*energy)/weight.sum() == pytest.approx((n/2)*KT, rel=0.03)
    assert check_run(tmp_path).ok


# Exchanges between harmonic wells.

CENTRES, STIFFNESS = (0.40, 0.45, 0.50), 1000.0


def harmonic_well(centre):
    system = mm.System()
    system.addParticle(12.0)
    system.addParticle(12.0)
    bond = mm.HarmonicBondForce()
    bond.addBond(0, 1, centre, STIFFNESS)
    system.addForce(bond)
    return system


def test_exchange_acceptance_and_distributions_of_harmonic_wells(tmp_path):
    """The mean acceptance probability of each pair of neighbours is its integral over the two Boltzmann
    distributions, and the exchanges leave the first two moments of every replica's distance where they belong."""
    r = np.linspace(0.05, 0.95, 1801)
    energies = [0.5*STIFFNESS*(r-c)**2/KT for c in CENTRES]
    densities = [r**2*np.exp(-u) for u in energies]
    densities = [p/p.sum() for p in densities]
    expected = []
    for a in range(len(CENTRES)-1):
        # delta[i, j]: replica a at r[i] and replica a+1 at r[j] trade places.
        delta = energies[a][None, :]+energies[a+1][:, None]-energies[a][:, None]-energies[a+1][None, :]
        expected.append(float((np.outer(densities[a], densities[a+1])*np.minimum(1, np.exp(-delta))).sum()))

    simulations = [simulation(harmonic_well(c), [[0, 0, 0], [c, 0, 0]], seed=1+k, friction=20.0)
                   for k, c in enumerate(CENTRES)]
    hrex = ReplicaExchange(simulations, temperature=300, exchange_interval=25, seed=1, output_dir=tmp_path)
    samples = []
    for _ in range(20_000):
        hrex.step(25)
        samples.append([bond_length(sim) for sim in simulations])
    hrex.close()
    samples = np.array(samples)

    assert 0.4 < min(expected) and max(expected) < 0.6
    np.testing.assert_allclose(hrex.mean_probability, expected, atol=0.02)
    np.testing.assert_allclose(hrex.acceptance, expected, atol=0.03)
    np.testing.assert_allclose(samples.mean(axis=0), [(p*r).sum() for p in densities], atol=0.003)
    np.testing.assert_allclose((samples**2).mean(axis=0), [(p*r*r).sum() for p in densities], rtol=0.012)
    assert check_run(tmp_path).ok


# OneOPES in miniature.

BARRIER, TILT = 20.0, 3.0
BASINS = ((0.2, 0.5), (0.5, 0.9))
REPLICAS, EXCHANGE = 4, 100


GAS, PRESSURE = 64, 10.0  # bar; the box averages (GAS+2) kT/P = 273 nm^3


def chain(barostat):
    """Three particles: a double well along the first bond (minima near 0.4 and 0.6 nm, the outer one 2*TILT
    kJ/mol higher) and a spring along the second. With ``barostat``, the molecule is one of an ideal gas: GAS free
    particles keep the volume fluctuations of the box small enough for MonteCarloBarostat's step-size rule."""
    system = mm.System()
    for _ in range(3):
        system.addParticle(12.0)
    well = mm.CustomBondForce(f"{BARRIER}*((r-0.5)^2/0.01-1)^2+{TILT}*(r-0.5)/0.1")
    well.addBond(0, 1, [])
    system.addForce(well)
    spring = mm.HarmonicBondForce()
    spring.addBond(1, 2, 0.3, 600.0)
    system.addForce(spring)
    if barostat:
        for _ in range(GAS):
            system.addParticle(12.0)
        edge = ((GAS+2)*KT/(PRESSURE*0.0602214076))**(1/3)  # 1 bar = 0.0602 kJ/mol/nm^3
        system.setDefaultPeriodicBoxVectors(mm.Vec3(edge, 0, 0), mm.Vec3(0, edge, 0), mm.Vec3(0, 0, edge))
        periodic = mm.HarmonicBondForce()  # without bonds: it makes the System periodic for the barostat
        periodic.setUsesPeriodicBoundaryConditions(True)
        system.addForce(periodic)
        force = mm.MonteCarloBarostat(PRESSURE*unit.bar, 300*unit.kelvin, 25)
        force.setRandomNumberSeed(3)
        system.addForce(force)
    return system


def start(system):
    positions = np.random.default_rng(2).uniform(0, 6, (system.getNumParticles(), 3))
    positions[:3] = [[1, 1, 1], [1.4, 1, 1], [1.4, 1.3, 1]]
    return positions


def exact_delta_f():
    """F(outer well) - F(inner well) of the first bond."""
    r = np.linspace(0.2, 0.9, 70001)
    density = r**2*np.exp(-(BARRIER*((r-0.5)**2/0.01-1)**2+TILT*(r-0.5)/0.1)/KT)
    (a_low, a_high), (b_low, b_high) = BASINS
    return -KT*math.log(density[(r >= b_low) & (r < b_high)].sum()/density[(r >= a_low) & (r < a_high)].sum())


def ladder(out, backend, barostat):
    """The replicas: OPES on the first bond in all; from the second an OPESExplore on the second bond, from the
    third a multithermal ladder, both growing with the replica."""
    simulations, biases = [], []
    for k in range(REPLICAS):
        system = chain(barostat)
        r = Variable(cvpack.Distance(0, 1, name="r"), 0.02, 0.2, 0.9, 701)
        s = Variable(cvpack.Distance(1, 2, name="s"), 0.02, 0.0, 0.8, 801)
        options = dict(report_interval=50, backend=backend)
        bias = OPES(system, [r], barrier=30, pace=50, output_dir=out/str(k)/"opes", **options)
        if k:
            parts = [bias, OPESExplore(system, [s], barrier=3.0*k, pace=100, output_dir=out/str(k)/"aux",
                                       label="aux", **options)]
            if k > 1:
                parts.append(OPESExpanded(system, MultiThermal(temp_max=300+40*(k-1), temp_steps=3),
                                          temperature=300, pace=50, observation_steps=1, print_stride=100,
                                          output_dir=out/str(k)/"thermal", label="thermal", **options))
            bias = BiasStack(parts)
        sim = simulation(system, start(system), seed=1+k)
        sim.reporters.append(_EnergyReporter(EXCHANGE))
        simulations.append(sim)
        biases.append(bias)
    return ReplicaExchange(simulations, biases, temperature=300, exchange_interval=EXCHANGE, seed=1, output_dir=out,
                           bias_order="plumed")


def miniature(out, backend, barostat, steps=500_000, chunk=25_000):
    """Run the ladder in chunks, with a checkpoint, new Contexts and a restore half way."""
    hrex = ladder(out, backend, barostat)
    paths = [out/f"replica-{k}.zip" for k in range(REPLICAS)], out/"exchange.zip"
    for done in range(chunk, steps+1, chunk):
        hrex.step(chunk)
        if done == steps//2:
            hrex.save_checkpoint(*paths)
            hrex.close()
            hrex = ladder(out, backend, barostat)
            hrex.load_checkpoint(*paths)
    hrex.close()
    return hrex


@pytest.mark.parametrize("backend,barostat", [("host", False), ("device", False), ("device", True)])
def test_oneopes_in_miniature_recovers_the_double_well(tmp_path, backend, barostat):
    if backend == "device":
        require_native()
    steps = 500_000
    hrex = miniature(tmp_path, backend, barostat, steps)
    assert min(hrex.acceptance) > 0.3
    report = check_run(tmp_path)
    assert report.ok and not report.warnings, str(report)

    rows, findings = replica_consistency(tmp_path, "r", BASINS, temperature=300, discard=0.2*steps*0.002)
    assert not findings, [str(finding) for finding in findings]
    exact = exact_delta_f()
    assert exact == pytest.approx(3.86, abs=0.01)
    for row in rows:
        assert row["effective_samples"] > 1000, row
        assert row["delta_f"] == pytest.approx(exact, abs=0.5), row
    assert np.mean([row["delta_f"] for row in rows]) == pytest.approx(exact, abs=0.3)
