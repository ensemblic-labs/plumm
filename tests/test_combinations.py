"""Features in combination: every bias composition, on the host and on the device, with and without a barostat,
alone and in replica exchange, held to relations that need no reference value.

Each feature has its own tests; errors can also live between features (a BiasStack, a barostat and a restart on the
device; an energy reporter, a device bias and an exchange). For every combination here:

- a run in one call, a run in uneven chunks with an energy reporter, and (without a barostat) a run stopped,
  checkpointed and continued in new Contexts write the same files, byte for byte;
- with a barostat, where a restart continues the state but not the random-number stream, the restart keeps every
  byte written before it, deposits as often as the uninterrupted run, and is itself invariant to chunking;
- the run doctor finds nothing in any of the directories.

Other relations: replica exchange without a due attempt is each replica alone; the order of two replicas does not
matter; a rigid translation of the system changes nothing.
"""

import itertools
import os

import cvpack
import numpy as np
import openmm as mm
from openmm import app, unit
import pytest

from plumm import BiasStack, Metadynamics, MultiThermal, OPES, OPESExpanded, OPESExplore, ReplicaExchange, Variable
from plumm.doctor import check_run
from plumm.io import read_table
from conftest import require_native
from test_replica_exchange import _EnergyReporter

STEPS, EXCHANGE = 80, 10
COMPOSITIONS = ("opes", "hills", "oneopes")
PLATFORMS = ["Reference"]+(["CUDA"] if os.getenv("PLUMM_TEST_CUDA") == "1" else [])
# On CUDA only what production runs: the device backend.
CASES = [pytest.param(*case, id="-".join((case[0], case[1], "npt" if case[2] else "nvt",
                                         "hrex" if case[3] else "alone", case[4])))
         for case in itertools.product(COMPOSITIONS, ("host", "device"), (False, True), (False, True), PLATFORMS)
         if not (case[4] == "CUDA" and case[1] == "host")]


def fluid(barostat):
    """Twelve Lennard-Jones particles in a periodic box, two pairs of them bonded: d1 and d2 are the bond lengths.
    At 60 bar the ideal gas of these molecules fills the 8 nm^3 box it starts in."""
    system = mm.System()
    system.setDefaultPeriodicBoxVectors(mm.Vec3(2, 0, 0), mm.Vec3(0, 2, 0), mm.Vec3(0, 0, 2))
    nonbonded = mm.NonbondedForce()
    nonbonded.setNonbondedMethod(mm.NonbondedForce.CutoffPeriodic)
    nonbonded.setCutoffDistance(0.7)
    nonbonded.setUseDispersionCorrection(False)
    for _ in range(12):
        system.addParticle(20.0)
        nonbonded.addParticle(0.0, 0.3, 0.8)
    bonds = mm.HarmonicBondForce()
    bonds.addBond(0, 1, 0.40, 400.0)
    bonds.addBond(2, 3, 0.45, 300.0)
    for a, b in ((0, 1), (2, 3)):
        nonbonded.addException(a, b, 0.0, 0.3, 0.0)
    system.addForce(nonbonded)
    system.addForce(bonds)
    if barostat:
        force = mm.MonteCarloBarostat(60*unit.bar, 300*unit.kelvin, 5)
        force.setRandomNumberSeed(11)
        system.addForce(force)
    return system


def start(replica=0, shift=(0.0, 0.0, 0.0)):
    positions = []
    for pair in range(6):
        base = np.array([0.3+0.9*(pair % 2), 0.4+0.6*(pair//2), 0.4+0.25*pair])+shift
        positions += [base, base+[0.40+0.03*replica+0.01*pair, 0, 0]]
    return np.array(positions)


def simulation(system, positions, platform, seed):
    """Verlet on the Reference platform, whose Langevin random numbers are one stream for every Context of the
    process (chunking a replica-exchange run changes their interleaving); Langevin, as production, on CUDA."""
    if platform == "CUDA":
        integrator = mm.LangevinMiddleIntegrator(300, 1, 0.005)
        integrator.setRandomNumberSeed(seed)
        properties = {"Precision": "double", "DeterministicForces": "true"}
    else:
        integrator, properties = mm.VerletIntegrator(0.005), {}
    sim = app.Simulation(app.Topology(), system, integrator, mm.Platform.getPlatformByName(platform), properties)
    sim.context.setPositions(positions)
    sim.context.setVelocitiesToTemperature(300*unit.kelvin, seed)
    return sim


def compose(system, out, composition, backend, replica=0):
    """The biases of a replica; their paces put depositions on exchange steps and between them."""
    d1 = Variable(cvpack.Distance(0, 1, name="d1"), 0.03, 0.0, 1.5, 301)
    d2 = Variable(cvpack.Distance(2, 3, name="d2"), 0.03, 0.0, 1.5, 301)
    scale = 1+0.5*replica
    if composition == "opes":
        return OPES(system, [d1], barrier=10*scale, pace=10, report_interval=5, output_dir=out/"opes",
                    backend=backend)
    if composition == "hills":
        return BiasStack([
            OPESExplore(system, [d1], barrier=10*scale, pace=5, report_interval=5, output_dir=out/"explore",
                        label="explore", backend=backend),
            Metadynamics(system, [d2], height=scale, pace=4, report_interval=2, output_dir=out/"metad",
                         backend=backend)])
    # A OneOPES replica: the main bias with adaptive widths, an auxiliary one and a multithermal ladder.
    return BiasStack([
        OPES(system, [d1], barrier=10, pace=10, report_interval=5, sigma_mode="adaptive", adaptive_sigma_stride=10,
             sigma_min=[0.02], output_dir=out/"opes", backend=backend),
        OPESExplore(system, [d2], barrier=3*scale, pace=20, report_interval=5, output_dir=out/"aux", label="aux",
                    backend=backend),
        OPESExpanded(system, MultiThermal(temp_max=300+60*scale, temp_steps=4), temperature=300, pace=10,
                     observation_steps=1, print_stride=2, report_interval=5, output_dir=out/"thermal",
                     label="thermal", backend=backend)])


class Run:
    """One replica and its bias, or two in replica exchange, behind the same four calls."""

    def __init__(self, out, case, reporter=False, interval=EXCHANGE, names=("0", "1"), shift=(0.0, 0.0, 0.0)):
        composition, backend, barostat, exchange, platform = case
        self.out, self.simulations, self.drivers = out, [], []
        for k in range(2 if exchange else 1):
            identity = int(names[k]) if exchange else 0  # the Hamiltonian, whatever its place in the ladder
            system = fluid(barostat)
            self.drivers.append(compose(system, out/names[k] if exchange else out, composition, backend, identity))
            sim = simulation(system, start(identity, shift), platform, seed=5+identity)
            if reporter:
                sim.reporters.append(_EnergyReporter(EXCHANGE))  # at the exchange (and deposition) steps
            self.simulations.append(sim)
        self.hrex = (ReplicaExchange(self.simulations, self.drivers, temperature=300, exchange_interval=interval,
                                     seed=7, output_dir=out, bias_order="plumed") if exchange else None)

    def step(self, steps):
        if self.hrex is None:
            self.drivers[0].step(self.simulations[0], steps)
        else:
            self.hrex.step(steps)

    def _paths(self):
        return [self.out/f"replica-{k}.zip" for k in range(2)], self.out/"exchange.zip"

    def save(self):
        if self.hrex is None:
            self.drivers[0].save_checkpoint(self.simulations[0], self.out/"restart.zip")
        else:
            self.hrex.save_checkpoint(*self._paths())

    def load(self):
        if self.hrex is None:
            self.drivers[0].load_checkpoint(self.simulations[0], self.out/"restart.zip")
        else:
            self.hrex.load_checkpoint(*self._paths())

    def close(self):
        if self.hrex is None:
            self.drivers[0].close()
        else:
            self.hrex.close()

    def depositions(self):
        counts = []
        for driver in self.drivers:
            for bias in getattr(driver, "biases", [driver]):
                name = ("counter" if isinstance(bias, OPESExpanded) else
                        "hill_count" if isinstance(bias, Metadynamics) else "deposition_count")
                counts.append(getattr(bias, name))
        return counts


def run(out, case, plan, **options):
    """Integrate the chunks of ``plan``; a None in it checkpoints, drops everything and continues in new
    Contexts. Returns the deposition counts and the final positions and boxes."""
    current = Run(out, case, **options)
    for item in plan:
        if item is None:
            current.save()
            current.close()
            current = Run(out, case, **options)
            current.load()
        else:
            current.step(item)
    current.close()
    states = [s.context.getState(getPositions=True) for s in current.simulations]
    return current.depositions(), [(s.getPositions(asNumpy=True)._value, s.getPeriodicBoxVectors(asNumpy=True)._value)
                                   for s in states]


def tables(directory, *, include_xtc=True):
    excluded = {".zip"} if include_xtc else {".zip", ".xtc"}
    return sorted(str(path.relative_to(directory)) for path in directory.rglob("*")
                  if path.is_file() and path.suffix not in excluded)


def assert_same_files(directory, reference, *, include_xtc=True):
    names = tables(reference, include_xtc=include_xtc)
    assert names and tables(directory, include_xtc=include_xtc) == names
    for name in names:
        assert (directory/name).read_bytes() == (reference/name).read_bytes(), name


def assert_healthy(directory):
    report = check_run(directory)
    assert report.ok and not report.warnings, str(report)
    assert report.summary


def rows_until(path, time):
    """The lines of a table up to ``time`` (ps), headers included."""
    kept = []
    for line in path.read_text().splitlines():
        if line.startswith("#") or float(line.split()[0]) <= time+1e-9:
            kept.append(line)
    return kept


@pytest.mark.parametrize("composition,backend,barostat,exchange,platform", CASES)
def test_chunks_reporters_and_restarts_change_nothing(tmp_path, composition, backend, barostat, exchange, platform):
    if backend == "device":
        require_native()
    case = (composition, backend, barostat, exchange, platform)
    counts, final = run(tmp_path/"one", case, [STEPS])
    assert all(count > 0 for count in counts), counts
    assert_healthy(tmp_path/"one")
    if exchange:
        _, _, attempts = read_table(tmp_path/"one"/"EXCHANGES")
        assert len(attempts) == STEPS//EXCHANGE//2  # two replicas: every other attempt has a pair

    # MonteCarloBarostat draws from one random stream per process, so two replicas in one process interleave their
    # draws: the chunks end where no barostat move (every 5 steps) of an exchange interval has happened yet.
    chunk_counts, chunk_final = run(tmp_path/"chunks", case, [1, 0, 13, 7, 19, 40], reporter=True)
    assert chunk_counts == counts
    assert_same_files(tmp_path/"chunks", tmp_path/"one")
    for (x, box), (x0, box0) in zip(chunk_final, final):
        np.testing.assert_array_equal(x, x0)
        np.testing.assert_array_equal(box, box0)

    # The checkpoint is at an exchange step that is also a deposition step of every bias.
    restart_counts, restart_final = run(tmp_path/"restart", case, [40, None, 40])
    assert_healthy(tmp_path/"restart")
    assert restart_counts == counts
    if not barostat:
        assert_same_files(tmp_path/"restart", tmp_path/"one")
        for (x, _), (x0, _) in zip(restart_final, final):
            np.testing.assert_array_equal(x, x0)
        return
    # A rebuilt Context continues the state, not the random numbers: what was written before the restart stays,
    from openmm.app.internal.xtc_utils import read_xtc
    names = tables(tmp_path/"one")
    assert tables(tmp_path/"restart") == names
    for name in names:
        time = 40*0.005
        if name.endswith(".xtc"):
            c_r, b_r, t_r, s_r = read_xtc(os.fsencode(tmp_path/"restart"/name))
            c_o, b_o, t_o, s_o = read_xtc(os.fsencode(tmp_path/"one"/name))
            assert len(s_r) == len(s_o), name
            keep = t_o <= time + 1e-5
            np.testing.assert_array_equal(s_r[keep], s_o[keep])
            np.testing.assert_allclose(t_r[keep], t_o[keep], atol=1e-6)
            np.testing.assert_array_equal(c_r[:, :, keep], c_o[:, :, keep])
            np.testing.assert_array_equal(b_r[:, :, keep], b_o[:, :, keep])
        else:
            assert rows_until(tmp_path/"restart"/name, time) == rows_until(tmp_path/"one"/name, time), name
            assert (len((tmp_path/"restart"/name).read_text().splitlines())
                    == len((tmp_path/"one"/name).read_text().splitlines())), name
    # and the continuation is the same however it is chunked and reported.
    again_counts, again_final = run(tmp_path/"again", case, [23, 17, None, 4, 0, 36], reporter=True)
    assert again_counts == counts
    assert_same_files(tmp_path/"again", tmp_path/"restart")
    for (x, box), (x0, box0) in zip(again_final, restart_final):
        np.testing.assert_array_equal(x, x0)
        np.testing.assert_array_equal(box, box0)


@pytest.mark.parametrize("composition", COMPOSITIONS)
@pytest.mark.parametrize("backend", ["host", "device"])
@pytest.mark.parametrize("barostat", [False, True])
def test_exchange_without_attempts_is_each_replica_alone(tmp_path, composition, backend, barostat):
    """ReplicaExchange adds the exchanges and nothing else: with no attempt due, replica 0 writes what its bias
    writes when it drives the Simulation itself."""
    if backend == "device":
        require_native()
    run(tmp_path/"alone", (composition, backend, barostat, False, "Reference"), [STEPS])
    run(tmp_path/"hrex", (composition, backend, barostat, True, "Reference"), [STEPS], interval=10*STEPS)
    assert_same_files(tmp_path/"hrex"/"0", tmp_path/"alone", include_xtc=False)


@pytest.mark.parametrize("composition", COMPOSITIONS)
@pytest.mark.parametrize("backend", ["host", "device"])
def test_the_order_of_two_replicas_does_not_matter(tmp_path, composition, backend):
    """Two replicas listed the other way round attempt the same exchanges (delta is symmetric, the deviate is the
    pair's), so each Hamiltonian writes the same tables."""
    if backend == "device":
        require_native()
    case = (composition, backend, False, True, "Reference")
    run(tmp_path/"forward", case, [STEPS])
    run(tmp_path/"backward", case, [STEPS], names=("1", "0"))
    for name in tables(tmp_path/"forward"):
        if name in ("EXCHANGES", "REPLICA_INDEX"):
            continue
        if name.endswith("/trajectory.xtc"):
            other = f"{1 - int(name.split('/')[0])}/trajectory.xtc"
            assert (tmp_path/"backward"/other).read_bytes() == (tmp_path/"forward"/name).read_bytes(), name
            continue
        assert (tmp_path/"backward"/name).read_bytes() == (tmp_path/"forward"/name).read_bytes(), name
    _, _, forward = read_table(tmp_path/"forward"/"EXCHANGES")
    _, _, backward = read_table(tmp_path/"backward"/"EXCHANGES")
    np.testing.assert_allclose(backward, forward, rtol=1e-9, atol=1e-9)
    assert 0 < forward[:, -1].sum()


@pytest.mark.parametrize("composition", COMPOSITIONS)
@pytest.mark.parametrize("backend", ["host", "device"])
def test_a_translation_changes_nothing(tmp_path, composition, backend):
    """Every CV and energy here is a function of distances: the tables of a run started a rigid translation away
    (across the box boundary) agree to the rounding of the coordinates."""
    if backend == "device":
        require_native()
    case = (composition, backend, False, False, "Reference")
    run(tmp_path/"here", case, [STEPS])
    run(tmp_path/"there", case, [STEPS], shift=(1.37, -0.61, 2.9))
    for name in tables(tmp_path/"here"):
        _, _, here = read_table(tmp_path/"here"/name)
        _, _, there = read_table(tmp_path/"there"/name)
        np.testing.assert_allclose(there, here, rtol=1e-6, atol=1e-6, err_msg=name)
