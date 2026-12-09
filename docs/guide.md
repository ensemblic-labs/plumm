# User guide

The Python API, the command line, output files, restarts and limits. For a first run, see the
[examples](../examples/README.md); each subject has its own page in [the documentation](../README.md#documentation).

## Installation details

`environment.yml` pins OpenMM 8.6.1, Python 3.12, CUDA 13.1 and CVPack 0.13.0. The CUDA runtime must be one the
GPU driver supports (the CUDA version `nvidia-smi` reports is the driver's ceiling); for another machine, change it in
the environment file. Everything also runs on the CPU and Reference platforms, without a GPU.

`pip install --no-build-isolation -e .` compiles the native backend (CUDA and Reference/CPU kernels) against the
environment's OpenMM; `--no-build-isolation` lets the build see OpenMM's headers. Without them, or with
`-Ccmake.define.PLUMM_NATIVE=OFF`, a pure-Python package is installed, and `backend="device"` raises an explanatory
`ImportError`. Without the CUDA toolkit headers (`cuda.h`), only the Reference/CPU kernels are built. Check an
installation with:

```bash
python -m openmm.testInstallation
python -c "from plumm import native; native.load(); print(native.platform_errors())"
```

With an existing OpenMM (8.5 or later), CMake 3.21 or later and a C++17 compiler:

```bash
python -m pip install scikit-build-core
python -m pip install --no-build-isolation -e '.[test]'
```

## Where the work runs

**Execution model:** by default OpenMM handles CV evaluation and atomic bias
forces on the selected platform, including CUDA. OpenMM's `CustomCVForce`
evaluates the outer bias expression and its CV derivatives on the host.
The compiled backend (`bias_backend="device"`, required by default for OPES) keeps CV, bias
and force evaluation on the device for distance, angle, torsion, RMSD, radius-of-gyration, centroid-distance and contact CVs. In both
cases Python updates the grid at deposition intervals and reads values at
reporting intervals. This implementation does not claim PLUMED feature parity.

Fluctuation-based adaptive sigma reads CVs on the host every active
integration step by default, which adds host synchronisation even on CUDA. An
optional compiled backend (distance, angle, torsion, RMSD, radius-of-gyration, centroid-distance and contact CVs) samples those
statistics inside OpenMM instead (`sigma_tracker="device"`), and can also apply
bias forces entirely on the device (`bias_backend="device"`). See the [native backend guide](native.md).

## The command line


```bash
# Benchmark disposable copies, then use the fastest platform for production.
plumm run --system oscillator --steps 50000 --output outputs/oscillator
plumm run --system alanine --steps 100000 --output outputs/alanine

# Exercise the CUDA implementation explicitly.
plumm run --system alanine --platform CUDA --steps 10000 --output outputs/alanine-cuda

# Stretch the oscillator with a harmonic distance restraint.
plumm run --system oscillator --method restraint --output outputs/stretch

# OPES with compressed kernels and shrinking bandwidths.
plumm run --system alanine --method opes --platform Reference \
  --steps 500000 --output outputs/alanine-opes

# OPES exploration mode.
plumm run --system alanine --method opes-explore --platform CUDA \
  --steps 10000 --output outputs/alanine-explore

```

The built-in examples and default prepared molecular systems use a 4 fs timestep. Molecular systems use constrained hydrogen bonds and hydrogen mass repartitioning to 3 Da; water masses remain unchanged. Explicit timesteps in imported GROMACS and Amber inputs are respected. Short stability checks do not establish that 4 fs is suitable for every system.

The oscillator has two 12 Da particles and a 1000 kJ/mol/nm² harmonic bond with
equilibrium length 0.3 nm. The restraint targets 0.6 nm with a 2000 kJ/mol/nm²
spring, giving a combined mechanical minimum of 0.5 nm. Its radial PMF includes
the three-dimensional Jacobian, `-2 kT log(r)`.

Alanine is the 22-atom ACE–ALA–NME vacuum system from
[`hello-enhanced-sampling`](https://github.com/dlukauskis/hello-enhanced-sampling),
with Amber14, hydrogen-bond constraints, a 4 fs timestep with 3 Da hydrogens, and CVPack phi/psi
torsions. No trajectory or simulation outputs are committed. The input PDB is
tracked with Git LFS; see [provenance](provenance.md).

## Python API

```python
import cvpack
from openmm import LangevinMiddleIntegrator, Platform, app, unit
from plumm import Metadynamics, Variable
from plumm.systems import oscillator

topology, system, positions, _ = oscillator()
distance = Variable(
    cvpack.Distance(0, 1, name="r"),
    sigma=0.025 * unit.nanometer,
    minimum=0.01 * unit.nanometer,
    maximum=1.5 * unit.nanometer,
    grid_points=600,
)
with Metadynamics(
    system, [distance], temperature=300 * unit.kelvin,
    height=0.5 * unit.kilojoule_per_mole, bias_factor=6,
    pace=500, report_interval=500, output_dir="outputs/api",
    basins=[[(0.2, 0.3)], [(0.3, 0.4)]],
) as bias:
    integrator = LangevinMiddleIntegrator(300, 1, 0.001)
    simulation = app.Simulation(
        topology, system, integrator, Platform.getPlatformByName("Reference")
    )
    simulation.context.setPositions(positions)
    simulation.context.setVelocitiesToTemperature(300 * unit.kelvin, 1234)
    bias.step(simulation, 10000)
    bias.save_checkpoint(simulation, "outputs/api/restart.zip")
```

Construct the bias **before** the `Simulation`/`Context`. CVPack objects are
cloned into the bias; do not separately add those CVs as physical energies to
the outer System. Quantities are converted to the CV's MD unit; bare numbers
are in those units (nm for distance, radians for torsions), kJ/mol for energy,
kelvin for temperature, and ps for output time.

For static umbrellas:

```python
from plumm import HarmonicRestraint
restraint = HarmonicRestraint(system, distance, center=0.6, k=2000)
# Create the Simulation afterwards; use ordinary simulation.step().
```

For PLUMED-style static-bias logging, use `COLVARReporter(path, restraint,
report_interval)`, call `reporter.initialize(simulation)` for the initial row,
then append it to `simulation.reporters`. Close it when finished. The CLI's
restraint example does this automatically.

Walls and moving restraints follow PLUMED's `UPPER_WALLS`, `LOWER_WALLS` and
`MOVINGRESTRAINT` (including the work), and are checked against PLUMED:

```python
from plumm import LowerWall, MovingRestraint, UpperWall
wall = UpperWall(system, distance, at=1.2, kappa=500, exp=2, eps=1, offset=0)
# Pull from 0.4 to 1.2 nm over 100,000 steps, then hold; with a 0.002 ps step.
pull = MovingRestraint(system, distance, steps=[0, 100_000], at=[0.4, 1.2], kappa=[2000, 2000],
                       colvar="outputs/pull/COLVAR", report_interval=500)
# After creating the Simulation:
pull.step(simulation, 150_000)
print(pull.total_work)  # kJ/mol
```

For an RMSD that aligns on one set of atoms and measures the displacement of
another, as PLUMED's `RMSD`, use `plumm.RMSD` (any bias accepts it):

```python
from plumm import RMSD
# Align on the protein, measure how far the ligand moves (PLUMED's occupancy and beta columns).
rmsd = RMSD(reference, protein+ligand, align=[1]*len(protein)+[0]*len(ligand),
            displace=[0]*len(protein)+[1]*len(ligand), type="optimal")
rmsd = RMSD.from_pdb("reference.pdb", type="optimal")  # A PLUMED REFERENCE file.
```

It matches PLUMED's values and forces to 1e-9, and with the native backend
costs about as much as `cvpack.RMSD`. See [PLUMED's RMSD](rmsd.md).

PLUMED's `COORDINATION` and `CONTACTMAP` with `RATIONAL` switching functions
(including `CENTER` virtual atoms, `D_0`, `D_MAX`, and `COMBINE` of contacts)
are `plumm.Coordination` and `plumm.ContactMap`:

```python
from plumm import Center, ContactMap, Coordination, RationalSwitch
bubble = Coordination([Center(ca)], water_oxygens, switch=RationalSwitch(0.4, nn=2, mm=6))
hlda = ContactMap([(22, 145), (119, 45)], RationalSwitch(0.3, nn=6, mm=8), weights=[0.6188, 0.5975])
```

They match PLUMED's values and forces to 1e-11 and run on the device with the
native backend. See [PLUMED's switching-function CVs](switching.md).

CVs in the frame of PLUMED's `FIT_TO_TEMPLATE TYPE=OPTIMAL` (positions relative
to `FIXEDATOM`s, as in funnel metadynamics) are `plumm.FrameDistance` and
`plumm.FrameCoordination`, on a `plumm.FittedFrame`; forces include the
alignment's derivatives. See [CVs in a fitted frame](frame.md).

Walls are static `CustomCVForce`s: use `Simulation.step()`, and pass them in
`extra_biases` to include them in OPES reweighting. See [restraints and
umbrella sampling](restraints.md).

For standard metadynamics, pass `bias_factor=None`. For adaptive metadynamics,
always advance with `bias.step(simulation, steps)`. Arbitrarily splitting the
requested steps preserves the deposition/reporting schedule. Step zero is
reported without a hill. At shared event times, `COLVAR` records the bias
before the new hill is deposited, matching PLUMED's update order.

### OPES

Use the same `Variable`, simulation, stepping and checkpoint interfaces:

```python
from plumm import OPES

# Construct before creating the Context, in place of Metadynamics above.
bias = OPES(
    system, [distance], temperature=300, barrier=40,
    pace=500, report_interval=500, compression_threshold=1.0,
    adaptive_sigma=True, sigma_min=[0.01], output_dir="outputs/opes",
)
```

This implements `OPES_METAD` using weighted KDE, recursive kernel compression,
incremental normalisation, and direct native kernel evaluation. The compiled
backend is required by default to reproduce PLUMED 2.9.x/2.10.1 forces.
Explicit `backend="host"` selects a spline approximation, with a warning; its
forces differ from PLUMED's. `Variable.sigma` supplies
the initial bandwidth. `adaptive_sigma=True` applies sample-size bandwidth
shrinking. Set `sigma_mode="adaptive"` for PLUMED's fluctuation-based
`SIGMA=ADAPTIVE`, independently of sample-size shrinking.
Use `adaptive_sigma=False` (CLI `--fixed-sigma`) for fixed bandwidths.
For the CVs the compiled backend supports (below), `backend="device"` (CLI `--backend device`, also
for metadynamics) runs everything in the compiled plugin: CVs, the bias and its
forces, grid updates (OPES kernels and density, or metadynamics hills), the
deposition schedule (Python stops the integrator only at reports) and, with
`sigma_mode="adaptive"`, the adaptive-sigma statistics. The individual
options `sigma_tracker`, `bias_backend` and `deposition` (CLI
`--sigma-tracker`, `--bias-backend`, `--deposition`) select these features
separately; see [the native backend](native.md).

The default bias factor is `barrier/kT`; override it with `bias_factor` or
`--bias-factor`. The initial constant bias is `-barrier`. Applied and logged
bias energies retain that convention for consistent reweighting. OPES writes
`KERNELS`, not `HILLS`, and its CLI FES is estimated from the weighted KDE.
See [OPES details](opes.md) for parameter mappings, analysis and limitations.

For exploration mode, use `OPESExplore` with the same arguments, or CLI
`--method opes-explore`. It estimates the sampled target distribution using
unweighted kernels. As in PLUMED, the supplied `sigma` is multiplied by
`sqrt(bias_factor)` and bandwidth shrinking uses the deposition counter.
The bias factor must be finite. Its FES and DeltaF outputs are asymptotic
target-distribution diagnostics; they are not reweighted equilibrium estimates.

### Adaptive widths, additional biases and freezing

```python
from plumm import OPES, HarmonicRestraint

# Before creating the Context:
restraint = HarmonicRestraint(system, distance, center=0.4, k=30)
bias = OPES(
    system, [distance], sigma_mode="adaptive", adaptive_sigma_stride=5000,
    sigma_min=[0.01], extra_biases=[restraint], output_dir="outputs/adaptive",
    excluded_regions=[[(0.8, 1.0)]], update_from=0, update_until=100,
)
# After creating and initializing simulation:
bias.step(simulation, 10000)
bias.freeze()       # Continue applying the learned bias and reporting.
bias.step(simulation, 10000)
bias.unfreeze()     # Resume updates if still inside the configured time window.
```

Update-window bounds are in ps: `update_from` is inclusive and `update_until`
exclusive. `extra_biases` is supported by OPES_METAD, and accepts installed
OpenMM forces or PLUMM restraint objects in dedicated force groups. Their
energies enter the internal reweighting and are included in COLVAR's
`opes.total_bias`. Freeze and adaptive-statistics state survive checkpoints.
See [OPES details](opes.md#adaptive-sigma-additional-biases-and-update-controls).

### Multiple walkers

```python
from plumm import MultipleWalkers

# One identically configured bias per walker, each on its own System and Simulation.
with MultipleWalkers(biases) as walkers:
    walkers.step(simulations, 1_000_000)
```

As PLUMED's `WALKERS_MPI`, every deposition adds every walker's kernel or
hill, in walker order, to one shared bias. The walkers run concurrently, one
thread per walker. See [multiple walkers](walkers.md).

### Extended-system ABF

```python
from plumm import ExtendedABF

# Variable.sigma is unused (None); 36 bins on [-pi, pi]. backend="device" needs the compiled plugin.
phi = Variable(cvpack.Torsion(*phi_atoms, pbc=True, name="phi"), None, -math.pi, math.pi, 37)
abf = ExtendedABF(system, [phi], kappa=500, tau=0.5, friction=8.0, full_samples=500,
                  output_interval=50_000, output_dir="outputs/eabf", backend="device")
abf.step(simulation, 2_500_000)
centers, free = abf.free_energy()   # integrated CZAR gradient
```

Each CV is coupled by a spring to an extended coordinate that ABF drives, and
the CZAR estimator gives the free-energy gradient, as PLUMED's `DRR` (eABF).
With `backend="device"` the extended dynamics and the estimators run inside
the force, every step, without the host. See [eABF](abf.md).

### Hamiltonian replica exchange

**Recommended default for CUDA replica exchange:** run one MPI rank per
replica under CUDA MPS, with each rank bound to one CPU core. PLUMM's direct
`ReplicaExchange` Python API below remains useful on CPU/Reference and for
small CUDA workloads, but it advances same-GPU replicas sequentially. The
`MPIReplicaExchange` API supports synchronized checkpointing and restart, and
`plumm.production.run` wraps it in a production loop (see
[checking a run](reliability.md#the-production-loop)). With `hrex.py` a script
that builds this rank's replica and calls `plumm.production.run`, start the
MPS daemon on the GPU host, then launch one rank per replica:

```bash
mkdir -p /tmp/nvidia-mps /tmp/nvidia-mps-log
export CUDA_MPS_PIPE_DIRECTORY=/tmp/nvidia-mps
export CUDA_MPS_LOG_DIRECTORY=/tmp/nvidia-mps-log
nvidia-cuda-mps-control -d

export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mpirun -np 8 --oversubscribe --map-by slot:PE=1 --bind-to core python hrex.py
```

On one L4 GPU, 8 chignolin OneOPES replicas ran at 1,418 aggregate ns/day this
way, against 554 in one process: 2.56× the aggregate throughput (see the
[measured example](replica_exchange.md#measured-example)). That is one
explicit-solvent workload, not a guarantee for every system.

```python
from plumm import ReplicaExchange

# In-process API; use the MPI + MPS launch above for the recommended CUDA path.
# One Simulation per replica, each with its own System (any Hamiltonian differences, PLUMM restraints),
# and at most one driving PLUMM bias per replica (OPES, Metadynamics, ExtendedABF, ...; None for none).
with ReplicaExchange(simulations, biases, temperature=300, exchange_interval=1000, output_dir="outputs/hrex") as hrex:
    hrex.step(1_000_000)
```

Neighbouring replicas exchange configurations with GROMACS's scheme and
criterion, each replica's full energy (biases included) evaluated at its
partner's coordinates. Every logged exchange of a GROMACS + PLUMED `-hrex` run
replays in PLUMM to 0.002 kT.

A bias exchange (unbiased, METAD on φ, METAD on ψ and OPES replicas) was also
compared with GROMACS + PLUMED over 8 runs per engine. PLUMED scores the
partner's configuration with the bias after that step's hill and the own one
before it; `bias_order="plumed"` reproduces this (the default keeps one
consistent bias for all terms). With it, and with GROMACS's swap of the
next step's state, every pair's acceptance and the unbiased replica's ΔF agree
within error. See
[replica exchange](replica_exchange.md).

### Stacked biases and multithermal OPES

`BiasStack([bias, ...])` drives one Simulation with several biases, as
several bias actions in one `plumed.dat`, and can be a replica in
`ReplicaExchange`. `OPESExpanded(system, MultiThermal(temp_max=600))` is
PLUMED's `OPES_EXPANDED` with `ECV_MULTITHERMAL` on the potential energy,
matching PLUMED's ΔF updates and bias to 1e-12. See [stacked biases and
multithermal OPES](expanded.md).

### GROMACS, Amber and PLUMED inputs

`plumm.from_gromacs(top, gro, mdp)` and `plumm.from_amber(prmtop, rst7, mdin)`
return a `Setup`: the Topology, System, positions, box and the run
parameters' dynamics (integrator, thermostat, barostat, constraints, cut-offs,
position restraints), with `setup.simulation(...)` to run it.
`plumm.read_plumed("plumed.dat", setup, directory, grids=..., wall_bounds=...)`
builds the CVs, walls and OPES biases of a PLUMED input. See [GROMACS, Amber
and PLUMED inputs](inputs.md).

### From a bare PDB

`plumm.from_pdb("protein.pdb", ligands=["ligand.sdf"], ph=7.4,
box_shape="dodecahedron", padding=1.0)` caps the termini (ACE, NME), protonates
for the pH, parameterizes the protein (Amber) and the SDF ligands (Open Force
Field, with NAGL machine-learned charges instead of AM1-BCC), solvates and
returns a `Setup`. See [building a system from a PDB](prepare.md).

### Trajectory reweighting

```bash
plumm reweight --colvar outputs/adaptive/COLVAR --cvs r \
  --grid-min 0.01 --grid-max 1.5 --bins 100 --discard 21 --blocks 5 \
  --output outputs/reweighted
```

Select equilibrated data and blocks longer than the correlation time. The
retained frame count must be divisible by the block count. This exports a
histogram FES with block jackknife errors, plus mean/weight-statistics JSON.
`TrajectoryReweighting` also provides weighted scalar/vector observables in
Python. It uses total-bias log weights without subtracting `rct`; see
[analysis instructions](reweighting.md).

### Umbrella sampling analysis

Static `HarmonicRestraint` windows logged with `COLVARReporter` are combined
by MBAR (binless; default) or WHAM:

```bash
plumm umbrella --cvs phi --window w00/COLVAR -3.1416 300 --window w01/COLVAR -2.9671 300 ... \
  --period 6.283185307 --grid-min -3.14159265 --grid-max 3.14159265 --bins 36 \
  --discard 500 --bootstrap 50 --blocks 10 --output outputs/umbrella
```

`plumm.umbrella.UmbrellaAnalysis` does the same in Python for one or more CVs,
with `delta_f` between regions and block-bootstrap errors. See [restraints and
umbrella sampling](restraints.md).

### Checking a run

```bash
plumm check outputs/run
```

reads every table of a run directory (one bias, a stack, or a replica-exchange
run) and checks what must hold whatever the system: time strictly increasing
at a constant stride, one kernel per PACE, a kernel count that never
collapses, exchange decisions that follow their probabilities, and the
balance between uphill and downhill exchange attempts. It needs no reference
value and takes seconds on a 250 ns, 8-replica run. `plumm.production.run`
is the production loop of an MPI replica-exchange run (launch or resume,
checkpoints, a `manifest.json` of the code behind every launch) with this
check after every checkpoint, and `plumm.production.rehearse` starts a run
with a deliberate kill and resume. `plumm replay outputs/run` has PLUMED
rebuild every OPES and expanded-ensemble bias of the run from its recorded
kernels and energies and compares the tables (a 400 ns, 8-replica chignolin
run agrees to the digits it printed). On Na⁺Cl⁻ in water, all of this runs in an hour and a half on a consumer GPU, against unbiased MD and umbrella sampling of the same Hamiltonian. See [checking a run](reliability.md).

## Outputs and compatibility

| File | Contents |
| --- | --- |
| `HILLS` | `time`, CVs, `sigma_<CV>` fields, `height`, `biasf`; `#! FIELDS` and `#! SET` metadata; default PLUMED HILLS numeric formatting |
| `KERNELS` | OPES deposited centers, bandwidths, amplitude and log weight; PLUMED OPES metadata |
| `COLVAR` | `time`, CVs, bias; OPES additionally reports `rct`, `zed`, `neff`, `nker`; six decimal places |
| `DeltaF` | Optional `time deltaF`, in PLUMED PRINT format; emitted when two basins are specified |
| `<label>.czar.grad`, `.czar.count`, `.abf.grad`, … | eABF: PLUMED DRR `TEXTOUTPUT` gradient and count files; COLVAR holds DRR's `_fict`, `_vfict`, `_biasforce`, `_springforce` components |
| `FES.<step>` | MetaD: HILLS reconstruction with derivatives. OPES: KDE estimate, no derivatives; unexplored nodes are `inf` |
| `restart.zip` | PLUMM-specific bundle of OpenMM checkpoint, bias grid, configuration and output hashes |
| `summary.<step>.json` | CLI timing and selected-platform information |

WT-MetaD `HILLS.height` is the **deposited height multiplied by
gamma/(gamma-1)**, matching PLUMED, so its negative sum estimates the FES.
Standard MetaD records unscaled heights and `biasf=-1`. The kernel is PLUMED
2.10's diagonal stretched Gaussian, cut off at squared scaled distance / 2 =
6.25. Periodic metadata is preserved. The runtime interpolates the bias on an
OpenMM spline grid, so off-grid energies/forces have interpolation error and
are not bitwise identical to direct PLUMED hill summation.

You can use PLUMED **optionally** for post-processing:

```bash
plumed sum_hills --hills outputs/alanine/HILLS --outfile outputs/alanine/fes.dat
```

Or reconstruct without PLUMED with `plumm.analysis.evaluate_hills()` and
`write_fes()`. These support diagonal fixed-width Gaussian/stretched-Gaussian
HILLS, not every PLUMED HILLS format. The CLI writes the FES automatically
for metadynamics. It leaves the arbitrary additive constant unshifted.

`DeltaF` has no universal PLUMED algorithm or schema: PLUMED users name a
quantity and print it. Here `deltaF` means **F_B − F_A**, calculated by discrete
Boltzmann integration of the current WT bias-based FES over two disjoint,
half-open CV boxes. It is a convergence diagnostic, not a sample-reweighted
estimate or a claim of thermodynamic convergence. The alanine example uses
phi < 0 versus phi >= 0, integrating over psi. The oscillator uses 0.2–0.3 nm
versus 0.3–0.4 nm. Standard MetaD does not expose this WT estimator.

## Restart

```bash
plumm run --system alanine --platform Reference --steps 10000 \
  --output outputs/alanine --resume outputs/alanine/restart.zip
```

Use the original platform, system, integrator settings, and bias configuration.
OpenMM checkpoints also depend on OpenMM version and hardware. Restore on the
same setup. API users reconstruct the same bias and simulation, then call
`bias.load_checkpoint(simulation, path)` before `bias.step()`.

The checkpoint stores the bias state **and** integrator/RNG state. Logs must
match the saved checkpoint exactly; continuing after a crash with extra log
rows is rejected rather than silently producing duplicate or inconsistent
HILLS. Keep matching copies of the checkpoint and output files. HILLS-only
restart is not implemented. Multiple walkers write one checkpoint per walker
(`MultipleWalkers.save_checkpoint`). A new run refuses to overwrite existing
output files.

For OPES, include the original `--method opes` or `--method opes-explore` when
resuming. Its checkpoint also stores
compressed kernels, weights, normalisation and incremental grid caches;
`KERNELS` alone is not a PLUMM restart file.

## Limits and next steps

For solvated-protein throughput measurements and host/CUDA profiling, see the
[performance benchmark guide](performance.md). It compares fixed and
adaptive OPES widths against unbiased and frozen-bias controls, using serial
fresh-process runs and separate instrumentation.

- One to three CVs; all periodic or all nonperiodic, due to OpenMM's spline API.
- Periodic CV bounds must match CVPack. Grid endpoints are duplicates for
  interpolation and are omitted from periodic FES exports/integration.
- Finite nonperiodic domains must cover sampling. OpenMM's table is zero
  outside the domain; PLUMM detects escapes at its next observation, not every
  timestep. Provide physical confinement and generous bounds.
- Default grid spacing is at most sigma/5. Increase resolution and check force
  accuracy for demanding cases. Memory grows as the product of grid sizes.
- Moving restraints update OpenMM parameters and read the CVs every step
  inside their schedule (Python-driven), and have no checkpoint support.
- Distance and Torsion are the validated CVPack CVs in this release; other
  force-backed CVs depend on OpenMM support and have not been validated here.
- OPES supports fixed or sample-size-dependent widths, with an optional
  `sigma_min` floor. A bandwidth below twice the grid spacing raises an error;
  use a finer grid or a suitable floor for longer runs.
- The compiled backend supports CVPack's Distance, Angle, Torsion, RMSD,
  RadiusOfGyration(Sq), CentroidFunction distance(g1,g2) and NumberOfContacts
  (any single-group CustomNonbondedForce CV in r), and PLUMM's RMSD,
  Coordination, ContactMap, FrameDistance and FrameCoordination. With it, the
  OPES kernel set (compression and normalisation), kernel density and splines
  live on the device. With `deposition="device"`, the force also deposits by
  itself, without Python, at `pace` intervals
  ([details](native.md#device-resident-deposition)). Device eABF
  processes every step inside the force ([details](abf.md#backends)).
  Other CVPack CVs use `CustomCVForce`.
- eABF reproduces PLUMED DRR's extended dynamics, ABF and CZAR, not its UI
  estimator, egABF or `.drrstate` restarts; classic (non-extended) ABF is not
  implemented ([details](abf.md#limits)).
- Multiple walkers run as threads in one process, with deposition driven from
  Python (`bias_backend="device"`, not `deposition="device"`); there is no MPI
  or file-based exchange across machines ([details](walkers.md#limits)).
